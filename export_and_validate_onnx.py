#!/usr/bin/env python3
"""
export_and_validate_onnx.py

1) Loads your model from sheng_phishing_detector_model/
2) Exports to mobilebert_phishing_reexport.onnx (opset 17)
3) Runs basic inference tests and stable softmax checks
4) If logits still extreme, inserts a Div node into ONNX and writes mobilebert_phishing_reexport_fixed.onnx
5) Detects label swap and prints final instructions
"""

import os
import numpy as np
import torch
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "sheng_phishing_detector_model"
OUT_ONNX = "mobilebert_phishing_reexport.onnx"
FIXED_ONNX = "mobilebert_phishing_reexport_fixed.onnx"
SEQ_LEN = 128
OPSET = 17

TEMP_SCALE = 1e6
THRESHOLD_EXTREME = 1e5  # if |logit| > this, treat as extreme

# ---------------------------
# 1) Load model & tokenizer
# ---------------------------
print("Loading model from:", MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, trust_remote_code=False)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)

model.eval()
# enforce a standard id2label mapping (adjust if you want different labels)
if not hasattr(model.config, "id2label") or model.config.id2label is None:
    print("No id2label found; setting default mapping {0: 'LEGIT', 1: 'PHISH'}")
    model.config.id2label = {0: "LEGIT", 1: "PHISH"}
else:
    print("Existing id2label:", model.config.id2label)
    # Overwrite to canonical mapping (recommended)
    model.config.id2label = {0: "LEGIT", 1: "PHISH"}
    print("Set id2label to:", model.config.id2label)

# ---------------------------
# 2) Export to ONNX
# ---------------------------
print("\nExporting to ONNX:", OUT_ONNX)
# Create dummy inputs
input_ids = torch.ones(1, SEQ_LEN, dtype=torch.long)
attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.long)

# Determine device
device = "cpu"
model.to(device)
with torch.no_grad():
    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        OUT_ONNX,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}},
        opset_version=OPSET,
        do_constant_folding=True,
        export_params=True
    )

print("Export complete.")

# ---------------------------
# 3) Load ONNX and test outputs
# ---------------------------
print("\nLoading exported ONNX for sanity test.")
sess = ort.InferenceSession(OUT_ONNX, providers=["CPUExecutionProvider"])
in_names = [i.name for i in sess.get_inputs()]
out_names = [o.name for o in sess.get_outputs()]
print("ONNX inputs:", in_names)
print("ONNX outputs:", out_names)

def stable_softmax(x):
    x = np.array(x)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)

def run_onnx(text):
    toks = tokenizer(text, truncation=True, padding="max_length", max_length=SEQ_LEN, return_tensors="np")
    # only keep keys that match inputs
    inputs = {k: v.astype(np.int64) for k, v in toks.items() if k in in_names}
    outs = sess.run(None, inputs)
    logits = np.array(outs[0])
    return logits

examples = [
    ("phish", "URGENT: Update your account now: http://malicious.example/login"),
    ("legit", "Hi Prof. Kim, can we meet Wednesday for the lab update?"),
    ("likely_phish", "Congratulations! You won a prize — click the link to claim.")
]

print("\nSanity testing exported ONNX:")
for label, txt in examples:
    logits = run_onnx(txt)
    print(f"\nExample ({label}): logits shape {logits.shape}, min {logits.min()}, max {logits.max()}")
    probs = stable_softmax(logits)
    print("Probs:", probs)

absmax = float(np.max(np.abs(run_onnx(examples[0][1]))))
print(f"\nMax abs(logit) for sample phish example: {absmax}")

# ---------------------------
# 4) If extreme, patch ONNX by inserting Div node
# ---------------------------
if absmax > THRESHOLD_EXTREME:
    print(f"\nLogits extreme (> {THRESHOLD_EXTREME}). Inserting Div node to divide logits by {TEMP_SCALE}.")
    model_onnx = onnx.load(OUT_ONNX)
    graph = model_onnx.graph
    # output name (assume first output)
    orig_output_name = graph.output[0].name
    # add initializer scalar for scale
    scale_name = "temp_scale_const"
    scale_val = np.array([TEMP_SCALE], dtype=np.float32)
    graph.initializer.append(numpy_helper.from_array(scale_val, name=scale_name))
    # add Div node
    new_out_name = "logits_scaled"
    div_node = helper.make_node(
        "Div",
        inputs=[orig_output_name, scale_name],
        outputs=[new_out_name],
        name="ScaleLogitsByTemp"
    )
    graph.node.append(div_node)
    # redirect graph output to new_out_name
    graph.output[0].name = new_out_name
    # validate & save
    onnx.checker.check_model(model_onnx)
    onnx.save(model_onnx, FIXED_ONNX)
    print("Saved fixed ONNX:", FIXED_ONNX)
    test_path = FIXED_ONNX
else:
    print("\nLogits within normal range — no patch needed.")
    test_path = OUT_ONNX

# ---------------------------
# 5) Test the final model and detect label swap
# ---------------------------
print("\nLoading final model for verification:", test_path)
sess2 = ort.InferenceSession(test_path, providers=["CPUExecutionProvider"])
in_names2 = [i.name for i in sess2.get_inputs()]

def run_and_prob(text):
    toks = tokenizer(text, truncation=True, padding="max_length", max_length=SEQ_LEN, return_tensors="np")
    inputs = {k: v.astype(np.int64) for k, v in toks.items() if k in in_names2}
    outs = sess2.run(None, inputs)
    logits = np.array(outs[0])
    probs = stable_softmax(logits)
    return probs

legit = examples[1][1]
phish = examples[0][1]

legit_probs = run_and_prob(legit)
phish_probs = run_and_prob(phish)
print(f"\nLegit probs: {legit_probs}")
print(f"Phish probs: {phish_probs}")

legit_score = float(legit_probs[0,1])
phish_score = float(phish_probs[0,1])

if legit_score > phish_score:
    print("\n[!] Detected label ordering seems swapped (legit > phish).")
    print("Recommendation: flip class mapping at inference time (use 1 - prob) OR adjust model.config.id2label and re-export.")
else:
    print("\nLabel mapping appears correct (phish > legit).")

print("\nDone. Files created/checked:")
print(" - Re-exported ONNX:", OUT_ONNX)
if os.path.exists(FIXED_ONNX):
    print(" - Patched ONNX:", FIXED_ONNX)
