#!/usr/bin/env python3
"""
fix_and_test_onnx_model.py
--------------------------------------------------
1. Loads your existing ONNX model.
2. Detects extreme logit magnitudes and rescales them.
3. Optionally patches the ONNX graph to divide logits by a scale factor.
4. Runs inference tests with stable softmax and readable output.
--------------------------------------------------
Usage:
  python fix_and_test_onnx_model.py
"""

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from transformers import AutoTokenizer

MODEL_PATH = "mobilebert_phishing.onnx"
FIXED_MODEL_PATH = "mobilebert_phishing_fixed.onnx"
TOKENIZER_NAME = "google/mobilebert-uncased"
MAX_LEN = 128
TEMP_SCALE = 1e6  # divide logits by this value if magnitudes are huge
THRESHOLD_EXTREME = 1e5  # consider |logit| > this as "extreme"

# ------------------------------------------------------------
# Utility: stable softmax
# ------------------------------------------------------------
def stable_softmax(x):
    x = np.array(x)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    s = e / np.clip(e.sum(axis=-1, keepdims=True), 1e-12, None)
    return s


# ------------------------------------------------------------
# Step 1. Load and run original ONNX model
# ------------------------------------------------------------
print(f"Loading original model: {MODEL_PATH}")
sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
input_names = [i.name for i in sess.get_inputs()]
output_names = [o.name for o in sess.get_outputs()]
print("Inputs :", input_names)
print("Outputs:", output_names)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

examples = [
    "Congratulations! You won a prize — click the link to claim.",
    "Hi Prof. Kim, can we meet Wednesday for the lab update?",
    "URGENT: Update your account now: http://malicious.example/login"
]

def preprocess(text):
    toks = tokenizer(text, truncation=True, padding="max_length", max_length=MAX_LEN, return_tensors="np")
    return {k: v.astype(np.int64) for k, v in toks.items() if k in input_names}

def run_model(session, text):
    inputs = preprocess(text)
    outs = session.run(None, inputs)
    return np.array(outs[0])

# Test one example to inspect logits
sample_logits = run_model(sess, examples[0])
absmax = float(np.max(np.abs(sample_logits)))
print(f"Sample logits absmax = {absmax}")

# ------------------------------------------------------------
# Step 2. If logits are extreme, patch ONNX graph
# ------------------------------------------------------------
if absmax > THRESHOLD_EXTREME:
    print(f"[!] Logits are extremely large (>|{THRESHOLD_EXTREME}|). "
          f"Applying scaling factor 1/{TEMP_SCALE} inside ONNX graph...")

    # Load ONNX model
    model = onnx.load(MODEL_PATH)
    graph = model.graph

    # Original output node name (usually "logits")
    out_name = graph.output[0].name

    # Create a constant node for the scale
    scale_name = "temperature_scale"
    scale_value = np.array([TEMP_SCALE], dtype=np.float32)
    scale_initializer = numpy_helper.from_array(scale_value, name=scale_name)
    graph.initializer.append(scale_initializer)

    # Insert Div node: logits_fixed = logits / TEMP_SCALE
    div_out_name = "logits_fixed"
    div_node = helper.make_node(
        "Div",
        inputs=[out_name, scale_name],
        outputs=[div_out_name],
        name="DivideByTempScale"
    )
    graph.node.append(div_node)

    # Redirect model output to the new node
    graph.output[0].name = div_out_name

    # Save new ONNX model
    onnx.checker.check_model(model)
    onnx.save(model, FIXED_MODEL_PATH)
    print(f"Saved patched model → {FIXED_MODEL_PATH}")
    test_model_path = FIXED_MODEL_PATH
else:
    print("Logit magnitudes look normal. Skipping patch.")
    test_model_path = MODEL_PATH

# ------------------------------------------------------------
# Step 3. Run sanity tests on the (possibly fixed) model
# ------------------------------------------------------------
sess2 = ort.InferenceSession(test_model_path, providers=["CPUExecutionProvider"])

def predict_proba(text):
    logits = run_model(sess2, text)
    probs = stable_softmax(logits)
    # Heuristic: if class1 prob ~ 1 for legit text, swap
    phish_prob = probs[0, 1]
    return float(phish_prob), probs

print("\n=== Sanity Tests ===")
for text in examples:
    prob, probs = predict_proba(text)
    print(f"\nText: {text}\nLogits: {probs}\nPhishing probability (class1): {prob:.4f}")

# ------------------------------------------------------------
# Step 4. Check if label order seems inverted
# ------------------------------------------------------------
legit_score, _ = predict_proba(examples[1])
phish_score, _ = predict_proba(examples[2])

if legit_score > phish_score:
    print("\n[!] Warning: Legitimate message has higher phishing score → label order likely swapped.")
    print("You can flip class mapping (use 1 - prob) in your inference code.")
else:
    print("\nLabel order seems correct (phishing class1 > legit class0).")

print("\nAll done.")
