#!/usr/bin/env python3
"""
plot_ig_heatmap.py
Compute Integrated Gradients token attributions for a given input text
and plot a horizontal heatmap with token labels and colorbar.

Usage:
    python plot_ig_heatmap.py
"""

from typing import Tuple
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import IntegratedGradients

# -------------------------
# User settings
MODEL_PATH = "./sheng_phishing_detector_model"  # path to your saved model
TEXT = "Manze kuna link ya kuchukua loan ya 10K bila ID, click hapa!"  # text to explain
TARGET_CLASS = 1  # set to the class index you want to explain (e.g., phishing=1)
OUTPUT_PNG = "figure2_heatmap.png"
MAX_LEN = 128
# -------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

# Helper to get embeddings module (works for XLM-Roberta/Roberta-based models)
def get_embedding_module(model):
    # try common names
    for attr in ["roberta", "base_model", "transformer"]:
        if hasattr(model, attr):
            base = getattr(model, attr)
            if hasattr(base, "embeddings") and hasattr(base.embeddings, "word_embeddings"):
                return base.embeddings.word_embeddings
    # fallback to top-level
    if hasattr(model, "embeddings") and hasattr(model.embeddings, "word_embeddings"):
        return model.embeddings.word_embeddings
    raise RuntimeError("Couldn't find embedding module on the model.")

emb_module = get_embedding_module(model)

# Forward function that accepts inputs_embeds (for Captum)
def forward_with_embeds(inputs_embeds: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    inputs_embeds: (1, seq_len, embed_dim)
    attention_mask: (1, seq_len)
    returns: logits (1, num_classes)
    """
    # We call the underlying model with inputs_embeds
    outputs = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
    logits = outputs.logits
    return logits

# Tokenize text
encoding = tokenizer(
    TEXT,
    max_length=MAX_LEN,
    padding="max_length",
    truncation=True,
    return_tensors="pt",
    add_special_tokens=True,
)
input_ids = encoding["input_ids"].to(device)           # (1, seq_len)
attention_mask = encoding["attention_mask"].to(device) # (1, seq_len)

# create inputs_embeds from embedding module
with torch.no_grad():
    inputs_embeds = emb_module(input_ids)  # (1, seq_len, embed_dim)

# Captum expects a function that maps inputs to the scalar output we want to explain.
# We'll explain the logit for TARGET_CLASS.
def captum_forward(inputs_embeds, attention_mask):
    logits = forward_with_embeds(inputs_embeds, attention_mask)
    # return logits[:, target] as a single-output tensor
    return logits[:, TARGET_CLASS]

# Initialize Integrated Gradients
ig = IntegratedGradients(captum_forward)

# Baseline: zeros (embedding-space baseline)
baseline = torch.zeros_like(inputs_embeds).to(device)

# Compute attributions (embedding-level). additional_forward_args carries attention_mask
attributions, delta = ig.attribute(
    inputs=inputs_embeds,
    baselines=baseline,
    additional_forward_args=(attention_mask,),
    return_convergence_delta=True,
    n_steps=50,
)

# attributions shape: (1, seq_len, embed_dim). Sum across embedding dim -> token importances
token_attributions = attributions.sum(dim=-1).squeeze(0).cpu().detach().numpy()  # (seq_len,)

# reconstruct token strings (use tokenizer.convert_ids_to_tokens)
tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())

# Truncate to actual tokens using attention_mask
mask = attention_mask.squeeze(0).cpu().numpy().astype(bool)
tokens = [t for t, m in zip(tokens, mask) if m]
token_attributions = token_attributions[mask]

# Optional: normalize attributions for color scaling
# Keep absolute range for colorbar centering
max_abs = max(np.max(token_attributions), -np.min(token_attributions), 1e-8)
norm_attributions = token_attributions / max_abs  # in [-1,1]

# Plot heatmap: one-row image with tokens labeled on x-axis
plt.figure(figsize=(max(8, 0.6 * len(tokens)), 2.8))
ax = plt.gca()

# Create a 2D array (1 x n_tokens) for imshow
heatmap = norm_attributions.reshape(1, -1)
cmap = plt.cm.seismic  # blue = negative, red = positive

im = ax.imshow(heatmap, aspect="auto", cmap=cmap, vmin=-1, vmax=1)

# Show token labels below heatmap
ax.set_xticks(np.arange(len(tokens)))
ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=10)
ax.set_yticks([])  # empty y-axis

# Add colorbar
cbar = plt.colorbar(im, orientation="horizontal", pad=0.25, fraction=0.06)
cbar.set_label("Normalized Integrated Gradients Attribution", fontsize=10)
cbar.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
cbar.set_ticklabels([f"{-max_abs:.2f}", f"{-max_abs/2:.2f}", "0.00", f"{max_abs/2:.2f}", f"{max_abs:.2f}"])

# Title and caption
plt.title("Integrated Gradients Token Attributions\n" + TEXT, fontsize=12)
plt.tight_layout()

# Save figure
plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
print(f"Saved heatmap to {OUTPUT_PNG}")

# Also print tokens and raw attribution scores (helpful for the paper)
print("\nToken attributions (raw values):")
for t, s in zip(tokens, token_attributions):
    print(f"{t:12} : {s:.4f}")

# Show the figure (optional)
plt.show()
