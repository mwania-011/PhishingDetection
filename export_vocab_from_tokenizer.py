#!/usr/bin/env python3
"""
export_vocab_from_tokenizer.py

Load tokenizer from your model folder (sheng_phishing_detector_model)
and export a canonical vocab.txt (WordPiece) for on-device tokenizer use.

Usage:
  python export_vocab_from_tokenizer.py \
      --tokenizer_dir sheng_phishing_detector_model \
      --out_vocab vocab.txt
"""

import argparse
from transformers import AutoTokenizer
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--tokenizer_dir", default="sheng_phishing_detector_model", help="Folder with tokenizer files")
parser.add_argument("--out_vocab", default="vocab.txt")
args = parser.parse_args()

tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=False)
# Many tokenizers provide get_vocab()
vocab = tok.get_vocab()
# sort by index
vocab_items = sorted(vocab.items(), key=lambda kv: kv[1])
out_path = Path(args.out_vocab)
with out_path.open("w", encoding="utf-8") as f:
    for token, idx in vocab_items:
        f.write(token + "\n")
print(f"Wrote {len(vocab_items)} tokens to {out_path.resolve()}")
