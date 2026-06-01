#!/usr/bin/env python3
import requests
import pandas as pd
from sklearn.metrics import classification_report
from tqdm import tqdm
import logging
import time
import os
import sys

# --- Config ---
API_URL = "http://117.16.17.169:8001/predict"
DATA_PATH = "data/turkish_phishing_dataset/T-SMS.csv"
TEXT_COL = "Message"
LABEL_COL = "GroupText"
PHISHING_LABEL = "Spam"    # value in CSV that means phishing
LEGIT_LABEL = "Normal"     # value in CSV that means legitimate
SLEEP_BETWEEN = 0.03       # seconds between API calls (safe default)

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("validate_turkish")

def load_dataset(path):
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        sys.exit(1)
    # file is semicolon separated with header (from your sample)
    df = pd.read_csv(path, sep=';', encoding='utf-8', engine='python', keep_default_na=False)
    return df

def main():
    logger.info("Loading Turkish dataset...")
    df = load_dataset(DATA_PATH)
    logger.info(f"Loaded {len(df)} rows from {DATA_PATH}")

    # Quick sanity check for columns
    if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
        logger.error(f"Expected columns not found. Columns present: {df.columns.tolist()}")
        sys.exit(1)

    true_labels = []
    pred_labels = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Validating Turkish"):
        text = str(row[TEXT_COL]).strip()
        label_raw = str(row[LABEL_COL]).strip()

        if label_raw == PHISHING_LABEL:
            true = "phishing"
        elif label_raw == LEGIT_LABEL:
            true = "legitimate"
        else:
            skipped += 1
            continue

        payload = {"text": text}
        try:
            resp = requests.post(API_URL, json=payload, timeout=30)
            resp.raise_for_status()
            j = resp.json()
            api_label = j.get("label")
            pred = "phishing" if api_label == "LABEL_1" else "legitimate"
            true_labels.append(true)
            pred_labels.append(pred)
        except requests.exceptions.RequestException as e:
            logger.warning(f"API error for sample: {e}")
            continue

        time.sleep(SLEEP_BETWEEN)

    if not true_labels:
        logger.error("No samples were processed successfully. Exiting.")
        sys.exit(1)

    report = classification_report(true_labels, pred_labels, zero_division=0)
    print("\n" + "="*60)
    print("Validation Results — Turkish")
    print("="*60)
    print(report)
    print(f"Total rows: {len(df)}, Processed: {len(true_labels)}, Skipped (unknown label): {skipped}")

    # Save results
    out_path = "turkish_validation_results.txt"
    try:
        with open(out_path, "w") as f:
            f.write("Validation Results — Turkish\n\n")
            f.write(report)
            f.write(f"\nTotal rows: {len(df)}, Processed: {len(true_labels)}, Skipped (unknown label): {skipped}\n")
        logger.info(f"Saved report to {out_path}")
    except Exception as e:
        logger.error(f"Could not write results file: {e}")

if __name__ == "__main__":
    main()
