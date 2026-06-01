#!/usr/bin/env python3
import requests
import pandas as pd
from sklearn.metrics import classification_report
from tqdm import tqdm
import logging
import time
import os

# --- Configuration ---
API_URL = "http://117.16.17.169:8001/predict"
RESULTS_FILE = "multilingual_validation_results.txt"

# --- Dataset Definitions ---
# Each dataset: language, path, text column, label column, phishing/legitimate labels
DATASETS = [
    {
        "language": "Korean",
        "path": "data/korean_phishing_dataset/data/KOR_phishing_data_raw.csv",
        "text_col": "content",
        "label_col": "class",
        "phishing_label": "1",
        "legitimate_label": "0"
    },
    {
        "language": "Spanish",
        "path": "data/spanish_sms_phishing.csv",
        "text_col": "message",
        "label_col": "label",
        "phishing_label": "spam",
        "legitimate_label": "ham"
    },
    {
        "language": "Turkish",
        "path": "data/turkish_phishing_dataset/T-SMS.csv",
        "text_col": "text",
        "label_col": "label",
        "phishing_label": "spam",
        "legitimate_label": "ham"
    }
]

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("validation")

def run_single_validation(config):
    """Runs validation for a single language based on its config."""
    logger.info(f"--- Starting Validation for: {config['language']} ---")
    try:
        if config['language'] == 'Spanish':
            # UCI dataset: tab-separated usually; fallback to comma
            try:
                df = pd.read_csv(
                    config['path'],
                    sep='\t',
                    header=None,
                    names=[config['label_col'], config['text_col']],
                    encoding='latin-1'
                )
            except Exception:
                df = pd.read_csv(
                    config['path'],
                    sep=',',
                    header=None,
                    names=[config['label_col'], config['text_col']],
                    encoding='latin-1'
                )
        else:
            df = pd.read_csv(config['path'])
        
        logger.info(f"Loaded {len(df)} samples from {config['path']}")
    except FileNotFoundError:
        logger.error(f"Validation dataset not found at {config['path']}.")
        return None
    except Exception as e:
        logger.error(f"Error loading dataset {config['path']}: {e}")
        return None

    true_labels = []
    predicted_labels = []

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc=f"Validating {config['language']}"):
        text_to_predict = row[config['text_col']]
        label_from_csv = str(row[config['label_col']]).strip()

        if label_from_csv == str(config['phishing_label']):
            true_label = 'phishing'
        elif label_from_csv == str(config['legitimate_label']):
            true_label = 'legitimate'
        else:
            continue  # skip unknown labels

        payload = {"text": str(text_to_predict)}
        
        try:
            response = requests.post(API_URL, json=payload, timeout=30)
            response.raise_for_status()
            result = response.json()
            api_label = result.get("label")
            
            if api_label == "LABEL_1":
                predicted_label = "phishing"
            else:
                predicted_label = "legitimate"

            true_labels.append(true_label)
            predicted_labels.append(predicted_label)
        except requests.exceptions.RequestException as e:
            logger.warning(f"API request failed for row {index}: {e}")
            continue

        time.sleep(0.05)  # safer delay between requests

    if not true_labels:
        logger.warning(f"No valid samples processed for {config['language']}. Skipping report.")
        return None

    return classification_report(true_labels, predicted_labels, zero_division=0)

# --- Main Execution ---
if __name__ == "__main__":
    full_report = ""
    for config in DATASETS:
        report = run_single_validation(config)
        if report:
            section = f"\n{'='*50}\n--- Validation Results for: {config['language']} ---\n{'='*50}\n{report}\n"
            print(section)
            full_report += section

    # Write full report to file
    try:
        with open(RESULTS_FILE, "w") as f:
            f.write("--- MULTILINGUAL VALIDATION REPORT ---\n")
            f.write(full_report)
        logger.info(f"Full multilingual report saved to {RESULTS_FILE}")
    except IOError as e:
        logger.error(f"Could not write full report to file: {e}")
