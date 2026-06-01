import requests
import pandas as pd
from sklearn.metrics import classification_report
from tqdm import tqdm
import logging
import time

# --- Configuration ---
# ***IMPORTANT: Replace with your server's actual IP address if it has changed***
API_URL = "http://117.16.17.169:8001/predict"
DATASET_PATH = "data/korean_phishing_dataset/data/KOR_phishing_data_raw.csv"
RESULTS_FILE = "korean_validation_results.txt"

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("validation")

def run_validation():
    """
    Runs the cross-language validation by sending the full Korean dataset to the live API.
    """
    try:
        df = pd.read_csv(DATASET_PATH, dtype={'index': int, 'content': str, 'class': str})
        logger.info(f"Loaded {len(df)} samples from {DATASET_PATH}")
    except FileNotFoundError:
        logger.error(f"Validation dataset not found at {DATASET_PATH}.")
        return

    true_labels = []
    predicted_labels = []

    logger.info(f"Sending requests to API at {API_URL}...")

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Validating Korean Dataset"):
        text_to_predict = row['content']
        label_from_csv = row['class']

        if label_from_csv == '1' or label_from_csv == 'smishing':
            true_label = 'phishing'
        elif label_from_csv == '0' or label_from_csv == 'normal':
            true_label = 'legitimate'
        else:
            continue

        payload = {"text": str(text_to_predict)}

        try:
            response = requests.post(API_URL, json=payload, timeout=30)
            response.raise_for_status()

            result = response.json()
            api_label = result.get("label")
            
            # ***FIX APPLIED: Map the API's generic labels to our descriptive labels***
            if api_label == "LABEL_1":
                predicted_label = "phishing"
            elif api_label == "LABEL_0":
                predicted_label = "legitimate"
            else:
                predicted_label = "unknown_prediction"

            true_labels.append(true_label)
            predicted_labels.append(predicted_label)

        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed for row {index}. Error: {e}")
            true_labels.append(true_label)
            predicted_labels.append("API_ERROR")
        
        time.sleep(0.01)

    # --- Generate and Save the Classification Report ---
    logger.info("Validation complete. Generating report...")

    expected_labels = sorted(list(set(true_labels)))
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=expected_labels,
        zero_division=0
    )

    print("\n--- Korean Dialect Validation Results ---")
    print(report)

    try:
        with open(RESULTS_FILE, "w") as f:
            f.write("--- Korean Dialect Validation Results ---\n")
            f.write(f"API Endpoint: {API_URL}\n")
            f.write(f"Dataset: {DATASET_PATH}\n\n")
            f.write(report)
        logger.info(f"Results saved to {RESULTS_FILE}")
    except IOError as e:
        logger.error(f"Could not write results to file: {e}")


if __name__ == "__main__":
    run_validation()

