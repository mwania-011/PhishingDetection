import onnxruntime as ort
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
import time
import logging
from tqdm import tqdm

# --- Configuration ---
ONNX_MODEL_PATH = "sheng_phishing_detector_mobile.onnx"
TOKENIZER_PATH = "./sheng_phishing_detector_mobile" # Use the tokenizer saved with the student model
DATA_PATH = "data/augmented_phishing_dataset.csv"

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("onnx_validation")

def evaluate_onnx_model():
    """Loads the ONNX model and evaluates its performance on the test set."""
    logger.info(f"Loading ONNX model from: {ONNX_MODEL_PATH}")
    try:
        session = ort.InferenceSession(ONNX_MODEL_PATH, providers=['CPUExecutionProvider'])
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    except Exception as e:
        logger.error(f"Failed to load model or tokenizer. Error: {e}")
        return

    # Load and prepare the test dataset
    dataset = load_dataset('csv', data_files=DATA_PATH)['train'].train_test_split(test_size=0.2, seed=42)
    test_dataset = dataset['test']

    predictions = []
    true_labels = []
    inference_times = []

    logger.info("Starting evaluation of the ONNX model on the CPU...")
    for item in tqdm(test_dataset, desc="Evaluating On-Device Model"):
        # Tokenize the input
        inputs = tokenizer(item['text'], return_tensors="np", padding="max_length", truncation=True, max_length=128)
        
        onnx_inputs = {
            'input_ids': inputs['input_ids'],
            'attention_mask': inputs['attention_mask']
        }

        # Measure inference time
        start_time = time.time()
        logits = session.run(None, onnx_inputs)[0]
        end_time = time.time()
        inference_times.append(end_time - start_time)
        
        pred = np.argmax(logits, axis=-1)[0]
        
        predictions.append(pred)
        true_labels.append(item['label'])

    # Calculate final metrics
    avg_inference_ms = (np.mean(inference_times)) * 1000
    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average='weighted')

    print("\n" + "="*50)
    print("      On-Device Model Performance (ONNX CPU)")
    print("="*50)
    print(f"| Metric                | Result      |")
    print(f"|-----------------------|-------------|")
    print(f"| Accuracy              | {accuracy:.4f}      |")
    print(f"| F1-Score (Weighted)   | {f1:.4f}      |")
    print(f"| Avg. Inference (ms)   | {avg_inference_ms:.2f} ms     |")
    print("="*50)

if __name__ == "__main__":
    evaluate_onnx_model()
