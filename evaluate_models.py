import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import time
import os
import logging
import numpy as np
from tqdm import tqdm

# --- Configuration ---
TEACHER_MODEL_PATH = "./sheng_phishing_detector_model"
STUDENT_MODEL_PATH = "./sheng_phishing_detector_mobile"
DATA_PATH = "data/augmented_phishing_dataset.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EVAL_BATCH_SIZE = 32 # Use a batch size for more realistic speed measurement

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("evaluation")

def get_model_size_mb(model_path):
    """Calculates the size of a model directory in MB."""
    total_size = 0
    for dirpath, _, filenames in os.walk(model_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total_size += os.path.getsize(fp)
    return total_size / (1024 * 1024)

def evaluate_model_batched(model, tokenizer, test_dataset):
    """Evaluates a model on a test set using batched inference for accurate speed measurement."""
    model.to(DEVICE)
    model.eval()

    # Create a dataloader for batching
    def collate_fn(batch):
        texts = [item['text'] for item in batch]
        labels = [item['label'] for item in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
        return inputs, torch.tensor(labels)

    dataloader = DataLoader(test_dataset, batch_size=EVAL_BATCH_SIZE, collate_fn=collate_fn)

    predictions = []
    true_labels = []
    
    total_time = 0
    for inputs, labels in tqdm(dataloader, desc="Evaluating"):
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        start_time = time.time()
        with torch.no_grad():
            logits = model(**inputs).logits
        end_time = time.time()
        
        total_time += (end_time - start_time)
        
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        predictions.extend(preds)
        true_labels.extend(labels.cpu().numpy())

    avg_inference_time_ms = (total_time / len(test_dataset)) * 1000

    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(true_labels, predictions, average='weighted')
    precision = precision_score(true_labels, predictions, average='weighted')
    recall = recall_score(true_labels, predictions, average='weighted')

    return {
        "accuracy": accuracy,
        "f1_score": f1,
        "precision": precision,
        "recall": recall,
        "avg_inference_ms": avg_inference_time_ms
    }

# --- Main Evaluation ---
if __name__ == "__main__":
    # Load dataset
    dataset = load_dataset('csv', data_files=DATA_PATH)['train'].train_test_split(test_size=0.2, seed=42)
    test_dataset = dataset['test']

    # --- Evaluate Teacher Model ---
    logger.info(f"--- Evaluating Teacher Model: {TEACHER_MODEL_PATH} ---")
    teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_PATH)
    teacher_model = AutoModelForSequenceClassification.from_pretrained(TEACHER_MODEL_PATH)
    teacher_results = evaluate_model_batched(teacher_model, teacher_tokenizer, test_dataset)
    teacher_size_mb = get_model_size_mb(TEACHER_MODEL_PATH)

    # --- Evaluate Student Model ---
    logger.info(f"--- Evaluating Student Model: {STUDENT_MODEL_PATH} ---")
    student_tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_PATH)
    student_model = AutoModelForSequenceClassification.from_pretrained(STUDENT_MODEL_PATH)
    student_results = evaluate_model_batched(student_model, student_tokenizer, test_dataset)
    student_size_mb = get_model_size_mb(STUDENT_MODEL_PATH)

    # --- Print Results Table ---
    print("\n" + "="*50)
    print("      Teacher vs. Student Model Comparison (Batched)")
    print("="*50)
    print(f"| Metric                | Teacher (XLM-RoBERTa) | Student (MobileBERT) |")
    print(f"|-----------------------|-----------------------|----------------------|")
    print(f"| Accuracy              | {teacher_results['accuracy']:.4f}                  | {student_results['accuracy']:.4f}                 |")
    print(f"| F1-Score (Weighted)   | {teacher_results['f1_score']:.4f}                  | {student_results['f1_score']:.4f}                 |")
    print(f"| Model Size (MB)       | {teacher_size_mb:.2f} MB              | {student_size_mb:.2f} MB               |")
    print(f"| Avg. Inference (ms)   | {teacher_results['avg_inference_ms']:.2f} ms               | {student_results['avg_inference_ms']:.2f} ms                |")
    print("="*50)

