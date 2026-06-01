import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
import pandas as pd
import logging

# --- Configuration ---
DATA_PATH = "data/augmented_phishing_dataset.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DISTILBERT_MODEL = "distilbert-base-uncased"
OUR_MODEL_PATH = "./sheng_phishing_detector_model"

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("baselines")

# --- Load Data ---
df = pd.read_csv(DATA_PATH)
df['label'] = df['label'].astype(int)  # ensure labels are integers
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

# --- 1. SVM Baseline ---
logger.info("--- Evaluating SVM Baseline ---")
vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_df['text'])
X_test = vectorizer.transform(test_df['text'])

svm = LinearSVC(dual=False)
svm.fit(X_train, train_df['label'])
svm_preds = svm.predict(X_test)

svm_accuracy = accuracy_score(test_df['label'], svm_preds)
svm_f1 = f1_score(test_df['label'], svm_preds, average='weighted')
logger.info(f"SVM Results: Accuracy={svm_accuracy:.4f}, F1-Score={svm_f1:.4f}")

# --- 2. DistilBERT Baseline ---
logger.info("\n--- Evaluating DistilBERT Baseline ---")

# Create HF Dataset objects from pandas
train_dataset_raw = Dataset.from_pandas(train_df.reset_index(drop=True))
test_dataset_raw = Dataset.from_pandas(test_df.reset_index(drop=True))

tokenizer_distil = AutoTokenizer.from_pretrained(DISTILBERT_MODEL)
model_distil = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_MODEL, num_labels=2).to(DEVICE)

def tokenize(batch):
    return tokenizer_distil(batch['text'], padding='max_length', truncation=True, max_length=128)

train_dataset = train_dataset_raw.map(tokenize, batched=True, remove_columns=[c for c in train_dataset_raw.column_names if c not in ('text','label')])
test_dataset = test_dataset_raw.map(tokenize, batched=True, remove_columns=[c for c in test_dataset_raw.column_names if c not in ('text','label')])

train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

training_args = TrainingArguments(
    output_dir='./distilbert_results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    learning_rate=5e-5,
    report_to="none",
    save_strategy="no",
)

trainer = Trainer(
    model=model_distil,
    args=training_args,
    train_dataset=train_dataset,
)

trainer.train()

distil_pred_out = trainer.predict(test_dataset)
distil_preds = distil_pred_out.predictions.argmax(axis=1)

distil_accuracy = accuracy_score(test_df['label'].values, distil_preds)
distil_f1 = f1_score(test_df['label'].values, distil_preds, average='weighted')
logger.info(f"DistilBERT Results: Accuracy={distil_accuracy:.4f}, F1-Score={distil_f1:.4f}")

# --- 3. Our Model (XLM-RoBERTa) ---
logger.info("\n--- Evaluating Our Model (XLM-RoBERTa) ---")

tokenizer_our = AutoTokenizer.from_pretrained(OUR_MODEL_PATH)
model_our = AutoModelForSequenceClassification.from_pretrained(OUR_MODEL_PATH, num_labels=2).to(DEVICE)

def tokenize_our(batch):
    return tokenizer_our(batch['text'], padding='max_length', truncation=True, max_length=128)

test_dataset_our = test_dataset_raw.map(tokenize_our, batched=True, remove_columns=[c for c in test_dataset_raw.column_names if c not in ('text','label')])
test_dataset_our.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

eval_args = TrainingArguments(output_dir='./our_model_eval', per_device_eval_batch_size=16, report_to="none", save_strategy="no")
our_trainer = Trainer(model=model_our, args=eval_args)

our_pred_out = our_trainer.predict(test_dataset_our)
our_preds = our_pred_out.predictions.argmax(axis=1)

our_accuracy = accuracy_score(test_df['label'].values, our_preds)
our_f1 = f1_score(test_df['label'].values, our_preds, average='weighted')
logger.info(f"Our Model Results: Accuracy={our_accuracy:.4f}, F1-Score={our_f1:.4f}")

# --- Print Final Table ---
print("\n" + "="*50)
print("      Baseline Model Comparison Results")
print("="*50)
print(f"| Model                 | Accuracy | F1-Score (Weighted) |")
print(f"|-----------------------|----------|---------------------|")
print(f"| SVM (TF-IDF)          | {svm_accuracy:.4f}   | {svm_f1:.4f}              |")
print(f"| DistilBERT            | {distil_accuracy:.4f}   | {distil_f1:.4f}              |")
print(f"| Our Model (XLM-RoBERTa) | {our_accuracy:.4f}   | {our_f1:.4f}              |")
print("="*50)
