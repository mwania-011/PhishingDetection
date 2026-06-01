import os
import sys
import logging
import pandas as pd
import torch

# ---------------------------
# Force single GPU and avoid NCCL issues
# ---------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # only GPU 0
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.cuda.empty_cache()

# ---------------------------
# Logging
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------
# Config
# ---------------------------
DATA_PATH = "data/augmented_phishing_dataset.csv"
MODEL_NAME = "xlm-roberta-base"
OUTPUT_DIR = "./results"
FINAL_MODEL_PATH = "./sheng_phishing_detector_model"
BATCH_SIZE = 8
NUM_EPOCHS = 5
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 100

# ---------------------------
# Device
# ---------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")

# ---------------------------
# Load dataset
# ---------------------------
if not os.path.exists(DATA_PATH):
    logger.error(f"Data file not found: {DATA_PATH}")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
if "text" not in df.columns or "label" not in df.columns:
    logger.error("CSV must contain 'text' and 'label' columns.")
    sys.exit(1)

df["label"] = df["label"].astype(int)
from datasets import Dataset, ClassLabel
dataset = Dataset.from_pandas(df)
logger.info(f"Loaded dataset with {len(dataset)} examples from {DATA_PATH}")

# ---------------------------
# Tokenizer & Model
# ---------------------------
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

logger.info(f"Loading tokenizer and model for '{MODEL_NAME}'...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.to(DEVICE)

# ---------------------------
# Tokenize dataset
# ---------------------------
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH
    )

logger.info("Tokenizing dataset...")
tokenized = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=[c for c in dataset.column_names if c not in ("text", "label")]
)

# ---------------------------
# Cast label to ClassLabel
# ---------------------------
try:
    class_label_feature = ClassLabel(num_classes=2, names=["legitimate", "phishing"])
    tokenized = tokenized.cast_column("label", class_label_feature)
    logger.info("Casted 'label' to ClassLabel for stratification.")
except Exception as e:
    logger.warning(f"Could not cast label to ClassLabel: {e}")

# ---------------------------
# Split dataset
# ---------------------------
try:
    split = tokenized.train_test_split(test_size=0.2, stratify_by_column="label")
except TypeError:
    split = tokenized.train_test_split(test_size=0.2)
    logger.warning("train_test_split stratify_by_column unsupported — doing random split instead.")

train_dataset = split["train"]
eval_dataset = split["test"]
logger.info(f"Data split into {len(train_dataset)} train and {len(eval_dataset)} eval examples.")

# ---------------------------
# Metrics
# ---------------------------
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "f1": f1, "precision": prec, "recall": rec}

# ---------------------------
# TrainingArguments (legacy)
# ---------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    logging_dir="./logs",
    logging_steps=LOGGING_STEPS,
    fp16=torch.cuda.is_available(),  # mixed precision if GPU
    do_train=True,
    do_eval=True,
)

# ---------------------------
# Trainer
# ---------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# ---------------------------
# Train & Evaluate
# ---------------------------
if __name__ == "__main__":
    logger.info("Starting training...")
    trainer.train()

    logger.info("Training complete. Saving final model...")
    trainer.save_model(FINAL_MODEL_PATH)
    logger.info(f"Model saved to {FINAL_MODEL_PATH}")

    logger.info("Running final evaluation...")
    results = trainer.evaluate()
    logger.info("Final evaluation results:")
    for k, v in results.items():
        logger.info(f" {k}: {v}")

