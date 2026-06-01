import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import load_dataset
import logging
import os

# --- Configuration ---
TEACHER_MODEL_PATH = "./sheng_phishing_detector_model"
STUDENT_MODEL_NAME = "google/mobilebert-uncased"
DATA_PATH = "data/augmented_phishing_dataset.csv"
DISTILLED_MODEL_OUTPUT_PATH = "./sheng_phishing_detector_mobile"
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TEACHER_LOGITS_TRAIN_PT = "./teacher_logits_train.pt"
TEACHER_LOGITS_EVAL_PT = "./teacher_logits_eval.pt"

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("distillation")

# --- Load Models and Tokenizer ---
logger.info(f"Using device: {DEVICE}")
logger.info(f"Loading teacher model from: {TEACHER_MODEL_PATH}")
teacher_model = AutoModelForSequenceClassification.from_pretrained(TEACHER_MODEL_PATH)

logger.info(f"Loading student model architecture: {STUDENT_MODEL_NAME}")
student_model = AutoModelForSequenceClassification.from_pretrained(STUDENT_MODEL_NAME, num_labels=2)

logger.info("Using teacher's tokenizer as the unified tokenizer.")
tokenizer = AutoTokenizer.from_pretrained(TEACHER_MODEL_PATH)
student_model.resize_token_embeddings(len(tokenizer))  # adapt embeddings

# --- Load and Prepare Dataset ---
logger.info("Loading and tokenizing dataset...")
dataset = load_dataset('csv', data_files=DATA_PATH)['train'].train_test_split(test_size=0.2, seed=42)

def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)

tokenized_datasets = dataset.map(tokenize_function, batched=True)
train_dataset = tokenized_datasets['train']
eval_dataset = tokenized_datasets['test']

# --- Utility: convert tensor to python list ---
def tensor_to_pylist(tensor):
    return tensor.detach().cpu().tolist()

# --- Compute teacher logits robustly ---
from torch.utils.data import DataLoader

def compute_teacher_logits(dataset_split, batch_size=32, out_path=None):
    """
    Compute teacher logits for a datasets.Dataset split, return Python list (N x C).
    Ensures consistent order and tensor shapes.
    """
    input_cols = [c for c in ("input_ids", "attention_mask", "token_type_ids") if c in dataset_split.column_names]
    if not input_cols:
        raise RuntimeError(f"No transformer input columns found in dataset. Columns: {dataset_split.column_names}")

    dataset_split.set_format(type="torch", columns=input_cols)
    dataloader = DataLoader(dataset_split, batch_size=batch_size, shuffle=False)

    all_logits = []
    teacher_model.to(DEVICE)
    teacher_model.eval()
    with torch.no_grad():
        for batch in dataloader:
            inputs = {k: batch[k].to(DEVICE) for k in input_cols}
            outputs = teacher_model(**inputs)
            all_logits.append(outputs.logits.detach().cpu())

    dataset_split.reset_format()
    all_logits = torch.cat(all_logits, dim=0)

    if all_logits.shape[0] != len(dataset_split):
        raise ValueError(f"Computed logits rows ({all_logits.shape[0]}) != dataset rows ({len(dataset_split)})")

    if out_path:
        torch.save(all_logits, out_path)
        logger.info(f"Saved teacher logits to: {out_path}")

    return tensor_to_pylist(all_logits)

# --- Precompute teacher logits ---
logger.info(f"Precomputing teacher logits -> {TEACHER_LOGITS_TRAIN_PT} (train)")
teacher_logits_train_list = compute_teacher_logits(train_dataset, batch_size=32, out_path=TEACHER_LOGITS_TRAIN_PT)

logger.info(f"Precomputing teacher logits -> {TEACHER_LOGITS_EVAL_PT} (eval)")
teacher_logits_eval_list = compute_teacher_logits(eval_dataset, batch_size=128, out_path=TEACHER_LOGITS_EVAL_PT)

logger.info("Adding teacher logits as dataset column (python list)...")
train_dataset = train_dataset.add_column("teacher_logits", teacher_logits_train_list)
eval_dataset = eval_dataset.add_column("teacher_logits", teacher_logits_eval_list)

# --- Custom Trainer for Distillation ---
class DistillationTrainer(Trainer):
    def __init__(self, *args, teacher_model, distillation_alpha=0.5, distillation_temp=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher = teacher_model
        self.teacher.to(self.args.device)
        self.teacher.eval()
        self.alpha = distillation_alpha
        self.temperature = distillation_temp

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # <-- add **kwargs
        # Student forward pass
        student_outputs = model(**inputs)
        student_loss = student_outputs.loss
        
        # Teacher forward pass (with no gradients)
        with torch.no_grad():
            teacher_outputs = self.teacher(**inputs)
            teacher_logits = teacher_outputs.logits

        # Calculate distillation loss (KL Divergence)
        distillation_loss = nn.KLDivLoss(reduction="batchmean")(
            F.log_softmax(student_outputs.logits / self.temperature, dim=-1),
            F.softmax(teacher_logits / self.temperature, dim=-1)
        ) * (self.temperature ** 2)
        
        # Combine the student's own loss with the distillation loss
        loss = (1. - self.alpha) * student_loss + self.alpha * distillation_loss
        
        return (loss, student_outputs) if return_outputs else loss

# --- Training Arguments ---
training_args = TrainingArguments(
    output_dir="./distillation_results",
    num_train_epochs=5,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_steps=100,
    fp16=False,
    # remove unsupported args for older versions:
    # evaluation_strategy="epoch",
    # save_strategy="epoch",
    # load_best_model_at_end=True,
    report_to="none",
)

# --- Initialize and Run Trainer ---
distiller = DistillationTrainer(
    model=student_model,
    args=training_args,
    teacher_model=teacher_model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)

logger.info("Starting knowledge distillation...")
distiller.train()

# --- Save the Final Distilled Model ---
logger.info(f"Saving the best distilled model to: {DISTILLED_MODEL_OUTPUT_PATH}")
distiller.save_model(DISTILLED_MODEL_OUTPUT_PATH)
tokenizer.save_pretrained(DISTILLED_MODEL_OUTPUT_PATH)

logger.info("Knowledge distillation complete.")

