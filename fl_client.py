import flwr as fl
import torch
import os
import argparse
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset, ClassLabel
import pandas as pd
from collections import OrderedDict

# --- Configuration ---
MODEL_PATH = "./sheng_phishing_detector_model"
DATA_PATH = "data/augmented_phishing_dataset.csv"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Argument Parsing ---
def parse_args():
    """Parses command-line arguments for the client."""
    parser = argparse.ArgumentParser(description="Flower Phishing Client")
    parser.add_argument("--client-id", type=int, required=True, help="A unique ID for this client")
    return parser.parse_args()

# --- Data Loading and Partitioning ---
def load_data(client_id):
    """Loads a unique partition of the dataset for a given client."""
    df = pd.read_csv(DATA_PATH)
    
    # Exclude the server's 10% test set to avoid data leakage
    client_data_df = df.iloc[:int(len(df)*0.9)]

    # Simple partitioning logic for 2 clients
    partition_size = len(client_data_df) // 2
    start = client_id * partition_size
    end = start + partition_size
    
    client_df = client_data_df.iloc[start:end]

    # Split the client's partition into its own train and test sets
    train_df = client_df.sample(frac=0.8, random_state=42)
    test_df = client_df.drop(train_df.index)

    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)
    
    return train_dataset, test_dataset

# --- Flower Client Definition ---
class PhishingClient(fl.client.NumPyClient):
    """Defines the federated learning client's behavior."""
    def __init__(self, model, tokenizer, train_dataset, test_dataset, client_id):
        self.model = model
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.client_id = client_id
        
        # Pre-tokenize the datasets
        self.train_dataset = self.train_dataset.map(self.tokenize_function, batched=True)
        self.test_dataset = self.test_dataset.map(self.tokenize_function, batched=True)

    def tokenize_function(self, examples):
        return self.tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    def get_parameters(self, config):
        """Returns the current local model parameters."""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        """Updates the local model with parameters from the server."""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """Trains the local model."""
        self.set_parameters(parameters)
        
        training_args = TrainingArguments(
            output_dir=f"./client_{self.client_id}_results",
            num_train_epochs=1, # Train for one epoch on local data
            per_device_train_batch_size=8,
            report_to="none" # Disable external reporting for simulation
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
        )
        trainer.train()
        return self.get_parameters(config={}), len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        """Evaluates the local model."""
        self.set_parameters(parameters)
        
        eval_args = TrainingArguments(
            output_dir=f"./client_{self.client_id}_eval",
            per_device_eval_batch_size=8,
            report_to="none"
        )

        trainer = Trainer(
            model=self.model,
            args=eval_args,
            eval_dataset=self.test_dataset,
            compute_metrics=compute_metrics
        )
        
        results = trainer.evaluate()
        return results["eval_loss"], len(self.test_dataset), {"accuracy": results["eval_accuracy"]}

def compute_metrics(p):
    """Computes accuracy for evaluation."""
    from sklearn.metrics import accuracy_score
    preds = p.predictions.argmax(-1)
    acc = accuracy_score(p.label_ids, preds)
    return {"accuracy": acc}

# --- Main Client Execution ---
if __name__ == "__main__":
    args = parse_args()
    
    # Configure logging to a client-specific file
    log_file = f"client_{args.client_id}.log"
    logging.basicConfig(filename=log_file, level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print(f"Starting Client {args.client_id}")
    logging.info(f"Starting Client {args.client_id}")

    # Load the base model and tokenizer from the local fine-tuned path
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    
    # Load this client's specific data partition
    train_ds, test_ds = load_data(args.client_id)
    
    # Instantiate and start the Flower client
    client = PhishingClient(model, tokenizer, train_ds, test_ds, args.client_id)
    fl.client.start_numpy_client(server_address="127.0.0.1:8081", client=client)

