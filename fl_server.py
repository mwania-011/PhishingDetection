import flwr as fl
import torch
import os
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import pandas as pd
from collections import OrderedDict

# --- Configuration ---
# ***MODIFIED: Point to the local, fine-tuned model***
MODEL_PATH = "./sheng_phishing_detector_model" 
FINAL_WEIGHTS_PATH = "federated_weights.pth"
CENTRAL_EVAL_DATA_PATH = "data/augmented_phishing_dataset.csv"
RESULTS_FILE = "fl_results.json"

# --- Centralized Evaluation on the Server ---
def get_evaluate_fn(model, tokenizer):
    """Return an evaluation function for server-side evaluation."""
    df = pd.read_csv(CENTRAL_EVAL_DATA_PATH)
    # Use the last 10% of the data that clients did not see
    val_df = df.iloc[int(len(df)*0.9):]
    val_dataset = Dataset.from_pandas(val_df)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

    val_dataset = val_dataset.map(tokenize_function, batched=True)

    def evaluate(server_round, parameters, config):
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in zip(model.state_dict().keys(), parameters)})
        model.load_state_dict(state_dict)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        training_args = TrainingArguments(
            output_dir="./server_eval_results",
            per_device_eval_batch_size=8,
            report_to="none"
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics
        )
        
        results = trainer.evaluate()
        loss = results["eval_loss"]
        accuracy = results["eval_accuracy"]
        f1 = results["eval_f1"]

        print(f"Server-side evaluation (round {server_round}): {results}")
        
        if server_round == 3:
             print(f"\nSaving final aggregated model weights to {FINAL_WEIGHTS_PATH}...")
             torch.save(model.state_dict(), FINAL_WEIGHTS_PATH)
             print("Final weights saved.")

        return loss, {"accuracy": accuracy, "f1": f1}

    return evaluate

def compute_metrics(p):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    preds = p.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(p.label_ids, preds, average='binary', zero_division=0)
    acc = accuracy_score(p.label_ids, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# --- Main Server Execution ---
if __name__ == "__main__":
    print("Starting Federated Learning Server with Evaluation on port 8081...")

    # Load the model architecture and tokenizer from the local fine-tuned path
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        evaluate_fn=get_evaluate_fn(model, tokenizer),
        initial_parameters=fl.common.ndarrays_to_parameters([val.cpu().numpy() for _, val in model.state_dict().items()]),
    )

    history = fl.server.start_server(
        server_address="0.0.0.0:8081",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )

    print(f"Saving training history to {RESULTS_FILE}...")
    with open(RESULTS_FILE, "w") as f:
        json.dump(history.metrics_centralized, f, indent=4)
    print("History saved.")

