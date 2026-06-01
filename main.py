import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import logging
import os
import pandas as pd
from datetime import datetime
from threading import Lock

# --- Configuration ---
INITIAL_MODEL_PATH = "./sheng_phishing_detector_model"
FEDERATED_WEIGHTS_PATH = "./federated_weights.pth"
HISTORY_FILE = "prediction_history.csv" # Central log file

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

# --- App Initialization ---
app = FastAPI(
    title="Explainable Phishing Detection API",
    description="An API to serve a fine-tuned XLM-RoBERTa model for phishing detection, with federated learning integration.",
    version="2.0.0"
)

# --- Global State ---
# This dictionary will hold our model and tokenizer in memory
state = {}
# A lock to prevent race conditions when writing to the history file
history_lock = Lock()

# --- Pydantic Models for API ---
class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: str
    confidence: float

# --- Model Loading Logic ---
@app.on_event("startup")
def startup_event():
    """Load the initial model when the API starts."""
    logger.info("Using device: cpu") # Forcing CPU for broader compatibility in Docker
    device = torch.device("cpu")
    
    logger.info(f"Attempting to load initial model from {INITIAL_MODEL_PATH}...")
    try:
        state["tokenizer"] = AutoTokenizer.from_pretrained(INITIAL_MODEL_PATH)
        state["model"] = AutoModelForSequenceClassification.from_pretrained(INITIAL_MODEL_PATH)
        state["model"].to(device)
        state["model"].eval()
        logger.info("Successfully loaded initial model.")
    except Exception as e:
        logger.error(f"Failed to load initial model: {e}")
        state["model"] = None
        state["tokenizer"] = None

def save_phishing_attempt(record):
    """Appends a new phishing record to the central CSV log."""
    with history_lock:
        try:
            history_df = pd.read_csv(HISTORY_FILE) if os.path.exists(HISTORY_FILE) else pd.DataFrame(columns=["Timestamp", "Text", "Prediction", "Confidence"])
            new_record_df = pd.DataFrame([record])
            updated_history = pd.concat([new_record_df, history_df], ignore_index=True)
            updated_history.to_csv(HISTORY_FILE, index=False)
        except Exception as e:
            logger.error(f"Failed to save phishing attempt to log: {e}")

# --- API Endpoints ---
@app.get("/")
def read_root():
    return {"status": "Phishing Detection API is running."}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if not state.get("model") or not state.get("tokenizer"):
        raise HTTPException(status_code=503, detail="Model is not available.")
    
    try:
        inputs = state["tokenizer"](request.text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            logits = state["model"](**inputs).logits
        
        probabilities = torch.softmax(logits, dim=1).squeeze()
        prediction = torch.argmax(probabilities).item()
        confidence = probabilities[prediction].item()
        
        label = state["model"].config.id2label[prediction]

        # --- MODIFIED: Centralized Logging Logic ---
        # If a phishing attempt is detected, log it from the API itself.
        if label == "LABEL_1":
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            record = {
                "Timestamp": now,
                "Text": request.text,
                "Prediction": "Phishing",
                "Confidence": confidence
            }
            save_phishing_attempt(record)
            logger.info("Phishing attempt detected and logged.")

        return PredictionResponse(label=label, confidence=confidence)
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")

@app.post("/refresh_model")
def refresh_model():
    logger.info("Received request to refresh the model.")
    device = torch.device("cpu")
    
    if not os.path.exists(FEDERATED_WEIGHTS_PATH):
        logger.error(f"Federated weights file not found at: {FEDERATED_WEIGHTS_PATH}")
        raise HTTPException(status_code=404, detail=f"Federated weights file not found at {FEDERATED_WEIGHTS_PATH}")

    try:
        logger.info(f"Attempting to load new weights from {FEDERATED_WEIGHTS_PATH}...")
        # Load the base architecture again
        new_model = AutoModelForSequenceClassification.from_pretrained(INITIAL_MODEL_PATH)
        # Load the new weights from the federated learning process
        new_model.load_state_dict(torch.load(FEDERATED_WEIGHTS_PATH, map_location=device))
        new_model.to(device)
        new_model.eval()
        
        # Atomically replace the model in the state
        state["model"] = new_model
        logger.info("Model refreshed successfully with federated weights.")
        return {"message": "Model refreshed successfully.", "model_path_loaded": FEDERATED_WEIGHTS_PATH}
    except Exception as e:
        logger.error(f"Failed to refresh model. Error: {e}")
        raise HTTPException(status_code=500, detail="Failed to refresh model. Check server logs for details.")

