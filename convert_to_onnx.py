import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import logging
import os

# --- Configuration ---
STUDENT_MODEL_PATH = "./sheng_phishing_detector_mobile"
ONNX_OUTPUT_PATH = "sheng_phishing_detector_mobile.onnx"
DEVICE = "cpu"  # ONNX conversion should be done on the CPU

# --- Logging ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("onnx_converter")

def convert_model_to_onnx():
    """
    Loads the distilled student model and converts it to the ONNX format.
    """
    logger.info(f"Loading distilled model and tokenizer from: {STUDENT_MODEL_PATH}")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(STUDENT_MODEL_PATH)
        tokenizer = AutoTokenizer.from_pretrained(STUDENT_MODEL_PATH)
        model.to(DEVICE)
        model.eval()
    except Exception as e:
        logger.error(f"Failed to load the student model. Make sure the path is correct. Error: {e}")
        return

    # Create a dummy input that matches the model's expected input shape
    # The batch size and sequence length can be dynamic.
    dummy_text = "This is a sample sentence for ONNX export."
    inputs = tokenizer(dummy_text, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    
    # Define the names for the input and output nodes of the ONNX graph
    input_names = ["input_ids", "attention_mask"]
    output_names = ["logits"]

    logger.info(f"Starting conversion to ONNX format. Output will be saved to: {ONNX_OUTPUT_PATH}")

    try:
        # Export the model to ONNX
        torch.onnx.export(
            model,
            (inputs['input_ids'], inputs['attention_mask']),
            ONNX_OUTPUT_PATH,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes={ # This makes the model flexible for different sentence lengths
                'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
                'logits': {0: 'batch_size'}
            },
            opset_version=11  # A widely compatible ONNX version
        )
        logger.info("ONNX conversion successful!")
        logger.info(f"Your on-device model is ready at: {ONNX_OUTPUT_PATH}")
    except Exception as e:
        logger.error(f"ONNX conversion failed. Error: {e}")

if __name__ == "__main__":
    convert_model_to_onnx()
