import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from captum.attr import IntegratedGradients, visualization as viz
import logging

# ---------------------------
# Setup
# ---------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# This is the model you just trained and saved
MODEL_PATH = "./sheng_phishing_detector_model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {DEVICE}")

# ---------------------------
# Load Model and Tokenizer
# ---------------------------
logger.info(f"Loading fine-tuned model from {MODEL_PATH}")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()  # Set the model to evaluation mode
    model.config.model_parallel = False # Disabling model parallel for captum
except Exception as e:
    logger.error(f"Failed to load model/tokenizer: {e}")
    exit()

# ---------------------------
# Explainability with Integrated Gradients
# ---------------------------
# We need a custom forward function for Captum that accepts embeddings directly,
# bypassing the model's initial embedding layer which expects integer IDs.
def model_forward_with_embeds(inputs_embeds, attention_mask=None):
    return model(inputs_embeds=inputs_embeds, attention_mask=attention_mask).logits

# The attribution is now performed on the output of the embedding layer.
ig = IntegratedGradients(model_forward_with_embeds)

def explain_text(text):
    """
    Analyzes a given text and returns the attribution scores for each token.
    """
    # --- 1. Tokenize Input ---
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    
    # --- 2. Generate Prediction & Baselines ---
    prediction_output = model(**inputs)
    prediction_score = torch.softmax(prediction_output.logits, dim=1)
    predicted_class_index = torch.argmax(prediction_score, dim=1).item()
    
    # --- 3. Compute Attributions (on embeddings) ---
    # Create baselines (PAD tokens)
    baseline_token_id = tokenizer.pad_token_id
    ref_input_ids = torch.full_like(input_ids, baseline_token_id)

    # Get embeddings for both actual input and baseline
    input_embeddings = model.roberta.embeddings(input_ids)
    baseline_embeddings = model.roberta.embeddings(ref_input_ids)

    # Compute attributions using the embeddings
    attributions, delta = ig.attribute(
        inputs=input_embeddings,
        baselines=baseline_embeddings,
        additional_forward_args=(attention_mask,),
        target=predicted_class_index,
        return_convergence_delta=True
    )

    # --- 4. Prepare for Visualization ---
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
    attribution_scores = torch.sum(attributions, dim=2).squeeze(0)
    attribution_scores = attribution_scores / torch.norm(attribution_scores)
    
    # Combine tokens and their scores
    records = []
    predicted_class_name = 'phishing' if predicted_class_index == 1 else 'legitimate'
    for i, token in enumerate(tokens):
        records.append(
            viz.VisualizationDataRecord(
                word_attributions=[attribution_scores[i].cpu().detach().numpy()],
                pred_prob=prediction_score.max().item(),
                pred_class=predicted_class_name,
                true_class='phishing', # Placeholder true class
                attr_class=predicted_class_name,
                attr_score=attribution_scores.sum(),
                raw_input_ids=[token],
                convergence_score=delta
            )
        )
        
    logger.info(f"Prediction: {'Phishing' if predicted_class_index == 1 else 'Legitimate'} (Confidence: {prediction_score.max().item():.4f})")
    
    # Display the attribution scores in the console
    print("\nToken Importances (Attribution Scores):")
    # viz.visualize_text(records) is for Jupyter notebooks, so we will print manually.
    
    # Manually print tokens and their scores for console output
    for record in records:
        token = record.raw_input_ids[0]
        score = record.word_attributions[0]
        # Only print the score, not the numpy array brackets
        print(f"  - Token: {token:<15} | Score: {score:.4f}")
    
    return records


# ---------------------------
# Main Execution
# ---------------------------
if __name__ == "__main__":
    # --- Example 1: Sheng Phishing Message ---
    sheng_text = "Manze kuna link ya kuchukua loan ya 10K bila ID, click hapa!"
    logger.info("="*50)
    logger.info(f"Analyzing Sheng Phishing Text: '{sheng_text}'")
    logger.info("="*50)
    explain_text(sheng_text)

    print("\n\n") # Add spacing between examples

    # --- Example 2: Code-Mixed Phishing Message ---
    code_mixed_text = "Urgent! Your bank account requires immediate verification."
    logger.info("="*50)
    logger.info(f"Analyzing Code-Mixed Phishing Text: '{code_mixed_text}'")
    logger.info("="*50)
    explain_text(code_mixed_text)

