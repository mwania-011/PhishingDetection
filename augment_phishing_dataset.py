import pandas as pd
import random
from transformers import pipeline
import os

# -----------------------------
# Config
# -----------------------------
DATA_PATH = "data/preprocessed_phishing_dataset.csv"
OUTPUT_PATH = "data/augmented_phishing_dataset.csv"
NUM_NEW_PHISHING = 2000
MAX_GEN_LENGTH = 50
SEED = 42

random.seed(SEED)

# -----------------------------
# Load original dataset
# -----------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"{DATA_PATH} not found. Please check your dataset path.")

df = pd.read_csv(DATA_PATH)
if "text" not in df.columns or "label" not in df.columns:
    raise ValueError("Dataset must contain 'text' and 'label' columns.")

print(f"Original dataset size: {len(df)}")

# Filter phishing examples
phishing_df = df[df['label'] == 1]
if len(phishing_df) == 0:
    raise ValueError("No phishing examples found in the dataset.")

# -----------------------------
# Setup text generator
# -----------------------------
# You can replace 'gpt2' with a multilingual model if needed for Sheng-style
generator = pipeline("text-generation", model="gpt2", max_length=MAX_GEN_LENGTH)

# -----------------------------
# Generate synthetic phishing samples
# -----------------------------
new_samples = []

print(f"Generating {NUM_NEW_PHISHING} synthetic phishing samples...")
for i in range(NUM_NEW_PHISHING):
    # Pick a random phishing seed
    seed_text = random.choice(phishing_df['text'].tolist())

    # Generate new phishing text
    try:
        output = generator(seed_text, max_length=MAX_GEN_LENGTH, num_return_sequences=1)
        new_text = output[0]['generated_text'].strip()

        # Optional: simple cleaning to remove exact duplicate seeds
        if new_text not in phishing_df['text'].values:
            new_samples.append(new_text)
    except Exception as e:
        print(f"Generation failed for seed: {seed_text[:30]}..., error: {e}")

print(f"Generated {len(new_samples)} new phishing samples.")

# -----------------------------
# Create new DataFrame and combine
# -----------------------------
new_df = pd.DataFrame({
    "text": new_samples,
    "label": 1
})

augmented_df = pd.concat([df, new_df], ignore_index=True)
print(f"Augmented dataset size: {len(augmented_df)}")

# -----------------------------
# Save augmented dataset
# -----------------------------
augmented_df.to_csv(OUTPUT_PATH, index=False)
print(f"Augmented dataset saved to {OUTPUT_PATH}")
