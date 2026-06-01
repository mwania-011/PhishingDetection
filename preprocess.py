import pandas as pd
import re
import emoji
import sys

def preprocess_text(text):
    """Cleans and standardizes a single text string."""
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = emoji.demojize(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '<url>', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+', '<user>', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def create_labels(category):
    """Converts category strings to binary labels (1 for phishing, 0 for ham)."""
    if isinstance(category, str) and category.lower() == 'phishing':
        return 1
    else:
        return 0

# --- Main Script ---
DATASET_PATH = 'data/sheng_code_phishing_dataset_final.csv'

try:
    print(f"Loading dataset from {DATASET_PATH}...")
    # FIX: Added encoding='latin-1' to handle the file format.
    df = pd.read_csv(DATASET_PATH, on_bad_lines='skip', encoding='latin-1')
    print(f"Successfully loaded {len(df)} rows.")

    df.columns = ['id', 'text', 'category', 'language']

    # --- Preprocessing Steps ---
    print("Preprocessing text data...")
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    print("Standardizing labels (1 for phishing, 0 for ham)...")
    df['label'] = df['category'].apply(create_labels)
    
    clean_df = df[['clean_text', 'label']].copy()
    clean_df.rename(columns={'clean_text': 'text'}, inplace=True)
    
    clean_df.dropna(subset=['text'], inplace=True)
    clean_df = clean_df[clean_df['text'] != '']
    
    output_filename = 'data/preprocessed_phishing_dataset.csv'
    clean_df.to_csv(output_filename, index=False)
    
    print("\n--- Preprocessing Complete! ---")
    print(f"Cleaned data saved to '{output_filename}'")
    
    print("\nHere's a preview of your cleaned data:")
    print(clean_df.head())
    
    print("\nLabel distribution:")
    print(clean_df['label'].value_counts())

except FileNotFoundError:
    print(f"\n[ERROR] The file '{DATASET_PATH}' was not found.")
    print("Please make sure your raw dataset is correctly located.")
    sys.exit(1)
except Exception as e:
    print(f"\n[ERROR] An unexpected error occurred: {e}")
    sys.exit(1)