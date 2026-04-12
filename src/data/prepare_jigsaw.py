import os
import pandas as pd
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger(__name__)

JIGSAW_DIR = Path("data/jigsaw")
TRAIN_FILE = JIGSAW_DIR / "train.csv"
OUTPUT_FILE = Path("data/toxicitydataset.csv")

# We use a balanced sample size to keep local training extremely fast 
# while remaining drastically better than the original 20 fake samples!
SAMPLE_SIZE_PER_CLASS = 5000 

def prepare_data():
    if not TRAIN_FILE.exists():
        logger.error(f"Cannot find {TRAIN_FILE}! Please ensure you have placed the 4 Kaggle files in the 'data/jigsaw' folder.")
        return

    logger.info(f"Loading '{TRAIN_FILE}'...")
    df = pd.read_csv(TRAIN_FILE)
    
    # Jigsaw datasets usually have these labels
    toxicity_columns = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
    
    # Check if a row has any of the flags set to 1
    df['is_toxic_flag'] = df[toxicity_columns].max(axis=1) > 0
    
    toxic_df = df[df['is_toxic_flag']].copy()
    nontoxic_df = df[~df['is_toxic_flag']].copy()
    
    logger.info(f"Original dataset: {len(toxic_df)} toxic, {len(nontoxic_df)} non-toxic")
    
    # Sample and balance (if we have enough samples)
    t_samp = toxic_df.sample(n=min(SAMPLE_SIZE_PER_CLASS, len(toxic_df)), random_state=42)
    nt_samp = nontoxic_df.sample(n=min(SAMPLE_SIZE_PER_CLASS, len(nontoxic_df)), random_state=42)
    
    final_df = pd.concat([t_samp, nt_samp]).sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Map to the standard labels our pipeline expects
    final_df['Label'] = final_df['is_toxic_flag'].apply(lambda is_tox: "Toxic" if is_tox else "Non-Toxic")
    final_df['Text'] = final_df['comment_text'].fillna("")
    
    # Keep only the columns we need
    out_df = final_df[['Text', 'Label']]
    
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_FILE, index=False)
    
    logger.info(f"Successfully wrote {len(out_df)} rows to {OUTPUT_FILE} (Balanced 50/50 mix).")

if __name__ == "__main__":
    prepare_data()
