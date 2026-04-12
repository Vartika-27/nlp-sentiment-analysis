"""
BiLSTM-based Sentiment Classification Model
-------------------------------------------
This script trains a Bidirectional LSTM model for sentiment classification
using the preprocessing pipeline already provided in the project.

Dataset columns used:
    Text        -> input feature
    Sentiment   -> original emotion labels (converted to sentiment)
"""

import os
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense

# Import preprocessing pipeline from project
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.pipeline import preprocess_dataframe, clean_text

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/sentimentdataset.csv")
MODEL_PATH = Path("src/models/sentiment_bilstm_model.keras")
TOKENIZER_PATH = Path("src/models/sentiment_bilstm_tokenizer.pkl")
CLASSES_PATH = Path("src/models/sentiment_bilstm_classes.pkl")

MAX_NUM_WORDS = 5000
MAX_SEQUENCE_LENGTH = 200

POSITIVE = "Positive"
NEGATIVE = "Negative"
NEUTRAL  = "Neutral"

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class SentimentResult:
    """Prediction output for a single text."""
    text:     str
    label:    str
    score:    float   # Pseudo-compound score to match UI


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------
_model = None
_tokenizer = None
_label_encoder = LabelEncoder()

def map_sentiment(label: str) -> str:
    positive_words = [
        "positive", "joy", "love", "happiness", "gratitude",
        "admiration", "hope", "enthusiasm", "pride", "optimism"
    ]

    negative_words = [
        "negative", "anger", "fear", "sadness", "grief",
        "jealousy", "resentment", "frustration", "despair", "regret"
    ]
    
    label = str(label).strip().lower()

    if any(word in label for word in positive_words):
        return POSITIVE

    if any(word in label for word in negative_words):
        return NEGATIVE

    return NEUTRAL

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH.resolve()}")

    df = pd.read_csv(DATA_PATH)
    print("Dataset loaded successfully.")
    print("Total samples:", len(df))

    # Preprocess
    df = preprocess_dataframe(df, column_name="Text")
    df["Sentiment"] = df["Sentiment"].apply(map_sentiment)

    X_text = df["Text_cleaned"].astype(str)
    y = df["Sentiment"]

    # Encoding labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print("Sentiment classes:", list(label_encoder.classes_))

    # Tokenizing
    tokenizer = Tokenizer(num_words=MAX_NUM_WORDS)
    tokenizer.fit_on_texts(X_text)
    X = tokenizer.texts_to_sequences(X_text)
    X = pad_sequences(X, maxlen=MAX_SEQUENCE_LENGTH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # Build model
    model = Sequential()
    model.add(Embedding(input_dim=MAX_NUM_WORDS, output_dim=128))
    model.add(Bidirectional(LSTM(64)))
    model.add(Dense(3, activation="softmax"))

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("Model architecture ready. Training...")

    model.fit(
        X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test)
    )

    # Save items
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Model saved as {MODEL_PATH}")

    with open(TOKENIZER_PATH, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"Tokenizer saved as {TOKENIZER_PATH}")

    with open(CLASSES_PATH, "wb") as f:
        pickle.dump(label_encoder.classes_, f)

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def _load_resources():
    global _model, _tokenizer, _label_encoder
    if _model is None:
        if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists():
            print("Warning: BiLSTM model or tokenizer not found. Please run sentiment_bilstm.py first to train.")
            return False
            
        _model = load_model(MODEL_PATH)
        with open(TOKENIZER_PATH, "rb") as f:
            _tokenizer = pickle.load(f)
            
        try:
            with open(CLASSES_PATH, "rb") as f:
                classes = pickle.load(f)
                _label_encoder.classes_ = classes
        except FileNotFoundError:
             _label_encoder.classes_ = np.array([NEGATIVE, NEUTRAL, POSITIVE])
    return True


def predict_sentiment(text: Optional[str]) -> SentimentResult:
    """Predict sentiment using trained BiLSTM."""
    if not isinstance(text, str) or not text.strip():
        return SentimentResult(text=text or "", label=NEUTRAL, score=0.0)

    if not _load_resources():
        return SentimentResult(text=text, label=NEUTRAL, score=0.0)

    cleaned = clean_text(text)
    if not cleaned:
        return SentimentResult(text=text, label=NEUTRAL, score=0.0)

    seq = _tokenizer.texts_to_sequences([cleaned])
    pad_seq = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH)

    probs = _model.predict(pad_seq, verbose=0)[0]
    best_idx = np.argmax(probs)
    
    label = _label_encoder.inverse_transform([best_idx])[0]
    score = float(probs[best_idx])
    
    # Map back to a compound-like score for UI integration
    if label == POSITIVE:
        compound = score  # scale ~0.5 to 1.0
    elif label == NEGATIVE:
        compound = -score # scale ~ -0.5 to -1.0
    else:
        compound = 0.0

    return SentimentResult(text=text, label=label, score=compound)


if __name__ == "__main__":
    train_model()