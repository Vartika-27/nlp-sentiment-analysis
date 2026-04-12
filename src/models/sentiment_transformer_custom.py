"""
Sentiment Transformer Training and Inference
=============================================

This module trains a transformer-based sentiment classifier on a CSV dataset
with text and label columns, saves the fine-tuned model, and provides a simple
inference function for predictions.

Expected dataset columns:
- Text: input text
- Sentiment: class label (e.g., Positive, Negative, Neutral, Anger, etc.)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    pipeline,
    set_seed,
)

# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Paths / Config
# ---------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "sentimentdataset.csv"
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "sentiment_transformer"
MODEL_DIR = ARTIFACT_DIR / "model"
LABELS_PATH = ARTIFACT_DIR / "label_encoder.json"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"

BASE_MODEL_NAME = "roberta-base"
TEXT_COLUMN = "Text"
LABEL_COLUMN = "Sentiment"

MAX_LENGTH = 128
TEST_SIZE = 0.2
RANDOM_STATE = 42
NUM_EPOCHS = 8
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

POSITIVE_KEYWORDS = {
    "positive",
    "happy",
    "happiness",
    "joy",
    "joyful",
    "love",
    "gratitude",
    "grateful",
    "thankful",
    "excitement",
    "excited",
    "admiration",
    "adoration",
    "affection",
    "optimism",
    "optimistic",
    "confidence",
    "confident",
    "hope",
    "hopeful",
    "celebration",
    "success",
    "relief",
    "pride",
    "proud",
    "contentment",
    "satisfaction",
    "serenity",
    "calmness",
    "peace",
    "wonder",
    "wonderment",
    "awe",
    "enthusiasm",
    "enthusiastic",
    "appreciation",
    "inspiration",
    "inspired",
    "empowerment",
    "fulfillment",
    "blessed",
    "blessing",
    "friendship",
    "kindness",
    "compassion",
    "cheerful",
    "delight",
    "delighted",
    "ecstasy",
    "overjoyed",
    "triumph",
    "vibrancy",
    "playful",
    "amusement",
    "creative",
    "creativity",
    "romance",
    "romantic",
    "warmth",
}

NEGATIVE_KEYWORDS = {
    "negative",
    "sad",
    "sadness",
    "anger",
    "angry",
    "fear",
    "fearful",
    "disgust",
    "disgusted",
    "hate",
    "hateful",
    "frustration",
    "frustrated",
    "disappointment",
    "disappointed",
    "grief",
    "grieving",
    "loneliness",
    "lonely",
    "loss",
    "heartbreak",
    "heartbroken",
    "jealous",
    "jealousy",
    "envy",
    "resentment",
    "resentful",
    "bitter",
    "bitterness",
    "despair",
    "helplessness",
    "anxiety",
    "anxious",
    "worry",
    "worried",
    "pressure",
    "boredom",
    "bored",
    "confusion",
    "confused",
    "overwhelmed",
    "shame",
    "ashamed",
    "regret",
    "suffering",
    "suffer",
    "sorrow",
    "melancholy",
    "isolation",
    "isolated",
    "embarrassed",
    "embarrassment",
    "desolation",
    "numbness",
    "bad",
    "hurt",
    "hurtful",
    "pain",
    "painful",
    "upset",
    "annoyed",
    "annoying",
    "trouble",
    "terrified",
    "intimidation",
    "insecure",
    "insecurity",
    "failure",
    "broken",
    "gloom",
    "gloomy",
    "depressed",
    "depression",
}

NEUTRAL_KEYWORDS = {
    "neutral",
    "indifference",
    "indifferent",
    "calm",
    "reflection",
    "reflective",
    "contemplation",
    "contemplative",
    "pensive",
    "ordinary",
    "matter of fact",
}


# ---------------------------------------------------------------------
# Dataclass for inference output
# ---------------------------------------------------------------------
@dataclass
class SentimentResult:
    text: str
    label: str
    score: float


# ---------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------
_pipeline = None


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _ensure_artifact_dirs() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def _read_dataset(
    csv_path: Path,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if text_column not in df.columns:
        raise ValueError(
            f"Missing text column '{text_column}'. Available columns: {list(df.columns)}"
        )
    if label_column not in df.columns:
        raise ValueError(
            f"Missing label column '{label_column}'. Available columns: {list(df.columns)}"
        )

    df = df[[text_column, label_column]].copy()
    df[text_column] = df[text_column].astype(str).str.strip()
    df[label_column] = df[label_column].astype(str).str.strip()

    df = df.dropna()
    df = df[(df[text_column] != "") & (df[label_column] != "")]

    return df.reset_index(drop=True)


def _normalize_sentiment_label(raw_label: object) -> str:
    """
    Convert many emotion-style labels into 3 sentiment classes:
    Positive / Negative / Neutral.
    """
    label = str(raw_label).strip().lower()

    if not label:
        return "Neutral"

    if label in {"positive", "negative", "neutral"}:
        return label.capitalize()

    if any(keyword in label for keyword in POSITIVE_KEYWORDS):
        return "Positive"

    if any(keyword in label for keyword in NEGATIVE_KEYWORDS):
        return "Negative"

    if any(keyword in label for keyword in NEUTRAL_KEYWORDS):
        return "Neutral"

    return "Neutral"


def _build_id_label_maps(label_encoder: LabelEncoder) -> tuple[dict[int, str], dict[str, int]]:
    id2label = {i: str(label) for i, label in enumerate(label_encoder.classes_)}
    label2id = {label: i for i, label in id2label.items()}
    return id2label, label2id


def _tokenize_dataset(dataset: Dataset, tokenizer: AutoTokenizer) -> Dataset:
    def tokenize_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    tokenized = dataset.map(tokenize_batch, batched=True)
    tokenized = tokenized.remove_columns(["text"])
    tokenized.set_format(type="torch")
    return tokenized


def _compute_metrics(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average="macro", zero_division=0)
    recall = recall_score(labels, predictions, average="macro", zero_division=0)
    f1 = f1_score(labels, predictions, average="macro", zero_division=0)

    return {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
    }


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def train_model(
    data_path: Path | str = DEFAULT_DATA_PATH,
    text_column: str = TEXT_COLUMN,
    label_column: str = LABEL_COLUMN,
    base_model_name: str = BASE_MODEL_NAME,
) -> Dict[str, float]:
    """
    Train a sentiment classifier on the provided CSV dataset.

    Returns a metrics dictionary from the final evaluation step.
    """
    set_seed(RANDOM_STATE)
    _ensure_artifact_dirs()

    data_path = Path(data_path)
    logger.info("Loading dataset from %s", data_path)
    df = _read_dataset(data_path, text_column=text_column, label_column=label_column)

    logger.info("Rows after cleaning: %d", len(df))
    logger.info("Unique labels before mapping: %s", sorted(df[label_column].unique().tolist()))

    # Reduce many emotion labels into 3 sentiment classes.
    df[label_column] = df[label_column].apply(_normalize_sentiment_label)

    logger.info("Label distribution after mapping:\n%s", df[label_column].value_counts().to_string())

    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df[label_column])

    if len(label_encoder.classes_) < 2:
        raise ValueError("Need at least 2 label classes to train a classifier.")

    class_counts = df["label_id"].value_counts()
    if class_counts.min() < 2:
        raise ValueError(
            "At least one class has fewer than 2 samples after label mapping. "
            "Add more data or adjust the mapping."
        )

    # Stratified split so each class is represented in train/validation
    train_df, val_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label_id"],
    )

    logger.info("Train size: %d | Validation size: %d", len(train_df), len(val_df))

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    train_dataset = Dataset.from_dict(
        {
            "text": train_df[text_column].tolist(),
            "labels": train_df["label_id"].tolist(),
        }
    )
    val_dataset = Dataset.from_dict(
        {
            "text": val_df[text_column].tolist(),
            "labels": val_df["label_id"].tolist(),
        }
    )

    train_dataset = _tokenize_dataset(train_dataset, tokenizer)
    val_dataset = _tokenize_dataset(val_dataset, tokenizer)

    id2label, label2id = _build_id_label_maps(label_encoder)

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=len(label_encoder.classes_),
        id2label=id2label,
        label2id=label2id,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=WEIGHT_DECAY,
        logging_steps=25,
        save_total_limit=2,
        seed=RANDOM_STATE,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        compute_metrics=_compute_metrics,
    )

    logger.info("Starting training using base model: %s", base_model_name)
    train_output = trainer.train()
    logger.info("Training finished.")

    metrics = trainer.evaluate()
    logger.info("Validation metrics: %s", metrics)

    logger.info("Saving model to %s", MODEL_DIR)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    label_meta = {
        "classes": label_encoder.classes_.tolist(),
        "text_column": text_column,
        "label_column": label_column,
        "base_model_name": base_model_name,
        "max_length": MAX_LENGTH,
        "num_epochs": NUM_EPOCHS,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(label_meta, f, indent=2)

    results_path = ARTIFACT_DIR / "training_metrics.json"
    final_metrics = {
        **metrics,
        "train_runtime": float(train_output.metrics.get("train_runtime", 0.0)),
        "train_samples": len(train_dataset),
        "eval_samples": len(val_dataset),
        "num_labels": len(label_encoder.classes_),
    }
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    logger.info("Done. Metrics saved to %s", results_path)
    return final_metrics


# ---------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------
def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        if not MODEL_DIR.exists():
            raise FileNotFoundError(
                f"Trained sentiment model not found at {MODEL_DIR}. "
                f"Run training first."
            )

        model_source = str(MODEL_DIR)
        logger.info("Loading sentiment model from: %s", model_source)
        _pipeline = pipeline(
            task="text-classification",
            model=model_source,
            tokenizer=model_source,
            truncation=True,
            max_length=MAX_LENGTH,
        )
    return _pipeline


def predict_sentiment(text: Optional[str]) -> SentimentResult:
    """
    Predict the sentiment label for a single text input using the fine-tuned model.
    """
    if not isinstance(text, str) or not text.strip():
        return SentimentResult(text=text or "", label="", score=0.0)

    pipe = _get_pipeline()
    result = pipe(text)[0]

    label = str(result.get("label", ""))
    score = float(result.get("score", 0.0))

    return SentimentResult(
        text=text,
        label=label,
        score=score,
    )


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def main() -> None:
    """
    Run training from the command line.

    Example:
        python src/models/sentiment_transformer.py
    """
    metrics = train_model()
    print("\nTraining complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
