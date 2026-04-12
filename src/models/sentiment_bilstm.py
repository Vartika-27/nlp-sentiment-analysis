"""
BiLSTM-based Sentiment Classification Model
-------------------------------------------
This script trains a Bidirectional LSTM model for sentiment classification
using the preprocessing pipeline already provided in the project.

Dataset columns used:
    Text        -> input feature
    Sentiment   -> original emotion labels (converted to sentiment)
"""

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense

# Import preprocessing pipeline from project
from src.data.pipeline import preprocess_dataframe


# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------

data_path = "src/data/sentimentdataset.csv"
df = pd.read_csv(data_path)

print("Dataset loaded successfully.")
print("Total samples:", len(df))


# ---------------------------------------------------
# Apply preprocessing pipeline
# ---------------------------------------------------

df = preprocess_dataframe(df, column_name="Text")


# ---------------------------------------------------
# Convert emotion labels into 3 sentiment classes
# ---------------------------------------------------

positive_words = [
    "positive", "joy", "love", "happiness", "gratitude",
    "admiration", "hope", "enthusiasm", "pride", "optimism"
]

negative_words = [
    "negative", "anger", "fear", "sadness", "grief",
    "jealousy", "resentment", "frustration", "despair", "regret"
]


def map_sentiment(label):
    label = str(label).strip().lower()

    if any(word in label for word in positive_words):
        return "positive"

    if any(word in label for word in negative_words):
        return "negative"

    return "neutral"


# Apply mapping BEFORE splitting features and labels
df["Sentiment"] = df["Sentiment"].apply(map_sentiment)


# ---------------------------------------------------
# Prepare input features and labels
# ---------------------------------------------------

X_text = df["Text_cleaned"]
y = df["Sentiment"]


# ---------------------------------------------------
# Encode labels into numeric format
# ---------------------------------------------------

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("Sentiment classes:", list(label_encoder.classes_))


# ---------------------------------------------------
# Tokenize text data
# ---------------------------------------------------

tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X_text)

X = tokenizer.texts_to_sequences(X_text)

# Ensure equal input sequence length
X = pad_sequences(X, maxlen=200)


# ---------------------------------------------------
# Train-test split
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ---------------------------------------------------
# Build BiLSTM model
# ---------------------------------------------------

model = Sequential()

# Word embedding layer
model.add(Embedding(input_dim=5000, output_dim=128))

# Bidirectional LSTM layer
model.add(Bidirectional(LSTM(64)))

# Output layer for 3 sentiment classes
model.add(Dense(3, activation="softmax"))


# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model architecture ready.")


# ---------------------------------------------------
# Train model
# ---------------------------------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

print("Training completed.")


# ---------------------------------------------------
# Save trained model
# ---------------------------------------------------

model.save("sentiment_bilstm_model.keras")

print("Model saved as sentiment_bilstm_model.keras")