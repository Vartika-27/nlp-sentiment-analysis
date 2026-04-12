import sys
from pathlib import Path

# Add project root to path so we can import src
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.toxicity_baseline import predict_toxicity

# Test predictions with pre-trained baseline model (.pkl)
samples = [
    "You are an absolute legend at your job!",
    "This is completely wrong you absolute moron.",
    "Could someone explain how to properly configure the server?",
    "I wish you would just disappear and stop existing."
]

def run_tests():
    print("Testing toxicity model inference using the serialized model weights...")
    for text in samples:
        result = predict_toxicity(text)
        print(f"[{result.label.upper():>9}] Score: {result.probability:.4f}  --  {text}")

if __name__ == "__main__":
    run_tests()