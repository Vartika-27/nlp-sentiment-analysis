import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.layers.combined_insight import generate_insight

# ── Test cases ────────────────────────────────────────────────────────────────
# (text, sentiment, toxicity, sent_score, tox_prob, expected_method_substring)
test_cases = [
    (
        "Wow, you're such a brilliant genius... idiot.",
        "Positive", "Toxic", 0.6, 0.91,
        "heuristic:sarcasm_contrast",
    ),
    (
        "Great job failing the project, really not great at all.",
        "Positive", "Toxic", 0.5, 0.80,
        "heuristic:not_inversion",
    ),
    (
        "I mean, no offence but...",
        "Neutral", "Toxic", 0.0, 0.58,
        "heuristic:passive_aggression",
    ),
    (
        "At least you tried, it's not a big deal!",
        "Positive", "Non-Toxic", 0.4, 0.10,
        "heuristic:toxic_positivity",
    ),
    (
        "I love your complete incompetence.",
        "Positive", "Toxic", 0.5, 0.72,
        "heuristic:juxtaposition",
    ),
    (
        "You are completely disgusting",
        "Positive", "Toxic", 0.4, 0.92,
        "intensity:high_tox_positive_sent",
    ),
    (
        "The report was submitted yesterday.",
        "Neutral", "Toxic", 0.0, 0.55,
        "intensity:moderate_tox_neutral_sent",
    ),
    (
        "This product is terrible and completely broken.",
        "Negative", "Non-Toxic", -0.8, 0.10,
        "intensity:strong_negative_non_toxic",
    ),
    (
        "Have a wonderful day!",
        "Positive", "Non-Toxic", 0.9, 0.05,
        "baseline",
    ),
]


def run_tests():
    print("=" * 75)
    print("  Dynamic Sarcasm Engine — Test Suite")
    print("=" * 75)

    passed = 0
    failed = 0

    for text, sent, tox, sscore, tprob, expected_method in test_cases:
        result = generate_insight(
            sent, tox,
            raw_text=text,
            sentiment_score=sscore,
            toxicity_probability=tprob,
        )
        status = "PASS" if expected_method in result.detection_method else "FAIL"
        if "PASS" in status:
            passed += 1
        else:
            failed += 1

        print(f"\n  [{status}]")
        print(f"  Text    : {text!r}")
        print(f"  Tag     : {result.tag}")
        print(f"  Method  : {result.detection_method} (expected: {expected_method})")

    print(f"\n{'='*75}")
    print(f"  Results: {passed}/{len(test_cases)} passed | {failed} failed")
    print(f"{'='*75}")


if __name__ == "__main__":
    run_tests()