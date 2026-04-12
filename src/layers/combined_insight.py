"""
Insight Generator — Sentiment × Toxicity (Dynamic Sarcasm Engine)
==================================================================
Combines a sentiment label (Positive / Negative / Neutral) with a toxicity
label (Toxic / Non-Toxic), plus optional raw text and model probability scores,
to produce a rich, dynamic, human-readable behavioural insight.

Upgrade over v1:
  - Linguistic heuristic layer for sarcasm, passive-aggression, and juxtaposition
  - Score-intensity logic for weaponised sarcasm vs subtle manipulation
  - Expanded categories: Weaponised Sarcasm, Passive Aggressive, Nuanced Critique
"""

import re
import logging
from dataclasses import dataclass
from typing import Optional

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Valid label sets
# ---------------------------------------------------------------------------
SENTIMENT_LABELS = frozenset({"Positive", "Negative", "Neutral"})
TOXICITY_LABELS  = frozenset({"Toxic", "Non-Toxic"})

# ---------------------------------------------------------------------------
# Linguistic Heuristic Patterns
# ---------------------------------------------------------------------------

# Sarcasm markers: phrases that flip meaning with context
_SARCASM_PATTERNS = re.compile(
    r"\b(wow|great|amazing|brilliant|genius|sure|totally|absolutely|fantastic|lovely|nice)\b"
    r".{0,40}"
    r"\b(idiot|moron|loser|stupid|dumb|trash|fool|worthless|ugly|pathetic|useless|fail|disaster)\b",
    re.IGNORECASE,
)

# "Not" inversion: explicit negation of positive sentiment
_NOT_INVERSION_PATTERN = re.compile(
    r"\b(great|good|fantastic|love|best|perfect|amazing|smart|brilliant)\b"
    r".{0,20}not\b"
    r"|\bnot\b.{0,20}"
    r"\b(great|good|fantastic|love|best|perfect|amazing|smart|brilliant)\b",
    re.IGNORECASE,
)

# Passive-aggression markers: ellipsis + compliment, or "bless your heart" patterns
_PASSIVE_AGGRESSION_PATTERN = re.compile(
    r"(\.\.\.|…)"  # trailing ellipsis
    r"|just (asking|saying|wondering)"
    r"|\bbless your (little )?(heart|soul)\b"
    r"|no offence but"
    r"|with all due respect\b"
    r"|i\s*(mean|guess)\b",
    re.IGNORECASE,
)

# Toxic Positivity: hollow positive phrases paired with dismissal
_TOXIC_POSITIVITY_PATTERN = re.compile(
    r"\b(at least|look on the bright side|could be worse|just be happy|think positive"
    r"|everything happens for a reason|you'll get over it|snap out of it"
    r"|its not a big deal|stop being so sensitive)\b",
    re.IGNORECASE,
)

# Juxtaposition check: positive adjective directly followed by a negative noun
_JUXTAPOSITION_PATTERN = re.compile(
    r"\b(love|like|enjoy|appreciate|admire|praise|celebrate)\b"
    r".{0,20}"
    r"\b(stupidity|ignorance|failure|incompetence|mistake|error|mess|disaster)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Base insight lookup table (fallback when no heuristic triggers)
# ---------------------------------------------------------------------------
_INSIGHT_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("Positive", "Toxic"): (
        "Sarcastic / Manipulative",
        "Sarcastic or manipulative positivity — positive framing is likely "
        "weaponised to belittle, provoke, or deceive.",
    ),
    ("Positive", "Non-Toxic"): (
        "Healthy Positivity",
        "Healthy positive expression — genuine encouragement, praise, or "
        "constructive optimism.",
    ),
    ("Negative", "Toxic"): (
        "Harmful / Abusive",
        "Direct harmful or abusive content — negative sentiment combined with "
        "toxic language signals aggression or personal attacks.",
    ),
    ("Negative", "Non-Toxic"): (
        "Constructive Criticism",
        "Constructive criticism or complaint — negative tone without toxic "
        "intent, often actionable feedback or a legitimate grievance.",
    ),
    ("Neutral", "Toxic"): (
        "Covert Harm",
        "Potentially harmful neutral statement — neutral wording may mask "
        "passive aggression, dog-whistling, or subtle manipulation.",
    ),
    ("Neutral", "Non-Toxic"): (
        "Balanced / Informational",
        "Balanced or informational content — objective, matter-of-fact "
        "communication with no emotional charge or harmful intent.",
    ),
}


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InsightResult:
    """Full output produced by :func:`generate_insight`."""
    sentiment_label:   str
    toxicity_label:    str
    tag:               str   # short category name
    insight:           str   # full human-readable explanation
    detection_method:  str   # 'heuristic', 'intensity', or 'baseline'


# ---------------------------------------------------------------------------
# Internal: Heuristic Analysis
# ---------------------------------------------------------------------------

def _analyse_heuristics(
    raw_text: str,
    sentiment_label: str,
    toxicity_label: str,
    sentiment_score: float,
    toxicity_probability: float,
) -> Optional[tuple[str, str, str]]:
    """
    Analyse raw text for sarcasm/manipulation heuristics.

    Returns
    -------
    (tag, insight, detection_method) if a heuristic fires, else None.
    """
    text = raw_text.strip() if raw_text else ""

    # ── 1. Explicit Sarcasm Pattern (contrast in same sentence) ──────────────
    if _SARCASM_PATTERNS.search(text):
        return (
            "Weaponised Sarcasm",
            "A compliment and an insult appear in the same sentence — this is a "
            "classic sarcasm or veiled attack pattern. The positive framing is "
            "being used as cover for a direct insult.",
            "heuristic:sarcasm_contrast",
        )

    # ── 2. Negation Inversion ("great... not") ────────────────────────────────
    if _NOT_INVERSION_PATTERN.search(text):
        return (
            "Negated Positivity",
            "Positive language is immediately negated ('great... not'). This is "
            "an explicit reversal that signals sarcasm or mocking tone.",
            "heuristic:not_inversion",
        )

    # ── 3. Passive Aggression ─────────────────────────────────────────────────
    if _PASSIVE_AGGRESSION_PATTERN.search(text) and toxicity_label == "Toxic":
        return (
            "Passive Aggressive",
            "The text contains passive-aggressive linguistic markers (e.g., ellipsis, "
            "'just saying', dismissive qualifiers). The hostility is subtle but present.",
            "heuristic:passive_aggression",
        )

    # ── 4. Toxic Positivity ───────────────────────────────────────────────────
    if _TOXIC_POSITIVITY_PATTERN.search(text) and toxicity_label == "Non-Toxic":
        return (
            "Toxic Positivity",
            "The message uses dismissive silver-lining phrases that invalidate "
            "real emotions. While not overtly harmful, this communication pattern "
            "minimises genuine distress.",
            "heuristic:toxic_positivity",
        )

    # ── 5. Juxtaposition ──────────────────────────────────────────────────────
    if _JUXTAPOSITION_PATTERN.search(text):
        return (
            "Ironic Praise",
            "A verb expressing love or appreciation is used in context with a "
            "word denoting failure or incompetence — indicating irony or dark humour.",
            "heuristic:juxtaposition",
        )

    return None


def _analyse_intensity(
    sentiment_label: str,
    toxicity_label: str,
    sentiment_score: float,
    toxicity_probability: float,
) -> Optional[tuple[str, str, str]]:
    """
    Apply score-intensity logic to produce nuanced labels.

    Returns
    -------
    (tag, insight, detection_method) if intensity threshold fires, else None.
    """

    # ── High-Confidence Weaponised Sarcasm ────────────────────────────────────
    if (
        sentiment_label == "Positive"
        and toxicity_label == "Toxic"
        and toxicity_probability >= 0.80
    ):
        return (
            "High-Confidence Sarcasm",
            f"The model is highly confident this is toxic (P={toxicity_probability:.2f}) "
            "despite positive surface sentiment. This combination strongly indicates "
            "weaponised sarcasm, gaslighting, or deliberate provocation.",
            "intensity:high_tox_positive_sent",
        )

    # ── Subtle / Covert Manipulation ──────────────────────────────────────────
    if (
        sentiment_label == "Neutral"
        and toxicity_label == "Toxic"
        and toxicity_probability < 0.65
    ):
        return (
            "Subtle Manipulation",
            f"Toxicity confidence is moderate (P={toxicity_probability:.2f}) with a neutral "
            "emotional tone. The text may contain dog-whistling, coded language, or "
            "veiled manipulation that evades direct detection.",
            "intensity:moderate_tox_neutral_sent",
        )

    # ── Nuanced Critique (strong negative, not toxic) ─────────────────────────
    if (
        sentiment_label == "Negative"
        and toxicity_label == "Non-Toxic"
        and abs(sentiment_score) >= 0.6
    ):
        return (
            "Nuanced Critique",
            f"The sentiment is strongly negative (score={sentiment_score:.2f}) but the "
            "content is not toxic. This is likely a detailed, substantive critique, "
            "formal complaint, or deep emotional expression without hostility.",
            "intensity:strong_negative_non_toxic",
        )

    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_insight(
    sentiment_label:     Optional[str],
    toxicity_label:      Optional[str],
    raw_text:            Optional[str]  = None,
    sentiment_score:     float           = 0.0,
    toxicity_probability: float          = 0.0,
) -> InsightResult:
    """
    Generate a dynamic behavioural insight from sentiment, toxicity, and raw text.

    Parameters
    ----------
    sentiment_label:
        One of ``"Positive"``, ``"Negative"``, or ``"Neutral"``.
    toxicity_label:
        One of ``"Toxic"`` or ``"Non-Toxic"``.
    raw_text:
        The original input string (used for linguistic heuristic analysis).
        Optional — falls back to score-intensity and baseline if not provided.
    sentiment_score:
        Compound or confidence score from the sentiment model (range approx -1 to 1).
    toxicity_probability:
        P(Toxic) from the toxicity model in [0, 1].

    Returns
    -------
    InsightResult
        Frozen dataclass with tag, insight, labels, and detection_method.
    """
    sentiment_label, toxicity_label = _validate_and_normalise(
        sentiment_label, toxicity_label
    )

    # ── Pipeline: heuristics → intensity → baseline ───────────────────────
    result = None

    # Step 1: Linguistic heuristics (requires raw text)
    if raw_text and raw_text.strip():
        result = _analyse_heuristics(
            raw_text, sentiment_label, toxicity_label,
            sentiment_score, toxicity_probability,
        )

    # Step 2: Score-intensity analysis
    if result is None:
        result = _analyse_intensity(
            sentiment_label, toxicity_label,
            sentiment_score, toxicity_probability,
        )

    # Step 3: Static baseline fallback
    if result is None:
        tag, insight = _INSIGHT_MAP[(sentiment_label, toxicity_label)]
        result = (tag, insight, "baseline")

    tag, insight, detection_method = result

    insight_result = InsightResult(
        sentiment_label=sentiment_label,
        toxicity_label=toxicity_label,
        tag=tag,
        insight=insight,
        detection_method=detection_method,
    )

    logger.debug(
        "Insight generated | sentiment=%r toxicity=%r tag=%r method=%r",
        sentiment_label, toxicity_label, tag, detection_method,
    )

    return insight_result


def describe_all_combinations() -> list[InsightResult]:
    """Return InsightResult objects for every valid label combination (baseline only)."""
    return [
        generate_insight(sentiment, toxicity)
        for sentiment, toxicity in _INSIGHT_MAP
    ]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_and_normalise(
    sentiment_label: Optional[str],
    toxicity_label:  Optional[str],
) -> tuple[str, str]:
    """Strip whitespace and validate both labels; raise ValueError if invalid."""
    if not isinstance(sentiment_label, str):
        raise ValueError(
            f"sentiment_label must be a string, got {type(sentiment_label).__name__!r}."
        )
    if not isinstance(toxicity_label, str):
        raise ValueError(
            f"toxicity_label must be a string, got {type(toxicity_label).__name__!r}."
        )

    sentiment_label = sentiment_label.strip()
    toxicity_label  = toxicity_label.strip()

    if sentiment_label not in SENTIMENT_LABELS:
        raise ValueError(
            f"Unknown sentiment_label {sentiment_label!r}. "
            f"Valid values: {sorted(SENTIMENT_LABELS)}"
        )
    if toxicity_label not in TOXICITY_LABELS:
        raise ValueError(
            f"Unknown toxicity_label {toxicity_label!r}. "
            f"Valid values: {sorted(TOXICITY_LABELS)}"
        )

    return sentiment_label, toxicity_label


# ---------------------------------------------------------------------------
# Smoke-test / demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_cases = [
        # (text, sentiment, toxicity, sent_score, tox_prob)
        ("Wow, you're such a brilliant genius... idiot.",   "Positive", "Toxic",     0.6,  0.91),
        ("Great job failing the project.",                  "Positive", "Toxic",     0.5,  0.55),
        ("I mean, no offence but...",                       "Neutral",  "Toxic",     0.0,  0.58),
        ("At least you tried, it's not a big deal!",       "Positive", "Non-Toxic", 0.4,  0.15),
        ("I love your complete incompetence.",              "Positive", "Toxic",     0.5,  0.72),
        ("This product is terrible and completely broken.", "Negative", "Non-Toxic", -0.8, 0.10),
        ("Have a wonderful day everyone!",                  "Positive", "Non-Toxic", 0.9,  0.05),
        ("I hope you fail at everything.",                  "Negative", "Toxic",     -0.7, 0.93),
        ("The report was submitted yesterday.",             "Neutral",  "Non-Toxic", 0.0,  0.05),
    ]

    print("=" * 75)
    print("  Dynamic Sarcasm Engine — Test Output")
    print("=" * 75)
    for text, sent, tox, sscore, tprob in test_cases:
        result = generate_insight(sent, tox, raw_text=text, sentiment_score=sscore, toxicity_probability=tprob)
        print(f"\n  Text     : {text!r}")
        print(f"  Sent/Tox : {result.sentiment_label} | {result.toxicity_label}")
        print(f"  Tag      : {result.tag}")
        print(f"  Method   : {result.detection_method}")
        print(f"  Insight  : {result.insight[:90]}...")