"""
Structured output for the verifier: easy to parse, not free-form text.
Template: "SCORE: <float 0.0-1.0>" so we can extract a single number.
"""

import re

VERIFIER_OUTPUT_PREFIX = "SCORE:"
VERIFIER_PATTERN = re.compile(r"SCORE:\s*([0-9]*\.?[0-9]+)")


def verifier_target_from_label(correct: bool) -> str:
    """Target string for training: correct -> 1.0, incorrect -> 0.0."""
    return f"{VERIFIER_OUTPUT_PREFIX} {1.0 if correct else 0.0}"


def parse_verifier_score(text: str) -> float | None:
    """Parse verifier output to a score in [0, 1]. Returns None if unparseable."""
    if not text:
        return None
    m = VERIFIER_PATTERN.search(text.strip())
    if m:
        try:
            s = float(m.group(1))
            return max(0.0, min(1.0, s))
        except ValueError:
            return None
    return None
