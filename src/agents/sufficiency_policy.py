"""Conservative evidence-sufficiency policy for scientific verification."""

from typing import Any, Mapping, Sequence

INSUFFICIENT = "INSUFFICIENT EVIDENCE"

# Candidate threshold. Cross-encoder scores are not probabilities.
MIN_TOP_RELEVANCE = -6.0


def apply_sufficiency_policy(
    verdict: str,
    evidence: Sequence[Mapping[str, Any]],
    min_top_relevance: float = MIN_TOP_RELEVANCE,
) -> dict:
    """Abstain only when no usable/relevant evidence is available."""

    scores = [
        float(item["score"])
        for item in evidence
        if item.get("score") is not None
    ]

    if not scores:
        return {
            "verdict": INSUFFICIENT,
            "reason": "No scored evidence was retrieved.",
            "abstained": True,
            "top_relevance": None,
        }

    top_relevance = max(scores)

    if top_relevance < min_top_relevance:
        return {
            "verdict": INSUFFICIENT,
            "reason": "All retrieved evidence has very low relevance.",
            "abstained": True,
            "top_relevance": top_relevance,
        }

    return {
        "verdict": verdict,
        "reason": "Passed conservative relevance safeguard.",
        "abstained": verdict == INSUFFICIENT,
        "top_relevance": top_relevance,
    }
