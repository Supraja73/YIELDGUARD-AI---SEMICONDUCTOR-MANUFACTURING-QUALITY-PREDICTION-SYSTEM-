"""Risk category policy. Mirrors web/src/features/risk/riskPolicy.ts; both are covered by boundary tests."""
from __future__ import annotations


def risk_category(score: float | None, threshold: float) -> str | None:
    if score is None or not threshold > 0:
        return None
    ratio = round(score / threshold, 9)   # rounding keeps exact-boundary scores (e.g. 0.15 vs 0.1 x 1.5) deterministic
    if ratio < 0.5:
        return "low"
    if ratio < 1:
        return "elevated"
    if ratio < 1.5:
        return "high"
    return "critical"
