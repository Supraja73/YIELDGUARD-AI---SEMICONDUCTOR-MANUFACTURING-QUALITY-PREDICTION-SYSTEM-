"""Threshold selection on out-of-fold TRAINING scores only. The hold-out test set is never consulted."""
from __future__ import annotations

import numpy as np


def select_threshold_cost(y: np.ndarray, score: np.ndarray, cost_fn: float, cost_fp: float) -> dict:
    """Minimise expected cost per sample = (FN * cost_fn + FP * cost_fp) / n. A sample is flagged when score >= threshold.
    Ties go to the higher threshold (fewer inspections). 'Flag nothing' is an allowed outcome."""
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    n, n_pos = len(y), int(y.sum())
    cands = np.unique(score)
    best_t, best_cost = float(np.nextafter(cands.max(), np.inf)), n_pos * cost_fn  # flag nothing
    for t in cands:
        pred = score >= t
        fn = int(((~pred) & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        cost = fn * cost_fn + fp * cost_fp
        if cost < best_cost or (cost == best_cost and t > best_t):
            best_t, best_cost = float(t), cost
    pred = score >= best_t
    tp = int((pred & (y == 1)).sum())
    return {
        "policy": "min_expected_cost",
        "costFalseNegative": cost_fn,
        "costFalsePositive": cost_fp,
        "assumption": "Costs are documented assumptions, not measured plant costs.",
        "threshold": best_t,
        "selectedOn": "out-of-fold training scores",
        "oofRecall": None if n_pos == 0 else tp / n_pos,
        "oofPrecision": None if pred.sum() == 0 else tp / int(pred.sum()),
        "oofFlaggedFraction": float(pred.mean()),
        "oofExpectedCostPerSample": best_cost / n,
        "referenceCostFlagNothing": n_pos * cost_fn / n,
        "referenceCostFlagEverything": (n - n_pos) * cost_fp / n,
    }
