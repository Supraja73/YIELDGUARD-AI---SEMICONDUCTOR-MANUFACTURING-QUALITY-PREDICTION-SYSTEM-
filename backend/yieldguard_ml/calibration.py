"""Probability calibration diagnostics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss


def calibration_summary(y: np.ndarray, score: np.ndarray, bins: int = 10) -> dict:
    """Brier score, Brier skill vs a constant-prevalence forecast, expected calibration error (equal-frequency bins)."""
    y = np.asarray(y)
    score = np.clip(np.asarray(score, dtype=float), 1e-6, 1 - 1e-6)
    prevalence = float(y.mean())
    brier = float(brier_score_loss(y, score))
    ref = prevalence * (1 - prevalence)
    order = np.argsort(score)
    parts = [p for p in np.array_split(order, bins) if len(p) > 0]
    rows, ece = [], 0.0
    for p in parts:
        mean_pred, obs = float(score[p].mean()), float(y[p].mean())
        ece += len(p) / len(y) * abs(mean_pred - obs)
        rows.append({"meanPredicted": mean_pred, "observedFrequency": obs, "count": len(p)})
    return {
        "brier": brier,
        "brierReference": float(ref),
        "brierSkill": float(1 - brier / ref) if ref > 0 else None,
        "ece": float(ece),
        "logLoss": float(log_loss(y, score, labels=[0, 1])),
        "bins": rows,
    }


def calibration_adequate(summary: dict, max_ece: float, min_skill: float) -> bool:
    """Predefined rule: low ECE AND better than the constant-prevalence forecast."""
    skill = summary.get("brierSkill")
    return summary["ece"] <= max_ece and skill is not None and skill > min_skill
