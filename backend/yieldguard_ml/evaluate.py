"""Metric calculations. Undefined metrics (e.g. precision with no predicted positives) are None, never 0 or a guess."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

METRIC_KEYS = ("precision", "recall", "f1", "prAuc", "rocAuc", "balancedAccuracy")


def _div(a: float, b: float) -> float | None:
    return None if b == 0 else float(a / b)


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    return {"tn": int((~y & ~pred).sum()), "fp": int((~y & pred).sum()), "fn": int((y & ~pred).sum()), "tp": int((y & pred).sum())}


def metrics_at(y: np.ndarray, score: np.ndarray, threshold: float, with_auc: bool = True) -> dict:
    """Failure class is the positive class. A sample is predicted failure when score >= threshold."""
    cm = confusion(y, score >= threshold)
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    specificity = _div(tn, tn + fp)
    out = {
        "precision": precision,
        "recall": recall,
        "f1": _div(2 * tp, 2 * tp + fp + fn),
        "balancedAccuracy": None if recall is None or specificity is None else float((recall + specificity) / 2),
        "accuracy": _div(tp + tn, tp + tn + fp + fn),
        "specificity": specificity,
    }
    if with_auc:
        has_both = 0 < int(np.sum(y)) < len(y)
        out["prAuc"] = float(average_precision_score(y, score)) if has_both else None
        out["rocAuc"] = float(roc_auc_score(y, score)) if has_both else None
    return out


def _thin(a: np.ndarray, limit: int) -> np.ndarray:
    if len(a) <= limit:
        return np.arange(len(a))
    idx = np.unique(np.linspace(0, len(a) - 1, limit).round().astype(int))
    return idx


def pr_curve(y: np.ndarray, score: np.ndarray, limit: int = 150) -> dict:
    p, r, _ = precision_recall_curve(y, score)
    p, r = p[::-1], r[::-1]  # ascending recall
    keep = _thin(r, limit)
    return {"recall": [float(v) for v in r[keep]], "precision": [float(v) for v in p[keep]]}


def roc_points(y: np.ndarray, score: np.ndarray, limit: int = 150) -> dict:
    fpr, tpr, _ = roc_curve(y, score)
    keep = _thin(fpr, limit)
    return {"fpr": [float(v) for v in fpr[keep]], "tpr": [float(v) for v in tpr[keep]]}


def threshold_sweep(y: np.ndarray, score: np.ndarray, chosen: float, points: int = 25) -> list[dict]:
    lo, hi = float(np.quantile(score, 0.02)), float(np.quantile(score, 0.995))
    grid = np.unique(np.concatenate([np.linspace(lo, hi, points), [chosen]]))
    rows = []
    for t in grid:
        m = metrics_at(y, score, float(t), with_auc=False)
        rows.append({"threshold": float(t), "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    return rows


def bootstrap_ci(y: np.ndarray, score: np.ndarray, threshold: float, n: int, seed: int) -> dict:
    """Stratified bootstrap 95% percentile intervals. With few failures these are wide; that is the honest answer."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws: dict[str, list[float]] = {k: [] for k in (*METRIC_KEYS, "accuracy")}
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = metrics_at(y[idx], score[idx], threshold)
        for k in draws:
            if m.get(k) is not None:
                draws[k].append(m[k])
    return {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= max(20, n // 4) else None) for k, v in draws.items()}
