"""Task T6: Comprehensive threshold policy evaluation across multiple operational criteria.

Policies:
1. cost_10_1: minimize assumed plant cost (FN * 10 + FP * 1)
2. f2: maximize F2 score (recall emphasized over precision)
3. f1: maximize F1 score
4. recall_target_60: target minimum 60% failure recall
5. budget_5pct: flag budget capped at top 5% of wafers
6. budget_10pct: flag budget capped at top 10% of wafers
7. budget_15pct: flag budget capped at top 15% of wafers

Evaluates operating metrics (recall, precision, specificity, FP, FN, Cost) and fold transfer stability.
"""
from __future__ import annotations

import json

import numpy as np

from .analysis import fold_arrays, oof_mean, op_metrics
from .config import ExpConfig, exp_dir
from .devdata import load_dev
from .runner import load_result
from .stages import legacy, stage_e


def find_threshold_by_budget(scores: np.ndarray, budget_fraction: float) -> float:
    return float(np.percentile(scores, 100 * (1 - budget_fraction)))


def find_threshold_by_recall(y: np.ndarray, scores: np.ndarray, min_recall: float) -> float:
    cands = np.sort(np.unique(scores))
    best_t = float(cands[0])
    best_prec = -1.0
    for t in cands:
        m = op_metrics(y, scores >= t)
        if (m["recall"] or 0) >= min_recall:
            prec = m["precision"] or 0.0
            if prec > best_prec or (prec == best_prec and t > best_t):
                best_prec = prec
                best_t = float(t)
    return best_t


def find_threshold_by_objective(y: np.ndarray, scores: np.ndarray, obj: str, cfg: ExpConfig) -> float:
    cands = np.sort(np.unique(scores))
    none_t = float(np.nextafter(cands.max(), np.inf))
    best_t, best_v = none_t, -np.inf
    for t in cands:
        m = op_metrics(y, scores >= t)
        if obj == "cost":
            v = -(m["fn"] * cfg.cost_fn + m["fp"] * cfg.cost_fp)
        elif obj == "f2":
            v = m["f2"] or 0.0
        elif obj == "f1":
            v = m["f1"] or 0.0
        else:
            raise ValueError(obj)
        if v > best_v or (v == best_v and t > best_t):
            best_t, best_v = float(t), v
    if obj == "cost" and -(y.sum() * cfg.cost_fn) >= best_v:
        best_t = none_t
    return best_t


def evaluate_policy_on_model(r: dict, y: np.ndarray, cfg: ExpConfig) -> dict:
    oof = oof_mean(r, len(y))
    folds = fold_arrays(r)

    policy_defs = {
        "cost_10_1": lambda: find_threshold_by_objective(y, oof, "cost", cfg),
        "f2": lambda: find_threshold_by_objective(y, oof, "f2", cfg),
        "f1": lambda: find_threshold_by_objective(y, oof, "f1", cfg),
        "recall_target_60": lambda: find_threshold_by_recall(y, oof, 0.60),
        "budget_5pct": lambda: find_threshold_by_budget(oof, 0.05),
        "budget_10pct": lambda: find_threshold_by_budget(oof, 0.10),
        "budget_15pct": lambda: find_threshold_by_budget(oof, 0.15),
    }

    model_policies = {}
    for pol_name, thresh_fn in policy_defs.items():
        t = thresh_fn()
        pred = oof >= t
        m = op_metrics(y, pred)
        cost = float(m["fn"] * cfg.cost_fn + m["fp"] * cfg.cost_fp)
        flagged = float(pred.mean())

        # Fold stability: compute recall & precision per CV fold using threshold t
        fold_recalls = []
        fold_precisions = []
        for va, sc in folds:
            fm = op_metrics(y[va], sc >= t)
            if fm["recall"] is not None:
                fold_recalls.append(fm["recall"])
            if fm["precision"] is not None:
                fold_precisions.append(fm["precision"])

        model_policies[pol_name] = {
            "threshold": t,
            "recall": m["recall"],
            "precision": m["precision"],
            "specificity": m["balancedAccuracy"] * 2 - m["recall"] if m["balancedAccuracy"] is not None and m["recall"] is not None else None,
            "f1": m["f1"],
            "f2": m["f2"],
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tn": m["tn"],
            "cost": cost,
            "flaggedFraction": flagged,
            "recallFoldSd": float(np.std(fold_recalls, ddof=1)) if len(fold_recalls) > 1 else 0.0,
            "precisionFoldSd": float(np.std(fold_precisions, ddof=1)) if len(fold_precisions) > 1 else 0.0,
        }
    return model_policies


def run_threshold_policies(cfg: ExpConfig | None = None) -> dict:
    if cfg is None:
        cfg = ExpConfig()
    dev = load_dev()
    y = dev.y

    leg_cand = legacy()
    e_cands = stage_e(y, cfg)

    # Top candidates to evaluate policies on
    top_models = [leg_cand]
    for c in e_cands:
        top_models.append(c)

    results = {}
    for c in top_models:
        res = load_result(c.name)
        if res and "error" not in res:
            results[c.name] = evaluate_policy_on_model(res, y, cfg)

    out_file = exp_dir() / "results" / "threshold_policy.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2))
    return results
