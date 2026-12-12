"""Metrics, rankings and paired comparisons computed from cached per-fold scores."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from ..calibration import calibration_summary
from .config import ExpConfig


def fold_arrays(r: dict, y=None):
    return [(np.array(f["va"]), np.array(f["scores"])) for f in r["folds"]]


def oof_mean(r: dict, n: int) -> np.ndarray:
    """Out-of-fold score per sample, averaged over the repeats (each repeat scores every sample exactly once)."""
    s, c = np.zeros(n), np.zeros(n)
    for va, sc in fold_arrays(r):
        s[va] += sc
        c[va] += 1
    return s / np.maximum(c, 1)


def per_fold(r: dict, y: np.ndarray) -> dict:
    ap = [float(average_precision_score(y[va], sc)) for va, sc in fold_arrays(r)]
    auc = [float(roc_auc_score(y[va], sc)) for va, sc in fold_arrays(r)]
    return {"ap": np.array(ap), "auc": np.array(auc)}


def op_metrics(y, pred) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp, fn, tn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum()), int((~y & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    f = lambda b: None if (p is None or rec is None or (b * b * p + rec) == 0) else (1 + b * b) * p * rec / (b * b * p + rec)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": rec, "f1": f(1), "f2": f(2),
            "balancedAccuracy": None if rec is None or spec is None else (rec + spec) / 2,
            "gmean": None if rec is None or spec is None else float(np.sqrt(rec * spec))}


def best_threshold(y, s, objective: str, cfg: ExpConfig, min_recall: float | None = None) -> float:
    """Pick a threshold on the scores it is given (always development out-of-fold scores, never the hold-out)."""
    y = np.asarray(y)
    cands = np.unique(s)
    none_t = float(np.nextafter(cands.max(), np.inf))
    best_t, best_v = none_t, -np.inf
    for t in cands:
        m = op_metrics(y, s >= t)
        if objective == "cost":
            v = -(m["fn"] * cfg.cost_fn + m["fp"] * cfg.cost_fp)
        elif objective == "f2":
            v = m["f2"] or 0.0
        elif objective == "f1":
            v = m["f1"] or 0.0
        elif objective == "recall_target":
            v = (m["precision"] or 0.0) if (m["recall"] or 0) >= (min_recall or cfg.min_recall_target) else -1.0 + (m["recall"] or 0)
        else:
            raise ValueError(objective)
        if v > best_v or (v == best_v and t > best_t):
            best_t, best_v = float(t), v
    if objective == "cost" and -(y.sum() * cfg.cost_fn) >= best_v:   # "flag nothing" is an allowed outcome
        best_t = none_t
    return best_t


def summarize(r: dict, y: np.ndarray, cfg: ExpConfig) -> dict:
    if "error" in r or not r["folds"]:
        return {"name": r["name"], "error": r.get("error", "no folds")}
    pf = per_fold(r, y)
    oof = oof_mean(r, len(y))
    out = {"name": r["name"], "model": r["model"], "recipe": r["recipe"], "imbalance": r["imbalance"], "hp": r["hp"], "stage": r["stage"],
           "apMean": float(pf["ap"].mean()), "apStd": float(pf["ap"].std(ddof=1)), "aucMean": float(pf["auc"].mean()), "aucStd": float(pf["auc"].std(ddof=1)),
           "oofAp": float(average_precision_score(y, oof)), "oofAuc": float(roc_auc_score(y, oof)),
           "nFeatures": r["folds"][0]["featureCounts"][-1][1], "featureCounts": r["folds"][0]["featureCounts"],
           "fitSecondsPerFold": float(np.mean([f["fit_s"] for f in r["folds"]]))}
    for key in ("f2", "cost"):
        t = best_threshold(y, oof, key, cfg)
        m = op_metrics(y, oof >= t)
        folds = [op_metrics(y[va], sc >= t) for va, sc in fold_arrays(r)]
        rec = [f["recall"] for f in folds if f["recall"] is not None]
        prec = [f["precision"] for f in folds if f["precision"] is not None]
        out[key] = {"threshold": t, **m, "recallFoldSd": float(np.std(rec, ddof=1)) if len(rec) > 1 else None, "precisionFoldSd": float(np.std(prec, ddof=1)) if len(prec) > 1 else None}
    if oof.min() >= 0 and oof.max() <= 1:
        c = calibration_summary(y, oof)
        out["calibration"] = {"brier": c["brier"], "brierSkill": c["brierSkill"], "ece": c["ece"]}
    return out


def corrected_paired_test(a: dict, b: dict, y: np.ndarray, cfg: ExpConfig) -> dict:
    """Candidate A vs B on identical folds. Nadeau-Bengio corrected resampled t-test: repeated CV folds overlap, so the plain
    variance understates uncertainty; the correction multiplies it by (1/k + n_test/n_train)."""
    da = per_fold(a, y)["ap"] - per_fold(b, y)["ap"]
    k = len(da)
    n_te = len(y) / cfg.cv_splits
    corr = 1 / k + n_te / (len(y) - n_te)
    sd = da.std(ddof=1)
    se = float(np.sqrt(corr) * sd) if sd > 0 else 1e-12
    t = float(da.mean() / se)
    return {"meanDiffAp": float(da.mean()), "correctedSe": se, "t": t, "pOneSided": float(1 - stats.t.cdf(t, k - 1)), "foldsWon": int((da > 0).sum()), "folds": k}


def paired_bootstrap_ap(a: dict, b: dict, y: np.ndarray, n: int, seed: int) -> dict:
    """Stratified bootstrap of the OOF-AP difference (A - B) over samples."""
    oa, ob = oof_mean(a, len(y)), oof_mean(b, len(y))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(average_precision_score(y[idx], oa[idx]) - average_precision_score(y[idx], ob[idx]))
    return {"meanDiff": float(np.mean(d)), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "probAbetter": float(np.mean(np.array(d) > 0))}
