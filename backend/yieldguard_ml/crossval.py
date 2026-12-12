"""Repeated stratified cross-validation on the TRAINING portion. Every candidate sees identical folds."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .pipelines import Candidate


def cross_validate(cand: Candidate, X: pd.DataFrame, y: np.ndarray, splitter, seed: int, log: Callable[[str], None] = lambda s: None) -> dict:
    """Returns per-fold metrics and the out-of-fold score per sample, averaged over repeats."""
    Xv = X.to_numpy(dtype=np.float64)
    oof_sum, oof_n = np.zeros(len(y)), np.zeros(len(y))
    ap, auc = [], []
    t0 = time.time()
    for tr, va in splitter.split(Xv, y):
        model = cand.build(seed)
        model.fit(Xv[tr], y[tr])
        s = model.predict_proba(Xv[va])[:, 1]
        oof_sum[va] += s
        oof_n[va] += 1
        ap.append(float(average_precision_score(y[va], s)))
        auc.append(float(roc_auc_score(y[va], s)))
    log(f"  {cand.name:<28} AP {np.mean(ap):.3f} ± {np.std(ap, ddof=1):.3f}   AUC {np.mean(auc):.3f}   ({time.time() - t0:.0f}s)")
    return {
        "name": cand.name, "family": cand.family, "params": cand.params,
        "apFolds": ap, "aucFolds": auc,
        "apMean": float(np.mean(ap)), "apStd": float(np.std(ap, ddof=1)),
        "aucMean": float(np.mean(auc)), "aucStd": float(np.std(auc, ddof=1)),
        "folds": len(ap), "oof": (oof_sum / np.maximum(oof_n, 1)),
    }


def pick_best_per_family(results: list[dict]) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for r in results:
        if r["family"] not in best or r["apMean"] > best[r["family"]]["apMean"]:
            best[r["family"]] = r
    return best


def select_final(best: dict[str, dict], complexity: dict[str, int]) -> tuple[dict, dict]:
    """One-standard-error rule, fixed before the test set is touched: among MODEL families (not the baseline) whose mean CV
    average precision is within one standard error of the best, choose the simplest."""
    pool = {k: v for k, v in best.items() if k != "baseline"}
    top = max(pool.values(), key=lambda r: r["apMean"])
    se = top["apStd"] / np.sqrt(top["folds"])
    eligible = [r for r in pool.values() if r["apMean"] >= top["apMean"] - se]
    chosen = min(eligible, key=lambda r: (complexity[r["family"]], -r["apMean"]))
    return chosen, {
        "rule": "one-standard-error on mean CV average precision, ties to the simplest family",
        "bestFamilyByMeanAP": top["family"], "standardError": float(se),
        "eligibleFamilies": [r["family"] for r in eligible], "chosenFamily": chosen["family"],
    }
