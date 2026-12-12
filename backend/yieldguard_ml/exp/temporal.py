"""Task T4: Temporal robustness check on development rows only.

Evaluates top candidates and the legacy model under time-ordered splits:
1. Single temporal split: train earliest 70%, test last 30%.
2. 3-step forward chaining: expanding windows (40/20, 60/20, 80/20).
Computes AP, AUC, calibration (ECE, Brier), and delta vs random-split CV.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ..calibration import calibration_summary
from .config import ExpConfig, exp_dir
from .devdata import load_dev
from .runner import score_of
from .space import Candidate
from .stages import legacy, stage_e, summaries


def compute_drift(X: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray) -> float:
    """Adversarial validation: predict whether a row belongs to test set vs train set."""
    Z = np.vstack([X[tr_idx], X[te_idx]])
    d = np.r_[np.zeros(len(tr_idx)), np.ones(len(te_idx))]
    Zi = SimpleImputer(strategy="median").fit_transform(Z)
    clf = RandomForestClassifier(100, min_samples_leaf=5, n_jobs=-1, random_state=42)
    s = cross_val_predict(clf, Zi, d, cv=StratifiedKFold(3, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    return float(roc_auc_score(d, s))


def evaluate_split(c: Candidate, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int) -> dict:
    pipe = c.build(seed)
    pipe.fit(X[tr], y[tr])
    s = score_of(pipe, X[te])
    ap = float(average_precision_score(y[te], s))
    auc = float(roc_auc_score(y[te], s))
    res = {
        "ap": ap,
        "auc": auc,
        "trainSize": len(tr),
        "testSize": len(te),
        "trainPositives": int(y[tr].sum()),
        "testPositives": int(y[te].sum()),
        "testPosRate": float(y[te].mean()),
    }
    if s.min() >= 0 and s.max() <= 1:
        cal = calibration_summary(y[te], s)
        res["calibration"] = {
            "brier": cal["brier"],
            "brierSkill": cal["brierSkill"],
            "ece": cal["ece"],
        }
    return res


def run_temporal(cfg: ExpConfig | None = None) -> dict:
    if cfg is None:
        cfg = ExpConfig()
    dev = load_dev()
    X = dev.X.to_numpy()
    y = dev.y
    n = len(y)

    # Time order of dev rows
    order = np.argsort(dev.timestamps.to_numpy())

    # Get candidate pool: legacy + top stage E models
    e_cands = stage_e(y, cfg)
    e_sums = summaries(e_cands, y, cfg)
    # Pick top 5 non-error candidates from Stage E summaries
    top_cands: list[Candidate] = []
    top_sums: dict[str, dict] = {}
    name_to_cand = {c.name: c for c in e_cands}
    for s in e_sums:
        if "error" not in s and s["name"] in name_to_cand and len(top_cands) < 5:
            top_cands.append(name_to_cand[s["name"]])
            top_sums[s["name"]] = s

    models_to_test = [legacy()] + top_cands
    leg_sum = summaries([legacy()], y, cfg)[0]
    top_sums[legacy().name] = leg_sum

    # 1. 70/30 split
    cut70 = int(n * 0.7)
    tr70, te70 = order[:cut70], order[cut70:]
    drift70 = compute_drift(X, tr70, te70)

    # 2. 3-step forward chaining: 40/20, 60/20, 80/20
    fc_splits = [
        ("step1_40_20", order[: int(n * 0.4)], order[int(n * 0.4) : int(n * 0.6)]),
        ("step2_60_20", order[: int(n * 0.6)], order[int(n * 0.6) : int(n * 0.8)]),
        ("step3_80_20", order[: int(n * 0.8)], order[int(n * 0.8) :]),
    ]

    results = {
        "meta": {
            "totalDevRows": n,
            "devPositives": int(y.sum()),
            "drift70_30_auc": drift70,
        },
        "split_70_30": {
            "trainRows": len(tr70),
            "testRows": len(te70),
            "trainPositives": int(y[tr70].sum()),
            "testPositives": int(y[te70].sum()),
            "models": {},
        },
        "forward_chaining": {
            "steps": [name for name, _, _ in fc_splits],
            "models": {},
        },
    }

    for c in models_to_test:
        c_sum = top_sums.get(c.name, {})
        cv_ap = c_sum.get("apMean")
        cv_auc = c_sum.get("aucMean")

        # 70/30
        res70 = evaluate_split(c, X, y, tr70, te70, cfg.seed)
        res70["cvAp"] = cv_ap
        res70["cvAuc"] = cv_auc
        res70["deltaAp"] = res70["ap"] - cv_ap if cv_ap is not None else None
        res70["deltaAuc"] = res70["auc"] - cv_auc if cv_auc is not None else None
        results["split_70_30"]["models"][c.name] = res70

        # Forward chaining
        fc_step_results = []
        for sname, tr_fc, te_fc in fc_splits:
            step_eval = evaluate_split(c, X, y, tr_fc, te_fc, cfg.seed)
            step_eval["step"] = sname
            fc_step_results.append(step_eval)

        mean_fc_ap = float(np.mean([s["ap"] for s in fc_step_results]))
        mean_fc_auc = float(np.mean([s["auc"] for s in fc_step_results]))

        results["forward_chaining"]["models"][c.name] = {
            "steps": fc_step_results,
            "meanAp": mean_fc_ap,
            "meanAuc": mean_fc_auc,
            "cvAp": cv_ap,
            "cvAuc": cv_auc,
            "deltaAp": mean_fc_ap - cv_ap if cv_ap is not None else None,
            "deltaAuc": mean_fc_auc - cv_auc if cv_auc is not None else None,
        }

    out_file = exp_dir() / "results" / "temporal.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2))
    return results
