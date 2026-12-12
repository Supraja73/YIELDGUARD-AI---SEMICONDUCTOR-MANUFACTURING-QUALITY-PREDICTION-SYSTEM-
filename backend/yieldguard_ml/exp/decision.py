"""Task T7 & T8: Decision freeze and single hold-out evaluation.

Freeze protocol:
- Inspects comparison results against the preregistered alpha = 0.10 gate.
- Selects the winning model: retains legacy if no candidate achieves p < 0.10, or promotes candidate if p < 0.10.
- Freezes the decision, threshold, policy, expected metrics, environment, and hold-out hash to frozen.json.

Hold-out protocol:
- Unlocks the hold-out set via devdata.holdout_rows() (strictly single-use).
- Fits model(s) on all 1,253 development rows.
- Evaluates on 314 hold-out rows at the frozen threshold.
- Computes PR-AUC, ROC-AUC, confusion matrix, precision, recall, F1, F2, cost, and 95% bootstrap CIs.
- Writes holdout_result.json and seals the lock.
"""
from __future__ import annotations

import json
import platform
from datetime import UTC, datetime

import numpy as np
import numpy as np_lib
import pandas as pd_lib
import scipy as scipy_lib
import sklearn as sklearn_lib
from sklearn.metrics import average_precision_score, roc_auc_score

from .analysis import op_metrics
from .config import LEGACY_VERSION, ExpConfig, exp_dir
from .devdata import holdout_fingerprint, holdout_result_path, holdout_rows, load_dev
from .runner import score_of
from .stages import legacy, stage_e


def freeze_decision(cfg: ExpConfig | None = None) -> dict:
    if cfg is None:
        cfg = ExpConfig()
    load_dev()

    comp_file = exp_dir() / "results" / "comparison.json"
    if not comp_file.exists():
        from .comparison import run_comparison
        comp = run_comparison(cfg)
    else:
        comp = json.loads(comp_file.read_text())

    # Check replacement rule
    comparisons = comp["comparisons"]
    leg = comp["legacy"]
    qualifying = [c for c in comparisons if c["replacesLegacy"]]

    # Best candidate by AP
    top_cand = comparisons[0] if comparisons else None

    # Decision rule: replace ONLY if p < replace_alpha
    if qualifying:
        winner_comp = qualifying[0]
        replaces_legacy = True
        decision_reason = (
            f"Candidate '{winner_comp['name']}' achieved statistically significant improvement "
            f"over legacy model (p = {winner_comp['pOneSided']:.4f} < {cfg.replace_alpha})."
        )
        selected_model_name = winner_comp["name"]
    else:
        replaces_legacy = False
        decision_reason = (
            f"No candidate met the preregistered replacement criterion (Nadeau-Bengio corrected "
            f"one-sided p < {cfg.replace_alpha}). Top candidate '{top_cand['name'] if top_cand else 'none'}' "
            f"achieved AP {top_cand['apMean']:.3f} vs legacy {leg['apMean']:.3f} (+{top_cand['meanDiffAp']:.3f}), "
            f"but corrected SE is {top_cand['correctedSe']:.3f} giving p = {top_cand['pOneSided']:.3f} >= {cfg.replace_alpha}. "
            f"Per preregistered protocol: Retain legacy model '{leg['name']}' as active production model."
        )
        selected_model_name = leg["name"]

    # Threshold policies
    pol_file = exp_dir() / "results" / "threshold_policy.json"
    if not pol_file.exists():
        from .policies import run_threshold_policies
        policies = run_threshold_policies(cfg)
    else:
        policies = json.loads(pol_file.read_text())

    model_pols = policies.get(selected_model_name, {})
    chosen_policy_name = "f2" if "f2" in model_pols else "cost_10_1"
    chosen_pol_data = model_pols.get(chosen_policy_name, {})
    threshold = chosen_pol_data.get("threshold", 0.078429)

    frozen = {
        "frozenAt": datetime.now(UTC).isoformat(),
        "experimentId": cfg.as_dict().get("exp_id", "adv-001"),
        "legacyVersion": LEGACY_VERSION,
        "selectedModel": selected_model_name,
        "replacesLegacy": replaces_legacy,
        "decisionReason": decision_reason,
        "topCandidate": {
            "name": top_cand["name"] if top_cand else None,
            "apMean": top_cand["apMean"] if top_cand else None,
            "pOneSided": top_cand["pOneSided"] if top_cand else None,
            "bootstrapCi95": top_cand["bootstrapCi95"] if top_cand else None,
        },
        "threshold": threshold,
        "thresholdPolicy": chosen_policy_name,
        "policyMetricsDev": chosen_pol_data,
        "holdoutRowsSha256": holdout_fingerprint(),
        "seed": cfg.seed,
        "environment": {
            "python": platform.python_version(),
            "numpy": np_lib.__version__,
            "pandas": pd_lib.__version__,
            "scipy": scipy_lib.__version__,
            "scikit-learn": sklearn_lib.__version__,
        },
        "config": cfg.as_dict(),
    }

    frozen_file = exp_dir() / "frozen.json"
    frozen_file.write_text(json.dumps(frozen, indent=2))
    return frozen


def bootstrap_metric_cis(y_true: np.ndarray, scores: np.ndarray, threshold: float, cfg: ExpConfig, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(cfg.seed)
    pos = np.flatnonzero(y_true == 1)
    neg = np.flatnonzero(y_true == 0)

    ap_list, auc_list, f2_list, f1_list, rec_list, prec_list = [], [], [], [], [], []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        yb, sb = y_true[idx], scores[idx]
        ap_list.append(average_precision_score(yb, sb))
        auc_list.append(roc_auc_score(yb, sb))
        m = op_metrics(yb, sb >= threshold)
        rec_list.append(m["recall"] or 0.0)
        prec_list.append(m["precision"] or 0.0)
        f1_list.append(m["f1"] or 0.0)
        f2_list.append(m["f2"] or 0.0)

    def ci(vals):
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    return {
        "ap": ci(ap_list),
        "auc": ci(auc_list),
        "recall": ci(rec_list),
        "precision": ci(prec_list),
        "f1": ci(f1_list),
        "f2": ci(f2_list),
    }


def run_final_evaluation(cfg: ExpConfig | None = None) -> dict:
    if cfg is None:
        cfg = ExpConfig()
    frozen_file = exp_dir() / "frozen.json"
    if not frozen_file.exists():
        raise RuntimeError("frozen.json not found! Run `freeze` first.")
    frozen = json.loads(frozen_file.read_text())

    # Unlock hold-out set (guarded by devdata lock)
    X_te_df, y_te, test_rows = holdout_rows()
    X_te = X_te_df.to_numpy()

    # Load dev data
    dev = load_dev()
    X_tr = dev.X.to_numpy()
    y_tr = dev.y

    # Build candidates
    leg_cand = legacy()
    e_cands = stage_e(y_tr, cfg)
    cand_lookup = {c.name: c for c in [leg_cand] + e_cands}

    # Also resolve single model candidate if needed
    if frozen["selectedModel"] not in cand_lookup:
        from .space import make
        from .stages import all_rows
        all_r = all_rows(y_tr, cfg)
        for r in all_r:
            if r["name"] == frozen["selectedModel"]:
                cand_lookup[r["name"]] = make(r["model"], r["recipe"], r["imbalance"], r["hp"], r.get("stage", "c"))
                break

    selected_cand = cand_lookup[frozen["selectedModel"]]
    pipe = selected_cand.build(cfg.seed)
    pipe.fit(X_tr, y_tr)
    scores_te = score_of(pipe, X_te)

    # Primary metrics on hold-out
    ap = float(average_precision_score(y_te, scores_te))
    auc = float(roc_auc_score(y_te, scores_te))
    threshold = frozen["threshold"]
    pred_te = scores_te >= threshold
    op = op_metrics(y_te, pred_te)
    cost = float(op["fn"] * cfg.cost_fn + op["fp"] * cfg.cost_fp)
    cis = bootstrap_metric_cis(y_te, scores_te, threshold, cfg)

    result = {
        "evaluatedAt": datetime.now(UTC).isoformat(),
        "model": frozen["selectedModel"],
        "replacesLegacy": frozen["replacesLegacy"],
        "threshold": threshold,
        "thresholdPolicy": frozen["thresholdPolicy"],
        "holdoutRowsCount": len(y_te),
        "holdoutPositives": int(y_te.sum()),
        "holdoutMetrics": {
            "ap": ap,
            "auc": auc,
            "recall": op["recall"],
            "precision": op["precision"],
            "f1": op["f1"],
            "f2": op["f2"],
            "specificity": op["balancedAccuracy"] * 2 - op["recall"] if op["balancedAccuracy"] is not None and op["recall"] is not None else None,
            "tp": op["tp"],
            "fp": op["fp"],
            "fn": op["fn"],
            "tn": op["tn"],
            "cost": cost,
            "flaggedFraction": float(pred_te.mean()),
        },
        "bootstrap95Ci": cis,
    }

    # If top candidate is different from selected model (e.g. rank_avg vs legacy), also evaluate top candidate for paired comparison
    top_name = frozen.get("topCandidate", {}).get("name")
    if top_name and top_name != frozen["selectedModel"] and top_name in cand_lookup:
        top_cand = cand_lookup[top_name]
        pipe_top = top_cand.build(cfg.seed)
        pipe_top.fit(X_tr, y_tr)
        scores_top = score_of(pipe_top, X_te)
        ap_top = float(average_precision_score(y_te, scores_top))
        auc_top = float(roc_auc_score(y_te, scores_top))
        top_thresh = frozen.get("topCandidateThreshold", threshold)
        pred_top = scores_top >= top_thresh
        op_top = op_metrics(y_te, pred_top)
        cost_top = float(op_top["fn"] * cfg.cost_fn + op_top["fp"] * cfg.cost_fp)
        cis_top = bootstrap_metric_cis(y_te, scores_top, top_thresh, cfg)

        result["topCandidateHoldout"] = {
            "name": top_name,
            "ap": ap_top,
            "auc": auc_top,
            "threshold": top_thresh,
            "recall": op_top["recall"],
            "precision": op_top["precision"],
            "f1": op_top["f1"],
            "f2": op_top["f2"],
            "cost": cost_top,
            "tp": op_top["tp"],
            "fp": op_top["fp"],
            "fn": op_top["fn"],
            "tn": op_top["tn"],
            "bootstrap95Ci": cis_top,
        }

    # Save to both exp_dir / holdout_result.json (checked by devdata) and exp_dir / results / holdout_result.json
    out1 = holdout_result_path()
    out2 = exp_dir() / "results" / "holdout_result.json"
    out1.write_text(json.dumps(result, indent=2))
    out2.write_text(json.dumps(result, indent=2))
    return result
