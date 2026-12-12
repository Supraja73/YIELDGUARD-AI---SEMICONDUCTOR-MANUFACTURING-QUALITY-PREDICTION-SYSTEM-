"""End-to-end experiment. Order is fixed so the hold-out set cannot influence any decision:

 1 load + validate   2 EDA   3 stratified hold-out split (+ leakage check)   4 repeated-CV comparison on TRAIN only
 5 per-family best + final-family rule (CV only)   6 calibration decision (OOF only)   7 threshold per model (OOF only)
 8 refit on TRAIN   9 ONE evaluation on the hold-out set   10 write artifacts
"""
from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from . import __version__, tracking
from .artifacts import model_dir, read_registry, save_model, write_json
from .calibration import calibration_adequate, calibration_summary
from .config import ExperimentConfig, artifact_dir
from .crossval import cross_validate, pick_best_per_family, select_final
from .data import SecomData
from .eda import run_eda
from .evaluate import bootstrap_ci, metrics_at, pr_curve, roc_points, threshold_sweep
from .explain import Explainer
from .pipelines import COMPLEXITY, LABELS, Candidate, candidate_grid
from .reference import build_reference
from .splits import assert_no_leakage, cv_splitter, make_holdout_split
from .threshold import select_threshold_cost

SHORT = {"baseline": "baseline", "logistic_regression": "lr", "random_forest": "rf", "hist_gradient_boosting": "hgb"}
DATASET_ID = "secom-uci-179-holdout"


def _calibrated(cand: Candidate, seed: int) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(cand.build(seed), method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=seed), ensemble=False)


def _oof_calibrated(cand: Candidate, X: np.ndarray, y: np.ndarray, splitter, seed: int) -> np.ndarray:
    s, n = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in splitter.split(X, y):
        m = _calibrated(cand, seed).fit(X[tr], y[tr])
        s[va] += m.predict_proba(X[va])[:, 1]
        n[va] += 1
    return s / np.maximum(n, 1)


def run_id_for(cfg: ExperimentConfig, fingerprint: str, cands: list[Candidate]) -> str:
    """Same data + config + candidate definitions => same run id, so interrupted runs resume and results are reproducible."""
    blob = json.dumps({"cfg": cfg.as_dict(), "data": fingerprint, "cands": [(c.name, c.params) for c in cands], "code": __version__}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def _cached(path: Path, compute: Callable[[], dict]) -> dict:
    """Persist an expensive, deterministic result so an interrupted run resumes instead of restarting."""
    if path.exists():
        d = json.loads(path.read_text())
        d["oof"] = np.array(d["oof"])
        return d
    d = compute()
    write_json(path, {**d, "oof": [float(x) for x in d["oof"]]})
    return d


def run_training(data: SecomData, cfg: ExperimentConfig | None = None, candidates: list[Candidate] | None = None,
                 root: Path | None = None, log: Callable[[str], None] = print, dataset_label: str = DATASET_ID,
                 provenance: dict | None = None) -> dict:
    cfg = cfg or ExperimentConfig()
    candidates = candidates or candidate_grid()
    root = root or artifact_dir()
    X, y = data.X, data.y
    names = data.feature_names
    run_id = run_id_for(cfg, data.fingerprint, candidates)
    log(f"Run {run_id}: {len(y)} samples, {int(y.sum())} failures, {len(names)} features")

    # 2-3 EDA, split, leakage guard
    eda = run_eda(data)
    train_idx, test_idx = make_holdout_split(y, cfg.test_size, cfg.seed)
    assert_no_leakage(X, train_idx, test_idx)
    Xtr, ytr, Xte, yte = X.iloc[train_idx], y[train_idx], X.iloc[test_idx], y[test_idx]
    counts = {"train": {"pass": int((ytr == 0).sum()), "fail": int(ytr.sum())}, "test": {"pass": int((yte == 0).sum()), "fail": int(yte.sum())}}
    log(f"Split: train {counts['train']}, test {counts['test']} (test untouched until step 9)")
    splitter = cv_splitter(cfg.cv_splits, cfg.cv_repeats, cfg.seed)

    # 4-5 CV comparison on the training portion only
    log(f"Cross-validating {len(candidates)} candidates ({cfg.cv_splits}-fold x {cfg.cv_repeats} repeats, same folds for all)")
    cache = root / "runs" / run_id / "cache"
    results = []
    for c in candidates:
        hit = (cache / f"cv_{c.name}.json").exists()
        r = _cached(cache / f"cv_{c.name}.json", lambda c=c: cross_validate(c, Xtr, ytr, splitter, cfg.seed, log))
        if hit:
            log(f"  {c.name:<28} AP {r['apMean']:.3f} ± {r['apStd']:.3f}   (resumed from cache)")
        results.append(r)
    by_name = {c.name: c for c in candidates}
    best = pick_best_per_family(results)
    chosen, rule = select_final(best, COMPLEXITY)
    log(f"Selected family (CV only): {chosen['family']} via {chosen['name']}  [{rule['rule']}]")

    # 6 calibration decision for the selected model, using out-of-fold scores only
    chosen_c = by_name[chosen["name"]]
    raw_cal = calibration_summary(ytr, chosen["oof"])
    Xtr_np = Xtr.to_numpy(dtype=np.float64)
    cal_oof = _cached(cache / f"cal_{chosen_c.name}.json", lambda: {"oof": _oof_calibrated(chosen_c, Xtr_np, ytr, splitter, cfg.seed)})["oof"]
    sig_cal = calibration_summary(ytr, cal_oof)
    use_calibrated = sig_cal["brier"] < raw_cal["brier"] - 1e-4
    final_oof = cal_oof if use_calibrated else chosen["oof"]
    final_cal = sig_cal if use_calibrated else raw_cal
    prob_calibrated = bool(calibration_adequate(final_cal, cfg.calibration_max_ece, cfg.calibration_min_brier_skill))
    calibration_decision = {
        "rawOutOfFold": raw_cal, "sigmoidOutOfFold": sig_cal, "usedSigmoidCalibration": bool(use_calibrated),
        "rule": f"use sigmoid calibration only if out-of-fold Brier improves; scores are called calibrated only if ECE <= {cfg.calibration_max_ece} and Brier skill > {cfg.calibration_min_brier_skill}",
        "scoresDeclaredCalibrated": prob_calibrated,
    }
    log(f"Calibration: raw Brier {raw_cal['brier']:.4f} (skill {raw_cal['brierSkill']:.3f}); sigmoid {sig_cal['brier']:.4f} (skill {sig_cal['brierSkill']:.3f}); declared calibrated: {prob_calibrated}")

    # validation gate: CV only, never the hold-out
    base = best["baseline"] if "baseline" in best else None
    gate_ok, reason = False, "no baseline in this run"
    if base is not None:
        se = chosen["apStd"] / np.sqrt(chosen["folds"])
        margin = chosen["apMean"] - base["apMean"]
        gate_ok = bool(margin > 2 * se)
        reason = f"mean CV average precision {chosen['apMean']:.3f} vs baseline {base['apMean']:.3f}; margin {margin:.3f} {'>' if gate_ok else '<='} 2 SE ({2 * se:.3f})"
    log(f"Validation gate (CV only): {'PASS' if gate_ok else 'FAIL'}: {reason}")

    # 7-10 per family: threshold (OOF), refit (train), single test evaluation, artifacts
    reference = build_reference(Xtr, cfg.reference_bins)
    run_dir = root / "runs" / run_id
    ref_hash = write_json(run_dir / "reference.json", {"datasetId": dataset_label, "trainSamples": len(ytr), "features": reference})
    now = datetime.now(UTC).isoformat()
    env = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    xte = Xte.to_numpy(dtype=np.float64)
    versions: list[dict] = []
    log("Final fit and one-time hold-out evaluation")
    for fam, r in best.items():
        cand = by_name[r["name"]]
        is_final = fam == chosen["family"]
        oof = final_oof if is_final else r["oof"]
        thr = select_threshold_cost(ytr, oof, cfg.cost_fn, cfg.cost_fp)
        model = _calibrated(cand, cfg.seed).fit(Xtr_np, ytr) if (is_final and use_calibrated) else cand.build(cfg.seed).fit(Xtr_np, ytr)
        score = model.predict_proba(xte)[:, 1]
        m = metrics_at(yte, score, thr["threshold"])
        cm = {k: v for k, v in zip(("tn", "fp", "fn", "tp"), (int(((yte == 0) & (score < thr["threshold"])).sum()), int(((yte == 0) & (score >= thr["threshold"])).sum()), int(((yte == 1) & (score < thr["threshold"])).sum()), int(((yte == 1) & (score >= thr["threshold"])).sum())))}
        ci = bootstrap_ci(yte, score, thr["threshold"], cfg.bootstrap_resamples, cfg.seed)
        if is_final:
            # Publishing rule, added after the first hold-out look and only ever able to REDUCE what is claimed: the label
            # "calibrated" additionally requires the hold-out to meet the same bounds. It cannot affect model choice,
            # calibration method, threshold or any metric (all fixed above from training folds).
            holdout_ok = bool(calibration_adequate(calibration_summary(yte, score), cfg.calibration_max_ece, cfg.calibration_min_brier_skill))
            calibration_decision["scoresDeclaredCalibratedOutOfFold"] = prob_calibrated
            calibration_decision["holdOutConfirms"] = holdout_ok
            prob_calibrated = bool(prob_calibrated and holdout_ok)
            calibration_decision["scoresDeclaredCalibrated"] = prob_calibrated
            calibration_decision["rule"] += "; the published label also requires the hold-out ECE and Brier skill to meet the same bounds (reporting only)"
            log(f"  Published calibration label: {prob_calibrated} (training folds OK: {calibration_decision['scoresDeclaredCalibratedOutOfFold']}, hold-out confirms: {holdout_ok})")
        explainer = Explainer.check(model, names, xte[:1]) if fam != "baseline" else None
        version = f"secom-{SHORT[fam]}-{run_id}"
        calibrated_flag = (prob_calibrated if is_final else False) if fam != "baseline" else None
        evaluation = {
            "modelVersion": version, "datasetId": dataset_label,
            "splitStrategy": f"Stratified random hold-out ({int((1 - cfg.test_size) * 100)}/{int(cfg.test_size * 100)}, seed {cfg.seed}); model and threshold chosen by {cfg.cv_splits}-fold x {cfg.cv_repeats} repeated stratified CV on the training portion only",
            "evaluatedAt": now, "sampleCount": len(yte), "failureCount": int(yte.sum()), "threshold": thr["threshold"],
            "metrics": {k: m[k] for k in ("precision", "recall", "f1", "prAuc", "rocAuc", "balancedAccuracy")},
            "accuracy": m["accuracy"], "specificity": m["specificity"], "confusion": cm,
            "prCurve": pr_curve(yte, score), "rocCurve": roc_points(yte, score), "thresholds": threshold_sweep(yte, score, thr["threshold"]),
            "classCounts": counts, "noSkillPrAuc": float(yte.mean()), "confidenceIntervals95": ci,
            "crossValidation": {k: r[k] for k in ("apMean", "apStd", "aucMean", "aucStd", "folds")},
            "calibration": {"holdOut": calibration_summary(yte, score), "outOfFold": final_cal if is_final else None, "decision": calibration_decision if is_final else None},
            "thresholdPolicy": thr, "seed": cfg.seed, "dataFingerprint": data.fingerprint, "environment": env,
        }
        mdir = model_dir(version, root)
        model_sha = save_model(model, mdir / "model.skops")
        eval_sha = write_json(mdir / "evaluation.json", evaluation)
        manifest = {
            "version": version, "family": fam, "label": LABELS[fam] + (" (selected)" if is_final else ""),
            "selectedFinal": is_final, "trainedAt": now, "runId": run_id, "modelSha256": model_sha, "evaluationSha256": eval_sha, "referenceSha256": ref_hash,
            "config": {**r["params"], "calibration": "sigmoid" if (is_final and use_calibrated) else "none", "seed": cfg.seed},
            "features": names, "preprocessing": list(cand.preprocessing), "threshold": thr["threshold"], "thresholdPolicy": thr,
            "probabilityCalibrated": calibrated_flag, "explanationSupported": explainer is not None,
            "explanationUnit": explainer.unit if explainer else None, "explanationTopK": cfg.explanation_top_k,
            "maxMissingFraction": cfg.max_missing_fraction, "evaluationDatasetId": dataset_label,
            "validated": bool(is_final and gate_ok), "validationGate": {"passed": bool(is_final and gate_ok), "reason": reason if is_final else "Only the selected family is eligible for validation."},
            "dataFingerprint": data.fingerprint, "environment": env, "code": __version__,
        }
        write_json(mdir / "manifest.json", manifest)
        versions.append({"version": version, "config": manifest["config"], "threshold": thr["threshold"], "metrics": evaluation["metrics"], "manifest": manifest})
        pa = lambda v: "n/a" if v is None else f"{v:.3f}"
        log(f"  {version:<28} thr {thr['threshold']:.4f}  P {pa(m['precision'])}  R {pa(m['recall'])}  PR-AUC {pa(m['prAuc'])}  ROC-AUC {pa(m['rocAuc'])}  explain={'yes' if explainer else 'no'}")

    report = {
        "runId": run_id, "createdAt": now, "config": cfg.as_dict(), "environment": env, "provenance": provenance or {}, "dataFingerprint": data.fingerprint,
        "split": {"strategy": "stratified hold-out", "seed": cfg.seed, "testSize": cfg.test_size, "counts": counts, "trainIndices": [int(i) for i in train_idx], "testIndices": [int(i) for i in test_idx]},
        "eda": eda,
        "crossValidation": [{k: v for k, v in r.items() if k != "oof"} for r in results],
        "selection": {**rule, "chosenCandidate": chosen["name"], "perFamilyBest": {k: v["name"] for k, v in best.items()}},
        "calibration": calibration_decision, "validationGate": {"passed": gate_ok, "reason": reason},
        "versions": [v["version"] for v in versions], "selectedVersion": next(v["version"] for v in versions if v["manifest"]["selectedFinal"]),
    }
    write_json(run_dir / "run_report.json", report)
    tracking.log_run(run_id, versions)
    reg = read_registry(root)
    log(f"Done. Selected {report['selectedVersion']}. Active model: {reg.get('active') or 'none (run `promote`)'}")
    return report
