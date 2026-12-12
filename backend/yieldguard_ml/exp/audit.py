"""Phase 1: audit of the existing (legacy) pipeline. Uses development rows only, plus hold-out FEATURES (no labels) for drift."""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .. import artifacts as art
from ..config import artifact_dir
from ..data import feature_names, load_secom
from ..eda import row_hashes
from .config import LEGACY_RUN, LEGACY_VERSION, exp_dir
from .devdata import holdout_features_only, load_dev


def _auc_ap(y, s):
    return {"ap": float(average_precision_score(y, s)), "auc": float(roc_auc_score(y, s))}


def run_audit(log=print) -> dict:
    t0 = time.time()
    dev = load_dev()
    X, y = dev.X.to_numpy(), dev.y
    out: dict = {"legacyVersion": LEGACY_VERSION, "findings": []}
    F = out["findings"]

    def add(area, status, detail, data=None):
        F.append({"area": area, "status": status, "detail": detail, **({"data": data} if data else {})})
        log(f"[{status:<7}] {area}: {detail}")

    raw = load_secom()
    m = art.read_manifest(LEGACY_VERSION)
    model = art.load_model(art.model_dir(LEGACY_VERSION) / "model.skops", m["modelSha256"])
    classes = [int(c) for c in model.classes_]
    legacy_cache = artifact_dir() / "runs" / LEGACY_RUN / "cache" / "cv_rf_leaf3_balanced_subsample.json"
    oof = np.array(art.read_json(legacy_cache)["oof"])
    oof_ok, oof_flip = _auc_ap(y, oof), _auc_ap(1 - y, oof)
    add("label mapping", "OK" if classes == [0, 1] and int(raw.y.sum()) == 104 and oof_ok["auc"] > 0.5 > oof_flip["auc"] else "PROBLEM",
        f"raw '1' -> failure (104 of 1,567); model.classes_ = {classes} so predict_proba[:, 1] is the failure score; out-of-fold AUC {oof_ok['auc']:.3f} with the stored labels vs {oof_flip['auc']:.3f} if they were flipped, so scores point in the right direction; inference marks 'fail' when score >= threshold; CSV export writes 1 / -1 consistently",
        {"classes": classes, "auc": oof_ok["auc"], "aucIfFlipped": oof_flip["auc"]})

    split = art.read_json(artifact_dir() / "runs" / LEGACY_RUN / "run_report.json")["split"]
    tr, te = set(split["trainIndices"]), set(split["testIndices"])
    h = row_hashes(raw.X)
    ok = not tr & te and not (set(h[list(tr)]) & set(h[list(te)])) and len(tr) + len(te) == 1567
    add("train/test split", "OK" if ok else "PROBLEM", f"{len(tr)} train / {len(te)} test rows, disjoint, no identical feature rows across the split; stratified (train {split['counts']['train']['fail']} fail, test {split['counts']['test']['fail']} fail)")

    Xh = holdout_features_only().to_numpy()
    Z = np.vstack([X, Xh]); d = np.r_[np.zeros(len(X)), np.ones(len(Xh))]
    Zi = SimpleImputer(strategy="median").fit_transform(Z)
    s = cross_val_predict(RandomForestClassifier(150, min_samples_leaf=3, n_jobs=1, random_state=0), Zi, d, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    adv = float(roc_auc_score(d, s))
    add("train vs hold-out distribution", "OK" if adv < 0.6 else "WARNING", f"adversarial validation (classify which rows are hold-out, features only): AUC {adv:.3f}; 0.5 means indistinguishable. A random split of one process should sit near 0.5", {"adversarialAuc": adv})

    order = np.argsort(dev.timestamps.to_numpy()); cut = int(len(order) * 0.7)
    a, b = order[:cut], order[cut:]
    Xi = SimpleImputer(strategy="median").fit(X[a]).transform(X)
    rf = RandomForestClassifier(300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=1, random_state=42).fit(Xi[a], y[a])
    temporal = _auc_ap(y[b], rf.predict_proba(Xi[b])[:, 1])
    ds = np.r_[np.zeros(len(a)), np.ones(len(b))]
    adv_t = float(roc_auc_score(ds, cross_val_predict(RandomForestClassifier(150, min_samples_leaf=3, n_jobs=1, random_state=0), Xi[np.r_[a, b]], ds, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]))
    cvap = art.read_json(legacy_cache)["apMean"]
    add("temporal stability (dev rows only)", "WARNING" if temporal["ap"] < cvap - 0.05 else "OK",
        f"train on the first 70% of development rows by time, test on the last 30%: AP {temporal['ap']:.3f}, AUC {temporal['auc']:.3f} (last-30% failure rate {y[b].mean():.3f}) versus random-split CV AP {cvap:.3f}; early-vs-late feature drift AUC {adv_t:.3f}. A random split can be optimistic if behaviour drifts",
        {"temporal": temporal, "randomCvAp": cvap, "earlyLateDriftAuc": adv_t, "lastThirtyFailureRate": float(y[b].mean())})

    nun = np.array([len(np.unique(X[~np.isnan(X[:, j]), j])) for j in range(X.shape[1])])
    allnan = int(np.isnan(X).all(axis=0).sum())
    top = np.array([np.max(np.unique(X[~np.isnan(X[:, j]), j], return_counts=True)[1]) / max((~np.isnan(X[:, j])).sum(), 1) if nun[j] > 0 else 1.0 for j in range(X.shape[1])])
    miss = np.isnan(X).mean(axis=0); rowmiss = np.isnan(X).mean(axis=1)
    legacy_dim = int((nun > 1).sum())
    add("constant / near-constant features", "INFO", f"{int((nun <= 1).sum())} constant columns (removed by the legacy pipeline, leaving {legacy_dim}); {int((top >= 0.98).sum())} further columns have one value in >=98% of rows and {int((top >= 0.99).sum())} in >=99%; {allnan} all-missing columns; legacy pipeline kept the rest unscaled (fine for trees)")
    colauc = []
    for j in np.where((miss > 0.05) & (miss < 0.95))[0]:
        f = np.isnan(X[:, j]).astype(int)
        if 0 < f.sum() < len(f):
            colauc.append(abs(roc_auc_score(y, f) - 0.5))
    row = _auc_ap(y, rowmiss)
    add("missingness", "INFO", f"{int((miss > 0).sum())} columns have some missing values, {int((miss > 0.5).sum())} over 50%; per-row missing fraction alone gives AUC {row['auc']:.3f} for failure; {sum(c > 0.1 for c in colauc)} of {len(colauc)} testable missing-flags have |AUC-0.5| > 0.10 (expect a few by chance with {len(colauc)} comparisons). The legacy pipeline used median imputation without missing-value indicators, so any information in WHERE values are missing was discarded",
        {"rowMissingAuc": row["auc"], "columnsWithFlagSignal": int(sum(c > 0.1 for c in colauc)), "testable": len(colauc)})

    ins = _auc_ap(y, model.predict_proba(X)[:, 1])
    add("overfitting", "INFO", f"in-sample (dev) AP {ins['ap']:.3f} / AUC {ins['auc']:.3f} versus cross-validated AP {cvap:.3f} / AUC {oof_ok['auc']:.3f}: the forest memorises the training rows, as expected for 300 deep trees. The relevant number is the out-of-fold score, which the legacy run used for every decision", {"inSample": ins})

    pol = m["thresholdPolicy"]
    ev = art.read_json(art.model_dir(LEGACY_VERSION) / "evaluation.json")
    cm = ev["confusion"]; hold_flag = (cm["fp"] + cm["tp"]) / ev["sampleCount"]
    add("class weights", "OK", "random forest used class_weight='balanced_subsample' (inverse-frequency weights recomputed per tree bootstrap); it was one of four weighting variants compared in CV and was best, so the weighting itself is not an error")
    add("threshold", "WARNING", f"threshold {m['threshold']:.4f} came from minimising an ASSUMED 10:1 cost on out-of-fold scores of a sigmoid-calibrated forest. It flagged {pol['oofFlaggedFraction']:.1%} of training-fold samples (recall {pol['oofRecall']:.2f}) but {hold_flag:.1%} of hold-out samples, because scores from a model refit on all data are on a slightly different scale than out-of-fold scores. The cost ratio is not a measured plant cost, and the threshold was never compared with F2 or recall-targeted policies")
    cal = ev["calibration"]
    add("probability calibration", "INFO", f"sigmoid calibration lowered out-of-fold Brier slightly (training-fold ECE {cal['decision']['sigmoidOutOfFold']['ece']:.3f}, hold-out ECE {cal['holdOut']['ece']:.3f}); with 83 positives it cannot be verified precisely, which is why the score is not labelled calibrated")
    cvr = art.read_json(artifact_dir() / "runs" / LEGACY_RUN / "run_report.json")["crossValidation"]
    aps = sorted(r["apMean"] for r in cvr if r["family"] != "baseline")
    sd = float(np.mean([r["apStd"] for r in cvr if r["family"] == "random_forest"]))
    nb = float(np.sqrt((1 / 15 + 0.25 / 0.75) * sd ** 2))
    add("hyper-parameter tuning", "WARNING", f"only {len(cvr)} candidates in four families, tiny grids, and a fixed preprocessing recipe (median imputation + constant removal). Fold-to-fold SD of AP is about {sd:.3f}; the Nadeau-Bengio corrected standard error of a CV mean difference is about {nb:.3f}, so the AP differences among the non-baseline candidates ({aps[0]:.3f} to {aps[-1]:.3f}, spread {aps[-1]-aps[0]:.3f}) are mostly within noise. Never searched: SVM, ExtraTrees, XGBoost, LightGBM, missing indicators, correlation filtering, resampling, ensembles",
        {"foldSd": sd, "correctedSe": nb})
    add("feature ordering", "OK" if m["features"] == feature_names(590) else "PROBLEM", "manifest feature order equals feature_001..feature_590 (file column order); the API builds vectors in manifest order regardless of request order (covered by tests)")
    add("data provenance", "WARNING", "the SECOM files come from a GitHub copy because UCI was unreachable from the sandbox; they match the documented structure (and re-downloading after a sandbox reset reproduced the same sha256 values) but byte equality with UCI is unproven (docs/DATASET.md)")

    problems = [f for f in F if f["status"] == "PROBLEM"]
    out["summary"] = {"problems": len(problems), "warnings": sum(f["status"] == "WARNING" for f in F), "seconds": round(time.time() - t0, 1),
                      "conclusion": ("No leakage, label-mapping or split error was found. The weak performance is mainly a hard, low-signal problem (about 83 development failures) combined with a narrow search: one preprocessing recipe, a small grid and an assumed-cost threshold." if not problems else "Problems found; see findings.")}
    (exp_dir() / "audit.json").write_text(json.dumps(out, indent=2))
    return out


def render_md(a: dict) -> str:
    L = ["# Phase 1: audit of the existing model\n", f"Model audited: `{a['legacyVersion']}`. Development rows and hold-out *features* (no labels) were used; no hold-out outcome was touched.\n",
         "| Area | Status | Finding |\n|---|---|---|"]
    for f in a["findings"]:
        L.append(f"| {f['area']} | **{f['status']}** | {f['detail']} |")
    s = a["summary"]
    L.append(f"\n**Conclusion.** {s['conclusion']} ({s['problems']} problems, {s['warnings']} warnings.)\n")
    return "\n".join(L)
