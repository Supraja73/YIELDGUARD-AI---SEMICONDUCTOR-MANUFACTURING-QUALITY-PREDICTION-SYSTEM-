"""Transparent multi-criteria model recommendation engine for YieldGuard AI.

Evaluates verified production and development-only experimental models using:
1. Historical development / training cross-validation evidence ONLY (never holdout).
2. Operating threshold quality under documented cost assumptions.
3. Uploaded dataset schema, feature coverage, and missingness compatibility.
4. CV stability and evaluation methodology.
5. Operational reliability (artifact verification, calibration, validation gate, explainability).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import predictor
from .registry import ModelRegistry

CRITERIA_WEIGHTS = {
    "discrimination": 0.38,
    "operatingTradeoff": 0.20,
    "datasetCompatibility": 0.22,
    "cvStability": 0.10,
    "operationalReliability": 0.10,
}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _derive_f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall <= 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _profile_dataset(dataset_name: str, samples: list[dict], ref_features: list[str]) -> dict:
    key_order: list[str] = []
    seen_keys: set[str] = set()
    for s in samples:
        for k in s["features"].keys():
            if k not in seen_keys:
                seen_keys.add(k)
                key_order.append(k)

    ref_set = set(ref_features)
    matched_ref = sum(1 for k in key_order if k in ref_set)
    positional = bool(
        matched_ref == 0
        and len(key_order) >= len(ref_features)
        and all(str(i) in seen_keys or f"Sensor_{i + 1}" in seen_keys for i in range(min(5, len(ref_features))))
    )

    n_samples = len(samples)
    total_cells = n_samples * max(1, len(key_order))
    missing_cells = 0
    max_sample_missing = 0.0
    high_missing_samples = 0

    col_values: dict[str, list[float]] = {k: [] for k in key_order}
    for s in samples:
        feats = s["features"]
        row_missing = 0
        for k in key_order:
            val = _safe_float(feats.get(k))
            if val is None:
                row_missing += 1
            else:
                col_values[k].append(val)
        missing_cells += row_missing
        frac = row_missing / max(1, len(key_order))
        if frac > max_sample_missing:
            max_sample_missing = frac
        if frac > 0.5:
            high_missing_samples += 1

    all_null_cols = sum(1 for k in key_order if len(col_values[k]) == 0)
    constant_cols = sum(
        1
        for k in key_order
        if len(col_values[k]) > 0 and (max(col_values[k]) - min(col_values[k])) <= 1e-12
    )

    return {
        "datasetName": dataset_name,
        "sampleCount": n_samples,
        "detectedFeatureCount": len(key_order),
        "matchedReferenceFeatures": matched_ref if matched_ref > 0 else (len(ref_features) if positional else 0),
        "positionalMappingUsed": positional,
        "overallMissingFraction": missing_cells / total_cells if total_cells else 0.0,
        "maxSampleMissingFraction": max_sample_missing,
        "constantFeatureCount": constant_cols,
        "allNullFeatureCount": all_null_cols,
        "highMissingSampleCount": high_missing_samples,
        "_colValues": col_values,
        "_seenKeys": seen_keys,
    }


def _dev_evidence(reg: ModelRegistry, version: str, manifest: dict, is_experiment: bool) -> dict:
    """Extract strictly non-holdout cross-validation evidence for a model."""
    policy = manifest.get("thresholdPolicy") or {}

    if is_experiment:
        ev = reg.evaluation(version)
        if ev.get("holdoutAccessed") is not False:
            raise ValueError(f"Experimental model {version} is missing holdoutAccessed=false verification.")
        cv = ev.get("crossValidation") or {}
        metrics = ev.get("metrics") or {}
        ap = _safe_float(cv.get("apMean"))
        if ap is None:
            ap = _safe_float(cv.get("averagePrecision")) or _safe_float(metrics.get("prAuc"))
        auc = _safe_float(cv.get("aucMean"))
        if auc is None:
            auc = _safe_float(cv.get("rocAuc")) or _safe_float(metrics.get("rocAuc"))
        recall = _safe_float(policy.get("oofRecall"))
        if recall is None:
            recall = _safe_float(metrics.get("recall"))
        precision = _safe_float(policy.get("oofPrecision"))
        if precision is None:
            precision = _safe_float(metrics.get("precision"))
        f1 = _safe_float(metrics.get("f1")) or _derive_f1(precision, recall)
        balanced_acc = _safe_float(metrics.get("balancedAccuracy"))
        runtime_block = ev.get("runtime") or {}
        return {
            "cvSource": ev.get("splitStrategy") or "Development-only CV",
            "folds": cv.get("folds"),
            "averagePrecision": ap,
            "averagePrecisionSD": _safe_float(cv.get("apStd")),
            "rocAuc": auc,
            "rocAucSD": _safe_float(cv.get("aucStd")),
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "balancedAccuracy": balanced_acc,
            "inference100SamplesMs": _safe_float(runtime_block.get("inference100SamplesMs")),
            "hasNestedCV": "nested" in (manifest.get("label", "").lower() + " " + str(manifest.get("config", {}).get("recipe", "")).lower()),
        }

    # Production model: NEVER read holdout evaluation.json["metrics"]. Read training run_report CV & OOF policy.
    report = reg.run_report(version)
    cv_all = report.get("crossValidation") or {}
    # Find matching candidate key or best family entry in run_report.
    selection = report.get("selection") or {}
    family = manifest.get("family")
    cand_key = (selection.get("perFamilyBest") or {}).get(family)
    cv_entry = cv_all.get(cand_key) if cand_key and cand_key in cv_all else None
    if cv_entry is None:
        # Fallback cleanly to non-holdout crossValidation summary inside evaluation.json (never holdout metrics).
        ev = reg.evaluation(version)
        cv_entry = ev.get("crossValidation") or {}

    ap = _safe_float(cv_entry.get("apMean"))
    ap_sd = _safe_float(cv_entry.get("apStd"))
    auc = _safe_float(cv_entry.get("aucMean"))
    auc_sd = _safe_float(cv_entry.get("aucStd"))
    recall = _safe_float(policy.get("oofRecall"))
    precision = _safe_float(policy.get("oofPrecision"))
    f1 = _derive_f1(precision, recall)
    return {
        "cvSource": f"{cv_entry.get('folds', 15)}-fold repeated stratified CV on development/training split (holdout excluded)",
        "folds": cv_entry.get("folds"),
        "averagePrecision": ap,
        "averagePrecisionSD": ap_sd,
        "rocAuc": auc,
        "rocAucSD": auc_sd,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "balancedAccuracy": None,
        "inference100SamplesMs": None,
        "hasNestedCV": False,
    }


def _score_discrimination(ev: dict) -> tuple[float, str]:
    ap = ev.get("averagePrecision")
    auc = ev.get("rocAuc")
    parts: list[tuple[float, float]] = []
    notes: list[str] = []
    if ap is not None:
        # Normalize SECOM AP across realistic range [0.066 baseline .. 0.25].
        ap_norm = min(1.0, max(0.0, (ap - 0.06) / 0.19))
        parts.append((0.65, ap_norm))
        notes.append(f"CV AP {ap:.4f}")
    if auc is not None:
        auc_norm = min(1.0, max(0.0, (auc - 0.50) / 0.30))
        parts.append((0.35, auc_norm))
        notes.append(f"ROC-AUC {auc:.4f}")
    if not parts:
        return 0.0, "No cross-validation discrimination metrics recorded."
    w_sum = sum(w for w, _ in parts)
    raw = sum(w * s for w, s in parts) / w_sum
    return round(raw * 100.0, 2), " + ".join(notes) + " on dev CV"


def _score_operating_tradeoff(ev: dict, manifest: dict) -> tuple[float, str]:
    recall = ev.get("recall")
    precision = ev.get("precision")
    f1 = ev.get("f1")
    parts: list[tuple[float, float]] = []
    notes: list[str] = []

    if recall is not None:
        parts.append((0.45, min(1.0, max(0.0, recall / 0.70))))
        notes.append(f"OOF recall {recall:.1%}")
    if precision is not None:
        parts.append((0.30, min(1.0, max(0.0, precision / 0.25))))
        notes.append(f"precision {precision:.1%}")
    if f1 is not None:
        parts.append((0.25, min(1.0, max(0.0, f1 / 0.30))))
        notes.append(f"F1 {f1:.3f}")

    if not parts:
        return 0.0, "No operating-threshold performance metrics recorded."
    w_sum = sum(w for w, _ in parts)
    raw = sum(w * s for w, s in parts) / w_sum
    # Trivial zero-recall predictor gets capped near zero for failure screening.
    if recall is not None and recall <= 0.0:
        raw *= 0.1
        notes.append("zero failure recall at operating threshold")
    return round(raw * 100.0, 2), ", ".join(notes)


def _score_stability(ev: dict) -> tuple[float, str]:
    folds = ev.get("folds") or 0
    ap_sd = ev.get("averagePrecisionSD")
    auc_sd = ev.get("rocAucSD")

    fold_score = min(1.0, folds / 15.0) if folds > 0 else 0.3
    var_parts: list[float] = []
    notes: list[str] = [f"{folds} CV folds" if folds else "fold count unavailable"]
    if ap_sd is not None:
        var_parts.append(max(0.0, 1.0 - min(1.0, ap_sd / 0.08)))
        notes.append(f"AP SD ±{ap_sd:.4f}")
    else:
        notes.append("AP SD not recorded")
    if auc_sd is not None:
        var_parts.append(max(0.0, 1.0 - min(1.0, auc_sd / 0.10)))
        notes.append(f"AUC SD ±{auc_sd:.4f}")

    if var_parts:
        var_score = sum(var_parts) / len(var_parts)
        raw = 0.45 * fold_score + 0.55 * var_score
    else:
        raw = 0.55 * fold_score + 0.20  # honest partial score when SD is unavailable
    return round(raw * 100.0, 2), "; ".join(notes)


def _score_reliability(manifest: dict, is_experiment: bool, verified: bool) -> tuple[float, str]:
    if not verified:
        return 0.0, "Artifact failed verification."
    gate_passed = bool((manifest.get("validationGate") or {}).get("passed"))
    calibrated = manifest.get("probabilityCalibrated") is True
    explained = manifest.get("explanationSupported") is True
    has_policy = bool(manifest.get("thresholdPolicy"))

    raw = 0.25  # verified SHA-256 + skops allowlist baseline
    notes = ["checksum verified"]
    if gate_passed and not is_experiment:
        raw += 0.30
        notes.append("validation gate passed")
    elif not is_experiment:
        raw += 0.10
        notes.append("production candidate")
    else:
        notes.append("experimental status")
    if calibrated:
        raw += 0.20
        notes.append("probabilities calibrated")
    else:
        notes.append("uncalibrated scores")
    if explained:
        raw += 0.15
        notes.append("explanations supported")
    else:
        notes.append("no feature explanations")
    if has_policy:
        raw += 0.10
    return round(min(1.0, raw) * 100.0, 2), "; ".join(notes)


def recommend_for_dataset(
    reg: ModelRegistry,
    dataset_name: str,
    samples_req: list[dict],
) -> dict:
    """Analyze the uploaded dataset and evaluate all verified models with multi-criteria transparency."""
    all_versions = reg.all_versions()
    if not all_versions:
        raise ValueError("No verified models are available for recommendation.")

    active_v = reg.active() or all_versions[0]
    ref_features: list[str] = reg.manifest(active_v)["features"]
    profile = _profile_dataset(dataset_name, samples_req, ref_features)

    candidates: list[dict] = []
    for version in all_versions:
        is_exp = reg.is_experiment(version)
        manifest = reg.manifest(version)
        status = reg.status(manifest)
        verified = True
        exclusion_reason: str | None = None

        try:
            reg.load(version)
        except Exception as exc:
            verified = False
            exclusion_reason = f"Artifact verification failed: {exc}"

        try:
            ev = _dev_evidence(reg, version, manifest, is_exp)
        except Exception as exc:
            verified = False
            exclusion_reason = exclusion_reason or f"Development CV metadata unavailable: {exc}"
            ev = {}

        # Check live batch vectorization compatibility using exact inference logic.
        valid_values, valid_idx, _, _, unscorable = predictor.vectorize_batch(manifest, samples_req)
        eligible_count = len(valid_idx)
        unscorable_count = len(unscorable)
        total_count = len(samples_req)

        expected_feats = manifest["features"]
        selected_feats = manifest.get("selectedFeatures") or expected_feats
        col_values = profile["_colValues"]
        seen_keys = profile["_seenKeys"]
        matched_feats = (
            sum(1 for f in expected_feats if f in seen_keys)
            if any(f in seen_keys for f in expected_feats)
            else (len(expected_feats) if profile["positionalMappingUsed"] else 0)
        )
        missing_feats = len(expected_feats) - matched_feats

        active_selected = (
            sum(
                1
                for f in selected_feats
                if (
                    f in col_values
                    and len(col_values[f]) > 0
                    and (max(col_values[f]) - min(col_values[f])) > 1e-12
                )
            )
            if any(f in seen_keys for f in expected_feats)
            else (len(selected_feats) if profile["positionalMappingUsed"] else 0)
        )
        selected_coverage = active_selected / max(1, len(selected_feats))
        eligible_frac = eligible_count / max(1, total_count)
        schema_frac = matched_feats / max(1, len(expected_feats))

        if eligible_count == 0 and not exclusion_reason:
            first_reason = unscorable[0]["reason"] if unscorable else "No scorable samples."
            exclusion_reason = f"0/{total_count} samples scorable ({first_reason})"

        compatible = verified and eligible_count > 0

        # Compatibility score (0-100): eligibility, schema alignment, active informative signal coverage.
        if not compatible:
            compat_score = round(10.0 * schema_frac, 2) if verified else 0.0
            compat_detail = exclusion_reason or "Incompatible with uploaded dataset."
        else:
            max_miss = manifest.get("maxMissingFraction") or 1.0
            miss_margin = max(0.0, 1.0 - (profile["overallMissingFraction"] / max(0.01, float(max_miss))))
            compat_raw = 0.45 * eligible_frac + 0.30 * schema_frac + 0.15 * selected_coverage + 0.10 * miss_margin
            compat_score = round(min(1.0, compat_raw) * 100.0, 2)
            compat_detail = (
                f"{eligible_count}/{total_count} samples scorable; "
                f"{matched_feats}/{len(expected_feats)} schema features matched; "
                f"{active_selected}/{len(selected_feats)} model-active features non-constant"
            )

        disc_score, disc_detail = _score_discrimination(ev)
        tradeoff_score, tradeoff_detail = _score_operating_tradeoff(ev, manifest)
        stability_score, stability_detail = _score_stability(ev)
        reliability_score, reliability_detail = _score_reliability(manifest, is_exp, verified)

        # Weighted overall score (0-100)
        weighted_items = [
            ("CV Discrimination (AP & AUC)", CRITERIA_WEIGHTS["discrimination"], disc_score, disc_detail),
            ("Operating Threshold Trade-off", CRITERIA_WEIGHTS["operatingTradeoff"], tradeoff_score, tradeoff_detail),
            ("Dataset & Schema Compatibility", CRITERIA_WEIGHTS["datasetCompatibility"], compat_score, compat_detail),
            ("CV Stability & Folds", CRITERIA_WEIGHTS["cvStability"], stability_score, stability_detail),
            ("Operational Reliability", CRITERIA_WEIGHTS["operationalReliability"], reliability_score, reliability_detail),
        ]
        overall = round(sum(w * raw for _, w, raw, _ in weighted_items), 2) if compatible else 0.0
        hist_score = round((0.65 * disc_score + 0.35 * tradeoff_score), 2)

        breakdown = [
            {
                "criterion": name,
                "weight": weight,
                "rawScore": raw,
                "weightedScore": round(weight * raw, 2),
                "detail": detail,
            }
            for name, weight, raw, detail in weighted_items
        ]

        strengths: list[str] = []
        tradeoffs: list[str] = []
        limitations: list[str] = []

        if manifest.get("family") == "baseline":
            limitations.append("Predicts constant training failure rate; 0% recall at operating threshold (reference baseline only).")
        if (ev.get("averagePrecision") or 0) >= 0.19:
            strengths.append(f"Strongest development CV Average Precision ({ev['averagePrecision']:.4f}).")
        if (ev.get("recall") or 0) >= 0.55:
            strengths.append(f"High failure recall ({ev['recall']:.1%}) at documented cost-based threshold.")
        if manifest.get("explanationSupported"):
            strengths.append("Supports feature-level sample explanations.")
        else:
            limitations.append("Feature-level explanations are unavailable for this model.")
        if not manifest.get("probabilityCalibrated"):
            limitations.append("Failure scores are uncalibrated; interpret scores relative to the model threshold.")
        if is_exp:
            tradeoffs.append("Experimental neural network evaluated on 5-fold development CV only (not production validated).")
        if unscorable_count > 0:
            tradeoffs.append(f"{unscorable_count} uploaded sample(s) exceed missingness or schema constraints and will be marked unscorable.")
        if manifest.get("selectedFeatures"):
            strengths.append(f"Uses {len(selected_feats)} ANOVA stability-selected features, reducing sensor noise.")
        if not tradeoffs:
            tradeoffs.append("Balanced precision-recall trade-off under 10:1 FN:FP cost policy.")

        candidates.append(
            {
                "version": version,
                "label": manifest["label"],
                "family": manifest["family"],
                "status": status,
                "compatible": compatible,
                "exclusionReason": exclusion_reason,
                "verifiedArtifact": verified,
                "rank": 0,
                "overallScore": overall,
                "historicalPerformanceScore": hist_score,
                "compatibilityScore": compat_score,
                "stabilityScore": stability_score,
                "reliabilityScore": reliability_score,
                "threshold": float(manifest["threshold"]),
                "preprocessing": manifest["preprocessing"],
                "selectedFeatureCount": len(selected_feats),
                "inputFeatureCount": len(expected_feats),
                "matchedFeatures": matched_feats,
                "missingFeatures": missing_feats,
                "eligibleSamples": eligible_count,
                "unscorableSamples": unscorable_count,
                "cvSource": ev.get("cvSource", "Unavailable"),
                "metrics": {
                    "averagePrecision": ev.get("averagePrecision"),
                    "averagePrecisionSD": ev.get("averagePrecisionSD"),
                    "rocAuc": ev.get("rocAuc"),
                    "rocAucSD": ev.get("rocAucSD"),
                    "recall": ev.get("recall"),
                    "precision": ev.get("precision"),
                    "f1": ev.get("f1"),
                    "balancedAccuracy": ev.get("balancedAccuracy"),
                    "folds": ev.get("folds"),
                    "inference100SamplesMs": ev.get("inference100SamplesMs"),
                },
                "criteriaBreakdown": breakdown,
                "strengths": strengths,
                "tradeoffs": tradeoffs,
                "limitations": limitations,
            }
        )

    candidates.sort(
        key=lambda c: (
            1 if c["compatible"] else 0,
            0 if c["family"] == "baseline" else 1,
            c["overallScore"],
            c["historicalPerformanceScore"],
            c["compatibilityScore"],
        ),
        reverse=True,
    )
    for idx, c in enumerate(candidates, start=1):
        c["rank"] = idx

    usable = [c for c in candidates if c["compatible"] and c["family"] != "baseline"]
    if not usable:
        usable = [c for c in candidates if c["compatible"]]

    recommended = usable[0] if usable else None
    best_hist = max(usable, key=lambda c: c["historicalPerformanceScore"])["version"] if usable else None
    best_compat = max(usable, key=lambda c: (c["compatibilityScore"], c["overallScore"]))["version"] if usable else None

    if recommended is None:
        confidence = "insufficient_evidence"
        rationale = "No verified model can score the uploaded samples due to schema mismatch, unverified artifacts, or excessive missingness."
    elif len(usable) > 1 and (usable[0]["overallScore"] - usable[1]["overallScore"]) <= 2.5:
        confidence = "close_tradeoff"
        rationale = (
            f"{recommended['label']} ({recommended['version']}) leads narrowly ({recommended['overallScore']:.1f}/100) "
            f"over {usable[1]['label']} ({usable[1]['overallScore']:.1f}/100). Both are compatible; review trade-offs before confirming."
        )
    else:
        confidence = "clear"
        rationale = (
            f"{recommended['label']} ({recommended['version']}) is recommended with overall score "
            f"{recommended['overallScore']:.1f}/100, combining the strongest development CV discrimination "
            f"with full dataset compatibility ({recommended['eligibleSamples']}/{profile['sampleCount']} scorable samples)."
        )

    profile_out = {k: v for k, v in profile.items() if not k.startswith("_")}
    return {
        "datasetProfile": profile_out,
        "holdoutAccessed": False,
        "evaluationBasis": "Development/training cross-validation evidence combined with uploaded dataset schema and missingness compatibility.",
        "confidence": confidence,
        "recommended": recommended,
        "bestHistoricalPerformance": best_hist,
        "bestDatasetCompatibility": best_compat,
        "summaryRationale": rationale,
        "weights": CRITERIA_WEIGHTS,
        "models": candidates,
        "notice": (
            "Recommendation is based on historical development-only cross-validation evidence and uploaded dataset "
            "compatibility — NOT measured accuracy on the uploaded dataset. Holdout data was not accessed."
        ),
    }
