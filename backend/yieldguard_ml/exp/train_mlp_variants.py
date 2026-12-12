"""Train and export development-only inference artifacts for MLP Original Features and MLP + ANOVA 60%.

Strictly uses development-only data via yieldguard_ml.exp.devdata.load_dev().
Never accesses holdout data or labels. Sets holdoutAccessed=False in all outputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from yieldguard_ml.artifacts import artifact_dir, load_model, save_model, write_json
from yieldguard_ml.evaluate import confusion, metrics_at, pr_curve, roc_points, threshold_sweep
from yieldguard_ml.exp.config import ExpConfig
from yieldguard_ml.exp.devdata import load_dev
from yieldguard_ml.exp.runner import score_of
from yieldguard_ml.exp.space import make
from yieldguard_ml.threshold import select_threshold_cost


VARIANTS = [
    {
        "version": "secom-mlp-orig-dev-33d883a4",
        "code": "development-mlp-orig-v1",
        "label": "MLP Original Features",
        "recipe": "r0_median",
        "preprocessing": [
            "median imputation",
            "zero-variance filter",
            "standard scaling",
            "SMOTE training-fold resampling",
            "MLP neural network (64, 32)",
        ],
    },
    {
        "version": "secom-mlp-anova60-dev-33d883a4",
        "code": "development-mlp-anova60-v1",
        "label": "MLP + ANOVA 60%",
        "recipe": "r15_nested_anova60",
        "preprocessing": [
            "nested-fold ANOVA stability selection (>=60%)",
            "median imputation",
            "zero-variance filter",
            "standard scaling",
            "SMOTE training-fold resampling",
            "MLP neural network (64, 32)",
        ],
    },
]

MLP_HP = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "alpha": 0.01,
    "learning_rate_init": 0.001,
    "max_iter": 400,
}


def _build_inference_pipeline(fitted_pipe, X: np.ndarray, selected_indices: list[int] | None) -> Pipeline:
    """Convert a training imblearn Pipeline into a pure sklearn inference Pipeline (skops-safe)."""
    steps: list[tuple[str, object]] = []
    if selected_indices is not None:
        selector = ColumnTransformer(
            transformers=[("anova_stable_60", "passthrough", selected_indices)],
            remainder="drop",
        )
        selector.fit(X)
        steps.append(("select", selector))
    for name in ("impute", "var0", "scale", "clf"):
        if name in fitted_pipe.named_steps:
            steps.append((name, fitted_pipe.named_steps[name]))
    return Pipeline(steps)


def train_variant(variant: dict, data, cfg: ExpConfig) -> Path:
    X = data.X.to_numpy(dtype=float)
    y = data.y
    folds = list(
        RepeatedStratifiedKFold(
            n_splits=cfg.nested_outer_splits,
            n_repeats=1,
            random_state=cfg.seed + 1,
        ).split(X, y)
    )

    candidate = make("mlp", variant["recipe"], "smote", MLP_HP, variant["label"])
    oof_scores = np.zeros(len(y), dtype=float)
    fold_records: list[dict] = []

    print(f"\n=== Training {variant['label']} ({variant['version']}) ===")
    started_all = time.perf_counter()

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        t0 = time.perf_counter()
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Feature selection / imputation / scaling / SMOTE fit strictly inside training fold.
        fold_model = candidate.build(cfg.seed).fit(X_train, y_train)
        scores = score_of(fold_model, X_test)
        oof_scores[test_idx] = scores

        selected_count = (
            int(fold_model.named_steps["stable_select"].get_support().sum())
            if "stable_select" in fold_model.named_steps
            else X.shape[1]
        )
        ap = float(average_precision_score(y_test, scores))
        auc = float(roc_auc_score(y_test, scores))
        fold_records.append(
            {
                "fold": fold_idx,
                "trainSamples": int(len(train_idx)),
                "testSamples": int(len(test_idx)),
                "selectedFeatures": selected_count,
                "ap": ap,
                "auc": auc,
                "fitSeconds": round(time.perf_counter() - t0, 3),
            }
        )
        print(f"  Fold {fold_idx}: features={selected_count} AP={ap:.4f} AUC={auc:.4f}")

    oof_ap = float(average_precision_score(y, oof_scores))
    oof_auc = float(roc_auc_score(y, oof_scores))
    ap_mean = float(np.mean([r["ap"] for r in fold_records]))
    ap_std = float(np.std([r["ap"] for r in fold_records], ddof=1))
    auc_mean = float(np.mean([r["auc"] for r in fold_records]))
    auc_std = float(np.std([r["auc"] for r in fold_records], ddof=1))

    threshold_info = select_threshold_cost(
        y,
        oof_scores,
        cost_fn=cfg.cost_fn,
        cost_fp=cfg.cost_fp,
    )
    threshold_info["selectedOn"] = f"{cfg.nested_outer_splits}-fold OOF development data"
    thr = float(threshold_info["threshold"])
    y_pred = oof_scores >= thr

    cm = confusion(y, y_pred)
    oof_metrics = metrics_at(y, oof_scores, thr)
    specificity = float(cm["tn"] / (cm["tn"] + cm["fp"])) if (cm["tn"] + cm["fp"]) else 0.0

    print(f"  OOF AP={oof_ap:.4f} (fold mean {ap_mean:.4f} +/- {ap_std:.4f})")
    print(f"  OOF AUC={oof_auc:.4f} (fold mean {auc_mean:.4f} +/- {auc_std:.4f})")
    print(f"  Selected threshold={thr:.6f} recall={oof_metrics['recall']:.4f} precision={oof_metrics['precision']:.4f}")

    # Fit final pipeline on development data only (ANOVA selection stays internal via StratifiedKFold).
    final_fit_start = time.perf_counter()
    fitted_final = candidate.build(cfg.seed).fit(X, y)
    final_fit_seconds = round(time.perf_counter() - final_fit_start, 3)

    selected_indices: list[int] | None = None
    selected_features: list[str] | None = None
    if "stable_select" in fitted_final.named_steps:
        support = fitted_final.named_steps["stable_select"].get_support()
        selected_indices = [int(i) for i in np.flatnonzero(support)]
        selected_features = [data.names[i] for i in selected_indices]
        print(f"  Final stability-selected features: {len(selected_features)} / {len(data.names)}")

    inf_pipe = _build_inference_pipeline(fitted_final, X, selected_indices)

    # Verify exact parity between training pipeline and skops-safe inference pipeline.
    p_orig = fitted_final.predict_proba(X[:32])[:, 1]
    p_inf = inf_pipe.predict_proba(X[:32])[:, 1]
    if not np.allclose(p_orig, p_inf, atol=1e-12):
        raise RuntimeError(f"Inference pipeline mismatch for {variant['version']}")

    root = artifact_dir()
    mdir = root / "experiments" / "mlp" / variant["version"]
    mdir.mkdir(parents=True, exist_ok=True)
    model_sha = save_model(inf_pipe, mdir / "model.skops")

    # Smoke-check skops reload & SHA-256 verification.
    reloaded = load_model(mdir / "model.skops", model_sha)
    p_reload = reloaded.predict_proba(X[:16])[:, 1]
    if not np.allclose(p_orig[:16], p_reload, atol=1e-12):
        raise RuntimeError(f"Reloaded model mismatch for {variant['version']}")

    # Benchmark inference latency per 100 samples.
    t_inf = time.perf_counter()
    _ = reloaded.predict_proba(X[:100])[:, 1]
    inf_ms_100 = round((time.perf_counter() - t_inf) * 1000.0, 3)

    now = datetime.now(timezone.utc).isoformat()
    run_id = hashlib.sha256(f"{variant['version']}:{data.fingerprint}:{model_sha}".encode()).hexdigest()[:8]
    env = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    mean_selected = float(np.mean([r["selectedFeatures"] for r in fold_records]))
    evaluation = {
        "modelVersion": variant["version"],
        "datasetId": "secom-development-only",
        "splitStrategy": f"{cfg.nested_outer_splits}-fold stratified out-of-fold cross-validation on development data only",
        "evaluatedAt": now,
        "sampleCount": int(len(y)),
        "failureCount": int(y.sum()),
        "threshold": thr,
        "metrics": oof_metrics,
        "accuracy": oof_metrics["balancedAccuracy"],
        "specificity": specificity,
        "noSkillPrAuc": float(y.mean()),
        "confusion": cm,
        "prCurve": pr_curve(y, oof_scores),
        "rocCurve": roc_points(y, oof_scores),
        "thresholds": threshold_sweep(y, oof_scores, thr, points=25),
        "crossValidation": {
            "folds": int(cfg.nested_outer_splits),
            "apMean": ap_mean,
            "apStd": ap_std,
            "aucMean": auc_mean,
            "aucStd": auc_std,
            "averagePrecision": oof_ap,
            "rocAuc": oof_auc,
            "meanSelectedFeatures": mean_selected,
        },
        "foldResults": fold_records,
        "thresholdPolicy": threshold_info,
        "selectedFeatures": selected_features,
        "holdoutAccessed": False,
        "dataFingerprint": data.fingerprint,
        "environment": env,
        "runtime": {
            "cvTotalSeconds": round(time.perf_counter() - started_all, 3),
            "finalFitSeconds": final_fit_seconds,
            "inference100SamplesMs": inf_ms_100,
        },
    }
    eval_sha = write_json(mdir / "evaluation.json", evaluation)

    config_out = {
        "hiddenLayers": list(MLP_HP["hidden_layer_sizes"]),
        "activation": MLP_HP["activation"],
        "solver": "adam",
        "alpha": MLP_HP["alpha"],
        "learningRate": MLP_HP["learning_rate_init"],
        "maxIterations": MLP_HP["max_iter"],
        "earlyStopping": True,
        "validationFraction": 0.1,
        "imbalanceHandling": "SMOTE (sampling_strategy=0.3)",
        "recipe": variant["recipe"],
        "seed": cfg.seed,
        "crossValidationFolds": cfg.nested_outer_splits,
        "inputFeatures": len(data.names),
        "selectedFeatureCount": len(selected_features) if selected_features is not None else len(data.names),
    }

    manifest = {
        "version": variant["version"],
        "family": "mlp",
        "label": variant["label"],
        "selectedFinal": False,
        "trainedAt": now,
        "runId": run_id,
        "modelSha256": model_sha,
        "evaluationSha256": eval_sha,
        "referenceSha256": None,
        "config": config_out,
        "features": data.names,
        "selectedFeatures": selected_features,
        "preprocessing": variant["preprocessing"],
        "threshold": thr,
        "thresholdPolicy": threshold_info,
        "probabilityCalibrated": False,
        "explanationSupported": False,
        "explanationUnit": None,
        "explanationTopK": 8,
        "maxMissingFraction": 0.5,
        "evaluationDatasetId": "secom-development-only",
        "validated": False,
        "validationGate": {
            "passed": False,
            "reason": "Development-only experimental MLP; not production validated.",
        },
        "dataFingerprint": data.fingerprint,
        "environment": env,
        "code": variant["code"],
        "holdoutAccessed": False,
    }
    write_json(mdir / "manifest.json", manifest)
    print(f"  Saved verified artifact to {mdir}")
    return mdir


def main():
    cfg = ExpConfig()
    data = load_dev()
    print(f"Development data loaded: n={len(data.y)}, features={len(data.names)}, fails={int(data.y.sum())}")
    print("Holdout access: DISABLED (development-only training & evaluation)")
    for variant in VARIANTS:
        train_variant(variant, data, cfg)


if __name__ == "__main__":
    main()
