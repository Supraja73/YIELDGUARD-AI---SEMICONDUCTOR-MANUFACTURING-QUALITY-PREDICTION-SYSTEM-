
"""Development-only MLP experiment for YieldGuard AI.

Uses only load_dev(). Never accesses the locked holdout set.
"""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..artifacts import model_dir, save_model, write_json
from ..config import artifact_dir
from .devdata import load_dev
from ..threshold import select_threshold_cost


def build_model(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.0005,
            max_iter=500,
            early_stopping=False,
            random_state=seed,
        )),
    ])


def main() -> None:
    data = load_dev()
    X = data.X.to_numpy(dtype=np.float64)
    y = data.y.astype(int)

    print("YieldGuard AI — MLP development experiment")
    print(f"Development samples: {len(y)}")
    print(f"Features: {X.shape[1]}")
    print(f"PASS: {int((y == 0).sum())}, FAIL: {int(y.sum())}")
    print("Holdout access: DISABLED")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y), dtype=float)
    seen = np.zeros(len(y), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):
        model = build_model(42 + fold)
        from sklearn.utils.class_weight import compute_sample_weight
        weights = compute_sample_weight(class_weight="balanced", y=y[train_idx])
        model.fit(X[train_idx], y[train_idx], mlp__sample_weight=weights)
        oof[val_idx] = model.predict_proba(X[val_idx])[:, 1]
        seen[val_idx] += 1

        print(f"Fold {fold}/5 complete")

    if not np.all(seen == 1):
        raise RuntimeError("OOF predictions are incomplete.")

    ap = float(average_precision_score(y, oof))
    auc = float(roc_auc_score(y, oof))

    threshold_info = select_threshold_cost(
        y, oof, cost_fn=10.0, cost_fp=1.0
    )

    print(f"Development OOF Average Precision: {ap:.4f}")
    print(f"Development OOF ROC-AUC: {auc:.4f}")
    print(f"Selected threshold: {threshold_info['threshold']:.6f}")

    # Refit on all development samples only.
    final_model = build_model(42)
    final_weights = compute_sample_weight(class_weight="balanced", y=y)
    final_model.fit(X, y, mlp__sample_weight=final_weights)

    now = datetime.now(UTC).isoformat()
    version = f"secom-mlp-dev-{data.fingerprint[:8]}"
    run_id = hashlib.sha256(
        f"{version}-128-64-seed42".encode()
    ).hexdigest()[:8]

    root = artifact_dir()
    mdir = root / "experiments" / "mlp" / version
    mdir.mkdir(parents=True, exist_ok=True)

    model_sha = save_model(final_model, mdir / "model.skops")

    env = {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    evaluation = {
        "modelVersion": version,
        "datasetId": "secom-development-only",
        "splitStrategy": "5-fold stratified cross-validation on development data only",
        "evaluatedAt": now,
        "sampleCount": len(y),
        "failureCount": int(y.sum()),
        "threshold": threshold_info["threshold"],
        "metrics": {
            "prAuc": ap,
            "rocAuc": auc,
        },
        "crossValidation": {
            "folds": 5,
            "averagePrecision": ap,
            "rocAuc": auc,
        },
        "thresholdPolicy": threshold_info,
        "holdoutAccessed": False,
        "dataFingerprint": data.fingerprint,
        "environment": env,
    }

    eval_sha = write_json(mdir / "evaluation.json", evaluation)

    manifest = {
        "version": version,
        "family": "mlp",
        "label": "MLP (Development Experiment)",
        "selectedFinal": False,
        "trainedAt": now,
        "runId": run_id,
        "modelSha256": model_sha,
        "evaluationSha256": eval_sha,
        "referenceSha256": None,
        "config": {
            "hiddenLayers": [128, 64],
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.001,
            "learningRate": 0.0005,
            "maxIterations": 500,
            "seed": 42,
            "crossValidationFolds": 5,
        },
        "features": data.names,
        "preprocessing": [
            "median imputation",
            "standard scaling",
            "MLP neural network",
        ],
        "threshold": threshold_info["threshold"],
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
        "code": "development-mlp-v1",
        "holdoutAccessed": False,
    }

    write_json(mdir / "manifest.json", manifest)

    print("\nMLP experiment saved successfully.")
    print(f"Model version: {version}")
    print(f"Artifact directory: {mdir}")
    print("Production promotion: NOT performed")
    print("Holdout accessed: NO")


if __name__ == "__main__":
    main()

