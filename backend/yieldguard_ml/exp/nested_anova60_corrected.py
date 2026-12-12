"""Nested-CV evaluation of Stability-Aware Feature Selection."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .analysis import best_threshold, op_metrics
from .config import ExpConfig, cache_dir, exp_dir
from .devdata import load_dev
from .nested import _inner
from .runner import score_of
from .space import make


def main():
    cfg = ExpConfig()
    dev = load_dev()
    X = dev.X.to_numpy(dtype=float)
    y = dev.y

    candidate = make(
        "rf",
        "r15_nested_anova60",
        "cw",
        {
            "n_estimators": 300,
            "min_samples_leaf": 3,
            "max_features": "sqrt",
        },
        "SAFS",
    )

    folds = list(
        RepeatedStratifiedKFold(
            n_splits=cfg.nested_outer_splits,
            n_repeats=1,
            random_state=cfg.seed + 1,
        ).split(X, y)
    )

    output_dir = exp_dir() / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    print("Corrected ANOVA 60% nested CV")
    print("Development samples:", len(X))
    print("Outer folds:", len(folds))
    print("Hold-out data: NOT accessed")

    for i, (train_idx, test_idx) in enumerate(folds):
        path = output_dir / f"nested_anova60_corrected_fold{i}_{cfg.seed}.json"

        if path.exists():
            result = json.loads(path.read_text())
            print(f"Fold {i}: loaded saved result")
            results.append(result)
            continue

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        print(f"\nFold {i}: inner CV and stability selection")

        # Inner out-of-fold predictions are used only to choose thresholds.
        _, oof_scores = _inner(candidate, X_train, y_train, cfg)

        threshold_f2 = best_threshold(y_train, oof_scores, "f2", cfg)
        threshold_cost = best_threshold(y_train, oof_scores, "cost", cfg)

        # Refit the complete SAFS pipeline on the outer training partition.
        fitted = candidate.build(cfg.seed).fit(X_train, y_train)
        scores = score_of(fitted, X_test)

        selected_count = int(
            fitted.named_steps["stable_select"].get_support().sum()
        )

        result = {
            "fold": i,
            "trainSamples": len(train_idx),
            "testSamples": len(test_idx),
            "selectedFeatures": selected_count,
            "ap": float(average_precision_score(y_test, scores)),
            "auc": float(roc_auc_score(y_test, scores)),
            "f2": {
                "threshold": float(threshold_f2),
                **op_metrics(y_test, scores >= threshold_f2),
            },
            "cost": {
                "threshold": float(threshold_cost),
                **op_metrics(y_test, scores >= threshold_cost),
            },
        }

        path.write_text(json.dumps(result, indent=2))
        results.append(result)

        print(
            f"  Selected features: {selected_count}"
            f" | AP: {result['ap']:.4f}"
            f" | AUC: {result['auc']:.4f}"
        )

    legacy_name = (
        "rf|r0_median|cw|min_samples_leaf=3,n_estimators=300"
    )

    legacy_results = []
    for i in range(len(folds)):
        path = cache_dir() / f"nested_fold{i}_{cfg.seed}.json"
        old = json.loads(path.read_text())
        legacy_results.append(old["fixed"][legacy_name])

    summary = {
        "experiment": "Leakage-Controlled Stability-Aware Feature Selection",
        "selector": "ANOVA",
        "stabilityThreshold": 0.80,
        "internalFolds": 5,
        "outerFolds": len(folds),
        "developmentSamples": len(X),
        "holdoutAccessed": False,
        "safs": {
            "apMean": float(np.mean([r["ap"] for r in results])),
            "aucMean": float(np.mean([r["auc"] for r in results])),
            "meanSelectedFeatures": float(
                np.mean([r["selectedFeatures"] for r in results])
            ),
            "folds": results,
        },
        "legacy": {
            "apMean": float(np.mean([r["ap"] for r in legacy_results])),
            "aucMean": float(np.mean([r["auc"] for r in legacy_results])),
            "folds": legacy_results,
        },
    }

    summary_path = output_dir / "nested_anova60_corrected_result.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n--- Corrected ANOVA 60% vs Legacy Random Forest ---")
    print(f"SAFS AP:    {summary['safs']['apMean']:.4f}")
    print(f"Legacy AP:  {summary['legacy']['apMean']:.4f}")
    print(f"SAFS AUC:   {summary['safs']['aucMean']:.4f}")
    print(f"Legacy AUC: {summary['legacy']['aucMean']:.4f}")
    print(
        "Mean selected features:",
        round(summary["safs"]["meanSelectedFeatures"], 2),
    )
    print("\nSaved:", summary_path)


if __name__ == "__main__":
    main()
