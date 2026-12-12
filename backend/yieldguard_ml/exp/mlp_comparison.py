"""Nested-CV comparison of MLP on original and ANOVA SAFS features."""

from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .analysis import best_threshold, op_metrics
from .config import ExpConfig, exp_dir
from .devdata import load_dev
from .nested import _inner
from .runner import score_of
from .space import make


def main():
    cfg = ExpConfig()
    dev = load_dev()

    X = dev.X.to_numpy(dtype=float)
    y = dev.y

    folds = list(
        RepeatedStratifiedKFold(
            n_splits=cfg.nested_outer_splits,
            n_repeats=1,
            random_state=cfg.seed + 1,
        ).split(X, y)
    )

    output_dir = exp_dir() / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    hp = {
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 0.01,
        "learning_rate_init": 0.001,
        "max_iter": 400,
    }

    experiments = [
        ("mlp_original", "r0_median", "MLP Original Features"),
        ("mlp_anova60", "r15_nested_anova60", "MLP + ANOVA SAFS 60%"),
    ]

    print("MLP comparison: development data only")
    print("Development samples:", len(X))
    print("Input features:", X.shape[1])
    print("Outer folds:", len(folds))
    print("Inner folds:", cfg.nested_inner_splits)
    print("Holdout data: NOT accessed")

    for prefix, recipe, description in experiments:
        print(f"\n{'=' * 60}")
        print(description)
        print("=" * 60)

        candidate = make(
            "mlp",
            recipe,
            "smote",
            hp,
            "MLP",
        )

        results = []

        for i, (train_idx, test_idx) in enumerate(folds):
            path = output_dir / f"{prefix}_fold{i}_{cfg.seed}.json"

            if path.exists():
                result = json.loads(path.read_text())
                print(f"Fold {i}: loaded existing result")
                results.append(result)
                continue

            X_train, y_train = X[train_idx], y[train_idx]
            X_test, y_test = X[test_idx], y[test_idx]

            print(f"\nFold {i}: inner CV and model training")
            started = time.time()

            _, oof_scores = _inner(candidate, X_train, y_train, cfg)

            threshold_f2 = best_threshold(
                y_train, oof_scores, "f2", cfg
            )
            threshold_cost = best_threshold(
                y_train, oof_scores, "cost", cfg
            )

            fitted = candidate.build(cfg.seed).fit(X_train, y_train)
            scores = score_of(fitted, X_test)

            if prefix == "mlp_anova60":
                selected_count = int(
                    fitted.named_steps["stable_select"].get_support().sum()
                )
            else:
                selected_count = X.shape[1]

            result = {
                "experiment": description,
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
                "fitSeconds": round(time.time() - started, 2),
                "holdoutAccessed": False,
            }

            path.write_text(json.dumps(result, indent=2))
            results.append(result)

            print(
                f"  Features: {selected_count}"
                f" | AP: {result['ap']:.4f}"
                f" | AUC: {result['auc']:.4f}"
                f" | Time: {result['fitSeconds']:.1f}s"
            )

        summary = {
            "experiment": description,
            "model": "MLPClassifier",
            "recipe": recipe,
            "imbalance": "SMOTE",
            "developmentSamples": len(X),
            "outerFolds": len(folds),
            "innerFolds": cfg.nested_inner_splits,
            "holdoutAccessed": False,
            "hyperparameters": {
                **hp,
                "hidden_layer_sizes": list(hp["hidden_layer_sizes"]),
            },
            "apMean": float(np.mean([r["ap"] for r in results])),
            "apSD": float(np.std([r["ap"] for r in results], ddof=1)),
            "aucMean": float(np.mean([r["auc"] for r in results])),
            "aucSD": float(np.std([r["auc"] for r in results], ddof=1)),
            "meanSelectedFeatures": float(
                np.mean([r["selectedFeatures"] for r in results])
            ),
            "folds": results,
        }

        summary_path = output_dir / f"{prefix}_result.json"
        summary_path.write_text(json.dumps(summary, indent=2))

        print(f"\n{description} summary")
        print(f"Mean AP:  {summary['apMean']:.4f} ± {summary['apSD']:.4f}")
        print(f"Mean AUC: {summary['aucMean']:.4f} ± {summary['aucSD']:.4f}")
        print("Mean features:", round(summary["meanSelectedFeatures"], 1))
        print("Saved:", summary_path)


if __name__ == "__main__":
    main()
