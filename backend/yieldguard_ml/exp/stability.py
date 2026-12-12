"""Leakage-safe feature-selection stability analysis on development CV folds."""

from __future__ import annotations

import csv
import itertools
import json

import numpy as np

from .config import ExpConfig, exp_dir
from .devdata import load_dev
from .runner import make_folds
from .space import make


SELECTORS = {
    "ANOVA": "r4_anova60",
    "Mutual Information": "r5_mi60",
    "L1 Logistic Regression": "r6_l1select",
}


def selected_original_indices(pipe, X_sample):
    """Map selected columns back to their original sensor-feature indices."""

    imputer = pipe.named_steps["impute"]
    original_count = X_sample.shape[1]

    transformed_count = imputer.transform(X_sample[:1]).shape[1]

    if transformed_count == original_count:
        imputed_indices = np.arange(original_count)
    else:
        imputed_indices = np.flatnonzero(
            ~np.isnan(imputer.statistics_)
        )

    variance_mask = pipe.named_steps["var0"].get_support()
    surviving_indices = imputed_indices[variance_mask]

    selector = pipe.named_steps["select"]
    selection_mask = selector.get_support()

    return surviving_indices[selection_mask]


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def kuncheva(a, b, total_features):
    """Kuncheva index, defined here only for equal, non-empty subset sizes."""

    k = len(a)
    if k == 0 or len(b) != k or k == total_features:
        return None

    overlap = len(a & b)
    expected = (k * k) / total_features

    return (overlap - expected) / (k - expected)


def analyze_selector(name, recipe, X, y, feature_names, folds, cfg):
    selections = []

    candidate = make(
        "lr",
        recipe,
        "cw",
        {"C": 0.03},
        "stability",
    )

    for fold_number, (train_indices, _) in enumerate(folds, start=1):
        pipeline = candidate.build(cfg.seed)
        pipeline.fit(X[train_indices], y[train_indices])

        selected_indices = selected_original_indices(
            pipeline, X[train_indices]
        )

        selected_names = {
            feature_names[index] for index in selected_indices
        }
        selections.append(selected_names)

        print(
            f"  Fold {fold_number:02d}/{len(folds)}: "
            f"{len(selected_names)} features selected"
        )

    frequency = {
        feature: sum(feature in selected for selected in selections)
        for feature in feature_names
    }

    pairwise_jaccard = []
    pairwise_kuncheva = []

    for first, second in itertools.combinations(selections, 2):
        pairwise_jaccard.append(jaccard(first, second))

        score = kuncheva(first, second, len(feature_names))
        if score is not None:
            pairwise_kuncheva.append(score)

    return {
        "selector": name,
        "recipe": recipe,
        "folds": len(folds),
        "meanSelectedFeatures": float(
            np.mean([len(s) for s in selections])
        ),
        "meanJaccard": float(np.mean(pairwise_jaccard)),
        "meanKuncheva": (
            float(np.mean(pairwise_kuncheva))
            if pairwise_kuncheva else None
        ),
        "validKunchevaPairs": len(pairwise_kuncheva),
        "selectionFrequency": frequency,
        "selections": [
            sorted(selected) for selected in selections
        ],
    }


def main():
    cfg = ExpConfig()
    dev = load_dev()

    X = dev.X.to_numpy(dtype=float)
    y = dev.y
    feature_names = list(dev.X.columns)

    folds = make_folds(X, y, cfg)

    print(f"Development samples: {len(X)}")
    print(f"Original sensor features: {len(feature_names)}")
    print(f"Cross-validation folds: {len(folds)}")
    print("Hold-out data: NOT accessed")

    results = []

    for name, recipe in SELECTORS.items():
        print(f"\nAnalyzing {name} ({recipe})")

        result = analyze_selector(
            name, recipe, X, y, feature_names, folds, cfg
        )
        results.append(result)

        print(f"  Mean Jaccard: {result['meanJaccard']:.4f}")
        print(f"  Mean Kuncheva: {result['meanKuncheva']}")

    output_dir = exp_dir() / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "feature_stability.json"
    csv_path = output_dir / "feature_selection_frequency.csv"

    report = {
        "experiment": "Stability-aware feature selection",
        "seed": cfg.seed,
        "cvSplits": cfg.cv_splits,
        "cvRepeats": cfg.cv_repeats,
        "totalFolds": len(folds),
        "developmentSamples": len(X),
        "originalFeatures": len(feature_names),
        "holdoutAccessed": False,
        "results": results,
    }

    json_path.write_text(json.dumps(report, indent=2))

    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "selector",
            "feature",
            "selected_folds",
            "total_folds",
            "selection_frequency",
        ])

        for result in results:
            for feature, count in sorted(
                result["selectionFrequency"].items(),
                key=lambda item: (-item[1], item[0]),
            ):
                writer.writerow([
                    result["selector"],
                    feature,
                    count,
                    len(folds),
                    round(count / len(folds), 4),
                ])

    print("\nStability analysis completed.")
    print(f"JSON report: {json_path}")
    print(f"Frequency CSV: {csv_path}")


if __name__ == "__main__":
    main()
