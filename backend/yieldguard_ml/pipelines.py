"""Candidate pipelines. Every data-dependent step (imputation, scaling, variance filter, feature selection) lives inside
the sklearn Pipeline, so it is fitted on training folds only and never sees validation or test rows."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Lower rank = simpler. Used by the one-standard-error rule when scores are statistically indistinguishable.
COMPLEXITY = {"baseline": 0, "logistic_regression": 1, "random_forest": 2, "hist_gradient_boosting": 3}
LABELS = {
    "baseline": "Baseline (class prior)",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "hist_gradient_boosting": "Histogram gradient boosting",
}


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    params: dict
    build: Callable[[int], Pipeline]
    preprocessing: tuple[str, ...]


def _dummy(seed: int) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", DummyClassifier(strategy="prior"))])


def _lr(C: float, k: int, cw: str | None):
    def build(seed: int) -> Pipeline:
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(0.0)),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=k)),
            ("clf", LogisticRegression(C=C, class_weight=cw, solver="lbfgs", max_iter=3000, random_state=seed)),
        ])
    return build


def _rf(leaf: int, cw: str | None, trees: int = 300):
    def build(seed: int) -> Pipeline:
        return Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(0.0)),
            ("clf", RandomForestClassifier(n_estimators=trees, min_samples_leaf=leaf, max_features="sqrt", class_weight=cw, n_jobs=1, random_state=seed)),
        ])
    return build


def _hgb(lr: float, depth: int, cw: str | None, iters: int = 150):
    def build(seed: int) -> Pipeline:
        # HistGradientBoosting handles NaN natively, so no imputer is needed and missingness stays visible to the model.
        return Pipeline([
            ("variance", VarianceThreshold(0.0)),
            ("clf", HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth, max_iter=iters, l2_regularization=1.0, min_samples_leaf=20, max_bins=63, class_weight=cw, random_state=seed)),
        ])
    return build


def candidate_grid(small: bool = False) -> list[Candidate]:
    """The full experiment grid. `small=True` is a tiny grid for automated tests only; it is never used for reported results."""
    if small:
        return [
            Candidate("baseline", "baseline", {"strategy": "prior"}, _dummy, ("Median imputation (unused by the baseline)",)),
            Candidate("lr_small", "logistic_regression", {"C": 0.1, "k": 5, "class_weight": "balanced", "penalty": "l2"}, _lr(0.1, 5, "balanced"), ("Median imputation", "Constant-column removal", "Standard scaling", "Univariate F-test selection of top k features")),
            Candidate("rf_small", "random_forest", {"n_estimators": 25, "min_samples_leaf": 3, "max_features": "sqrt", "class_weight": "balanced_subsample"}, _rf(3, "balanced_subsample", 25), ("Median imputation", "Constant-column removal")),
            Candidate("hgb_small", "hist_gradient_boosting", {"learning_rate": 0.1, "max_depth": 3, "max_iter": 20, "class_weight": None}, _hgb(0.1, 3, None, 20), ("Constant-column removal", "Native handling of missing values")),
        ]
    c: list[Candidate] = [Candidate("baseline", "baseline", {"strategy": "prior"}, _dummy, ("Median imputation (unused by the baseline)",))]
    lr_prep = ("Median imputation", "Constant-column removal", "Standard scaling", "Univariate F-test selection of top k features")
    for C in (0.003, 0.03, 0.3):
        for cw in ("balanced", None):
            c.append(Candidate(f"lr_C{C}_{cw or 'none'}", "logistic_regression", {"C": C, "k": 60, "class_weight": cw, "penalty": "l2"}, _lr(C, 60, cw), lr_prep))
    rf_prep = ("Median imputation", "Constant-column removal")
    for leaf in (1, 3):
        for cw in ("balanced_subsample", None):
            c.append(Candidate(f"rf_leaf{leaf}_{cw or 'none'}", "random_forest", {"n_estimators": 300, "min_samples_leaf": leaf, "max_features": "sqrt", "class_weight": cw}, _rf(leaf, cw), rf_prep))
    hgb_prep = ("Constant-column removal", "Native handling of missing values")
    for depth in (3, 5):
        for cw in ("balanced", None):
            c.append(Candidate(f"hgb_d{depth}_{cw or 'none'}", "hist_gradient_boosting", {"learning_rate": 0.05, "max_depth": depth, "max_iter": 150, "l2_regularization": 1.0, "max_bins": 63, "class_weight": cw}, _hgb(0.05, depth, cw), hgb_prep))
    return c
