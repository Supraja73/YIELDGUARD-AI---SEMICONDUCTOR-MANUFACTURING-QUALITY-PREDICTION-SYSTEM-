"""Fold-safe preprocessing transformers. Each learns only from the data passed to `fit` (the training fold)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import train_test_split


class NearZeroVariance(SelectorMixin, BaseEstimator):
    """Drop columns where a single value accounts for at least `max_freq` of the rows (default 98%)."""

    def __init__(self, max_freq: float = 0.98):
        self.max_freq = max_freq

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        keep = np.ones(X.shape[1], dtype=bool)
        for j in range(X.shape[1]):
            col = X[:, j][~np.isnan(X[:, j])]
            if len(col) == 0:
                keep[j] = False
                continue
            _, counts = np.unique(col, return_counts=True)
            keep[j] = counts.max() / len(col) < self.max_freq
        self.support_ = keep if keep.any() else np.ones_like(keep)   # never drop everything
        return self

    def _get_support_mask(self):
        return self.support_


class CorrelationFilter(SelectorMixin, BaseEstimator):
    """Greedy filter: walk columns in order and drop any whose |Pearson r| with an already-kept column exceeds the threshold."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.abs(np.nan_to_num(np.corrcoef(X, rowvar=False)))
        kept: list[int] = []
        for j in range(X.shape[1]):
            if not kept or C[j, kept].max() <= self.threshold:
                kept.append(j)
        mask = np.zeros(X.shape[1], dtype=bool)
        mask[kept] = True
        self.support_ = mask
        return self

    def _get_support_mask(self):
        return self.support_


class GBMEarlyStop(ClassifierMixin, BaseEstimator):
    """XGBoost / LightGBM with early stopping on a validation split carved out of the TRAINING data only.

    The number of boosting rounds is chosen on the inner validation split (stratified 15%), then the model is refit on the
    whole training set with that many rounds, so no outer validation or test row is ever seen. With ~66 training failures
    the inner validation holds only ~10, so the chosen round count is noisy; that is a documented limitation."""

    def __init__(self, kind: str = "xgb", params: dict | None = None, pos_weight: bool = False, val_frac: float = 0.15,
                 patience: int = 30, max_estimators: int = 400, seed: int = 0):
        self.kind, self.params, self.pos_weight = kind, params, pos_weight
        self.val_frac, self.patience, self.max_estimators, self.seed = val_frac, patience, max_estimators, seed

    def _make(self, n: int, y):
        p = dict(self.params or {})
        if self.kind == "xgb":
            from xgboost import XGBClassifier
            if self.pos_weight:
                p["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))
            return XGBClassifier(n_estimators=n, tree_method="hist", max_bin=63, n_jobs=1, random_state=self.seed, verbosity=0, **p)
        from lightgbm import LGBMClassifier
        if self.pos_weight:
            p["class_weight"] = "balanced"
        return LGBMClassifier(n_estimators=n, max_bin=63, n_jobs=1, random_state=self.seed, verbose=-1, force_row_wise=True, deterministic=True, **p)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        Xa, Xv, ya, yv = train_test_split(X, y, test_size=self.val_frac, stratify=y, random_state=self.seed)
        est = self._make(self.max_estimators, ya)
        if self.kind == "xgb":
            est.set_params(early_stopping_rounds=self.patience, eval_metric="aucpr")
            est.fit(Xa, ya, eval_set=[(Xv, yv)], verbose=False)
            best = int(est.best_iteration) + 1
        else:
            import lightgbm as lgb
            est.fit(Xa, ya, eval_set=[(Xv, yv)], eval_metric="average_precision", callbacks=[lgb.early_stopping(self.patience, verbose=False)])
            best = int(est.best_iteration_ or self.max_estimators)
        self.best_iteration_ = max(best, 20)
        self.estimator_ = self._make(self.best_iteration_, y).fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):   # required by sklearn's StackingClassifier/VotingClassifier
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class RbfSVM(ClassifierMixin, BaseEstimator):
    """RBF SVM whose gamma is `gamma_mult / n_features` so a grid value means the same thing after feature selection.
    Probabilities come from SVC's internal Platt scaling (5-fold, fitted on the training data it is given)."""

    def __init__(self, C: float = 1.0, gamma_mult: float = 1.0, class_weight=None, seed: int = 0):
        self.C, self.gamma_mult, self.class_weight, self.seed = C, gamma_mult, class_weight, seed

    def fit(self, X, y):
        from sklearn.svm import SVC
        self.svc_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma_mult / X.shape[1], class_weight=self.class_weight, probability=True, random_state=self.seed).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def predict_proba(self, X):
        return self.svc_.predict_proba(X)

    def predict(self, X):   # required by sklearn's StackingClassifier/VotingClassifier
        return self.svc_.predict(X)


class StableANOVASelector(SelectorMixin, BaseEstimator):
    """Select features consistently chosen by ANOVA across internal training folds."""

    def __init__(
        self,
        k: int = 60,
        threshold: float = 0.80,
        n_splits: int = 3,
        seed: int = 42,
    ):
        self.k = k
        self.threshold = threshold
        self.n_splits = n_splits
        self.seed = seed

    def fit(self, X, y):
        from sklearn.feature_selection import SelectKBest, f_classif
        from sklearn.model_selection import StratifiedKFold

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]
        counts = np.zeros(self.n_features_in_, dtype=int)

        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed,
        )

        for train_idx, _ in cv.split(X, y):
            selector = SelectKBest(
                score_func=f_classif,
                k=min(self.k, X.shape[1]),
            )
            selector.fit(X[train_idx], y[train_idx])
            counts += selector.get_support().astype(int)

        self.selection_frequency_ = counts / self.n_splits
        self.support_ = self.selection_frequency_ >= self.threshold
        self.fallback_used_ = False

        # Ensure the classifier receives at least one feature.
        if not self.support_.any():
            self.fallback_used_ = True
            best = np.argsort(-self.selection_frequency_)[:min(self.k, X.shape[1])]
            self.support_[best] = True

        return self

    def _get_support_mask(self):
        return self.support_


class StableRFSelector(SelectorMixin, BaseEstimator):
    """Select features consistently ranked by Random Forest across internal folds."""

    def __init__(
        self,
        k: int = 60,
        threshold: float = 0.60,
        n_splits: int = 5,
        n_estimators: int = 300,
        min_samples_leaf: int = 3,
        seed: int = 42,
    ):
        self.k = k
        self.threshold = threshold
        self.n_splits = n_splits
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]
        counts = np.zeros(self.n_features_in_, dtype=int)

        cv = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.seed,
        )

        for fold, (train_idx, _) in enumerate(cv.split(X, y)):
            model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.seed + fold,
            )
            model.fit(X[train_idx], y[train_idx])

            importance = model.feature_importances_
            selected = np.argsort(-importance, kind="stable")[
                :min(self.k, X.shape[1])
            ]
            counts[selected] += 1

        self.selection_frequency_ = counts / self.n_splits
        self.support_ = self.selection_frequency_ >= self.threshold
        self.fallback_used_ = False

        if not self.support_.any():
            self.fallback_used_ = True
            best = np.argsort(-self.selection_frequency_, kind="stable")[
                :min(self.k, X.shape[1])
            ]
            self.support_[best] = True

        return self

    def _get_support_mask(self):
        return self.support_


def _prepare_stability_fold(X_train):
    """Fit imputation and variance filtering using only an internal training fold."""
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import VarianceThreshold

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_imputed = imputer.fit_transform(X_train)

    variance_filter = VarianceThreshold(threshold=0.0)
    X_filtered = variance_filter.fit_transform(X_imputed)

    original_indices = np.flatnonzero(variance_filter.get_support())
    return X_filtered, original_indices


class NestedStableANOVASelector(SelectorMixin, BaseEstimator):
    """Stability selection with preprocessing fitted separately inside each fold."""

    def __init__(self, k=60, threshold=0.80, n_splits=5, seed=42):
        self.k = k
        self.threshold = threshold
        self.n_splits = n_splits
        self.seed = seed

    def fit(self, X, y):
        from sklearn.feature_selection import SelectKBest, f_classif
        from sklearn.model_selection import StratifiedKFold

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]
        counts = np.zeros(self.n_features_in_, dtype=int)

        cv = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.seed
        )

        for train_idx, _ in cv.split(X, y):
            X_fold, original_indices = _prepare_stability_fold(X[train_idx])

            selector = SelectKBest(
                score_func=f_classif,
                k=min(self.k, X_fold.shape[1]),
            )
            selector.fit(X_fold, y[train_idx])

            selected_original = original_indices[selector.get_support()]
            counts[selected_original] += 1

        self.selection_frequency_ = counts / self.n_splits
        self.support_ = self.selection_frequency_ >= self.threshold
        self.fallback_used_ = False

        if not self.support_.any():
            self.fallback_used_ = True
            best = np.argsort(-self.selection_frequency_, kind="stable")[
                :min(self.k, self.n_features_in_)
            ]
            self.support_[best] = True

        return self

    def transform(self, X):
        """Select columns while allowing NaNs for downstream imputation."""
        X = np.asarray(X, dtype=float)
        return X[:, self.get_support()]

    def _get_support_mask(self):
        return self.support_


class NestedStableRFSelector(SelectorMixin, BaseEstimator):
    """RF stability selection with fold-specific preprocessing."""

    def __init__(
        self, k=60, threshold=0.60, n_splits=5,
        n_estimators=300, min_samples_leaf=3, seed=42
    ):
        self.k = k
        self.threshold = threshold
        self.n_splits = n_splits
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import StratifiedKFold

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.n_features_in_ = X.shape[1]
        counts = np.zeros(self.n_features_in_, dtype=int)

        cv = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.seed
        )

        for fold, (train_idx, _) in enumerate(cv.split(X, y)):
            X_fold, original_indices = _prepare_stability_fold(X[train_idx])

            model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                min_samples_leaf=self.min_samples_leaf,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.seed + fold,
            )
            model.fit(X_fold, y[train_idx])

            selected = np.argsort(
                -model.feature_importances_, kind="stable"
            )[:min(self.k, X_fold.shape[1])]

            selected_original = original_indices[selected]
            counts[selected_original] += 1

        self.selection_frequency_ = counts / self.n_splits
        self.support_ = self.selection_frequency_ >= self.threshold
        self.fallback_used_ = False

        if not self.support_.any():
            self.fallback_used_ = True
            best = np.argsort(-self.selection_frequency_, kind="stable")[
                :min(self.k, self.n_features_in_)
            ]
            self.support_[best] = True

        return self

    def transform(self, X):
        """Select columns while allowing NaNs for downstream imputation."""
        X = np.asarray(X, dtype=float)
        return X[:, self.get_support()]

    def _get_support_mask(self):
        return self.support_
