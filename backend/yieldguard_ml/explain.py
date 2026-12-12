"""Per-prediction feature contributions that match the deployed model and its preprocessing.

Logistic regression: exact linear contributions (coefficient x standardised value, log-odds units).
Tree models: SHAP TreeExplainer on the fitted tree estimator (units depend on the model; see `unit`).
Contributions describe the model's raw score before any calibration. They show model behaviour, not causation."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def base_pipeline(model) -> Pipeline:
    if isinstance(model, CalibratedClassifierCV):
        return model.calibrated_classifiers_[0].estimator
    return model


class Explainer:
    def __init__(self, model, feature_names: list[str]):
        self.pipe = base_pipeline(model)
        self.names = feature_names
        self.clf = self.pipe[-1]
        self.pre = self.pipe[:-1]
        self.kept = list(self.pre.get_feature_names_out(np.array(feature_names))) if len(self.pre) else list(feature_names)
        self.index = {n: i for i, n in enumerate(feature_names)}
        self.kind, self.unit = self._kind()
        self._shap = None
        if self.kind == "tree":
            import shap

            self._shap = shap.TreeExplainer(self.clf)

    def _kind(self) -> tuple[str, str]:
        if isinstance(self.clf, LogisticRegression):
            return "linear", "log-odds"
        if isinstance(self.clf, (RandomForestClassifier, ExtraTreesClassifier)):
            return "tree", "probability"
        if isinstance(self.clf, HistGradientBoostingClassifier):
            return "tree", "log-odds"
        clf_name = self.clf.__class__.__name__
        if clf_name in ("XGBClassifier", "LGBMClassifier"):
            return "tree", "log-odds"
        return "none", ""

    def contributions(self, x: np.ndarray, top_k: int) -> list[dict]:
        """x: 1 x n_features raw row in schema order. Returns the top_k features by absolute contribution."""
        z = self.pre.transform(x) if len(self.pre) else x
        if self.kind == "linear":
            c = self.clf.coef_[0] * z[0]
        elif self.kind == "tree":
            sv = self._shap.shap_values(z)
            arr = np.asarray(sv)
            if arr.ndim == 3:  # (samples, features, classes) or list-of-classes layouts
                arr = arr[0, :, 1] if arr.shape[2] == 2 else arr[1][0]
            elif isinstance(sv, list):
                arr = np.asarray(sv[1])[0]
            else:
                arr = arr[0]
            c = arr
        else:
            return []
        order = np.argsort(-np.abs(c))[:top_k]
        out = []
        for i in order:
            name = self.kept[i]
            raw = x[0, self.index[name]]
            out.append({"feature": name, "value": None if np.isnan(raw) else float(raw), "contribution": float(c[i])})
        return out

    @staticmethod
    def check(model, feature_names: list[str], sample: np.ndarray) -> Explainer | None:
        """Build an explainer and prove it works on a real row; None when unsupported."""
        try:
            e = Explainer(model, feature_names)
            if e.kind == "none":
                return None
            e.contributions(sample[:1], 3)
            return e
        except Exception:  # unsupported estimator or SHAP incompatibility: report as unsupported, never fake it
            return None
