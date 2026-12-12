"""The search space: preprocessing recipes x models x imbalance handling. Every pipeline fits all data-dependent steps
(imputation, filters, scaling, selection, resampling) on the training fold only."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    VarianceThreshold,
    f_classif,
    mutual_info_classif,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler

from .transformers import (
    CorrelationFilter,
    GBMEarlyStop,
    NearZeroVariance,
    RbfSVM,
    StableANOVASelector,
    StableRFSelector,
    NestedStableANOVASelector,
    NestedStableRFSelector,
)

# impute: median | knn | native (leave NaN for models that handle it)
RECIPES: dict[str, dict] = {
    "r0_median":          {"impute": "median"},
    "r1_nzv":             {"impute": "median", "nzv": 0.98},
    "r2_indicator":       {"impute": "median", "indicator": True},
    "r3_corr95":          {"impute": "median", "corr": 0.95},
    "r4_anova60":         {"impute": "median", "select": ("anova", 60)},
    "r5_mi60":            {"impute": "median", "select": ("mi", 60)},
    "r6_l1select":        {"impute": "median", "select": ("l1", 0.05)},
    "r7_knn":             {"impute": "knn"},
    "r8_pca90":           {"impute": "median", "select": ("pca", 0.90)},
    "r9_nzv_corr":        {"impute": "median", "nzv": 0.98, "corr": 0.95},
    "r10_ind_corr_anova": {"impute": "median", "indicator": True, "corr": 0.95, "select": ("anova", 120)},
    "r11_stable_anova": {"impute": "median", "stable_anova": True},
    "r12_stable_anova60": {"impute": "median", "stable_anova": True, "stable_threshold": 0.60},
    "r13_stable_rf60": {"impute": "median", "stable_rf": True, "stable_threshold": 0.60},
    "r14_nested_anova80": {"impute": "median", "nested_stable_anova": True, "stable_threshold": 0.80},
    "r15_nested_anova60": {"impute": "median", "nested_stable_anova": True, "stable_threshold": 0.60},
    "r16_nested_rf60": {"impute": "median", "nested_stable_rf": True, "stable_threshold": 0.60},
    "rn_native":          {"impute": "native"},                      # gradient boosters only
}
NEEDS_SCALING = {"lr", "svm", "mlp"}
IMBALANCE = ("none", "cw", "rus", "smote", "adasyn")
SAMPLING_RATIO = 0.3   # minority/majority after resampling for rus, smote, adasyn (a full 1:1 would keep only ~130 rows under rus)
COMPLEXITY = {"lr": 1, "svm": 2, "et": 3, "rf": 3, "hgb": 4, "mlp": 4, "xgb": 4, "lgbm": 4, "voting": 5, "stacking": 6}


def _estimator(model: str, hp: dict, imbalance: str, seed: int):
    cw = "balanced" if imbalance == "cw" else None
    if model == "lr":
        pen = hp.get("penalty", "l2")
        kw = {"l1": dict(penalty="l1", solver="liblinear"), "l2": dict(penalty="l2", solver="lbfgs"),
              "en": dict(penalty="elasticnet", solver="saga", l1_ratio=hp.get("l1_ratio", 0.5))}[pen]
        return LogisticRegression(C=hp.get("C", 0.03), class_weight=cw, max_iter=2000 if pen != "en" else 400, tol=1e-3 if pen == "en" else 1e-4, random_state=seed, **kw)
    if model == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=hp.get("hidden_layer_sizes", (64, 32)),
            activation=hp.get("activation", "relu"),
            solver="adam",
            alpha=hp.get("alpha", 0.01),
            learning_rate_init=hp.get("learning_rate_init", 0.001),
            max_iter=hp.get("max_iter", 400),
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=20,
            random_state=seed
        )
    if model == "svm":
        return RbfSVM(C=hp.get("C", 1.0), gamma_mult=hp.get("gamma_mult", 1.0), class_weight=cw, seed=seed)
    if model in ("rf", "et"):
        cls = RandomForestClassifier if model == "rf" else ExtraTreesClassifier
        cwt = ("balanced_subsample" if model == "rf" else "balanced") if imbalance == "cw" else None
        return cls(n_estimators=hp.get("n_estimators", 300), max_depth=hp.get("max_depth"), min_samples_leaf=hp.get("min_samples_leaf", 3),
                   max_features=hp.get("max_features", "sqrt"), class_weight=cwt, n_jobs=1, random_state=seed)
    if model == "hgb":
        return HistGradientBoostingClassifier(learning_rate=hp.get("learning_rate", 0.05), max_depth=hp.get("max_depth", 3), max_iter=hp.get("max_iter", 150),
                                              l2_regularization=hp.get("l2", 1.0), min_samples_leaf=20, max_bins=63, class_weight=cw, random_state=seed)
    if model == "xgb":
        p = {k: v for k, v in hp.items() if k in ("max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "min_child_weight")}
        return GBMEarlyStop("xgb", p, pos_weight=imbalance == "cw", seed=seed)
    if model == "lgbm":
        p = {k: v for k, v in hp.items() if k in ("num_leaves", "max_depth", "learning_rate", "subsample", "subsample_freq", "colsample_bytree", "reg_lambda", "reg_alpha", "min_child_samples")}
        return GBMEarlyStop("lgbm", p, pos_weight=imbalance == "cw", seed=seed)
    raise ValueError(model)


def _sampler(imbalance: str, seed: int):
    if imbalance == "rus":
        return RandomUnderSampler(sampling_strategy=SAMPLING_RATIO, random_state=seed)
    if imbalance == "smote":
        return SMOTE(sampling_strategy=SAMPLING_RATIO, k_neighbors=5, random_state=seed)
    if imbalance == "adasyn":
        return ADASYN(sampling_strategy=SAMPLING_RATIO, n_neighbors=5, random_state=seed)
    return None


def build_pipeline(model: str, recipe: str, imbalance: str, hp: dict, seed: int) -> Pipeline:
    r = RECIPES[recipe]
    steps: list = []
    nested_stability = bool(
        r.get("nested_stable_anova") or r.get("nested_stable_rf")
    )

    if not nested_stability:
        if r["impute"] == "median":
            steps.append(("impute", SimpleImputer(strategy="median", add_indicator=bool(r.get("indicator")))))
        elif r["impute"] == "knn":
            steps.append(("impute", KNNImputer(n_neighbors=5)))
        steps.append(("var0", VarianceThreshold(0.0)))

    if r.get("nzv"):
        steps.append(("nzv", NearZeroVariance(r["nzv"])))
    if r.get("corr"):
        steps.append(("corr", CorrelationFilter(r["corr"])))

    if r.get("stable_anova"):
        steps.append(("stable_select", StableANOVASelector(
            k=60, threshold=r.get("stable_threshold", 0.80), n_splits=5, seed=seed
        )))
    if r.get("stable_rf"):
        steps.append(("stable_select", StableRFSelector(
            k=60, threshold=r.get("stable_threshold", 0.60),
            n_splits=5, n_estimators=300,
            min_samples_leaf=3, seed=seed
        )))

    if r.get("nested_stable_anova"):
        steps.append(("stable_select", NestedStableANOVASelector(
            k=60, threshold=r.get("stable_threshold", 0.80),
            n_splits=5, seed=seed
        )))
    if r.get("nested_stable_rf"):
        steps.append(("stable_select", NestedStableRFSelector(
            k=60, threshold=r.get("stable_threshold", 0.60),
            n_splits=5, n_estimators=300,
            min_samples_leaf=3, seed=seed
        )))

    if nested_stability:
        steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
        steps.append(("var0", VarianceThreshold(0.0)))
    if model in NEEDS_SCALING or r.get("select", ("",))[0] in ("l1", "pca"):
        steps.append(("scale", RobustScaler() if hp.get("scaler") == "robust" else StandardScaler()))
    sel = r.get("select")
    if sel:
        kind, v = sel
        if kind == "anova":
            steps.append(("select", SelectKBest(f_classif, k=v)))
        elif kind == "mi":
            steps.append(("select", SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=seed, n_neighbors=5), k=v)))
        elif kind == "l1":
            steps.append(("select", SelectFromModel(LogisticRegression(penalty="l1", solver="liblinear", C=v, class_weight="balanced", random_state=seed), threshold=1e-6)))
        elif kind == "pca":
            steps.append(("select", PCA(n_components=v, svd_solver="full", random_state=seed)))
    s = _sampler(imbalance, seed)
    if s is not None:
        steps.append(("sampler", s))
    steps.append(("clf", _estimator(model, hp, imbalance, seed)))
    return Pipeline(steps)


@dataclass(frozen=True)
class Candidate:
    name: str
    model: str
    recipe: str
    imbalance: str
    hp: dict
    stage: str
    build: Callable[[int], Pipeline] = field(compare=False, repr=False, default=None)

    @property
    def complexity(self) -> int:
        return COMPLEXITY[self.model]


def make(model: str, recipe: str, imbalance: str, hp: dict, stage: str, tag: str = "") -> Candidate:
    hp_id = ",".join(f"{k}={v}" for k, v in sorted(hp.items())) or "default"
    name = f"{model}|{recipe}|{imbalance}|{hp_id}"
    return Candidate(name, model, recipe, imbalance, dict(hp), stage, lambda seed, m=model, r=recipe, i=imbalance, h=dict(hp): build_pipeline(m, r, i, h, seed))
