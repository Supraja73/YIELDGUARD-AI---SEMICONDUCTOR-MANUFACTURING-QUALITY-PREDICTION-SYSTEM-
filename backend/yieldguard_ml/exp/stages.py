"""Experiment stages. Later stages are generated from earlier results (never from the hold-out)."""
from __future__ import annotations

import numpy as np

from .analysis import summarize
from .config import ExpConfig
from .runner import load_result
from .space import IMBALANCE, RECIPES, Candidate, make

RECIPE_COST = {"r0_median": 0, "rn_native": 0, "r1_nzv": 1, "r2_indicator": 1, "r3_corr95": 1, "r7_knn": 2, "r4_anova60": 2, "r5_mi60": 2, "r6_l1select": 2, "r8_pca90": 3, "r9_nzv_corr": 2, "r10_ind_corr_anova": 4}
LEGACY = ("rf", "r0_median", "cw", {"n_estimators": 300, "min_samples_leaf": 3}, "legacy")


def legacy() -> Candidate:
    return make(*LEGACY)


def stage_a() -> list[Candidate]:
    """Preprocessing recipes x three probe models with fixed, sensible hyper-parameters."""
    probes = {"lr": {"C": 0.03}, "svm": {"C": 1.0, "gamma_mult": 1.0}, "et": {"n_estimators": 300, "min_samples_leaf": 3}}
    out = []
    for model, hp in probes.items():
        for rec in RECIPES:
            if rec == "rn_native" or (rec == "r8_pca90" and model == "et"):
                continue
            out.append(make(model, rec, "cw", hp, "A"))
    return out


def summaries(cands: list[Candidate], y, cfg: ExpConfig) -> list[dict]:
    res = []
    for c in cands:
        r = load_result(c.name)
        if r is not None:
            s = summarize(r, y, cfg)
            if "error" not in s:
                res.append(s)
    return sorted(res, key=lambda s: -s["apMean"])


def corrected_se(rows: list[dict], cfg: ExpConfig) -> float:
    sd = float(np.mean([r["apStd"] for r in rows])) if rows else 0.05
    k = cfg.cv_splits * cfg.cv_repeats
    return float(np.sqrt(1 / k + 0.25 / 0.75) * sd)


def best_recipe(rows: list[dict], model: str, cfg: ExpConfig, top: int = 1) -> list[str]:
    """Best recipe(s) for a model: highest mean AP, but prefer simpler preprocessing when within half a corrected SE of the best."""
    mine = [r for r in rows if r["model"] == model]
    if not mine:
        return ["r0_median"]
    se = corrected_se(rows, cfg)
    chosen: list[str] = []
    pool = list(mine)
    for _ in range(top):
        best = max(pool, key=lambda r: r["apMean"])
        near = [r for r in pool if r["apMean"] >= best["apMean"] - 0.5 * se]
        pick = min(near, key=lambda r: (RECIPE_COST[r["recipe"]], -r["apMean"]))
        chosen.append(pick["recipe"])
        pool = [r for r in pool if r["recipe"] != pick["recipe"]]
    return chosen


def stage_b(rows_a: list[dict], cfg: ExpConfig) -> list[Candidate]:
    """Hyper-parameter grids per model family on that family's best recipe (and the native-NaN recipe for boosters).
    The grid is deliberately modest: with ~83 failures a large grid mostly fits noise (see audit)."""
    rec = {m: best_recipe(rows_a, m, cfg)[0] for m in ("lr", "svm", "et")}
    tree_rec = rec["et"]
    out: list[Candidate] = []
    for pen in ("l1", "l2", "en"):
        for C in (0.01, 0.1, 1.0):
            out.append(make("lr", rec["lr"], "cw", {"penalty": pen, "C": C}, "B"))
    for C in (0.3, 1.0, 3.0, 10.0):
        for g in (0.25, 1.0, 4.0):
            out.append(make("svm", rec["svm"], "cw", {"C": C, "gamma_mult": g}, "B"))
    for leaf in (1, 3, 5):
        for mf in ("sqrt", 0.05, 0.2):
            out.append(make("et", tree_rec, "cw", {"n_estimators": 300, "min_samples_leaf": leaf, "max_features": mf}, "B"))
    for n in (150, 600):
        out.append(make("et", tree_rec, "cw", {"n_estimators": n, "min_samples_leaf": 3}, "B"))
    for leaf in (1, 3, 5):
        out.append(make("rf", tree_rec, "cw", {"n_estimators": 300, "min_samples_leaf": leaf, "max_features": "sqrt"}, "B"))
    out.append(make("rf", tree_rec, "cw", {"n_estimators": 300, "min_samples_leaf": 3, "max_depth": 8}, "B"))
    out.append(make("rf", tree_rec, "cw", {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.2}, "B"))
    for depth in (2, 3, 5):
        for lr in (0.03, 0.1):
            out.append(make("xgb", "rn_native", "cw", {"max_depth": depth, "learning_rate": lr, "subsample": 0.8, "colsample_bytree": 0.5}, "B"))
    out.append(make("xgb", "rn_native", "cw", {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.5, "reg_lambda": 10, "min_child_weight": 5}, "B"))
    out.append(make("xgb", "rn_native", "cw", {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.2}, "B"))
    for leaves, depth in ((4, 3), (8, 3), (16, 5)):
        for lr in (0.03, 0.1):
            out.append(make("lgbm", "rn_native", "cw", {"num_leaves": leaves, "max_depth": depth, "learning_rate": lr, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5, "min_child_samples": 20}, "B"))
    for mcs in (10, 40):
        out.append(make("lgbm", "rn_native", "cw", {"num_leaves": 8, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5, "min_child_samples": mcs}, "B"))
    for lr in (0.03, 0.1):
        out.append(make("hgb", "rn_native", "cw", {"learning_rate": lr, "max_depth": 3, "max_iter": 150}, "B"))
    return out


def stage_c(rows_b: list[dict], cfg: ExpConfig, n_top: int = 3) -> list[Candidate]:
    """Class-imbalance methods for the best configuration of each of the top families (diverse, not three near-duplicates)."""
    seen, tops = set(), []
    for r in rows_b:
        if r["model"] not in seen and r["model"] != "hgb":
            seen.add(r["model"])
            tops.append(r)
        if len(tops) == n_top:
            break
    def recipe_for(r, imb):   # SMOTE/ADASYN need imputed data, so boosters that use native NaN handling get median imputation
        return "r0_median" if (imb in ("smote", "adasyn") and r["recipe"] == "rn_native") else r["recipe"]
    return [make(r["model"], recipe_for(r, imb), imb, r["hp"], "C") for r in tops for imb in IMBALANCE]


def all_rows(y, cfg: ExpConfig) -> list[dict]:
    """Every evaluated single model from stages B and C (deduplicated by name), best first."""
    rb = summaries(stage_b(summaries(stage_a(), y, cfg), cfg), y, cfg)
    seen, out = set(), []
    for r in sorted(rb + summaries(stage_c(rb, cfg), y, cfg), key=lambda r: -r["apMean"]):
        if r["name"] not in seen:
            seen.add(r["name"])
            out.append(r)
    return out


def _cand_from_row(r: dict, stage: str) -> Candidate:
    return make(r["model"], r["recipe"], r["imbalance"], r["hp"], stage)


def stage_e(y, cfg: ExpConfig) -> list[Candidate]:
    """Ensembles built from the strongest independent single models (chosen by development CV only)."""
    from .ensembles import (
        family_best,
        make_rank_average,
        make_raw_voting,
        make_stacking,
        make_voting,
        screen_combos,
    )
    rows = all_rows(y, cfg)
    fb = family_best(rows)
    combos = screen_combos(rows, y)
    out: list[Candidate] = []
    for combo in [c for c in combos if len(c["families"]) in (2, 3)][:2]:        # top two screened soft-voting blends
        out.append(make_voting([_cand_from_row(fb[f], "E") for f in combo["families"]]))
    gbm = max((f for f in ("xgb", "lgbm") if f in fb), key=lambda f: fb[f]["apMean"])
    tree = max((f for f in ("et", "rf") if f in fb), key=lambda f: fb[f]["apMean"])
    out.append(make_stacking([_cand_from_row(fb[f], "E") for f in ("svm", gbm, tree)]))

    # (b) In-fold rank-average ensemble without per-member calibration
    top_fams = combos[0]["families"]
    out.append(make_rank_average([_cand_from_row(fb[f], "E") for f in top_fams]))

    # (c) Bagged ExtraTrees+RF+XGBoost average of raw probabilities
    out.append(make_raw_voting([_cand_from_row(fb[f], "E") for f in ("et", "rf", "xgb")]))
    return out
