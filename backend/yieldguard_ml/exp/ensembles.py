"""Ensembles of the strongest independent models: cheap screening on cached fold scores, then proper in-fold implementations."""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from .runner import load_result
from .space import Candidate

FAMILIES = ("lr", "svm", "et", "rf", "xgb", "lgbm", "hgb")


class InFoldRankAverageClassifier(BaseEstimator, ClassifierMixin):
    """In-fold rank/probability-average ensemble without per-member calibration.
    Each member is fitted on the training fold. Members' scores are mapped through
    their empirical CDF on the training fold's own out-of-fold scores, then averaged with equal weights.
    """
    def __init__(self, estimators: list[tuple[str, BaseEstimator]], cv: int = 5, random_state: int = 42):
        self.estimators = estimators
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        skf = StratifiedKFold(n_splits=self.cv, shuffle=True, random_state=self.random_state)
        
        self.fitted_estimators_ = []
        self.reference_scores_ = []
        
        for name, est_proto in self.estimators:
            oof_scores = np.zeros(len(y), dtype=float)
            for tr_idx, val_idx in skf.split(X, y):
                fold_est = clone(est_proto)
                fold_est.fit(X[tr_idx], y[tr_idx])
                if hasattr(fold_est, "predict_proba"):
                    oof_scores[val_idx] = fold_est.predict_proba(X[val_idx])[:, 1]
                else:
                    oof_scores[val_idx] = fold_est.decision_function(X[val_idx])
            
            self.reference_scores_.append(np.sort(oof_scores))
            
            fitted = clone(est_proto)
            fitted.fit(X, y)
            self.fitted_estimators_.append(fitted)
            
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        member_rank_scores = []
        for fitted, ref in zip(self.fitted_estimators_, self.reference_scores_):
            if hasattr(fitted, "predict_proba"):
                s = fitted.predict_proba(X)[:, 1]
            else:
                s = fitted.decision_function(X)
            rank_score = np.searchsorted(ref, s, side="right") / float(len(ref))
            member_rank_scores.append(rank_score)
            
        avg_score = np.mean(member_rank_scores, axis=0)
        return np.column_stack([1.0 - avg_score, avg_score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def family_best(rows: list[dict]) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for r in rows:
        if r["model"] in FAMILIES and (r["model"] not in best or r["apMean"] > best[r["model"]]["apMean"]):
            best[r["model"]] = r
    return best


def screen_combos(rows: list[dict], y: np.ndarray, top_families: int = 5, sizes=(2, 3, 4)) -> list[dict]:
    """Equal-weight rank averaging of cached fold scores. Scale-free, so no calibration is needed for SCREENING only; the
    combinations that look promising are re-evaluated with proper in-fold calibrated voting / stacking below."""
    fb = family_best(rows)
    fams = sorted(fb, key=lambda f: -fb[f]["apMean"])[:top_families]
    folds = {f: load_result(fb[f]["name"])["folds"] for f in fams}
    out = []
    for k in sizes:
        for combo in itertools.combinations(fams, k):
            aps = []
            for i in range(len(folds[combo[0]])):
                va = np.array(folds[combo[0]][i]["va"])
                blend = np.mean([rankdata(folds[f][i]["scores"]) / len(va) for f in combo], axis=0)
                aps.append(average_precision_score(y[va], blend))
            out.append({"families": list(combo), "names": [fb[f]["name"] for f in combo], "apMean": float(np.mean(aps)), "apStd": float(np.std(aps, ddof=1))})
    return sorted(out, key=lambda r: -r["apMean"])


def _members(comps: list[Candidate], seed: int, calibrate: bool):
    out = []
    for i, c in enumerate(comps):
        est = c.build(seed)
        out.append((f"m{i}_{c.model}", CalibratedClassifierCV(est, method="sigmoid", cv=3) if calibrate else est))
    return out


def make_voting(comps: list[Candidate], stage: str = "E") -> Candidate:
    """Soft voting; every member is sigmoid-calibrated (3-fold, inside the training fold) so probabilities share a scale."""
    name = "voting|" + "+".join(c.name for c in comps)
    return Candidate(name, "voting", "mixed", "cw", {"members": [c.name for c in comps]}, stage,
                     lambda seed, cs=tuple(comps): VotingClassifier(_members(list(cs), seed, calibrate=True), voting="soft"))


def make_stacking(comps: list[Candidate], stage: str = "E") -> Candidate:
    """Stacking: StackingClassifier builds the meta-features from 5-fold out-of-fold base predictions, so the meta-model never
    trains on a prediction made by a base model that had seen that same observation."""
    name = "stacking|" + "+".join(c.name for c in comps)
    return Candidate(name, "stacking", "mixed", "cw", {"members": [c.name for c in comps]}, stage,
                     lambda seed, cs=tuple(comps): StackingClassifier(
                         _members(list(cs), seed, calibrate=False),
                         final_estimator=LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=seed),
                         cv=StratifiedKFold(5, shuffle=True, random_state=seed), stack_method="predict_proba", passthrough=False, n_jobs=1))


def make_rank_average(comps: list[Candidate], stage: str = "E") -> Candidate:
    """In-fold rank/probability-average ensemble without per-member calibration.
    Each member is fitted on the training fold; members' validation scores are mapped through their empirical CDF
    on the training fold's own out-of-fold scores; equal weights."""
    name = "rank_avg|" + "+".join(c.name for c in comps)
    return Candidate(name, "rank_avg", "mixed", "cw", {"members": [c.name for c in comps]}, stage,
                     lambda seed, cs=tuple(comps): InFoldRankAverageClassifier(_members(list(cs), seed, calibrate=False), cv=5, random_state=seed))


def make_raw_voting(comps: list[Candidate], stage: str = "E") -> Candidate:
    """Bagged average of raw probabilities without per-member calibration."""
    name = "raw_voting|" + "+".join(c.name for c in comps)
    return Candidate(name, "raw_voting", "mixed", "cw", {"members": [c.name for c in comps]}, stage,
                     lambda seed, cs=tuple(comps): VotingClassifier(_members(list(cs), seed, calibrate=False), voting="soft"))
