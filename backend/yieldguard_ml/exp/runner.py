"""Resumable cross-validation runner. Every candidate is evaluated on IDENTICAL folds (same as the production run) and its
per-fold validation scores are cached, so an interrupted run resumes and any metric can be recomputed later."""
from __future__ import annotations

import hashlib
import json
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

from .config import ExpConfig, cache_dir
from .space import Candidate

warnings.filterwarnings("ignore")


def make_folds(X, y, cfg: ExpConfig):
    return list(RepeatedStratifiedKFold(n_splits=cfg.cv_splits, n_repeats=cfg.cv_repeats, random_state=cfg.seed).split(X, y))


def cache_file(name: str) -> Path:
    return cache_dir() / (hashlib.sha1(name.encode()).hexdigest()[:20] + ".json")


def load_result(name: str) -> dict | None:
    p = cache_file(name)
    return json.loads(p.read_text()) if p.exists() else None


def score_of(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def feature_counts(pipe, X) -> list[tuple[str, int]]:
    """Feature count after each preprocessing stage (samplers act only while fitting, so they are skipped)."""
    counts, Z = [("input", int(X.shape[1]))], X[:5]
    if not hasattr(pipe, "steps"):   # ensembles: each member carries its own preprocessing
        return counts + [("ensemble members", len(getattr(pipe, "estimators", [])))]
    for name, step in pipe.steps[:-1]:
        if name == "sampler":
            continue
        Z = step.transform(Z)
        counts.append((name, int(Z.shape[1])))
    return counts


def partial_file(name: str) -> Path:
    return cache_file(name).with_suffix(".partial.json")


def run_candidate(c: Candidate, X: np.ndarray, y: np.ndarray, folds, cfg: ExpConfig, deadline: float | None = None) -> dict | None:
    """Evaluate one candidate fold by fold, checkpointing after every fold so long candidates resume instead of restarting.
    Returns None if the deadline passed before all folds finished (progress is saved)."""
    pf = partial_file(c.name)
    out = json.loads(pf.read_text()) if pf.exists() else {"name": c.name, "model": c.model, "recipe": c.recipe, "imbalance": c.imbalance, "hp": c.hp, "stage": c.stage, "folds": []}
    try:
        for i in range(len(out["folds"]), len(folds)):
            if deadline is not None and time.time() > deadline and i > len(out["folds"]) - 1 and out["folds"] is not None and i < len(folds):
                if i > 0 or deadline - time.time() < -1:
                    pf.write_text(json.dumps(out))
                    return None
            tr, va = folds[i]
            t = time.time()
            pipe = c.build(cfg.seed).fit(X[tr], y[tr])
            s = score_of(pipe, X[va])
            rec = {"va": va.tolist(), "scores": [round(float(v), 6) for v in s], "fit_s": round(time.time() - t, 2)}
            if i == 0:
                rec["featureCounts"] = feature_counts(pipe, X[tr])
            out["folds"].append(rec)
            pf.write_text(json.dumps(out))
    except Exception as exc:  # a failing candidate is recorded, never allowed to stop the experiment
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    if pf.exists():
        pf.unlink()
    return out


def run_stage(cands: list[Candidate], X, y, folds, cfg: ExpConfig, log: Callable[[str], None] = print, budget_s: int | None = None) -> int:
    """Run uncached candidates until the time budget is spent. Returns how many remain (0 = stage complete)."""
    from sklearn.metrics import average_precision_score
    budget = cfg.time_budget_s if budget_s is None else budget_s
    t0, remaining = time.time(), 0
    for k, c in enumerate(cands):
        cached = load_result(c.name)
        if cached is not None and "error" not in cached:   # failed candidates are retried
            continue
        if time.time() - t0 > budget:
            remaining += 1
            continue
        r = run_candidate(c, X, y, folds, cfg, deadline=t0 + budget)
        if r is None:   # out of time mid-candidate; partial progress is saved
            remaining += 1
            continue
        cache_file(c.name).write_text(json.dumps(r))
        if "error" in r:
            log(f"  FAILED {c.name}: {r['error']}")
        else:
            ap = np.mean([average_precision_score(y[f["va"]], f["scores"]) for f in r["folds"]])
            log(f"  [{k + 1}/{len(cands)}] {c.name:<78} AP {ap:.3f}  ({sum(f['fit_s'] for f in r['folds']):.0f}s)")
    return remaining
