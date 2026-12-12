"""Nested cross-validation of the SELECTION PROCEDURE.

For each outer fold, using only that fold's training rows: an inner CV scores every shortlisted candidate, the best inner mean
AP wins, a threshold is chosen on that winner's inner out-of-fold scores, the winner is refit on the whole outer-training set,
and the untouched outer fold is scored at that threshold. The outer scores are an honest estimate of what 'run the whole
procedure, then deploy' delivers, including selection optimism and threshold transfer to a refit model."""
from __future__ import annotations

import json
import time
from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from .analysis import best_threshold, op_metrics
from .config import ExpConfig, cache_dir
from .runner import score_of
from .space import Candidate


def _inner(c: Candidate, X, y, cfg: ExpConfig):
    oof = np.zeros(len(y)); aps = []
    for tr, va in StratifiedKFold(cfg.nested_inner_splits, shuffle=True, random_state=cfg.seed).split(X, y):
        s = score_of(c.build(cfg.seed).fit(X[tr], y[tr]), X[va])
        oof[va] = s
        aps.append(average_precision_score(y[va], s))
    return float(np.mean(aps)), oof


def _outer_fold(i, tr, va, shortlist, fixed, X, y, cfg, log):
    path = cache_dir() / f"nested_fold{i}_{cfg.seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    Xtr, ytr = X[tr], y[tr]
    inner = {c.name: _inner(c, Xtr, ytr, cfg) for c in shortlist}
    win = max(shortlist, key=lambda c: inner[c.name][0])
    res = {"fold": i, "winner": win.name, "innerBestAp": inner[win.name][0], "innerAps": {k: v[0] for k, v in inner.items()}, "procedure": {}, "fixed": {}}

    def finish(c, oof):
        t_f2, t_cost = best_threshold(ytr, oof, "f2", cfg), best_threshold(ytr, oof, "cost", cfg)
        s = score_of(c.build(cfg.seed).fit(Xtr, ytr), X[va])
        return {"ap": float(average_precision_score(y[va], s)), "auc": float(roc_auc_score(y[va], s)),
                "f2": {"threshold": t_f2, **op_metrics(y[va], s >= t_f2)}, "cost": {"threshold": t_cost, **op_metrics(y[va], s >= t_cost)}}

    res["procedure"] = finish(win, inner[win.name][1])
    for f in fixed:   # fixed reference models (e.g. the legacy forest) run through the same threshold protocol
        res["fixed"][f.name] = finish(f, _inner(f, Xtr, ytr, cfg)[1])
    path.write_text(json.dumps(res))
    log(f"  outer fold {i}: winner {win.name[:60]}  inner AP {res['innerBestAp']:.3f}  outer AP {res['procedure']['ap']:.3f}")
    return res


def nested_selection(shortlist: list[Candidate], fixed: list[Candidate], X, y, cfg: ExpConfig, log: Callable[[str], None] = print, budget_s: int | None = None):
    """Resumable: returns (results so far, complete?)."""
    t0, out = time.time(), []
    folds = list(RepeatedStratifiedKFold(n_splits=cfg.nested_outer_splits, n_repeats=1, random_state=cfg.seed + 1).split(X, y))
    for i, (tr, va) in enumerate(folds):
        cached = (cache_dir() / f"nested_fold{i}_{cfg.seed}.json").exists()
        if not cached and time.time() - t0 > (budget_s or cfg.time_budget_s):
            return out, False
        out.append(_outer_fold(i, tr, va, shortlist, fixed, X, y, cfg, log))
    return out, True


def summarize_nested(res: list[dict], legacy_name: str) -> dict:
    def pool(get):
        ms = [get(r) for r in res]
        tp, fp, fn, tn = (sum(m[k] for m in ms) for k in ("tp", "fp", "fn", "tn"))
        return op_metrics(np.r_[np.ones(tp + fn), np.zeros(fp + tn)], np.r_[np.ones(tp), np.zeros(fn), np.ones(fp), np.zeros(tn)])
    out = {"outerFolds": len(res), "procedureAp": [r["procedure"]["ap"] for r in res], "innerBestAp": [r["innerBestAp"] for r in res], "winners": [r["winner"] for r in res]}
    out["procedureApMean"], out["innerBestApMean"] = float(np.mean(out["procedureAp"])), float(np.mean(out["innerBestAp"]))
    out["selectionOptimism"] = out["innerBestApMean"] - out["procedureApMean"]
    out["procedureAucMean"] = float(np.mean([r["procedure"]["auc"] for r in res]))
    for pol in ("f2", "cost"):
        out[f"procedure_{pol}"] = pool(lambda r, p=pol: r["procedure"][p])
        out[f"legacy_{pol}"] = pool(lambda r, p=pol: r["fixed"][legacy_name][p])
    out["legacyApMean"] = float(np.mean([r["fixed"][legacy_name]["ap"] for r in res]))
    out["legacyAucMean"] = float(np.mean([r["fixed"][legacy_name]["auc"] for r in res]))
    out["legacyAp"] = [r["fixed"][legacy_name]["ap"] for r in res]
    return out
