"""Experiment configuration. Everything that changes a result is here and is written into the saved reports."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import BACKEND_DIR, artifact_dir

EXP_ID = "adv-001"
LEGACY_VERSION = "secom-rf-7d1448b7"     # the model being compared against; its production run supplies the split
LEGACY_RUN = "7d1448b7"


@dataclass(frozen=True)
class ExpConfig:
    seed: int = 42
    # Identical to the production run, so every candidate sees exactly the same folds as the legacy model.
    cv_splits: int = 5
    cv_repeats: int = 3
    nested_outer_splits: int = 5
    nested_inner_splits: int = 3
    bootstrap_resamples: int = 2000
    # Threshold policies. The 10:1 ratio is only an assumption carried over from the first run; it is adjustable.
    cost_fn: float = 10.0
    cost_fp: float = 1.0
    f_beta: float = 2.0
    min_recall_target: float = 0.60
    # Decision rules fixed BEFORE results were seen (documented in docs/EXPERIMENTS.md):
    replace_alpha: float = 0.10          # one-sided corrected paired t-test p-value needed to replace the legacy model
    ensemble_min_gain_se: float = 1.0    # an ensemble must beat the best single model by this many SEs to be kept
    time_budget_s: int = 255             # per runner invocation (tool-call limit); progress is cached

    def as_dict(self) -> dict:
        return asdict(self)


def exp_dir() -> Path:
    """Small, human-readable outputs (configs, reports, results JSON). Safe to commit."""
    d = BACKEND_DIR / "experiments" / EXP_ID
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_dir() -> Path:
    """Large per-candidate CV caches. Git-ignored."""
    d = artifact_dir() / "experiments" / EXP_ID / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d
