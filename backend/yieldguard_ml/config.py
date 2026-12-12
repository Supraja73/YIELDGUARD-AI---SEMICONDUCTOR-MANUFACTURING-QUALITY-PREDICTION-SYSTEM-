"""Single place for every tunable that affects results. Changing any of these changes the run id."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    return Path(os.environ.get("YG_DATA_DIR", BACKEND_DIR / "data"))


def artifact_dir() -> Path:
    return Path(os.environ.get("YG_ARTIFACT_DIR", BACKEND_DIR / "artifacts"))


FEATURE_PREFIX = "feature_"


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    test_size: float = 0.2
    cv_splits: int = 5
    cv_repeats: int = 3
    # Threshold policy: minimise expected inspection cost on out-of-fold training scores.
    # A missed failure is assumed to cost `cost_fn` units; a false alarm (needless inspection) costs `cost_fp`.
    # These are documented assumptions, not measured plant costs. Override them for a real fab.
    cost_fn: float = 10.0
    cost_fp: float = 1.0
    # Calibration is declared adequate only if BOTH hold on out-of-fold training scores.
    calibration_max_ece: float = 0.03
    calibration_min_brier_skill: float = 0.0
    bootstrap_resamples: int = 2000
    max_missing_fraction: float = 0.5
    explanation_top_k: int = 8
    reference_bins: int = 30
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


# Documented invariants of the UCI SECOM files. Loading fails loudly if the files do not match.
SECOM_EXPECTED = {"rows": 1567, "data_columns": 590, "fail": 104, "pass": 1463}
