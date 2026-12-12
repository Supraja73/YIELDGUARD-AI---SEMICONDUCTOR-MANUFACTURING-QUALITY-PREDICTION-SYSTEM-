"""Development data access with a hold-out lock.

`load_dev()` returns ONLY the 1,253 development rows that the production run used for training. The 314 hold-out rows
cannot be obtained from it. `holdout_rows()` refuses to run until `frozen.json` exists (written by `freeze`) and refuses to
run a second time, so the hold-out set can be used once, after every decision is final."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..artifacts import read_json
from ..config import artifact_dir
from ..data import SecomData, load_secom
from .config import LEGACY_RUN, exp_dir


class HoldoutLocked(RuntimeError):
    """Hold-out access attempted before the selection was frozen, or a second time."""


@dataclass
class DevData:
    X: pd.DataFrame
    y: np.ndarray
    timestamps: pd.Series
    rows: np.ndarray            # row numbers in the original 1,567-row file
    fingerprint: str

    @property
    def names(self) -> list[str]:
        return list(self.X.columns)


def _split() -> dict:
    return read_json(artifact_dir() / "runs" / LEGACY_RUN / "run_report.json")["split"]


def load_dev() -> DevData:
    data: SecomData = load_secom()
    train = np.array(_split()["trainIndices"])
    return DevData(X=data.X.iloc[train].reset_index(drop=True), y=data.y[train], timestamps=data.timestamps.iloc[train].reset_index(drop=True),
                   rows=train, fingerprint=data.fingerprint)


def holdout_fingerprint() -> str:
    """Hash of the hold-out ROW NUMBERS only (no values, no labels), recorded at freeze time to prove the set did not change."""
    return hashlib.sha256(json.dumps(_split()["testIndices"]).encode()).hexdigest()


def frozen_path():
    return exp_dir() / "frozen.json"


def holdout_result_path():
    return exp_dir() / "holdout_result.json"


def holdout_rows(force: bool = False) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(X, y, row numbers) of the hold-out set. Allowed once, and only after `frozen.json` exists."""
    if not frozen_path().exists():
        raise HoldoutLocked("The hold-out set is locked: run `exp freeze` first so the model and threshold are recorded.")
    if holdout_result_path().exists() and not force:
        raise HoldoutLocked("The hold-out set was already evaluated for this experiment (holdout_result.json exists). It is single-use.")
    frozen = json.loads(frozen_path().read_text())
    if frozen["holdoutRowsSha256"] != holdout_fingerprint():
        raise HoldoutLocked("The hold-out row set changed since the freeze.")
    data = load_secom()
    test = np.array(_split()["testIndices"])
    return data.X.iloc[test].reset_index(drop=True), data.y[test], test


def holdout_features_only() -> pd.DataFrame:
    """Hold-out FEATURES with no labels, for the Phase-1 train-vs-holdout drift diagnostic only. It cannot be used to
    evaluate anything (no outcome is returned) and no modelling decision may depend on it."""
    data = load_secom()
    return data.X.iloc[np.array(_split()["testIndices"])].reset_index(drop=True)
