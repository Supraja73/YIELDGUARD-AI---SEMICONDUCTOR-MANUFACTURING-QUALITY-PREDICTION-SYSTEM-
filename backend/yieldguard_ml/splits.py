"""Hold-out split and cross-validation folds. The hold-out set is created once and not looked at until the end."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from .eda import row_hashes


class LeakageError(RuntimeError):
    """Train and test overlap."""


def make_holdout_split(y: np.ndarray, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train, test = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    return np.sort(train), np.sort(test)


def assert_no_leakage(X: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """Raise if any row index, or any identical feature row, appears on both sides of the split."""
    if set(train_idx) & set(test_idx):
        raise LeakageError("Row indices appear in both train and test.")
    h = row_hashes(X)
    shared = set(h[train_idx]) & set(h[test_idx])
    if shared:
        raise LeakageError(f"{len(shared)} identical feature rows appear in both train and test.")


def cv_splitter(n_splits: int, n_repeats: int, seed: int) -> RepeatedStratifiedKFold:
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
