"""Exploratory analysis. Label-free statistics use all rows; anything that touches labels is descriptive only."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .data import SecomData


def row_hashes(X: pd.DataFrame) -> np.ndarray:
    """Hash of each row's feature values (NaN-safe), used to find duplicates across splits."""
    arr = np.ascontiguousarray(X.to_numpy(dtype=np.float64))
    return np.array([hashlib.sha1(np.nan_to_num(r, nan=-9.87654321e30).tobytes()).hexdigest() for r in arr])


def run_eda(data: SecomData) -> dict:
    X, y = data.X, data.y
    n, p = X.shape
    miss_col = X.isna().mean().to_numpy()
    miss_row = X.isna().mean(axis=1).to_numpy()
    nunique = X.nunique(dropna=True).to_numpy()
    hashes = row_hashes(X)
    dup_mask = pd.Series(hashes).duplicated(keep=False).to_numpy()
    months = data.timestamps.dt.to_period("M").astype(str)
    monthly = pd.DataFrame({"m": months, "y": y}).groupby("m")["y"].agg(["size", "sum"])
    q = lambda a, qs: {str(k): float(np.quantile(a, k)) for k in qs}
    return {
        "rows": n,
        "features": p,
        "class_counts": {"pass": int((y == 0).sum()), "fail": int((y == 1).sum())},
        "failure_prevalence": float(y.mean()),
        "time_span": {"first": str(data.timestamps.min()), "last": str(data.timestamps.max())},
        "missing": {
            "cells": int(X.isna().sum().sum()),
            "fraction": float(X.isna().to_numpy().mean()),
            "columns_with_any_missing": int((miss_col > 0).sum()),
            "columns_over_50pct_missing": int((miss_col > 0.5).sum()),
            "column_fraction_quantiles": q(miss_col, [0.5, 0.9, 0.99, 1.0]),
            "row_fraction_quantiles": q(miss_row, [0.5, 0.9, 0.99, 1.0]),
        },
        "constant_columns": int((nunique <= 1).sum()),
        "near_constant_columns_le_3_values": int((nunique <= 3).sum()),
        "duplicate_feature_rows": int(dup_mask.sum()),
        "duplicate_rows_with_conflicting_labels": int(
            pd.DataFrame({"h": hashes, "y": y}).groupby("h")["y"].nunique().gt(1).sum()
        ),
        "failures_by_month_descriptive_only": {m: {"samples": int(r["size"]), "failures": int(r["sum"])} for m, r in monthly.iterrows()},
    }
