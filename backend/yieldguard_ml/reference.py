"""Training-set reference distributions, one histogram per feature, for the Sensors page."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_reference(X_train: pd.DataFrame, bins: int) -> dict:
    out = {}
    for name in X_train.columns:
        v = X_train[name].to_numpy(dtype=float)
        ok = v[~np.isnan(v)]
        entry = {"n": len(ok), "missingFraction": float(1 - len(ok) / len(v))}
        if len(ok) == 0:
            entry.update(mean=None, std=None, min=None, max=None, edges=[], counts=[])
        else:
            lo, hi = float(ok.min()), float(ok.max())
            if lo == hi:
                edges, counts = [lo - 0.5, hi + 0.5], [len(ok)]
            else:
                c, e = np.histogram(ok, bins=bins, range=(lo, hi))
                edges, counts = [float(x) for x in e], [int(x) for x in c]
            entry.update(mean=float(ok.mean()), std=float(ok.std(ddof=1)) if len(ok) > 1 else 0.0, min=lo, max=hi, edges=edges, counts=counts)
        out[name] = entry
    return out
