"""SECOM loading, schema validation and (optional) download.

Source: UCI Machine Learning Repository, SECOM (dataset 179), https://archive.ics.uci.edu/dataset/179/secom
Files: secom.data (1567 rows x 590 numeric columns, NaN = missing), secom_labels.data (label -1 pass / 1 fail, timestamp).
"""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FEATURE_PREFIX, SECOM_EXPECTED, data_dir

UCI_ZIP = "https://archive.ics.uci.edu/static/public/179/secom.zip"
# A public GitHub copy of the same two files. Used only when UCI is unreachable and only with allow_mirror=True.
MIRROR_BASE = "https://raw.githubusercontent.com/aimwts/ai_semicon-Data-Analysis/main/wafer_dataset"
DATA_FILE, LABEL_FILE = "secom.data", "secom_labels.data"


class DataValidationError(ValueError):
    """The data does not match the documented SECOM structure."""


@dataclass
class SecomData:
    X: pd.DataFrame          # float64, NaN for missing, columns feature_001..feature_590
    y: np.ndarray            # 1 = fail, 0 = pass
    timestamps: pd.Series    # datetime64
    fingerprint: str         # sha256 over both raw files

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def feature_names(n: int = SECOM_EXPECTED["data_columns"]) -> list[str]:
    return [f"{FEATURE_PREFIX}{i + 1:03d}" for i in range(n)]


def sha256_of(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def download(dest: Path | None = None, allow_mirror: bool = False) -> dict:
    """Fetch the two files. UCI first. The mirror is used only on request, and the result is still validated."""
    dest = dest or data_dir() / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    source = "uci"
    try:
        with urllib.request.urlopen(UCI_ZIP, timeout=60) as r:
            blob = r.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in (DATA_FILE, LABEL_FILE):
                (dest / name).write_bytes(z.read(name))
    except Exception as exc:  # network or archive problem
        if not allow_mirror:
            raise RuntimeError(
                "UCI could not be reached. Download secom.zip manually from "
                "https://archive.ics.uci.edu/dataset/179/secom, extract secom.data and secom_labels.data into "
                f"{dest}, or re-run with --allow-mirror to use a GitHub copy (still validated). Cause: {exc}"
            ) from exc
        source = "mirror"
        for name in (DATA_FILE, LABEL_FILE):
            with urllib.request.urlopen(f"{MIRROR_BASE}/{name}", timeout=60) as r:
                (dest / name).write_bytes(r.read())
    data = load_secom(dest)
    return {"source": source, "sha256": data.fingerprint, "rows": len(data.y)}


def _read_matrix(path: Path) -> np.ndarray:
    try:
        return np.loadtxt(path, dtype=np.float64)  # whitespace separated; 'NaN' parses to nan
    except ValueError as exc:
        raise DataValidationError(f"{path.name} is not a rectangular numeric matrix: {exc}") from exc


def load_secom(raw_dir: Path | None = None, strict: bool = True) -> SecomData:
    """Load and validate. With strict=True the files must match the documented UCI structure exactly."""
    raw_dir = raw_dir or data_dir() / "raw"
    data_path, label_path = raw_dir / DATA_FILE, raw_dir / LABEL_FILE
    for p in (data_path, label_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run `python -m yieldguard_ml data download` or follow docs/DATASET.md.")

    X = _read_matrix(data_path)
    if X.ndim != 2:
        raise DataValidationError("secom.data must be a 2-D matrix.")

    raw = [ln.strip() for ln in label_path.read_text().splitlines() if ln.strip()]
    labels, stamps = [], []
    for i, ln in enumerate(raw, 1):
        parts = ln.split(None, 1)
        if len(parts) != 2:
            raise DataValidationError(f"secom_labels.data line {i} should be '<label> \"<dd/mm/yyyy hh:mm:ss>\"'.")
        labels.append(parts[0])
        stamps.append(parts[1].strip().strip('"'))
    bad = sorted(set(labels) - {"-1", "1"})
    if bad:
        raise DataValidationError(f"Unexpected label values {bad}; SECOM uses -1 (pass) and 1 (fail).")
    if len(labels) != X.shape[0]:
        raise DataValidationError(f"{X.shape[0]} data rows but {len(labels)} labels.")
    ts = pd.to_datetime(pd.Series(stamps), format="%d/%m/%Y %H:%M:%S", errors="coerce")
    if ts.isna().any():
        raise DataValidationError("Some label timestamps do not parse as dd/mm/yyyy hh:mm:ss.")
    if np.isinf(X).any():
        raise DataValidationError("secom.data contains infinite values.")
    if np.isnan(X).all(axis=1).any():
        raise DataValidationError("At least one row is entirely missing.")

    y = (np.array(labels) == "1").astype(np.int64)
    if strict:
        got = {"rows": X.shape[0], "data_columns": X.shape[1], "fail": int(y.sum()), "pass": int((1 - y).sum())}
        if got != SECOM_EXPECTED:
            raise DataValidationError(f"Files do not match the documented SECOM structure. Expected {SECOM_EXPECTED}, got {got}.")

    df = pd.DataFrame(X, columns=feature_names(X.shape[1]))
    return SecomData(X=df, y=y, timestamps=ts, fingerprint=sha256_of(data_path, label_path))


def export_csv(data: SecomData, path: Path, rows: np.ndarray | None = None) -> int:
    """Write the CSV format the web interface accepts: Time, feature_001.., label (-1 pass / 1 fail)."""
    idx = np.arange(len(data.y)) if rows is None else np.asarray(rows)
    out = data.X.iloc[idx].copy()
    out.insert(0, "Time", data.timestamps.iloc[idx].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy())
    out["label"] = np.where(data.y[idx] == 1, 1, -1)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return len(out)
