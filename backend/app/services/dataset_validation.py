"""Server-side CSV validation against a model's feature schema. The upload is analysed in memory and never written to disk."""
from __future__ import annotations

import csv
import io

import numpy as np

MISSING = {"", "nan", "na", "n/a", "null", "none"}
LABEL_NAMES = {"target", "label", "labels", "class", "y", "failure", "fail", "is_failure", "pass/fail", "pass_fail", "outcome"}


class UploadTooLarge(ValueError):
    pass


class UploadUnreadable(ValueError):
    pass


def read_limited(stream, limit: int) -> bytes:
    """Read at most `limit` bytes; raise UploadTooLarge instead of buffering an unbounded body."""
    buf = bytearray()
    while True:
        chunk = stream.read(1 << 20)
        if not chunk:
            return bytes(buf)
        buf += chunk
        if len(buf) > limit:
            raise UploadTooLarge(f"The file is larger than the {limit // (1024 * 1024)} MB limit.")


def _label(raw: str):
    v = raw.strip().lower()
    if v in MISSING:
        return None
    if v in {"1", "1.0", "fail", "failure", "true", "yes"}:
        return 1
    if v in {"-1", "-1.0", "0", "0.0", "pass", "ok", "false", "no"}:
        return 0
    return "bad"


def validate_csv(data: bytes, file_name: str, manifest: dict | None, max_rows: int, max_cols: int) -> dict:
    issues: list[dict] = []
    err = lambda code, msg: issues.append({"level": "error", "code": code, "message": msg})
    warn = lambda code, msg: issues.append({"level": "warning", "code": code, "message": msg})

    if not file_name.lower().endswith(".csv"):
        raise UploadUnreadable("Only .csv files are accepted.")
    if not data:
        raise UploadUnreadable("The file is empty.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadUnreadable("The file is not valid UTF-8 text.") from exc
    if "\x00" in text:
        raise UploadUnreadable("The file contains binary data.")

    first = text.split("\n", 1)[0]
    delimiter = max([",", ";", "\t"], key=lambda d: first.count(d))
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error as exc:  # e.g. a single field over the 128 KB parser limit, or a stray NUL
        raise UploadUnreadable(f"The file is not a well-formed CSV ({str(exc).split(' (')[0]}).") from exc
    while rows and all(c.strip() == "" for c in rows[-1]):
        rows.pop()
    if len(rows) < 2:
        raise UploadUnreadable("The file needs a header row and at least one data row.")
    header = [h.strip() for h in rows[0]]
    body = rows[1:]
    if len(header) > max_cols:
        raise UploadUnreadable(f"The file has {len(header)} columns; the limit is {max_cols}.")
    if len(body) > max_rows:
        raise UploadUnreadable(f"The file has {len(body)} rows; the limit is {max_rows}.")
    if any(h == "" for h in header) or len(set(header)) != len(header):
        err("header", "Column names must be present and unique.")
    ragged = [i + 2 for i, r in enumerate(body) if len(r) != len(header)]
    if ragged:
        err("ragged_rows", f"{len(ragged)} row(s) do not have {len(header)} values (first at line {ragged[0]}).")
        return _result(file_name, len(data), len(body), header, delimiter, [], [], 0, None, None, None, manifest, issues, None, None)

    sensors, meta, label_col, label_vals = [], [], None, None
    cols: dict[str, np.ndarray] = {}
    missing_cells = 0
    for ci, name in enumerate(header):
        raw = [r[ci] for r in body]
        if label_col is None and name.lower() in LABEL_NAMES:
            parsed = [_label(x) for x in raw]
            if "bad" in parsed:
                warn("label_values", f"Column '{name}' has values other than pass/fail and was not used as a label.")
            else:
                label_col, label_vals = name, parsed
                continue
        arr = np.empty(len(raw))
        ok = True
        for i, tok in enumerate(raw):
            t = tok.strip()
            if t.lower() in MISSING:
                arr[i] = np.nan
                continue
            try:
                arr[i] = float(t)
            except ValueError:
                ok = False
                break
            if not np.isfinite(arr[i]):
                ok = False
                break
        if ok:
            sensors.append(name)
            cols[name] = arr
            missing_cells += int(np.isnan(arr).sum())
        else:
            meta.append(name)
    if not sensors:
        err("no_sensors", "No numeric sensor columns were found.")

    lf = lp = None
    if label_vals is not None:
        lf, lp = sum(1 for v in label_vals if v == 1), sum(1 for v in label_vals if v == 0)

    eligible = None
    matched = []
    missing_feats: list[str] = []
    extra = 0
    if manifest is not None:
        feats = manifest["features"]
        have = set(sensors)
        matched = [f for f in feats if f in have]
        missing_feats = [f for f in feats if f not in have]
        extra = len(have - set(feats))
        if missing_feats:
            err("missing_features", f"{len(missing_feats)} of the model's {len(feats)} required features have no column with the same name.")
        else:
            m = np.column_stack([np.isnan(cols[f]) for f in feats])
            limit = manifest.get("maxMissingFraction") or 1.0
            eligible = int((m.mean(axis=1) <= limit).sum())
            if eligible < len(body):
                warn("ineligible_rows", f"{len(body) - eligible} row(s) exceed the model's missing-value limit and cannot be scored.")
    return _result(file_name, len(data), len(body), header, delimiter, sensors, meta, missing_cells, label_col, (lf, lp), None, manifest, issues, matched_n=len(matched) if manifest else None, missing_feats=missing_feats, extra=extra, eligible=eligible)


def _result(file_name, size, n_rows, header, delimiter, sensors, meta, missing_cells, label_col, label_counts, _unused, manifest, issues,
            matched_n=None, missing_feats=None, extra=0, eligible=None):
    lf, lp = label_counts if label_counts else (None, None)
    missing_feats = missing_feats or []
    return {
        "valid": not any(i["level"] == "error" for i in issues),
        "fileName": file_name, "sizeBytes": size, "rows": n_rows, "columns": len(header), "delimiter": delimiter,
        "sensorColumns": len(sensors), "metadataColumns": meta, "missingCells": missing_cells,
        "labelColumn": label_col, "labelFail": lf, "labelPass": lp,
        "modelVersion": manifest["version"] if manifest else None, "matchedFeatures": matched_n,
        "missingFeatures": missing_feats[:20], "missingFeatureCount": len(missing_feats), "extraColumns": extra,
        "eligibleRows": eligible, "issues": issues,
    }
