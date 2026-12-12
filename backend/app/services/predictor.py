"""Sample validation and scoring. Feature order always comes from the model manifest, never from the request."""
from __future__ import annotations

import hashlib
import math

import numpy as np


class SampleError(ValueError):
    """The submitted sample is incompatible with the model. `problems` are user-readable sentences."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def vectorize(manifest: dict, features: dict[str, float | None]) -> tuple[np.ndarray, int, str]:
    """Return (1 x n array in model order, missing count, sha256 of the ordered values). Rejects incompatible input."""
    expected: list[str] = manifest["features"]
    exp_set = set(expected)
    problems: list[str] = []
    absent = [f for f in expected if f not in features]
    extra = [k for k in features if k not in exp_set]
    if absent:
        problems.append(f"{len(absent)} required feature(s) are missing, e.g. {', '.join(absent[:5])}.")
    if extra:
        problems.append(f"{len(extra)} unexpected feature(s) were sent, e.g. {', '.join(extra[:5])}.")
    if problems:
        raise SampleError(problems)

    values = np.empty((1, len(expected)), dtype=np.float64)
    for i, name in enumerate(expected):
        v = features[name]
        if v is None:
            values[0, i] = np.nan
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise SampleError([f"Feature '{name}' must be a finite number or null."])
        else:
            values[0, i] = float(v)
    missing = int(np.isnan(values).sum())
    limit = manifest.get("maxMissingFraction")
    if limit is not None and missing / len(expected) > limit:
        raise SampleError([f"{missing / len(expected):.0%} of the required features are missing; this model accepts at most {limit:.0%}."])
    digest = hashlib.sha256(np.nan_to_num(values, nan=-9.87654321e30).tobytes()).hexdigest()
    return values, missing, digest


def score(loaded, values: np.ndarray, top_k: int | None = None) -> tuple[float, list[dict] | None]:
    """Probability-like score for the failure class, plus contributions when the model supports explanation."""
    p = float(loaded.model.predict_proba(values)[0, 1])
    contributions = None
    if loaded.explainer is not None:
        contributions = loaded.explainer.contributions(values, top_k or loaded.manifest.get("explanationTopK", 8))
    return p, contributions


def vectorize_batch(
    manifest: dict,
    samples: list[dict],
) -> tuple[np.ndarray, list[int], list[int], list[str], list[dict]]:
    """
    Vectorize a batch of samples into a 2D numpy array in model feature order.
    Returns:
      valid_values: (M x n_features) array for valid samples
      valid_indices: indices in original `samples` that are valid
      valid_missing: missing feature count per valid sample
      valid_digests: sha256 input digests for valid samples
      unscorable: list of {'index': int, 'sampleId': str, 'reason': str}
    """
    expected: list[str] = manifest["features"]
    exp_set = set(expected)
    n_expected = len(expected)
    limit = manifest.get("maxMissingFraction") or 0.5

    valid_rows: list[np.ndarray] = []
    valid_indices: list[int] = []
    valid_missing: list[int] = []
    valid_digests: list[str] = []
    unscorable: list[dict] = []

    for idx, s in enumerate(samples):
        sid = str(s.get("sample_id") or s.get("sampleId") or f"Sample-{idx + 1}")
        feats: dict = s.get("features") or {}
        if not feats:
            unscorable.append({"index": idx, "sampleId": sid, "reason": "No sensor features provided."})
            continue

        # Check for missing required features
        absent = [f for f in expected if f not in feats]
        if absent:
            # Check if features are 0-indexed or 1-indexed integers (e.g., "0", "1", ... or 0, 1, ...)
            if all(str(i) in feats for i in range(n_expected)):
                row_feats = {f: feats[str(i)] for i, f in enumerate(expected)}
            elif all(str(i + 1) in feats for i in range(n_expected)):
                row_feats = {f: feats[str(i + 1)] for i, f in enumerate(expected)}
            elif all(f"Sensor_{i + 1}" in feats for i in range(n_expected)):
                row_feats = {f: feats[f"Sensor_{i + 1}"] for i, f in enumerate(expected)}
            else:
                unscorable.append({
                    "index": idx,
                    "sampleId": sid,
                    "reason": f"{len(absent)} required feature(s) missing (e.g. {', '.join(absent[:3])}).",
                })
                continue
        else:
            row_feats = feats

        row = np.empty(n_expected, dtype=np.float64)
        has_invalid = False
        invalid_reason = ""

        for ci, name in enumerate(expected):
            v = row_feats.get(name)
            if v is None:
                row[ci] = np.nan
            elif isinstance(v, float) and math.isnan(v):
                row[ci] = np.nan
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                has_invalid = True
                invalid_reason = f"Feature '{name}' has non-finite value '{v}'."
                break
            else:
                row[ci] = float(v)

        if has_invalid:
            unscorable.append({"index": idx, "sampleId": sid, "reason": invalid_reason})
            continue

        missing = int(np.isnan(row).sum())
        if missing / n_expected > limit:
            unscorable.append({
                "index": idx,
                "sampleId": sid,
                "reason": f"Missing values ({missing}/{n_expected}, {missing / n_expected:.0%}) exceed limit ({limit:.0%}).",
            })
            continue

        digest = hashlib.sha256(np.nan_to_num(row, nan=-9.87654321e30).tobytes()).hexdigest()
        valid_rows.append(row)
        valid_indices.append(idx)
        valid_missing.append(missing)
        valid_digests.append(digest)

    if valid_rows:
        valid_values = np.vstack(valid_rows)
    else:
        valid_values = np.empty((0, n_expected), dtype=np.float64)

    return valid_values, valid_indices, valid_missing, valid_digests, unscorable


def score_batch(
    loaded,
    valid_values: np.ndarray,
    threshold: float,
    top_k: int = 8,
) -> tuple[np.ndarray, list[list[dict] | None]]:
    """
    Score a batch of samples with the loaded model.
    Computes probabilities for all samples, and SHAP contributions for high-risk / fail samples
    (or all samples if batch size <= 50).
    """
    if len(valid_values) == 0:
        return np.array([]), []

    probs = loaded.model.predict_proba(valid_values)[:, 1]
    contributions: list[list[dict] | None] = [None] * len(valid_values)

    if loaded.explainer is not None:
        compute_all = len(valid_values) <= 50
        for i, p in enumerate(probs):
            # Compute contributions for all if batch <= 50, or for failure / elevated / high risk
            if compute_all or p >= (threshold * 0.5):
                try:
                    contributions[i] = loaded.explainer.contributions(valid_values[i : i + 1], top_k)
                except Exception:
                    contributions[i] = None

    return probs, contributions

