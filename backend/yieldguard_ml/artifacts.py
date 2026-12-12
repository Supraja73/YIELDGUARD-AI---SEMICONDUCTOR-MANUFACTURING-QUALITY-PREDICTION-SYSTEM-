"""Versioned model artifacts and the model registry file.

Models are stored with skops (not pickle). Loading refuses any file whose SHA-256 differs from its manifest and any file
that references types outside scikit-learn/numpy/scipy. Artifacts must live in the configured trusted directory; callers
can only name a version, never a path."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import skops.io as sio

from .config import artifact_dir

VERSION_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
ALLOWED_PREFIXES = ("sklearn.", "numpy.", "scipy.", "builtins.", "collections.")


class ArtifactError(RuntimeError):
    """Artifact missing, tampered with, or not loadable under the safety policy."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> str:
    """Atomic JSON write. Returns the sha256 of the written bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode()
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def models_root(root: Path | None = None) -> Path:
    return (root or artifact_dir()) / "models"


def model_dir(version: str, root: Path | None = None) -> Path:
    if not VERSION_RE.match(version):
        raise ArtifactError("Invalid model version name.")
    base = models_root(root).resolve()
    d = (base / version).resolve()
    if base not in d.parents:
        raise ArtifactError("Invalid model version name.")
    return d


def save_model(model, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, path)
    return sha256_file(path)


def _patch_cross_version_attrs(obj, seen: set[int] | None = None):
    """Fill removed sklearn >=1.8 attributes (e.g. LogisticRegression.multi_class) when loaded in 1.6.x."""
    if obj is None:
        return obj
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return obj
    seen.add(oid)

    if obj.__class__.__name__ == "LogisticRegression" and not hasattr(obj, "multi_class"):
        obj.multi_class = "deprecated"
    for attr in ("steps", "calibrated_classifiers_", "estimators_", "transformers_"):
        sub = getattr(obj, attr, None)
        if isinstance(sub, (list, tuple)):
            for item in sub:
                _patch_cross_version_attrs(item[-1] if isinstance(item, tuple) else item, seen)
    for attr in ("estimator", "base_estimator"):
        sub = getattr(obj, attr, None)
        if sub is not None:
            _patch_cross_version_attrs(sub, seen)
    return obj


def load_model(path: Path, expected_sha256: str):
    if not path.exists():
        raise ArtifactError("Model file is missing.")
    if sha256_file(path) != expected_sha256:
        raise ArtifactError("Model file does not match its recorded checksum; refusing to load.")
    untrusted = sio.get_untrusted_types(file=path)
    bad = [t for t in untrusted if not t.startswith(ALLOWED_PREFIXES)]
    if bad:
        raise ArtifactError(f"Model references disallowed types: {bad[:3]}; refusing to load.")
    return _patch_cross_version_attrs(sio.load(path, trusted=untrusted))


def list_versions(root: Path | None = None) -> list[str]:
    base = models_root(root)
    if not base.exists():
        return []
    return sorted(p.name for p in base.iterdir() if (p / "manifest.json").exists())


def read_manifest(version: str, root: Path | None = None) -> dict:
    return read_json(model_dir(version, root) / "manifest.json")


# ---- registry -------------------------------------------------------------------------------------------------------

def registry_path(root: Path | None = None) -> Path:
    return (root or artifact_dir()) / "registry.json"


def read_registry(root: Path | None = None) -> dict:
    p = registry_path(root)
    return read_json(p) if p.exists() else {"active": None, "history": []}


def promote(version: str, root: Path | None = None, force: bool = False, actor: str = "cli") -> dict:
    """Make `version` the active model. Requires the version to have passed its validation gate (set at training time from
    cross-validation only) unless force=True. Metrics on the hold-out set never influence promotion."""
    manifest = read_manifest(version, root)
    if not manifest.get("validated") and not force:
        raise ArtifactError(f"{version} has not passed its validation gate ({manifest.get('validationGate', {}).get('reason', 'no reason recorded')}). Use --force to override.")
    reg = read_registry(root)
    reg["history"].append({"version": version, "previous": reg.get("active"), "at": datetime.now(UTC).isoformat(), "by": actor, "forced": bool(force and not manifest.get("validated"))})
    reg["active"] = version
    write_json(registry_path(root), reg)
    return reg


def status_of(manifest: dict, reg: dict) -> str:
    if reg.get("active") == manifest["version"]:
        return "active"
    return "validated" if manifest.get("validated") else "candidate"
