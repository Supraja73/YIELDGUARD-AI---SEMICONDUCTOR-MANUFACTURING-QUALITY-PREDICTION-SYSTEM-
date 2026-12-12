"""Snapshot experiment code and caches to the durable outputs folder, so a sandbox reset cannot lose the work."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from ..config import BACKEND_DIR, artifact_dir

DEFAULT_OUT = Path("/mnt/user-data/outputs/adv001_state.tar.gz") if Path("/mnt/user-data/outputs").exists() else artifact_dir() / "adv001_state.tar.gz"
OUT = Path(os.environ.get("YG_SNAPSHOT_OUT", str(DEFAULT_OUT)))


def snapshot() -> str:
    root = BACKEND_DIR.parent
    paths = ["backend/yieldguard_ml", "backend/experiments", "backend/tests"]
    exp_cache = artifact_dir() / "experiments"
    if exp_cache.exists():
        paths.append(str(exp_cache.relative_to(root)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "--exclude=__pycache__", "-czf", str(OUT), "-C", str(root), *paths], check=True)
    return str(OUT)
