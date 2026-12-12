"""Optional MLflow logging. Active only when MLFLOW_TRACKING_URI is set and mlflow is installed."""
from __future__ import annotations

import logging
import os

log = logging.getLogger("yieldguard.tracking")


def log_run(run_id: str, versions: list[dict]) -> bool:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return False
    try:
        import mlflow
    except ImportError:
        log.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed; skipping tracking.")
        return False
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("yieldguard-secom")
    with mlflow.start_run(run_name=run_id):
        for v in versions:
            with mlflow.start_run(run_name=v["version"], nested=True):
                mlflow.log_params({k: str(val) for k, val in v["config"].items()})
                mlflow.log_param("threshold", v["threshold"])
                mlflow.log_metrics({k: float(x) for k, x in v["metrics"].items() if x is not None})
                mlflow.log_dict(v["manifest"], "manifest.json")
    return True
