from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..db import get_session
from ..deps import get_registry
from ..orm import Prediction
from ..schemas import OverviewOut
from ..services.registry import ModelRegistry
from ..services.risk import risk_category
from .predict import _out

router = APIRouter(tags=["overview"])


@router.get("/overview", response_model=OverviewOut)
def overview(reg: ModelRegistry = Depends(get_registry), session: Session = Depends(get_session)):
    """Operations summary. Predicted failures are model outputs, not confirmed manufacturing failures."""
    total = session.scalar(select(func.count()).select_from(Prediction)) or 0
    fails = session.scalar(select(func.count()).select_from(Prediction).where(Prediction.predicted_class == "fail")) or 0
    dist = {"low": 0, "elevated": 0, "high": 0, "critical": 0}
    for score, thr in session.execute(select(Prediction.probability, Prediction.threshold)):
        c = risk_category(score, thr)
        if c:
            dist[c] += 1
    recent = session.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(5)).all()
    ref_version = reg.active() or next((v for v in reg.versions() if reg.manifest(v)["selectedFinal"]), None)
    quality = evaluation = last = None
    if ref_version:
        ev, report = reg.evaluation(ref_version), reg.run_report(ref_version)
        eda = report["eda"]
        quality = {"datasetId": ev["datasetId"], "rows": eda["rows"], "columns": eda["features"], "missingFraction": eda["missing"]["fraction"], "constantSensors": eda["constant_columns"]}
        evaluation = {"modelVersion": ref_version, "datasetId": ev["datasetId"], "metrics": ev["metrics"]}
        last = ev["evaluatedAt"]
    return OverviewOut(processed_samples=total, predicted_failures=fails, selected_model_version=reg.active(), last_evaluation_at=last,
                       dataset_quality=quality, risk_distribution=dist, recent_predictions=[_out(r) for r in recent], evaluation=evaluation)
