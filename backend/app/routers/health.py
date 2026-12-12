from fastapi import APIRouter, Depends, Response

from ..config import Settings
from ..db import database_state
from ..deps import get_registry, settings_dep
from ..schemas import Health
from ..services.registry import ModelRegistry

router = APIRouter(tags=["health"])


@router.get("/health", response_model=Health)
@router.get("/healthz", response_model=Health)
def health(reg: ModelRegistry = Depends(get_registry), s: Settings = Depends(settings_dep)):
    """Liveness plus a snapshot of dependencies. Always 200 while the process is up; see /health/ready for readiness."""
    return Health(status="ok", service=s.service_name, version=s.version, database=database_state(), models=len(reg.versions()), active_model=reg.active())


@router.get("/health/ready")
def ready(response: Response, reg: ModelRegistry = Depends(get_registry)):
    """Readiness: 503 unless the database answers and at least one model is registered."""
    db = database_state()
    ok = db == "connected" and len(reg.versions()) > 0
    if not ok:
        response.status_code = 503
    return {"ready": ok, "database": db, "models": len(reg.versions()), "activeModel": reg.active()}
