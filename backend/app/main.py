"""YieldGuard AI API. Run: uvicorn app.main:app"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from . import db, errors
from .config import Settings, get_settings
from .logging_setup import configure_logging, request_id_var
from .routers import datasets, health, models, overview, predict, sensors
from .services.registry import ModelRegistry

log = logging.getLogger("yieldguard.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    configure_logging(s.log_level, s.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.configure(s.database_url)
        app.state.registry = ModelRegistry(s.artifact_dir)
        if db.get_engine() is not None:
            try:  # mirror model metadata into PostgreSQL; failure must not stop the API from starting
                with db.session_scope() as session:
                    log.info("registry synced", extra={"models": app.state.registry.sync_to_db(session)})
            except Exception:  # noqa: BLE001
                log.warning("registry sync skipped (database not ready or schema not migrated)", exc_info=False)
        log.info("api started", extra={"env": s.environment, "models": len(app.state.registry.versions())})
        yield

    app = FastAPI(title="YieldGuard AI API", version=s.version, lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.state.settings = s
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origin_list, allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type", "Accept"], allow_credentials=False)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        token = request_id_var.set(rid[:64])
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid[:64]
        log.info("request", extra={"request_id": rid[:64], "method": request.method, "path": request.url.path, "status": response.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    errors.install(app)
    for r in (health.router, models.router, predict.router, datasets.router, sensors.router, overview.router):
        app.include_router(r, prefix="/api")
    return app


app = create_app()
