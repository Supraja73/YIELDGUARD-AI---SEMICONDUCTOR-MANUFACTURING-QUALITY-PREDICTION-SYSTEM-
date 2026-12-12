"""Exception handlers. Clients get a plain-language `detail` and a request id; stack traces, paths and secrets stay in the logs."""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DataError, InterfaceError, OperationalError
from starlette.exceptions import HTTPException as StarletteHTTPException
from yieldguard_ml.artifacts import ArtifactError

from .db import DatabaseUnavailable
from .logging_setup import request_id_var
from .services.dataset_validation import UploadTooLarge, UploadUnreadable
from .services.predictor import SampleError
from .services.registry import ModelNotFound

log = logging.getLogger("yieldguard.api")


def _body(detail: str, status: int, errors: list[dict] | None = None) -> JSONResponse:
    payload = {"detail": detail, "requestId": request_id_var.get()}
    if errors:
        payload["errors"] = errors
    return JSONResponse(payload, status_code=status)


def install(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        errs = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]} for e in exc.errors()]
        first = errs[0] if errs else {"field": "", "message": "invalid request"}
        return _body(f"Invalid request: {first['field']}: {first['message']}".replace(": :", ":"), 422, errs[:20])

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException):
        return _body(str(exc.detail), exc.status_code)

    @app.exception_handler(SampleError)
    async def _sample(_: Request, exc: SampleError):
        return _body(exc.problems[0], 422, [{"message": p} for p in exc.problems])

    @app.exception_handler(ModelNotFound)
    async def _nf(_: Request, exc: ModelNotFound):
        return _body("Model version not found.", 404)

    @app.exception_handler(DatabaseUnavailable)
    async def _db(_: Request, exc: DatabaseUnavailable):
        return _body("The database is not available, so this request cannot be completed.", 503)

    @app.exception_handler(DataError)
    async def _data(_: Request, exc: DataError):
        # The database rejected a value (for example a NUL byte in text). That is the client's input, not a server fault.
        log.warning("database rejected request data: %s", type(exc.orig).__name__)
        return _body("The request contains characters or values that cannot be stored.", 422)

    @app.exception_handler(OperationalError)
    @app.exception_handler(InterfaceError)
    async def _dberr(_: Request, exc: Exception):
        log.error("database error: %s", type(exc).__name__)
        return _body("The database is not available, so this request cannot be completed.", 503)

    @app.exception_handler(ArtifactError)
    async def _art(_: Request, exc: ArtifactError):
        log.error("artifact rejected: %s", exc)
        return _body("The model artifact could not be loaded safely.", 503)

    @app.exception_handler(UploadTooLarge)
    async def _big(_: Request, exc: UploadTooLarge):
        return _body(str(exc), 413)

    @app.exception_handler(UploadUnreadable)
    async def _unread(_: Request, exc: UploadUnreadable):
        return _body(str(exc), 400)

    @app.exception_handler(Exception)
    async def _any(_: Request, exc: Exception):
        log.exception("unhandled error")
        return _body("Internal server error.", 500)
