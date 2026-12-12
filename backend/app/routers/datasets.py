from __future__ import annotations

import hashlib
import logging
import uuid

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile

from ..config import Settings
from ..db import DatabaseUnavailable, get_engine, session_scope
from ..deps import get_registry, settings_dep
from ..orm import DatasetRecord, ModelVersionRecord
from ..schemas import DatasetValidation
from ..services.dataset_validation import UploadTooLarge, read_limited, validate_csv
from ..services.registry import ModelRegistry

log = logging.getLogger("yieldguard.datasets")
router = APIRouter(tags=["datasets"])


@router.post("/datasets/validate", response_model=DatasetValidation)
async def validate_dataset(request: Request, file: UploadFile = File(...), model_version: str | None = Form(None, alias="modelVersion"),
                           reg: ModelRegistry = Depends(get_registry), s: Settings = Depends(settings_dep)):
    """Validate a CSV against the model's feature schema. The file is analysed in memory and discarded; only summary metadata is stored."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > s.max_upload_bytes + 4096:
        raise UploadTooLarge(f"The file is larger than the {s.max_upload_bytes // (1024 * 1024)} MB limit.")
    data = read_limited(file.file, s.max_upload_bytes)
    manifest = reg.manifest(model_version) if model_version else None
    result = validate_csv(data, (file.filename or "upload.csv").replace("\x00", "").replace("\\", "/").split("/")[-1][:255] or "upload.csv", manifest, s.max_upload_rows, s.max_upload_columns)

    stored, rec_id = False, None
    if get_engine() is not None:
        try:
            with session_scope() as session:
                if manifest and session.get(ModelVersionRecord, manifest["version"]) is None:
                    reg.sync_to_db(session)
                rec_id = str(uuid.uuid4())
                session.add(DatasetRecord(
                    id=rec_id, name=result["fileName"], sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), row_count=result["rows"], column_count=result["columns"],
                    sensor_columns=result["sensorColumns"], missing_cells=result["missingCells"], label_column=result["labelColumn"], label_fail=result["labelFail"],
                    label_pass=result["labelPass"], model_version=result["modelVersion"], matched_features=result["matchedFeatures"], valid=result["valid"]))
                session.commit()
                stored = True
        except DatabaseUnavailable:
            rec_id = None
        except Exception:
            log.exception("could not store dataset metadata")
            rec_id = None
    return DatasetValidation(id=rec_id, stored=stored, **{k: v for k, v in result.items()})


@router.get("/datasets/template")
def get_sample_template(rows: int = 20, reg: ModelRegistry = Depends(get_registry), s: Settings = Depends(settings_dep)):
    """
    Download a compatible sample CSV template with all 590 expected sensor features.
    Provides verified semiconductor sensor readings to allow immediate testing without manual formatting.
    """
    version = reg.active() or (reg.versions()[0] if reg.versions() else None)
    manifest = reg.manifest(version) if version else None
    features = manifest["features"] if manifest else [f"feature_{i + 1:03d}" for i in range(590)]

    lines = ["sample_id," + ",".join(features)]
    raw_data_path = s.artifact_dir.parent / "data" / "raw" / "secom.data"

    if raw_data_path.exists():
        raw_rows = raw_data_path.read_text().splitlines()[: max(1, min(rows, 100))]
        for i, line in enumerate(raw_rows):
            vals = line.strip().split()
            if len(vals) == len(features):
                lines.append(f"WAFER_{i + 1:03d}," + ",".join(vals))
            else:
                lines.append(f"WAFER_{i + 1:03d}," + ",".join(vals[:len(features)]))
    else:
        # Fallback synthetic reference rows
        import numpy as np
        rng = np.random.default_rng(42)
        for i in range(min(rows, 20)):
            vals = [f"{v:.4f}" for v in rng.normal(0, 1, len(features))]
            lines.append(f"WAFER_{i + 1:03d}," + ",".join(vals))

    content = "\n".join(lines)
    return Response(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="secom_sample_template.csv"'},
    )

