from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import get_registry
from ..services.registry import ModelNotFound, ModelRegistry

router = APIRouter(tags=["sensors"])


def _version(reg: ModelRegistry, model: str | None) -> str:
    if model:
        return model
    v = reg.active() or next((x for x in reg.versions() if reg.manifest(x)["selectedFinal"]), None)
    if v is None:
        raise ModelNotFound("none")
    return v


@router.get("/sensors/summary")
def sensors_summary(model: str | None = Query(None), reg: ModelRegistry = Depends(get_registry)):
    """Per-sensor statistics of the TRAINING data behind a model (default: the active model)."""
    v = _version(reg, model)
    ref = reg.reference(v)
    sensors = []
    for name, e in ref["features"].items():
        sensors.append({"name": name, "n": e["n"], "missingFraction": e["missingFraction"], "mean": e["mean"], "std": e["std"], "min": e["min"], "max": e["max"],
                        "constant": e["min"] is not None and e["min"] == e["max"], "allMissing": e["n"] == 0})
    return {"modelVersion": v, "datasetId": ref["datasetId"], "trainSamples": ref["trainSamples"], "sensors": sensors}


@router.get("/sensors/{name}/reference")
def sensor_reference(name: str, model: str | None = Query(None), reg: ModelRegistry = Depends(get_registry)):
    """Training distribution of one model feature, shaped for the Sensors page overlay."""
    v = _version(reg, model)
    ref = reg.reference(v)
    e = ref["features"].get(name)
    if e is None or e["n"] == 0:
        raise HTTPException(404, "No reference distribution exists for this feature.")
    return {"sensor": name, "datasetId": ref["datasetId"], "n": e["n"], "mean": e["mean"], "std": e["std"], "edges": e["edges"], "counts": e["counts"]}
