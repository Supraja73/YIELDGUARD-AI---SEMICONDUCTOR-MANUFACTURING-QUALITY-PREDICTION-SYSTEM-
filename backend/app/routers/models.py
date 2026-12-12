
import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import get_registry
from ..schemas import AutoRecommendOut, EvaluationOut, ModelOut, RecommendDatasetRequest
from ..services.recommendation import recommend_for_dataset
from ..services.registry import ModelRegistry

router = APIRouter(tags=["models"])


def model_out(reg: ModelRegistry, version: str) -> dict:
    m = reg.manifest(version)
    ev = reg.evaluation(version)

    return {
        "version": m["version"],
        "family": m["family"],
        "label": m["label"],
        "selectedFinal": m["selectedFinal"],
        "status": reg.status(m),
        "config": m["config"],
        "trainedAt": m["trainedAt"],
        "evaluatedAt": ev["evaluatedAt"],
        "evaluationDatasetId": ev["datasetId"],
        "features": m["features"],
        "selectedFeatures": m.get("selectedFeatures"),
        "preprocessing": m["preprocessing"],
        "threshold": m["threshold"],
        "probabilityCalibrated": m["probabilityCalibrated"],
        "explanationSupported": m["explanationSupported"],
        "maxMissingFraction": m.get("maxMissingFraction"),
        "metrics": ev["metrics"],
        "validationGate": m.get("validationGate"),
        "thresholdPolicy": m.get("thresholdPolicy"),
        "holdoutAccessed": m.get("holdoutAccessed"),
    }


@router.get("/models", response_model=list[ModelOut])
def list_models(reg: ModelRegistry = Depends(get_registry)):
    """Return all registered production model versions."""
    return [model_out(reg, v) for v in reg.versions()]


# IMPORTANT: This fixed route must come before /models/{version}.
@router.get("/models/experiments", response_model=list[ModelOut])
def list_experimental_models(reg: ModelRegistry = Depends(get_registry)):
    """Return all development-only experimental models with verified inference artifacts."""
    out: list[dict] = []
    for version in reg.experiment_versions():
        # Verify checksum, allowlisted skops types, and loadability before exposing for inference.
        reg.load(version)
        out.append(model_out(reg, version))
    return out


@router.get("/models/recommendation")
def model_recommendation():
    """Compare saved development-only cross-validation experiments."""

    results_dir = (
        Path(__file__).resolve().parents[2]
        / "experiments"
        / "adv-001"
        / "results"
    )

    experiments = [
        {
            "id": "legacy_rf",
            "name": "Legacy Random Forest",
            "file": "nested_anova60_corrected_result.json",
            "section": "legacy",
            "features": 590,
            "algorithm": "Random Forest",
        },
        {
            "id": "rf_anova60",
            "name": "RF + ANOVA 60%",
            "file": "nested_anova60_corrected_result.json",
            "section": "safs",
            "features": None,
            "algorithm": "Random Forest",
        },
        {
            "id": "rf_anova80",
            "name": "RF + ANOVA 80%",
            "file": "nested_anova80_corrected_result.json",
            "section": "safs",
            "features": None,
            "algorithm": "Random Forest",
        },
        {
            "id": "rf_importance60",
            "name": "RF Importance 60%",
            "file": "nested_rf60_corrected_result.json",
            "section": "safs",
            "features": None,
            "algorithm": "Random Forest",
        },
        {
            "id": "mlp_original",
            "name": "MLP Original Features",
            "file": "mlp_original_result.json",
            "section": None,
            "features": None,
            "algorithm": "MLP",
        },
        {
            "id": "mlp_anova60",
            "name": "MLP + ANOVA 60%",
            "file": "mlp_anova60_result.json",
            "section": None,
            "features": None,
            "algorithm": "MLP",
        },
    ]

    comparisons = []

    for experiment in experiments:
        path = results_dir / experiment["file"]

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing experiment result: {experiment['file']}"
            )

        data = json.loads(path.read_text())

        # Only accept experiments explicitly marked development-only.
        if data.get("holdoutAccessed") is not False:
            raise ValueError(
                f"Experiment is not verified as development-only: "
                f"{experiment['file']}"
            )

        section = experiment["section"]
        metrics_data = data[section] if section else data

        features = experiment["features"]
        if features is None:
            features = metrics_data.get("meanSelectedFeatures")

        comparisons.append({
            "id": experiment["id"],
            "name": experiment["name"],
            "algorithm": experiment["algorithm"],
            "averagePrecision": metrics_data["apMean"],
            "averagePrecisionSD": metrics_data.get("apSD"),
            "rocAuc": metrics_data["aucMean"],
            "rocAucSD": metrics_data.get("aucSD"),
            "meanSelectedFeatures": features,
            "developmentSamples": data["developmentSamples"],
            "outerFolds": data["outerFolds"],
        })

    # Average Precision is the primary ranking metric.
    # New MLP: development-only 5-fold out-of-fold evaluation.
    mlp_path = (
        Path(__file__).resolve().parents[2]
        / "artifacts"
        / "experiments"
        / "mlp"
        / "secom-mlp-dev-33d883a4"
        / "evaluation.json"
    )

    if not mlp_path.is_file():
        raise FileNotFoundError("Missing development MLP evaluation.")

    mlp_data = json.loads(mlp_path.read_text())

    if mlp_data.get("holdoutAccessed") is not False:
        raise ValueError("MLP experiment is not verified as development-only.")

    comparisons.append({
        "id": "mlp_dev_2026",
        "name": "MLP (128, 64) — New Experiment",
        "algorithm": "MLP Neural Network",
        "averagePrecision": mlp_data["metrics"]["prAuc"],
        "averagePrecisionSD": None,
        "rocAuc": mlp_data["metrics"]["rocAuc"],
        "rocAucSD": None,
        "meanSelectedFeatures": 590,
        "developmentSamples": mlp_data["sampleCount"],
        "outerFolds": mlp_data["crossValidation"]["folds"],
    })   
    comparisons.sort(
        key=lambda item: item["averagePrecision"],
        reverse=True,
    )

    return {
        "source": "Development-only CV: nested CV for prior experiments; 5-fold OOF CV for new MLP",
        "primaryMetric": "Average Precision",
        "developmentSamples": 1253,
        "holdoutAccessed": False,
        "recommendation": comparisons[0],
        "experimentalOnly": True,
        "models": comparisons,
        "notice": (
            "Experimental recommendation only, not production approval. "
            "Legacy Random Forest is a cross-validation reference."
        ),
    }


@router.post("/models/recommend", response_model=AutoRecommendOut)
def recommend_model_for_dataset(
    req: RecommendDatasetRequest,
    reg: ModelRegistry = Depends(get_registry),
):
    """Analyze an uploaded dataset and recommend the most suitable model using dev CV + compatibility."""
    samples_raw = [{"sample_id": s.sample_id, "features": s.features} for s in req.samples]
    try:
        return recommend_for_dataset(reg, req.dataset_name, samples_raw)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/models/{version}", response_model=ModelOut)
def get_model(version: str, reg: ModelRegistry = Depends(get_registry)):
    return model_out(reg, version)


@router.get("/models/{version}/evaluation", response_model=EvaluationOut)
def get_evaluation(version: str, reg: ModelRegistry = Depends(get_registry)):
    """Return the saved evaluation report."""
    return reg.evaluation(version)


@router.get("/metrics")
def metrics(
    version: str | None = Query(None),
    reg: ModelRegistry = Depends(get_registry),
):
    """Return metrics from saved evaluation reports."""

    versions = [version] if version else reg.versions()
    out = []

    for v in versions:
        m, ev = reg.manifest(v), reg.evaluation(v)

        out.append({
            "version": v,
            "status": reg.status(m),
            "datasetId": ev["datasetId"],
            "evaluatedAt": ev["evaluatedAt"],
            "threshold": ev["threshold"],
            "sampleCount": ev["sampleCount"],
            "failureCount": ev["failureCount"],
            "metrics": ev["metrics"],
            "accuracy": ev.get("accuracy"),
            "confusion": ev.get("confusion"),
            "confidenceIntervals95": ev.get("confidenceIntervals95"),
            "reportSha256": m["evaluationSha256"],
        })

    return {
        "activeModel": reg.active(),
        "source": "saved evaluation reports",
        "models": out,
    }
