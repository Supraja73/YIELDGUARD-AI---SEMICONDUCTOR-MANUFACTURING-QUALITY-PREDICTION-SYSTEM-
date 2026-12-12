"""Verification suite for the 3 experimental MLP models, API inference/persistence,
7-model comparison, and multi-criteria dataset recommendation engine.
"""

from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.main import create_app
from app.orm import Base
from app.routers import models as models_router
from app.routers import predict as predict_router
from app.schemas import (
    AutoRecommendOut,
    BatchPredictionOut,
    BatchPredictionRequest,
    CompareModelsOut,
    CompareModelsRequest,
    EvaluationOut,
    ModelOut,
    PredictionOut,
    PredictionRequest,
    RecommendDatasetRequest,
)
from app.services.registry import ModelRegistry

EXP_VERSIONS = [
    "secom-mlp-dev-33d883a4",
    "secom-mlp-orig-dev-33d883a4",
    "secom-mlp-anova60-dev-33d883a4",
]
PROD_VERSIONS = [
    "secom-baseline-7d1448b7",
    "secom-hgb-7d1448b7",
    "secom-lr-7d1448b7",
    "secom-rf-7d1448b7",
]


@pytest.fixture(scope="module")
def db_session_factory():
    """In-memory SQLite session factory seeded with all production + verified experimental models."""
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    reg = ModelRegistry(Settings().artifact_dir)
    with SessionLocal() as session:
        synced = reg.sync_to_db(session)
        assert synced == 7
    return reg, SessionLocal


def test_fastapi_openapi_schema_compiles():
    app = create_app(Settings())
    schema = app.openapi()
    paths = schema["paths"]
    assert "/api/models" in paths
    assert "/api/models/experiments" in paths
    assert "/api/models/recommend" in paths
    assert "/api/predictions/batch/compare" in paths


def test_all_three_experimental_artifacts_verified_dev_only():
    reg = ModelRegistry(Settings().artifact_dir)
    assert reg.versions() == PROD_VERSIONS
    assert reg.experiment_versions() == EXP_VERSIONS

    for v in EXP_VERSIONS:
        m = reg.manifest(v)
        ev = reg.evaluation(v)
        assert m["holdoutAccessed"] is False
        assert ev["holdoutAccessed"] is False
        assert m["explanationSupported"] is False
        assert reg.status(m) == "experimental"
        loaded = reg.load(v)
        x = np.zeros((2, len(m["features"])), dtype=np.float64)
        probs = loaded.model.predict_proba(x)[:, 1]
        assert probs.shape == (2,)
        assert np.all(np.isfinite(probs))

    anova_m = reg.manifest("secom-mlp-anova60-dev-33d883a4")
    assert isinstance(anova_m.get("selectedFeatures"), list)
    assert 0 < len(anova_m["selectedFeatures"]) < len(anova_m["features"])


def test_models_and_experiments_catalogues_are_separate(db_session_factory):
    reg, _ = db_session_factory
    prod = [ModelOut.model_validate(item).model_dump(by_alias=True) for item in models_router.list_models(reg=reg)]
    assert [m["version"] for m in prod] == PROD_VERSIONS

    exp = [ModelOut.model_validate(item).model_dump(by_alias=True) for item in models_router.list_experimental_models(reg=reg)]
    assert [m["version"] for m in exp] == EXP_VERSIONS
    for m in exp:
        assert m["status"] == "experimental"
        assert m["holdoutAccessed"] is False
        assert m["explanationSupported"] is False

    # Evaluation endpoint schema validates all 7 models without failing on missing curves.
    for v in [*PROD_VERSIONS, *EXP_VERSIONS]:
        ev_raw = models_router.get_evaluation(version=v, reg=reg)
        ev = EvaluationOut.model_validate(ev_raw).model_dump(by_alias=True)
        assert ev["modelVersion"] == v


def test_mlp_single_and_batch_inference_persistence_and_experimental_guards(db_session_factory):
    reg, SessionLocal = db_session_factory
    features = {f"feature_{i + 1:03d}": float((i % 7) * 0.25) for i in range(590)}

    for v in EXP_VERSIONS:
        with SessionLocal() as session:
            req = PredictionRequest(
                modelVersion=v,
                sampleId=f"EXP_WAFER_{v[-8:]}",
                datasetName="exp_unit_test.csv",
                features=features,
                groundTruth="fail",
            )
            res = PredictionOut.model_validate(
                predict_router.create_prediction(req=req, reg=reg, session=session)
            ).model_dump(by_alias=True)
            assert res["modelVersion"] == v
            assert res["modelStatus"] == "experimental"
            assert res["contributions"] is None
            assert res["groundTruth"] is None
            assert res["explanationNote"] == "Feature-level explanations are unavailable for this experimental model."
            pred_id = res["id"]

        # Retrieve in a fresh session (simulates page refresh).
        with SessionLocal() as session:
            fetched = PredictionOut.model_validate(
                predict_router.get_prediction(prediction_id=pred_id, reg=reg, session=session)
            ).model_dump(by_alias=True)
            assert fetched["modelStatus"] == "experimental"
            assert fetched["contributions"] is None
            assert fetched["explanationNote"] == "Feature-level explanations are unavailable for this experimental model."

        ds_name = f"batch_{v}.csv"
        with SessionLocal() as session:
            breq = BatchPredictionRequest(
                modelVersion=v,
                datasetName=ds_name,
                samples=[
                    {"sampleId": "S1", "features": features, "groundTruth": "fail"},
                    {"sampleId": "S2", "features": features},
                ],
            )
            batch = BatchPredictionOut.model_validate(
                predict_router.create_batch_predictions(req=breq, reg=reg, session=session)
            ).model_dump(by_alias=True)
            assert batch["summary"]["processedSamples"] == 2
            assert batch["predictions"][0]["modelStatus"] == "experimental"
            assert batch["predictions"][0]["groundTruth"] is None

        with SessionLocal() as session:
            reloaded = BatchPredictionOut.model_validate(
                predict_router.get_batch_by_dataset(dataset_name=ds_name, model_version=v, reg=reg, session=session)
            ).model_dump(by_alias=True)
            assert len(reloaded["predictions"]) == 2
            assert reloaded["predictions"][0]["modelStatus"] == "experimental"


def test_compare_all_seven_models(db_session_factory):
    reg, _ = db_session_factory
    s1 = {f"feature_{i + 1:03d}": 0.5 for i in range(590)}
    # Partially missing sample exceeding 50% missingness (must be cleanly marked unscorable).
    s2 = {f"feature_{i + 1:03d}": (None if i < 400 else 1.0) for i in range(590)}

    req = CompareModelsRequest(
        datasetName="compare7.csv",
        samples=[
            {"sampleId": "GOOD_1", "features": s1},
            {"sampleId": "HIGH_MISS_2", "features": s2},
        ],
    )
    out = CompareModelsOut.model_validate(
        predict_router.compare_all_models(req=req, reg=reg)
    ).model_dump(by_alias=True)
    assert out["modelsCompared"] == 7
    versions_seen = [m["modelVersion"] for m in out["models"]]
    assert set(versions_seen) == set([*PROD_VERSIONS, *EXP_VERSIONS])
    for m in out["models"]:
        assert m["processedSamples"] == 1
        assert m["unscorableCount"] == 1
        if m["modelVersion"] in EXP_VERSIONS:
            assert m["status"] == "experimental"


def test_auto_model_recommendation_multicriteria_and_holdout_safe(db_session_factory):
    reg, _ = db_session_factory
    good_samples = [
        {"sampleId": f"W_{idx}", "features": {f"feature_{i + 1:03d}": float(idx + (i % 5) * 0.1) for i in range(590)}}
        for idx in range(5)
    ]
    req = RecommendDatasetRequest(datasetName="clean_batch.csv", samples=good_samples)
    data = AutoRecommendOut.model_validate(
        models_router.recommend_model_for_dataset(req=req, reg=reg)
    ).model_dump(by_alias=True)

    assert data["holdoutAccessed"] is False
    assert len(data["models"]) == 7
    assert data["recommended"] is not None
    assert data["recommended"]["compatible"] is True
    assert data["bestHistoricalPerformance"] is not None
    assert data["bestDatasetCompatibility"] is not None
    assert sum(data["weights"].values()) == pytest.approx(1.0)

    bad_req = RecommendDatasetRequest(
        datasetName="all_missing.csv",
        samples=[{"sampleId": "BAD_1", "features": {f"feature_{i + 1:03d}": None for i in range(590)}}],
    )
    bad_data = AutoRecommendOut.model_validate(
        models_router.recommend_model_for_dataset(req=bad_req, reg=reg)
    ).model_dump(by_alias=True)
    assert bad_data["confidence"] == "insufficient_evidence"
    assert bad_data["recommended"] is None
