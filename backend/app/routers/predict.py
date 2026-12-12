from __future__ import annotations

import logging
import time
import uuid
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from ..db import get_session
from ..deps import get_registry
from ..orm import ModelVersionRecord, Prediction
from ..schemas import (
    BatchPredictionOut,
    BatchPredictionRequest,
    BatchPredictionSummary,
    BatchRunListItem,
    CompareModelsRequest,
    CompareModelsOut,
    ComparedModelResult,
    ComparedSamplePrediction,
    ComparedSampleAgreement,
    PredictionOut,
    PredictionPage,
    PredictionRequest,
    UnscorableSample,
)
from ..services import predictor
from ..services.registry import ModelRegistry
from ..services.risk import risk_category

log = logging.getLogger("yieldguard.predict")
router = APIRouter(tags=["predictions"])
NOTE = "Contributions explain the model's raw score before any calibration. They describe model behaviour, not causes in the process."
EXP_UNAVAILABLE_NOTE = "Feature-level explanations are unavailable for this experimental model."


def _resolve_status(reg: ModelRegistry | None, session: Session | None, version: str) -> str | None:
    if reg is not None:
        try:
            return reg.status(reg.manifest(version))
        except Exception:
            pass
    if session is not None:
        try:
            rec = session.get(ModelVersionRecord, version)
            if rec:
                return rec.status
        except Exception:
            pass
    return None


def _out(p: Prediction, unit: str | None = None, model_status: str | None = None) -> PredictionOut:
    note = NOTE if p.contributions else (EXP_UNAVAILABLE_NOTE if model_status == "experimental" else None)
    return PredictionOut(
        id=p.id,
        created_at=p.created_at,
        model_version=p.model_version,
        model_status=model_status,
        sample_id=p.sample_id,
        dataset_name=p.dataset_name,
        predicted_class=p.predicted_class,
        probability=p.probability,
        probability_calibrated=p.probability_calibrated,
        threshold=p.threshold,
        risk_level=risk_category(p.probability, p.threshold),
        contributions=p.contributions,
        ground_truth=p.ground_truth,
        evaluation_run_id=p.evaluation_run_id,
        missing_count=p.missing_count,
        explanation_unit=unit,
        explanation_note=note,
    )


def _predict(req: PredictionRequest, reg: ModelRegistry, session: Session) -> PredictionOut:
    loaded = reg.load(req.model_version)                       # 404 unknown, 503 if the artifact fails verification
    is_experimental = loaded.status == "experimental"
    values, missing, digest = predictor.vectorize(loaded.manifest, req.features)   # 422 for incompatible samples
    p, contrib = predictor.score(loaded, values)
    if session.get(ModelVersionRecord, req.model_version) is None:
        reg.sync_to_db(session)
    rec = Prediction(
        id=str(uuid.uuid4()), model_version=req.model_version, evaluation_run_id=reg.evaluation_run_id(session, req.model_version),
        sample_id=req.sample_id, dataset_name=req.dataset_name, input_sha256=digest, missing_count=missing,
        predicted_class="fail" if p >= loaded.manifest["threshold"] else "pass", probability=p,
        probability_calibrated=loaded.manifest["probabilityCalibrated"], threshold=loaded.manifest["threshold"],
        contributions=contrib, ground_truth=None if is_experimental else req.ground_truth)
    session.add(rec)
    session.commit()
    session.refresh(rec)
    log.info("prediction saved", extra={"prediction_id": rec.id, "model_version": rec.model_version, "predicted_class": rec.predicted_class, "experimental": is_experimental})
    return _out(rec, loaded.manifest.get("explanationUnit"), model_status=loaded.status)


@router.post("/predictions", response_model=PredictionOut, status_code=201)
def create_prediction(req: PredictionRequest, reg: ModelRegistry = Depends(get_registry), session: Session = Depends(get_session)):
    """Score one sample with a registered model and save the prediction. Required: every feature the model expects, by exact name."""
    return _predict(req, reg, session)


@router.post("/predict", response_model=PredictionOut, status_code=201, include_in_schema=True)
def create_prediction_alias(req: PredictionRequest, reg: ModelRegistry = Depends(get_registry), session: Session = Depends(get_session)):
    """Alias of POST /api/predictions."""
    return _predict(req, reg, session)


@router.get("/predictions", response_model=PredictionPage)
def list_predictions(
    q: str | None = None, outcome: str | None = Query(None, pattern="^(fail|pass)$"), model: str | None = None,
    date_from: str | None = Query(None, alias="from", pattern=r"^\d{4}-\d{2}-\d{2}$"), date_to: str | None = Query(None, alias="to", pattern=r"^\d{4}-\d{2}-\d{2}$"),
    page: int = Query(1, ge=1), page_size: int = Query(10, alias="pageSize", ge=1, le=100), reg: ModelRegistry = Depends(get_registry), session: Session = Depends(get_session),
):
    stmt = select(Prediction)
    if (q and "\x00" in q) or (model and "\x00" in model):
        raise HTTPException(422, "Search text must not contain NUL characters.")
    if q and q.strip():
        like = f"%{q.strip().replace('%', '').replace('_', '')}%"
        stmt = stmt.where(or_(Prediction.id.ilike(like), Prediction.sample_id.ilike(like), Prediction.dataset_name.ilike(like)))
    if outcome:
        stmt = stmt.where(Prediction.predicted_class == outcome)
    if model:
        stmt = stmt.where(Prediction.model_version == model)
    try:
        if date_from:
            stmt = stmt.where(Prediction.created_at >= datetime.strptime(date_from, "%Y-%m-%d").replace(tzinfo=UTC))
        if date_to:
            stmt = stmt.where(Prediction.created_at < datetime.strptime(date_to, "%Y-%m-%d").replace(tzinfo=UTC) + timedelta(days=1))
    except ValueError as exc:
        raise HTTPException(422, "Dates must be real calendar dates in YYYY-MM-DD form.") from exc
    total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = session.scalars(stmt.order_by(Prediction.created_at.desc(), Prediction.id).offset((page - 1) * page_size).limit(page_size)).all()
    status_cache: dict[str, str | None] = {}
    items = []
    for r in rows:
        if r.model_version not in status_cache:
            status_cache[r.model_version] = _resolve_status(reg, session, r.model_version)
        items.append(_out(r, model_status=status_cache[r.model_version]))
    return PredictionPage(items=items, total=total, page=page, page_size=page_size)


@router.post("/predictions/batch", response_model=BatchPredictionOut, status_code=201)
def create_batch_predictions(
    req: BatchPredictionRequest,
    reg: ModelRegistry = Depends(get_registry),
    session: Session = Depends(get_session),
):
    """
    Score an entire batch of manufacturing samples in one operation.
    Processes all eligible samples with the fitted model pipeline, calculates risk levels,
    computes explanatory contributions, and saves predictions to the database.
    """
    loaded = reg.load(req.model_version)
    is_experimental = loaded.status == "experimental"
    manifest = loaded.manifest
    threshold = float(manifest["threshold"])
    unit = manifest.get("explanationUnit")
    if session.get(ModelVersionRecord, req.model_version) is None:
        reg.sync_to_db(session)
    eval_run_id = reg.evaluation_run_id(session, req.model_version)

    samples_raw = [
        {"sample_id": s.sample_id, "features": s.features, "ground_truth": s.ground_truth}
        for s in req.samples
    ]
    valid_values, valid_indices, valid_missing, valid_digests, unscorable_raw = (
        predictor.vectorize_batch(manifest, samples_raw)
    )

    unscorable = [
        UnscorableSample(sample_id=u["sampleId"], index=u["index"], reason=u["reason"])
        for u in unscorable_raw
    ]

    out_predictions: list[PredictionOut] = []
    pass_count = 0
    fail_count = 0
    high_risk_count = 0

    if len(valid_values) > 0:
        probs, contributions = predictor.score_batch(loaded, valid_values, threshold)
        new_records: list[Prediction] = []
        now = datetime.now(UTC)

        for i, idx in enumerate(valid_indices):
            sample_req = req.samples[idx]
            p = float(probs[i])
            pred_class = "fail" if p >= threshold else "pass"
            risk = risk_category(p, threshold)

            if pred_class == "fail":
                fail_count += 1
            else:
                pass_count += 1

            if risk in ("elevated", "high", "critical"):
                high_risk_count += 1

            rec = Prediction(
                id=str(uuid.uuid4()),
                created_at=now,
                model_version=req.model_version,
                evaluation_run_id=eval_run_id,
                dataset_id=req.dataset_id,
                sample_id=sample_req.sample_id,
                dataset_name=req.dataset_name,
                input_sha256=valid_digests[i],
                missing_count=valid_missing[i],
                predicted_class=pred_class,
                probability=p,
                probability_calibrated=manifest.get("probabilityCalibrated"),
                threshold=threshold,
                contributions=contributions[i],
                ground_truth=None if is_experimental else sample_req.ground_truth,
            )
            new_records.append(rec)
            out_predictions.append(
                _out(rec, unit=unit, model_status=loaded.status)
            )

        session.add_all(new_records)
        session.commit()
        log.info(
            "batch predictions saved",
            extra={
                "dataset_name": req.dataset_name,
                "total": len(req.samples),
                "processed": len(out_predictions),
                "failures": fail_count,
            },
        )

    summary = BatchPredictionSummary(
        total_samples=len(req.samples),
        processed_samples=len(out_predictions),
        pass_count=pass_count,
        fail_count=fail_count,
        high_risk_count=high_risk_count,
        unscorable_count=len(unscorable),
        model_version=req.model_version,
        threshold=threshold,
        dataset_name=req.dataset_name,
        analysis_date=datetime.now(UTC),
    )

    return BatchPredictionOut(
        summary=summary,
        predictions=out_predictions,
        unscorable=unscorable,
    )


@router.get("/predictions/batches", response_model=list[BatchRunListItem])
def list_batch_runs(session: Session = Depends(get_session)):
    """List historical analysis batches aggregated by dataset name and model version."""
    stmt = (
        select(
            Prediction.dataset_name,
            func.max(Prediction.created_at).label("created_at"),
            Prediction.model_version,
            func.count(Prediction.id).label("sample_count"),
            func.sum(case((Prediction.predicted_class == "fail", 1), else_=0)).label("fail_count"),
            func.sum(case((Prediction.predicted_class == "pass", 1), else_=0)).label("pass_count"),
        )
        .group_by(Prediction.dataset_name, Prediction.model_version)
        .order_by(func.max(Prediction.created_at).desc())
    )
    rows = session.execute(stmt).all()
    out = []
    for r in rows:
        # compute high risk count for batch
        high_risk_stmt = (
            select(Prediction.probability, Prediction.threshold)
            .where(Prediction.dataset_name == r.dataset_name)
            .where(Prediction.model_version == r.model_version)
        )
        hr_count = 0
        for p_score, thr in session.execute(high_risk_stmt):
            if risk_category(p_score, thr) in ("elevated", "high", "critical"):
                hr_count += 1

        out.append(
            BatchRunListItem(
                dataset_name=r.dataset_name,
                created_at=r.created_at,
                model_version=r.model_version,
                sample_count=int(r.sample_count or 0),
                fail_count=int(r.fail_count or 0),
                pass_count=int(r.pass_count or 0),
                high_risk_count=hr_count,
            )
        )
    return out


@router.get("/predictions/batch-by-dataset", response_model=BatchPredictionOut)
def get_batch_by_dataset(
    dataset_name: str = Query(...),
    model_version: str | None = None,
    reg: ModelRegistry = Depends(get_registry),
    session: Session = Depends(get_session),
):
    """Retrieve full batch prediction results for a previously analyzed dataset."""
    stmt = select(Prediction).where(Prediction.dataset_name == dataset_name)
    if model_version:
        stmt = stmt.where(Prediction.model_version == model_version)
    stmt = stmt.order_by(Prediction.created_at.desc(), Prediction.sample_id)
    records = session.scalars(stmt).all()
    if not records:
        raise HTTPException(404, f"No predictions found for dataset '{dataset_name}'.")

    active_version = records[0].model_version
    threshold = records[0].threshold
    unit = None
    try:
        unit = reg.manifest(active_version).get("explanationUnit")
    except Exception:
        pass
    model_status = _resolve_status(reg, session, active_version)

    pass_count = 0
    fail_count = 0
    high_risk_count = 0
    preds: list[PredictionOut] = []

    for r in records:
        pred_out = _out(r, unit, model_status=model_status)
        if pred_out.predicted_class == "fail":
            fail_count += 1
        else:
            pass_count += 1
        if pred_out.risk_level in ("elevated", "high", "critical"):
            high_risk_count += 1
        preds.append(pred_out)

    summary = BatchPredictionSummary(
        total_samples=len(preds),
        processed_samples=len(preds),
        pass_count=pass_count,
        fail_count=fail_count,
        high_risk_count=high_risk_count,
        unscorable_count=0,
        model_version=active_version,
        threshold=threshold,
        dataset_name=dataset_name,
        analysis_date=records[0].created_at,
    )

    return BatchPredictionOut(
        summary=summary,
        predictions=preds,
        unscorable=[],
    )

@router.post("/predictions/batch/compare", response_model=CompareModelsOut)
def compare_all_models(
    req: CompareModelsRequest,
    reg: ModelRegistry = Depends(get_registry),
):
    """Compare all verified production and experimental models on the same uploaded samples."""

    started = time.perf_counter()
    results = []
    predictions_by_sample = {}

    versions = reg.all_versions()
    if not versions:
        raise HTTPException(503, "No verified models are registered.")

    for version in versions:
        model_started = time.perf_counter()

        try:
            loaded = reg.load(version)
            manifest = loaded.manifest
            threshold = float(manifest["threshold"])

            samples_raw = [
                {"sample_id": s.sample_id, "features": s.features}
                for s in req.samples
            ]

            values, indices, missing, _, unscorable_raw = (
                predictor.vectorize_batch(manifest, samples_raw)
            )

            probs = (
                loaded.model.predict_proba(values)[:, 1]
                if len(values) else []
            )

            model_predictions = []
            pass_count = 0
            fail_count = 0

            for i, original_index in enumerate(indices):
                sample = req.samples[original_index]
                probability = float(probs[i])
                predicted_class = (
                    "fail" if probability >= threshold else "pass"
                )

                if predicted_class == "fail":
                    fail_count += 1
                else:
                    pass_count += 1

                predictions_by_sample.setdefault(
                    sample.sample_id, {}
                )[version] = predicted_class

                model_predictions.append(
                    ComparedSamplePrediction(
                        sample_id=sample.sample_id,
                        predicted_class=predicted_class,
                        probability=probability,
                        threshold=threshold,
                        risk_level=risk_category(probability, threshold),
                        missing_count=missing[i],
                    )
                )

            unscorable = [
                UnscorableSample(
                    sample_id=u["sampleId"],
                    index=u["index"],
                    reason=u["reason"],
                )
                for u in unscorable_raw
            ]

            results.append(
                ComparedModelResult(
                    model_version=version,
                    family=manifest["family"],
                    label=manifest["label"],
                    status=reg.status(manifest),
                    threshold=threshold,
                    total_samples=len(req.samples),
                    processed_samples=len(indices),
                    pass_count=pass_count,
                    fail_count=fail_count,
                    unscorable_count=len(unscorable),
                    processing_time_ms=(
                        time.perf_counter() - model_started
                    ) * 1000,
                    predictions=model_predictions,
                    unscorable=unscorable,
                )
            )

        except Exception as exc:
            log.exception(
                "model comparison failed",
                extra={"model_version": version},
            )
            raise HTTPException(
                503,
                f"Comparison failed for model {version}: {exc}",
            ) from exc

    agreement_rows = []
    agreement_count = 0
    disagreement_count = 0

    for sample in req.samples:
        sample_predictions = predictions_by_sample.get(
            sample.sample_id, {}
        )

        # Require at least 2 models with valid predictions to compute agreement.
        if len(sample_predictions) < 2:
            continue

        labels = list(sample_predictions.values())
        agrees = len(set(labels)) == 1

        if agrees:
            agreement_count += 1
        else:
            disagreement_count += 1

        agreement_rows.append(
            ComparedSampleAgreement(
                sample_id=sample.sample_id,
                predictions=sample_predictions,
                agreement=agrees,
            )
        )

    agreement_percent = (
        agreement_count / len(agreement_rows) * 100
        if agreement_rows else 0.0
    )

    return CompareModelsOut(
        dataset_name=req.dataset_name,
        total_samples=len(req.samples),
        models_compared=len(results),
        agreement_percent=agreement_percent,
        agreement_count=agreement_count,
        disagreement_count=disagreement_count,
        samples=agreement_rows,
        models=results,
        total_processing_time_ms=(
            time.perf_counter() - started
        ) * 1000,
    )
@router.get("/predictions/{prediction_id}", response_model=PredictionOut)
def get_prediction(prediction_id: str, reg: ModelRegistry = Depends(get_registry), session: Session = Depends(get_session)):
    rec = None if "\x00" in prediction_id else session.get(Prediction, prediction_id[:64])
    if rec is None:
        raise HTTPException(404, "Prediction not found.")
    unit = None
    try:
        unit = reg.manifest(rec.model_version).get("explanationUnit")
    except Exception:  # noqa: BLE001  (model files may have been removed; the saved record is still valid)
        pass
    return _out(rec, unit, model_status=_resolve_status(reg, session, rec.model_version))
