"""Pydantic request/response models. JSON uses camelCase to match the web client's types."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

MAX_FEATURES = 5000


class Camel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, from_attributes=True)


class Health(Camel):
    status: Literal["ok"]
    service: str
    version: str
    database: Literal["connected", "unconfigured", "unreachable"]
    models: int
    active_model: str | None


class Metrics(Camel):
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    pr_auc: float | None = None
    roc_auc: float | None = None
    balanced_accuracy: float | None = None


class ModelOut(Camel):
    version: str
    family: str
    label: str
    selected_final: bool
    status: Literal["candidate", "validated", "active", "experimental"]
    config: dict[str, Any]
    trained_at: str | None
    evaluated_at: str | None
    evaluation_dataset_id: str | None
    features: list[str]
    selected_features: list[str] | None = None
    preprocessing: list[str]
    threshold: float
    probability_calibrated: bool | None
    explanation_supported: bool
    max_missing_fraction: float | None
    metrics: Metrics | None
    validation_gate: dict | None = None
    threshold_policy: dict | None = None
    holdout_accessed: bool | None = None


class EvaluationOut(Camel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="allow")
    model_version: str
    dataset_id: str
    split_strategy: str
    evaluated_at: str
    sample_count: int
    failure_count: int
    threshold: float
    metrics: Metrics
    confusion: dict[str, int] | None = None
    pr_curve: dict[str, list[float]] | None = None
    roc_curve: dict[str, list[float]] | None = None
    thresholds: list[dict] | None = None


class PredictionRequest(Camel):
    model_version: str = Field(min_length=3, max_length=64, pattern=r"^[a-z0-9][a-z0-9._-]{2,63}$")
    sample_id: str = Field(min_length=1, max_length=64)
    dataset_name: str = Field(min_length=1, max_length=255)
    features: dict[str, float | None]
    ground_truth: Literal["fail", "pass"] | None = None

    @field_validator("features")
    @classmethod
    def _bounded(cls, v: dict) -> dict:
        if not v:
            raise ValueError("features must not be empty")
        if len(v) > MAX_FEATURES:
            raise ValueError(f"features may contain at most {MAX_FEATURES} entries")
        for k, x in v.items():
            if x is not None and (x != x or x in (float("inf"), float("-inf"))):
                raise ValueError(f"feature '{k}' must be a finite number or null")
        return v

    @field_validator("sample_id", "dataset_name", "model_version")
    @classmethod
    def _no_nul(cls, v: str) -> str:
        if "\x00" in v:
            raise ValueError("must not contain NUL characters")
        return v

    @field_validator("dataset_name")
    @classmethod
    def _basename(cls, v: str) -> str:
        return v.replace("\\", "/").split("/")[-1].strip() or "unnamed"


class Contribution(Camel):
    feature: str
    value: float | None
    contribution: float


class PredictionOut(Camel):
    id: str
    created_at: datetime
    model_version: str
    model_status: Literal["candidate", "validated", "active", "experimental"] | None = None
    sample_id: str
    dataset_name: str
    predicted_class: Literal["fail", "pass"]
    probability: float | None
    probability_calibrated: bool | None
    threshold: float
    risk_level: str | None = None
    contributions: list[Contribution] | None
    ground_truth: Literal["fail", "pass"] | None
    evaluation_run_id: str | None = None
    explanation_unit: str | None = None
    explanation_note: str | None = None
    missing_count: int | None = None


class BatchSampleItem(Camel):
    sample_id: str = Field(min_length=1, max_length=64)
    features: dict[str, float | None]
    ground_truth: Literal["fail", "pass"] | None = None


class BatchPredictionRequest(Camel):
    model_version: str = Field(min_length=3, max_length=64)
    dataset_name: str = Field(min_length=1, max_length=255)
    dataset_id: str | None = None
    samples: list[BatchSampleItem] = Field(min_length=1, max_length=10000)


class BatchPredictionSummary(Camel):
    total_samples: int
    processed_samples: int
    pass_count: int
    fail_count: int
    high_risk_count: int
    unscorable_count: int
    model_version: str
    threshold: float
    dataset_name: str
    analysis_date: datetime


class UnscorableSample(Camel):
    sample_id: str
    index: int
    reason: str


class BatchPredictionOut(Camel):
    summary: BatchPredictionSummary
    predictions: list[PredictionOut]
    unscorable: list[UnscorableSample]


class BatchRunListItem(Camel):
    dataset_name: str
    created_at: datetime
    model_version: str
    sample_count: int
    fail_count: int
    pass_count: int
    high_risk_count: int


class PredictionPage(Camel):
    items: list[PredictionOut]
    total: int
    page: int
    page_size: int


class DatasetValidation(Camel):
    id: str | None
    valid: bool
    file_name: str
    size_bytes: int
    rows: int
    columns: int
    delimiter: str
    sensor_columns: int
    metadata_columns: list[str]
    missing_cells: int
    label_column: str | None
    label_fail: int | None
    label_pass: int | None
    model_version: str | None
    matched_features: int | None
    missing_features: list[str]
    missing_feature_count: int
    extra_columns: int
    eligible_rows: int | None
    issues: list[dict]
    stored: bool


class OverviewOut(Camel):
    processed_samples: int | None
    predicted_failures: int | None
    selected_model_version: str | None
    last_evaluation_at: str | None
    dataset_quality: dict | None
    risk_distribution: dict[str, int] | None
    recent_predictions: list[PredictionOut]
    evaluation: dict | None


class Problem(BaseModel):
    detail: str
    errors: list[dict] | None = None
    request_id: str | None = None


class CompareModelsRequest(Camel):
    dataset_name: str = Field(min_length=1, max_length=255)
    samples: list[BatchSampleItem] = Field(min_length=1, max_length=10000)

    @field_validator("samples")
    @classmethod
    def validate_unique_sample_ids(cls, samples):
        ids = [sample.sample_id for sample in samples]
        if len(ids) != len(set(ids)):
            raise ValueError("Sample IDs must be unique.")
        return samples


class ComparedSamplePrediction(Camel):
    sample_id: str
    predicted_class: Literal["fail", "pass"]
    probability: float
    threshold: float
    risk_level: str
    missing_count: int


class ComparedModelResult(Camel):
    model_version: str
    family: str
    label: str
    status: Literal["candidate", "validated", "active", "experimental"]
    threshold: float
    total_samples: int
    processed_samples: int
    pass_count: int
    fail_count: int
    unscorable_count: int
    processing_time_ms: float
    predictions: list[ComparedSamplePrediction]
    unscorable: list[UnscorableSample]


class ComparedSampleAgreement(Camel):
    sample_id: str
    predictions: dict[str, Literal["fail", "pass"]]
    agreement: bool


class CompareModelsOut(Camel):
    dataset_name: str
    total_samples: int
    models_compared: int
    agreement_percent: float
    agreement_count: int
    disagreement_count: int
    samples: list[ComparedSampleAgreement]
    models: list[ComparedModelResult]
    total_processing_time_ms: float


class RecommendDatasetRequest(Camel):
    dataset_name: str = Field(min_length=1, max_length=255)
    samples: list[BatchSampleItem] = Field(min_length=1, max_length=10000)


class DatasetCompatibilitySummary(Camel):
    dataset_name: str
    sample_count: int
    detected_feature_count: int
    matched_reference_features: int
    positional_mapping_used: bool
    overall_missing_fraction: float
    max_sample_missing_fraction: float
    constant_feature_count: int
    all_null_feature_count: int
    high_missing_sample_count: int


class CriterionBreakdown(Camel):
    criterion: str
    weight: float
    raw_score: float
    weighted_score: float
    detail: str


class EvaluatedModelCandidate(Camel):
    version: str
    label: str
    family: str
    status: Literal["candidate", "validated", "active", "experimental"]
    compatible: bool
    exclusion_reason: str | None = None
    verified_artifact: bool
    rank: int
    overall_score: float
    historical_performance_score: float
    compatibility_score: float
    stability_score: float
    reliability_score: float
    threshold: float
    preprocessing: list[str]
    selected_feature_count: int
    input_feature_count: int
    matched_features: int
    missing_features: int
    eligible_samples: int
    unscorable_samples: int
    cv_source: str
    metrics: dict[str, Any]
    criteria_breakdown: list[CriterionBreakdown]
    strengths: list[str]
    tradeoffs: list[str]
    limitations: list[str]


class AutoRecommendOut(Camel):
    dataset_profile: DatasetCompatibilitySummary
    holdout_accessed: bool
    evaluation_basis: str
    confidence: Literal["clear", "close_tradeoff", "insufficient_evidence"]
    recommended: EvaluatedModelCandidate | None
    best_historical_performance: str | None
    best_dataset_compatibility: str | None
    summary_rationale: str
    weights: dict[str, float]
    models: list[EvaluatedModelCandidate]
    notice: str
