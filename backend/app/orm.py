"""PostgreSQL schema. Migrations in /migrations are authoritative; keep both in step (checked by `alembic check`)."""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

Json = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class DatasetRecord(Base):
    """Metadata about a validated upload. The file itself is never stored."""
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    row_count: Mapped[int] = mapped_column(Integer)
    column_count: Mapped[int] = mapped_column(Integer)
    sensor_columns: Mapped[int] = mapped_column(Integer)
    missing_cells: Mapped[int] = mapped_column(BigInteger)
    label_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    label_fail: Mapped[int | None] = mapped_column(Integer, nullable=True)
    label_pass: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    matched_features: Mapped[int | None] = mapped_column(Integer, nullable=True)
    valid: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    family: Mapped[str] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(16))
    selected_final: Mapped[bool] = mapped_column(Boolean)
    threshold: Mapped[float] = mapped_column(Float)
    probability_calibrated: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    explanation_supported: Mapped[bool] = mapped_column(Boolean)
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    run_id: Mapped[str] = mapped_column(String(32))
    manifest: Mapped[dict] = mapped_column(Json)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    synced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version", ondelete="CASCADE"), index=True)
    dataset_id: Mapped[str] = mapped_column(String(128))
    split_strategy: Mapped[str] = mapped_column(Text)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    report_sha256: Mapped[str] = mapped_column(String(64), unique=True)
    metrics: Mapped[dict] = mapped_column(Json)
    report: Mapped[dict] = mapped_column(Json)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.version"), index=True)
    evaluation_run_id: Mapped[str | None] = mapped_column(ForeignKey("evaluation_runs.id"), nullable=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id"), nullable=True)
    sample_id: Mapped[str] = mapped_column(String(64))
    dataset_name: Mapped[str] = mapped_column(String(255))
    input_sha256: Mapped[str] = mapped_column(String(64))
    missing_count: Mapped[int] = mapped_column(Integer)
    predicted_class: Mapped[str] = mapped_column(String(4))
    probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    probability_calibrated: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    threshold: Mapped[float] = mapped_column(Float)
    contributions: Mapped[list | None] = mapped_column(Json, nullable=True)
    ground_truth: Mapped[str | None] = mapped_column(String(4), nullable=True)
    __table_args__ = (Index("ix_predictions_created_at", "created_at"),)
