"""Initial schema: datasets, model_versions, evaluation_runs, predictions

Revision ID: 0001
Revises:
"""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("size_bytes", sa.BigInteger, nullable=False),
        sa.Column("row_count", sa.Integer, nullable=False),
        sa.Column("column_count", sa.Integer, nullable=False),
        sa.Column("sensor_columns", sa.Integer, nullable=False),
        sa.Column("missing_cells", sa.BigInteger, nullable=False),
        sa.Column("label_column", sa.String(255)),
        sa.Column("label_fail", sa.Integer),
        sa.Column("label_pass", sa.Integer),
        sa.Column("model_version", sa.String(64)),
        sa.Column("matched_features", sa.Integer),
        sa.Column("valid", sa.Boolean, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_datasets_sha256", "datasets", ["sha256"])
    op.create_table(
        "model_versions",
        sa.Column("version", sa.String(64), primary_key=True),
        sa.Column("family", sa.String(64), nullable=False),
        sa.Column("label", sa.String(255), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("selected_final", sa.Boolean, nullable=False),
        sa.Column("threshold", sa.Float, nullable=False),
        sa.Column("probability_calibrated", sa.Boolean),
        sa.Column("explanation_supported", sa.Boolean, nullable=False),
        sa.Column("artifact_sha256", sa.String(64), nullable=False),
        sa.Column("run_id", sa.String(32), nullable=False),
        sa.Column("manifest", JSON, nullable=False),
        sa.Column("trained_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("synced_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("model_version", sa.String(64), sa.ForeignKey("model_versions.version", ondelete="CASCADE"), nullable=False),
        sa.Column("dataset_id", sa.String(128), nullable=False),
        sa.Column("split_strategy", sa.Text, nullable=False),
        sa.Column("evaluated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("report_sha256", sa.String(64), nullable=False, unique=True),
        sa.Column("metrics", JSON, nullable=False),
        sa.Column("report", JSON, nullable=False),
    )
    op.create_index("ix_evaluation_runs_model_version", "evaluation_runs", ["model_version"])
    op.create_table(
        "predictions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_version", sa.String(64), sa.ForeignKey("model_versions.version"), nullable=False),
        sa.Column("evaluation_run_id", sa.String(36), sa.ForeignKey("evaluation_runs.id")),
        sa.Column("dataset_id", sa.String(36), sa.ForeignKey("datasets.id")),
        sa.Column("sample_id", sa.String(64), nullable=False),
        sa.Column("dataset_name", sa.String(255), nullable=False),
        sa.Column("input_sha256", sa.String(64), nullable=False),
        sa.Column("missing_count", sa.Integer, nullable=False),
        sa.Column("predicted_class", sa.String(4), nullable=False),
        sa.Column("probability", sa.Float),
        sa.Column("probability_calibrated", sa.Boolean),
        sa.Column("threshold", sa.Float, nullable=False),
        sa.Column("contributions", JSON),
        sa.Column("ground_truth", sa.String(4)),
    )
    op.create_index("ix_predictions_model_version", "predictions", ["model_version"])
    op.create_index("ix_predictions_created_at", "predictions", ["created_at"])


def downgrade() -> None:
    op.drop_table("predictions")
    op.drop_table("evaluation_runs")
    op.drop_table("model_versions")
    op.drop_table("datasets")
