"""Shared fixtures.

TEST FIXTURE ONLY: `synthetic_data` is a small generated table used to exercise code paths quickly. It is NOT SECOM,
is never used for reported results, and is never presented to users."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from yieldguard_ml.config import ExperimentConfig
from yieldguard_ml.data import SecomData
from yieldguard_ml.pipelines import candidate_grid
from yieldguard_ml.train import run_training

REAL_DATA = Path(__file__).resolve().parent.parent / "data" / "raw" / "secom.data"
TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql+psycopg://yieldguard:yieldguard_dev_only@127.0.0.1:5432/yieldguard_test")


def make_synthetic(n: int = 360, p: int = 14, seed: int = 0) -> SecomData:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.12).astype(np.int64)
    X = rng.normal(size=(n, p))
    X[:, 0] += 1.6 * y            # two informative features
    X[:, 1] -= 1.2 * y
    X[:, 2] = 5.0                  # constant column
    X[rng.random((n, p)) < 0.05] = np.nan
    names = [f"feature_{i + 1:03d}" for i in range(p)]
    ts = pd.Series(pd.date_range("2008-07-19", periods=n, freq="h"))
    return SecomData(X=pd.DataFrame(X, columns=names), y=y, timestamps=ts, fingerprint="synthetic-test-fixture")


SMALL_CFG = ExperimentConfig(seed=7, cv_splits=3, cv_repeats=1, bootstrap_resamples=60)


@pytest.fixture(scope="session")
def synthetic_data() -> SecomData:
    return make_synthetic()


@pytest.fixture(scope="session")
def trained_root(tmp_path_factory, synthetic_data) -> Path:
    """Artifact directory produced by a real run of the training code on the synthetic fixture."""
    root = tmp_path_factory.mktemp("artifacts")
    run_training(synthetic_data, SMALL_CFG, candidate_grid(small=True), root=root, log=lambda s: None, dataset_label="synthetic-test-fixture")
    return root


@pytest.fixture(scope="session")
def selected_version(trained_root) -> str:
    from yieldguard_ml.artifacts import list_versions, read_manifest
    return next(v for v in list_versions(trained_root) if read_manifest(v, trained_root)["selectedFinal"])


@pytest.fixture(scope="session")
def pg_url():
    from sqlalchemy import create_engine, text
    try:
        with create_engine(TEST_DB).connect() as c:
            c.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        pytest.skip("PostgreSQL test database is not reachable")
    return TEST_DB
