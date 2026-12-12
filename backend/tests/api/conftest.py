from __future__ import annotations

import shutil

import pytest
from alembic import command
from alembic.config import Config
from app import db
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from yieldguard_ml import artifacts as art

FEATURES_OK = None


@pytest.fixture(scope="session")
def api_root(tmp_path_factory, trained_root, selected_version):
    """A private copy of the trained fixture artifacts with the selected model promoted to active."""
    root = tmp_path_factory.mktemp("api_artifacts")
    shutil.rmtree(root)
    shutil.copytree(trained_root, root)
    art.promote(selected_version, root, force=True, actor="test")
    return root


@pytest.fixture(scope="session")
def migrated_db(pg_url, monkeypatch_session=None):
    import os
    os.environ["DATABASE_URL"] = pg_url
    cfg = Config("alembic.ini")
    with create_engine(pg_url).begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    command.upgrade(cfg, "head")
    yield pg_url
    command.downgrade(cfg, "base")


def make_settings(root, url, **kw) -> Settings:
    return Settings(YG_ARTIFACT_DIR=str(root), DATABASE_URL=url, CORS_ORIGINS="http://localhost:5173", LOG_JSON=False, LOG_LEVEL="WARNING", **kw)


@pytest.fixture(scope="session")
def client(api_root, migrated_db):
    with TestClient(create_app(make_settings(api_root, migrated_db))) as c:
        yield c


@pytest.fixture(autouse=True)
def clean_rows(request):
    yield
    if "client" in request.fixturenames:
        with db.get_engine().begin() as c:
            c.execute(text("TRUNCATE predictions, datasets RESTART IDENTITY CASCADE"))


@pytest.fixture(scope="session")
def manifest(api_root, selected_version):
    return art.read_manifest(selected_version, api_root)


@pytest.fixture
def sample(manifest):
    return {f: float(i % 5) - 2.0 for i, f in enumerate(manifest["features"])}


@pytest.fixture
def payload(manifest, sample):
    return {"modelVersion": manifest["version"], "sampleId": "42", "datasetName": "unit-test.csv", "features": sample}
