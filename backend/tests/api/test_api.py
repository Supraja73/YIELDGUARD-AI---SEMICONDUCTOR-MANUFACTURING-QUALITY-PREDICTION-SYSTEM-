from __future__ import annotations

import io

import pytest
from app import db
from app.main import create_app
from app.services.risk import risk_category
from fastapi.testclient import TestClient
from sqlalchemy import text
from yieldguard_ml import artifacts as art

from tests.api.conftest import make_settings

pytestmark = pytest.mark.postgres


# ---- health, models, metrics ------------------------------------------------------------------------------------
def test_health_reports_real_dependencies(client, manifest):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["database"] == "connected" and h["models"] == 4 and h["activeModel"] == manifest["version"]
    assert client.get("/api/health/ready").status_code == 200


def test_models_list_matches_the_saved_artifacts(client, api_root):
    models = client.get("/api/models").json()
    assert len(models) == 4 and sum(m["status"] == "active" for m in models) == 1
    for m in models:
        mf = art.read_manifest(m["version"], api_root)
        ev = art.read_json(art.model_dir(m["version"], api_root) / "evaluation.json")
        assert m["features"] == mf["features"] and m["threshold"] == mf["threshold"] and m["metrics"] == ev["metrics"]
        assert {"selectedFinal", "probabilityCalibrated", "explanationSupported", "maxMissingFraction", "evaluationDatasetId"} <= set(m)


def test_metrics_and_evaluation_endpoints_return_the_saved_report(client, manifest, api_root):
    saved = art.read_json(art.model_dir(manifest["version"], api_root) / "evaluation.json")
    got = client.get(f"/api/models/{manifest['version']}/evaluation").json()
    assert got["metrics"] == saved["metrics"] and got["confusion"] == saved["confusion"] and got["thresholds"] == saved["thresholds"]
    assert got["confidenceIntervals95"] == saved["confidenceIntervals95"] and got["sampleCount"] == saved["sampleCount"]
    m = client.get("/api/metrics", params={"version": manifest["version"]}).json()
    assert m["models"][0]["metrics"] == saved["metrics"] and m["models"][0]["reportSha256"] == manifest["evaluationSha256"]
    assert len(client.get("/api/metrics").json()["models"]) == 4


def test_unknown_model_is_404(client):
    assert client.get("/api/models/nope-xyz").status_code == 404
    assert client.get("/api/models/nope-xyz/evaluation").status_code == 404
    assert client.get("/api/models/..%2Fetc/evaluation").status_code in (404, 422)


# ---- predictions ------------------------------------------------------------------------------------------------
def test_prediction_response_schema_and_threshold_rule(client, payload, manifest):
    r = client.post("/api/predictions", json=payload)
    assert r.status_code == 201, r.text
    p = r.json()
    assert set(p) >= {"id", "createdAt", "modelVersion", "sampleId", "datasetName", "predictedClass", "probability", "probabilityCalibrated", "threshold", "contributions", "groundTruth"}
    assert p["modelVersion"] == manifest["version"] and p["threshold"] == manifest["threshold"] and 0 <= p["probability"] <= 1
    assert p["predictedClass"] == ("fail" if p["probability"] >= manifest["threshold"] else "pass")
    assert p["probabilityCalibrated"] == manifest["probabilityCalibrated"] and p["groundTruth"] is None
    if manifest["explanationSupported"]:
        assert 0 < len(p["contributions"]) <= manifest["explanationTopK"] and {"feature", "value", "contribution"} == set(p["contributions"][0])
        assert p["explanationNote"] and "not causes" in p["explanationNote"]


def test_predict_alias_and_ground_truth_only_when_supplied(client, payload):
    a = client.post("/api/predict", json={**payload, "groundTruth": "fail"}).json()
    b = client.post("/api/predictions", json=payload).json()
    assert a["groundTruth"] == "fail" and b["groundTruth"] is None


def test_scoring_is_deterministic_and_order_independent(client, payload):
    a = client.post("/api/predictions", json=payload).json()["probability"]
    shuffled = {**payload, "features": dict(reversed(list(payload["features"].items())))}
    assert client.post("/api/predictions", json=shuffled).json()["probability"] == a


def test_prediction_is_persisted_and_traceable(client, payload, manifest):
    p = client.post("/api/predictions", json=payload).json()
    row = client.get(f"/api/predictions/{p['id']}").json()
    assert row["id"] == p["id"] and row["probability"] == p["probability"] and row["contributions"] == p["contributions"]
    with db.get_engine().connect() as c:
        rec = c.execute(text("SELECT model_version, evaluation_run_id, input_sha256, missing_count, contributions FROM predictions WHERE id=:i"), {"i": p["id"]}).one()
        run = c.execute(text("SELECT report_sha256, model_version FROM evaluation_runs WHERE id=:i"), {"i": rec.evaluation_run_id}).one()
    assert rec.model_version == manifest["version"] and len(rec.input_sha256) == 64 and run.report_sha256 == manifest["evaluationSha256"] and run.model_version == manifest["version"]
    with db.get_engine().connect() as c:   # raw sensor values are not stored
        cols = [r[0] for r in c.execute(text("SELECT column_name FROM information_schema.columns WHERE table_name='predictions'"))]
    assert not {"features", "values", "payload", "raw"} & set(cols)


def test_history_filters_pagination_and_detail(client, payload):
    ids = [client.post("/api/predictions", json={**payload, "sampleId": f"s{i}"}).json()["id"] for i in range(5)]
    page = client.get("/api/predictions", params={"page": 1, "pageSize": 2}).json()
    assert page["total"] == 5 and len(page["items"]) == 2 and page["pageSize"] == 2
    assert client.get("/api/predictions", params={"page": 3, "pageSize": 2}).json()["items"].__len__() == 1
    assert client.get("/api/predictions", params={"q": "s3"}).json()["total"] == 1
    assert client.get("/api/predictions", params={"outcome": "fail"}).json()["total"] + client.get("/api/predictions", params={"outcome": "pass"}).json()["total"] == 5
    assert client.get("/api/predictions", params={"from": "2999-01-01"}).json()["total"] == 0
    assert client.get("/api/predictions", params={"to": "2000-01-01"}).json()["total"] == 0
    assert client.get("/api/predictions", params={"model": "other-model"}).json()["total"] == 0
    assert client.get("/api/predictions/" + ids[0]).status_code == 200
    assert client.get("/api/predictions/does-not-exist").status_code == 404


@pytest.mark.parametrize("params", [{"outcome": "maybe"}, {"from": "01/02/2024"}, {"page": 0}, {"pageSize": 1000}, {"from": "2024-13-45"}])
def test_history_rejects_bad_query_parameters(client, params):
    assert client.get("/api/predictions", params=params).status_code == 422


def test_overview_counts_are_derived_from_saved_predictions(client, payload, manifest):
    for i in range(3):
        client.post("/api/predictions", json={**payload, "sampleId": str(i)})
    o = client.get("/api/overview").json()
    assert o["processedSamples"] == 3 and o["selectedModelVersion"] == manifest["version"] and len(o["recentPredictions"]) == 3
    assert sum(o["riskDistribution"].values()) == 3 and o["evaluation"]["modelVersion"] == manifest["version"]
    assert o["datasetQuality"]["datasetId"] == "synthetic-test-fixture"
    assert o["predictedFailures"] == sum(1 for p in o["recentPredictions"] if p["predictedClass"] == "fail")


# ---- validation errors -------------------------------------------------------------------------------------------
def test_missing_required_feature_is_422_with_a_readable_message(client, payload):
    del payload["features"]["feature_005"]
    r = client.post("/api/predictions", json=payload)
    assert r.status_code == 422 and "required feature" in r.json()["detail"] and "feature_005" in r.json()["detail"]


def test_unexpected_feature_and_excess_missing_are_422(client, payload, manifest):
    assert client.post("/api/predictions", json={**payload, "features": {**payload["features"], "feature_777": 1.0}}).status_code == 422
    nulls = {f: None for f in manifest["features"]}
    r = client.post("/api/predictions", json={**payload, "features": nulls})
    assert r.status_code == 422 and "at most" in r.json()["detail"]


@pytest.mark.parametrize("patch", [{"modelVersion": "../../x"}, {"sampleId": ""}, {"features": {}}, {"features": "x"}, {"groundTruth": "maybe"}])
def test_malformed_requests_are_422(client, payload, patch):
    assert client.post("/api/predictions", json={**payload, **patch}).status_code == 422


def test_non_numeric_feature_value_is_422(client, payload):
    payload["features"]["feature_002"] = "abc"
    assert client.post("/api/predictions", json=payload).status_code == 422


def test_unknown_model_version_in_predict_is_404(client, payload):
    assert client.post("/api/predictions", json={**payload, "modelVersion": "secom-none-00000000"}).status_code == 404


def test_errors_never_leak_internals(client, payload, monkeypatch):
    import app.services.predictor as pred
    monkeypatch.setattr(pred, "score", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom at /home/claude/secret.py password=hunter2")))
    with TestClient(client.app, raise_server_exceptions=False) as c:
        r = c.post("/api/predictions", json=payload)
    assert r.status_code == 500 and r.json()["detail"] == "Internal server error."
    body = r.text
    assert "hunter2" not in body and "/home" not in body and "Traceback" not in body and r.json()["requestId"]


# ---- dataset validation ------------------------------------------------------------------------------------------
def csv_bytes(manifest, rows=5, drop=None, label=True):
    feats = [f for f in manifest["features"] if f != drop]
    head = ["Time", *feats, *(["label"] if label else [])]
    lines = [",".join(head)] + [",".join([f"2008-07-19 11:{i:02d}:00", *[str((j + i) % 7) for j in range(len(feats))], *([("1" if i == 0 else "-1")] if label else [])]) for i in range(rows)]
    return "\n".join(lines).encode()


def post_csv(client, data, name="s.csv", version=None):
    return client.post("/api/datasets/validate", files={"file": (name, io.BytesIO(data), "text/csv")}, data={"modelVersion": version} if version else {})


def test_valid_csv_matches_the_model_schema(client, manifest):
    r = post_csv(client, csv_bytes(manifest), version=manifest["version"])
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["valid"] and v["matchedFeatures"] == len(manifest["features"]) and v["missingFeatureCount"] == 0 and v["eligibleRows"] == 5
    assert v["rows"] == 5 and v["labelColumn"] == "label" and v["labelFail"] == 1 and v["labelPass"] == 4 and v["stored"] and v["id"]
    with db.get_engine().connect() as c:
        row = c.execute(text("SELECT row_count, label_fail, valid, sha256 FROM datasets WHERE id=:i"), {"i": v["id"]}).one()
    assert row.row_count == 5 and row.label_fail == 1 and row.valid and len(row.sha256) == 64


def test_csv_with_a_missing_column_is_reported_invalid(client, manifest):
    v = post_csv(client, csv_bytes(manifest, drop="feature_003"), version=manifest["version"]).json()
    assert not v["valid"] and v["missingFeatureCount"] == 1 and v["missingFeatures"] == ["feature_003"]
    assert any(i["code"] == "missing_features" for i in v["issues"])


@pytest.mark.parametrize("data,name,status", [(b"", "a.csv", 400), (b"a,b\n1,2\n", "a.txt", 400), (b"\xff\xfe\x00bad", "a.csv", 400), (b"a,b\n", "a.csv", 400)])
def test_unreadable_uploads_are_400(client, data, name, status):
    assert post_csv(client, data, name).status_code == status


def test_one_giant_field_is_a_400_not_a_500(client):
    r = post_csv(client, b"a,b\n" + b"1" * 300_000 + b",2\n")
    assert r.status_code == 400 and "well-formed CSV" in r.json()["detail"]


def test_unterminated_quote_is_handled(client):
    r = post_csv(client, b'a,b\n"1,2\n3,4\n')
    assert r.status_code in (200, 400)           # never a 500


def test_ragged_rows_are_reported_not_crashed(client):
    v = post_csv(client, b"a,b,c\n1,2,3\n4,5\n").json()
    assert not v["valid"] and v["issues"][0]["code"] == "ragged_rows"


def test_oversize_upload_is_413(api_root, migrated_db):
    s = make_settings(api_root, migrated_db, MAX_UPLOAD_BYTES=2048)
    with TestClient(create_app(s)) as c:
        r = c.post("/api/datasets/validate", files={"file": ("big.csv", io.BytesIO(b"a,b\n" + b"1,2\n" * 2000), "text/csv")})
    assert r.status_code == 413 and "limit" in r.json()["detail"]


# ---- sensors ----------------------------------------------------------------------------------------------------
def test_sensor_summary_and_reference(client, manifest):
    s = client.get("/api/sensors/summary").json()
    assert s["modelVersion"] == manifest["version"] and len(s["sensors"]) == len(manifest["features"])
    const = next(x for x in s["sensors"] if x["name"] == "feature_003")
    assert const["constant"] is True
    ref = client.get("/api/sensors/feature_001/reference").json()
    assert ref["sensor"] == "feature_001" and len(ref["edges"]) == len(ref["counts"]) + 1 and ref["n"] == sum(ref["counts"])
    assert client.get("/api/sensors/not_a_feature/reference").status_code == 404


# ---- infrastructure: CORS, database outage, tampering ---------------------------------------------------------------
def test_cors_allows_the_configured_origin_only(client):
    ok = client.options("/api/models", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    bad = client.options("/api/models", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers


def test_database_down_is_503_and_health_says_unreachable(api_root):
    with TestClient(create_app(make_settings(api_root, "postgresql+psycopg://yieldguard:x@127.0.0.1:1/none"))) as c:
        assert c.get("/api/health").json()["database"] == "unreachable"
        assert c.get("/api/predictions").status_code == 503
        assert c.get("/api/health/ready").status_code == 503
        assert c.get("/api/models").status_code == 200       # model metadata does not need the database


def test_no_database_configured_is_reported_and_blocks_persistence(api_root, payload):
    with TestClient(create_app(make_settings(api_root, None))) as c:
        assert c.get("/api/health").json()["database"] == "unconfigured"
        assert c.post("/api/predictions", json=payload).status_code == 503
        assert c.post("/api/datasets/validate", files={"file": ("a.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")}).json()["stored"] is False


def test_tampered_model_artifact_is_refused_with_503(tmp_path, api_root, migrated_db, payload, manifest):
    import shutil
    root = tmp_path / "tampered"
    shutil.copytree(api_root, root)
    f = art.model_dir(manifest["version"], root) / "model.skops"
    f.write_bytes(f.read_bytes() + b"\x00")
    with TestClient(create_app(make_settings(root, migrated_db))) as c:
        r = c.post("/api/predictions", json=payload)
    assert r.status_code == 503 and "safely" in r.json()["detail"] and str(root) not in r.text


def test_empty_registry_serves_empty_list_and_no_active_model(tmp_path, migrated_db):
    with TestClient(create_app(make_settings(tmp_path / "empty", migrated_db))) as c:
        assert c.get("/api/models").json() == [] and c.get("/api/health").json()["activeModel"] is None
        assert c.get("/api/health/ready").status_code == 503


# ---- risk policy parity (same boundaries as the web client) -----------------------------------------------------------
@pytest.mark.parametrize("score,expected", [(0.0, "low"), (0.0499, "low"), (0.05, "elevated"), (0.0999, "elevated"), (0.1, "high"), (0.1499, "high"), (0.15, "critical"), (0.9, "critical")])
def test_risk_category_boundaries(score, expected):
    assert risk_category(score, 0.1) == expected
    assert risk_category(None, 0.1) is None and risk_category(0.5, 0) is None


# ---- NUL bytes must be a client error everywhere text reaches PostgreSQL ------------------------------------------------
def test_nul_bytes_are_422_or_404_never_500(client, payload):
    assert client.get("/api/predictions", params={"q": "a\x00b"}).status_code == 422
    assert client.get("/api/predictions", params={"model": "a\x00b"}).status_code == 422
    assert client.get("/api/predictions/ab%00cd").status_code == 404
    for field in ("sampleId", "datasetName"):
        r = client.post("/api/predictions", json={**payload, field: "x\x00y"})
        assert r.status_code == 422, (field, r.text)
    r = client.post("/api/datasets/validate", files={"file": ("a\x00b.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert r.status_code < 500


def test_database_data_errors_map_to_422(client, monkeypatch):
    from app.routers import predict as pr
    from sqlalchemy.exc import DataError
    def boom(*a, **k):
        raise DataError("stmt", {}, ValueError("bad value"))
    monkeypatch.setattr(pr, "select", boom)
    with TestClient(client.app, raise_server_exceptions=False) as c:
        r = c.get("/api/predictions")
    assert r.status_code == 422 and "cannot be stored" in r.json()["detail"]
