import shutil

import numpy as np
import pytest
from app.services.predictor import SampleError, vectorize
from sklearn.linear_model import LogisticRegression
from yieldguard_ml import artifacts as art
from yieldguard_ml.explain import Explainer
from yieldguard_ml.pipelines import candidate_grid
from yieldguard_ml.train import run_training

from tests.conftest import SMALL_CFG, make_synthetic


class Foreign:  # a type outside scikit-learn/numpy: must never be loadable
    def __init__(self):
        self.x = 1


# ---- artifact safety --------------------------------------------------------------------------------------------
def test_roundtrip_and_checksum_verification(tmp_path):
    m = LogisticRegression().fit(np.array([[0.0], [1.0], [2.0], [3.0]]), [0, 0, 1, 1])
    sha = art.save_model(m, tmp_path / "m.skops")
    assert art.load_model(tmp_path / "m.skops", sha).predict([[3.0]])[0] == 1
    with pytest.raises(art.ArtifactError, match="checksum"):
        art.load_model(tmp_path / "m.skops", "0" * 64)


def test_tampered_file_is_refused(tmp_path):
    m = LogisticRegression().fit(np.array([[0.0], [1.0], [2.0], [3.0]]), [0, 0, 1, 1])
    sha = art.save_model(m, tmp_path / "m.skops")
    raw = bytearray((tmp_path / "m.skops").read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    (tmp_path / "m.skops").write_bytes(bytes(raw))
    with pytest.raises(art.ArtifactError):
        art.load_model(tmp_path / "m.skops", sha)


def test_types_outside_the_allowlist_are_refused(tmp_path):
    sha = art.save_model(Foreign(), tmp_path / "f.skops")
    with pytest.raises(art.ArtifactError, match="disallowed types"):
        art.load_model(tmp_path / "f.skops", sha)


@pytest.mark.parametrize("bad", ["../etc", "a/b", "UPPER", "x", "..", "a b" * 3, "-lead"])
def test_version_names_cannot_escape_the_artifact_directory(tmp_path, bad):
    with pytest.raises(art.ArtifactError):
        art.model_dir(bad, tmp_path)


# ---- training run: integrity, separation, reproducibility ---------------------------------------------------------
def test_training_writes_complete_versioned_artifacts(trained_root):
    versions = art.list_versions(trained_root)
    assert len(versions) == 4
    for v in versions:
        d = art.model_dir(v, trained_root)
        m = art.read_manifest(v, trained_root)
        ev = art.read_json(d / "evaluation.json")
        assert m["modelSha256"] == art.sha256_file(d / "model.skops") and m["evaluationSha256"] == art.sha256_file(d / "evaluation.json")
        assert ev["modelVersion"] == v and ev["threshold"] == m["threshold"]
        for k in ("metrics", "confusion", "prCurve", "rocCurve", "thresholds", "accuracy", "confidenceIntervals95", "classCounts", "calibration"):
            assert k in ev
        assert set(ev["metrics"]) == {"precision", "recall", "f1", "prAuc", "rocAuc", "balancedAccuracy"}
        assert sum(ev["confusion"].values()) == ev["sampleCount"]
    assert sum(read["selectedFinal"] for read in (art.read_manifest(v, trained_root) for v in versions)) == 1


def test_holdout_is_disjoint_from_training_and_stratified(trained_root, selected_version):
    run = art.read_json(trained_root / "runs" / art.read_manifest(selected_version, trained_root)["runId"] / "run_report.json")
    tr, te = set(run["split"]["trainIndices"]), set(run["split"]["testIndices"])
    assert not tr & te and len(tr) + len(te) == 360
    counts = run["split"]["counts"]
    assert abs(counts["train"]["fail"] / sum(counts["train"].values()) - counts["test"]["fail"] / sum(counts["test"].values())) < 0.03


def test_threshold_is_selected_on_training_scores_only(trained_root):
    for v in art.list_versions(trained_root):
        pol = art.read_manifest(v, trained_root)["thresholdPolicy"]
        assert pol["selectedOn"] == "out-of-fold training scores" and pol["policy"] == "min_expected_cost"


def test_selection_and_gate_use_cross_validation_not_holdout(trained_root, selected_version):
    run = art.read_json(trained_root / "runs" / art.read_manifest(selected_version, trained_root)["runId"] / "run_report.json")
    assert "one-standard-error" in run["selection"]["rule"] and run["selection"]["chosenFamily"] != "baseline"
    assert "cross-validation" in run["selection"]["rule"].lower() or "average precision" in run["selection"]["rule"]
    assert "mean CV average precision" in run["validationGate"]["reason"]          # the gate cites CV figures only


def test_training_is_reproducible(tmp_path, trained_root, selected_version):
    again = tmp_path / "again"
    run_training(make_synthetic(), SMALL_CFG, candidate_grid(small=True), root=again, log=lambda s: None, dataset_label="synthetic-test-fixture")
    assert art.list_versions(again) == art.list_versions(trained_root)           # same run id => same version names
    for v in art.list_versions(trained_root):
        a, b = art.read_json(art.model_dir(v, trained_root) / "evaluation.json"), art.read_json(art.model_dir(v, again) / "evaluation.json")
        assert a["metrics"] == b["metrics"] and a["threshold"] == b["threshold"] and a["confusion"] == b["confusion"]


# ---- promotion ---------------------------------------------------------------------------------------------------
def test_promotion_requires_validation_unless_forced(tmp_path, trained_root):
    root = tmp_path / "copy"
    shutil.copytree(trained_root, root)
    versions = art.list_versions(root)
    unvalidated = next(v for v in versions if not art.read_manifest(v, root)["validated"])
    with pytest.raises(art.ArtifactError, match="validation gate"):
        art.promote(unvalidated, root)
    assert art.read_registry(root)["active"] is None
    reg = art.promote(unvalidated, root, force=True)
    assert reg["active"] == unvalidated and reg["history"][-1]["forced"] is True
    assert art.status_of(art.read_manifest(unvalidated, root), art.read_registry(root)) == "active"


def test_validated_model_can_be_promoted_and_replaced(tmp_path, trained_root, selected_version):
    root = tmp_path / "copy2"
    shutil.copytree(trained_root, root)
    if not art.read_manifest(selected_version, root)["validated"]:
        pytest.skip("the synthetic run's selected model did not pass its gate")
    art.promote(selected_version, root)
    other = next(v for v in art.list_versions(root) if v != selected_version)
    art.promote(other, root, force=True)
    reg = art.read_registry(root)
    assert reg["active"] == other and reg["history"][-1]["previous"] == selected_version
    assert art.status_of(art.read_manifest(selected_version, root), reg) == "validated"


# ---- sample validation and feature ordering ------------------------------------------------------------------------
@pytest.fixture
def manifest(trained_root, selected_version):
    return art.read_manifest(selected_version, trained_root)


def test_vector_follows_manifest_order_not_request_order(manifest):
    feats = {f: float(i) for i, f in enumerate(manifest["features"])}
    shuffled = dict(reversed(list(feats.items())))
    a, _, ha = vectorize(manifest, feats)
    b, _, hb = vectorize(manifest, shuffled)
    assert np.array_equal(a, b) and ha == hb and a[0].tolist() == [float(i) for i in range(len(manifest["features"]))]


def test_missing_and_unexpected_columns_are_rejected(manifest):
    feats = {f: 1.0 for f in manifest["features"]}
    with pytest.raises(SampleError, match="required feature"):
        vectorize(manifest, {k: v for k, v in feats.items() if k != "feature_005"})
    with pytest.raises(SampleError, match="unexpected feature"):
        vectorize(manifest, {**feats, "feature_999": 1.0})


def test_nulls_become_nan_but_excess_missingness_is_rejected(manifest):
    feats = {f: 1.0 for f in manifest["features"]}
    feats["feature_004"] = None
    v, missing, _ = vectorize(manifest, feats)
    assert missing == 1 and np.isnan(v[0, 3])
    limit = manifest["maxMissingFraction"]
    too_many = {f: (None if i < int(len(feats) * limit) + 2 else 1.0) for i, f in enumerate(manifest["features"])}
    with pytest.raises(SampleError, match="at most"):
        vectorize(manifest, too_many)


@pytest.mark.parametrize("bad", [True, "3", float("nan"), float("inf")])
def test_non_numeric_values_are_rejected(manifest, bad):
    feats = {f: 1.0 for f in manifest["features"]}
    feats["feature_002"] = bad
    with pytest.raises(SampleError, match="finite number"):
        vectorize(manifest, feats)


# ---- explanations -------------------------------------------------------------------------------------------------
def test_linear_contributions_reconstruct_the_model_score(synthetic_data):
    cand = next(c for c in candidate_grid(small=True) if c.name == "lr_small")
    model = cand.build(0).fit(synthetic_data.X.to_numpy(), synthetic_data.y)
    x = synthetic_data.X.to_numpy()[:1]
    ex = Explainer(model, list(synthetic_data.X.columns))
    contribs = ex.contributions(x, top_k=100)
    logit = model.decision_function(x)[0]
    assert sum(c["contribution"] for c in contribs) + model[-1].intercept_[0] == pytest.approx(logit, abs=1e-9)
    assert all(c["feature"] in synthetic_data.X.columns for c in contribs)


def test_explainer_reports_unsupported_models_as_none(synthetic_data):
    base = next(c for c in candidate_grid(small=True) if c.name == "baseline").build(0).fit(synthetic_data.X.to_numpy(), synthetic_data.y)
    assert Explainer.check(base, list(synthetic_data.X.columns), synthetic_data.X.to_numpy()[:1]) is None


# ---- generated report ----------------------------------------------------------------------------------------------
def test_markdown_report_quotes_only_saved_numbers(trained_root, selected_version):
    from yieldguard_ml.reportmd import render
    text = render(trained_root)
    ev = art.read_json(art.model_dir(selected_version, trained_root) / "evaluation.json")
    assert f"`{selected_version}`" in text and f"{ev['metrics']['prAuc']:.3f}" in text and f"{ev['threshold']:.4f}" in text
    assert "evaluated once" in text and "do not establish performance on future production data" in text


def test_calibrated_label_requires_both_training_folds_and_holdout(trained_root, selected_version):
    m = art.read_manifest(selected_version, trained_root)
    dec = art.read_json(art.model_dir(selected_version, trained_root) / "evaluation.json")["calibration"]["decision"]
    assert m["probabilityCalibrated"] == (dec["scoresDeclaredCalibratedOutOfFold"] and dec["holdOutConfirms"])
    others = [art.read_manifest(v, trained_root) for v in art.list_versions(trained_root) if v != selected_version]
    assert all(o["probabilityCalibrated"] in (False, None) for o in others)      # unselected models are never labelled calibrated
