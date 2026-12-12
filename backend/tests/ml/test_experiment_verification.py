"""Verification tests for experiment results, holdout locks, and rollback integrity."""
from __future__ import annotations

import json

import numpy as np
import pytest
from yieldguard_ml.artifacts import load_model, model_dir, read_manifest
from yieldguard_ml.exp.config import LEGACY_VERSION, exp_dir
from yieldguard_ml.exp.devdata import (
    HoldoutLocked,
    holdout_fingerprint,
    holdout_rows,
)
from yieldguard_ml.explain import Explainer


def test_frozen_and_holdout_locks():
    frozen_file = exp_dir() / "frozen.json"
    assert frozen_file.exists(), "frozen.json must exist"
    frozen = json.loads(frozen_file.read_text())
    assert frozen["holdoutRowsSha256"] == holdout_fingerprint()
    assert frozen["selectedModel"] == "rf|r0_median|cw|min_samples_leaf=3,n_estimators=300"
    assert frozen["replacesLegacy"] is False

    # Verify holdout set cannot be re-evaluated
    with pytest.raises(HoldoutLocked):
        holdout_rows(force=False)


def test_holdout_result_metrics():
    res_file = exp_dir() / "holdout_result.json"
    assert res_file.exists(), "holdout_result.json must exist"
    res = json.loads(res_file.read_text())
    assert res["holdoutRowsCount"] == 314
    assert res["holdoutPositives"] == 21

    hm = res["holdoutMetrics"]
    cm_sum = hm["tp"] + hm["fp"] + hm["fn"] + hm["tn"]
    assert cm_sum == 314
    assert hm["tp"] + hm["fn"] == 21
    assert 0.0 < hm["ap"] < 1.0
    assert 0.5 < hm["auc"] < 1.0


def test_nested_cv_results():
    nested_file = exp_dir() / "results" / "nested_result.json"
    assert nested_file.exists()
    nested = json.loads(nested_file.read_text())
    assert nested["outerFolds"] == 5
    assert len(nested["procedureAp"]) == 5
    assert len(nested["legacyAp"]) == 5
    assert "selectionOptimism" in nested


def test_temporal_results():
    temp_file = exp_dir() / "results" / "temporal.json"
    assert temp_file.exists()
    temp = json.loads(temp_file.read_text())
    assert temp["meta"]["drift70_30_auc"] > 0.8  # Drift is severe
    assert "split_70_30" in temp
    assert "forward_chaining" in temp


def test_rollback_target_intact():
    m = read_manifest(LEGACY_VERSION)
    assert m["version"] == LEGACY_VERSION
    assert m["selectedFinal"] is True

    model_path = model_dir(LEGACY_VERSION) / "model.skops"
    assert model_path.exists()
    model = load_model(model_path, m["modelSha256"])
    assert hasattr(model, "predict_proba")

    # Predict on dummy sample
    x = np.zeros((1, len(m["features"])))
    prob = model.predict_proba(x)
    assert prob.shape == (1, 2)
    assert np.isclose(prob.sum(), 1.0)


def test_explainer_on_legacy_model():
    m = read_manifest(LEGACY_VERSION)
    model = load_model(model_dir(LEGACY_VERSION) / "model.skops", m["modelSha256"])
    x = np.zeros((1, len(m["features"])))
    explainer = Explainer.check(model, m["features"], x)
    assert explainer is not None
    contribs = explainer.contributions(x, top_k=5)
    assert len(contribs) == 5
    for c in contribs:
        assert "feature" in c
        assert "contribution" in c
