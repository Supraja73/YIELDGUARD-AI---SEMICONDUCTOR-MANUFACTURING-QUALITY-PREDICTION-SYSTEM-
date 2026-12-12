import numpy as np
import pytest
from yieldguard_ml.calibration import calibration_adequate, calibration_summary
from yieldguard_ml.evaluate import (
    bootstrap_ci,
    confusion,
    metrics_at,
    pr_curve,
    roc_points,
    threshold_sweep,
)
from yieldguard_ml.threshold import select_threshold_cost


def test_confusion_and_threshold_metrics_match_hand_calculation():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.7, 0.4, 0.8, 0.9])
    assert confusion(y, s >= 0.5) == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    m = metrics_at(y, s, 0.5)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3) and m["accuracy"] == pytest.approx(4 / 6)
    assert m["balancedAccuracy"] == pytest.approx((2 / 3 + 2 / 3) / 2)


def test_auc_values_match_the_textbook_example():
    y, s = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    m = metrics_at(y, s, 0.5)
    assert m["rocAuc"] == pytest.approx(0.75)
    assert m["prAuc"] == pytest.approx((1 + 2 / 3) / 2)


def test_undefined_metrics_are_none_not_zero():
    m = metrics_at(np.array([0, 0, 1]), np.array([0.1, 0.2, 0.3]), 0.9)   # nothing predicted positive
    assert m["precision"] is None and m["recall"] == 0.0 and m["f1"] == 0.0
    assert metrics_at(np.array([0, 0]), np.array([0.1, 0.2]), 0.5)["prAuc"] is None   # no positives at all


def test_curves_are_ordered_and_thresholds_include_the_chosen_one():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.2).astype(int)
    s = rng.random(200) + 0.5 * y
    pr, roc = pr_curve(y, s), roc_points(y, s)
    assert pr["recall"] == sorted(pr["recall"]) and roc["fpr"] == sorted(roc["fpr"])
    assert 0.3333 in [round(r["threshold"], 4) for r in threshold_sweep(y, s, 1 / 3)]


def test_bootstrap_ci_is_seeded_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    y = (rng.random(400) < 0.25).astype(int)
    s = rng.random(400) * 0.6 + 0.4 * y
    a, b = bootstrap_ci(y, s, 0.5, 300, 5), bootstrap_ci(y, s, 0.5, 300, 5)
    assert a == b
    point = metrics_at(y, s, 0.5)["rocAuc"]
    assert a["rocAuc"][0] <= point <= a["rocAuc"][1]


def test_cost_threshold_uses_only_the_scores_it_is_given():
    y = np.array([0] * 90 + [1] * 10)
    s = np.concatenate([np.linspace(0, 0.4, 90), np.linspace(0.6, 1, 10)])
    r = select_threshold_cost(y, s, cost_fn=10, cost_fp=1)
    assert 0.4 < r["threshold"] <= 0.6 and r["oofRecall"] == 1.0 and r["oofPrecision"] == 1.0
    assert r["selectedOn"] == "out-of-fold training scores"


def test_cost_threshold_can_choose_to_flag_nothing_when_scores_are_uninformative():
    rng = np.random.default_rng(2)
    y = (rng.random(500) < 0.05).astype(int)
    r = select_threshold_cost(y, rng.random(500), cost_fn=1, cost_fp=5)   # false alarms cost more than misses
    assert r["oofFlaggedFraction"] == 0.0 and r["oofRecall"] == 0.0


def test_calibration_summary_detects_calibrated_and_miscalibrated_scores():
    rng = np.random.default_rng(3)
    p = rng.random(20000) * 0.3
    y = (rng.random(20000) < p).astype(int)
    good, bad = calibration_summary(y, p), calibration_summary(y, np.clip(p * 3, 0, 0.99))
    assert good["ece"] < 0.01 and bad["ece"] > 0.1
    assert calibration_adequate(good, 0.03, 0.0) and not calibration_adequate(bad, 0.03, 0.0)
