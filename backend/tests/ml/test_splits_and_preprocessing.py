import numpy as np
import pandas as pd
import pytest
from yieldguard_ml.pipelines import candidate_grid
from yieldguard_ml.splits import LeakageError, assert_no_leakage, make_holdout_split

from tests.conftest import make_synthetic


def test_holdout_is_stratified_disjoint_and_reproducible():
    y = make_synthetic().y
    tr, te = make_holdout_split(y, 0.2, 42)
    assert not set(tr) & set(te) and len(tr) + len(te) == len(y)
    assert abs(y[tr].mean() - y[te].mean()) < 0.02            # stratified: near-identical failure rate
    tr2, te2 = make_holdout_split(y, 0.2, 42)
    assert (tr == tr2).all() and (te == te2).all()
    assert not (make_holdout_split(y, 0.2, 43)[1] == te).all()  # a different seed gives a different split


def test_leakage_guard_catches_duplicate_rows_across_split():
    d = make_synthetic(60)
    X = pd.concat([d.X, d.X.iloc[[0]]], ignore_index=True)       # row 60 duplicates row 0
    with pytest.raises(LeakageError, match="identical feature rows"):
        assert_no_leakage(X, np.array([0, 1, 2]), np.array([60, 3]))
    with pytest.raises(LeakageError, match="indices"):
        assert_no_leakage(d.X, np.array([0, 1]), np.array([1, 2]))


def test_imputer_is_fitted_on_training_rows_only():
    d = make_synthetic()
    tr, te = make_holdout_split(d.y, 0.2, 1)
    Xtr, Xte = d.X.iloc[tr].to_numpy(), d.X.iloc[te].copy()
    Xte.iloc[:, 0] = 1e6                                         # extreme test values must not move any fitted statistic
    model = next(c for c in candidate_grid(small=True) if c.name == "lr_small").build(0).fit(Xtr, d.y[tr])
    stats = model.named_steps["impute"].statistics_
    assert np.allclose(stats, np.nanmedian(Xtr, axis=0), equal_nan=True)
    model.predict_proba(Xte.to_numpy())
    assert np.allclose(model.named_steps["impute"].statistics_, stats, equal_nan=True)   # transform never refits


def test_feature_selection_happens_inside_the_pipeline():
    d = make_synthetic()
    cand = next(c for c in candidate_grid(small=True) if c.name == "lr_small")
    model = cand.build(0)
    assert [n for n, _ in model.steps] == ["impute", "variance", "scale", "select", "clf"]
    model.fit(d.X.to_numpy(), d.y)
    kept = model[:-1].get_feature_names_out(np.array(list(d.X.columns)))
    assert len(kept) == 5 and "feature_003" not in kept         # constant column removed; informative ones kept
    assert {"feature_001", "feature_002"} <= set(kept)
