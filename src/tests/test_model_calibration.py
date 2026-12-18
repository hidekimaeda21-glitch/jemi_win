"""Tests for 1st-place LightGBM model, probability normalization, calibration, and SHAP."""

from __future__ import annotations

import numpy as np
import pytest

from jemi_win.features.win_features import build_win_feature_table
from jemi_win.model.metrics import compute_win_metrics
from jemi_win.model.win_model import WinLightGBMModel


@pytest.mark.parametrize("cal_method", ["platt", "isotonic", "temperature"])
def test_win_model_trains_calibrates_and_sums_to_one(synthetic_win5_dataset, cal_method) -> None:
    _, entries_df, past_df = synthetic_win5_dataset
    feat_df = build_win_feature_table(entries_df, past_df)

    dates = sorted(feat_df["race_date"].unique().tolist())
    split_date = dates[20]
    train_df = feat_df[feat_df["race_date"] < split_date]
    test_df = feat_df[feat_df["race_date"] >= split_date].copy()

    model = WinLightGBMModel(
        calibration_method=cal_method,
        lgb_params={"n_estimators": 80, "min_child_samples": 20},
    )
    model.fit(train_df)
    probs = model.predict_win_proba(test_df)
    test_df["win_prob"] = probs

    assert np.all(np.isfinite(probs))
    assert np.all((probs > 0.0) & (probs < 1.0))

    # Every race MUST sum to 1.00000000
    race_sums = test_df.groupby("race_id")["win_prob"].sum()
    np.testing.assert_allclose(race_sums.to_numpy(), 1.0, atol=1e-7)

    metrics = compute_win_metrics(test_df, prob_col="win_prob")
    assert metrics["win_auc"] > 0.65
    assert metrics["prob_sum_max_err"] < 1e-6

    if cal_method == "platt":
        explanations = model.explain_runners(test_df.head(5), top_k=3)
        assert len(explanations) == 5
        assert "positives" in explanations[0] and "negatives" in explanations[0]
