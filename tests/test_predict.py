"""Tests for WIN5 event prediction payload builder."""

from __future__ import annotations

from jemi_win.features.win_features import build_win_feature_table
from jemi_win.model.win_model import WinLightGBMModel
from jemi_win.predict import build_event_prediction_payload


def test_build_event_prediction_payload(synthetic_win5_dataset) -> None:
    events_df, entries_df, past_df = synthetic_win5_dataset
    feat_df = build_win_feature_table(entries_df, past_df)

    last_ev = events_df.iloc[-1]
    train_df = feat_df[feat_df["event_date"] < str(last_ev["event_date"])]
    target_df = feat_df[feat_df["event_id"] == str(last_ev["event_id"])]

    model = WinLightGBMModel(lgb_params={"n_estimators": 60, "min_child_samples": 20})
    model.fit(train_df)

    payload = build_event_prediction_payload(
        event_id=str(last_ev["event_id"]),
        event_date=str(last_ev["event_date"]),
        event_feat_df=target_df,
        model=model,
        budget_yen=3200,
        include_shap=True,
    )

    assert len(payload["legs"]) == 5
    assert set(payload["plans"].keys()) == {"balance", "solid", "high_payout"}
    for leg in payload["legs"]:
        assert leg["chaos"]["label_jp"] in {"鉄板", "標準", "波乱"}
        assert len(leg["runners"]) == 12
        assert abs(sum(r["win_prob"] for r in leg["runners"]) - 1.0) < 1e-4
    for plan in payload["plans"].values():
        assert plan["cost_yen"] <= 3200
