"""Strict temporal leakage guard tests and winning-out feature separation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from jemi_win.features.win_features import (
    FEATURE_COLUMNS,
    LEAKAGE_FORBIDDEN_COLUMNS,
    build_win_feature_table,
)


def test_no_forbidden_columns_in_feature_list() -> None:
    assert not (set(FEATURE_COLUMNS) & LEAKAGE_FORBIDDEN_COLUMNS)


def test_strict_temporal_zero_leakage(synthetic_win5_dataset) -> None:
    """Mutating future race outcomes & future past_races MUST NOT alter earlier features."""
    _, entries_df, past_df = synthetic_win5_dataset

    feats_orig = build_win_feature_table(entries_df, past_df)

    # Pick a midpoint cutoff date and corrupt ALL race outcomes on or after cutoff
    dates = sorted(entries_df["race_date"].unique().tolist())
    cutoff = dates[len(dates) // 2]

    entries_mut = entries_df.copy()
    future_mask = entries_mut["race_date"] >= cutoff
    entries_mut.loc[future_mask, "finish_pos"] = 12
    entries_mut.loc[future_mask, "corner_positions"] = "12-12-12-12"
    entries_mut.loc[future_mask, "last_3f"] = 45.0

    # Also inject fake future past_races records on/after cutoff
    extra_future_past = pd.DataFrame(
        [
            {
                "horse_id": hid,
                "race_date": cutoff,
                "venue_name": "東京",
                "race_name": "未来レース",
                "surface": "芝",
                "distance": 1600,
                "track_condition": "良",
                "field_size": 12,
                "popularity": 1,
                "finish_pos": 1,
                "jockey_name": "未来騎手",
                "burden_weight": 56.0,
                "horse_weight": 480,
                "finish_time_sec": 92.0,
                "rating": 130,
            }
            for hid in entries_df["horse_id"].unique()[:20]
        ]
    )
    past_mut = pd.concat([past_df, extra_future_past], ignore_index=True)

    feats_mut = build_win_feature_table(entries_mut, past_mut)

    # Every feature row BEFORE cutoff must be bit-for-bit identical
    before_orig = feats_orig[feats_orig["race_date"] < cutoff][FEATURE_COLUMNS].reset_index(drop=True)
    before_mut = feats_mut[feats_mut["race_date"] < cutoff][FEATURE_COLUMNS].reset_index(drop=True)
    np.testing.assert_allclose(before_orig.to_numpy(), before_mut.to_numpy(), rtol=0, atol=1e-12)


def test_winning_out_index_separates_finisher_from_zensenman() -> None:
    """Horse A (4 wins, 1 second) must vastly outscore Horse B (0 wins, 5 seconds) in win_conversion."""
    entries = pd.DataFrame(
        [
            {
                "event_id": "20260101",
                "event_date": "2026-01-01",
                "leg_no": 1,
                "race_id": "202605010110",
                "race_date": "2026-01-01",
                "venue_name": "東京",
                "race_name": "テストS",
                "grade": "OP",
                "race_class_rank": 6,
                "weight_rule": "別定",
                "surface": "芝",
                "distance": 1600,
                "track_condition": "良",
                "prize_1st_man": 2400.0,
                "field_size": 2,
                "horse_no": 1,
                "bracket": 1,
                "horse_id": "H_FINISHER",
                "horse_name": "カチキリマル",
                "sex": "牡",
                "age": 4,
                "burden_weight": 56.0,
                "jockey_id": "J1",
                "jockey_name": "騎手1",
                "trainer_id": "T1",
                "trainer_name": "調教師1",
                "horse_weight": 480,
                "horse_weight_diff": 0,
                "win_odds": 2.5,
                "place_odds_min": 1.4,
                "place_odds_max": 1.6,
                "popularity": 1,
                "finish_pos": 1,
                "finish_status": "OK",
                "corner_positions": "2-2-2-1",
                "last_3f": 34.0,
            },
            {
                "event_id": "20260101",
                "event_date": "2026-01-01",
                "leg_no": 1,
                "race_id": "202605010110",
                "race_date": "2026-01-01",
                "venue_name": "東京",
                "race_name": "テストS",
                "grade": "OP",
                "race_class_rank": 6,
                "weight_rule": "別定",
                "surface": "芝",
                "distance": 1600,
                "track_condition": "良",
                "prize_1st_man": 2400.0,
                "field_size": 2,
                "horse_no": 2,
                "bracket": 2,
                "horse_id": "H_ZENSEN",
                "horse_name": "ゼンセンマン",
                "sex": "牡",
                "age": 4,
                "burden_weight": 56.0,
                "jockey_id": "J2",
                "jockey_name": "騎手2",
                "trainer_id": "T2",
                "trainer_name": "調教師2",
                "horse_weight": 480,
                "horse_weight_diff": 0,
                "win_odds": 2.5,
                "place_odds_min": 1.1,
                "place_odds_max": 1.2,
                "popularity": 2,
                "finish_pos": 2,
                "finish_status": "OK",
                "corner_positions": "5-5-4-2",
                "last_3f": 34.2,
            },
        ]
    )

    past = pd.DataFrame(
        [
            {
                "horse_id": "H_FINISHER",
                "race_date": f"2025-0{i}-01",
                "venue_name": "東京",
                "race_name": f"過去{i}",
                "surface": "芝",
                "distance": 1600,
                "track_condition": "良",
                "field_size": 14,
                "popularity": 2,
                "finish_pos": 1 if i <= 4 else 2,
                "jockey_name": "騎手1",
                "burden_weight": 56.0,
                "horse_weight": 480,
                "finish_time_sec": 94.0,
                "rating": 100,
            }
            for i in range(1, 6)
        ]
        + [
            {
                "horse_id": "H_ZENSEN",
                "race_date": f"2025-0{i}-01",
                "venue_name": "東京",
                "race_name": f"過去{i}",
                "surface": "芝",
                "distance": 1600,
                "track_condition": "良",
                "field_size": 14,
                "popularity": 2,
                "finish_pos": 2 if i <= 3 else 3,
                "jockey_name": "騎手2",
                "burden_weight": 56.0,
                "horse_weight": 480,
                "finish_time_sec": 94.1,
                "rating": 100,
            }
            for i in range(1, 6)
        ]
    )

    feats = build_win_feature_table(entries, past).set_index("horse_id")
    # Same place rate, dramatically different winning-out index!
    assert abs(feats.loc["H_FINISHER", "horse_place_rate"] - feats.loc["H_ZENSEN", "horse_place_rate"]) < 1e-9
    assert feats.loc["H_FINISHER", "horse_win_conversion_index"] > 0.70
    assert feats.loc["H_ZENSEN", "horse_win_conversion_index"] < 0.10
    assert feats.loc["H_ZENSEN", "horse_second_third_rate"] > feats.loc["H_FINISHER", "horse_second_third_rate"]
