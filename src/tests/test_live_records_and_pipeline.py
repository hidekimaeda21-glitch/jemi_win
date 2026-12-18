"""Tests for non-destructive live_records management, reset/restore date filtering, and web export pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from jemi_win.db import DatabaseRepository
from jemi_win.live_records import compute_live_summary, export_live_performance_json
from jemi_win.pipeline import export_dashboard_bundle


def test_live_records_summary_reset_and_restore(tmp_path: Path) -> None:
    repo = DatabaseRepository(tmp_path / "live.db")
    records = [
        {
            "record_id": "20261101:balance",
            "event_id": "20261101",
            "event_date": "2026-11-01",
            "strategy": "balance",
            "formation_shape": "1×2×4×2×2",
            "num_tickets": 32,
            "cost_yen": 3200,
            "legs_hit": 4,
            "is_win5_hit": 0,
            "payout_yen": 0,
            "dry_run": 1,
        },
        {
            "record_id": "20261108:balance",
            "event_id": "20261108",
            "event_date": "2026-11-08",
            "strategy": "balance",
            "formation_shape": "1×2×4×2×2",
            "num_tickets": 32,
            "cost_yen": 3200,
            "legs_hit": 5,
            "is_win5_hit": 1,
            "payout_yen": 120000,
            "dry_run": 1,
        },
    ]
    for r in records:
        repo.upsert_live_record(r)

    out_path = export_live_performance_json(repo, tmp_path / "live_performance.json", active_since_date="2026-11-08")
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["summary_all"]["settled_events"] == 2
    assert data["summary_all"]["near_miss_4of5"] == 1
    assert data["summary_all"]["win5_hits"] == 1
    assert data["summary_active"]["settled_events"] == 1
    assert data["summary_active"]["total_cost_yen"] == 3200
    assert data["summary_active"]["total_payout_yen"] == 120000

    # Date-based restore back to all records
    restored = compute_live_summary(data["records"], since_date="2026-11-01")
    assert restored["settled_events"] == 2
    assert restored["total_cost_yen"] == 6400


def test_export_dashboard_bundle_offline(synthetic_win5_dataset, tmp_path: Path, monkeypatch) -> None:
    events_df, entries_df, past_df = synthetic_win5_dataset
    repo = DatabaseRepository(tmp_path / "bundle.db")

    # Populate DB from synthetic dataset
    for row in events_df.to_dict("records"):
        repo.upsert_win5_event(row)
    for rid, grp in entries_df.groupby("race_id", sort=False):
        r0 = grp.iloc[0]
        repo.upsert_race(
            {
                "race_id": str(rid),
                "race_date": str(r0["race_date"]),
                "venue_code": str(r0["venue_code"]),
                "venue_name": str(r0["venue_name"]),
                "kai": int(r0["kai"]),
                "day": int(r0["day"]),
                "race_no": int(r0["race_no"]),
                "race_name": str(r0["race_name"]),
                "grade": str(r0["grade"]),
                "race_class_rank": int(r0["race_class_rank"]),
                "age_category": str(r0["age_category"]),
                "weight_rule": str(r0["weight_rule"]),
                "surface": str(r0["surface"]),
                "distance": int(r0["distance"]),
                "direction": str(r0["direction"]),
                "weather": str(r0["weather"]),
                "track_condition": str(r0["track_condition"]),
                "prize_1st_man": float(r0["prize_1st_man"]),
                "field_size": int(r0["field_size"]),
            }
        )
        repo.upsert_entries(grp.to_dict("records"))
        repo.upsert_win5_legs(
            [
                {
                    "event_id": str(r0["event_id"]),
                    "leg_no": int(r0["leg_no"]),
                    "race_id": str(rid),
                    "post_time": str(r0["post_time"]),
                    "winner_horse_no": int(r0["leg_winner_horse_no"]),
                    "winner_horse_nos": str(r0["leg_winner_horse_nos"]),
                }
            ]
        )

    # Avoid live network call in unit test
    monkeypatch.setattr("jemi_win.pipeline.fetch_next_scheduled_win5", lambda: None)

    exported = export_dashboard_bundle(
        repo=repo,
        docs_data_dir=tmp_path / "docs_data",
        budget_yen=3200,
        recompute_backtest=True,
        reports_dir=tmp_path / "reports",
    )
    assert exported["prediction"].exists()
    assert exported["backtest"].exists()
    assert exported["live_performance"].exists()

    pred = json.loads(exported["prediction"].read_text(encoding="utf-8"))
    assert len(pred["legs"]) == 5
    assert set(pred["plans"].keys()) == {"balance", "solid", "high_payout"}
    assert pred["plans"]["balance"]["cost_yen"] <= 3200
