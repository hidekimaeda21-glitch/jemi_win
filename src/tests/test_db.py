"""Tests for SQLite repository, idempotent upserts, and .db.gz seed pack/unpack."""

from __future__ import annotations

from pathlib import Path

from jemi_win.db import DatabaseRepository, pack_db_gzip, unpack_db_gzip


def test_db_upserts_and_gzip_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    gz_path = tmp_path / "test.db.gz"
    restored_path = tmp_path / "restored.db"

    repo = DatabaseRepository(db_path)
    repo.upsert_win5_event(
        {
            "event_id": "20261213",
            "event_date": "2026-12-13",
            "carry_over_in_yen": 0,
            "total_tickets": 6537225,
            "total_sales_yen": 653722500,
            "payout_yen": 119790,
            "hit_tickets": 3820,
            "hit_combination": "13-10-8-10-1",
            "status": "finished",
        }
    )
    repo.upsert_race(
        {
            "race_id": "202606050410",
            "race_date": "2026-12-13",
            "venue_code": "06",
            "venue_name": "中山",
            "race_no": 10,
            "race_name": "師走ステークス",
            "grade": "L",
            "race_class_rank": 7,
            "surface": "ダート",
            "distance": 1800,
            "field_size": 16,
        }
    )
    repo.upsert_win5_legs(
        [
            {
                "event_id": "20261213",
                "leg_no": 1,
                "race_id": "202606050410",
                "post_time": "14:45",
                "winner_horse_no": 13,
                "winner_horse_nos": "13",
                "winner_horse_name": "サムシャイン",
                "winner_popularity": 2,
                "remaining_tickets": 1505360,
            }
        ]
    )
    repo.upsert_entries(
        [
            {
                "race_id": "202606050410",
                "horse_no": 13,
                "bracket": 7,
                "horse_id": "2022105823",
                "horse_name": "サムシャイン",
                "win_odds": 3.8,
                "popularity": 2,
                "finish_pos": 1,
            }
        ]
    )

    # Non-destructive merge for live_records
    repo.upsert_live_record(
        {
            "record_id": "20261213:balance",
            "event_id": "20261213",
            "event_date": "2026-12-13",
            "strategy": "balance",
            "formation_shape": "1×2×4×2×2",
            "num_tickets": 32,
            "cost_yen": 3200,
            "legs_hit": 5,
            "is_win5_hit": 1,
            "payout_yen": 119790,
            "dry_run": 1,
        }
    )
    # Re-upserting with payout=0 must NOT erase recorded payout
    repo.upsert_live_record(
        {
            "record_id": "20261213:balance",
            "event_id": "20261213",
            "event_date": "2026-12-13",
            "strategy": "balance",
            "formation_shape": "1×2×4×2×2",
            "num_tickets": 32,
            "cost_yen": 3200,
            "payout_yen": 0,
        }
    )

    counts = repo.get_summary_counts()
    assert counts["win5_events"] == 1
    assert counts["races"] == 1
    assert counts["entries"] == 1
    assert counts["live_records"] == 1

    # Gzip pack and restore
    pack_db_gzip(db_path, gz_path)
    assert gz_path.exists() and gz_path.stat().st_size > 0
    unpack_db_gzip(gz_path, restored_path)
    restored = DatabaseRepository(restored_path)
    assert restored.get_summary_counts() == counts
    with restored.connect() as conn:
        payout = conn.execute("SELECT payout_yen FROM live_records WHERE record_id='20261213:balance'").fetchone()[0]
    assert payout == 119790
