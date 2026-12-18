"""Tests for jemi-win CLI commands (status, db-pack, db-unpack)."""

from __future__ import annotations

from pathlib import Path

from jemi_win.cli import main
from jemi_win.db import DatabaseRepository


def test_cli_status_and_pack_unpack(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli_test.db"
    gz_path = tmp_path / "cli_test.db.gz"
    restored_path = tmp_path / "cli_restored.db"

    repo = DatabaseRepository(db_path)
    repo.upsert_win5_event(
        {
            "event_id": "20260105",
            "event_date": "2026-01-05",
            "payout_yen": 500000,
            "hit_tickets": 1000,
            "status": "finished",
        }
    )

    assert main(["--db", str(db_path), "status"]) == 0
    out = capsys.readouterr().out
    assert '"win5_events": 1' in out

    assert main(["--db", str(db_path), "db-pack", "--out", str(gz_path)]) == 0
    assert gz_path.exists()

    assert main(["--db", str(restored_path), "db-unpack", "--src", str(gz_path)]) == 0
    assert main(["--db", str(restored_path), "status"]) == 0
    out2 = capsys.readouterr().out
    assert '"win5_events": 1' in out2
