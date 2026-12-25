"""Command-line interface for jemi_win (Phase 1 & Phase 2 automation)."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

from jemi_win.backtest.walk_forward import (
    WalkForwardConfig,
    run_walk_forward_backtest,
    save_walk_forward_reports,
)
from jemi_win.config import (
    DEFAULT_BUDGET_YEN,
    DEFAULT_CALIBRATION_METHOD,
    DEFAULT_DB_GZ_PATH,
    DEFAULT_DB_PATH,
    JST,
    REPO_ROOT,
    REPORTS_DIR,
    get_default_target_years,
)
from jemi_win.data.ingest import ingest_win5_years
from jemi_win.data.netkeiba_upcoming import discover_upcoming_win5_netkeiba
from jemi_win.db.repository import DatabaseRepository, pack_db_gzip, unpack_db_gzip
from jemi_win.pipeline import export_dashboard_bundle, run_scheduled_cycle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jemi-win",
        description="ジェミWIN — JRA WIN5専用 1着特化AI＆傾斜配分最適化システム",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest official JRA WIN5 data into SQLite")
    p_ing.add_argument("--years", type=int, nargs="+", default=None, help="Target years (default: 2025..current JST year)")
    p_ing.add_argument("--no-horse-history", action="store_true")
    p_ing.add_argument("--max-events", type=int, default=None)
    p_ing.add_argument("--workers", type=int, default=6)

    p_bt = sub.add_parser("backtest", help="Run strict walk-forward WIN5 validation")
    p_bt.add_argument("--budget", type=int, default=DEFAULT_BUDGET_YEN)
    p_bt.add_argument("--min-train-events", type=int, default=40)
    p_bt.add_argument("--retrain-every", type=int, default=10)
    p_bt.add_argument("--calibration", choices=["platt", "isotonic", "temperature"], default=DEFAULT_CALIBRATION_METHOD)
    p_bt.add_argument("--out-dir", type=Path, default=REPORTS_DIR)

    p_exp = sub.add_parser("export-web", help="Export docs/data JSONs for the web dashboard & 即PAT")
    p_exp.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "data")
    p_exp.add_argument("--budget", type=int, default=DEFAULT_BUDGET_YEN)
    p_exp.add_argument("--phase", default="sunday_final")
    p_exp.add_argument("--event-id", default=None)
    p_exp.add_argument("--recompute-backtest", action="store_true")

    p_cyc = sub.add_parser("run-cycle", help="Run scheduled automation cycle for GitHub Actions")
    p_cyc.add_argument(
        "--phase",
        choices=["friday_initial", "saturday_preview", "sunday_final", "sunday_result"],
        required=True,
    )
    p_cyc.add_argument("--out-dir", type=Path, default=REPO_ROOT / "docs" / "data")
    p_cyc.add_argument("--budget", type=int, default=DEFAULT_BUDGET_YEN)
    p_cyc.add_argument("--years", type=int, nargs="+", default=None, help="Target years (default: 2025..current JST year)")
    p_cyc.add_argument("--target-date", default=None, help="Optional YYYY-MM-DD override for upcoming WIN5 date")

    p_chk = sub.add_parser("check-win5-day", help="Lightweight check whether a date has a 5-race WIN5 card")
    p_chk.add_argument(
        "--phase",
        choices=["friday_initial", "saturday_preview", "sunday_final", "sunday_result"],
        required=True,
    )
    p_chk.add_argument("--target-date", default=None, help="Optional YYYY-MM-DD override")

    p_pack = sub.add_parser("db-pack", help="Compress SQLite DB to .db.gz seed")
    p_pack.add_argument("--out", type=Path, default=DEFAULT_DB_GZ_PATH)

    p_unpack = sub.add_parser("db-unpack", help="Restore SQLite DB from .db.gz seed")
    p_unpack.add_argument("--src", type=Path, default=DEFAULT_DB_GZ_PATH)

    sub.add_parser("status", help="Show SQLite table counts")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.command == "check-win5-day":
        today_jst = datetime.now(JST).date()
        if args.target_date:
            probe_date = args.target_date.strip()
        elif args.phase in ("friday_initial", "saturday_preview"):
            probe_date = (today_jst + timedelta(days=1)).isoformat()
        else:
            probe_date = today_jst.isoformat()
        found = discover_upcoming_win5_netkeiba(
            phase=args.phase,
            target_date=probe_date,
            ref_date=today_jst,
        )
        should_run = bool(found and len(found.get("race_ids") or []) == 5)
        result = {
            "should_run": should_run,
            "target_date": probe_date,
            "phase": args.phase,
            "reason": "win5_found" if should_run else "no_win5_card",
        }
        print(json.dumps(result, ensure_ascii=False))
        return 0

    if args.command == "db-pack":
        dst = pack_db_gzip(args.db, args.out)
        print(f"Packed {args.db} -> {dst} ({dst.stat().st_size:,} bytes)")
        return 0

    if args.command == "db-unpack":
        dst = unpack_db_gzip(args.src, args.db)
        print(f"Unpacked {args.src} -> {dst} ({dst.stat().st_size:,} bytes)")
        return 0

    repo = DatabaseRepository(args.db)

    if args.command == "status":
        print(json.dumps(repo.get_summary_counts(), indent=2, ensure_ascii=False))
        return 0

    if args.command == "ingest":
        counts = ingest_win5_years(
            repo=repo,
            years=args.years or get_default_target_years(),
            fetch_horse_history=not args.no_horse_history,
            max_workers=args.workers,
            max_events=args.max_events,
        )
        print(json.dumps(counts, indent=2, ensure_ascii=False))
        return 0

    if args.command == "backtest":
        events_df, entries_df, past_df = repo.load_win5_dataset()
        cfg = WalkForwardConfig(
            budget_yen=args.budget,
            min_train_events=args.min_train_events,
            retrain_every_events=args.retrain_every,
            calibration_method=args.calibration,
        )
        report = run_walk_forward_backtest(
            events_df=events_df,
            entries_df=entries_df,
            past_races_df=past_df,
            config=cfg,
            repo=repo,
        )
        json_p, md_p = save_walk_forward_reports(report, args.out_dir)
        print(f"Saved walk-forward reports:\n  JSON: {json_p}\n  MD:   {md_p}")
        return 0

    if args.command == "export-web":
        exported = export_dashboard_bundle(
            repo=repo,
            docs_data_dir=args.out_dir,
            budget_yen=args.budget,
            phase=args.phase,
            event_id=args.event_id,
            recompute_backtest=args.recompute_backtest,
        )
        print(json.dumps({k: str(v) for k, v in exported.items()}, indent=2, ensure_ascii=False))
        return 0

    if args.command == "run-cycle":
        summary = run_scheduled_cycle(
            repo=repo,
            phase=args.phase,
            docs_data_dir=args.out_dir,
            budget_yen=args.budget,
            years=args.years,
            target_date=args.target_date,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
