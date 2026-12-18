"""End-to-end automated pipeline for exporting docs/data JSONs used by Dashboard & 即PAT."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from jemi_win.backtest.walk_forward import (
    WalkForwardConfig,
    run_walk_forward_backtest,
    save_walk_forward_reports,
)
from jemi_win.config import DEFAULT_BUDGET_YEN, DEFAULT_EXPECTED_TICKETS, REPORTS_DIR
from jemi_win.data.ingest import ingest_win5_years
from jemi_win.data.upcoming import fetch_next_scheduled_win5
from jemi_win.db.repository import DatabaseRepository
from jemi_win.features.win_features import build_win_feature_table
from jemi_win.live_records import (
    export_live_performance_json,
    fetch_all_live_records,
    seed_live_records_from_backtest,
)
from jemi_win.model.win_model import WinLightGBMModel
from jemi_win.predict import build_event_prediction_payload

logger = logging.getLogger(__name__)


def export_dashboard_bundle(
    repo: DatabaseRepository,
    docs_data_dir: str | Path,
    budget_yen: int = DEFAULT_BUDGET_YEN,
    phase: str = "sunday_final",
    event_id: str | None = None,
    recompute_backtest: bool = False,
    reports_dir: str | Path = REPORTS_DIR,
) -> dict[str, Path]:
    """Export `win5_prediction.json`, `backtest_report.json`, and `live_performance.json`.

    Strictly trains the 1st-place LightGBM model on `event_date < target_event_date`
    so the displayed WIN5 prediction is 100% out-of-sample with zero data leakage.
    """
    out_dir = Path(docs_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(reports_dir)

    events_df, entries_df, past_df = repo.load_win5_dataset()
    if events_df.empty or entries_df.empty:
        raise ValueError("SQLite database has no WIN5 events to export.")

    feat_df = build_win_feature_table(entries_df, past_df)

    # Identify target event (specified event_id or latest complete 5-leg WIN5 event)
    leg_counts = feat_df.groupby("event_id")["leg_no"].nunique()
    valid_ids = set(leg_counts[leg_counts == 5].index.tolist())
    valid_events = events_df[events_df["event_id"].isin(valid_ids)].sort_values(["event_date", "event_id"])
    if valid_events.empty:
        raise ValueError("No complete 5-leg WIN5 events found in database.")

    if event_id and event_id in valid_ids:
        target_row = valid_events[valid_events["event_id"] == event_id].iloc[0]
    else:
        target_row = valid_events.iloc[-1]

    t_eid = str(target_row["event_id"])
    t_date = str(target_row["event_date"])

    # STRICT out-of-sample training: strictly earlier event dates only!
    train_df = feat_df[(feat_df["event_id"].isin(valid_ids)) & (feat_df["event_date"] < t_date)]
    target_df = feat_df[feat_df["event_id"] == t_eid]

    model = WinLightGBMModel(calibration_method="platt", use_market_blend=True)
    model.fit(train_df)

    carry_in = int(target_row.get("carry_over_in_yen") or 0)
    est_tickets = int(target_row.get("total_tickets") or DEFAULT_EXPECTED_TICKETS)
    # Use conservative pre-race pool estimate when building prediction payload
    pool_tickets = est_tickets if est_tickets > 0 else DEFAULT_EXPECTED_TICKETS

    pred_payload = build_event_prediction_payload(
        event_id=t_eid,
        event_date=t_date,
        event_feat_df=target_df,
        model=model,
        budget_yen=budget_yen,
        total_tickets=pool_tickets,
        carry_over_in_yen=carry_in,
        include_shap=True,
        phase=phase,
        event_meta=target_row.to_dict(),
    )
    # Attach next scheduled WIN5 metadata if available from JRA
    next_sched = fetch_next_scheduled_win5()
    if next_sched:
        pred_payload["next_scheduled_win5"] = next_sched

    pred_path = out_dir / "win5_prediction.json"
    pred_path.write_text(json.dumps(pred_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Backtest report JSON
    wf_src = rep_dir / "walk_forward_report.json"
    if recompute_backtest or not wf_src.exists():
        cfg = WalkForwardConfig(
            budget_yen=budget_yen,
            min_train_events=46,
            retrain_every_events=10,
            calibration_method="platt",
            use_market_blend=True,
        )
        bt_report = run_walk_forward_backtest(events_df, entries_df, past_df, config=cfg, repo=repo)
        save_walk_forward_reports(bt_report, rep_dir)
    else:
        bt_report = json.loads(wf_src.read_text(encoding="utf-8"))

    bt_path = out_dir / "backtest_report.json"
    bt_path.write_text(json.dumps(bt_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Non-destructive live_records sync & export
    if not fetch_all_live_records(repo):
        seed_live_records_from_backtest(repo, bt_report, strategy="balance", last_n_events=12)
    live_path = export_live_performance_json(repo, out_dir / "live_performance.json")

    logger.info("Exported dashboard JSON bundle to %s (target event %s)", out_dir, t_eid)
    return {
        "prediction": pred_path,
        "backtest": bt_path,
        "live_performance": live_path,
    }


def run_scheduled_cycle(
    repo: DatabaseRepository,
    phase: str,
    docs_data_dir: str | Path,
    budget_yen: int = DEFAULT_BUDGET_YEN,
    years: list[int] | None = None,
) -> dict[str, Any]:
    """Unified GitHub Actions workflow cycle (`friday_initial` | `saturday_preview` | `sunday_final` | `sunday_result`)."""
    target_years = years or [2025, 2026]
    ingest_summary: dict[str, int] | None = None

    if phase == "sunday_result":
        logger.info("Phase sunday_result: incrementally ingesting latest official JRA WIN5 results...")
        ingest_summary = ingest_win5_years(
            repo=repo,
            years=target_years,
            fetch_horse_history=True,
            max_workers=6,
            delay_sec=0.05,
        )

    exported = export_dashboard_bundle(
        repo=repo,
        docs_data_dir=docs_data_dir,
        budget_yen=budget_yen,
        phase=phase,
        recompute_backtest=(phase == "sunday_result"),
    )

    return {
        "phase": phase,
        "ingest_summary": ingest_summary,
        "exported_files": {k: str(v) for k, v in exported.items()},
    }
