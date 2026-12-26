"""End-to-end automated pipeline for ingesting upcoming WIN5 races and exporting docs/data JSONs."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from jemi_win.backtest.walk_forward import (
    WalkForwardConfig,
    run_walk_forward_backtest,
    save_walk_forward_reports,
)
from jemi_win.config import (
    DEFAULT_BUDGET_YEN,
    DEFAULT_CALIBRATION_METHOD,
    DEFAULT_EXPECTED_TICKETS,
    JST,
    REPORTS_DIR,
    get_default_target_years,
)
from jemi_win.data.ingest import ingest_win5_years
from jemi_win.data.netkeiba_upcoming import (
    ingest_upcoming_win5_netkeiba,
    is_event_post_time_passed,
)
from jemi_win.data.upcoming import fetch_next_scheduled_win5
from jemi_win.db.repository import DatabaseRepository
from jemi_win.features.win_features import build_win_feature_table
from jemi_win.live_records import (
    export_live_performance_json,
    fetch_all_live_records,
    seed_live_records_from_backtest,
    sync_live_records_from_backtest,
)
from jemi_win.model.win_model import WinLightGBMModel
from jemi_win.predict import build_event_prediction_payload

logger = logging.getLogger(__name__)


def is_existing_prediction_locked(
    existing_payload: dict[str, Any],
    target_event_id: str,
    phase: str,
    now_jst: datetime | None = None,
    target_event_date: str | None = None,
) -> tuple[bool, str]:
    """Return `(True, reason)` if an existing `win5_prediction.json` must NOT be overwritten.

    Protects pre-post predictions from being overwritten by post-start, finalized, or stale events:
    - Blocks ALL phases (including `sunday_result`) when `target_event_date < existing_event_date`
      (or 8-digit YYYYMMDD `target_event_id < existing_event_id`), preventing stale rollback.
    - Allows `sunday_result` finalization for the same or newer event date.
    - Never blocks transitioning to a brand-new newer upcoming `event_id` (e.g. 20261219 -> 20261220).
    - Blocks prediction-phase overwrites on the same event when `official_result` exists,
      `event_status == 'finished'`, `prediction_locked` is True, or JST current time has
      reached/passed WIN1 post time.
    """
    existing_id = str(existing_payload.get("event_id") or "").strip()
    existing_date = str(existing_payload.get("event_date") or "").strip()
    tgt_id = str(target_event_id or "").strip()
    tgt_date = str(target_event_date or "").strip()

    # Guard against rolling back to an older event (even during sunday_result when a newer upcoming event is already published)
    if tgt_date and existing_date and tgt_date < existing_date:
        return True, "older_target_rejected"
    if (
        not tgt_date
        and len(tgt_id) == 8
        and tgt_id.isdigit()
        and len(existing_id) == 8
        and existing_id.isdigit()
        and tgt_id < existing_id
    ):
        return True, "older_target_rejected"

    if phase == "sunday_result":
        return False, ""

    if existing_id != tgt_id:
        return False, ""
    if existing_payload.get("official_result") is not None:
        return True, "official_result_finalized"
    if str(existing_payload.get("event_status") or "") == "finished":
        return True, "event_finished"
    if bool(existing_payload.get("prediction_locked")):
        return True, "explicitly_locked"

    first_post = existing_payload.get("first_leg_post_time")
    if not first_post:
        legs = existing_payload.get("legs") or []
        if legs and isinstance(legs[0], dict):
            first_post = legs[0].get("post_time")
    if existing_date and is_event_post_time_passed(existing_date, first_post, now_jst=now_jst):
        return True, "first_leg_started"
    return False, ""


def export_dashboard_bundle(
    repo: DatabaseRepository,
    docs_data_dir: str | Path,
    budget_yen: int = DEFAULT_BUDGET_YEN,
    phase: str = "sunday_final",
    event_id: str | None = None,
    recompute_backtest: bool = False,
    reports_dir: str | Path = REPORTS_DIR,
    draw_confirmed: bool = True,
    odds_meta: dict[str, Any] | None = None,
    now_jst: datetime | None = None,
    preserve_existing_on_missing_upcoming: bool = False,
) -> dict[str, Path]:
    """Export `win5_prediction.json`, `backtest_report.json`, and `live_performance.json`.

    - Loads BOTH finished historical events (for training & temporal features) AND
      upcoming WIN5 events (ingested from netkeiba).
    - Strictly trains the 1st-place LightGBM model ONLY on `status='finished'` events
      with `event_date < target_event_date` (zero leakage).
    - Refuses to overwrite `win5_prediction.json` for an already-started/finished event,
      an older event date (rollback protection), or when upcoming discovery returned None
      during non-result phases.
    - Automatically seeds or non-destructively syncs `live_records` on `sunday_result`
      or backtest recomputation.
    """
    out_dir = Path(docs_data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = Path(reports_dir)

    events_df, entries_df, past_df = repo.load_win5_dataset(include_upcoming=True)
    if events_df.empty or entries_df.empty:
        raise ValueError("SQLite database has no WIN5 events to export.")

    feat_df = build_win_feature_table(entries_df, past_df)

    # Keep only complete 5-leg WIN5 events
    leg_counts = feat_df.groupby("event_id")["leg_no"].nunique()
    valid_ids = set(leg_counts[leg_counts == 5].index.tolist())
    valid_events = events_df[events_df["event_id"].isin(valid_ids)].sort_values(["event_date", "event_id"])
    if valid_events.empty:
        raise ValueError("No complete 5-leg WIN5 events found in database.")

    effective_now = now_jst or datetime.now(JST)
    today_iso = effective_now.astimezone(JST).date().isoformat()
    if event_id and event_id in valid_ids:
        target_row = valid_events[valid_events["event_id"] == event_id].iloc[0]
    else:
        upcoming_future = valid_events[
            (valid_events["status"] == "upcoming") & (valid_events["event_date"] >= today_iso)
        ]
        if not upcoming_future.empty:
            target_row = upcoming_future.iloc[0]
        else:
            target_row = valid_events.iloc[-1]

    t_eid = str(target_row["event_id"])
    t_date = str(target_row["event_date"])

    pred_path = out_dir / "win5_prediction.json"
    preserve_existing_prediction = False
    if preserve_existing_on_missing_upcoming and phase != "sunday_result" and pred_path.exists():
        preserve_existing_prediction = True
        logger.warning(
            "LOCKED: Upcoming netkeiba event unavailable (phase=%s); preserving existing win5_prediction.json without falling back to stale DB event %s (%s).",
            phase,
            t_eid,
            t_date,
        )
    elif pred_path.exists():
        try:
            existing_pred = json.loads(pred_path.read_text(encoding="utf-8"))
            if isinstance(existing_pred, dict):
                locked, reason = is_existing_prediction_locked(
                    existing_pred,
                    target_event_id=t_eid,
                    phase=phase,
                    now_jst=effective_now,
                    target_event_date=t_date,
                )
                if locked:
                    preserve_existing_prediction = True
                    logger.warning(
                        "LOCKED: Preserving existing win5_prediction.json for event %s (%s) without overwrite.",
                        t_eid,
                        reason,
                    )
        except Exception as exc:
            logger.warning("Failed inspecting existing win5_prediction.json: %s", exc)

    if not preserve_existing_prediction:
        # STRICT out-of-sample training: finished events with strictly earlier event_date only
        finished_ids = set(valid_events.loc[valid_events["status"] == "finished", "event_id"].tolist())
        train_df = feat_df[
            (feat_df["event_id"].isin(finished_ids)) & (feat_df["event_date"] < t_date)
        ]
        target_df = feat_df[feat_df["event_id"] == t_eid]

        model = WinLightGBMModel(calibration_method=DEFAULT_CALIBRATION_METHOD, use_market_blend=True)
        model.fit(train_df)

        raw_carry = target_row.get("carry_over_in_yen")
        carry_in = int(raw_carry) if (raw_carry is not None and str(raw_carry) != "nan") else 0
        raw_tickets = target_row.get("total_tickets")
        est_tickets = int(raw_tickets) if (raw_tickets is not None and str(raw_tickets) != "nan" and int(raw_tickets) > 0) else DEFAULT_EXPECTED_TICKETS
        if carry_in >= 100_000_000 and est_tickets == DEFAULT_EXPECTED_TICKETS:
            est_tickets = DEFAULT_EXPECTED_TICKETS * 2

        scratched_by_race = repo.get_scratched_entries_for_event(t_eid)
        pred_payload = build_event_prediction_payload(
            event_id=t_eid,
            event_date=t_date,
            event_feat_df=target_df,
            model=model,
            budget_yen=budget_yen,
            total_tickets=est_tickets,
            carry_over_in_yen=carry_in,
            include_shap=True,
            phase=phase,
            event_meta=target_row.to_dict(),
            draw_confirmed=draw_confirmed,
            odds_meta=odds_meta,
            scratched_by_race=scratched_by_race,
        )
        next_sched = fetch_next_scheduled_win5()
        if next_sched:
            pred_payload["next_scheduled_win5"] = next_sched

        pred_path.write_text(json.dumps(pred_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Backtest report JSON (strictly finished events only)
    wf_src = rep_dir / "walk_forward_report.json"
    if recompute_backtest or not wf_src.exists():
        fin_events, fin_entries, fin_past = repo.load_win5_dataset(include_upcoming=False)
        cfg = WalkForwardConfig(
            budget_yen=budget_yen,
            min_train_events=46,
            retrain_every_events=10,
            calibration_method=DEFAULT_CALIBRATION_METHOD,
            use_market_blend=True,
        )
        bt_report = run_walk_forward_backtest(fin_events, fin_entries, fin_past, config=cfg, repo=repo)
        save_walk_forward_reports(bt_report, rep_dir)
    else:
        bt_report = json.loads(wf_src.read_text(encoding="utf-8"))

    bt_path = out_dir / "backtest_report.json"
    bt_path.write_text(json.dumps(bt_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Non-destructive live_records seed / auto-sync & export
    if not fetch_all_live_records(repo):
        seed_live_records_from_backtest(repo, bt_report, strategy="balance", last_n_events=12)
    elif phase == "sunday_result" or recompute_backtest:
        synced = sync_live_records_from_backtest(repo, bt_report, strategy="balance", last_n_events=12)
        if synced:
            logger.info("Synced %d new/settled live_records from latest backtest report.", synced)
    live_path = export_live_performance_json(repo, out_dir / "live_performance.json")

    logger.info("Exported dashboard JSON bundle to %s (target event %s / %s)", out_dir, t_eid, t_date)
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
    target_date: str | None = None,
    now_jst: datetime | None = None,
) -> dict[str, Any]:
    """Unified GitHub Actions / manual workflow cycle.

    - `friday_initial` / `saturday_preview` / `sunday_final`:
        Automatically discovers & ingests the nearest upcoming WIN5 event (5 races +
        entries + live/expected odds + past races) from netkeiba into SQLite, then
        generates `docs/data/win5_prediction.json` for that exact upcoming date.
        Post-start / finalized / stale-rollback events are strictly locked against overwrite.
    - `sunday_result`:
        Incrementally ingests finished official JRA WIN5 results for `[2025 .. current_year_jst]`,
        updates backtest & non-destructively syncs live records, and exports updated dashboard JSONs.
    """
    target_years = list(years) if years else get_default_target_years(now_jst=now_jst)
    ingest_summary: dict[str, Any] | None = None
    target_event_id: str | None = None
    draw_confirmed = True
    odds_meta: dict[str, Any] | None = None
    prediction_locked_skipped = False
    preserve_on_missing_upcoming = False

    if phase == "sunday_result":
        logger.info(
            "Phase sunday_result: incrementally ingesting latest official JRA WIN5 results (years=%s)...",
            target_years,
        )
        ingest_summary = ingest_win5_years(
            repo=repo,
            years=target_years,
            fetch_horse_history=True,
            max_workers=6,
            delay_sec=0.05,
        )
    else:
        logger.info(
            "Phase %s: ingesting upcoming WIN5 5 races from netkeiba (target_date=%s)...",
            phase,
            target_date or "auto",
        )
        ingest_kwargs: dict[str, Any] = {
            "repo": repo,
            "phase": phase,
            "target_date": target_date,
            "fetch_past_races": True,
        }
        if now_jst is not None:
            ingest_kwargs["now_jst"] = now_jst
        ingest_summary = ingest_upcoming_win5_netkeiba(**ingest_kwargs)
        if ingest_summary is not None:
            target_event_id = str(ingest_summary["event_id"])
            draw_confirmed = bool(ingest_summary.get("draw_confirmed", True))
            odds_meta = ingest_summary.get("odds_meta_by_race")
            if bool(ingest_summary.get("skipped")):
                prediction_locked_skipped = True
                logger.warning(
                    "Upcoming ingest locked/skipped for event %s (%s); preserving existing prediction.",
                    target_event_id,
                    ingest_summary.get("skipped_reason"),
                )
        else:
            preserve_on_missing_upcoming = True
            logger.warning(
                "Upcoming netkeiba ingest returned no event; preserving existing win5_prediction.json if present."
            )

    exported = export_dashboard_bundle(
        repo=repo,
        docs_data_dir=docs_data_dir,
        budget_yen=budget_yen,
        phase=phase,
        event_id=target_event_id,
        recompute_backtest=(phase == "sunday_result"),
        draw_confirmed=draw_confirmed,
        odds_meta=odds_meta,
        now_jst=now_jst,
        preserve_existing_on_missing_upcoming=preserve_on_missing_upcoming,
    )

    return {
        "phase": phase,
        "target_years": target_years,
        "target_event_id": target_event_id,
        "prediction_locked_skipped": prediction_locked_skipped,
        "ingest_summary": ingest_summary,
        "exported_files": {k: str(v) for k, v in exported.items()},
    }
