"""Non-destructive live operational record management and JSON export (Tab 4)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jemi_win.db.repository import DatabaseRepository


def compute_live_summary(
    records: list[dict[str, Any]],
    since_date: str | None = None,
) -> dict[str, Any]:
    """Compute cumulative live performance KPIs, optionally filtered from `since_date` onward."""
    filtered = [
        r for r in records
        if since_date is None or str(r.get("event_date", "")) >= since_date
    ]
    settled = [r for r in filtered if r.get("legs_hit") is not None]
    total_events = len(settled)
    total_cost = sum(int(r.get("cost_yen") or 0) for r in settled)
    total_payout = sum(int(r.get("payout_yen") or 0) for r in settled)
    win5_hits = sum(1 for r in settled if int(r.get("is_win5_hit") or 0) == 1)
    near_miss_4 = sum(1 for r in settled if int(r.get("legs_hit") or 0) == 4)
    pass_3plus = sum(1 for r in settled if int(r.get("legs_hit") or 0) >= 3)
    roi_pct = round((total_payout / total_cost) * 100.0, 2) if total_cost > 0 else 0.0

    # Max losing streak
    max_streak = 0
    cur_streak = 0
    for r in sorted(settled, key=lambda x: (str(x.get("event_date", "")), str(x.get("record_id", "")))):
        if int(r.get("is_win5_hit") or 0) == 1:
            cur_streak = 0
        else:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)

    return {
        "since_date": since_date,
        "total_records": len(filtered),
        "settled_events": total_events,
        "total_cost_yen": total_cost,
        "total_payout_yen": total_payout,
        "net_profit_yen": total_payout - total_cost,
        "roi_pct": roi_pct,
        "win5_hits": win5_hits,
        "win5_hit_rate": round(win5_hits / total_events, 4) if total_events > 0 else 0.0,
        "near_miss_4of5": near_miss_4,
        "near_miss_4of5_rate": round(near_miss_4 / total_events, 4) if total_events > 0 else 0.0,
        "pass_3of5_plus": pass_3plus,
        "pass_3of5_plus_rate": round(pass_3plus / total_events, 4) if total_events > 0 else 0.0,
        "max_losing_streak": max_streak,
    }


def fetch_all_live_records(repo: DatabaseRepository) -> list[dict[str, Any]]:
    """Read all `live_records` from SQLite ordered chronologically."""
    with repo.connect() as conn:
        rows = conn.execute(
            """
            SELECT
                record_id, event_id, event_date, strategy, formation_shape,
                num_tickets, cost_yen, legs_hit, is_win5_hit, payout_yen,
                dry_run, notes, created_at, updated_at
            FROM live_records
            ORDER BY event_date ASC, event_id ASC, strategy ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def seed_live_records_from_backtest(
    repo: DatabaseRepository,
    backtest_report: dict[str, Any],
    strategy: str = "balance",
    last_n_events: int = 12,
) -> int:
    """Non-destructively seed recent dry-run operational records from OOS walk-forward log."""
    events = backtest_report.get("events", [])[-last_n_events:]
    inserted = 0
    for ev in events:
        s = ev.get("strategies", {}).get(strategy)
        if not s:
            continue
        rec = {
            "record_id": f"{ev['event_id']}:{strategy}",
            "event_id": str(ev["event_id"]),
            "event_date": str(ev["event_date"]),
            "strategy": strategy,
            "formation_shape": str(s["shape"]),
            "num_tickets": int(s["num_tickets"]),
            "cost_yen": int(s["cost_yen"]),
            "legs_hit": int(s["legs_hit"]),
            "is_win5_hit": int(s["is_win5_hit"]),
            "payout_yen": int(s["realized_payout_yen"]),
            "dry_run": 1,
            "notes": f"OOS自動検証 ({ev.get('hit_combination') or '-'})",
        }
        repo.upsert_live_record(rec)
        inserted += 1
    return inserted


def export_live_performance_json(
    repo: DatabaseRepository,
    out_path: str | Path,
    active_since_date: str | None = None,
) -> Path:
    """Export non-destructive `live_records` and summary KPIs to JSON for Dashboard Tab 4."""
    records = fetch_all_live_records(repo)
    dates = sorted({str(r["event_date"]) for r in records if r.get("event_date")})

    # Attach cumulative running balance per record
    cum_cost = 0
    cum_payout = 0
    enriched: list[dict[str, Any]] = []
    for r in records:
        c = int(r.get("cost_yen") or 0)
        p = int(r.get("payout_yen") or 0)
        if r.get("legs_hit") is not None:
            cum_cost += c
            cum_payout += p
        enriched.append(
            {
                **r,
                "net_yen": p - c if r.get("legs_hit") is not None else 0,
                "cum_cost_yen": cum_cost,
                "cum_payout_yen": cum_payout,
                "cum_net_yen": cum_payout - cum_cost,
                "cum_roi_pct": round((cum_payout / cum_cost) * 100.0, 2) if cum_cost > 0 else 0.0,
            }
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "active_since_date": active_since_date,
        "available_dates": dates,
        "summary_all": compute_live_summary(records, since_date=None),
        "summary_active": compute_live_summary(records, since_date=active_since_date),
        "records": enriched,
    }
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst
