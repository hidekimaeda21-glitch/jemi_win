"""Resumable JRA WIN5 ingestion pipeline into SQLite."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from jemi_win.config import JRA_MAX_WORKERS
from jemi_win.data.jra_client import JRAClient
from jemi_win.data.parsers import (
    parse_horse_profile,
    parse_race_odds,
    parse_race_result,
    parse_win5_detail,
    parse_win5_year_list,
)
from jemi_win.db.repository import DatabaseRepository

logger = logging.getLogger(__name__)


def collect_win5_event_stubs(
    client: JRAClient,
    target_years: list[int],
) -> list[dict[str, Any]]:
    """Walk JRA's WIN5 yearly list pages to collect event CNAMEs for `target_years`."""
    wanted = set(target_years)
    collected: list[dict[str, Any]] = []
    cname: str | None = "pw17hli000000/B3"
    min_year = min(target_years)

    while cname:
        html = client.fetch_win5_year_list(cname)
        parsed = parse_win5_year_list(html)
        yr = parsed["year"]
        if yr in wanted:
            collected.extend(parsed["events"])
        if yr is not None and yr <= min_year:
            break
        cname = parsed["prev_year_cname"]

    # Deduplicate & sort chronologically
    by_id: dict[str, dict[str, Any]] = {e["event_id"]: e for e in collected}
    return sorted(by_id.values(), key=lambda x: (x["event_date"], x["event_id"]))


def _fetch_single_win5_event(
    client: JRAClient,
    stub: dict[str, Any],
) -> dict[str, Any]:
    """Fetch a WIN5 event detail + all 5 races + all 5 odds pages."""
    detail_html = client.fetch_win5_detail(stub["event_cname"])
    event, legs = parse_win5_detail(detail_html, event_cname=stub["event_cname"])

    races_payload: list[tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]] = []
    for leg in legs:
        rc = leg.get("race_cname")
        if not rc:
            continue
        r_html = client.fetch_race_result(rc)
        race, entries = parse_race_result(r_html, race_cname=rc)
        if not leg.get("race_id") and race.get("race_id"):
            leg["race_id"] = race["race_id"]

        odds_rows: list[dict[str, Any]] = []
        if race.get("odds_cname"):
            try:
                o_html = client.fetch_race_odds(race["odds_cname"])
                odds_rows = parse_race_odds(o_html)
            except Exception as exc:
                logger.warning("Failed to fetch odds for race %s: %s", race.get("race_id"), exc)

        races_payload.append((race, entries, odds_rows))

    return {"event": event, "legs": legs, "races": races_payload}


def _fetch_single_horse(
    client: JRAClient,
    horse_id: str,
    horse_cname: str,
) -> tuple[str, str, dict[str, Any]]:
    html = client.fetch_horse_profile(horse_cname)
    profile = parse_horse_profile(html)
    return horse_id, horse_cname, profile


def ingest_win5_years(
    repo: DatabaseRepository,
    years: list[int],
    fetch_horse_history: bool = True,
    max_workers: int = JRA_MAX_WORKERS,
    max_events: int | None = None,
    delay_sec: float = 0.02,
) -> dict[str, int]:
    """Incrementally ingest official JRA WIN5 events, races, odds, and horse career histories."""
    client = JRAClient(delay_sec=delay_sec)
    stubs = collect_win5_event_stubs(client, years)
    if max_events is not None:
        stubs = stubs[-max_events:]

    existing_events = repo.get_finished_event_ids()
    pending_stubs = [s for s in stubs if s["event_id"] not in existing_events]
    logger.info(
        "Found %d WIN5 events for years %s (%d already finished in DB, %d to fetch)",
        len(stubs),
        years,
        len(stubs) - len(pending_stubs),
        len(pending_stubs),
    )

    events_ingested = 0
    if pending_stubs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_fetch_single_win5_event, client, s): s for s in pending_stubs}
            for fut in as_completed(futures):
                stub = futures[fut]
                try:
                    bundle = fut.result()
                except Exception as exc:
                    logger.error("Failed event %s: %s", stub["event_id"], exc)
                    continue

                repo.upsert_win5_event(bundle["event"])
                for race, entries, odds_rows in bundle["races"]:
                    if not race.get("race_id"):
                        continue
                    repo.upsert_race(race)
                    repo.replace_race_entries(race["race_id"], entries)
                    if odds_rows:
                        repo.update_entry_odds(race["race_id"], odds_rows)
                valid_legs = [lg for lg in bundle["legs"] if lg.get("race_id")]
                if valid_legs:
                    repo.upsert_win5_legs(valid_legs)
                events_ingested += 1
                if events_ingested % 15 == 0 or events_ingested == len(pending_stubs):
                    logger.info("Ingested WIN5 events: %d / %d", events_ingested, len(pending_stubs))

    horses_ingested = 0
    if fetch_horse_history:
        unfetched = repo.get_unfetched_horses()
        logger.info("Fetching career histories for %d horses", len(unfetched))
        if unfetched:
            batch_buf: list[tuple[str, str | None, str | None, str | None, str | None, list[dict[str, Any]]]] = []
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {
                    pool.submit(_fetch_single_horse, client, hid, hcname): hid
                    for hid, hcname in unfetched
                }
                for fut in as_completed(futures):
                    hid = futures[fut]
                    try:
                        horse_id, horse_cname, profile = fut.result()
                    except Exception as exc:
                        logger.warning("Failed horse %s: %s", hid, exc)
                        continue
                    batch_buf.append(
                        (
                            horse_id,
                            None,
                            horse_cname,
                            profile["sire_name"],
                            profile["dam_name"],
                            profile["past_races"],
                        )
                    )
                    horses_ingested += 1
                    if len(batch_buf) >= 50:
                        repo.upsert_horse_profiles_batch(batch_buf)
                        batch_buf.clear()
                    if horses_ingested % 250 == 0 or horses_ingested == len(unfetched):
                        logger.info("Ingested horse histories: %d / %d", horses_ingested, len(unfetched))
            if batch_buf:
                repo.upsert_horse_profiles_batch(batch_buf)
                batch_buf.clear()

    counts = repo.get_summary_counts()
    counts["newly_ingested_events"] = events_ingested
    counts["newly_ingested_horses"] = horses_ingested
    return counts
