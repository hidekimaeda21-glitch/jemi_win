"""SQLite repository and compressed seed (.db.gz) utilities for jemi_win."""

from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


class DatabaseRepository:
    """Thin, deterministic SQLite persistence layer for jemi_win."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)
            # Idempotent migration for existing SQLite seed DBs
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(horse_past_races)").fetchall()
            }
            if "corner_positions" not in cols:
                conn.execute("ALTER TABLE horse_past_races ADD COLUMN corner_positions TEXT;")
            if "last_3f" not in cols:
                conn.execute("ALTER TABLE horse_past_races ADD COLUMN last_3f REAL;")

    # ------------------------------------------------------------------
    # Upserts
    # ------------------------------------------------------------------
    def upsert_win5_event(self, event: dict[str, Any]) -> None:
        sql = """
        INSERT INTO win5_events (
            event_id, event_date, event_cname, carry_over_in_yen, carry_over_out_yen,
            total_tickets, total_sales_yen, payout_yen, hit_tickets, hit_combination,
            status, updated_at
        ) VALUES (
            :event_id, :event_date, :event_cname, :carry_over_in_yen, :carry_over_out_yen,
            :total_tickets, :total_sales_yen, :payout_yen, :hit_tickets, :hit_combination,
            :status, datetime('now')
        )
        ON CONFLICT(event_id) DO UPDATE SET
            event_date = excluded.event_date,
            event_cname = COALESCE(excluded.event_cname, win5_events.event_cname),
            carry_over_in_yen = excluded.carry_over_in_yen,
            carry_over_out_yen = excluded.carry_over_out_yen,
            total_tickets = COALESCE(excluded.total_tickets, win5_events.total_tickets),
            total_sales_yen = COALESCE(excluded.total_sales_yen, win5_events.total_sales_yen),
            payout_yen = COALESCE(excluded.payout_yen, win5_events.payout_yen),
            hit_tickets = COALESCE(excluded.hit_tickets, win5_events.hit_tickets),
            hit_combination = COALESCE(excluded.hit_combination, win5_events.hit_combination),
            status = excluded.status,
            updated_at = datetime('now')
        """
        defaults = {
            "event_cname": None,
            "carry_over_in_yen": 0,
            "carry_over_out_yen": 0,
            "total_tickets": None,
            "total_sales_yen": None,
            "payout_yen": None,
            "hit_tickets": None,
            "hit_combination": None,
            "status": "finished",
        }
        payload = {**defaults, **event}
        with self.connect() as conn:
            conn.execute(sql, payload)

    def upsert_race(self, race: dict[str, Any]) -> None:
        sql = """
        INSERT INTO races (
            race_id, race_date, venue_code, venue_name, kai, day, race_no,
            race_name, grade, race_class_rank, age_category, weight_rule,
            surface, distance, direction, weather, track_condition,
            prize_1st_man, field_size, race_cname, odds_cname, updated_at
        ) VALUES (
            :race_id, :race_date, :venue_code, :venue_name, :kai, :day, :race_no,
            :race_name, :grade, :race_class_rank, :age_category, :weight_rule,
            :surface, :distance, :direction, :weather, :track_condition,
            :prize_1st_man, :field_size, :race_cname, :odds_cname, datetime('now')
        )
        ON CONFLICT(race_id) DO UPDATE SET
            race_date = excluded.race_date,
            venue_code = COALESCE(excluded.venue_code, races.venue_code),
            venue_name = excluded.venue_name,
            kai = COALESCE(excluded.kai, races.kai),
            day = COALESCE(excluded.day, races.day),
            race_no = excluded.race_no,
            race_name = excluded.race_name,
            grade = COALESCE(excluded.grade, races.grade),
            race_class_rank = COALESCE(excluded.race_class_rank, races.race_class_rank),
            age_category = COALESCE(excluded.age_category, races.age_category),
            weight_rule = COALESCE(excluded.weight_rule, races.weight_rule),
            surface = COALESCE(excluded.surface, races.surface),
            distance = COALESCE(excluded.distance, races.distance),
            direction = COALESCE(excluded.direction, races.direction),
            weather = COALESCE(excluded.weather, races.weather),
            track_condition = COALESCE(excluded.track_condition, races.track_condition),
            prize_1st_man = COALESCE(excluded.prize_1st_man, races.prize_1st_man),
            field_size = COALESCE(excluded.field_size, races.field_size),
            race_cname = COALESCE(excluded.race_cname, races.race_cname),
            odds_cname = COALESCE(excluded.odds_cname, races.odds_cname),
            updated_at = datetime('now')
        """
        defaults = {
            "venue_code": None,
            "kai": None,
            "day": None,
            "grade": None,
            "race_class_rank": None,
            "age_category": None,
            "weight_rule": None,
            "surface": None,
            "distance": None,
            "direction": None,
            "weather": None,
            "track_condition": None,
            "prize_1st_man": None,
            "field_size": None,
            "race_cname": None,
            "odds_cname": None,
        }
        payload = {**defaults, **race}
        with self.connect() as conn:
            conn.execute(sql, payload)

    def upsert_win5_legs(self, legs: Iterable[dict[str, Any]]) -> None:
        sql = """
        INSERT INTO win5_legs (
            event_id, leg_no, race_id, race_cname, post_time,
            winner_horse_no, winner_horse_nos, winner_horse_name,
            winner_popularity, remaining_tickets
        ) VALUES (
            :event_id, :leg_no, :race_id, :race_cname, :post_time,
            :winner_horse_no, :winner_horse_nos, :winner_horse_name,
            :winner_popularity, :remaining_tickets
        )
        ON CONFLICT(event_id, leg_no) DO UPDATE SET
            race_id = excluded.race_id,
            race_cname = COALESCE(excluded.race_cname, win5_legs.race_cname),
            post_time = COALESCE(excluded.post_time, win5_legs.post_time),
            winner_horse_no = COALESCE(excluded.winner_horse_no, win5_legs.winner_horse_no),
            winner_horse_nos = COALESCE(excluded.winner_horse_nos, win5_legs.winner_horse_nos),
            winner_horse_name = COALESCE(excluded.winner_horse_name, win5_legs.winner_horse_name),
            winner_popularity = COALESCE(excluded.winner_popularity, win5_legs.winner_popularity),
            remaining_tickets = COALESCE(excluded.remaining_tickets, win5_legs.remaining_tickets)
        """
        defaults = {
            "race_cname": None,
            "post_time": None,
            "winner_horse_no": None,
            "winner_horse_nos": None,
            "winner_horse_name": None,
            "winner_popularity": None,
            "remaining_tickets": None,
        }
        rows = [{**defaults, **leg} for leg in legs]
        with self.connect() as conn:
            conn.executemany(sql, rows)

    def upsert_entries(self, entries: Iterable[dict[str, Any]]) -> None:
        sql = """
        INSERT INTO entries (
            race_id, horse_no, bracket, horse_id, horse_name, horse_cname,
            sex, age, burden_weight, jockey_id, jockey_name, trainer_id, trainer_name,
            horse_weight, horse_weight_diff, win_odds, place_odds_min, place_odds_max,
            popularity, finish_pos, finish_status, finish_time_sec, margin_text,
            corner_positions, last_3f, post_race_rating
        ) VALUES (
            :race_id, :horse_no, :bracket, :horse_id, :horse_name, :horse_cname,
            :sex, :age, :burden_weight, :jockey_id, :jockey_name, :trainer_id, :trainer_name,
            :horse_weight, :horse_weight_diff, :win_odds, :place_odds_min, :place_odds_max,
            :popularity, :finish_pos, :finish_status, :finish_time_sec, :margin_text,
            :corner_positions, :last_3f, :post_race_rating
        )
        ON CONFLICT(race_id, horse_no) DO UPDATE SET
            bracket = COALESCE(excluded.bracket, entries.bracket),
            horse_id = COALESCE(excluded.horse_id, entries.horse_id),
            horse_name = excluded.horse_name,
            horse_cname = COALESCE(excluded.horse_cname, entries.horse_cname),
            sex = COALESCE(excluded.sex, entries.sex),
            age = COALESCE(excluded.age, entries.age),
            burden_weight = COALESCE(excluded.burden_weight, entries.burden_weight),
            jockey_id = COALESCE(excluded.jockey_id, entries.jockey_id),
            jockey_name = COALESCE(excluded.jockey_name, entries.jockey_name),
            trainer_id = COALESCE(excluded.trainer_id, entries.trainer_id),
            trainer_name = COALESCE(excluded.trainer_name, entries.trainer_name),
            horse_weight = COALESCE(excluded.horse_weight, entries.horse_weight),
            horse_weight_diff = COALESCE(excluded.horse_weight_diff, entries.horse_weight_diff),
            win_odds = COALESCE(excluded.win_odds, entries.win_odds),
            place_odds_min = COALESCE(excluded.place_odds_min, entries.place_odds_min),
            place_odds_max = COALESCE(excluded.place_odds_max, entries.place_odds_max),
            popularity = COALESCE(excluded.popularity, entries.popularity),
            finish_pos = COALESCE(excluded.finish_pos, entries.finish_pos),
            finish_status = excluded.finish_status,
            finish_time_sec = COALESCE(excluded.finish_time_sec, entries.finish_time_sec),
            margin_text = COALESCE(excluded.margin_text, entries.margin_text),
            corner_positions = COALESCE(excluded.corner_positions, entries.corner_positions),
            last_3f = COALESCE(excluded.last_3f, entries.last_3f),
            post_race_rating = COALESCE(excluded.post_race_rating, entries.post_race_rating)
        """
        defaults = {
            "bracket": None,
            "horse_id": None,
            "horse_cname": None,
            "sex": None,
            "age": None,
            "burden_weight": None,
            "jockey_id": None,
            "jockey_name": None,
            "trainer_id": None,
            "trainer_name": None,
            "horse_weight": None,
            "horse_weight_diff": None,
            "win_odds": None,
            "place_odds_min": None,
            "place_odds_max": None,
            "popularity": None,
            "finish_pos": None,
            "finish_status": "OK",
            "finish_time_sec": None,
            "margin_text": None,
            "corner_positions": None,
            "last_3f": None,
            "post_race_rating": None,
        }
        rows = [{**defaults, **e} for e in entries]
        with self.connect() as conn:
            conn.executemany(sql, rows)

    def update_entry_odds(self, race_id: str, odds_rows: Iterable[dict[str, Any]]) -> None:
        sql = """
        UPDATE entries
        SET win_odds = :win_odds,
            place_odds_min = :place_odds_min,
            place_odds_max = :place_odds_max
        WHERE race_id = :race_id AND horse_no = :horse_no
        """
        payload = [{**r, "race_id": race_id} for r in odds_rows]
        with self.connect() as conn:
            conn.executemany(sql, payload)

    def upsert_horse_profile(
        self,
        horse_id: str,
        horse_name: str | None,
        horse_cname: str | None,
        sire_name: str | None,
        dam_name: str | None,
        past_races: Iterable[dict[str, Any]],
    ) -> None:
        horse_sql = """
        INSERT INTO horses (horse_id, horse_name, horse_cname, sire_name, dam_name, history_fetched_at)
        VALUES (?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(horse_id) DO UPDATE SET
            horse_name = COALESCE(excluded.horse_name, horses.horse_name),
            horse_cname = COALESCE(excluded.horse_cname, horses.horse_cname),
            sire_name = COALESCE(excluded.sire_name, horses.sire_name),
            dam_name = COALESCE(excluded.dam_name, horses.dam_name),
            history_fetched_at = datetime('now')
        """
        past_sql = """
        INSERT INTO horse_past_races (
            horse_id, race_date, venue_name, race_name, surface, distance,
            track_condition, field_size, popularity, finish_pos, jockey_name,
            burden_weight, horse_weight, finish_time_sec, corner_positions, last_3f, rating
        ) VALUES (
            :horse_id, :race_date, :venue_name, :race_name, :surface, :distance,
            :track_condition, :field_size, :popularity, :finish_pos, :jockey_name,
            :burden_weight, :horse_weight, :finish_time_sec, :corner_positions, :last_3f, :rating
        )
        ON CONFLICT(horse_id, race_date, race_name) DO UPDATE SET
            venue_name = COALESCE(excluded.venue_name, horse_past_races.venue_name),
            surface = COALESCE(excluded.surface, horse_past_races.surface),
            distance = COALESCE(excluded.distance, horse_past_races.distance),
            track_condition = COALESCE(excluded.track_condition, horse_past_races.track_condition),
            field_size = COALESCE(excluded.field_size, horse_past_races.field_size),
            popularity = COALESCE(excluded.popularity, horse_past_races.popularity),
            finish_pos = COALESCE(excluded.finish_pos, horse_past_races.finish_pos),
            jockey_name = COALESCE(excluded.jockey_name, horse_past_races.jockey_name),
            burden_weight = COALESCE(excluded.burden_weight, horse_past_races.burden_weight),
            horse_weight = COALESCE(excluded.horse_weight, horse_past_races.horse_weight),
            finish_time_sec = COALESCE(excluded.finish_time_sec, horse_past_races.finish_time_sec),
            corner_positions = COALESCE(excluded.corner_positions, horse_past_races.corner_positions),
            last_3f = COALESCE(excluded.last_3f, horse_past_races.last_3f),
            rating = COALESCE(excluded.rating, horse_past_races.rating)
        """
        defaults = {
            "venue_name": None,
            "surface": None,
            "distance": None,
            "track_condition": None,
            "field_size": None,
            "popularity": None,
            "finish_pos": None,
            "jockey_name": None,
            "burden_weight": None,
            "horse_weight": None,
            "finish_time_sec": None,
            "corner_positions": None,
            "last_3f": None,
            "rating": None,
        }
        rows = [{**defaults, **r, "horse_id": horse_id} for r in past_races]
        with self.connect() as conn:
            conn.execute(horse_sql, (horse_id, horse_name, horse_cname, sire_name, dam_name))
            if rows:
                conn.executemany(past_sql, rows)

    def upsert_horse_profiles_batch(
        self,
        batch: Iterable[tuple[str, str | None, str | None, str | None, str | None, list[dict[str, Any]]]],
    ) -> None:
        """Upsert multiple horse profiles & their career past races inside a single transaction."""
        horse_sql = """
        INSERT INTO horses (horse_id, horse_name, horse_cname, sire_name, dam_name, history_fetched_at)
        VALUES (?, ?, ?, ?, ?, datetime('now'))
        ON CONFLICT(horse_id) DO UPDATE SET
            horse_name = COALESCE(excluded.horse_name, horses.horse_name),
            horse_cname = COALESCE(excluded.horse_cname, horses.horse_cname),
            sire_name = COALESCE(excluded.sire_name, horses.sire_name),
            dam_name = COALESCE(excluded.dam_name, horses.dam_name),
            history_fetched_at = datetime('now')
        """
        past_sql = """
        INSERT INTO horse_past_races (
            horse_id, race_date, venue_name, race_name, surface, distance,
            track_condition, field_size, popularity, finish_pos, jockey_name,
            burden_weight, horse_weight, finish_time_sec, corner_positions, last_3f, rating
        ) VALUES (
            :horse_id, :race_date, :venue_name, :race_name, :surface, :distance,
            :track_condition, :field_size, :popularity, :finish_pos, :jockey_name,
            :burden_weight, :horse_weight, :finish_time_sec, :corner_positions, :last_3f, :rating
        )
        ON CONFLICT(horse_id, race_date, race_name) DO UPDATE SET
            venue_name = COALESCE(excluded.venue_name, horse_past_races.venue_name),
            surface = COALESCE(excluded.surface, horse_past_races.surface),
            distance = COALESCE(excluded.distance, horse_past_races.distance),
            track_condition = COALESCE(excluded.track_condition, horse_past_races.track_condition),
            field_size = COALESCE(excluded.field_size, horse_past_races.field_size),
            popularity = COALESCE(excluded.popularity, horse_past_races.popularity),
            finish_pos = COALESCE(excluded.finish_pos, horse_past_races.finish_pos),
            jockey_name = COALESCE(excluded.jockey_name, horse_past_races.jockey_name),
            burden_weight = COALESCE(excluded.burden_weight, horse_past_races.burden_weight),
            horse_weight = COALESCE(excluded.horse_weight, horse_past_races.horse_weight),
            finish_time_sec = COALESCE(excluded.finish_time_sec, horse_past_races.finish_time_sec),
            corner_positions = COALESCE(excluded.corner_positions, horse_past_races.corner_positions),
            last_3f = COALESCE(excluded.last_3f, horse_past_races.last_3f),
            rating = COALESCE(excluded.rating, horse_past_races.rating)
        """
        defaults = {
            "venue_name": None,
            "surface": None,
            "distance": None,
            "track_condition": None,
            "field_size": None,
            "popularity": None,
            "finish_pos": None,
            "jockey_name": None,
            "burden_weight": None,
            "horse_weight": None,
            "finish_time_sec": None,
            "corner_positions": None,
            "last_3f": None,
            "rating": None,
        }
        horse_tuples = []
        past_rows = []
        for horse_id, horse_name, horse_cname, sire_name, dam_name, past_races in batch:
            horse_tuples.append((horse_id, horse_name, horse_cname, sire_name, dam_name))
            for r in past_races:
                past_rows.append({**defaults, **r, "horse_id": horse_id})
        with self.connect() as conn:
            if horse_tuples:
                conn.executemany(horse_sql, horse_tuples)
            if past_rows:
                conn.executemany(past_sql, past_rows)

    def save_backtest_run(
        self,
        run_id: str,
        model_version: str,
        budget_yen: int,
        num_events: int,
        metrics: dict[str, Any],
        event_rows: Iterable[dict[str, Any]],
    ) -> None:
        run_sql = """
        INSERT INTO backtest_runs (run_id, model_version, budget_yen, num_events, metrics_json)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            model_version = excluded.model_version,
            budget_yen = excluded.budget_yen,
            num_events = excluded.num_events,
            metrics_json = excluded.metrics_json,
            created_at = datetime('now')
        """
        ev_sql = """
        INSERT INTO backtest_event_results (
            run_id, event_id, strategy, formation_shape, num_tickets, cost_yen,
            predicted_hit_prob, expected_value, legs_hit, is_win5_hit, actual_payout_yen, picks_json
        ) VALUES (
            :run_id, :event_id, :strategy, :formation_shape, :num_tickets, :cost_yen,
            :predicted_hit_prob, :expected_value, :legs_hit, :is_win5_hit, :actual_payout_yen, :picks_json
        )
        ON CONFLICT(run_id, event_id, strategy) DO UPDATE SET
            formation_shape = excluded.formation_shape,
            num_tickets = excluded.num_tickets,
            cost_yen = excluded.cost_yen,
            predicted_hit_prob = excluded.predicted_hit_prob,
            expected_value = excluded.expected_value,
            legs_hit = excluded.legs_hit,
            is_win5_hit = excluded.is_win5_hit,
            actual_payout_yen = excluded.actual_payout_yen,
            picks_json = excluded.picks_json
        """
        rows = [
            {
                **r,
                "run_id": run_id,
                "picks_json": r["picks_json"]
                if isinstance(r["picks_json"], str)
                else json.dumps(r["picks_json"], ensure_ascii=False),
            }
            for r in event_rows
        ]
        with self.connect() as conn:
            conn.execute(
                run_sql,
                (run_id, model_version, budget_yen, num_events, json.dumps(metrics, ensure_ascii=False)),
            )
            if rows:
                conn.executemany(ev_sql, rows)

    def upsert_live_record(self, record: dict[str, Any]) -> None:
        """Non-destructive upsert of weekly live betting results."""
        sql = """
        INSERT INTO live_records (
            record_id, event_id, event_date, strategy, formation_shape,
            num_tickets, cost_yen, legs_hit, is_win5_hit, payout_yen, dry_run, notes
        ) VALUES (
            :record_id, :event_id, :event_date, :strategy, :formation_shape,
            :num_tickets, :cost_yen, :legs_hit, :is_win5_hit, :payout_yen, :dry_run, :notes
        )
        ON CONFLICT(record_id) DO UPDATE SET
            legs_hit = COALESCE(excluded.legs_hit, live_records.legs_hit),
            is_win5_hit = COALESCE(excluded.is_win5_hit, live_records.is_win5_hit),
            payout_yen = CASE WHEN excluded.payout_yen > 0 THEN excluded.payout_yen ELSE live_records.payout_yen END,
            notes = COALESCE(excluded.notes, live_records.notes),
            updated_at = datetime('now')
        """
        defaults = {
            "legs_hit": None,
            "is_win5_hit": None,
            "payout_yen": 0,
            "dry_run": 1,
            "notes": None,
        }
        payload = {**defaults, **record}
        with self.connect() as conn:
            conn.execute(sql, payload)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def get_existing_event_ids(self, finished_only: bool = False) -> set[str]:
        sql = (
            "SELECT event_id FROM win5_events WHERE status = 'finished'"
            if finished_only
            else "SELECT event_id FROM win5_events"
        )
        with self.connect() as conn:
            rows = conn.execute(sql).fetchall()
        return {r["event_id"] for r in rows}

    def get_finished_event_ids(self) -> set[str]:
        """Return event_ids that already have finalized official results (`status = 'finished'`)."""
        return self.get_existing_event_ids(finished_only=True)

    def get_event_status(self, event_id: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT status FROM win5_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return str(row["status"]) if row else None

    def get_event_first_post_time(self, event_id: str) -> str | None:
        """Return WIN1 (leg_no=1) post_time (HH:MM) for an event if stored in DB."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT post_time FROM win5_legs WHERE event_id = ? AND leg_no = 1",
                (event_id,),
            ).fetchone()
        if not row or not row["post_time"]:
            return None
        return str(row["post_time"]).strip() or None

    def get_race_entry_odds(self, race_id: str) -> dict[str, dict[str, Any]]:
        """Return existing stored odds keyed by horse_id so draw-number changes never misalign odds."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT horse_id, win_odds, place_odds_min, place_odds_max, popularity
                FROM entries
                WHERE race_id = ? AND horse_id IS NOT NULL AND horse_id != ''
                """,
                (race_id,),
            ).fetchall()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            if r["win_odds"] is not None:
                out[str(r["horse_id"])] = {
                    "win_odds": float(r["win_odds"]),
                    "place_odds_min": float(r["place_odds_min"]) if r["place_odds_min"] is not None else None,
                    "place_odds_max": float(r["place_odds_max"]) if r["place_odds_max"] is not None else None,
                    "popularity": int(r["popularity"]) if r["popularity"] is not None else None,
                }
        return out

    def get_scratched_entries_for_event(self, event_id: str) -> dict[str, list[dict[str, Any]]]:
        """Return scratched/excluded entries keyed by race_id for UI display."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    e.race_id,
                    e.horse_no,
                    e.bracket,
                    e.horse_id,
                    e.horse_name,
                    e.jockey_name,
                    e.finish_status
                FROM win5_legs l
                JOIN entries e ON e.race_id = l.race_id
                WHERE l.event_id = ?
                  AND e.finish_status IN ('取消', '除外')
                ORDER BY e.race_id ASC, e.horse_no ASC
                """,
                (event_id,),
            ).fetchall()
        out: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            rid = str(r["race_id"])
            out.setdefault(rid, []).append(
                {
                    "horse_no": int(r["horse_no"]),
                    "bracket": int(r["bracket"]) if r["bracket"] is not None else None,
                    "horse_id": str(r["horse_id"] or ""),
                    "horse_name": str(r["horse_name"] or ""),
                    "jockey_name": str(r["jockey_name"] or ""),
                    "finish_status": str(r["finish_status"] or "取消"),
                }
            )
        return out

    def replace_race_entries(self, race_id: str, entries: Iterable[dict[str, Any]]) -> None:
        """Replace all entries for an upcoming race cleanly (prevents pre-draw vs post-draw collisions)."""
        with self.connect() as conn:
            conn.execute("DELETE FROM entries WHERE race_id = ?", (race_id,))
        self.upsert_entries(entries)

    def get_existing_race_ids(self) -> set[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT race_id FROM races").fetchall()
        return {r["race_id"] for r in rows}

    def get_unfetched_horses(self) -> list[tuple[str, str]]:
        sql = """
        SELECT DISTINCT e.horse_id, e.horse_cname
        FROM entries e
        LEFT JOIN horses h ON h.horse_id = e.horse_id
        WHERE e.horse_id IS NOT NULL
          AND e.horse_cname IS NOT NULL
          AND (h.history_fetched_at IS NULL)
        """
        with self.connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [(r["horse_id"], r["horse_cname"]) for r in rows]

    def load_win5_dataset(
        self,
        include_upcoming: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load (events_df, entries_with_races_df, horse_past_races_df) for modeling & prediction.

        When `include_upcoming=False` (default for walk-forward backtesting), only
        `status = 'finished'` events are loaded. When `include_upcoming=True`, both
        historical finished events and upcoming WIN5 events are returned.
        """
        status_clause = "" if include_upcoming else "WHERE status = 'finished'"
        ev_status_clause = "" if include_upcoming else "WHERE ev.status = 'finished'"
        with self.connect() as conn:
            events_df = pd.read_sql_query(
                f"""
                SELECT * FROM win5_events
                {status_clause}
                ORDER BY event_date ASC, event_id ASC
                """,
                conn,
            )
            entries_df = pd.read_sql_query(
                f"""
                SELECT
                    l.event_id,
                    ev.event_date,
                    ev.status AS event_status,
                    l.leg_no,
                    l.post_time,
                    l.winner_horse_no AS leg_winner_horse_no,
                    l.winner_horse_nos AS leg_winner_horse_nos,
                    l.remaining_tickets,
                    r.race_id,
                    r.race_date,
                    r.venue_code,
                    r.venue_name,
                    r.kai,
                    r.day,
                    r.race_no,
                    r.race_name,
                    r.grade,
                    r.race_class_rank,
                    r.age_category,
                    r.weight_rule,
                    r.surface,
                    r.distance,
                    r.direction,
                    r.weather,
                    r.track_condition,
                    r.prize_1st_man,
                    r.field_size,
                    e.horse_no,
                    e.bracket,
                    e.horse_id,
                    e.horse_name,
                    e.sex,
                    e.age,
                    e.burden_weight,
                    e.jockey_id,
                    e.jockey_name,
                    e.trainer_id,
                    e.trainer_name,
                    e.horse_weight,
                    e.horse_weight_diff,
                    e.win_odds,
                    e.place_odds_min,
                    e.place_odds_max,
                    e.popularity,
                    e.finish_pos,
                    e.finish_status,
                    e.corner_positions,
                    e.last_3f
                FROM win5_legs l
                JOIN win5_events ev ON ev.event_id = l.event_id
                JOIN races r ON r.race_id = l.race_id
                JOIN entries e ON e.race_id = r.race_id
                {ev_status_clause}
                ORDER BY ev.event_date ASC, l.event_id ASC, l.leg_no ASC, e.horse_no ASC
                """,
                conn,
            )
            past_df = pd.read_sql_query(
                """
                SELECT
                    horse_id, race_date, venue_name, race_name, surface, distance,
                    track_condition, field_size, popularity, finish_pos,
                    jockey_name, burden_weight, horse_weight, finish_time_sec,
                    corner_positions, last_3f, rating
                FROM horse_past_races
                ORDER BY horse_id ASC, race_date ASC
                """,
                conn,
            )
        return events_df, entries_df, past_df

    def get_summary_counts(self) -> dict[str, int]:
        tables = [
            "win5_events",
            "win5_legs",
            "races",
            "entries",
            "horses",
            "horse_past_races",
            "backtest_runs",
            "live_records",
        ]
        counts: dict[str, int] = {}
        with self.connect() as conn:
            for t in tables:
                counts[t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
        return counts


def pack_db_gzip(db_path: str | Path, gz_path: str | Path) -> Path:
    """Safely backup and gzip-compress the SQLite DB for GitHub Release (db-seed)."""
    src = Path(db_path)
    dst = Path(gz_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_backup = dst.with_suffix(".tmp.db")
    try:
        src_conn = sqlite3.connect(str(src))
        dst_conn = sqlite3.connect(str(tmp_backup))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        with tmp_backup.open("rb") as f_in, gzip.open(dst, "wb", compresslevel=9) as f_out:
            shutil.copyfileobj(f_in, f_out)
    finally:
        if tmp_backup.exists():
            tmp_backup.unlink()
    return dst


def unpack_db_gzip(gz_path: str | Path, db_path: str | Path) -> Path:
    """Restore a SQLite DB from a gzipped seed (.db.gz)."""
    src = Path(gz_path)
    dst = Path(db_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as f_in, dst.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return dst
