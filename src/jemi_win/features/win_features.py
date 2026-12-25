"""Leakage-free 1st-place (WIN) specialized feature engineering for JRA WIN5.

Design principles:
1. STRICT TEMPORAL ISOLATION: Every historical statistic for horse, jockey,
   trainer, and running style is computed using ONLY races with
   `past_race_date < target_race_date`.
2. WINNING-OUT SEPARATION: Explicitly separates "zen-sen-man" (horses that place
   2nd-3rd frequently without winning) from true finishers via
   `horse_win_conversion_index = (wins + a) / (top3 + b)` and market
   `win_to_place_odds_ratio`.
3. PACE & FIELD INTERACTION: Derives each runner's historical running style from
   PRIOR corner passing orders and computes race-level pace pressure
   (`race_front_runner_count`, `pace_front_advantage`, `pace_closer_advantage`).
4. RACE-RELATIVE CONTEXT: Adds within-race Z-scores so tree splits evaluate how
   much better a horse finishes relative to *today's* opponents.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

# Post-race columns that MUST NEVER appear in model input features
LEAKAGE_FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "finish_pos",
        "finish_status",
        "finish_time_sec",
        "margin_text",
        "corner_positions",
        "last_3f",
        "post_race_rating",
        "target_win",
        "leg_winner_horse_no",
        "leg_winner_horse_nos",
        "remaining_tickets",
    }
)

FEATURE_COLUMNS: list[str] = [
    # --- Horse winning-out & career stats (strictly past) ---
    "horse_career_starts",
    "horse_career_wins",
    "horse_win_rate",
    "horse_place_rate",
    "horse_second_third_rate",
    "horse_win_conversion_index",
    "horse_recent3_win_rate",
    "horse_recent5_win_rate",
    "horse_recent5_win_conversion",
    "horse_win_streak",
    "horse_last_was_win",
    "horse_last_finish_pct",
    "horse_last_pop_overperf",
    "horse_days_since_last",
    "horse_surface_win_rate",
    "horse_surface_win_conversion",
    "horse_venue_win_rate",
    "horse_dist_band_win_rate",
    "horse_going_win_rate",
    "horse_best_past_rating",
    "horse_last_past_rating",
    "horse_rating_missing",
    "horse_dist_change",
    # --- Jockey & Trainer win-aggressiveness (strictly past) ---
    "jockey_win_rate",
    "jockey_win_conversion",
    "jockey_venue_win_rate",
    "jockey_stakes_win_rate",
    "trainer_win_rate",
    "trainer_win_conversion",
    "jockey_continuity",
    # --- Pace & running style suitability (from PRIOR races only) ---
    "horse_prior_early_pos_pct",
    "horse_prior_closing_gain",
    "horse_prior_last3f_rank_pct",
    "race_front_runner_count",
    "race_front_runner_ratio",
    "pace_front_advantage",
    "pace_closer_advantage",
    # --- Current race pre-post conditions & market structure ---
    "log_win_odds",
    "market_implied_prob",
    "win_to_place_odds_ratio",
    "odds_rank_pct",
    "log_odds_gap_to_fav",
    "field_size",
    "distance",
    "is_turf",
    "is_handicap",
    "is_soft_going",
    "race_class_rank",
    "prize_1st_man",
    "bracket_pct",
    "horse_no_pct",
    "age",
    "is_mare",
    "is_gelding",
    "burden_weight",
    "burden_diff_from_mean",
    "horse_weight",
    "horse_weight_diff",
    # --- Within-race relative Z-scores ---
    "horse_win_rate_z",
    "horse_win_conversion_z",
    "horse_recent5_win_rate_z",
    "jockey_win_rate_z",
    "horse_best_past_rating_z",
]

# Direct market odds columns (kept out of the fundamental ability booster so
# the AI learns 100% pure 1st-place racing ability before log-linear market blending)
MARKET_PRICE_COLUMNS: frozenset[str] = frozenset(
    {
        "log_win_odds",
        "market_implied_prob",
        "win_to_place_odds_ratio",
        "odds_rank_pct",
        "log_odds_gap_to_fav",
    }
)

FUNDAMENTAL_FEATURE_COLUMNS: list[str] = [
    c for c in FEATURE_COLUMNS if c not in MARKET_PRICE_COLUMNS
]


def _parse_iso_date(d: str | None) -> date | None:
    if not d or not isinstance(d, str):
        return None
    try:
        return date.fromisoformat(d[:10])
    except ValueError:
        return None


def _going_bucket(track_condition: str | None) -> str:
    if not isinstance(track_condition, str) or not track_condition.strip():
        return "good"
    return "soft" if any(k in track_condition for k in ("稍", "重", "不良")) else "good"


def _parse_early_corner_pos(corner_positions: str | None, field_size: int | None) -> float | None:
    if not corner_positions or not isinstance(corner_positions, str):
        return None
    parts = [int(x) for x in corner_positions.split("-") if x.strip().isdigit()]
    if not parts:
        return None
    n = max(2, int(field_size or 14))
    # Average of first 1-2 corners normalized to [0, 1] (0 = front-runner, 1 = deep closer)
    early = float(np.mean(parts[:2]))
    return float(np.clip((early - 1.0) / (n - 1.0), 0.0, 1.0))


def _smoothed_rate(hits: float, total: float, prior_hits: float, prior_total: float) -> float:
    return (hits + prior_hits) / (total + prior_total)


def _normalize_jockey_name(name: str | None) -> str:
    if not name or not isinstance(name, str):
        return ""
    s = name.replace(" ", "").replace("\u3000", "").strip()
    # Strip leading foreign jockey initials/dots e.g. "C.ルメール" or "Ｃ．ルメール" -> "ルメール"
    import re
    s = re.sub(r"^[A-Za-zＡ-Ｚ][\.．・]+", "", s)
    return s


def _jockey_names_match(name_a: str | None, name_b: str | None) -> bool:
    """Return True if two jockey names match exactly or by prefix/surname (len >= 2)."""
    na = _normalize_jockey_name(name_a)
    nb = _normalize_jockey_name(name_b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if len(na) >= 2 and len(nb) >= 2:
        return na.startswith(nb) or nb.startswith(na)
    return False


def build_win_feature_table(
    entries_df: pd.DataFrame,
    past_races_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build leakage-free 1st-place feature matrix aligned 1-to-1 with active runners.

    Args:
        entries_df: Race entries joined with race metadata (must contain `race_id`,
            `race_date`, `horse_no`, `horse_id`, `win_odds`, etc.).
        past_races_df: Optional career past races table (`horse_past_races`).

    Returns:
        DataFrame with identifier columns, `target_win` (1 if finish_pos==1 else 0),
        and all `FEATURE_COLUMNS`.
    """
    if entries_df.empty:
        return pd.DataFrame()

    df = entries_df.copy()
    # Keep only horses that actually started (or are upcoming); exclude scratches/exclusions
    if "finish_status" in df.columns:
        df = df[~df["finish_status"].isin(["取消", "除外"])].copy()

    df["race_date"] = df["race_date"].astype(str)
    df = df.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)

    # Index horse past races by horse_id (sorted chronologically)
    past_by_horse: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if past_races_df is not None and not past_races_df.empty:
        p_sorted = past_races_df.sort_values(["horse_id", "race_date"])
        for row in p_sorted.to_dict("records"):
            hid = row.get("horse_id")
            if hid:
                past_by_horse[str(hid)].append(row)

    # Running temporal accumulators updated ONLY AFTER an entire race_date finishes
    # (guarantees zero same-day or future leakage!)
    jockey_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"starts": 0.0, "wins": 0.0, "top3": 0.0})
    jockey_venue_stats: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: {"starts": 0.0, "wins": 0.0})
    jockey_stakes_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"starts": 0.0, "wins": 0.0})
    trainer_stats: dict[str, dict[str, float]] = defaultdict(lambda: {"starts": 0.0, "wins": 0.0, "top3": 0.0})
    # Running-style history from previously observed JRA entries (corner_positions & last_3f)
    horse_style_hist: dict[str, list[dict[str, float]]] = defaultdict(list)
    # Fallback horse history from prior entries if horse_past_races isn't populated
    horse_entry_hist: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # Compute race-level last_3f rank percentiles for historical accumulation only
    race_last3f_pct: dict[tuple[str, int], float] = {}
    if "last_3f" in df.columns:
        for rid, grp in df.groupby("race_id", sort=False):
            valid = grp["last_3f"].dropna()
            if len(valid) >= 2:
                ranks = valid.rank(method="average", ascending=True)
                pcts = (ranks - 1.0) / max(1.0, len(valid) - 1.0)
                for idx, val in pcts.items():
                    race_last3f_pct[(str(rid), int(df.at[idx, "horse_no"]))] = float(val)

    feat_rows: list[dict[str, Any]] = []

    # Process strictly date by date so nothing from `race_date` can leak into `race_date`
    for cur_date, date_df in df.groupby("race_date", sort=True):
        cur_dt = _parse_iso_date(cur_date)

        # Pass 1: Compute per-horse pre-race features for every race on `cur_date`
        for race_id, race_df in date_df.groupby("race_id", sort=False):
            n_runners = int(len(race_df))
            field_size = int(race_df["field_size"].iloc[0]) if pd.notna(race_df["field_size"].iloc[0]) else n_runners
            field_size = max(2, field_size)

            surface = str(race_df["surface"].iloc[0]) if pd.notna(race_df["surface"].iloc[0]) else ""
            venue_name = str(race_df["venue_name"].iloc[0]) if pd.notna(race_df["venue_name"].iloc[0]) else ""
            distance = float(race_df["distance"].iloc[0]) if pd.notna(race_df["distance"].iloc[0]) else 1600.0
            going_bucket = _going_bucket(race_df["track_condition"].iloc[0])
            weight_rule = str(race_df["weight_rule"].iloc[0]) if pd.notna(race_df["weight_rule"].iloc[0]) else ""
            race_class_rank = float(race_df["race_class_rank"].iloc[0]) if pd.notna(race_df["race_class_rank"].iloc[0]) else 6.0
            prize_1st = float(race_df["prize_1st_man"].iloc[0]) if pd.notna(race_df["prize_1st_man"].iloc[0]) else 1800.0

            # Market implied probabilities from win_odds (overround removed)
            raw_odds = race_df["win_odds"].astype(float).replace([0.0, np.inf, -np.inf], np.nan)
            # Impute missing odds conservatively from popularity or uniform
            if raw_odds.isna().any():
                pop_fallback = race_df["popularity"].astype(float).fillna(field_size / 2.0) * 2.8
                raw_odds = raw_odds.fillna(pop_fallback).clip(lower=1.1)
            inv_odds = 1.0 / raw_odds.to_numpy(dtype=float)
            inv_sum = float(np.sum(inv_odds))
            market_probs = inv_odds / inv_sum if inv_sum > 0 else np.full(n_runners, 1.0 / n_runners)
            fav_odds = float(np.min(raw_odds))
            odds_ranks = pd.Series(raw_odds.to_numpy()).rank(method="average", ascending=True).to_numpy()
            mean_burden = float(race_df["burden_weight"].astype(float).dropna().mean()) if race_df["burden_weight"].notna().any() else 56.0

            race_rows_tmp: list[dict[str, Any]] = []
            for local_i, (_, row) in enumerate(race_df.iterrows()):
                hid = str(row["horse_id"]) if pd.notna(row.get("horse_id")) else ""
                jid = str(row["jockey_id"]) if pd.notna(row.get("jockey_id")) else str(row.get("jockey_name") or "")
                tid = str(row["trainer_id"]) if pd.notna(row.get("trainer_id")) else str(row.get("trainer_name") or "")

                # Strictly filter past races to `race_date < cur_date`
                raw_past = [p for p in past_by_horse.get(hid, []) if str(p["race_date"]) < cur_date]
                if not raw_past and hid in horse_entry_hist:
                    raw_past = [p for p in horse_entry_hist[hid] if str(p["race_date"]) < cur_date]
                # Keep only valid numeric finish_pos (pandas converts NULL to float NaN)
                past = [
                    p
                    for p in raw_past
                    if pd.notna(p.get("finish_pos")) and 1 <= int(p["finish_pos"]) <= 28
                ]

                starts = len(past)
                wins = sum(1 for p in past if int(p["finish_pos"]) == 1)
                top3 = sum(1 for p in past if int(p["finish_pos"]) <= 3)
                sec_third = top3 - wins

                # Smoothed rates (prior win ~ 1/12 = 0.083, prior place ~ 3/12 = 0.25)
                win_rate = _smoothed_rate(wins, starts, 0.5, 6.0)
                place_rate = _smoothed_rate(top3, starts, 1.5, 6.0)
                sec_third_rate = _smoothed_rate(sec_third, starts, 1.0, 6.0)
                # Core WIN5 winning-out index: fraction of top-3 finishes that are 1st!
                win_conv = _smoothed_rate(wins, top3, 0.33, 1.0)

                recent3 = past[-3:]
                recent5 = past[-5:]
                r3_wins = sum(1 for p in recent3 if int(p["finish_pos"]) == 1)
                r5_wins = sum(1 for p in recent5 if int(p["finish_pos"]) == 1)
                r5_top3 = sum(1 for p in recent5 if int(p["finish_pos"]) <= 3)
                recent3_wr = _smoothed_rate(r3_wins, len(recent3), 0.25, 3.0)
                recent5_wr = _smoothed_rate(r5_wins, len(recent5), 0.4, 5.0)
                recent5_wc = _smoothed_rate(r5_wins, r5_top3, 0.33, 1.0)

                # Consecutive win streak ending at last race
                win_streak = 0
                for p in reversed(past):
                    if int(p["finish_pos"]) == 1:
                        win_streak += 1
                    else:
                        break

                last_was_win = 1.0 if (past and int(past[-1]["finish_pos"]) == 1) else 0.0
                if past:
                    lp = past[-1]
                    lp_fs = max(2, int(lp["field_size"])) if pd.notna(lp.get("field_size")) else 14
                    last_finish_pct = float(np.clip((int(lp["finish_pos"]) - 1.0) / (lp_fs - 1.0), 0.0, 1.0))
                    lp_pop = lp.get("popularity")
                    last_pop_overperf = (
                        float(int(lp_pop) - int(lp["finish_pos"])) if pd.notna(lp_pop) else 0.0
                    )
                    lp_dt = _parse_iso_date(str(lp["race_date"]))
                    days_since_last = float((cur_dt - lp_dt).days) if (cur_dt and lp_dt) else 42.0
                    days_since_last = float(np.clip(days_since_last, 5.0, 365.0))
                    lp_dist = lp.get("distance")
                    dist_change = float(distance - float(lp_dist)) if pd.notna(lp_dist) else 0.0
                    lp_jid = str(lp.get("jockey_id") or "") if pd.notna(lp.get("jockey_id")) else ""
                    cur_jid = str(row.get("jockey_id") or "") if pd.notna(row.get("jockey_id")) else ""
                    if lp_jid and cur_jid:
                        jockey_cont = 1.0 if lp_jid == cur_jid else 0.0
                    else:
                        jockey_cont = 1.0 if _jockey_names_match(
                            str(lp["jockey_name"]) if pd.notna(lp.get("jockey_name")) else None,
                            str(row["jockey_name"]) if pd.notna(row.get("jockey_name")) else None,
                        ) else 0.0
                else:
                    last_finish_pct = 0.5
                    last_pop_overperf = 0.0
                    days_since_last = 45.0
                    dist_change = 0.0
                    jockey_cont = 0.0

                # Condition-specific win rates (strictly past)
                surf_past = [p for p in past if p.get("surface") == surface]
                surf_w = sum(1 for p in surf_past if int(p["finish_pos"]) == 1)
                surf_t3 = sum(1 for p in surf_past if int(p["finish_pos"]) <= 3)
                surf_wr = _smoothed_rate(surf_w, len(surf_past), 0.35, 4.0)
                surf_wc = _smoothed_rate(surf_w, surf_t3, 0.33, 1.0)

                ven_past = [p for p in past if p.get("venue_name") == venue_name]
                ven_wr = _smoothed_rate(
                    sum(1 for p in ven_past if int(p["finish_pos"]) == 1),
                    len(ven_past),
                    0.3,
                    3.5,
                )

                dist_past = [
                    p for p in past
                    if pd.notna(p.get("distance")) and abs(float(p["distance"]) - distance) <= 200.0
                ]
                dist_wr = _smoothed_rate(
                    sum(1 for p in dist_past if int(p["finish_pos"]) == 1),
                    len(dist_past),
                    0.35,
                    4.0,
                )

                go_past = [
                    p for p in past
                    if _going_bucket(str(p["track_condition"]) if pd.notna(p.get("track_condition")) else None) == going_bucket
                ]
                go_wr = _smoothed_rate(
                    sum(1 for p in go_past if int(p["finish_pos"]) == 1),
                    len(go_past),
                    0.3,
                    3.5,
                )

                # Past JRA official ratings (ONLY past races, never current race!)
                past_ratings = [float(p["rating"]) for p in past if pd.notna(p.get("rating")) and float(p["rating"]) > 0]
                if past_ratings:
                    best_past_rt = float(max(past_ratings))
                    last_past_rt = float(past_ratings[-1])
                    rating_missing = 0.0
                else:
                    # Impute from race class tier & horse's past finish percentile instead of constant 95.0
                    if past:
                        fp_pcts = [
                            float(np.clip((int(p["finish_pos"]) - 1.0) / max(1.0, float(p["field_size"]) - 1.0 if pd.notna(p.get("field_size")) else 13.0), 0.0, 1.0))
                            for p in past[-5:]
                        ]
                        avg_fp_pct = float(np.mean(fp_pcts))
                    else:
                        avg_fp_pct = 0.5
                    imputed_rt = float(np.clip(80.0 + 3.0 * race_class_rank + 6.0 * (1.0 - avg_fp_pct), 75.0, 120.0))
                    best_past_rt = imputed_rt
                    last_past_rt = imputed_rt
                    rating_missing = 1.0

                # Jockey & Trainer strictly-past statistics
                js = jockey_stats[jid]
                j_wr = _smoothed_rate(js["wins"], js["starts"], 1.5, 18.0)
                j_wc = _smoothed_rate(js["wins"], js["top3"], 1.0, 3.0)
                jvs = jockey_venue_stats[(jid, venue_name)]
                j_v_wr = _smoothed_rate(jvs["wins"], jvs["starts"], 0.8, 10.0)
                jss = jockey_stakes_stats[jid]
                j_st_wr = _smoothed_rate(jss["wins"], jss["starts"], 1.0, 12.0)

                ts = trainer_stats[tid]
                t_wr = _smoothed_rate(ts["wins"], ts["starts"], 1.5, 18.0)
                t_wc = _smoothed_rate(ts["wins"], ts["top3"], 1.0, 3.0)

                # Prior running style (from prior JRA entries strictly before cur_date,
                # falling back to corner_positions/last_3f stored in horse_past_races)
                sh = horse_style_hist.get(hid, [])
                if sh:
                    early_pos = float(np.mean([x["early_pos_pct"] for x in sh[-5:]]))
                    closing_gain = float(np.mean([x["closing_gain"] for x in sh[-5:]]))
                    last3f_pct = float(np.mean([x["last3f_pct"] for x in sh[-5:]]))
                else:
                    p_earlies: list[float] = []
                    p_gains: list[float] = []
                    p_l3f_pcts: list[float] = []
                    for p in past[-5:]:
                        p_fs = max(2, int(p["field_size"])) if pd.notna(p.get("field_size")) else 14
                        ep = _parse_early_corner_pos(p.get("corner_positions"), p_fs)
                        if ep is not None:
                            p_earlies.append(ep)
                            f_pct = float(np.clip((int(p["finish_pos"]) - 1.0) / max(1, p_fs - 1), 0.0, 1.0))
                            p_gains.append(ep - f_pct)
                        l3 = p.get("last_3f")
                        if pd.notna(l3) and 28.0 <= float(l3) <= 50.0:
                            # Map typical JRA last 3F (~33.0 fast .. ~39.5 slow) to [0, 1] rank proxy
                            p_l3f_pcts.append(float(np.clip((float(l3) - 33.0) / 6.5, 0.0, 1.0)))
                    early_pos = float(np.mean(p_earlies)) if p_earlies else 0.50
                    closing_gain = float(np.mean(p_gains)) if p_gains else 0.0
                    last3f_pct = float(np.mean(p_l3f_pcts)) if p_l3f_pcts else 0.50

                # Odds & win-vs-place market ratio
                w_odds = float(raw_odds.iloc[local_i])
                p_min = float(row["place_odds_min"]) if pd.notna(row.get("place_odds_min")) else np.nan
                p_max = float(row["place_odds_max"]) if pd.notna(row.get("place_odds_max")) else np.nan
                if np.isfinite(p_min) and np.isfinite(p_max) and (p_min + p_max) > 0:
                    p_mid = 0.5 * (p_min + p_max)
                    w2p_ratio = float(np.clip(w_odds / max(1.0, p_mid), 0.8, 15.0))
                else:
                    # Typical single-to-place ratio scales roughly with sqrt(win_odds)
                    w2p_ratio = float(np.clip(w_odds / max(1.05, 0.9 + 0.35 * np.sqrt(w_odds)), 0.8, 15.0))

                burden_w = float(row["burden_weight"]) if pd.notna(row.get("burden_weight")) else mean_burden
                hw = float(row["horse_weight"]) if pd.notna(row.get("horse_weight")) else 475.0
                hw_diff = float(row["horse_weight_diff"]) if pd.notna(row.get("horse_weight_diff")) else 0.0
                bracket = float(row["bracket"]) if pd.notna(row.get("bracket")) else 4.5
                horse_no = int(row["horse_no"])
                sex = str(row["sex"]) if pd.notna(row.get("sex")) else ""
                age = float(row["age"]) if pd.notna(row.get("age")) else 4.0

                finish_pos_val = row.get("finish_pos")
                target_win = 1 if (pd.notna(finish_pos_val) and int(finish_pos_val) == 1) else 0

                rec: dict[str, Any] = {
                    # Identifiers & metadata (not model features)
                    "event_id": row.get("event_id"),
                    "event_date": row.get("event_date", cur_date),
                    "leg_no": row.get("leg_no"),
                    "race_id": str(race_id),
                    "race_date": cur_date,
                    "venue_name": venue_name,
                    "race_name": row.get("race_name"),
                    "post_time": row.get("post_time"),
                    "grade": row.get("grade"),
                    "horse_no": horse_no,
                    "horse_id": hid,
                    "horse_name": row.get("horse_name"),
                    "jockey_name": row.get("jockey_name"),
                    "win_odds": w_odds,
                    "popularity": int(row["popularity"]) if pd.notna(row.get("popularity")) else int(odds_ranks[local_i]),
                    "finish_pos": int(finish_pos_val) if pd.notna(finish_pos_val) else None,
                    "target_win": target_win,
                    # Features
                    "horse_career_starts": float(starts),
                    "horse_career_wins": float(wins),
                    "horse_win_rate": win_rate,
                    "horse_place_rate": place_rate,
                    "horse_second_third_rate": sec_third_rate,
                    "horse_win_conversion_index": win_conv,
                    "horse_recent3_win_rate": recent3_wr,
                    "horse_recent5_win_rate": recent5_wr,
                    "horse_recent5_win_conversion": recent5_wc,
                    "horse_win_streak": float(win_streak),
                    "horse_last_was_win": last_was_win,
                    "horse_last_finish_pct": last_finish_pct,
                    "horse_last_pop_overperf": last_pop_overperf,
                    "horse_days_since_last": days_since_last,
                    "horse_surface_win_rate": surf_wr,
                    "horse_surface_win_conversion": surf_wc,
                    "horse_venue_win_rate": ven_wr,
                    "horse_dist_band_win_rate": dist_wr,
                    "horse_going_win_rate": go_wr,
                    "horse_best_past_rating": best_past_rt,
                    "horse_last_past_rating": last_past_rt,
                    "horse_rating_missing": rating_missing,
                    "horse_dist_change": dist_change,
                    "jockey_win_rate": j_wr,
                    "jockey_win_conversion": j_wc,
                    "jockey_venue_win_rate": j_v_wr,
                    "jockey_stakes_win_rate": j_st_wr,
                    "trainer_win_rate": t_wr,
                    "trainer_win_conversion": t_wc,
                    "jockey_continuity": jockey_cont,
                    "horse_prior_early_pos_pct": early_pos,
                    "horse_prior_closing_gain": closing_gain,
                    "horse_prior_last3f_rank_pct": last3f_pct,
                    "log_win_odds": float(np.log(max(1.01, w_odds))),
                    "market_implied_prob": float(market_probs[local_i]),
                    "win_to_place_odds_ratio": w2p_ratio,
                    "odds_rank_pct": float((odds_ranks[local_i] - 1.0) / max(1.0, n_runners - 1.0)),
                    "log_odds_gap_to_fav": float(np.log(max(1.0, w_odds / max(1.01, fav_odds)))),
                    "field_size": float(field_size),
                    "distance": distance,
                    "is_turf": 1.0 if surface == "芝" else 0.0,
                    "is_handicap": 1.0 if "ハンデ" in weight_rule else 0.0,
                    "is_soft_going": 1.0 if going_bucket == "soft" else 0.0,
                    "race_class_rank": race_class_rank,
                    "prize_1st_man": prize_1st,
                    "bracket_pct": float((bracket - 1.0) / 7.0),
                    "horse_no_pct": float((horse_no - 1.0) / max(1.0, field_size - 1.0)),
                    "age": age,
                    "is_mare": 1.0 if sex == "牝" else 0.0,
                    "is_gelding": 1.0 if sex == "せん" else 0.0,
                    "burden_weight": burden_w,
                    "burden_diff_from_mean": burden_w - mean_burden,
                    "horse_weight": hw,
                    "horse_weight_diff": hw_diff,
                }
                race_rows_tmp.append(rec)

            # Pass 2 (within-race context): Pace pressure & Z-scores across runners in THIS race
            front_count = sum(1 for r in race_rows_tmp if r["horse_prior_early_pos_pct"] <= 0.30)
            front_ratio = float(front_count) / max(1.0, float(n_runners))
            for r in race_rows_tmp:
                r["race_front_runner_count"] = float(front_count)
                r["race_front_runner_ratio"] = front_ratio
                # Front-runner benefits when few front-runners (slow pace); closer benefits when many (fast pace)
                is_front_score = max(0.0, 0.5 - r["horse_prior_early_pos_pct"]) * 2.0
                is_closer_score = max(0.0, r["horse_prior_early_pos_pct"] - 0.5) * 2.0
                r["pace_front_advantage"] = is_front_score * max(0.0, 1.0 - front_ratio * 2.5)
                r["pace_closer_advantage"] = is_closer_score * min(1.0, front_ratio * 2.5) * (1.0 - r["horse_prior_last3f_rank_pct"])

            for col, z_col in [
                ("horse_win_rate", "horse_win_rate_z"),
                ("horse_win_conversion_index", "horse_win_conversion_z"),
                ("horse_recent5_win_rate", "horse_recent5_win_rate_z"),
                ("jockey_win_rate", "jockey_win_rate_z"),
                ("horse_best_past_rating", "horse_best_past_rating_z"),
            ]:
                vals = np.array([r[col] for r in race_rows_tmp], dtype=float)
                std = float(np.std(vals))
                mean = float(np.mean(vals))
                for idx_r, r in enumerate(race_rows_tmp):
                    r[z_col] = float((vals[idx_r] - mean) / std) if std > 1e-9 else 0.0

            feat_rows.extend(race_rows_tmp)

        # Pass 3: AFTER all races on `cur_date` have been featurized, update temporal accumulators
        for _, row in date_df.iterrows():
            fpos = row.get("finish_pos")
            if pd.isna(fpos) or int(fpos) >= 90:
                continue
            pos = int(fpos)
            won = 1.0 if pos == 1 else 0.0
            top3 = 1.0 if pos <= 3 else 0.0

            jid = str(row["jockey_id"]) if pd.notna(row.get("jockey_id")) else str(row.get("jockey_name") or "")
            tid = str(row["trainer_id"]) if pd.notna(row.get("trainer_id")) else str(row.get("trainer_name") or "")
            vname = str(row.get("venue_name") or "")
            rcr = float(row["race_class_rank"]) if pd.notna(row.get("race_class_rank")) else 6.0

            jockey_stats[jid]["starts"] += 1.0
            jockey_stats[jid]["wins"] += won
            jockey_stats[jid]["top3"] += top3
            jockey_venue_stats[(jid, vname)]["starts"] += 1.0
            jockey_venue_stats[(jid, vname)]["wins"] += won
            if rcr >= 6.0:
                jockey_stakes_stats[jid]["starts"] += 1.0
                jockey_stakes_stats[jid]["wins"] += won

            trainer_stats[tid]["starts"] += 1.0
            trainer_stats[tid]["wins"] += won
            trainer_stats[tid]["top3"] += top3

            hid = str(row["horse_id"]) if pd.notna(row.get("horse_id")) else ""
            if hid:
                fs = int(row["field_size"]) if pd.notna(row.get("field_size")) else 14
                early = _parse_early_corner_pos(row.get("corner_positions"), fs)
                if early is not None:
                    finish_pct = float(np.clip((pos - 1.0) / max(1, fs - 1), 0.0, 1.0))
                    l3f_pct = race_last3f_pct.get((str(row["race_id"]), int(row["horse_no"])), 0.5)
                    horse_style_hist[hid].append(
                        {
                            "early_pos_pct": early,
                            "closing_gain": early - finish_pct,
                            "last3f_pct": l3f_pct,
                        }
                    )
                horse_entry_hist[hid].append(
                    {
                        "race_date": cur_date,
                        "venue_name": vname,
                        "surface": row.get("surface"),
                        "distance": row.get("distance"),
                        "track_condition": row.get("track_condition"),
                        "field_size": fs,
                        "popularity": row.get("popularity"),
                        "finish_pos": pos,
                        "jockey_name": row.get("jockey_name"),
                        "rating": None,
                    }
                )

    result = pd.DataFrame(feat_rows)
    # Explicit anti-leakage safety assertion
    overlap = set(FEATURE_COLUMNS) & LEAKAGE_FORBIDDEN_COLUMNS
    assert not overlap, f"Leakage columns found in FEATURE_COLUMNS: {overlap}"
    return result
