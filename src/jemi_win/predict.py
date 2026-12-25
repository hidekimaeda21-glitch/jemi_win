"""Prediction payload builder for a 5-leg WIN5 event (Ver.2.1 + LightGBM + DP Tilt)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from jemi_win.config import (
    DEFAULT_BUDGET_YEN,
    DEFAULT_EXPECTED_TICKETS,
    DEFAULT_VER21_SOFTMAX_TEMP,
    DEFAULT_VER21_WEIGHT,
    DEFAULT_VER21_WEIGHT_PRE_DRAW,
)
from jemi_win.market.overlay import compute_overlay_ratios
from jemi_win.model.ver21_scoring import blend_lgbm_and_ver21_probs, score_race_ver21
from jemi_win.model.win_model import WinLightGBMModel
from jemi_win.optimizer.entropy import CHAOS_LABELS_JP, ChaosRank, assess_race_chaos
from jemi_win.optimizer.formation import generate_all_strategy_plans

JST = timezone(timedelta(hours=9))


def _merge_chaos_rank(
    entropy_rank: ChaosRank,
    ver21_rank: str,
    race_chaos_deduction: float,
) -> tuple[ChaosRank, str, int, int]:
    """Combine Shannon entropy rank with Ver.2.1 chaos deduction filter."""
    # Ver.2.1 chaos deduction prevents overconfident 1-horse picks on crowded/handicap legs
    if ver21_rank == "chaotic" or race_chaos_deduction >= 6.5 or entropy_rank == "chaotic":
        return "chaotic", CHAOS_LABELS_JP["chaotic"], 3, 5
    if entropy_rank == "solid" and ver21_rank == "solid":
        return "solid", CHAOS_LABELS_JP["solid"], 1, 2
    if entropy_rank == "solid" and race_chaos_deduction <= 3.5:
        return "solid", CHAOS_LABELS_JP["solid"], 1, 2
    return "standard", CHAOS_LABELS_JP["standard"], 2, 3


merge_chaos_rank = _merge_chaos_rank


def build_event_prediction_payload(
    event_id: str,
    event_date: str,
    event_feat_df: pd.DataFrame,
    model: WinLightGBMModel,
    budget_yen: int = DEFAULT_BUDGET_YEN,
    total_tickets: int = DEFAULT_EXPECTED_TICKETS,
    carry_over_in_yen: int = 0,
    include_shap: bool = True,
    phase: str = "sunday_final",
    event_meta: dict[str, Any] | None = None,
    draw_confirmed: bool = True,
    odds_meta: dict[str, Any] | None = None,
    scratched_by_race: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Predict calibrated win probabilities integrated with WIN5 Ver.2.1 (100pt odds-free + chaos filter)."""
    df = event_feat_df.sort_values(["leg_no", "horse_no"]).reset_index(drop=True).copy()
    df["lgbm_win_prob"] = model.predict_win_proba(df)

    explanations = (
        model.explain_runners(df, top_k=3)
        if include_shap
        else [{"positives": [], "negatives": []} for _ in range(len(df))]
    )

    # Higher Ver.2.1 weight before official odds/draw are finalized; OOS-calibrated blend once live odds exist
    ver21_weight = DEFAULT_VER21_WEIGHT if draw_confirmed else DEFAULT_VER21_WEIGHT_PRE_DRAW

    leg_runners_for_opt: list[list[dict[str, Any]]] = []
    chaos_ranks_for_opt: list[ChaosRank] = []
    legs_payload: list[dict[str, Any]] = []
    leg_odds_statuses: list[str] = []
    leg_official_dts: list[str] = []
    first_leg_post_time: str | None = None

    for leg_no in range(1, 6):
        ldf_raw = df[df["leg_no"] == leg_no].copy()
        if ldf_raw.empty:
            raise ValueError(f"Missing leg {leg_no} for event {event_id}")

        # Run strictly odds-free WIN5 Ver.2.1 100-point scoring + chaos deduction filter
        ldf_v21, v21_summary = score_race_ver21(
            ldf_raw,
            softmax_temperature=DEFAULT_VER21_SOFTMAX_TEMP,
        )
        blended_probs = blend_lgbm_and_ver21_probs(
            lgbm_probs=ldf_v21["lgbm_win_prob"].to_numpy(dtype=float),
            ver21_probs=ldf_v21["ver21_win_prob"].to_numpy(dtype=float),
            ver21_weight=ver21_weight,
        )
        ldf_v21["win_prob"] = blended_probs
        ldf_v21["overlay"] = compute_overlay_ratios(
            blended_probs,
            ldf_v21["market_implied_prob"].to_numpy(dtype=float),
        )

        chaos_ent = assess_race_chaos(blended_probs)
        c_rank, c_label, rec_min, rec_max = _merge_chaos_rank(
            chaos_ent.rank,
            v21_summary.ver21_chaos_rank,
            v21_summary.race_chaos_deduction,
        )
        chaos_ranks_for_opt.append(c_rank)

        runners_out: list[dict[str, Any]] = []
        for idx, row in ldf_v21.iterrows():
            exp = explanations[int(idx)]
            early_pos = float(row.get("horse_prior_early_pos_pct", 0.5))
            if early_pos <= 0.25:
                style_jp = "逃げ"
            elif early_pos <= 0.46:
                style_jp = "先行"
            elif early_pos <= 0.68:
                style_jp = "差し"
            else:
                style_jp = "追込"

            fpos_raw = row.get("finish_pos")
            finish_pos = int(fpos_raw) if pd.notna(fpos_raw) and int(fpos_raw) < 90 else None

            runners_out.append(
                {
                    "horse_no": int(row["horse_no"]),
                    "bracket": int(round(float(row.get("bracket_pct", 0.5)) * 7.0 + 1.0)),
                    "horse_id": str(row.get("horse_id") or ""),
                    "horse_name": str(row.get("horse_name") or ""),
                    "jockey_name": str(row.get("jockey_name") or ""),
                    "age": int(row["age"]) if pd.notna(row.get("age")) else None,
                    "sex": "牝" if float(row.get("is_mare", 0)) > 0.5 else ("せん" if float(row.get("is_gelding", 0)) > 0.5 else "牡"),
                    "burden_weight": round(float(row["burden_weight"]), 1) if pd.notna(row.get("burden_weight")) else None,
                    "horse_weight": int(round(float(row["horse_weight"]))) if pd.notna(row.get("horse_weight")) else None,
                    "horse_weight_diff": int(round(float(row["horse_weight_diff"]))) if pd.notna(row.get("horse_weight_diff")) else 0,
                    "win_odds": round(float(row["win_odds"]), 1),
                    "popularity": int(row["popularity"]),
                    "win_prob": round(float(row["win_prob"]), 5),
                    "lgbm_win_prob": round(float(row["lgbm_win_prob"]), 5),
                    "ver21_win_prob": round(float(row["ver21_win_prob"]), 5),
                    "market_prob": round(float(row["market_implied_prob"]), 5),
                    "overlay": round(float(row["overlay"]), 3),
                    "ver21": {
                        "ability": round(float(row["ver21_ability"]), 1),
                        "win_repro": round(float(row["ver21_win_repro"]), 1),
                        "course_physics": round(float(row["ver21_course_physics"]), 1),
                        "pace_scenario": round(float(row["ver21_pace_scenario"]), 1),
                        "raw_score": round(float(row["ver21_raw_score"]), 1),
                        "chaos_deduction": round(float(row["ver21_chaos_deduction"]), 1),
                        "final_score": round(float(row["ver21_final_score"]), 1),
                    },
                    "win_conversion_index": round(float(row.get("horse_win_conversion_index", 0.0)), 3),
                    "horse_win_rate": round(float(row.get("horse_win_rate", 0.0)), 3),
                    "horse_place_rate": round(float(row.get("horse_place_rate", 0.0)), 3),
                    "horse_recent5_win_rate": round(float(row.get("horse_recent5_win_rate", 0.0)), 3),
                    "jockey_win_rate": round(float(row.get("jockey_win_rate", 0.0)), 3),
                    "jockey_win_conversion": round(float(row.get("jockey_win_conversion", 0.0)), 3),
                    "running_style": style_jp,
                    "early_pos_pct": round(early_pos, 3),
                    "closing_gain": round(float(row.get("horse_prior_closing_gain", 0.0)), 3),
                    "pace_front_advantage": round(float(row.get("pace_front_advantage", 0.0)), 3),
                    "pace_closer_advantage": round(float(row.get("pace_closer_advantage", 0.0)), 3),
                    "finish_pos": finish_pos,
                    "shap_positives": exp["positives"],
                    "shap_negatives": exp["negatives"],
                }
            )

        runners_sorted = sorted(runners_out, key=lambda x: x["win_prob"], reverse=True)
        leg_runners_for_opt.append(runners_out)

        first = ldf_v21.iloc[0]
        race_id_str = str(first["race_id"])
        raw_post_time = first.get("post_time")
        post_time_str = str(raw_post_time).strip() if pd.notna(raw_post_time) and str(raw_post_time).strip() else None
        if leg_no == 1:
            first_leg_post_time = post_time_str

        race_om = (odds_meta or {}).get(race_id_str) or {}
        race_odds_status = str(race_om.get("odds_status") or "").strip()
        if not race_odds_status:
            has_real_odds = any(r["win_odds"] > 1.0 for r in runners_sorted)
            race_odds_status = "live" if has_real_odds else "unavailable"
        race_official_dt = race_om.get("official_datetime")
        leg_odds_statuses.append(race_odds_status)
        if race_official_dt:
            leg_official_dts.append(str(race_official_dt))

        surface = "芝" if float(first.get("is_turf", 0)) > 0.5 else "ダート"
        distance = int(round(float(first.get("distance", 1600))))
        front_count = int(round(float(first.get("race_front_runner_count", 0))))
        if front_count <= 2:
            pace_label = "スロー〜単騎逃げ想定"
        elif front_count <= 4:
            pace_label = "平均ペース想定"
        else:
            pace_label = "ハイペース・差し展開想定"

        legs_payload.append(
            {
                "leg_no": leg_no,
                "race_id": race_id_str,
                "venue_name": str(first["venue_name"]) if pd.notna(first.get("venue_name")) else "",
                "race_name": str(first["race_name"]) if pd.notna(first.get("race_name")) else "",
                "post_time": post_time_str,
                "odds_status": race_odds_status,
                "odds_official_datetime": str(race_official_dt) if race_official_dt else None,
                "grade": str(first["grade"]) if pd.notna(first.get("grade")) else "",
                "surface": surface,
                "distance": distance,
                "is_handicap": bool(float(first.get("is_handicap", 0)) > 0.5),
                "is_soft_going": bool(float(first.get("is_soft_going", 0)) > 0.5),
                "field_size": int(len(runners_sorted)),
                "front_runner_count": front_count,
                "pace_label": pace_label,
                "ver21_filter": {
                    "top1_top2_gap": v21_summary.top1_top2_gap,
                    "top1_top4_spread": v21_summary.top1_top4_spread,
                    "race_chaos_deduction": v21_summary.race_chaos_deduction,
                    "chaos_reasons": list(v21_summary.chaos_reasons),
                    "ver21_chaos_rank": v21_summary.ver21_chaos_rank,
                    "ver21_chaos_label_jp": v21_summary.ver21_chaos_label_jp,
                },
                "chaos": {
                    "rank": c_rank,
                    "label_jp": c_label,
                    "shannon_entropy": chaos_ent.shannon_entropy,
                    "normalized_entropy": chaos_ent.normalized_entropy,
                    "effective_contenders": chaos_ent.effective_contenders,
                    "top1_prob": chaos_ent.top1_prob,
                    "top2_prob_sum": chaos_ent.top2_prob_sum,
                    "recommended_min_picks": rec_min,
                    "recommended_max_picks": rec_max,
                },
                "runners": runners_sorted,
                "scratched_runners": (scratched_by_race or {}).get(race_id_str, []),
            }
        )

    plans = generate_all_strategy_plans(
        leg_runners=leg_runners_for_opt,
        budget_yen=budget_yen,
        total_tickets=total_tickets,
        carry_over_in_yen=carry_over_in_yen,
        chaos_ranks_override=chaos_ranks_for_opt,
    )

    now_utc = datetime.now(timezone.utc)
    now_jst = now_utc.astimezone(JST)

    def _meta_int(val: Any) -> int:
        if val is None or pd.isna(val):
            return 0
        return int(val)

    def _meta_str(val: Any) -> str:
        if val is None or pd.isna(val):
            return ""
        return str(val).strip()

    official_result = None
    hit_combo = _meta_str((event_meta or {}).get("hit_combination"))
    if hit_combo:
        official_result = {
            "hit_combination": hit_combo,
            "payout_yen": _meta_int((event_meta or {}).get("payout_yen")),
            "hit_tickets": _meta_int((event_meta or {}).get("hit_tickets")),
            "total_tickets": _meta_int((event_meta or {}).get("total_tickets")),
        }

    event_status = _meta_str((event_meta or {}).get("status")) or ("finished" if official_result else "upcoming")

    unique_odds_statuses = set(leg_odds_statuses)
    if unique_odds_statuses == {"unavailable"}:
        overall_odds_status = "unavailable"
    elif "unavailable" in unique_odds_statuses:
        overall_odds_status = "partial"
    elif "middle" in unique_odds_statuses:
        overall_odds_status = "middle"
    elif "result" in unique_odds_statuses:
        overall_odds_status = "result"
    elif "cached" in unique_odds_statuses:
        overall_odds_status = "cached"
    else:
        overall_odds_status = "live"

    latest_odds_dt = max(leg_official_dts) if leg_official_dts else None
    odds_updated_at_jst = f"{latest_odds_dt[:16]} JST" if latest_odds_dt else None

    return {
        "event_id": event_id,
        "event_date": event_date,
        "event_status": event_status,
        "draw_confirmed": draw_confirmed,
        "first_leg_post_time": first_leg_post_time,
        "odds_status": overall_odds_status,
        "odds_updated_at_jst": odds_updated_at_jst,
        "prediction_locked": bool(event_status == "finished" or official_result is not None),
        "scoring_system": "WIN5専用システム Ver.2.1（絶対能力40・勝ち切り再現性25・コース物理20・展開シナリオ15＋混戦減算）× Benter校正LightGBM",
        "phase": phase,
        "generated_at_utc": now_utc.isoformat(),
        "generated_at_jst": now_jst.strftime("%Y-%m-%d %H:%M JST"),
        "budget_yen": budget_yen,
        "expected_total_tickets": total_tickets,
        "carry_over_in_yen": carry_over_in_yen,
        "official_result": official_result,
        "legs": legs_payload,
        "plans": {k: v.to_dict() for k, v in plans.items()},
    }
