"""Prediction payload builder for a 5-leg WIN5 event (Dashboard Tab 1/2 & 即PAT)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

from jemi_win.config import DEFAULT_BUDGET_YEN, DEFAULT_EXPECTED_TICKETS
from jemi_win.market.overlay import compute_overlay_ratios
from jemi_win.model.win_model import WinLightGBMModel
from jemi_win.optimizer.entropy import assess_race_chaos
from jemi_win.optimizer.formation import generate_all_strategy_plans

JST = timezone(timedelta(hours=9))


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
) -> dict[str, Any]:
    """Predict calibrated win probabilities, SHAP rationales, chaos ranks, and 3 strategy plans."""
    df = event_feat_df.sort_values(["leg_no", "horse_no"]).reset_index(drop=True).copy()
    df["win_prob"] = model.predict_win_proba(df)
    df["overlay"] = compute_overlay_ratios(
        df["win_prob"].to_numpy(),
        df["market_implied_prob"].to_numpy(),
    )

    explanations = (
        model.explain_runners(df, top_k=3)
        if include_shap
        else [{"positives": [], "negatives": []} for _ in range(len(df))]
    )

    leg_runners_for_opt: list[list[dict[str, Any]]] = []
    legs_payload: list[dict[str, Any]] = []

    for leg_no in range(1, 6):
        ldf = df[df["leg_no"] == leg_no]
        if ldf.empty:
            raise ValueError(f"Missing leg {leg_no} for event {event_id}")

        chaos = assess_race_chaos(ldf["win_prob"].to_numpy())
        runners_out: list[dict[str, Any]] = []
        for idx, row in ldf.iterrows():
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
                    "market_prob": round(float(row["market_implied_prob"]), 5),
                    "overlay": round(float(row["overlay"]), 3),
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

        first = ldf.iloc[0]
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
                "race_id": str(first["race_id"]),
                "venue_name": str(first["venue_name"]),
                "race_name": str(first["race_name"]),
                "grade": str(first["grade"] or ""),
                "surface": surface,
                "distance": distance,
                "is_handicap": bool(float(first.get("is_handicap", 0)) > 0.5),
                "is_soft_going": bool(float(first.get("is_soft_going", 0)) > 0.5),
                "field_size": int(len(runners_sorted)),
                "front_runner_count": front_count,
                "pace_label": pace_label,
                "chaos": {
                    "rank": chaos.rank,
                    "label_jp": chaos.rank_label_jp,
                    "shannon_entropy": chaos.shannon_entropy,
                    "normalized_entropy": chaos.normalized_entropy,
                    "effective_contenders": chaos.effective_contenders,
                    "top1_prob": chaos.top1_prob,
                    "top2_prob_sum": chaos.top2_prob_sum,
                    "recommended_min_picks": chaos.recommended_min_picks,
                    "recommended_max_picks": chaos.recommended_max_picks,
                },
                "runners": runners_sorted,
            }
        )

    plans = generate_all_strategy_plans(
        leg_runners=leg_runners_for_opt,
        budget_yen=budget_yen,
        total_tickets=total_tickets,
        carry_over_in_yen=carry_over_in_yen,
    )

    now_utc = datetime.now(timezone.utc)
    now_jst = now_utc.astimezone(JST)

    official_result = None
    if event_meta and event_meta.get("hit_combination"):
        official_result = {
            "hit_combination": event_meta.get("hit_combination"),
            "payout_yen": int(event_meta.get("payout_yen") or 0),
            "hit_tickets": int(event_meta.get("hit_tickets") or 0),
            "total_tickets": int(event_meta.get("total_tickets") or 0),
        }

    return {
        "event_id": event_id,
        "event_date": event_date,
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
