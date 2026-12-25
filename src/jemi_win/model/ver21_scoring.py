"""ジェミ予想ノーコード版【WIN5専用システム】Ver.2.1 — オッズ非依存100点満点評価＆混戦減算フィルター.

完全オッズ非依存の4軸・100点満点スコアリング:
  1. 絶対能力       (0〜40点): 過去レーティング相対値、通算/近5走1着率Zスコア、前走着順相対・人気比好走
  2. 勝ち切り再現性 (0〜25点): 勝ち切り指数(1着÷3着内)、直近3走勝率・連勝勢い、騎手/調教師1着勝負度
  3. コース物理     (0〜20点): 同馬場・同競馬場・同距離帯・馬場状態1着率、斤量・距離変更・馬体重安定性
  4. 展開シナリオ   (0〜15点): 逃げ切り/差し切り展開適性、上がり3F切れ味、道中捲り力

混戦減算フィルター（Chaos Deduction Filter）:
  - 上位馬スコア差（1位−2位差、1位−4位差）、ハンデ戦、多頭数（14/16頭以上）、道悪から
    レース混戦減算ポイント（0〜12点）を算出。
  - 混戦レースほど上位候補の単独突破確信度を減算して確率分布をフラット化し、
    DP傾斜配分（予算3,200円＝32点等）で自動的に3〜5頭厚張りへ誘導する。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from jemi_win.config import DEFAULT_VER21_SOFTMAX_TEMP, DEFAULT_VER21_WEIGHT
from jemi_win.model.calibration import race_softmax

# Ver.2.1 軸別満点定数（合計 100.0点）
VER21_MAX_ABILITY = 40.0
VER21_MAX_WIN_REPRO = 25.0
VER21_MAX_COURSE_PHYSICS = 20.0
VER21_MAX_PACE_SCENARIO = 15.0
VER21_MAX_CHAOS_DEDUCTION = 12.0


@dataclass(frozen=True)
class Ver21RaceSummary:
    """Race-level Ver.2.1 chaos deduction filter summary."""

    top1_top2_gap: float
    top1_top4_spread: float
    race_chaos_deduction: float
    chaos_reasons: tuple[str, ...]
    ver21_chaos_rank: str  # "solid" | "standard" | "chaotic"
    ver21_chaos_label_jp: str  # "鉄板" | "標準" | "波乱"
    recommended_min_picks: int
    recommended_max_picks: int


def _sigmoid01(x: np.ndarray | float, scale: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    z = np.clip(arr / max(1e-6, scale), -10.0, 10.0)
    return 1.0 / (1.0 + np.exp(-z))


def _col(df: pd.DataFrame, name: str, default: float) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), default, dtype=float)
    vals = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(vals), vals, default)


def score_race_ver21(
    race_df: pd.DataFrame,
    softmax_temperature: float = DEFAULT_VER21_SOFTMAX_TEMP,
) -> tuple[pd.DataFrame, Ver21RaceSummary]:
    """Compute strictly odds-free Ver.2.1 100-point breakdown, chaos deduction, and Win Probabilities.

    Note: NEVER reads `win_odds`, `log_win_odds`, `market_implied_prob`, `popularity`, or
    any post-race column.
    """
    n = len(race_df)
    if n == 0:
        empty_summary = Ver21RaceSummary(0.0, 0.0, 0.0, (), "solid", "鉄板", 1, 1)
        return race_df.copy(), empty_summary

    # ------------------------------------------------------------------
    # 1. 絶対能力 (0〜40点) — オッズ非依存
    # ------------------------------------------------------------------
    rt_z = _col(race_df, "horse_best_past_rating_z", 0.0)
    win_rate_z = _col(race_df, "horse_win_rate_z", 0.0)
    r5_win_z = _col(race_df, "horse_recent5_win_rate_z", 0.0)
    last_finish_pct = np.clip(_col(race_df, "horse_last_finish_pct", 0.5), 0.0, 1.0)
    last_overperf = np.clip(_col(race_df, "horse_last_pop_overperf", 0.0), -8.0, 8.0)
    career_starts = _col(race_df, "horse_career_starts", 5.0)
    # Experience reliability gently rewards proven runners without penalizing rising 3yo/2yo overly
    exp_factor = np.clip(career_starts / 5.0, 0.55, 1.0)

    ability_score = (
        12.0 * _sigmoid01(rt_z, scale=1.2)
        + 10.0 * _sigmoid01(win_rate_z, scale=1.2)
        + 8.0 * _sigmoid01(r5_win_z, scale=1.2)
        + 6.5 * (1.0 - last_finish_pct)
        + 3.5 * _sigmoid01(last_overperf, scale=3.0)
    ) * (0.88 + 0.12 * exp_factor)
    ability_score = np.clip(ability_score, 0.0, VER21_MAX_ABILITY)

    # ------------------------------------------------------------------
    # 2. 勝ち切り再現性 (0〜25点) — 善戦マン排除＆1着取り切り力
    # ------------------------------------------------------------------
    win_conv = np.clip(_col(race_df, "horse_win_conversion_index", 0.33), 0.0, 1.0)
    win_conv_z = _col(race_df, "horse_win_conversion_z", 0.0)
    r3_wr = np.clip(_col(race_df, "horse_recent3_win_rate", 0.08), 0.0, 1.0)
    r5_wc = np.clip(_col(race_df, "horse_recent5_win_conversion", 0.33), 0.0, 1.0)
    win_streak = np.clip(_col(race_df, "horse_win_streak", 0.0), 0.0, 4.0)
    last_was_win = np.clip(_col(race_df, "horse_last_was_win", 0.0), 0.0, 1.0)
    j_wc = np.clip(_col(race_df, "jockey_win_conversion", 0.33), 0.0, 1.0)
    j_wr_z = _col(race_df, "jockey_win_rate_z", 0.0)
    j_cont = np.clip(_col(race_df, "jockey_continuity", 0.0), 0.0, 1.0)
    t_wc = np.clip(_col(race_df, "trainer_win_conversion", 0.33), 0.0, 1.0)

    win_repro_score = (
        6.0 * np.clip(win_conv / 0.70, 0.0, 1.0)
        + 4.0 * _sigmoid01(win_conv_z, scale=1.2)
        + 4.0 * np.clip(r3_wr / 0.45, 0.0, 1.0)
        + 2.5 * np.clip(r5_wc / 0.70, 0.0, 1.0)
        + 1.5 * np.clip((win_streak * 0.4 + last_was_win * 0.6), 0.0, 1.0)
        + 3.5 * _sigmoid01(j_wr_z, scale=1.3)
        + 2.0 * np.clip(j_wc / 0.55, 0.0, 1.0)
        + 0.75 * j_cont
        + 0.75 * np.clip(t_wc / 0.55, 0.0, 1.0)
    )
    win_repro_score = np.clip(win_repro_score, 0.0, VER21_MAX_WIN_REPRO)

    # ------------------------------------------------------------------
    # 3. コース物理 (0〜20点) — 馬場・コース・距離・斤量・馬体
    # ------------------------------------------------------------------
    surf_wr = np.clip(_col(race_df, "horse_surface_win_rate", 0.09), 0.0, 1.0)
    surf_wc = np.clip(_col(race_df, "horse_surface_win_conversion", 0.33), 0.0, 1.0)
    ven_wr = np.clip(_col(race_df, "horse_venue_win_rate", 0.09), 0.0, 1.0)
    dist_wr = np.clip(_col(race_df, "horse_dist_band_win_rate", 0.09), 0.0, 1.0)
    going_wr = np.clip(_col(race_df, "horse_going_win_rate", 0.09), 0.0, 1.0)
    burden_diff = np.clip(_col(race_df, "burden_diff_from_mean", 0.0), -5.0, 5.0)
    dist_change = np.abs(_col(race_df, "horse_dist_change", 0.0))
    hw_diff = np.abs(_col(race_df, "horse_weight_diff", 0.0))

    # Mild distance stability & weight stability physical terms
    dist_fit = np.clip(1.0 - dist_change / 800.0, 0.25, 1.0)
    weight_stability = np.clip(1.0 - np.maximum(0.0, hw_diff - 8.0) / 20.0, 0.3, 1.0)

    course_physics_score = (
        3.5 * np.clip(surf_wr / 0.32, 0.0, 1.0)
        + 2.5 * np.clip(surf_wc / 0.65, 0.0, 1.0)
        + 3.5 * np.clip(ven_wr / 0.30, 0.0, 1.0)
        + 4.0 * np.clip(dist_wr / 0.32, 0.0, 1.0)
        + 2.5 * np.clip(going_wr / 0.30, 0.0, 1.0)
        + 2.0 * _sigmoid01(-burden_diff, scale=1.8)
        + 1.0 * dist_fit
        + 1.0 * weight_stability
    )
    course_physics_score = np.clip(course_physics_score, 0.0, VER21_MAX_COURSE_PHYSICS)

    # ------------------------------------------------------------------
    # 4. 展開シナリオ (0〜15点) — 脚質噛み合い・上がり3F・捲り力
    # ------------------------------------------------------------------
    pace_front = np.clip(_col(race_df, "pace_front_advantage", 0.0), 0.0, 1.0)
    pace_closer = np.clip(_col(race_df, "pace_closer_advantage", 0.0), 0.0, 1.0)
    last3f_pct = np.clip(_col(race_df, "horse_prior_last3f_rank_pct", 0.5), 0.0, 1.0)
    closing_gain = np.clip(_col(race_df, "horse_prior_closing_gain", 0.0), -0.6, 0.6)
    early_pos = np.clip(_col(race_df, "horse_prior_early_pos_pct", 0.5), 0.0, 1.0)
    front_ratio = np.clip(_col(race_df, "race_front_runner_ratio", 0.2), 0.0, 1.0)

    # Pace synergy: moderate pace rewards stalkers (early_pos ~ 0.25-0.45), fast rewards closers, slow rewards leaders
    stalker_bonus = np.exp(-((early_pos - 0.35) ** 2) / 0.08) * (1.0 - abs(front_ratio - 0.22))
    pace_match = np.maximum(pace_front, pace_closer)

    pace_scenario_score = (
        6.0 * np.clip(pace_match + 0.35 * stalker_bonus, 0.0, 1.0)
        + 5.0 * (1.0 - last3f_pct)
        + 4.0 * _sigmoid01(closing_gain, scale=0.22)
    )
    pace_scenario_score = np.clip(pace_scenario_score, 0.0, VER21_MAX_PACE_SCENARIO)

    raw_total = np.clip(
        ability_score + win_repro_score + course_physics_score + pace_scenario_score,
        0.0,
        100.0,
    )

    # ------------------------------------------------------------------
    # 5. 混戦減算フィルター (Chaos Deduction Filter)
    # ------------------------------------------------------------------
    sorted_raw = np.sort(raw_total)[::-1]
    top1_top2_gap = float(sorted_raw[0] - sorted_raw[1]) if n >= 2 else 15.0
    top1_top4_spread = float(sorted_raw[0] - sorted_raw[min(3, n - 1)]) if n >= 2 else 20.0

    is_handicap = bool(float(_col(race_df, "is_handicap", 0.0)[0]) > 0.5)
    is_soft_going = bool(float(_col(race_df, "is_soft_going", 0.0)[0]) > 0.5)
    field_size = int(round(float(_col(race_df, "field_size", float(n))[0])))

    deduction = 0.0
    reasons: list[str] = []
    if top1_top2_gap < 3.0:
        deduction += 4.5
        reasons.append(f"上位拮抗(1-2位差 {top1_top2_gap:.1f}pt)")
    elif top1_top2_gap < 6.0:
        deduction += 2.5
        reasons.append(f"接戦傾向(1-2位差 {top1_top2_gap:.1f}pt)")
    elif top1_top2_gap < 9.0:
        deduction += 1.0

    if top1_top4_spread < 8.5:
        deduction += 2.5
        reasons.append(f"上位4頭団子(差 {top1_top4_spread:.1f}pt)")
    elif top1_top4_spread < 12.5:
        deduction += 1.0

    if is_handicap:
        deduction += 2.5
        reasons.append("ハンデ戦")
    if field_size >= 16:
        deduction += 1.5
        reasons.append(f"多頭数({field_size}頭)")
    elif field_size >= 14:
        deduction += 0.5
    if is_soft_going:
        deduction += 1.0
        reasons.append("道悪馬場")

    race_chaos_deduction = float(np.clip(deduction, 0.0, VER21_MAX_CHAOS_DEDUCTION))

    # Apply progressive deduction heaviest to top-ranked horses so chaotic races
    # compress dominance and prevent risky 1-horse bank legs
    ranks = pd.Series(-raw_total).rank(method="first").to_numpy(dtype=int)  # 1 = highest raw score
    rank_weights = np.where(
        ranks == 1,
        1.0,
        np.where(ranks == 2, 0.75, np.where(ranks == 3, 0.50, 0.25)),
    )
    runner_deductions = race_chaos_deduction * rank_weights
    final_score = np.clip(raw_total - runner_deductions, 0.0, 100.0)

    # Odds-free Ver.2.1 win probabilities (sum == 1.0)
    ver21_probs = race_softmax(final_score, temperature=softmax_temperature)

    if race_chaos_deduction <= 2.5 and top1_top2_gap >= 6.0:
        c_rank, c_jp, rec_min, rec_max = "solid", "鉄板", 1, 2
    elif race_chaos_deduction >= 6.5 or top1_top2_gap < 3.0:
        c_rank, c_jp, rec_min, rec_max = "chaotic", "波乱", 3, 5
    else:
        c_rank, c_jp, rec_min, rec_max = "standard", "標準", 2, 3

    out = race_df.copy()
    out["ver21_ability"] = np.round(ability_score, 2)
    out["ver21_win_repro"] = np.round(win_repro_score, 2)
    out["ver21_course_physics"] = np.round(course_physics_score, 2)
    out["ver21_pace_scenario"] = np.round(pace_scenario_score, 2)
    out["ver21_raw_score"] = np.round(raw_total, 2)
    out["ver21_chaos_deduction"] = np.round(runner_deductions, 2)
    out["ver21_final_score"] = np.round(final_score, 2)
    out["ver21_win_prob"] = ver21_probs

    summary = Ver21RaceSummary(
        top1_top2_gap=round(top1_top2_gap, 2),
        top1_top4_spread=round(top1_top4_spread, 2),
        race_chaos_deduction=round(race_chaos_deduction, 2),
        chaos_reasons=tuple(reasons),
        ver21_chaos_rank=c_rank,
        ver21_chaos_label_jp=c_jp,
        recommended_min_picks=rec_min,
        recommended_max_picks=rec_max,
    )
    return out, summary


def blend_lgbm_and_ver21_probs(
    lgbm_probs: np.ndarray,
    ver21_probs: np.ndarray,
    ver21_weight: float = DEFAULT_VER21_WEIGHT,
) -> np.ndarray:
    """Log-linearly integrate calibrated LightGBM win probs with odds-free Ver.2.1 probs."""
    w = float(np.clip(ver21_weight, 0.0, 1.0))
    p_lgb = np.clip(np.asarray(lgbm_probs, dtype=float), 1e-6, 1.0)
    p_v21 = np.clip(np.asarray(ver21_probs, dtype=float), 1e-6, 1.0)
    log_comb = (1.0 - w) * np.log(p_lgb) + w * np.log(p_v21)
    return race_softmax(log_comb, temperature=1.0)
