"""Dynamic programming tilted allocation optimizer for JRA WIN5 formations.

Generates 3 specialized WIN5 strategy plans simultaneously under any budget
(1,000 - 20,000 yen) and interactive lock/exclude horse constraints:
  1. `balance`     — バランス最適化プラン (Hit probability & EV synergy)
  2. `solid`       — 堅実・的中優先プラン (Maximizes 5-leg hit probability; active 1-horse bank legs)
  3. `high_payout` — 高配当・一撃狙いプラン (Maximizes parimutuel WIN5 EV with overlay sleepers)
Plus a `uniform` (e.g., 2x2x2x2x2 = 32 tickets) benchmark for walk-forward auditing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import numpy as np

from jemi_win.config import (
    DEFAULT_BUDGET_YEN,
    DEFAULT_EXPECTED_TICKETS,
    MAX_PICKS_PER_LEG,
    WIN5_NUM_LEGS,
    WIN5_UNIT_YEN,
)
from jemi_win.market.overlay import FormationEvaluation, evaluate_formation, shrink_overlay_ratio
from jemi_win.optimizer.entropy import ChaosAssessment, ChaosRank, assess_race_chaos

StrategyName = Literal["balance", "solid", "high_payout", "uniform"]

STRATEGY_META: dict[str, dict[str, str]] = {
    "balance": {
        "name_jp": "バランス最適化プラン",
        "description": "的中確率と期待値（EV）を両立。混戦度に応じて1〜5頭に傾斜配分。",
    },
    "solid": {
        "name_jp": "堅実・的中優先プラン",
        "description": "鉄板レースの1頭一点突破を積極活用し、指定予算内の5/5的中確率を最大化。",
    },
    "high_payout": {
        "name_jp": "高配当・一撃狙いプラン",
        "description": "オーバーレイ上位の勝ち切り穴馬を組み込み、推定WIN5期待値（EV）を最大化（キャリーオーバー時推奨）。",
    },
    "uniform": {
        "name_jp": "均等買いベンチマーク",
        "description": "検証比較用の全レース均等配分（例：2×2×2×2×2＝32点）。",
    },
}


@dataclass(frozen=True)
class StrategyPlan:
    """Complete optimized WIN5 formation plan with chaos assessments & payout simulation."""

    strategy: StrategyName
    name_jp: str
    description: str
    budget_yen: int
    evaluation: FormationEvaluation
    chaos_by_leg: tuple[ChaosAssessment, ...]
    picks_detail: tuple[list[dict[str, Any]], ...]

    def to_dict(self) -> dict[str, Any]:
        ev = self.evaluation
        return {
            "strategy": self.strategy,
            "name_jp": self.name_jp,
            "description": self.description,
            "budget_yen": self.budget_yen,
            "shape": list(ev.shape),
            "shape_str": ev.shape_str,
            "num_tickets": ev.num_tickets,
            "cost_yen": ev.cost_yen,
            "hit_prob": round(ev.hit_prob, 6),
            "expected_return_yen": round(ev.expected_return_yen, 1),
            "ev_ratio": round(ev.ev_ratio, 4),
            "min_est_payout_yen": round(ev.min_est_payout_yen, 0),
            "median_est_payout_yen": round(ev.median_est_payout_yen, 0),
            "max_est_payout_yen": round(ev.max_est_payout_yen, 0),
            "avg_overlay_prod": round(ev.avg_overlay_prod, 4),
            "legs": [
                {
                    "leg_no": i + 1,
                    "chaos_rank": self.chaos_by_leg[i].rank,
                    "chaos_label_jp": self.chaos_by_leg[i].rank_label_jp,
                    "normalized_entropy": self.chaos_by_leg[i].normalized_entropy,
                    "pick_count": ev.shape[i],
                    "horse_nos": list(ev.picks_per_leg[i]),
                    "picks": self.picks_detail[i],
                }
                for i in range(WIN5_NUM_LEGS)
            ],
        }


def _rank_runners_for_strategy(
    runners: Sequence[dict[str, Any]],
    strategy: StrategyName,
    locked: set[int],
    excluded: set[int],
) -> list[dict[str, Any]]:
    """Order eligible runners in a single leg according to strategy criteria.

    Locked horses are always placed first so any prefix of length >= len(locked)
    includes every locked horse; excluded horses are removed completely (unless
    excluding all horses would leave the leg empty).
    """
    eligible = [r for r in runners if int(r["horse_no"]) not in excluded]
    if not eligible:
        eligible = list(runners)

    def score_fn(r: dict[str, Any]) -> tuple[float, float, int]:
        p = max(1e-6, float(r["win_prob"]))
        q = max(1e-6, float(r["market_prob"]))
        ov_shrunk = shrink_overlay_ratio(p / q)
        if strategy == "solid" or strategy == "uniform":
            primary = p
        elif strategy == "balance":
            # Strong win chance boosted by shrunk positive overlay
            primary = p * (ov_shrunk ** 0.85)
        else:
            # high_payout: elevate viable positive-overlay mid/longshot winners (p >= 0.03)
            viability = 1.0 if p >= 0.03 else 0.20
            mid_payout_boost = 1.15 if (0.04 <= q <= 0.22 and ov_shrunk >= 1.0) else 1.0
            primary = viability * mid_payout_boost * (p ** 0.55) * (ov_shrunk ** 2.2)
        return (float(primary), float(r["win_prob"]), -int(r["horse_no"]))

    locked_list = sorted([r for r in eligible if int(r["horse_no"]) in locked], key=score_fn, reverse=True)
    free_list = sorted([r for r in eligible if int(r["horse_no"]) not in locked], key=score_fn, reverse=True)
    return locked_list + free_list


def _leg_marginal_utility(
    subset: Sequence[dict[str, Any]],
    strategy: StrategyName,
    carry_over_in_yen: int,
) -> float:
    """Multiplicative-log utility contribution of picking `subset` in one leg."""
    p_sum = max(1e-9, sum(float(r["win_prob"]) for r in subset))
    if strategy == "solid":
        return float(np.log(p_sum))

    # Shrunk overlay-weighted winning power in this leg
    ov_power = sum(
        float(r["win_prob"])
        * (shrink_overlay_ratio(float(r["win_prob"]) / max(1e-6, float(r["market_prob"]))) ** 1.4)
        for r in subset
    )
    ov_power = max(1e-9, ov_power)

    if strategy == "balance":
        # Blend pure hit probability (60%) and overlay-weighted expectation (40%)
        return 0.60 * float(np.log(p_sum)) + 0.40 * float(np.log(ov_power))

    # high_payout: emphasize overlay EV gain (extra tilt when carryover boosts the pool)
    co_boost = 0.10 if carry_over_in_yen > 0 else 0.0
    ov_w = 0.70 + co_boost
    return (1.0 - ov_w) * float(np.log(p_sum)) + ov_w * float(np.log(ov_power))


def optimize_formation_dp(
    leg_runners: Sequence[Sequence[dict[str, Any]]],
    strategy: Literal["balance", "solid", "high_payout"] = "balance",
    budget_yen: int = DEFAULT_BUDGET_YEN,
    total_tickets: int = DEFAULT_EXPECTED_TICKETS,
    carry_over_in_yen: int = 0,
    locked_horses: dict[int, set[int]] | None = None,
    excluded_horses: dict[int, set[int]] | None = None,
    max_picks_per_leg: int = MAX_PICKS_PER_LEG,
    chaos_ranks_override: Sequence[ChaosRank] | None = None,
) -> StrategyPlan:
    """Find the globally optimal tilted 5-leg formation within `budget_yen` using exact DP.

    DP formulation:
        State `dp[leg][tickets]` = maximum cumulative log-utility using legs `0..leg`
        with exact ticket product `tickets <= max_tickets`.
        For `high_payout`, we also refine across the top-K DP pareto candidates using
        exact combination-level parimutuel EV (capturing exact carryover & cap effects).
    """
    if len(leg_runners) != WIN5_NUM_LEGS:
        raise ValueError("Expected exactly 5 legs for WIN5 optimization.")

    max_tickets = max(1, int(budget_yen) // WIN5_UNIT_YEN)
    locked_map = locked_horses or {}
    excluded_map = excluded_horses or {}

    chaos_list: list[ChaosAssessment] = []
    effective_chaos_ranks: list[ChaosRank] = []
    ranked_by_leg: list[list[dict[str, Any]]] = []
    min_k_by_leg: list[int] = []
    max_k_by_leg: list[int] = []

    for leg_idx in range(WIN5_NUM_LEGS):
        runners = leg_runners[leg_idx]
        chaos = assess_race_chaos([float(r["win_prob"]) for r in runners])
        chaos_list.append(chaos)
        eff_rank: ChaosRank = (
            chaos_ranks_override[leg_idx]
            if chaos_ranks_override is not None and leg_idx < len(chaos_ranks_override)
            else chaos.rank
        )
        effective_chaos_ranks.append(eff_rank)

        leg_no = leg_idx + 1
        locked = set(locked_map.get(leg_no, set()))
        excluded = set(excluded_map.get(leg_no, set())) - locked
        ranked = _rank_runners_for_strategy(runners, strategy, locked, excluded)
        ranked_by_leg.append(ranked)

        min_k = max(1, len([r for r in ranked if int(r["horse_no"]) in locked]))
        max_k = min(len(ranked), max(min_k, max_picks_per_leg))
        min_k_by_leg.append(min_k)
        max_k_by_leg.append(max_k)

    # Ensure budget is feasible given locked horses; if locked product exceeds max_tickets, honor locked
    min_prod = int(np.prod(min_k_by_leg))
    effective_max_tickets = max(max_tickets, min_prod)

    # Guard against extreme skew (e.g. 1-horse bank on a chaotic leg) in balance/solid when budget permits
    if strategy in ("balance", "solid"):
        chaotic_indices = sorted(
            [
                i
                for i in range(WIN5_NUM_LEGS)
                if effective_chaos_ranks[i] == "chaotic" and min_k_by_leg[i] < 2 and max_k_by_leg[i] >= 2
            ],
            key=lambda i: (-chaos_list[i].normalized_entropy, i),
        )
        cur_prod = min_prod
        for i in chaotic_indices:
            new_prod = (cur_prod // min_k_by_leg[i]) * 2
            if new_prod <= effective_max_tickets:
                min_k_by_leg[i] = 2
                cur_prod = new_prod
        min_prod = cur_prod

    # Precompute per-leg utility table U[leg][k]
    leg_utils: list[dict[int, float]] = []
    for leg_idx in range(WIN5_NUM_LEGS):
        u_map: dict[int, float] = {}
        ranked = ranked_by_leg[leg_idx]
        for k in range(min_k_by_leg[leg_idx], max_k_by_leg[leg_idx] + 1):
            u_map[k] = _leg_marginal_utility(ranked[:k], strategy, carry_over_in_yen)
        leg_utils.append(u_map)

    # Exact multiplicative DP: dp[prod] -> (best_utility, shape_tuple)
    dp: dict[int, tuple[float, tuple[int, ...]]] = {1: (0.0, ())}
    for leg_idx in range(WIN5_NUM_LEGS):
        next_dp: dict[int, tuple[float, tuple[int, ...]]] = {}
        u_map = leg_utils[leg_idx]
        # Remaining legs require at least remaining_min_prod
        rem_min = int(np.prod(min_k_by_leg[leg_idx + 1:])) if leg_idx + 1 < WIN5_NUM_LEGS else 1
        for prev_prod, (prev_val, prev_shape) in dp.items():
            for k, u_val in u_map.items():
                new_prod = prev_prod * k
                if new_prod * rem_min > effective_max_tickets:
                    continue
                cand_val = prev_val + u_val
                existing = next_dp.get(new_prod)
                if existing is None or cand_val > existing[0]:
                    next_dp[new_prod] = (cand_val, prev_shape + (k,))
        dp = next_dp

    # Select best final allocation across all feasible ticket counts <= effective_max_tickets
    if not dp:
        best_shape = tuple(min_k_by_leg)
    elif strategy == "high_payout":
        # For high_payout, re-rank top candidates by exact parimutuel EV (with minimum hit-prob floor)
        # Prefer spending near budget to avoid trivial 1-ticket degenerate maxima unless budget is tiny
        min_sensible_tickets = min(effective_max_tickets, max(min_prod, int(effective_max_tickets * 0.45)))
        candidates = [
            (val - 0.15 * float(np.log(max(1, prod))), prod, shape)
            for prod, (val, shape) in dp.items()
            if prod >= min_sensible_tickets
        ]
        if not candidates:
            candidates = [(val, prod, shape) for prod, (val, shape) in dp.items()]
        candidates.sort(key=lambda x: x[0], reverse=True)
        top_cands = candidates[:25]

        best_score = -1e18
        best_shape = top_cands[0][2]
        for _, _, shape in top_cands:
            picks = [
                [int(r["horse_no"]) for r in ranked_by_leg[i][: shape[i]]]
                for i in range(WIN5_NUM_LEGS)
            ]
            ev = evaluate_formation(leg_runners, picks, total_tickets, carry_over_in_yen)
            # Combine exact EV ratio with log hit-probability so it stays realistic and playable
            score = ev.ev_ratio * (max(1e-6, ev.hit_prob) ** 0.20)
            if score > best_score:
                best_score = score
                best_shape = shape
    else:
        # `solid` & `balance`: pure DP optimum (strictly monotonic in k, naturally uses budget tightly!)
        best_shape = max(dp.values(), key=lambda x: x[0])[1]

    selected_nos = [
        [int(r["horse_no"]) for r in ranked_by_leg[i][: best_shape[i]]]
        for i in range(WIN5_NUM_LEGS)
    ]
    evaluation = evaluate_formation(
        leg_runners=leg_runners,
        selected_horse_nos=selected_nos,
        total_tickets=total_tickets,
        carry_over_in_yen=carry_over_in_yen,
    )
    picks_detail = tuple(
        [
            {
                "horse_no": int(r["horse_no"]),
                "horse_name": r.get("horse_name", ""),
                "win_prob": round(float(r["win_prob"]), 4),
                "market_prob": round(float(r["market_prob"]), 4),
                "win_odds": round(float(r["win_odds"]), 1) if r.get("win_odds") is not None else None,
                "overlay": round(float(r["win_prob"]) / max(1e-6, float(r["market_prob"])), 3),
                "locked": int(r["horse_no"]) in locked_map.get(i + 1, set()),
            }
            for r in ranked_by_leg[i][: best_shape[i]]
        ]
        for i in range(WIN5_NUM_LEGS)
    )

    meta = STRATEGY_META[strategy]
    return StrategyPlan(
        strategy=strategy,
        name_jp=meta["name_jp"],
        description=meta["description"],
        budget_yen=budget_yen,
        evaluation=evaluation,
        chaos_by_leg=tuple(chaos_list),
        picks_detail=picks_detail,
    )


def build_uniform_plan(
    leg_runners: Sequence[Sequence[dict[str, Any]]],
    picks_per_leg: int = 2,
    total_tickets: int = DEFAULT_EXPECTED_TICKETS,
    carry_over_in_yen: int = 0,
) -> StrategyPlan:
    """Build equal-allocation baseline (default 2x2x2x2x2 = 32 tickets = 3,200 yen)."""
    chaos_list = tuple(
        assess_race_chaos([float(r["win_prob"]) for r in runners])
        for runners in leg_runners
    )
    ranked_by_leg = [
        sorted(runners, key=lambda r: float(r["win_prob"]), reverse=True)
        for runners in leg_runners
    ]
    selected_nos = [
        [int(r["horse_no"]) for r in ranked_by_leg[i][: min(picks_per_leg, len(ranked_by_leg[i]))]]
        for i in range(WIN5_NUM_LEGS)
    ]
    evaluation = evaluate_formation(
        leg_runners=leg_runners,
        selected_horse_nos=selected_nos,
        total_tickets=total_tickets,
        carry_over_in_yen=carry_over_in_yen,
    )
    picks_detail = tuple(
        [
            {
                "horse_no": int(r["horse_no"]),
                "horse_name": r.get("horse_name", ""),
                "win_prob": round(float(r["win_prob"]), 4),
                "market_prob": round(float(r["market_prob"]), 4),
                "win_odds": round(float(r["win_odds"]), 1) if r.get("win_odds") is not None else None,
                "overlay": round(float(r["win_prob"]) / max(1e-6, float(r["market_prob"])), 3),
                "locked": False,
            }
            for r in ranked_by_leg[i][: min(picks_per_leg, len(ranked_by_leg[i]))]
        ]
        for i in range(WIN5_NUM_LEGS)
    )
    meta = STRATEGY_META["uniform"]
    return StrategyPlan(
        strategy="uniform",
        name_jp=meta["name_jp"],
        description=meta["description"],
        budget_yen=evaluation.cost_yen,
        evaluation=evaluation,
        chaos_by_leg=chaos_list,
        picks_detail=picks_detail,
    )


def generate_all_strategy_plans(
    leg_runners: Sequence[Sequence[dict[str, Any]]],
    budget_yen: int = DEFAULT_BUDGET_YEN,
    total_tickets: int = DEFAULT_EXPECTED_TICKETS,
    carry_over_in_yen: int = 0,
    locked_horses: dict[int, set[int]] | None = None,
    excluded_horses: dict[int, set[int]] | None = None,
    chaos_ranks_override: Sequence[ChaosRank] | None = None,
) -> dict[str, StrategyPlan]:
    """Generate all 3 tilted WIN5 strategy plans simultaneously."""
    return {
        strat: optimize_formation_dp(
            leg_runners=leg_runners,
            strategy=strat,
            budget_yen=budget_yen,
            total_tickets=total_tickets,
            carry_over_in_yen=carry_over_in_yen,
            locked_horses=locked_horses,
            excluded_horses=excluded_horses,
            chaos_ranks_override=chaos_ranks_override,
        )
        for strat in ("balance", "solid", "high_payout")
    }
