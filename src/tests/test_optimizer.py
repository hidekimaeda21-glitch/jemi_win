"""Tests for Shannon entropy chaos classification and DP tilted WIN5 optimizer."""

from __future__ import annotations

from jemi_win.optimizer.entropy import assess_race_chaos
from jemi_win.optimizer.formation import (
    build_uniform_plan,
    generate_all_strategy_plans,
    optimize_formation_dp,
)


def _sample_five_legs() -> list[list[dict]]:
    """5 legs with distinct chaos profiles: solid, standard, chaotic, solid, chaotic."""
    # Leg 1: Solid (one heavy 55% favorite)
    leg1 = [
        {"horse_no": 1, "horse_name": "鉄板A", "win_prob": 0.55, "market_prob": 0.50, "win_odds": 1.6},
        {"horse_no": 2, "horse_name": "対抗A", "win_prob": 0.15, "market_prob": 0.18, "win_odds": 4.5},
        {"horse_no": 3, "horse_name": "単穴A", "win_prob": 0.10, "market_prob": 0.10, "win_odds": 8.0},
        {"horse_no": 4, "horse_name": "穴A1", "win_prob": 0.08, "market_prob": 0.05, "win_odds": 16.0},
        {"horse_no": 5, "horse_name": "穴A2", "win_prob": 0.06, "market_prob": 0.09, "win_odds": 9.0},
        {"horse_no": 6, "horse_name": "大穴A", "win_prob": 0.06, "market_prob": 0.08, "win_odds": 10.0},
    ]
    # Leg 2: Standard
    leg2 = [
        {"horse_no": 1, "horse_name": "標準B1", "win_prob": 0.28, "market_prob": 0.26, "win_odds": 3.0},
        {"horse_no": 2, "horse_name": "標準B2", "win_prob": 0.24, "market_prob": 0.20, "win_odds": 4.0},
        {"horse_no": 3, "horse_name": "標準B3", "win_prob": 0.16, "market_prob": 0.22, "win_odds": 3.6},
        {"horse_no": 4, "horse_name": "標準B4", "win_prob": 0.12, "market_prob": 0.10, "win_odds": 8.0},
        {"horse_no": 5, "horse_name": "標準B5", "win_prob": 0.10, "market_prob": 0.12, "win_odds": 6.6},
        {"horse_no": 6, "horse_name": "標準B6", "win_prob": 0.10, "market_prob": 0.10, "win_odds": 8.0},
    ]
    # Leg 3: Chaotic (10 evenly matched horses)
    leg3 = [
        {
            "horse_no": i + 1,
            "horse_name": f"波乱C{i+1}",
            "win_prob": p,
            "market_prob": q,
            "win_odds": round(0.8 / q, 1),
        }
        for i, (p, q) in enumerate(
            [
                (0.14, 0.16),
                (0.13, 0.10),
                (0.12, 0.08),
                (0.11, 0.13),
                (0.11, 0.07),
                (0.10, 0.12),
                (0.09, 0.11),
                (0.08, 0.10),
                (0.06, 0.07),
                (0.06, 0.06),
            ]
        )
    ]
    # Leg 4: Solid
    leg4 = [
        {"horse_no": 1, "horse_name": "鉄板D", "win_prob": 0.50, "market_prob": 0.48, "win_odds": 1.7},
        {"horse_no": 2, "horse_name": "対抗D", "win_prob": 0.18, "market_prob": 0.20, "win_odds": 4.0},
        {"horse_no": 3, "horse_name": "単穴D", "win_prob": 0.12, "market_prob": 0.12, "win_odds": 6.6},
        {"horse_no": 4, "horse_name": "穴D1", "win_prob": 0.10, "market_prob": 0.06, "win_odds": 13.0},
        {"horse_no": 5, "horse_name": "穴D2", "win_prob": 0.05, "market_prob": 0.07, "win_odds": 11.4},
        {"horse_no": 6, "horse_name": "穴D3", "win_prob": 0.05, "market_prob": 0.07, "win_odds": 11.4},
    ]
    # Leg 5: Chaotic
    leg5 = [
        {
            "horse_no": i + 1,
            "horse_name": f"波乱E{i+1}",
            "win_prob": p,
            "market_prob": q,
            "win_odds": round(0.8 / q, 1),
        }
        for i, (p, q) in enumerate(
            [
                (0.16, 0.18),
                (0.15, 0.11),
                (0.14, 0.10),
                (0.13, 0.14),
                (0.12, 0.08),
                (0.10, 0.13),
                (0.10, 0.14),
                (0.10, 0.12),
            ]
        )
    ]
    return [leg1, leg2, leg3, leg4, leg5]


def test_entropy_chaos_classification() -> None:
    legs = _sample_five_legs()
    c1 = assess_race_chaos([r["win_prob"] for r in legs[0]])
    c3 = assess_race_chaos([r["win_prob"] for r in legs[2]])
    assert c1.rank == "solid" and c1.rank_label_jp == "鉄板"
    assert c3.rank == "chaotic" and c3.rank_label_jp == "波乱"
    assert c3.normalized_entropy > c1.normalized_entropy


def test_dp_tilted_beats_uniform_under_same_budget() -> None:
    legs = _sample_five_legs()
    uniform = build_uniform_plan(legs, picks_per_leg=2)
    plans = generate_all_strategy_plans(legs, budget_yen=3200)

    assert uniform.evaluation.num_tickets == 32
    for name, plan in plans.items():
        assert plan.evaluation.cost_yen <= 3200, f"{name} exceeded budget"
        assert plan.evaluation.num_tickets >= 1

    # Solid DP plan MUST strictly beat 2x2x2x2x2 uniform in hit probability on uneven races
    assert plans["solid"].evaluation.hit_prob > uniform.evaluation.hit_prob
    # Solid plan should put fewer picks on solid leg 1 than chaotic leg 3
    assert plans["solid"].evaluation.shape[0] < plans["solid"].evaluation.shape[2]
    # High payout plan should achieve higher EV than uniform
    assert plans["high_payout"].evaluation.ev_ratio > uniform.evaluation.ev_ratio


def test_interactive_lock_and_exclude_constraints() -> None:
    legs = _sample_five_legs()
    plan = optimize_formation_dp(
        legs,
        strategy="balance",
        budget_yen=4800,
        locked_horses={1: {4}, 3: {5}},   # Force longshots #4 in leg1 and #5 in leg3
        excluded_horses={1: {1}, 4: {1}},  # Exclude heavy favorites #1 in leg1 & leg4
    )
    assert plan.evaluation.cost_yen <= 4800
    assert 4 in plan.evaluation.picks_per_leg[0]
    assert 1 not in plan.evaluation.picks_per_leg[0]
    assert 5 in plan.evaluation.picks_per_leg[2]
    assert 1 not in plan.evaluation.picks_per_leg[3]
