"""Tests for WIN5 market implied share, overlay ratios, and parimutuel payout/EV simulator."""

from __future__ import annotations

import numpy as np

from jemi_win.config import WIN5_MAX_PAYOUT_YEN
from jemi_win.market.overlay import (
    audit_payout_simulator,
    compute_market_implied_probs,
    compute_overlay_ratios,
    estimate_combo_payout,
    evaluate_formation,
)


def test_market_implied_probs_and_overlay() -> None:
    odds = [2.0, 4.0, 8.0, 16.0]
    q = compute_market_implied_probs(odds)
    assert abs(float(np.sum(q)) - 1.0) < 1e-9
    assert q[0] > q[1] > q[2] > q[3]

    ai_p = [0.40, 0.30, 0.20, 0.10]
    ov = compute_overlay_ratios(ai_p, q)
    # Horse 3 (ai=0.20 vs q=0.1333) has strong positive overlay > 1.0
    assert ov[2] > 1.4
    assert ov[0] < 0.85


def test_payout_matches_official_jra_carryover_math() -> None:
    # Real JRA 2026-09-20 numbers: 23,352,972 tickets, 267,163,960 carryover -> 14 winners = 135,848,000 yen
    total_tickets = 23_352_972
    carry_in = 267_163_960
    # When expected winners lambda = 14, payout ~ (0.70*100*N + CO) / 14 = 135,848,000
    q_prod = 14.0 / total_tickets
    est = estimate_combo_payout(q_prod, total_tickets=total_tickets, carry_over_in_yen=carry_in)
    assert abs(est - 135_848_000) / 135_848_000 < 0.005

    # Sole longshot combo must cap cleanly at 600,000,000 yen
    cap_est = estimate_combo_payout(1e-11, total_tickets=20_000_000, carry_over_in_yen=300_000_000)
    assert cap_est == float(WIN5_MAX_PAYOUT_YEN)


def test_evaluate_formation_exact_combinations() -> None:
    leg_runners = [
        [
            {"horse_no": 1, "win_prob": 0.50, "market_prob": 0.40},
            {"horse_no": 2, "win_prob": 0.30, "market_prob": 0.30},
            {"horse_no": 3, "win_prob": 0.20, "market_prob": 0.30},
        ]
        for _ in range(5)
    ]
    ev = evaluate_formation(
        leg_runners=leg_runners,
        selected_horse_nos=[[1], [1, 2], [1, 2], [1, 2], [1, 2]],
        total_tickets=6_000_000,
        carry_over_in_yen=0,
    )
    assert ev.num_tickets == 16
    assert ev.cost_yen == 1600
    assert ev.shape_str == "1×2×2×2×2"
    assert abs(ev.hit_prob - (0.50 * (0.80 ** 4))) < 1e-9
    assert ev.min_est_payout_yen <= ev.median_est_payout_yen <= ev.max_est_payout_yen
    # Positive overlay on horse 1 should produce EV > 0.70 base return
    assert ev.ev_ratio > 0.70


def test_audit_payout_simulator() -> None:
    audit = audit_payout_simulator(
        actual_payouts=[50_000, 300_000, 2_500_000, 25_000_000],
        winner_market_share_prods=[1.5e-3, 2.5e-4, 3.0e-5, 3.0e-6],
        total_tickets_list=[6_000_000] * 4,
        carry_over_in_list=[0, 0, 0, 0],
    )
    assert audit["n_events"] == 4.0
    assert audit["log10_corr"] > 0.99
