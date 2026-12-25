"""WIN5 market distortion (overlay) analysis and parimutuel payout / EV simulator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Sequence

import numpy as np

from jemi_win.config import (
    DEFAULT_EXPECTED_TICKETS,
    WIN5_MAX_PAYOUT_YEN,
    WIN5_PAYOUT_RATE,
    WIN5_UNIT_YEN,
)


@dataclass(frozen=True)
class ComboEvaluation:
    """Single 5-horse WIN5 combination evaluation."""

    horse_nos: tuple[int, int, int, int, int]
    hit_prob: float
    market_share_prod: float
    overlay_prod: float
    est_payout_yen: float
    expected_return_yen: float
    ev_ratio: float


@dataclass(frozen=True)
class FormationEvaluation:
    """Exact evaluation of a 5-leg WIN5 formation over all ticket combinations."""

    picks_per_leg: tuple[tuple[int, ...], ...]
    shape: tuple[int, int, int, int, int]
    shape_str: str
    num_tickets: int
    cost_yen: int
    hit_prob: float
    expected_return_yen: float
    ev_ratio: float
    min_est_payout_yen: float
    median_est_payout_yen: float
    max_est_payout_yen: float
    avg_overlay_prod: float


def compute_market_implied_probs(win_odds: Sequence[float]) -> np.ndarray:
    """Invert win odds and normalize to sum to 1.0 (removing JRA overround)."""
    odds = np.asarray(win_odds, dtype=float)
    odds = np.where((~np.isfinite(odds)) | (odds <= 1.0), np.nan, odds)
    if np.all(np.isnan(odds)):
        return np.full(len(odds), 1.0 / max(1, len(odds)))
    # Replace missing individual odds with conservative max observed odds
    fallback = float(np.nanmax(odds)) * 1.25
    odds = np.where(np.isnan(odds), fallback, odds)
    inv = 1.0 / odds
    total = float(np.sum(inv))
    return inv / total if total > 0 else np.full(len(odds), 1.0 / len(odds))


# Bayesian overlay shrinkage parameters (curbs 5-leg longshot EV compounding)
DEFAULT_OVERLAY_SHRINKAGE_K = 0.55
OVERLAY_SHRUNK_MIN = 0.50
OVERLAY_SHRUNK_MAX = 2.50


def shrink_overlay_ratio(
    raw_ov: float,
    k: float = DEFAULT_OVERLAY_SHRINKAGE_K,
    lo: float = OVERLAY_SHRUNK_MIN,
    hi: float = OVERLAY_SHRUNK_MAX,
) -> float:
    """Apply Bayesian shrinkage toward 1.0: `ov_shrunk = clip(1 + k * (ov - 1), lo, hi)`."""
    return float(np.clip(1.0 + k * (float(raw_ov) - 1.0), lo, hi))


def compute_overlay_ratios(
    ai_win_probs: Sequence[float],
    market_probs: Sequence[float],
    min_market_prob: float = 1e-4,
) -> np.ndarray:
    """Overlay ratio = AI calibrated win prob / market implied WIN5 share."""
    p = np.asarray(ai_win_probs, dtype=float)
    q = np.clip(np.asarray(market_probs, dtype=float), min_market_prob, 1.0)
    return p / q


def estimate_combo_payout(
    market_share_prod: float,
    total_tickets: int = DEFAULT_EXPECTED_TICKETS,
    carry_over_in_yen: int = 0,
    payout_rate: float = WIN5_PAYOUT_RATE,
    max_payout_yen: int = WIN5_MAX_PAYOUT_YEN,
) -> float:
    """Estimate expected WIN5 payout (yen per 100-yen ticket) conditional on winning.

    Uses the exact parimutuel Poisson winner-count expectation:
        Let Pool = payout_rate * 100 * total_tickets + carry_over_in_yen,
        and let lambda = total_tickets * market_share_prod be the expected number
        of other winning tickets. Then E[1 / (1 + K)] = (1 - exp(-lambda)) / lambda
        for K ~ Poisson(lambda), smoothly interpolating between sole-winner cap
        (when lambda -> 0) and Pool / lambda (when lambda >> 1).
    """
    n_t = max(1, int(total_tickets))
    pool = payout_rate * WIN5_UNIT_YEN * n_t + max(0, int(carry_over_in_yen))
    lam = max(0.0, float(n_t) * max(1e-12, float(market_share_prod)))
    if lam < 1e-7:
        inv_expected_winners = 1.0
    elif lam > 50.0:
        inv_expected_winners = 1.0 / lam
    else:
        inv_expected_winners = (1.0 - float(np.exp(-lam))) / lam

    raw_payout = pool * inv_expected_winners
    # JRA rounds down to 10-yen units and caps at 600,000,000 yen
    capped = min(float(max_payout_yen), raw_payout)
    return float(max(WIN5_UNIT_YEN, np.floor(capped / 10.0) * 10.0))


def evaluate_formation(
    leg_runners: Sequence[Sequence[dict]],
    selected_horse_nos: Sequence[Sequence[int]],
    total_tickets: int = DEFAULT_EXPECTED_TICKETS,
    carry_over_in_yen: int = 0,
    exact_combo_limit: int = 5_000,
) -> FormationEvaluation:
    """Evaluate exact WIN5 hit probability, payout distribution, and EV for a 5-leg formation.

    Args:
        leg_runners: 5 sequences of runner dicts, each having `horse_no`, `win_prob`, `market_prob`.
        selected_horse_nos: 5 sequences of selected horse numbers for WIN1..WIN5.
        total_tickets: Expected total WIN5 tickets sold on the day.
        carry_over_in_yen: Carryover amount brought into the event.
        exact_combo_limit: Enumerate all combinations exactly up to this count (always
            exact for budgets <= 20,000 yen = 200 tickets).
    """
    if len(leg_runners) != 5 or len(selected_horse_nos) != 5:
        raise ValueError("WIN5 formation requires exactly 5 legs.")

    leg_maps = [{int(r["horse_no"]): r for r in runners} for runners in leg_runners]
    picks_clean = tuple(tuple(int(h) for h in leg) for leg in selected_horse_nos)
    shape = tuple(len(leg) for leg in picks_clean)
    num_tickets = int(np.prod(shape))
    cost_yen = num_tickets * WIN5_UNIT_YEN
    shape_str = "×".join(str(k) for k in shape)

    if num_tickets == 0:
        return FormationEvaluation(
            picks_per_leg=picks_clean,
            shape=(shape[0], shape[1], shape[2], shape[3], shape[4]),
            shape_str=shape_str,
            num_tickets=0,
            cost_yen=0,
            hit_prob=0.0,
            expected_return_yen=0.0,
            ev_ratio=0.0,
            min_est_payout_yen=0.0,
            median_est_payout_yen=0.0,
            max_est_payout_yen=0.0,
            avg_overlay_prod=0.0,
        )

    # Exact hit probability = product of per-leg covered AI win probabilities
    leg_prob_sums = [
        sum(float(leg_maps[i][h]["win_prob"]) for h in picks_clean[i])
        for i in range(5)
    ]
    hit_prob = float(np.prod(leg_prob_sums))

    # Vectorized exact combination evaluation
    if num_tickets <= exact_combo_limit:
        q_lists = [[max(1e-6, float(leg_maps[i][h]["market_prob"])) for h in picks_clean[i]] for i in range(5)]
        ov_shrunk_lists = [
            [
                shrink_overlay_ratio(float(leg_maps[i][h]["win_prob"]) / max(1e-6, float(leg_maps[i][h]["market_prob"])))
                for h in picks_clean[i]
            ]
            for i in range(5)
        ]

        q_combos = np.array([float(np.prod(c)) for c in product(*q_lists)], dtype=float)
        ov_shrunk_combos = np.array([float(np.prod(c)) for c in product(*ov_shrunk_lists)], dtype=float)
        p_eff_combos = q_combos * ov_shrunk_combos

        n_t = max(1, int(total_tickets))
        pool = WIN5_PAYOUT_RATE * WIN5_UNIT_YEN * n_t + max(0, int(carry_over_in_yen))
        lam = np.maximum(1e-12, n_t * q_combos)
        inv_w = np.where(lam > 50.0, 1.0 / lam, np.where(lam < 1e-7, 1.0, (1.0 - np.exp(-lam)) / lam))
        payouts = np.minimum(float(WIN5_MAX_PAYOUT_YEN), pool * inv_w)
        payouts = np.maximum(float(WIN5_UNIT_YEN), np.floor(payouts / 10.0) * 10.0)

        exp_return = float(np.sum(p_eff_combos * payouts))
        ev_ratio = exp_return / cost_yen if cost_yen > 0 else 0.0
        min_pay = float(np.min(payouts))
        med_pay = float(np.median(payouts))
        max_pay = float(np.max(payouts))
        avg_ov = float(np.mean(ov_shrunk_combos))
    else:
        # Large-formation analytic approximation (using shrunk overlay)
        leg_ov_means = [
            float(
                np.mean(
                    [
                        shrink_overlay_ratio(
                            float(leg_maps[i][h]["win_prob"]) / max(1e-6, float(leg_maps[i][h]["market_prob"]))
                        )
                        for h in picks_clean[i]
                    ]
                )
            )
            for i in range(5)
        ]
        leg_q_min = [min(max(1e-6, float(leg_maps[i][h]["market_prob"])) for h in picks_clean[i]) for i in range(5)]
        leg_q_max = [max(max(1e-6, float(leg_maps[i][h]["market_prob"])) for h in picks_clean[i]) for i in range(5)]
        leg_q_med = [float(np.median([max(1e-6, float(leg_maps[i][h]["market_prob"])) for h in picks_clean[i]])) for i in range(5)]
        min_pay = estimate_combo_payout(float(np.prod(leg_q_max)), total_tickets, carry_over_in_yen)
        med_pay = estimate_combo_payout(float(np.prod(leg_q_med)), total_tickets, carry_over_in_yen)
        max_pay = estimate_combo_payout(float(np.prod(leg_q_min)), total_tickets, carry_over_in_yen)
        avg_ov = float(np.prod(leg_ov_means))
        pool_boost = 1.0 + max(0, carry_over_in_yen) / max(1.0, WIN5_PAYOUT_RATE * WIN5_UNIT_YEN * total_tickets)
        ev_ratio = WIN5_PAYOUT_RATE * pool_boost * avg_ov
        exp_return = ev_ratio * cost_yen

    return FormationEvaluation(
        picks_per_leg=picks_clean,
        shape=(shape[0], shape[1], shape[2], shape[3], shape[4]),
        shape_str=shape_str,
        num_tickets=num_tickets,
        cost_yen=cost_yen,
        hit_prob=hit_prob,
        expected_return_yen=exp_return,
        ev_ratio=ev_ratio,
        min_est_payout_yen=min_pay,
        median_est_payout_yen=med_pay,
        max_est_payout_yen=max_pay,
        avg_overlay_prod=avg_ov,
    )


def audit_payout_simulator(
    actual_payouts: Sequence[float],
    winner_market_share_prods: Sequence[float],
    total_tickets_list: Sequence[int],
    carry_over_in_list: Sequence[int],
) -> dict[str, float]:
    """Audit simulated WIN5 payout accuracy against actual official JRA payouts."""
    est_logs: list[float] = []
    act_logs: list[float] = []
    ratios: list[float] = []
    for act, q_prod, n_t, co in zip(
        actual_payouts, winner_market_share_prods, total_tickets_list, carry_over_in_list
    ):
        if act is None or act <= 0 or q_prod <= 0:
            continue
        est = estimate_combo_payout(q_prod, total_tickets=int(n_t or DEFAULT_EXPECTED_TICKETS), carry_over_in_yen=int(co or 0))
        est_logs.append(float(np.log10(max(100.0, est))))
        act_logs.append(float(np.log10(max(100.0, float(act)))))
        ratios.append(est / float(act))
    if len(est_logs) < 3:
        return {"n_events": float(len(est_logs)), "log10_corr": 0.0, "log10_mae": 0.0, "median_est_to_actual_ratio": 1.0}
    corr = float(np.corrcoef(est_logs, act_logs)[0, 1])
    mae = float(np.mean(np.abs(np.array(est_logs) - np.array(act_logs))))
    med_ratio = float(np.median(ratios))
    return {
        "n_events": float(len(est_logs)),
        "log10_corr": round(corr, 4),
        "log10_mae": round(mae, 4),
        "median_est_to_actual_ratio": round(med_ratio, 4),
    }
