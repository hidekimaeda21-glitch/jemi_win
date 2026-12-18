"""Evaluation metrics specialized for 1st-place (WIN) probability accuracy."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin calibration curve data."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    n = len(y_t)
    if n == 0:
        return 0.0, []

    # Quantile-hybrid bins focused on realistic horse win probability range [0, 0.7]
    edges = np.array([0.0, 0.02, 0.04, 0.07, 0.10, 0.15, 0.20, 0.28, 0.38, 0.55, 1.0001])
    if n_bins != 10:
        edges = np.linspace(0.0, 1.0001, n_bins + 1)

    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (y_p >= lo) & (y_p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        mean_pred = float(np.mean(y_p[mask]))
        mean_true = float(np.mean(y_t[mask]))
        ece += (cnt / n) * abs(mean_pred - mean_true)
        bins_out.append(
            {
                "bin_low": round(lo, 4),
                "bin_high": round(min(1.0, hi), 4),
                "count": cnt,
                "mean_pred": round(mean_pred, 5),
                "mean_actual": round(mean_true, 5),
                "gap": round(mean_pred - mean_true, 5),
            }
        )
    return float(ece), bins_out


def compute_win_metrics(
    df: pd.DataFrame,
    prob_col: str = "win_prob",
    target_col: str = "target_win",
    race_id_col: str = "race_id",
) -> dict[str, Any]:
    """Compute comprehensive 1st-place prediction accuracy & calibration metrics.

    Metrics included:
    - win_logloss: Binary log loss across all runners
    - race_winner_nll: Average -log(p_winner) across races (strict proper score for race winner)
    - brier_score: Brier score for 1st place
    - win_auc: ROC-AUC for distinguishing 1st place from 2nd-and-lower
    - win_ece: Expected Calibration Error
    - top1_hit_rate / top2_hit_rate / top3_hit_rate: Race-level winner recall
    - prob_sum_max_err: Verification that per-race probabilities sum to 1.000
    - calibration_bins: Ready-to-plot calibration curve points
    """
    y_true = df[target_col].to_numpy(dtype=int)
    y_prob = np.clip(df[prob_col].to_numpy(dtype=float), 1e-7, 1.0 - 1e-7)

    ll = float(log_loss(y_true, y_prob, labels=[0, 1]))
    bs = float(brier_score_loss(y_true, y_prob))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else 0.5
    ece, cal_bins = expected_calibration_error(y_true, y_prob)

    # Race-level metrics
    top1_hits = 0
    top2_hits = 0
    top3_hits = 0
    winner_nlls: list[float] = []
    sum_errs: list[float] = []
    n_races = 0

    for _, grp in df.groupby(race_id_col, sort=False):
        n_races += 1
        probs = grp[prob_col].to_numpy(dtype=float)
        targets = grp[target_col].to_numpy(dtype=int)
        sum_errs.append(abs(float(np.sum(probs)) - 1.0))

        order = np.argsort(-probs)
        win_indices = set(np.where(targets == 1)[0].tolist())
        if not win_indices:
            continue
        if order[0] in win_indices:
            top1_hits += 1
        if any(idx in win_indices for idx in order[:2]):
            top2_hits += 1
        if any(idx in win_indices for idx in order[:3]):
            top3_hits += 1
        # Winner NLL (sum probs of winners in case of dead heat)
        p_win = float(np.clip(np.sum(probs[list(win_indices)]), 1e-7, 1.0))
        winner_nlls.append(-float(np.log(p_win)))

    return {
        "num_races": n_races,
        "num_runners": int(len(df)),
        "win_logloss": round(ll, 5),
        "race_winner_nll": round(float(np.mean(winner_nlls)) if winner_nlls else 0.0, 5),
        "brier_score": round(bs, 5),
        "win_auc": round(auc, 5),
        "win_ece": round(ece, 5),
        "top1_hit_rate": round(top1_hits / max(1, n_races), 4),
        "top2_hit_rate": round(top2_hits / max(1, n_races), 4),
        "top3_hit_rate": round(top3_hits / max(1, n_races), 4),
        "prob_sum_max_err": round(float(max(sum_errs)) if sum_errs else 0.0, 8),
        "calibration_bins": cal_bins,
    }
