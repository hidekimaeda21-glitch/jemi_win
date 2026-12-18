"""Race-level Softmax normalization and Benter multinomial NLL + Platt/Isotonic calibration."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def race_softmax(raw_scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert raw per-runner logits/scores within a single race into probabilities summing to 1.0."""
    t = max(float(temperature), 1e-4)
    scaled = np.asarray(raw_scores, dtype=float) / t
    scaled = scaled - np.max(scaled)
    exp_s = np.exp(scaled)
    total = float(np.sum(exp_s))
    if total <= 0 or not np.isfinite(total):
        return np.full(len(raw_scores), 1.0 / max(1, len(raw_scores)))
    return exp_s / total


def normalize_race_probs(probs: np.ndarray, race_ids: np.ndarray) -> np.ndarray:
    """Normalize positive runner probabilities so every race sums to exactly 1.0."""
    out = np.zeros(len(probs), dtype=float)
    s = pd.Series(race_ids)
    for _, idx in s.groupby(s, sort=False).groups.items():
        idx_arr = np.asarray(idx, dtype=int)
        p = np.clip(probs[idx_arr], 1e-7, 1.0)
        tot = float(np.sum(p))
        out[idx_arr] = p / tot if tot > 0 else np.full(len(idx_arr), 1.0 / len(idx_arr))
    return out


class RaceWinCalibrator:
    """Two-stage Benter conditional-logit + Platt/Isotonic win probability calibrator.

    Stage 1 (Exact Race-Level Conditional Logit / Softmax):
        Fits `(ability_weight, market_weight)` by minimizing exact per-race winner
        multinomial negative log-likelihood:
            L = -(1/R) * sum_r log Softmax(w_a * z_ability + w_m * log(q_market))_{winner_r}
        This simultaneously learns the optimal contribution of our 1st-place fundamental
        LightGBM model AND corrects JRA's favorite-longshot market bias (`w_m`).
    Stage 2 (Optional Post-Calibration):
        Applies Platt or Isotonic probability calibration on top of Stage 1 probabilities,
        followed by exact race-level renormalization so `sum_i p_{r,i} == 1.0` holds identically.
    """

    def __init__(
        self,
        method: Literal["platt", "isotonic", "temperature"] = "temperature",
        use_market_blend: bool = True,
        min_ability_weight: float = 0.08,
    ) -> None:
        self.method = method
        self.use_market_blend = use_market_blend
        self.min_ability_weight = float(min_ability_weight)
        self.ability_weight: float = 1.0
        self.market_weight: float = 0.0
        self.temperature: float = 1.0
        self._platt: LogisticRegression | None = None
        self._iso: IsotonicRegression | None = None
        self._fitted: bool = False

    def _combine_scores(
        self,
        raw_logits: np.ndarray,
        market_probs: np.ndarray | None,
        ability_weight: float,
        market_weight: float,
    ) -> np.ndarray:
        a_part = ability_weight * np.asarray(raw_logits, dtype=float)
        if self.use_market_blend and market_probs is not None:
            m_log = np.log(np.clip(market_probs, 1e-6, 1.0))
            return a_part + market_weight * m_log
        return a_part

    def _race_softmax_all(
        self,
        combined_scores: np.ndarray,
        race_groups: list[np.ndarray],
    ) -> np.ndarray:
        probs = np.zeros(len(combined_scores), dtype=float)
        for idx in race_groups:
            probs[idx] = race_softmax(combined_scores[idx], temperature=1.0)
        return probs

    def fit(
        self,
        raw_logits: np.ndarray,
        y_true: np.ndarray,
        race_ids: np.ndarray,
        market_probs: np.ndarray | None = None,
    ) -> "RaceWinCalibrator":
        logits = np.asarray(raw_logits, dtype=float)
        y = np.asarray(y_true, dtype=int)
        s = pd.Series(race_ids)
        race_groups = [np.asarray(idx, dtype=int) for idx in s.groupby(s, sort=False).groups.values()]

        # Precompute winner indices per race for fast exact multinomial NLL
        race_winners = [idx[y[idx] == 1] for idx in race_groups]

        if self.use_market_blend and market_probs is not None:
            def loss_fn(params: np.ndarray) -> float:
                w_a, w_m = float(params[0]), float(params[1])
                comb = self._combine_scores(logits, market_probs, w_a, w_m)
                nll_sum = 0.0
                n_valid = 0
                for idx, w_idx in zip(race_groups, race_winners):
                    if len(w_idx) == 0:
                        continue
                    sc = comb[idx]
                    sc_max = float(np.max(sc))
                    log_z = sc_max + float(np.log(np.sum(np.exp(sc - sc_max))))
                    # Exact log-likelihood of winner(s) in this race
                    for wi in w_idx:
                        nll_sum -= (float(comb[wi]) - log_z) / len(w_idx)
                    n_valid += 1
                reg = 1e-3 * ((w_a - 0.25) ** 2 + (w_m - 1.0) ** 2)
                return (nll_sum / max(1, n_valid)) + reg

            res = minimize(
                loss_fn,
                x0=np.array([0.25, 0.95]),
                method="L-BFGS-B",
                bounds=[(self.min_ability_weight, 3.0), (0.3, 1.6)],
            )
            self.ability_weight = float(res.x[0])
            self.market_weight = float(res.x[1])
            self.temperature = 1.0 / max(1e-4, self.ability_weight)
        else:
            def loss_fn_pure(params: np.ndarray) -> float:
                w_a = float(params[0])
                comb = w_a * logits
                nll_sum = 0.0
                n_valid = 0
                for idx, w_idx in zip(race_groups, race_winners):
                    if len(w_idx) == 0:
                        continue
                    sc = comb[idx]
                    sc_max = float(np.max(sc))
                    log_z = sc_max + float(np.log(np.sum(np.exp(sc - sc_max))))
                    for wi in w_idx:
                        nll_sum -= (float(comb[wi]) - log_z) / len(w_idx)
                    n_valid += 1
                return nll_sum / max(1, n_valid)

            res = minimize(loss_fn_pure, x0=np.array([1.0]), method="L-BFGS-B", bounds=[(0.05, 5.0)])
            self.ability_weight = float(res.x[0])
            self.market_weight = 0.0
            self.temperature = 1.0 / max(1e-4, self.ability_weight)

        stage1_probs = self._race_softmax_all(
            self._combine_scores(logits, market_probs, self.ability_weight, self.market_weight),
            race_groups,
        )

        if self.method == "platt":
            eps = 1e-6
            logit_p = np.log(np.clip(stage1_probs, eps, 1.0 - eps) / np.clip(1.0 - stage1_probs, eps, 1.0 - eps))
            lr = LogisticRegression(solver="lbfgs")
            lr.fit(logit_p.reshape(-1, 1), y)
            self._platt = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=0.98, out_of_bounds="clip")
            iso.fit(stage1_probs, y)
            self._iso = iso

        self._fitted = True
        return self

    def transform(
        self,
        raw_logits: np.ndarray,
        race_ids: np.ndarray,
        market_probs: np.ndarray | None = None,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RaceWinCalibrator must be fitted before transform().")

        logits = np.asarray(raw_logits, dtype=float)
        s = pd.Series(race_ids)
        race_groups = [np.asarray(idx, dtype=int) for idx in s.groupby(s, sort=False).groups.values()]

        stage1_probs = self._race_softmax_all(
            self._combine_scores(logits, market_probs, self.ability_weight, self.market_weight),
            race_groups,
        )

        if self.method == "platt" and self._platt is not None:
            eps = 1e-6
            logit_p = np.log(np.clip(stage1_probs, eps, 1.0 - eps) / np.clip(1.0 - stage1_probs, eps, 1.0 - eps))
            cal = self._platt.predict_proba(logit_p.reshape(-1, 1))[:, 1]
            return normalize_race_probs(cal, race_ids)

        if self.method == "isotonic" and self._iso is not None:
            cal = self._iso.predict(stage1_probs)
            return normalize_race_probs(cal, race_ids)

        return stage1_probs
