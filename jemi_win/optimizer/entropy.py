"""Race chaos / competitiveness assessment using Shannon entropy and probability concentration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from jemi_win.config import (
    CHAOS_CHAOTIC_MAX_TOP1_PROB,
    CHAOS_CHAOTIC_MIN_NORM_ENTROPY,
    CHAOS_SOLID_MAX_NORM_ENTROPY,
    CHAOS_SOLID_MIN_TOP1_PROB,
)

ChaosRank = Literal["solid", "standard", "chaotic"]

CHAOS_LABELS_JP: dict[ChaosRank, str] = {
    "solid": "鉄板",
    "standard": "標準",
    "chaotic": "波乱",
}


@dataclass(frozen=True)
class ChaosAssessment:
    """Quantitative chaos metrics and recommended pick band for a single WIN5 leg."""

    shannon_entropy: float
    normalized_entropy: float
    effective_contenders: float
    top1_prob: float
    top2_prob_sum: float
    top3_prob_sum: float
    rank: ChaosRank
    rank_label_jp: str
    recommended_min_picks: int
    recommended_max_picks: int


def assess_race_chaos(win_probs: Sequence[float]) -> ChaosAssessment:
    """Classify a WIN5 leg into 鉄板 (solid) / 標準 (standard) / 波乱 (chaotic)."""
    p = np.asarray(win_probs, dtype=float)
    p = p[p > 0]
    n = len(p)
    if n == 0:
        return ChaosAssessment(0.0, 0.0, 1.0, 1.0, 1.0, 1.0, "solid", "鉄板", 1, 1)

    p = p / float(np.sum(p))
    sorted_p = np.sort(p)[::-1]
    top1 = float(sorted_p[0])
    top2_sum = float(np.sum(sorted_p[:2]))
    top3_sum = float(np.sum(sorted_p[:3]))

    entropy = -float(np.sum(p * np.log2(np.clip(p, 1e-12, 1.0))))
    max_entropy = float(np.log2(max(2, n)))
    norm_entropy = float(np.clip(entropy / max_entropy, 0.0, 1.0))
    n_eff = float(2.0 ** entropy)

    if norm_entropy <= CHAOS_SOLID_MAX_NORM_ENTROPY or top1 >= CHAOS_SOLID_MIN_TOP1_PROB:
        rank: ChaosRank = "solid"
        rec_min, rec_max = 1, 2
    elif norm_entropy >= CHAOS_CHAOTIC_MIN_NORM_ENTROPY or top1 <= CHAOS_CHAOTIC_MAX_TOP1_PROB:
        rank = "chaotic"
        rec_min, rec_max = 3, 5
    else:
        rank = "standard"
        rec_min, rec_max = 2, 3

    return ChaosAssessment(
        shannon_entropy=round(entropy, 4),
        normalized_entropy=round(norm_entropy, 4),
        effective_contenders=round(n_eff, 2),
        top1_prob=round(top1, 4),
        top2_prob_sum=round(top2_sum, 4),
        top3_prob_sum=round(top3_sum, 4),
        rank=rank,
        rank_label_jp=CHAOS_LABELS_JP[rank],
        recommended_min_picks=rec_min,
        recommended_max_picks=rec_max,
    )
