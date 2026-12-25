"""Strict leakage-free time-series walk-forward validation for JRA WIN5."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from jemi_win.config import (
    DEFAULT_BUDGET_YEN,
    DEFAULT_CALIBRATION_METHOD,
    DEFAULT_EXPECTED_TICKETS,
    DEFAULT_VER21_SOFTMAX_TEMP,
    DEFAULT_VER21_WEIGHT,
)
from jemi_win.db.repository import DatabaseRepository
from jemi_win.features.win_features import build_win_feature_table
from jemi_win.market.overlay import audit_payout_simulator
from jemi_win.model.metrics import compute_win_metrics
from jemi_win.model.ver21_scoring import blend_lgbm_and_ver21_probs, score_race_ver21
from jemi_win.model.win_model import WinLightGBMModel
from jemi_win.optimizer.entropy import ChaosRank, assess_race_chaos
from jemi_win.optimizer.formation import (
    StrategyPlan,
    build_uniform_plan,
    generate_all_strategy_plans,
)
from jemi_win.predict import merge_chaos_rank

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardConfig:
    """Configuration for expanding-window WIN5 walk-forward evaluation."""

    budget_yen: int = DEFAULT_BUDGET_YEN  # 3,200 yen = 32 tickets (apples-to-apples with 2^5=32)
    min_train_events: int = 40
    retrain_every_events: int = 10
    calibration_method: Literal["platt", "isotonic", "temperature"] = DEFAULT_CALIBRATION_METHOD
    use_market_blend: bool = True
    use_ver21_blend: bool = True
    ver21_weight: float = DEFAULT_VER21_WEIGHT
    ver21_softmax_temperature: float = DEFAULT_VER21_SOFTMAX_TEMP
    uniform_picks_per_leg: int = 2
    model_version: str = "jemi-win-lgbm-ver21-v2"
    random_state: int = 42


def _parse_winner_set(row_group: pd.DataFrame) -> set[int]:
    """Extract all 1st-place horse numbers for a leg (handles dead heats cleanly)."""
    winners = set(
        int(h)
        for h in row_group.loc[row_group["target_win"] == 1, "horse_no"].tolist()
    )
    return winners


def _summarize_strategy_events(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    hits_5 = sum(1 for r in rows if r["is_win5_hit"] == 1)
    hits_4 = sum(1 for r in rows if r["legs_hit"] == 4)
    hits_3plus = sum(1 for r in rows if r["legs_hit"] >= 3)
    total_cost = sum(int(r["cost_yen"]) for r in rows)
    total_payout = sum(int(r["actual_payout_yen"]) for r in rows)
    roi = (total_payout / total_cost) if total_cost > 0 else 0.0

    # Max consecutive losing WIN5 days
    max_losing_streak = 0
    cur_streak = 0
    for r in rows:
        if r["is_win5_hit"] == 1:
            cur_streak = 0
        else:
            cur_streak += 1
            if cur_streak > max_losing_streak:
                max_losing_streak = cur_streak

    avg_tickets = float(np.mean([r["num_tickets"] for r in rows]))
    avg_pred_hit = float(np.mean([r["predicted_hit_prob"] for r in rows]))
    avg_legs_hit = float(np.mean([r["legs_hit"] for r in rows]))
    avg_ev = float(np.mean([r["expected_value"] for r in rows]))

    return {
        "num_events": n,
        "win5_hits": hits_5,
        "win5_hit_rate": round(hits_5 / n, 4),
        "near_miss_4of5": hits_4,
        "near_miss_4of5_rate": round(hits_4 / n, 4),
        "pass_3of5_plus": hits_3plus,
        "pass_3of5_plus_rate": round(hits_3plus / n, 4),
        "avg_legs_hit": round(avg_legs_hit, 3),
        "avg_tickets": round(avg_tickets, 2),
        "total_cost_yen": total_cost,
        "total_payout_yen": total_payout,
        "net_profit_yen": total_payout - total_cost,
        "roi": round(roi, 4),
        "roi_pct": round(roi * 100.0, 2),
        "max_losing_streak": max_losing_streak,
        "avg_predicted_hit_prob": round(avg_pred_hit, 5),
        "expected_hits_sum": round(float(np.sum([r["predicted_hit_prob"] for r in rows])), 3),
        "avg_simulated_ev": round(avg_ev, 4),
    }


def run_walk_forward_backtest(
    events_df: pd.DataFrame,
    entries_df: pd.DataFrame,
    past_races_df: pd.DataFrame | None = None,
    config: WalkForwardConfig | None = None,
    repo: DatabaseRepository | None = None,
) -> dict[str, Any]:
    """Execute strict expanding-window walk-forward validation with zero future leakage.

    Temporal guarantee:
      1. `build_win_feature_table` computes every horse/jockey/trainer/pace feature
         strictly from races with `race_date < target_race_date`.
      2. For every test block `[t_start .. t_end)`, `WinLightGBMModel` is trained
         and calibrated strictly on events with `event_date < test_block_first_date`.
      3. Strategy formations are selected using ONLY out-of-sample predicted win
         probabilities and pre-race market odds, then scored against actual
         official JRA WIN5 results and official JRA payouts.
    """
    cfg = config or WalkForwardConfig()
    feat_df = build_win_feature_table(entries_df, past_races_df)
    if feat_df.empty:
        raise ValueError("Feature table is empty; cannot run walk-forward validation.")

    # Keep only complete 5-leg WIN5 events
    leg_counts = feat_df.groupby("event_id")["leg_no"].nunique()
    valid_event_ids = set(leg_counts[leg_counts == 5].index.tolist())
    events_clean = (
        events_df[events_df["event_id"].isin(valid_event_ids)]
        .sort_values(["event_date", "event_id"])
        .reset_index(drop=True)
    )
    event_ids = events_clean["event_id"].tolist()
    n_total = len(event_ids)

    min_train = cfg.min_train_events if cfg.min_train_events < n_total else max(5, int(n_total * 0.35))
    if n_total <= min_train:
        raise ValueError(f"Need more than {min_train} complete WIN5 events, got {n_total}.")

    logger.info(
        "Starting strict walk-forward validation: total=%d events, warmup=%d, test=%d, budget=%d yen",
        n_total,
        min_train,
        n_total - min_train,
        cfg.budget_yen,
    )

    events_lookup = events_clean.set_index("event_id").to_dict("index")
    oos_frames: list[pd.DataFrame] = []
    last_model: WinLightGBMModel | None = None
    retrain_count = 0

    for block_start in range(min_train, n_total, cfg.retrain_every_events):
        block_end = min(n_total, block_start + cfg.retrain_every_events)
        test_ids = event_ids[block_start:block_end]
        first_test_date = str(events_lookup[test_ids[0]]["event_date"])

        # STRICT temporal cutoff: training data strictly BEFORE first_test_date
        train_slice = feat_df[
            (feat_df["event_id"].isin(valid_event_ids))
            & (feat_df["event_date"] < first_test_date)
        ]
        test_slice = feat_df[feat_df["event_id"].isin(test_ids)].copy()

        if train_slice.empty or test_slice.empty:
            continue

        model = WinLightGBMModel(
            feature_cols=None,
            calibration_method=cfg.calibration_method,
            use_market_blend=cfg.use_market_blend,
            random_state=cfg.random_state,
        )
        model.fit(train_slice)
        test_slice["lgbm_win_prob"] = model.predict_win_proba(test_slice)
        oos_frames.append(test_slice)
        last_model = model
        retrain_count += 1

    if not oos_frames:
        raise RuntimeError("No out-of-sample predictions were produced.")

    oos_df = pd.concat(oos_frames, ignore_index=True)

    # Apply strictly odds-free Ver.2.1 100pt scoring & log-linear probability blending
    ver21_probs_arr = np.zeros(len(oos_df), dtype=float)
    ver21_blended_arr = np.zeros(len(oos_df), dtype=float)
    race_chaos_meta: dict[str, tuple[str, float]] = {}
    for rid, idx_labels in oos_df.groupby("race_id", sort=False).groups.items():
        pos = np.asarray(idx_labels, dtype=int)
        scored_r, v21_sum = score_race_ver21(
            oos_df.iloc[pos],
            softmax_temperature=cfg.ver21_softmax_temperature,
        )
        v_p = scored_r["ver21_win_prob"].to_numpy(dtype=float)
        ver21_probs_arr[pos] = v_p
        ver21_blended_arr[pos] = blend_lgbm_and_ver21_probs(
            lgbm_probs=oos_df["lgbm_win_prob"].to_numpy(dtype=float)[pos],
            ver21_probs=v_p,
            ver21_weight=cfg.ver21_weight,
        )
        race_chaos_meta[str(rid)] = (v21_sum.ver21_chaos_rank, float(v21_sum.race_chaos_deduction))

    oos_df["ver21_win_prob"] = ver21_probs_arr
    oos_df["ver21_blended_prob"] = ver21_blended_arr
    oos_df["win_prob"] = ver21_blended_arr if cfg.use_ver21_blend else oos_df["lgbm_win_prob"].to_numpy(dtype=float)

    # 1. Model vs Market (and LightGBM-only vs Ver.2.1-blended) 1st-place accuracy metrics
    ai_metrics = compute_win_metrics(oos_df, prob_col="win_prob", target_col="target_win")
    lgbm_only_metrics = compute_win_metrics(oos_df, prob_col="lgbm_win_prob", target_col="target_win")
    ver21_blended_metrics = compute_win_metrics(oos_df, prob_col="ver21_blended_prob", target_col="target_win")
    market_metrics = compute_win_metrics(oos_df, prob_col="market_implied_prob", target_col="target_win")

    # 2. Simulate WIN5 betting across all out-of-sample events
    strategy_rows: dict[str, list[dict[str, Any]]] = {
        "uniform": [],
        "balance": [],
        "solid": [],
        "high_payout": [],
    }
    event_audit_log: list[dict[str, Any]] = []
    payout_audit_actuals: list[float] = []
    payout_audit_qprods: list[float] = []
    payout_audit_tickets: list[int] = []
    payout_audit_cos: list[int] = []

    oos_event_ids = [eid for eid in event_ids if eid in set(oos_df["event_id"].unique())]
    for eid in oos_event_ids:
        ev_meta = events_lookup[eid]
        ev_df = oos_df[oos_df["event_id"] == eid]

        leg_runners: list[list[dict[str, Any]]] = []
        chaos_ranks_for_opt: list[ChaosRank] = []
        winners_by_leg: list[set[int]] = []
        leg_summaries: list[dict[str, Any]] = []
        winner_q_prod = 1.0

        valid_event = True
        for leg_no in range(1, 6):
            ldf = ev_df[ev_df["leg_no"] == leg_no].sort_values("horse_no")
            if ldf.empty:
                valid_event = False
                break
            runners = [
                {
                    "horse_no": int(r["horse_no"]),
                    "horse_name": str(r["horse_name"]),
                    "win_prob": float(r["win_prob"]),
                    "market_prob": float(r["market_implied_prob"]),
                    "win_odds": float(r["win_odds"]),
                    "popularity": int(r["popularity"]),
                    "target_win": int(r["target_win"]),
                }
                for _, r in ldf.iterrows()
            ]
            leg_runners.append(runners)
            rid_str = str(ldf["race_id"].iloc[0])
            ent_chaos = assess_race_chaos([r["win_prob"] for r in runners])
            v21_rank, v21_ded = race_chaos_meta.get(rid_str, ("standard", 0.0))
            c_rank, _, _, _ = merge_chaos_rank(ent_chaos.rank, v21_rank, v21_ded)
            chaos_ranks_for_opt.append(c_rank)

            w_set = _parse_winner_set(ldf)
            winners_by_leg.append(w_set)
            w_q = sum(r["market_prob"] for r in runners if r["horse_no"] in w_set)
            winner_q_prod *= max(1e-6, w_q)
            leg_summaries.append(
                {
                    "leg_no": leg_no,
                    "race_name": str(ldf["race_name"].iloc[0]),
                    "venue_name": str(ldf["venue_name"].iloc[0]),
                    "winner_horse_nos": sorted(w_set),
                }
            )
        if not valid_event:
            continue

        # Note: use pre-event known carryover_in; use conservative average pool (NOT future final total_tickets)
        carry_in = int(ev_meta.get("carry_over_in_yen") or 0)
        est_pool_tickets = DEFAULT_EXPECTED_TICKETS * (2 if carry_in >= 100_000_000 else 1)
        actual_payout = int(ev_meta.get("payout_yen") or 0)
        payout_audit_actuals.append(float(actual_payout))
        payout_audit_qprods.append(winner_q_prod)
        payout_audit_tickets.append(int(ev_meta.get("total_tickets") or DEFAULT_EXPECTED_TICKETS))
        payout_audit_cos.append(carry_in)

        tilted_plans = generate_all_strategy_plans(
            leg_runners=leg_runners,
            budget_yen=cfg.budget_yen,
            total_tickets=est_pool_tickets,
            carry_over_in_yen=carry_in,
            chaos_ranks_override=chaos_ranks_for_opt,
        )
        uniform_plan = build_uniform_plan(
            leg_runners=leg_runners,
            picks_per_leg=cfg.uniform_picks_per_leg,
            total_tickets=est_pool_tickets,
            carry_over_in_yen=carry_in,
        )
        all_plans: dict[str, StrategyPlan] = {"uniform": uniform_plan, **tilted_plans}

        ev_record: dict[str, Any] = {
            "event_id": eid,
            "event_date": str(ev_meta["event_date"]),
            "carry_over_in_yen": carry_in,
            "actual_payout_yen": actual_payout,
            "hit_tickets": int(ev_meta.get("hit_tickets") or 0),
            "hit_combination": ev_meta.get("hit_combination"),
            "legs": leg_summaries,
            "strategies": {},
        }

        for s_name, plan in all_plans.items():
            ev_eval = plan.evaluation
            legs_hit = sum(
                1
                for i in range(5)
                if any(h in winners_by_leg[i] for h in ev_eval.picks_per_leg[i])
            )
            is_hit = 1 if legs_hit == 5 else 0
            # Official payout is per 100-yen winning ticket; if dead heat hits twice, count matching combos
            if is_hit:
                matching_combos = int(
                    np.prod(
                        [
                            sum(1 for h in ev_eval.picks_per_leg[i] if h in winners_by_leg[i])
                            for i in range(5)
                        ]
                    )
                )
                realized_payout = actual_payout * matching_combos
            else:
                realized_payout = 0

            row = {
                "event_id": eid,
                "event_date": str(ev_meta["event_date"]),
                "strategy": s_name,
                "formation_shape": ev_eval.shape_str,
                "num_tickets": ev_eval.num_tickets,
                "cost_yen": ev_eval.cost_yen,
                "predicted_hit_prob": round(ev_eval.hit_prob, 6),
                "expected_value": round(ev_eval.ev_ratio, 4),
                "legs_hit": legs_hit,
                "is_win5_hit": is_hit,
                "actual_payout_yen": realized_payout,
                "picks_json": [list(p) for p in ev_eval.picks_per_leg],
            }
            strategy_rows[s_name].append(row)
            ev_record["strategies"][s_name] = {
                "shape": ev_eval.shape_str,
                "num_tickets": ev_eval.num_tickets,
                "cost_yen": ev_eval.cost_yen,
                "predicted_hit_prob": round(ev_eval.hit_prob, 6),
                "legs_hit": legs_hit,
                "is_win5_hit": is_hit,
                "realized_payout_yen": realized_payout,
            }

        event_audit_log.append(ev_record)

    strategy_summary = {
        s_name: _summarize_strategy_events(rows)
        for s_name, rows in strategy_rows.items()
    }
    payout_sim_audit = audit_payout_simulator(
        payout_audit_actuals,
        payout_audit_qprods,
        payout_audit_tickets,
        payout_audit_cos,
    )

    # Explicit comparison delta: Tilted vs Uniform
    u_sum = strategy_summary.get("uniform", {})
    comparison: dict[str, Any] = {}
    for s_name in ("balance", "solid", "high_payout"):
        s_sum = strategy_summary.get(s_name, {})
        if not u_sum or not s_sum:
            continue
        u_pred = u_sum.get("avg_predicted_hit_prob", 0.0)
        s_pred = s_sum.get("avg_predicted_hit_prob", 0.0)
        comparison[s_name] = {
            "delta_win5_hits": s_sum["win5_hits"] - u_sum["win5_hits"],
            "delta_near_miss_4of5": s_sum["near_miss_4of5"] - u_sum["near_miss_4of5"],
            "delta_pass_3of5_plus": s_sum["pass_3of5_plus"] - u_sum["pass_3of5_plus"],
            "delta_roi_pct": round(s_sum["roi_pct"] - u_sum["roi_pct"], 2),
            "predicted_hit_prob_lift_pct": round(((s_pred - u_pred) / max(1e-9, u_pred)) * 100.0, 2),
            "cost_diff_yen": s_sum["total_cost_yen"] - u_sum["total_cost_yen"],
        }

    run_id = f"wf_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    report: dict[str, Any] = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "budget_yen": cfg.budget_yen,
            "min_train_events": min_train,
            "retrain_every_events": cfg.retrain_every_events,
            "retrain_folds": retrain_count,
            "calibration_method": cfg.calibration_method,
            "use_market_blend": cfg.use_market_blend,
            "use_ver21_blend": cfg.use_ver21_blend,
            "ver21_weight": cfg.ver21_weight,
            "ver21_softmax_temperature": cfg.ver21_softmax_temperature,
            "model_version": cfg.model_version,
        },
        "dataset": {
            "total_events_in_db": n_total,
            "evaluated_oos_events": len(event_audit_log),
            "oos_start_date": event_audit_log[0]["event_date"] if event_audit_log else None,
            "oos_end_date": event_audit_log[-1]["event_date"] if event_audit_log else None,
            "evaluated_oos_races": ai_metrics["num_races"],
            "evaluated_oos_runners": ai_metrics["num_runners"],
        },
        "model_metrics": {
            "ai_calibrated": ai_metrics,
            "market_baseline": market_metrics,
            "ver21_comparison": {
                "lgbm_only": lgbm_only_metrics,
                "ver21_blended": ver21_blended_metrics,
                "ver21_weight": cfg.ver21_weight,
                "softmax_temperature": cfg.ver21_softmax_temperature,
            },
            "payout_simulator_audit": payout_sim_audit,
            "calibrator_params": {
                "ability_weight": round(last_model.calibrator_.ability_weight, 4) if (last_model and last_model.calibrator_) else None,
                "market_weight": round(last_model.calibrator_.market_weight, 4) if (last_model and last_model.calibrator_) else None,
                "temperature": round(last_model.calibrator_.temperature, 4) if (last_model and last_model.calibrator_) else None,
            },
            "top_features": last_model.get_feature_importance(top_n=15) if last_model else [],
        },
        "strategy_summary": strategy_summary,
        "tilted_vs_uniform": comparison,
        "events": event_audit_log,
    }

    if repo is not None:
        flat_rows = [r for rows in strategy_rows.values() for r in rows]
        repo.save_backtest_run(
            run_id=run_id,
            model_version=cfg.model_version,
            budget_yen=cfg.budget_yen,
            num_events=len(event_audit_log),
            metrics={k: v for k, v in report.items() if k != "events"},
            event_rows=flat_rows,
        )

    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise, audit-grade Markdown summary of walk-forward results."""
    ds = report["dataset"]
    cfg = report["config"]
    ai_m = report["model_metrics"]["ai_calibrated"]
    mk_m = report["model_metrics"]["market_baseline"]
    strat = report["strategy_summary"]
    comp = report["tilted_vs_uniform"]

    lines = [
        "# ジェミWIN (jemi_win) ウォークフォワード検証レポート",
        "",
        f"- **Run ID**: `{report['run_id']}`",
        f"- **検証期間（Out-of-Sample）**: {ds['oos_start_date']} 〜 {ds['oos_end_date']} "
        f"（評価対象 **{ds['evaluated_oos_events']}開催日 / {ds['evaluated_oos_races']}レース / {ds['evaluated_oos_runners']:,}頭**、全DB {ds['total_events_in_db']}開催日）",
        f"- **予算上限**: {cfg['budget_yen']:,}円（最大 {cfg['budget_yen'] // 100}点）/ 再学習間隔: {cfg['retrain_every_events']}開催日ごと（{cfg['retrain_folds']}フォールド）",
        f"- **校正方式**: `{cfg['calibration_method']}`（未来データ漏洩ゼロ・時系列OOF校正）",
    ]
    payout_audit = report["model_metrics"].get("payout_simulator_audit")
    if payout_audit and payout_audit.get("n_events", 0) > 0:
        lines.append(
            f"- **払戻シミュレータ監査（公式JRA払戻比較 / {int(payout_audit['n_events'])}開催）**: "
            f"対数相関係数 `r = {payout_audit['log10_corr']:.4f}` / 対数MAE `{payout_audit['log10_mae']:.4f}` / "
            f"推定÷実績中央値 `{payout_audit['median_est_to_actual_ratio']:.4f}`"
        )
    lines.extend([
        "",
        "## 1. 1着（勝利）予測精度 & 確率校正監査",
        "",
        "| 指標 | ジェミWIN 1着特化AI | 市場オッズ基準（単勝支持率） |",
        "|---|---:|---:|",
        f"| Win LogLoss (低いほど良) | **{ai_m['win_logloss']:.5f}** | {mk_m['win_logloss']:.5f} |",
        f"| Race Winner NLL (低いほど良) | **{ai_m['race_winner_nll']:.5f}** | {mk_m['race_winner_nll']:.5f} |",
        f"| Brier Score (低いほど良) | **{ai_m['brier_score']:.5f}** | {mk_m['brier_score']:.5f} |",
        f"| Win AUC (高いほど良) | **{ai_m['win_auc']:.5f}** | {mk_m['win_auc']:.5f} |",
        f"| Win ECE (確率校正誤差・低いほど良) | **{ai_m['win_ece']:.5f}** | {mk_m['win_ece']:.5f} |",
        f"| 1位指名 1着率 (Top-1) | **{ai_m['top1_hit_rate']*100:.2f}%** | {mk_m['top1_hit_rate']*100:.2f}% |",
        f"| 上位2頭 1着率 (Top-2) | **{ai_m['top2_hit_rate']*100:.2f}%** | {mk_m['top2_hit_rate']*100:.2f}% |",
        f"| 上位3頭 1着率 (Top-3) | **{ai_m['top3_hit_rate']*100:.2f}%** | {mk_m['top3_hit_rate']*100:.2f}% |",
        f"| レース内確率合計の最大誤差 | `{ai_m['prob_sum_max_err']:.2e}` | `{mk_m['prob_sum_max_err']:.2e}` |",
    ])
    v21_comp = report["model_metrics"].get("ver21_comparison")
    if v21_comp and v21_comp.get("lgbm_only") and v21_comp.get("ver21_blended"):
        lo = v21_comp["lgbm_only"]
        vb = v21_comp["ver21_blended"]
        lines.extend([
            "",
            f"### LightGBM単独 vs Ver.2.1統合（`ver21_weight={v21_comp['ver21_weight']}`, `temp={v21_comp['softmax_temperature']}`）",
            "",
            "| モデル | Win LogLoss | Brier | Win AUC | Win ECE | Top-1 |",
            "|---|---:|---:|---:|---:|---:|",
            f"| LightGBM単独 | {lo['win_logloss']:.5f} | {lo['brier_score']:.5f} | {lo['win_auc']:.5f} | {lo['win_ece']:.5f} | {lo['top1_hit_rate']*100:.2f}% |",
            f"| Ver.2.1統合 | **{vb['win_logloss']:.5f}** | **{vb['brier_score']:.5f}** | **{vb['win_auc']:.5f}** | **{vb['win_ece']:.5f}** | **{vb['top1_hit_rate']*100:.2f}%** |",
        ])
    lines.extend([
        "",
        "## 2. 均等買い vs 傾斜配分最適化（同一予算32点以内）パフォーマンス比較",
        "",
        "| 戦略プラン | 平均点数 | 5/5的中 | 4/5惜敗 (率) | 3/5以上通過率 | 理論的中率平均 | 総投資額 | 総払戻額 | ROI | 最大連敗 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    labels = {
        "uniform": "均等買い (2×2×2×2×2)",
        "balance": "① バランス最適化（傾斜）",
        "solid": "② 堅実・的中優先（傾斜）",
        "high_payout": "③ 高配当・一撃狙い（傾斜）",
    }
    for key in ("uniform", "balance", "solid", "high_payout"):
        s = strat.get(key)
        if not s:
            continue
        lines.append(
            f"| {labels[key]} | {s['avg_tickets']:.1f}点 | "
            f"**{s['win5_hits']}回** ({s['win5_hit_rate']*100:.1f}%) | "
            f"{s['near_miss_4of5']}回 ({s['near_miss_4of5_rate']*100:.1f}%) | "
            f"{s['pass_3of5_plus_rate']*100:.1f}% | "
            f"{s['avg_predicted_hit_prob']*100:.2f}% | "
            f"{s['total_cost_yen']:,}円 | {s['total_payout_yen']:,}円 | "
            f"**{s['roi_pct']:.1f}%** | {s['max_losing_streak']}開催 |"
        )

    lines.extend(["", "### 均等買い基準に対する傾斜配分の改善差分", ""])
    for key in ("balance", "solid", "high_payout"):
        c = comp.get(key)
        if not c:
            continue
        lines.append(
            f"- **{labels[key]}**: 理論的中確率 **{c['predicted_hit_prob_lift_pct']:+.2f}%**, "
            f"5/5的中 **{c['delta_win5_hits']:+d}回**, 4/5惜敗 **{c['delta_near_miss_4of5']:+d}回**, "
            f"ROI **{c['delta_roi_pct']:+.2f}pt**"
        )

    lines.extend(["", "## 3. 上位特徴量重要度（LightGBM Gain）", "", "| 特徴量 | 意味 | Gain寄与率 |", "|---|---|---:|"])
    for f in report["model_metrics"]["top_features"][:10]:
        lines.append(f"| `{f['feature']}` | {f['label']} | {f['share']*100:.2f}% |")

    return "\n".join(lines) + "\n"


def save_walk_forward_reports(
    report: dict[str, Any],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "walk_forward_report.json"
    md_path = out / "walk_forward_report.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
