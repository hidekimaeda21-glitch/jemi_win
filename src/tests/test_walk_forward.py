"""End-to-end tests for strict walk-forward WIN5 validation and report generation."""

from __future__ import annotations

from pathlib import Path

from jemi_win.backtest.walk_forward import (
    WalkForwardConfig,
    render_markdown_report,
    run_walk_forward_backtest,
    save_walk_forward_reports,
)
from jemi_win.db import DatabaseRepository


def test_walk_forward_end_to_end(synthetic_win5_dataset, tmp_path: Path) -> None:
    events_df, entries_df, past_df = synthetic_win5_dataset
    repo = DatabaseRepository(tmp_path / "wf.db")

    cfg = WalkForwardConfig(
        budget_yen=3200,
        min_train_events=12,
        retrain_every_events=6,
        calibration_method="platt",
    )
    report = run_walk_forward_backtest(
        events_df=events_df,
        entries_df=entries_df,
        past_races_df=past_df,
        config=cfg,
        repo=repo,
    )

    assert report["dataset"]["evaluated_oos_events"] == 18
    assert set(report["strategy_summary"].keys()) == {"uniform", "balance", "solid", "high_payout"}
    assert report["model_metrics"]["ai_calibrated"]["win_auc"] > 0.65
    assert report["model_metrics"]["ai_calibrated"]["prob_sum_max_err"] < 1e-6

    # Solid tilted strategy should have strictly higher theoretical hit prob than uniform 2^5
    assert report["tilted_vs_uniform"]["solid"]["predicted_hit_prob_lift_pct"] > 0.0

    # Verify DB persistence & report rendering
    assert repo.get_summary_counts()["backtest_runs"] == 1
    json_p, md_p = save_walk_forward_reports(report, tmp_path / "reports")
    assert json_p.exists() and md_p.exists()
    md_text = render_markdown_report(report)
    assert "均等買い" in md_text and "傾斜配分" in md_text
