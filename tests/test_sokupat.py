"""Safety tests for buy_sokupat_jemi_win.py (DRY_RUN default, MAX_WIN5_YEN lock, duplicate guard)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import buy_sokupat_jemi_win as sokupat  # noqa: E402


def _sample_prediction_payload() -> dict:
    legs = []
    for leg_no in range(1, 6):
        probs = [0.42, 0.22, 0.14, 0.10, 0.07, 0.05] if leg_no in (1, 4) else [0.22, 0.20, 0.18, 0.16, 0.13, 0.11]
        mkts = [0.40, 0.24, 0.12, 0.11, 0.08, 0.05] if leg_no in (1, 4) else [0.25, 0.18, 0.16, 0.17, 0.13, 0.11]
        legs.append(
            {
                "leg_no": leg_no,
                "race_id": f"2026060504{9 + leg_no:02d}",
                "venue_name": "中山",
                "race_name": f"テストWIN{leg_no}",
                "runners": [
                    {
                        "horse_no": i + 1,
                        "horse_name": f"テスト馬{leg_no}_{i+1}",
                        "win_prob": probs[i],
                        "market_prob": mkts[i],
                        "win_odds": round(0.8 / mkts[i], 1),
                    }
                    for i in range(6)
                ],
            }
        )
    return {
        "event_id": "20261213",
        "event_date": "2026-12-13",
        "budget_yen": 3200,
        "expected_total_tickets": 6_500_000,
        "carry_over_in_yen": 0,
        "legs": legs,
    }


def test_default_dry_run_is_strictly_true() -> None:
    assert sokupat.DRY_RUN is True


@pytest.mark.parametrize("plan", ["balance", "solid", "high_payout"])
def test_dry_run_all_plans_and_budget_switch(tmp_path: Path, plan: str, capsys) -> None:
    pred_path = tmp_path / "win5_prediction.json"
    lock_path = tmp_path / "lock.json"
    pred_path.write_text(json.dumps(_sample_prediction_payload()), encoding="utf-8")

    rc = sokupat.main(
        [
            "--plan",
            plan,
            "--budget",
            "3200",
            "--max-yen",
            "4800",
            "--prediction",
            str(pred_path),
            "--lock-file",
            str(lock_path),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "DRY_RUN"
    assert out["submitted"] is False
    assert out["plan"] == plan
    assert out["cost_yen"] <= 3200
    assert not lock_path.exists()


def test_max_win5_yen_ceiling_blocks_overspend(tmp_path: Path) -> None:
    pred = _sample_prediction_payload()
    with pytest.raises(sokupat.SafetyViolationError, match="MAX_WIN5_YEN"):
        sokupat.build_purchase_order(pred, plan="balance", budget_yen=4800, max_win5_yen=1200)


def test_duplicate_purchase_lock_blocks_repeat_event(tmp_path: Path) -> None:
    pred = _sample_prediction_payload()
    lock_path = tmp_path / "lock.json"
    order = sokupat.build_purchase_order(pred, plan="balance", budget_yen=3200, max_win5_yen=4800)
    sokupat.record_purchase_lock(order, lock_path)

    # Even switching to another plan on the same event_id MUST be blocked
    order_solid = sokupat.build_purchase_order(pred, plan="solid", budget_yen=3200, max_win5_yen=4800)
    with pytest.raises(sokupat.SafetyViolationError, match="DUPLICATE PURCHASE BLOCKED"):
        sokupat.execute_sokupat_order(order_solid, lock_path=lock_path, dry_run=True)


def test_live_without_confirm_live_remains_dry_run(tmp_path: Path) -> None:
    pred = _sample_prediction_payload()
    lock_path = tmp_path / "lock.json"
    order = sokupat.build_purchase_order(pred, plan="balance", budget_yen=3200, max_win5_yen=4800)
    res = sokupat.execute_sokupat_order(order, lock_path=lock_path, dry_run=False, confirm_live=False)
    assert res["mode"] == "DRY_RUN"
    assert res["submitted"] is False


def test_live_with_confirm_requires_env_credentials(tmp_path: Path, monkeypatch) -> None:
    for k in ("SOKUPAT_INET_ID", "SOKUPAT_SUBSCRIBER_NO", "SOKUPAT_PIN", "SOKUPAT_PARS_NO"):
        monkeypatch.delenv(k, raising=False)
    pred = _sample_prediction_payload()
    order = sokupat.build_purchase_order(pred, plan="balance", budget_yen=3200, max_win5_yen=4800)
    with pytest.raises(sokupat.SafetyViolationError, match="missing required environment variables"):
        sokupat.execute_sokupat_order(order, lock_path=tmp_path / "lock.json", dry_run=False, confirm_live=True)
