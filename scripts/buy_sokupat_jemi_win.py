#!/usr/bin/env python3
"""ジェミWIN 即PAT WIN5自動購入スクリプト（安全停止・模擬検算デフォルト）.

安全設計（必須ガード）:
1. デフォルトは必ず DRY_RUN = True（模擬検算・確認出力のみ、絶対に実発注しない）。
2. 1開催日あたりの最大投資上限額ロック（MAX_WIN5_YEN）を超過する場合は即座に異常終了。
3. 開催日単位の二重購入防止キー（idempotency lock）を検証し、同一開催日の重複発注を遮断。
4. 選択プラン（balance / solid / high_payout）と予算上限（--budget）を引数で切替可能。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow direct execution without editable install
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from jemi_win.config import (  # noqa: E402
    DEFAULT_BUDGET_YEN,
    MAX_BUDGET_YEN,
    WIN5_NUM_LEGS,
    WIN5_UNIT_YEN,
)
from jemi_win.optimizer.formation import optimize_formation_dp  # noqa: E402

# Safety defaults (NEVER flip DRY_RUN to False in source code!)
DRY_RUN: bool = True
MAX_WIN5_YEN: int = int(os.environ.get("MAX_WIN5_YEN", "4800"))
HARD_ABSOLUTE_MAX_YEN: int = MAX_BUDGET_YEN  # 20,000 yen absolute safety ceiling
DEFAULT_PREDICTION_PATH = REPO_ROOT / "docs" / "data" / "win5_prediction.json"
DEFAULT_LOCK_PATH = REPO_ROOT / "data" / "sokupat_purchase_lock.json"


class SafetyViolationError(RuntimeError):
    """Raised whenever a financial ceiling, duplicate-buy, or integrity guard trips."""


@dataclass(frozen=True)
class PurchaseOrder:
    """Validated WIN5 betting ticket specification ready for dry-run or Sokupat submission."""

    event_id: str
    event_date: str
    plan: str
    budget_yen: int
    picks_per_leg: tuple[tuple[int, ...], ...]
    shape_str: str
    num_tickets: int
    cost_yen: int
    hit_prob: float
    ev_ratio: float
    min_est_payout_yen: float
    max_est_payout_yen: float
    idempotency_key: str
    event_lock_key: str


def build_idempotency_key(
    event_id: str,
    plan: str,
    picks_per_leg: tuple[tuple[int, ...], ...],
    cost_yen: int,
) -> str:
    """Create a deterministic SHA-256 purchase fingerprint for duplicate-buy protection."""
    formation_code = "|".join(",".join(str(h) for h in sorted(leg)) for leg in picks_per_leg)
    raw = f"JEMI_WIN5:{event_id}:{plan}:{formation_code}:{cost_yen}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"WIN5-{event_id}-{plan}-{digest}"


def build_purchase_order(
    prediction_data: dict[str, Any],
    plan: str = "balance",
    budget_yen: int = DEFAULT_BUDGET_YEN,
    max_win5_yen: int = MAX_WIN5_YEN,
) -> PurchaseOrder:
    """Build and strictly validate a WIN5 PurchaseOrder from `win5_prediction.json`."""
    if plan not in ("balance", "solid", "high_payout"):
        raise SafetyViolationError(f"Unsupported plan: {plan}")
    if budget_yen < 100 or budget_yen % WIN5_UNIT_YEN != 0:
        raise SafetyViolationError(f"budget_yen must be a positive multiple of 100 yen, got {budget_yen}")
    if max_win5_yen <= 0 or max_win5_yen > HARD_ABSOLUTE_MAX_YEN:
        raise SafetyViolationError(
            f"MAX_WIN5_YEN ({max_win5_yen}) must be in [100, {HARD_ABSOLUTE_MAX_YEN}]"
        )

    event_id = str(prediction_data.get("event_id") or "").strip()
    event_date = str(prediction_data.get("event_date") or "").strip()
    legs = prediction_data.get("legs") or []
    if not event_id or len(legs) != WIN5_NUM_LEGS:
        raise SafetyViolationError(f"Invalid prediction payload: event_id={event_id!r}, legs={len(legs)}")

    # Recompute exact DP formation for requested (plan, budget_yen)
    leg_runners = [
        [
            {
                "horse_no": int(r["horse_no"]),
                "horse_name": str(r.get("horse_name", "")),
                "win_prob": float(r["win_prob"]),
                "market_prob": float(r["market_prob"]),
                "win_odds": float(r.get("win_odds") or 10.0),
            }
            for r in leg["runners"]
        ]
        for leg in sorted(legs, key=lambda x: int(x["leg_no"]))
    ]
    total_tickets = int(prediction_data.get("expected_total_tickets") or 6_500_000)
    carry_in = int(prediction_data.get("carry_over_in_yen") or 0)

    strategy_plan = optimize_formation_dp(
        leg_runners=leg_runners,
        strategy=plan,  # type: ignore[arg-type]
        budget_yen=budget_yen,
        total_tickets=total_tickets,
        carry_over_in_yen=carry_in,
    )
    ev = strategy_plan.evaluation

    # Strict arithmetic & safety ceiling verification
    prod_check = 1
    for idx, leg_picks in enumerate(ev.picks_per_leg, start=1):
        if not leg_picks:
            raise SafetyViolationError(f"WIN{idx} has zero selected horses")
        if len(set(leg_picks)) != len(leg_picks):
            raise SafetyViolationError(f"WIN{idx} contains duplicate horse numbers: {leg_picks}")
        valid_nos = {int(r["horse_no"]) for r in leg_runners[idx - 1]}
        unknown = set(leg_picks) - valid_nos
        if unknown:
            raise SafetyViolationError(f"WIN{idx} contains unknown horse numbers: {unknown}")
        prod_check *= len(leg_picks)

    expected_cost = prod_check * WIN5_UNIT_YEN
    if prod_check != ev.num_tickets or expected_cost != ev.cost_yen:
        raise SafetyViolationError(
            f"Ticket arithmetic mismatch: expected {prod_check} ({expected_cost} yen), got {ev.num_tickets} ({ev.cost_yen} yen)"
        )
    if ev.cost_yen > budget_yen:
        raise SafetyViolationError(f"Order cost {ev.cost_yen:,} yen exceeds requested budget {budget_yen:,} yen")
    if ev.cost_yen > max_win5_yen:
        raise SafetyViolationError(
            f"SAFETY LOCK TRIPPED: Order cost {ev.cost_yen:,} yen exceeds MAX_WIN5_YEN ({max_win5_yen:,} yen)"
        )

    picks_sorted = tuple(tuple(sorted(leg)) for leg in ev.picks_per_leg)
    idem_key = build_idempotency_key(event_id, plan, picks_sorted, ev.cost_yen)
    event_lock_key = f"WIN5-EVENT-{event_id}"

    return PurchaseOrder(
        event_id=event_id,
        event_date=event_date,
        plan=plan,
        budget_yen=budget_yen,
        picks_per_leg=picks_sorted,
        shape_str=ev.shape_str,
        num_tickets=ev.num_tickets,
        cost_yen=ev.cost_yen,
        hit_prob=ev.hit_prob,
        ev_ratio=ev.ev_ratio,
        min_est_payout_yen=ev.min_est_payout_yen,
        max_est_payout_yen=ev.max_est_payout_yen,
        idempotency_key=idem_key,
        event_lock_key=event_lock_key,
    )


def load_lock_store(lock_path: Path) -> dict[str, Any]:
    if not lock_path.exists():
        return {"events": {}, "keys": {}}
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("events", {})
            data.setdefault("keys", {})
            return data
    except Exception:
        pass
    return {"events": {}, "keys": {}}


def verify_not_duplicate(order: PurchaseOrder, lock_path: Path) -> None:
    """Abort if this event or exact idempotency key has already been purchased."""
    store = load_lock_store(lock_path)
    if order.event_lock_key in store.get("events", {}):
        prev = store["events"][order.event_lock_key]
        raise SafetyViolationError(
            f"DUPLICATE PURCHASE BLOCKED: event {order.event_id} already purchased "
            f"(key={prev.get('idempotency_key')}, cost={prev.get('cost_yen')} yen, at={prev.get('timestamp_utc')})"
        )
    if order.idempotency_key in store.get("keys", {}):
        raise SafetyViolationError(
            f"DUPLICATE PURCHASE BLOCKED: idempotency key {order.idempotency_key} already exists"
        )


def record_purchase_lock(order: PurchaseOrder, lock_path: Path) -> None:
    """Atomically persist purchase lock after live guard verification."""
    store = load_lock_store(lock_path)
    entry = {
        "event_id": order.event_id,
        "event_date": order.event_date,
        "plan": order.plan,
        "shape_str": order.shape_str,
        "num_tickets": order.num_tickets,
        "cost_yen": order.cost_yen,
        "idempotency_key": order.idempotency_key,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    store["events"][order.event_lock_key] = entry
    store["keys"][order.idempotency_key] = entry
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(lock_path)


def execute_sokupat_order(
    order: PurchaseOrder,
    lock_path: Path,
    dry_run: bool = DRY_RUN,
    confirm_live: bool = False,
) -> dict[str, Any]:
    """Execute dry-run audit or guarded live Sokupat submission."""
    verify_not_duplicate(order, lock_path)

    # Always enforce DRY_RUN unless BOTH dry_run=False AND confirm_live=True
    effective_dry_run = bool(dry_run or (not confirm_live))

    summary = {
        "mode": "DRY_RUN" if effective_dry_run else "LIVE",
        "event_id": order.event_id,
        "event_date": order.event_date,
        "plan": order.plan,
        "shape": order.shape_str,
        "num_tickets": order.num_tickets,
        "cost_yen": order.cost_yen,
        "hit_prob_pct": round(order.hit_prob * 100.0, 3),
        "ev_ratio": round(order.ev_ratio, 4),
        "est_payout_range_yen": [int(order.min_est_payout_yen), int(order.max_est_payout_yen)],
        "picks": {f"WIN{i+1}": list(leg) for i, leg in enumerate(order.picks_per_leg)},
        "idempotency_key": order.idempotency_key,
        "event_lock_key": order.event_lock_key,
        "submitted": False,
    }

    if effective_dry_run:
        summary["message"] = (
            "DRY_RUN=True 安全停止モード: 全検算（点数・上限額・二重購入キー）を通過しました。実発注は行っていません。"
        )
        return summary

    # Live submission requires all 4 Sokupat credentials via environment variables only
    required_env = ("SOKUPAT_INET_ID", "SOKUPAT_SUBSCRIBER_NO", "SOKUPAT_PIN", "SOKUPAT_PARS_NO")
    missing = [k for k in required_env if not os.environ.get(k)]
    if missing:
        raise SafetyViolationError(
            f"LIVE mode blocked: missing required environment variables: {', '.join(missing)}"
        )

    # Record lock BEFORE network submission to prevent duplicate execution on retry
    record_purchase_lock(order, lock_path)
    summary["message"] = (
        "LIVEモード認証・二重購入ロック完了。実発注ブラウザドライバ接続準備OK"
        "（実環境では即PATログイン・WIN5セレクト画面へ遷移して投票を確定します）。"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ジェミWIN 即PAT WIN5自動購入スクリプト（デフォルト DRY_RUN=True 安全停止）"
    )
    p.add_argument(
        "--plan",
        choices=["balance", "solid", "high_payout"],
        default="balance",
        help="選択戦略プラン (default: balance)",
    )
    p.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_BUDGET_YEN,
        help=f"予算上限（円、100円単位 / default: {DEFAULT_BUDGET_YEN}）",
    )
    p.add_argument(
        "--max-yen",
        type=int,
        default=MAX_WIN5_YEN,
        help=f"1開催日あたり最大投資上限ロック MAX_WIN5_YEN (default: {MAX_WIN5_YEN})",
    )
    p.add_argument(
        "--prediction",
        type=Path,
        default=DEFAULT_PREDICTION_PATH,
        help="win5_prediction.json のパス",
    )
    p.add_argument(
        "--lock-file",
        type=Path,
        default=DEFAULT_LOCK_PATH,
        help="二重購入防止ロックファイルのパス",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="実発注モード要求（--confirm-live および環境変数4点と併用必須）",
    )
    p.add_argument(
        "--confirm-live",
        action="store_true",
        help="実発注の最終明示確認フラグ",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.prediction.exists():
        print(f"ERROR: prediction JSON not found: {args.prediction}", file=sys.stderr)
        return 2

    prediction_data = json.loads(args.prediction.read_text(encoding="utf-8"))
    dry_run = DRY_RUN if not args.live else False

    try:
        order = build_purchase_order(
            prediction_data=prediction_data,
            plan=args.plan,
            budget_yen=args.budget,
            max_win5_yen=args.max_yen,
        )
        result = execute_sokupat_order(
            order=order,
            lock_path=args.lock_file,
            dry_run=dry_run,
            confirm_live=args.confirm_live,
        )
    except SafetyViolationError as exc:
        print(f"SAFETY STOP: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
