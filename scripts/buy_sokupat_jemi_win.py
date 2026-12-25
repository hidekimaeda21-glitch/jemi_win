#!/usr/bin/env python3
"""ジェミWIN 即PAT WIN5自動購入スクリプト（安全停止・模擬検算デフォルト）.

安全設計（必須ガード）:
1. デフォルトは必ず DRY_RUN = True（模擬検算・確認出力のみ、絶対に実発注しない）。
2. 1開催日あたりの最大投資上限額ロック（MAX_WIN5_YEN / 絶対上限 20,000円）を超過時は即座に停止。
3. 開催日単位の SHA-256 二重購入防止ロック（idempotency lock）で重複発注を遮断。
4. ブラウザ自動操作（Playwright / Chromium）は関数内で遅延 import し、Playwright 未導入の
   GitHub Actions 等でもドライラン検算および pytest がエラーなく動作する。
5. --preview-browser でログイン〜WIN5「完全セレクト」〜馬番チェック〜確認画面遷移まで
   自動実行し、購入確定ボタンを押さずに一時停止（二重購入ロックも記録しない）。
6. --live --confirm-live 時は、合計金額入力後に最終確定ボタンを押す直前で二重購入ロックを記録。
7. 投票受付時間外の検知時はロックを記録せず安全停止し、画面要素未検出等のエラー時は
   data/sokupat_debug/ にスクリーンショットを自動保存して安全終了する。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

JST = timezone(timedelta(hours=9))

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

# ==============================================================================
# 安全設定デフォルト（ソースコード上で DRY_RUN を False に変更しないこと）
# ==============================================================================
DRY_RUN: bool = True
DEFAULT_MAX_WIN5_YEN: int = 4800
HARD_ABSOLUTE_MAX_YEN: int = MAX_BUDGET_YEN  # 20,000円 絶対上限
DEFAULT_DOTENV_PATH = REPO_ROOT / ".env"
DEFAULT_PREDICTION_PATH = REPO_ROOT / "docs" / "data" / "win5_prediction.json"
DEFAULT_LOCK_PATH = REPO_ROOT / "data" / "sokupat_purchase_lock.json"
DEFAULT_DEBUG_DIR = REPO_ROOT / "data" / "sokupat_debug"
REQUIRED_SOKUPAT_ENV_VARS: tuple[str, ...] = (
    "SOKUPAT_INET_ID",
    "SOKUPAT_SUBSCRIBER_NO",
    "SOKUPAT_PIN",
    "SOKUPAT_PARS_NO",
)


def load_dotenv_file(dotenv_path: Path = DEFAULT_DOTENV_PATH) -> dict[str, str]:
    """Load KEY=VALUE pairs from `.env` using Python stdlib only.

    - Supports UTF-8 (with or without BOM), CRLF/LF, comments (`#`), and quoted values.
    - Existing OS environment variables ALWAYS take precedence (never overwritten).
    - Silently returns `{}` when `.env` does not exist (GitHub Actions compatible).
    """
    loaded: dict[str, str] = {}
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return loaded

    for raw_line in dotenv_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def get_max_win5_yen() -> int:
    """Resolve current MAX_WIN5_YEN from environment (falling back to 4,800 yen)."""
    raw = os.environ.get("MAX_WIN5_YEN", "").strip()
    if not raw:
        return DEFAULT_MAX_WIN5_YEN
    try:
        return int(raw)
    except ValueError as exc:
        raise SafetyViolationError(f"Invalid MAX_WIN5_YEN value: {raw!r}") from exc


# Auto-load repository .env on startup if present (OS env vars keep precedence)
load_dotenv_file(DEFAULT_DOTENV_PATH)
MAX_WIN5_YEN: int = int(os.environ.get("MAX_WIN5_YEN") or DEFAULT_MAX_WIN5_YEN)

# ==============================================================================
# 即PAT 画面セレクタ定義辞書（実画面テスト後にここだけ調整すれば即対応可能）
# 各項目は優先順に試行する候補セレクタリスト
# ==============================================================================
SOKUPAT_URL: str = "https://www.ipat.jra.go.jp/"

SOKUPAT_SELECTORS: dict[str, Any] = {
    # --- 1. ログイン画面（ステップ1: INET-ID / 実画面: <p class="button"><a href="#" OnClick="javascript:send();return false;" title="ログイン">&nbsp;</a></p>） ---
    "inet_id_input": [
        "input[name='inetid']",
        "#inetid",
        "input[placeholder*='INET']",
    ],
    "inet_login_button": [
        "a[title='ログイン']",
        "p.button a[onclick*='send']",
        "a[onclick*='send']",
        "a[href*='ToLogin']",
        "a[onclick*='ToLogin']",
        "input[type='submit'][value*='ログイン']",
        "input[type='button'][value*='ログイン']",
        "input[type='image'][alt*='ログイン']",
        "img[alt*='ログイン']",
        "button:has-text('ログイン')",
        "a:has-text('ログイン')",
        "input[type='submit']",
    ],
    # --- 2. ログイン画面（ステップ2: 加入者番号・暗証番号・P-ARS番号 / 実画面: <A HREF="#" onClick="JavaScript:ToModernMenu();return false;" TITLE="ネット投票メニューへ">&nbsp;</A>） ---
    "subscriber_no_input": [
        "input[name='i']",
        "#i",
        "input[name='subscriber_no']",
    ],
    "pin_input": [
        "input[name='p']",
        "#p",
        "input[name='pin']",
    ],
    "pars_no_input": [
        "input[name='r']",
        "#r",
        "input[name='pars_no']",
    ],
    "auth_submit_button": [
        "a[title='ネット投票メニューへ']",
        "a[onclick*='ToModernMenu']",
        "a[onclick*='Login']",
        "a[title*='メニュー']",
        "a[title*='ログイン']",
        "input[type='submit'][value*='メニュー']",
        "input[type='button'][value*='メニュー']",
        "input[type='image'][alt*='メニュー']",
        "img[alt*='ネット投票メニュー']",
        "button:has-text('ネット投票メニューへ')",
        "a:has-text('ネット投票メニューへ')",
        "button:has-text('ログイン')",
        "input[type='submit']",
    ],
    # --- 3. お知らせダイアログ（表示された場合のみ閉じる） ---
    "notice_dismiss_button": [
        "button.btn-ok",
        ".modal button:has-text('OK')",
        "button:has-text('OK')",
        "a:has-text('OK')",
        "button:has-text('閉じる')",
    ],
    # --- 4. トップメニュー → WIN5 → 完全セレクト（実画面: AngularJS ui-sref="win5home" / ui-sref="win5all"） ---
    "win5_menu_button": [
        "button[ui-sref='win5home']",
        "button:has(img[alt='WIN5'])",
        "button.btn-win5",
        "button:has-text('WIN5')",
        "a:has-text('WIN5')",
        "img[alt*='WIN5']",
        "[ng-click*='win5']",
    ],
    "win5_day_tab_today": [
        "a:has-text('当日発売')",
        "li:has-text('当日発売') a",
        "button:has-text('当日発売')",
    ],
    "win5_day_tab_before": [
        "a:has-text('前日発売')",
        "li:has-text('前日発売') a",
        "button:has-text('前日発売')",
    ],
    "win5_kanzen_select_button": [
        "a[ui-sref='win5all']",
        "a:has-text('完全セレクト')",
        "button:has-text('完全セレクト')",
        "label:has-text('完全セレクト')",
        "[ng-click*='kanzen']",
    ],
    # --- 5. WIN1〜WIN5 レースタブ & 馬番ボタン／チェックボックス（{leg_no}=1..5, {horse_no}=1..18） ---
    "win5_leg_tab_templates": [
        "button:has-text('{leg_no}レース目')",
        "a:has-text('{leg_no}レース目')",
        "li:has-text('{leg_no}レース目')",
        "[data-win5-leg='{leg_no}']",
    ],
    "win5_horse_checkbox_templates": [
        ".win5-race-list > .race:nth-of-type({leg_no}) button.btn-win5:text-is('{horse_no}')",
        ".win5-race-list .race:nth-of-type({leg_no}) button[role='checkbox']:text-is('{horse_no}')",
        "[data-win5-leg='{leg_no}'] input[type='checkbox'][value='{horse_no}']",
        "input[name='win5_{leg_no}'][value='{horse_no}']",
        "label[for='win5_leg{leg_no}_horse{horse_no}']",
        "tr[data-horse-no='{horse_no}'] input[type='checkbox']",
        "tr:has(td.num:text-is('{horse_no}')) label",
        "tr:has(td:text-is('{horse_no}')) input[type='checkbox']",
    ],
    "win5_leg_next_button": [
        "button:has-text('次のレース')",
        "a:has-text('次のレース')",
        "button:has-text('次へ')",
    ],
    # --- 6. 1点あたり金額（100円単位: "1"＝100円）・セット・購入予定リスト（確認画面）遷移 ---
    "win5_unit_amount_input": [
        "#win5-all-amount",
        "input[ng-model='vm.cUnit']",
    ],
    "win5_set_button": [
        "button[ng-click*='setBetList']",
        "button.btn-set",
        "button:has-text('セット')",
    ],
    "win5_confirm_transition_button": [
        "button[ng-click*='onShowBetList']",
        "button:has-text('入力終了')",
        "button:has-text('投票内容確認')",
        "button:has-text('確認画面へ')",
        "a:has-text('入力終了')",
    ],
    # --- 7. 購入予定リスト確認画面: 合計金額入力 & 最終購入確定 ---
    "confirm_amount_input": [
        "input[ng-model='vm.cAmountTotal']",
        "input.form-control.total",
        "input.total",
        "input[name='sum']",
        "input[ng-model*='amount']",
        "input[placeholder*='合計金額']",
        "input[aria-label*='合計金額']",
        "input[type='tel']",
    ],
    "final_purchase_button": [
        "button[ng-click*='clickPurchase']",
        "button:has-text('購入する')",
        "button:has-text('投票する')",
        "button:has-text('投票確定')",
        "a:has-text('投票する')",
        "input[type='submit'][value*='投票']",
    ],
    "final_confirm_dialog_ok": [
        "button.btn-ok",
        ".modal button:has-text('OK')",
        "button:has-text('OK')",
        "button:has-text('はい')",
    ],
}

# 投票受付時間外を検知するための文言リスト
OUTSIDE_VOTING_HOURS_KEYWORDS: tuple[str, ...] = (
    "発売時間外",
    "受付時間外",
    "現在発売しておりません",
    "本日の発売は終了",
    "発売は終了しました",
    "投票受付は終了",
    "サービス時間外",
    "メンテナンス中",
    "WIN5の発売は行っておりません",
    "発売対象レースがありません",
)


# 残高不足・購入限度額超過を検知するための文言リスト
INSUFFICIENT_BALANCE_KEYWORDS: tuple[str, ...] = (
    "購入限度額が０円",
    "購入限度額が0円",
    "限度額を超えています",
    "購入限度額不足",
    "残高不足",
    "残高が不足",
    "入金指示を行ってください",
)

# 投票確定成功／エラー応答を検知するための文言リスト
PURCHASE_SUCCESS_KEYWORDS: tuple[str, ...] = (
    "お客様の投票を受け付けました",
    "投票を受け付けました",
    "受付番号",
)

PURCHASE_ERROR_KEYWORDS: tuple[str, ...] = (
    "エラー",
    "購入できません",
    "受付できません",
    "限度額を超えています",
    "残高不足",
    "締切",
    "投票内容に誤り",
)


class SafetyViolationError(RuntimeError):
    """Raised whenever a financial ceiling, duplicate-buy, or credential guard trips."""


class VotingHoursClosedError(RuntimeError):
    """Raised when 即PAT indicates voting is currently outside official hours."""


class InsufficientBalanceError(RuntimeError):
    """Raised when 即PAT available betting limit is below the required order cost."""


class SokupatBrowserError(RuntimeError):
    """Raised when Playwright automation encounters missing selectors or runtime errors."""

    def __init__(
        self,
        message: str,
        screenshot_path: Path | None = None,
        html_path: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.screenshot_path = screenshot_path
        self.html_path = html_path


@dataclass(frozen=True)
class PurchaseOrder:
    """Validated WIN5 betting ticket specification ready for dry-run, preview, or live submission."""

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
    event_status: str = "upcoming"
    draw_confirmed: bool = True


def validate_order_for_browser_execution(
    order: PurchaseOrder,
    now_jst: datetime | None = None,
) -> None:
    """Block browser preview or live betting on unconfirmed, finished, or past-date predictions."""
    if not order.draw_confirmed:
        raise SafetyViolationError(
            f"BLOCKED: draw_confirmed is False for event {order.event_id} ({order.event_date}). "
            "枠順確定後の予想JSONを更新してから再実行してください。"
        )
    if str(order.event_status or "").strip().lower() == "finished":
        raise SafetyViolationError(
            f"BLOCKED: event {order.event_id} ({order.event_date}) is already finished. "
            "確定済み開催日の予想JSONでは発注／プレビューできません。"
        )
    if now_jst is None:
        today_jst = datetime.now(JST).date()
    elif now_jst.tzinfo is None:
        today_jst = now_jst.date()
    else:
        today_jst = now_jst.astimezone(JST).date()
    try:
        ev_date = date.fromisoformat(order.event_date)
    except ValueError as exc:
        raise SafetyViolationError(f"BLOCKED: invalid event_date {order.event_date!r}") from exc
    if ev_date < today_jst:
        raise SafetyViolationError(
            f"BLOCKED: event_date {order.event_date} is in the past (today JST: {today_jst.isoformat()}). "
            "最新開催日の予想JSONを取得してから再実行してください。"
        )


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
    raw_status = str(prediction_data.get("event_status") or "").strip()
    if prediction_data.get("official_result") is not None:
        event_status = "finished"
    else:
        event_status = raw_status or "upcoming"
    draw_confirmed = bool(prediction_data.get("draw_confirmed", True))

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
        event_status=event_status,
        draw_confirmed=draw_confirmed,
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
    """Atomically persist purchase lock right before clicking final purchase confirmation."""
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


def read_sokupat_credentials(mode_label: str) -> dict[str, str]:
    """Read required 4 即PAT credentials strictly from environment variables."""
    creds = {k: os.environ.get(k, "").strip() for k in REQUIRED_SOKUPAT_ENV_VARS}
    missing = [k for k, v in creds.items() if not v]
    if missing:
        raise SafetyViolationError(
            f"{mode_label} mode blocked: missing required environment variables: {', '.join(missing)}"
        )
    return creds


# ==============================================================================
# Playwright (Chromium) 遅延インポート＆即PAT自動操作エンジン
# ==============================================================================
def _load_sync_playwright() -> Any:
    """Lazy-import Playwright only when browser automation is explicitly invoked."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SokupatBrowserError(
            "Playwright が未インストールです。ブラウザ自動操作を実行するには "
            "`pip install playwright && playwright install chromium` を実行してください。"
        ) from exc
    return sync_playwright


def _save_debug_artifacts(
    page: Any,
    debug_dir: Path,
    event_id: str,
    step_name: str,
) -> tuple[Path | None, Path | None]:
    """Save BOTH full-page screenshot (.png) and rendered DOM HTML (.html) on error.

    Screenshot and HTML capture run independently so even if one fails, the other
    is still persisted under `data/sokupat_debug/` for immediate selector diagnosis.
    """
    shot_path: Path | None = None
    html_path: Path | None = None
    try:
        debug_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_step = re.sub(r"[^a-zA-Z0-9_\-]+", "_", step_name)[:40]
        base = debug_dir / f"sokupat_err_{event_id}_{safe_step}_{ts}"
    except Exception:
        return None, None

    try:
        png_target = base.with_suffix(".png")
        page.screenshot(path=str(png_target), full_page=True)
        shot_path = png_target
    except Exception:
        shot_path = None

    try:
        html_target = base.with_suffix(".html")
        cur_url = str(getattr(page, "url", "") or "")
        raw_html = str(page.content())
        header = f"<!-- jemi_win debug snapshot | step={step_name} | url={cur_url} | utc={ts} -->\n"
        html_target.write_text(header + raw_html, encoding="utf-8")
        html_path = html_target
    except Exception:
        html_path = None

    return shot_path, html_path


def _save_debug_screenshot(
    page: Any,
    debug_dir: Path,
    event_id: str,
    step_name: str,
) -> Path | None:
    """Backwards-compatible wrapper returning the screenshot path while also saving HTML."""
    shot_path, _ = _save_debug_artifacts(page, debug_dir, event_id, step_name)
    return shot_path


def _read_page_text(page: Any) -> str:
    """Safely read visible body text (falling back to raw HTML content)."""
    try:
        return str(page.inner_text("body"))
    except Exception:
        try:
            return str(page.content())
        except Exception:
            return ""


def _check_outside_voting_hours(page: Any) -> str | None:
    """Inspect current page text for JRA 即PAT outside-voting-hours messages."""
    body_text = _read_page_text(page)
    for kw in OUTSIDE_VOTING_HOURS_KEYWORDS:
        if kw in body_text:
            return kw
    return None


def _extract_available_balance_yen(page: Any) -> int | None:
    """Extract 即PAT available betting limit (円) from the logged-in top page if present."""
    body_text = _read_page_text(page)
    if not body_text:
        return None
    norm = body_text.translate(str.maketrans("０１２３４５６７８９，", "0123456789,"))
    for kw in INSUFFICIENT_BALANCE_KEYWORDS:
        if kw in body_text or kw in norm:
            if "0円" in norm or "０円" in body_text:
                return 0
    for pattern in (
        r"現時点での購入可能額[^\d]{0,20}([\d,]+)\s*円",
        r"購入限度額[^\d]{0,20}([\d,]+)\s*円",
    ):
        m = re.search(pattern, norm)
        if m:
            try:
                return int(m.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def _is_locator_disabled(loc: Any) -> bool:
    """Return True if a horse button/checkbox appears disabled (scratched or excluded)."""
    if hasattr(loc, "is_disabled"):
        try:
            if bool(loc.is_disabled()):
                return True
        except Exception:
            pass
    if hasattr(loc, "get_attribute"):
        try:
            disabled_attr = loc.get_attribute("disabled")
            if disabled_attr is not None:
                return True
            aria_dis = str(loc.get_attribute("aria-disabled") or "").lower()
            if aria_dis == "true":
                return True
            cls = str(loc.get_attribute("class") or "")
            if "disabled" in cls.split():
                return True
        except Exception:
            pass
    return False


def _inspect_submission_result(page: Any) -> tuple[str, str]:
    """Inspect post-submit page text for official acceptance or error modal/message."""
    body_text = _read_page_text(page)
    for kw in INSUFFICIENT_BALANCE_KEYWORDS:
        if kw in body_text:
            return "ERROR", kw
    for kw in PURCHASE_SUCCESS_KEYWORDS:
        if kw in body_text:
            return "ACCEPTED", kw
    for kw in PURCHASE_ERROR_KEYWORDS:
        if kw in body_text:
            return "ERROR", kw
    return "UNCONFIRMED", ""


def _find_first_visible(
    page: Any,
    selectors: list[str],
    timeout_ms: int = 4000,
) -> Any | None:
    """Try candidate selectors in priority order and return the first visible locator."""
    n = max(1, len(selectors))
    first_timeout = min(2500, max(500, timeout_ms // 3)) if n > 1 else max(300, timeout_ms)
    rest_timeout = max(300, max(0, timeout_ms - first_timeout) // max(1, n - 1)) if n > 1 else first_timeout
    for idx, sel in enumerate(selectors):
        try:
            loc = page.locator(sel).first
            loc.wait_for(state="visible", timeout=first_timeout if idx == 0 else rest_timeout)
            return loc
        except Exception:
            continue
    return None


def _fill_required(
    page: Any,
    selector_key: str,
    value: str,
    timeout_ms: int = 6000,
) -> Any:
    selectors = SOKUPAT_SELECTORS[selector_key]
    loc = _find_first_visible(page, selectors, timeout_ms=timeout_ms)
    if loc is None:
        raise RuntimeError(f"入力欄が見つかりません ({selector_key}): {selectors}")
    loc.fill(value)
    return loc


def _fill_optional(
    page: Any,
    selector_key: str,
    value: str,
    timeout_ms: int = 1200,
) -> bool:
    selectors = SOKUPAT_SELECTORS[selector_key]
    loc = _find_first_visible(page, selectors, timeout_ms=timeout_ms)
    if loc is None:
        return False
    loc.fill(value)
    return True


def _click_required(
    page: Any,
    selector_key: str,
    timeout_ms: int = 6000,
) -> None:
    selectors = SOKUPAT_SELECTORS[selector_key]
    loc = _find_first_visible(page, selectors, timeout_ms=timeout_ms)
    if loc is None:
        raise RuntimeError(f"ボタン／要素が見つかりません ({selector_key}): {selectors}")
    loc.click()


def _click_or_press_enter(
    page: Any,
    selector_key: str,
    fallback_input_loc: Any | None = None,
    timeout_ms: int = 6000,
) -> str:
    """Click the first matching submit button, or fall back to pressing Enter on the input."""
    selectors = SOKUPAT_SELECTORS[selector_key]
    loc = _find_first_visible(page, selectors, timeout_ms=timeout_ms)
    if loc is not None:
        loc.click()
        return "click"
    if fallback_input_loc is not None and hasattr(fallback_input_loc, "press"):
        fallback_input_loc.press("Enter")
        return "enter"
    raise RuntimeError(f"ボタン／要素が見つかりません ({selector_key}): {selectors}")


def _click_optional(page: Any, selector_key: str, timeout_ms: int = 1200) -> bool:
    selectors = SOKUPAT_SELECTORS[selector_key]
    loc = _find_first_visible(page, selectors, timeout_ms=timeout_ms)
    if loc is None:
        return False
    loc.click()
    return True


def _default_preview_pause(preview_wait_sec: int = 0) -> None:
    """Pause on the confirmation screen in --preview-browser mode without buying."""
    if preview_wait_sec > 0:
        time.sleep(preview_wait_sec)
        return
    if sys.stdin is not None and sys.stdin.isatty():
        input("【プレビュー一時停止】確認画面で停止中です。内容を確認後、Enterキーを押すとブラウザを閉じます...")


def run_sokupat_browser(
    order: PurchaseOrder,
    credentials: dict[str, str],
    lock_path: Path,
    preview_browser: bool,
    headless: bool = False,
    debug_dir: Path = DEFAULT_DEBUG_DIR,
    timeout_ms: int = 10000,
    pause_fn: Callable[[], None] | None = None,
    now_jst: datetime | None = None,
) -> dict[str, Any]:
    """Execute 即PAT Chromium automation for WIN5「完全セレクト」in preview or live mode.

    - Preview mode (`preview_browser=True`):
        Logs in -> checks balance -> WIN5 -> 当日/前日発売 tab -> 完全セレクト ->
        checks WIN1..WIN5 horses (verifying none are disabled/scratched) -> sets 100-yen unit ->
        transitions to confirmation screen -> pauses WITHOUT clicking the final
        purchase button and WITHOUT recording the duplicate-purchase lock.
    - Live mode (`preview_browser=False`):
        Same flow up to confirmation screen -> enters total amount (`order.cost_yen`) ->
        verifies final purchase button is present -> records duplicate-purchase lock
        RIGHT BEFORE clicking the final purchase button -> clicks submit -> verifies
        acceptance message or error modal.
    - Outside voting hours / insufficient balance:
        Raises `VotingHoursClosedError` / `InsufficientBalanceError` without writing any lock.
    - Any missing selector, scratched horse, post-submit error, or Playwright error:
        Saves BOTH debug screenshot (.png) and DOM HTML (.html) to `debug_dir`, then raises
        `SokupatBrowserError`.
    """
    sync_playwright = _load_sync_playwright()
    step = "init"
    lock_recorded = False
    submitted = False

    if now_jst is None:
        today_jst = datetime.now(JST).date()
    elif now_jst.tzinfo is None:
        today_jst = now_jst.date()
    else:
        today_jst = now_jst.astimezone(JST).date()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        context = browser.new_context(locale="ja-JP", viewport={"width": 1280, "height": 900})
        page = context.new_page()
        page.set_default_timeout(timeout_ms)

        try:
            # 1. 即PATトップへ遷移 & INET-ID ログイン（ボタン未一致時は Enter 送信フォールバック）
            step = "open_login"
            page.goto(SOKUPAT_URL, wait_until="domcontentloaded")
            closed_kw = _check_outside_voting_hours(page)
            if closed_kw:
                raise VotingHoursClosedError(f"即PAT投票受付時間外を検知しました（検知語: {closed_kw}）")

            step = "login_inet_id"
            inet_loc = _fill_required(
                page, "inet_id_input", credentials["SOKUPAT_INET_ID"], timeout_ms=timeout_ms
            )
            _click_or_press_enter(
                page, "inet_login_button", fallback_input_loc=inet_loc, timeout_ms=timeout_ms
            )
            page.wait_for_load_state("domcontentloaded")

            # 2. 加入者番号・暗証番号・P-ARS番号 認証（ボタン未一致時は Enter 送信フォールバック）
            step = "login_credentials"
            _fill_required(page, "subscriber_no_input", credentials["SOKUPAT_SUBSCRIBER_NO"], timeout_ms=timeout_ms)
            _fill_required(page, "pin_input", credentials["SOKUPAT_PIN"], timeout_ms=timeout_ms)
            pars_loc = _fill_required(
                page, "pars_no_input", credentials["SOKUPAT_PARS_NO"], timeout_ms=timeout_ms
            )
            _click_or_press_enter(
                page, "auth_submit_button", fallback_input_loc=pars_loc, timeout_ms=timeout_ms
            )
            page.wait_for_load_state("domcontentloaded")

            # お知らせダイアログがあれば閉じる
            _click_optional(page, "notice_dismiss_button", timeout_ms=1200)

            closed_kw = _check_outside_voting_hours(page)
            if closed_kw:
                raise VotingHoursClosedError(f"ログイン後に投票受付時間外を検知しました（検知語: {closed_kw}）")

            # 残高／購入限度額チェック（不足時はロック未記録で安全停止）
            step = "check_balance"
            avail_yen = _extract_available_balance_yen(page)
            if avail_yen is not None and avail_yen < order.cost_yen:
                raise InsufficientBalanceError(
                    f"購入限度額不足のため安全停止します（利用可能: {avail_yen:,}円 / 必要額: {order.cost_yen:,}円）"
                )

            # 3. WIN5メニュー → 当日発売/前日発売タブ明示選択 → 「完全セレクト」選択
            step = "open_win5_menu"
            _click_required(page, "win5_menu_button", timeout_ms=timeout_ms)
            page.wait_for_load_state("domcontentloaded")

            closed_kw = _check_outside_voting_hours(page)
            if closed_kw:
                raise VotingHoursClosedError(f"WIN5メニューで受付時間外を検知しました（検知語: {closed_kw}）")

            step = "select_win5_day_tab"
            try:
                ev_date = date.fromisoformat(order.event_date)
                if ev_date == today_jst:
                    _click_optional(page, "win5_day_tab_today", timeout_ms=1200)
                elif ev_date > today_jst:
                    _click_optional(page, "win5_day_tab_before", timeout_ms=1200)
            except ValueError:
                pass

            step = "select_kanzen_select"
            _click_required(page, "win5_kanzen_select_button", timeout_ms=timeout_ms)
            page.wait_for_load_state("domcontentloaded")

            # 4. WIN1〜WIN5 の各レースで推奨馬番を選択（取消/除外の disabled ボタンを事前検知）
            for leg_no, horse_nos in enumerate(order.picks_per_leg, start=1):
                step = f"select_win{leg_no}"
                tab_sels = [
                    tpl.format(leg_no=leg_no)
                    for tpl in SOKUPAT_SELECTORS["win5_leg_tab_templates"]
                ]
                tab_loc = _find_first_visible(page, tab_sels, timeout_ms=1200)
                if tab_loc is not None:
                    tab_loc.click()

                for horse_no in horse_nos:
                    horse_sels = [
                        tpl.format(leg_no=leg_no, horse_no=horse_no, horse_no_02=f"{horse_no:02d}")
                        for tpl in SOKUPAT_SELECTORS["win5_horse_checkbox_templates"]
                    ]
                    h_loc = _find_first_visible(page, horse_sels, timeout_ms=timeout_ms)
                    if h_loc is None:
                        raise RuntimeError(
                            f"WIN{leg_no} 馬番{horse_no} のチェック要素が見つかりません: {horse_sels}"
                        )
                    if _is_locator_disabled(h_loc):
                        raise RuntimeError(
                            f"WIN{leg_no} 馬番{horse_no} は無効化（出走取消・競走除外の可能性）のためロック未記録で安全停止します。"
                        )
                    h_loc.click()

                if leg_no < WIN5_NUM_LEGS:
                    _click_optional(page, "win5_leg_next_button", timeout_ms=800)

            # 5. 1点あたり金額入力（100円単位の "1"）→ セット → 購入予定リスト（確認画面）へ遷移
            step = "set_and_goto_confirmation"
            _fill_optional(page, "win5_unit_amount_input", "1", timeout_ms=1500)
            _click_optional(page, "win5_set_button", timeout_ms=2000)

            step = "goto_confirmation"
            _click_required(page, "win5_confirm_transition_button", timeout_ms=timeout_ms)
            page.wait_for_load_state("domcontentloaded")

            closed_kw = _check_outside_voting_hours(page)
            if closed_kw:
                raise VotingHoursClosedError(f"確認画面で受付時間外を検知しました（検知語: {closed_kw}）")

            # 6. プレビューモード：購入確定ボタンを押さずに一時停止（ロック記録なし）
            if preview_browser:
                step = "preview_pause"
                if pause_fn is not None:
                    pause_fn()
                else:
                    _default_preview_pause()
                return {
                    "status": "PREVIEW_PAUSED",
                    "submitted": False,
                    "lock_recorded": False,
                    "available_balance_yen": avail_yen,
                    "submission_verification": None,
                    "submission_detail": None,
                    "screenshot_path": None,
                    "html_path": None,
                }

            # 7. LIVE実発注モード：合計金額入力 → 最終確定ボタン確認 → 直前でロック記録 → 確定クリック
            step = "fill_total_amount"
            _fill_required(page, "confirm_amount_input", str(order.cost_yen), timeout_ms=timeout_ms)

            step = "locate_final_submit"
            final_btn = _find_first_visible(
                page, SOKUPAT_SELECTORS["final_purchase_button"], timeout_ms=timeout_ms
            )
            if final_btn is None:
                raise RuntimeError(
                    f"最終購入確定ボタンが見つかりません: {SOKUPAT_SELECTORS['final_purchase_button']}"
                )

            # 最終安全チェック：合計金額入力後、確定ボタンを押す直前で二重購入ロックを記録
            step = "record_lock_and_submit"
            record_purchase_lock(order, lock_path)
            lock_recorded = True

            final_btn.click()
            _click_optional(page, "final_confirm_dialog_ok", timeout_ms=2000)
            page.wait_for_load_state("domcontentloaded")
            submitted = True

            # 8. 投票確定後の受付完了文言／エラーモーダル検知
            step = "verify_submission_result"
            verdict, detail_kw = _inspect_submission_result(page)
            if verdict == "ERROR":
                raise RuntimeError(
                    f"投票確定後にエラー画面／文言を検知しました（検知語: {detail_kw}）。"
                    "二重購入ロックは記録済みのため、必ずJRA公式照会画面で成立有無を確認してください。"
                )

            return {
                "status": "SUBMITTED",
                "submitted": submitted,
                "lock_recorded": lock_recorded,
                "available_balance_yen": avail_yen,
                "submission_verification": verdict,
                "submission_detail": detail_kw or None,
                "screenshot_path": None,
                "html_path": None,
            }

        except (VotingHoursClosedError, InsufficientBalanceError):
            # 受付時間外・残高不足はロックを記録せず安全停止
            raise
        except Exception as exc:
            shot, html_dump = _save_debug_artifacts(page, debug_dir, order.event_id, step)
            suffix = ""
            if shot:
                suffix += f" [screenshot: {shot}]"
            if html_dump:
                suffix += f" [html: {html_dump}]"
            raise SokupatBrowserError(
                f"即PATブラウザ操作中にエラー発生 (step={step}): {exc}{suffix}",
                screenshot_path=shot,
                html_path=html_dump,
            ) from exc
        finally:
            try:
                context.close()
            except Exception:
                pass
            try:
                browser.close()
            except Exception:
                pass


def execute_sokupat_order(
    order: PurchaseOrder,
    lock_path: Path,
    dry_run: bool = DRY_RUN,
    confirm_live: bool = False,
    preview_browser: bool = False,
    headless: bool = False,
    debug_dir: Path = DEFAULT_DEBUG_DIR,
    timeout_ms: int = 10000,
    pause_fn: Callable[[], None] | None = None,
    now_jst: datetime | None = None,
) -> dict[str, Any]:
    """Execute dry-run audit, browser preview, or guarded live 即PAT submission."""
    if preview_browser and (not dry_run or confirm_live):
        raise SafetyViolationError(
            "--preview-browser cannot be combined with --live or --confirm-live"
        )

    # Always enforce duplicate-purchase check before any mode runs
    verify_not_duplicate(order, lock_path)

    if preview_browser:
        mode = "PREVIEW_BROWSER"
    elif (not dry_run) and confirm_live:
        mode = "LIVE"
    else:
        mode = "DRY_RUN"

    summary: dict[str, Any] = {
        "mode": mode,
        "status": "DRY_RUN_OK" if mode == "DRY_RUN" else "PENDING",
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
        "lock_recorded": False,
    }

    if mode == "DRY_RUN":
        summary["message"] = (
            "DRY_RUN=True 安全停止モード: 全検算（点数・上限額・二重購入キー）を通過しました。実発注は行っていません。"
        )
        return summary

    # Block unconfirmed, finished, or past-date predictions BEFORE touching the browser
    validate_order_for_browser_execution(order, now_jst=now_jst)

    # Both PREVIEW_BROWSER and LIVE require all 4 即PAT environment variables
    creds = read_sokupat_credentials(mode)

    try:
        browser_res = run_sokupat_browser(
            order=order,
            credentials=creds,
            lock_path=lock_path,
            preview_browser=(mode == "PREVIEW_BROWSER"),
            headless=headless,
            debug_dir=debug_dir,
            timeout_ms=timeout_ms,
            pause_fn=pause_fn,
            now_jst=now_jst,
        )
    except VotingHoursClosedError as exc:
        summary["status"] = "OUTSIDE_VOTING_HOURS"
        summary["submitted"] = False
        summary["lock_recorded"] = False
        summary["message"] = f"安全停止（ロック未記録）: {exc}"
        return summary
    except InsufficientBalanceError as exc:
        summary["status"] = "INSUFFICIENT_BALANCE"
        summary["submitted"] = False
        summary["lock_recorded"] = False
        summary["message"] = f"安全停止（ロック未記録）: {exc}"
        return summary

    summary["status"] = browser_res["status"]
    summary["submitted"] = bool(browser_res["submitted"])
    summary["lock_recorded"] = bool(browser_res["lock_recorded"])
    if browser_res.get("available_balance_yen") is not None:
        summary["available_balance_yen"] = int(browser_res["available_balance_yen"])
    if browser_res.get("submission_verification") is not None:
        summary["submission_verification"] = browser_res["submission_verification"]
    if browser_res.get("submission_detail") is not None:
        summary["submission_detail"] = browser_res["submission_detail"]

    if mode == "PREVIEW_BROWSER":
        summary["message"] = (
            "PREVIEW_BROWSER 完了: 即PATログイン〜WIN5完全セレクト〜確認画面遷移まで検証しました"
            "（購入確定未押下・二重購入ロック未記録）。"
        )
    else:
        ver = browser_res.get("submission_verification") or "UNCONFIRMED"
        detail = browser_res.get("submission_detail")
        if ver == "ACCEPTED":
            summary["message"] = (
                f"LIVE 投票受付確認済 ({detail}): 合計金額入力後、確定直前に二重購入ロックを記録し投票を受付完了しました。"
            )
        else:
            summary["message"] = (
                "LIVE 投票送信完了（受付文言未確認）: 必ずJRA公式照会画面で投票成立をご確認ください。"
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
        default=None,
        help=f"1開催日あたり最大投資上限ロック MAX_WIN5_YEN (default: 環境変数/.env または {DEFAULT_MAX_WIN5_YEN})",
    )
    p.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_DOTENV_PATH,
        help="認証情報・設定 .env ファイルのパス (default: リポジトリ直下 .env)",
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
        "--debug-dir",
        type=Path,
        default=DEFAULT_DEBUG_DIR,
        help="エラー時スクリーンショット保存ディレクトリ (default: data/sokupat_debug/)",
    )
    p.add_argument(
        "--preview-browser",
        action="store_true",
        help="即PATログイン〜WIN5完全セレクト〜確認画面遷移まで自動実行し、確定ボタンを押さず一時停止（ロック非記録）",
    )
    p.add_argument(
        "--preview-wait-sec",
        type=int,
        default=0,
        help="--preview-browser 時の自動待機秒数（0 の場合は Enter キー待ち）",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="Chromium をヘッドレスモードで起動（既定: 画面表示あり）",
    )
    p.add_argument(
        "--timeout-ms",
        type=int,
        default=10000,
        help="Playwright 要素待機タイムアウト（ミリ秒 / default: 10000）",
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
    # Load .env before checking MAX_WIN5_YEN or 即PAT credentials (OS env always wins)
    load_dotenv_file(args.env_file)

    if not args.prediction.exists():
        print(f"ERROR: prediction JSON not found: {args.prediction}", file=sys.stderr)
        return 2

    prediction_data = json.loads(args.prediction.read_text(encoding="utf-8"))
    dry_run = DRY_RUN if not args.live else False
    pause_cb = (
        (lambda: _default_preview_pause(args.preview_wait_sec))
        if args.preview_browser
        else None
    )

    try:
        max_win5_yen = args.max_yen if args.max_yen is not None else get_max_win5_yen()
        order = build_purchase_order(
            prediction_data=prediction_data,
            plan=args.plan,
            budget_yen=args.budget,
            max_win5_yen=max_win5_yen,
        )
        result = execute_sokupat_order(
            order=order,
            lock_path=args.lock_file,
            dry_run=dry_run,
            confirm_live=args.confirm_live,
            preview_browser=args.preview_browser,
            headless=args.headless,
            debug_dir=args.debug_dir,
            timeout_ms=args.timeout_ms,
            pause_fn=pause_cb,
        )
    except SafetyViolationError as exc:
        print(f"SAFETY STOP: {exc}", file=sys.stderr)
        return 1
    except SokupatBrowserError as exc:
        print(f"BROWSER ERROR (SAFE EXIT): {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
