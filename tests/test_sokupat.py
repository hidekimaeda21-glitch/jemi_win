"""Safety & Playwright mock tests for buy_sokupat_jemi_win.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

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


def _set_dummy_credentials(monkeypatch) -> None:
    monkeypatch.setenv("SOKUPAT_INET_ID", "TESTINET")
    monkeypatch.setenv("SOKUPAT_SUBSCRIBER_NO", "12345678")
    monkeypatch.setenv("SOKUPAT_PIN", "1234")
    monkeypatch.setenv("SOKUPAT_PARS_NO", "5678")


class FakeLocator:
    """Minimal Playwright Locator stub recording fill/click actions."""

    def __init__(self, page: "FakePage", selector: str) -> None:
        self._page = page
        self._selector = selector

    @property
    def first(self) -> "FakeLocator":
        return self

    def wait_for(self, state: str = "visible", timeout: int = 1000) -> None:
        if self._selector in self._page.missing_selectors:
            raise TimeoutError(f"Element not found: {self._selector}")
        if self._page.only_first_candidates and self._selector not in self._page.allowed_selectors:
            raise TimeoutError(f"Not primary candidate: {self._selector}")

    def fill(self, value: str) -> None:
        self._page.events.append(("fill", self._selector, value))

    def click(self) -> None:
        if self._page.on_click_hook is not None:
            self._page.on_click_hook(self._selector)
        self._page.events.append(("click", self._selector, None))


class FakePage:
    """Playwright Page stub simulating 即PAT navigation, text, and screenshot capture."""

    def __init__(
        self,
        body_text: str = "即PAT ネット投票メニュー WIN5 完全セレクト",
        missing_selectors: set[str] | None = None,
        on_click_hook: Any = None,
    ) -> None:
        self.body_text = body_text
        self.missing_selectors = missing_selectors or set()
        self.on_click_hook = on_click_hook
        self.only_first_candidates = False
        self.allowed_selectors: set[str] = set()
        self.events: list[tuple[str, str, Any]] = []
        self.screenshots: list[Path] = []
        self.default_timeout = 10000

    def set_default_timeout(self, ms: int) -> None:
        self.default_timeout = ms

    def goto(self, url: str, wait_until: str = "domcontentloaded") -> None:
        self.events.append(("goto", url, wait_until))

    def wait_for_load_state(self, state: str = "domcontentloaded") -> None:
        self.events.append(("wait_load", state, None))

    def inner_text(self, selector: str) -> str:
        return self.body_text

    def content(self) -> str:
        return f"<html><body>{self.body_text}</body></html>"

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(self, selector)

    def screenshot(self, path: str, full_page: bool = True) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x89PNG\r\n\x1a\nFAKE_SCREENSHOT")
        self.screenshots.append(p)
        self.events.append(("screenshot", str(p), full_page))


class FakeContext:
    def __init__(self, page: FakePage) -> None:
        self._page = page
        self.closed = False

    def new_page(self) -> FakePage:
        return self._page

    def close(self) -> None:
        self.closed = True


class FakeBrowser:
    def __init__(self, page: FakePage) -> None:
        self._page = page
        self.closed = False
        self.headless_arg: bool | None = None

    def new_context(self, **kwargs: Any) -> FakeContext:
        return FakeContext(self._page)

    def close(self) -> None:
        self.closed = True


class FakeSyncPlaywright:
    def __init__(self, page: FakePage) -> None:
        self.page = page
        self.browser = FakeBrowser(page)
        self.chromium = self

    def launch(self, headless: bool = False) -> FakeBrowser:
        self.browser.headless_arg = headless
        return self.browser

    def __call__(self) -> "FakeSyncPlaywright":
        return self

    def __enter__(self) -> "FakeSyncPlaywright":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


# ------------------------------------------------------------------------------
# Core safety & dry-run tests (Playwright NOT required)
# ------------------------------------------------------------------------------
def test_default_dry_run_is_strictly_true() -> None:
    assert sokupat.DRY_RUN is True


def test_selectors_dictionary_centralized_at_top() -> None:
    assert sokupat.SOKUPAT_URL == "https://www.ipat.jra.go.jp/"
    expected_keys = {
        "inet_id_input",
        "inet_login_button",
        "subscriber_no_input",
        "pin_input",
        "pars_no_input",
        "auth_submit_button",
        "win5_menu_button",
        "win5_kanzen_select_button",
        "win5_leg_tab_templates",
        "win5_horse_checkbox_templates",
        "win5_confirm_transition_button",
        "confirm_amount_input",
        "final_purchase_button",
    }
    assert expected_keys.issubset(set(sokupat.SOKUPAT_SELECTORS.keys()))
    assert len(sokupat.OUTSIDE_VOTING_HOURS_KEYWORDS) >= 5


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
    assert out["lock_recorded"] is False
    assert out["plan"] == plan
    assert out["cost_yen"] <= 3200
    assert not lock_path.exists()
    assert "playwright" not in sys.modules


def test_max_win5_yen_ceiling_blocks_overspend() -> None:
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
    assert not lock_path.exists()


def test_live_with_confirm_requires_env_credentials(tmp_path: Path, monkeypatch) -> None:
    for k in sokupat.REQUIRED_SOKUPAT_ENV_VARS:
        monkeypatch.delenv(k, raising=False)
    pred = _sample_prediction_payload()
    order = sokupat.build_purchase_order(pred, plan="balance", budget_yen=3200, max_win5_yen=4800)
    with pytest.raises(sokupat.SafetyViolationError, match="missing required environment variables"):
        sokupat.execute_sokupat_order(order, lock_path=tmp_path / "lock.json", dry_run=False, confirm_live=True)


def test_preview_browser_cannot_combine_with_live(tmp_path: Path, capsys) -> None:
    pred_path = tmp_path / "win5_prediction.json"
    pred_path.write_text(json.dumps(_sample_prediction_payload()), encoding="utf-8")
    rc = sokupat.main(
        [
            "--preview-browser",
            "--live",
            "--confirm-live",
            "--prediction",
            str(pred_path),
            "--lock-file",
            str(tmp_path / "lock.json"),
        ]
    )
    assert rc == 1
    assert "cannot be combined" in capsys.readouterr().err


# ------------------------------------------------------------------------------
# Playwright mocked browser flow tests (--preview-browser, --live, closed, error)
# ------------------------------------------------------------------------------
def test_preview_browser_pauses_at_confirmation_without_submit_or_lock(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    _set_dummy_credentials(monkeypatch)
    fake_page = FakePage()
    fake_pw = FakeSyncPlaywright(fake_page)
    paused_flag = {"called": False}

    monkeypatch.setattr(sokupat, "_load_sync_playwright", lambda: fake_pw)
    monkeypatch.setattr(
        sokupat,
        "_default_preview_pause",
        lambda wait_sec=0: paused_flag.__setitem__("called", True),
    )

    pred_path = tmp_path / "win5_prediction.json"
    lock_path = tmp_path / "lock.json"
    debug_dir = tmp_path / "debug"
    pred_path.write_text(json.dumps(_sample_prediction_payload()), encoding="utf-8")

    rc = sokupat.main(
        [
            "--preview-browser",
            "--plan",
            "balance",
            "--budget",
            "3200",
            "--prediction",
            str(pred_path),
            "--lock-file",
            str(lock_path),
            "--debug-dir",
            str(debug_dir),
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "PREVIEW_BROWSER"
    assert out["status"] == "PREVIEW_PAUSED"
    assert out["submitted"] is False
    assert out["lock_recorded"] is False
    assert paused_flag["called"] is True
    assert not lock_path.exists()
    assert fake_pw.browser.closed is True

    # Verify login + WIN5 + 完全セレクト + confirmation transition happened, but NOT final purchase
    actions = [(op, sel) for op, sel, _ in fake_page.events]
    assert ("goto", sokupat.SOKUPAT_URL) in actions
    assert ("fill", sokupat.SOKUPAT_SELECTORS["inet_id_input"][0]) in actions
    assert ("fill", sokupat.SOKUPAT_SELECTORS["subscriber_no_input"][0]) in actions
    assert ("click", sokupat.SOKUPAT_SELECTORS["win5_menu_button"][0]) in actions
    assert ("click", sokupat.SOKUPAT_SELECTORS["win5_kanzen_select_button"][0]) in actions
    assert ("click", sokupat.SOKUPAT_SELECTORS["win5_confirm_transition_button"][0]) in actions
    for final_sel in sokupat.SOKUPAT_SELECTORS["final_purchase_button"]:
        assert ("click", final_sel) not in actions


def test_live_confirm_records_lock_after_amount_and_right_before_final_click(
    tmp_path: Path, monkeypatch
) -> None:
    _set_dummy_credentials(monkeypatch)
    pred = _sample_prediction_payload()
    lock_path = tmp_path / "lock.json"
    order = sokupat.build_purchase_order(pred, plan="balance", budget_yen=3200, max_win5_yen=4800)

    lock_state_on_final_click = {"existed": False, "amount_filled_before": False}
    final_sels = set(sokupat.SOKUPAT_SELECTORS["final_purchase_button"])
    amount_sel = sokupat.SOKUPAT_SELECTORS["confirm_amount_input"][0]

    def on_click(sel: str) -> None:
        if sel in final_sels:
            lock_state_on_final_click["existed"] = lock_path.exists()
            lock_state_on_final_click["amount_filled_before"] = any(
                op == "fill" and s == amount_sel and val == str(order.cost_yen)
                for op, s, val in fake_page.events
            )

    fake_page = FakePage(on_click_hook=on_click)
    fake_pw = FakeSyncPlaywright(fake_page)
    monkeypatch.setattr(sokupat, "_load_sync_playwright", lambda: fake_pw)

    res = sokupat.execute_sokupat_order(
        order=order,
        lock_path=lock_path,
        dry_run=False,
        confirm_live=True,
        preview_browser=False,
        headless=True,
        debug_dir=tmp_path / "debug",
    )

    assert res["mode"] == "LIVE"
    assert res["status"] == "SUBMITTED"
    assert res["submitted"] is True
    assert res["lock_recorded"] is True
    assert lock_path.exists()
    assert lock_state_on_final_click["amount_filled_before"] is True
    assert lock_state_on_final_click["existed"] is True
    assert fake_pw.browser.headless_arg is True


def test_outside_voting_hours_stops_safely_without_lock(tmp_path: Path, monkeypatch) -> None:
    _set_dummy_credentials(monkeypatch)
    fake_page = FakePage(body_text="ただいま発売時間外のため、WIN5の投票は受け付けておりません。")
    fake_pw = FakeSyncPlaywright(fake_page)
    monkeypatch.setattr(sokupat, "_load_sync_playwright", lambda: fake_pw)

    pred = _sample_prediction_payload()
    lock_path = tmp_path / "lock.json"
    order = sokupat.build_purchase_order(pred, plan="balance", budget_yen=3200, max_win5_yen=4800)

    res = sokupat.execute_sokupat_order(
        order=order,
        lock_path=lock_path,
        dry_run=False,
        confirm_live=True,
        debug_dir=tmp_path / "debug",
    )
    assert res["status"] == "OUTSIDE_VOTING_HOURS"
    assert res["submitted"] is False
    assert res["lock_recorded"] is False
    assert not lock_path.exists()


def test_missing_element_saves_debug_screenshot_without_lock(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    _set_dummy_credentials(monkeypatch)
    missing = set(sokupat.SOKUPAT_SELECTORS["win5_kanzen_select_button"])
    fake_page = FakePage(missing_selectors=missing)
    fake_pw = FakeSyncPlaywright(fake_page)
    monkeypatch.setattr(sokupat, "_load_sync_playwright", lambda: fake_pw)

    pred_path = tmp_path / "win5_prediction.json"
    lock_path = tmp_path / "lock.json"
    debug_dir = tmp_path / "sokupat_debug"
    pred_path.write_text(json.dumps(_sample_prediction_payload()), encoding="utf-8")

    rc = sokupat.main(
        [
            "--preview-browser",
            "--prediction",
            str(pred_path),
            "--lock-file",
            str(lock_path),
            "--debug-dir",
            str(debug_dir),
        ]
    )
    assert rc == 1
    assert not lock_path.exists()
    shots = list(debug_dir.glob("sokupat_err_20261213_*.png"))
    assert len(shots) == 1
    assert shots[0].stat().st_size > 0
    assert "BROWSER ERROR" in capsys.readouterr().err


# ------------------------------------------------------------------------------
# Pure-stdlib .env auto-loading tests
# ------------------------------------------------------------------------------
def test_dotenv_loader_parses_values_comments_quotes_and_bom(tmp_path: Path, monkeypatch) -> None:
    keys = (*sokupat.REQUIRED_SOKUPAT_ENV_VARS, "MAX_WIN5_YEN")
    for k in keys:
        monkeypatch.delenv(k, raising=False)

    env_file = tmp_path / ".env"
    content = (
        "\ufeff# 即PAT設定\r\n"
        "\r\n"
        "SOKUPAT_INET_ID=INET001\r\n"
        'SOKUPAT_SUBSCRIBER_NO="87654321"\r\n'
        "SOKUPAT_PIN='4321'\r\n"
        "SOKUPAT_PARS_NO=9876\r\n"
        "MAX_WIN5_YEN=4800\r\n"
    )
    env_file.write_bytes(content.encode("utf-8"))

    loaded = sokupat.load_dotenv_file(env_file)
    assert loaded["SOKUPAT_INET_ID"] == "INET001"
    assert loaded["SOKUPAT_SUBSCRIBER_NO"] == "87654321"
    assert loaded["SOKUPAT_PIN"] == "4321"
    assert loaded["SOKUPAT_PARS_NO"] == "9876"
    assert loaded["MAX_WIN5_YEN"] == "4800"
    assert sokupat.get_max_win5_yen() == 4800


def test_dotenv_loader_respects_os_env_precedence(tmp_path: Path, monkeypatch) -> None:
    for k in (*sokupat.REQUIRED_SOKUPAT_ENV_VARS, "MAX_WIN5_YEN"):
        monkeypatch.delenv(k, raising=False)

    # OS env takes precedence over .env
    monkeypatch.setenv("SOKUPAT_INET_ID", "OS_INET_WINS")
    monkeypatch.setenv("MAX_WIN5_YEN", "3200")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SOKUPAT_INET_ID=DOTENV_IGNORED\n"
        "SOKUPAT_SUBSCRIBER_NO=11223344\n"
        "MAX_WIN5_YEN=9600\n",
        encoding="utf-8",
    )

    loaded = sokupat.load_dotenv_file(env_file)
    assert "SOKUPAT_INET_ID" not in loaded
    assert "MAX_WIN5_YEN" not in loaded
    assert loaded["SOKUPAT_SUBSCRIBER_NO"] == "11223344"
    assert sokupat.os.environ["SOKUPAT_INET_ID"] == "OS_INET_WINS"
    assert sokupat.get_max_win5_yen() == 3200


def test_dotenv_missing_file_is_safe_noop(tmp_path: Path) -> None:
    assert sokupat.load_dotenv_file(tmp_path / "does_not_exist.env") == {}


def test_main_loads_dotenv_for_max_yen_and_preview_credentials(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    for k in (*sokupat.REQUIRED_SOKUPAT_ENV_VARS, "MAX_WIN5_YEN"):
        monkeypatch.delenv(k, raising=False)

    pred_path = tmp_path / "win5_prediction.json"
    pred_path.write_text(json.dumps(_sample_prediction_payload()), encoding="utf-8")

    # 1. MAX_WIN5_YEN=1600 inside .env blocks a 3200 yen budget
    low_cap_env = tmp_path / "low_cap.env"
    low_cap_env.write_text("MAX_WIN5_YEN=1600\n", encoding="utf-8")
    rc_blocked = sokupat.main(
        [
            "--budget",
            "3200",
            "--env-file",
            str(low_cap_env),
            "--prediction",
            str(pred_path),
            "--lock-file",
            str(tmp_path / "lock.json"),
        ]
    )
    assert rc_blocked == 1
    assert "MAX_WIN5_YEN" in capsys.readouterr().err

    # 2. Full credentials + MAX_WIN5_YEN=4800 loaded solely from .env work in --preview-browser
    for k in (*sokupat.REQUIRED_SOKUPAT_ENV_VARS, "MAX_WIN5_YEN"):
        monkeypatch.delenv(k, raising=False)
    full_env = tmp_path / "full.env"
    full_env.write_text(
        "SOKUPAT_INET_ID=ENV_INET\n"
        "SOKUPAT_SUBSCRIBER_NO=55667788\n"
        "SOKUPAT_PIN=2468\n"
        "SOKUPAT_PARS_NO=1357\n"
        "MAX_WIN5_YEN=4800\n",
        encoding="utf-8",
    )
    fake_page = FakePage()
    fake_pw = FakeSyncPlaywright(fake_page)
    monkeypatch.setattr(sokupat, "_load_sync_playwright", lambda: fake_pw)
    monkeypatch.setattr(sokupat, "_default_preview_pause", lambda wait_sec=0: None)

    rc_ok = sokupat.main(
        [
            "--preview-browser",
            "--budget",
            "3200",
            "--env-file",
            str(full_env),
            "--prediction",
            str(pred_path),
            "--lock-file",
            str(tmp_path / "lock2.json"),
            "--debug-dir",
            str(tmp_path / "debug2"),
        ]
    )
    assert rc_ok == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "PREVIEW_BROWSER"
    assert out["status"] == "PREVIEW_PAUSED"
    assert ("fill", sokupat.SOKUPAT_SELECTORS["inet_id_input"][0], "ENV_INET") in fake_page.events

