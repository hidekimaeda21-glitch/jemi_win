"""Tests for WIN5 Ver.2.1 (100-point odds-free scoring + chaos filter) and netkeiba upcoming ingestion."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from jemi_win.data.netkeiba_upcoming import (
    candidate_dates_for_phase,
    parse_netkeiba_odds_json,
    parse_netkeiba_shutuba,
    parse_netkeiba_shutuba_past,
    parse_netkeiba_win5_page,
)
from jemi_win.db import DatabaseRepository
from jemi_win.features.win_features import build_win_feature_table
from jemi_win.model.ver21_scoring import score_race_ver21
from jemi_win.pipeline import run_scheduled_cycle


def test_ver21_scoring_is_strictly_odds_free_and_bounded(synthetic_win5_dataset) -> None:
    _, entries_df, past_df = synthetic_win5_dataset
    feat_df = build_win_feature_table(entries_df, past_df)
    one_race = feat_df[feat_df["race_id"] == feat_df["race_id"].iloc[0]].copy()

    scored_orig, sum_orig = score_race_ver21(one_race)

    # Corrupt ALL odds/market/popularity columns dramatically
    mut = one_race.copy()
    mut["win_odds"] = np.linspace(1.1, 300.0, len(mut))
    mut["log_win_odds"] = np.log(mut["win_odds"])
    mut["market_implied_prob"] = 1.0 / len(mut)
    mut["popularity"] = np.arange(len(mut), 0, -1)

    scored_mut, sum_mut = score_race_ver21(mut)

    cols = [
        "ver21_ability",
        "ver21_win_repro",
        "ver21_course_physics",
        "ver21_pace_scenario",
        "ver21_raw_score",
        "ver21_chaos_deduction",
        "ver21_final_score",
        "ver21_win_prob",
    ]
    np.testing.assert_allclose(scored_orig[cols].to_numpy(), scored_mut[cols].to_numpy(), rtol=0, atol=1e-12)
    assert sum_orig == sum_mut

    # Axis bounds & exact softmax sum == 1.0
    assert (scored_orig["ver21_ability"].between(0.0, 40.0)).all()
    assert (scored_orig["ver21_win_repro"].between(0.0, 25.0)).all()
    assert (scored_orig["ver21_course_physics"].between(0.0, 20.0)).all()
    assert (scored_orig["ver21_pace_scenario"].between(0.0, 15.0)).all()
    assert abs(float(scored_orig["ver21_win_prob"].sum()) - 1.0) < 1e-9


def test_ver21_chaos_deduction_penalizes_handicap_crowded_races() -> None:
    # Clear standout non-handicap 10-horse race vs evenly-matched 16-horse handicap soft-going race
    standout = pd.DataFrame(
        [
            {
                "horse_no": i + 1,
                "horse_best_past_rating_z": 2.4 if i == 0 else -0.3,
                "horse_win_rate_z": 2.2 if i == 0 else -0.3,
                "horse_recent5_win_rate_z": 2.0 if i == 0 else -0.2,
                "horse_last_finish_pct": 0.0 if i == 0 else 0.6,
                "horse_win_conversion_index": 0.75 if i == 0 else 0.15,
                "horse_win_conversion_z": 2.1 if i == 0 else -0.2,
                "is_handicap": 0.0,
                "is_soft_going": 0.0,
                "field_size": 10.0,
            }
            for i in range(10)
        ]
    )
    chaotic = pd.DataFrame(
        [
            {
                "horse_no": i + 1,
                "horse_best_past_rating_z": 0.1 if i < 4 else -0.1,
                "horse_win_rate_z": 0.05,
                "horse_recent5_win_rate_z": 0.0,
                "horse_last_finish_pct": 0.4,
                "horse_win_conversion_index": 0.30,
                "horse_win_conversion_z": 0.0,
                "is_handicap": 1.0,
                "is_soft_going": 1.0,
                "field_size": 16.0,
            }
            for i in range(16)
        ]
    )
    _, s_standout = score_race_ver21(standout)
    _, s_chaotic = score_race_ver21(chaotic)
    assert s_standout.ver21_chaos_rank == "solid"
    assert s_chaotic.ver21_chaos_rank == "chaotic"
    assert s_chaotic.race_chaos_deduction > s_standout.race_chaos_deduction


def test_candidate_dates_probes_chronologically_without_weekday_filter() -> None:
    # Always starts from ref_date (today) regardless of phase or weekday (Sat/Sun/holiday)
    for phase in ("friday_initial", "saturday_preview", "sunday_final"):
        cands = candidate_dates_for_phase(phase, ref_date=date(2026, 12, 19))
        assert cands[0] == date(2026, 12, 19)
        assert cands[1] == date(2026, 12, 20)
        assert cands[2] == date(2026, 12, 21)


def test_discover_upcoming_handles_saturday_fallback_finished_and_holiday() -> None:
    from jemi_win.data.netkeiba_upcoming import discover_upcoming_win5_netkeiba

    def _make_html(d: date, kind: str) -> str:
        # kind: "upcoming" | "finished" | "none"
        title = f"WIN5対象レース | {d.year}年{d.month}月{d.day}日 レース情報(JRA) - netkeiba"
        if kind == "none":
            return f"<html><head><title>{title}</title></head><body>対象レースなし</body></html>"
        page = "shutuba" if kind == "upcoming" else "result"
        links = "".join(
            f'<a href="/race/{page}.html?race_id={d.year}06050{i:02d}10">R{i}</a>'
            for i in range(1, 6)
        )
        return f"<html><head><title>{title}</title></head><body>{links}</body></html>"

    class _FakeResp:
        def __init__(self, html: str) -> None:
            self.status_code = 200
            self.content = html.encode("utf-8")

    class _FakeSess:
        def __init__(self, pages: dict[str, str]) -> None:
            self.pages = pages

        def get(self, url: str, timeout: int = 15) -> _FakeResp:
            ymd = url.split("date=")[-1]
            return _FakeResp(self.pages.get(ymd, "<html></html>"))

    # Case 1: Saturday 2026-12-19 has upcoming WIN5 -> MUST pick 20261219 (not 20261220)
    sess_sat = _FakeSess(
        {
            "20261219": _make_html(date(2026, 12, 19), "upcoming"),
            "20261220": _make_html(date(2026, 12, 20), "upcoming"),
        }
    )
    ev1 = discover_upcoming_win5_netkeiba(phase="saturday_preview", ref_date=date(2026, 12, 19), session=sess_sat)
    assert ev1 is not None and ev1["event_id"] == "20261219"

    # Case 2: Saturday 2026-12-19 has NO WIN5 -> falls forward to Sunday 20261220
    sess_sun = _FakeSess(
        {
            "20261219": _make_html(date(2026, 12, 19), "none"),
            "20261220": _make_html(date(2026, 12, 20), "upcoming"),
        }
    )
    ev2 = discover_upcoming_win5_netkeiba(phase="saturday_preview", ref_date=date(2026, 12, 19), session=sess_sun)
    assert ev2 is not None and ev2["event_id"] == "20261220"

    # Case 3: Saturday 2026-12-19 already finished (result.html) -> skips to 20261220
    sess_fin = _FakeSess(
        {
            "20261219": _make_html(date(2026, 12, 19), "finished"),
            "20261220": _make_html(date(2026, 12, 20), "upcoming"),
        }
    )
    ev3 = discover_upcoming_win5_netkeiba(phase="saturday_preview", ref_date=date(2026, 12, 19), session=sess_fin)
    assert ev3 is not None and ev3["event_id"] == "20261220"

    # Case 4: National holiday Monday 2026-09-21 has upcoming WIN5 -> picks 20260921
    sess_hol = _FakeSess(
        {
            "20260920": _make_html(date(2026, 9, 20), "finished"),
            "20260921": _make_html(date(2026, 9, 21), "upcoming"),
        }
    )
    ev4 = discover_upcoming_win5_netkeiba(phase="sunday_final", ref_date=date(2026, 9, 20), session=sess_hol)
    assert ev4 is not None and ev4["event_id"] == "20260921"


def test_parse_netkeiba_win5_shutuba_odds_and_past() -> None:
    win5_html = """
    <html><head><title>WIN5対象レース | 2026年12月20日 レース情報(JRA) - netkeiba</title></head>
    <body>
      <a href="/race/shutuba.html?race_id=202606050610">R1</a>
      <a href="/race/shutuba.html?race_id=202609050610">R2</a>
      <a href="/race/shutuba.html?race_id=202607040611">R3</a>
      <a href="/race/shutuba.html?race_id=202606050611">R4</a>
      <a href="/race/shutuba.html?race_id=202609050611">R5</a>
    </body></html>
    """
    ev = parse_netkeiba_win5_page(win5_html, expected_date=date(2026, 12, 20))
    assert ev is not None
    assert ev["event_id"] == "20261220"
    assert len(ev["race_ids"]) == 5

    shutuba_html = """
    <html><head><title>北総S(3勝クラス) 出馬表 | 2026年12月20日 中山10R</title></head>
    <body>
      <h1 class="RaceName">北総S</h1>
      <div class="RaceData01">14:45発走 / ダ1800m 右 / 天候:晴 / 馬場:良</div>
      <div class="RaceData02">5回 中山 6日目 サラ系3歳以上 3勝クラス 定量 2頭 本賞金:1870,750万円</div>
      <table><tbody>
        <tr class="HorseList">
          <td class="Waku1 Txt_C">1</td>
          <td class="Umaban1 Txt_C">1</td>
          <td class="HorseInfo"><span class="HorseName"><a href="https://db.netkeiba.com/horse/2020104567">ヴァナルガンド</a></span></td>
          <td class="Barei Txt_C">牡6</td>
          <td class="Txt_C">58.0</td>
          <td class="Jockey"><a href="https://db.netkeiba.com/jockey/result/recent/01161/">菊沢</a></td>
          <td class="Trainer"><a href="https://db.netkeiba.com/trainer/result/recent/01001/">美浦 稲垣</a></td>
          <td class="Weight">492(+2)</td>
        </tr>
        <tr class="HorseList"><td>1</td><td>ヴァナルガンド</td><td>37.4</td></tr>
        <tr class="HorseList"></tr>
      </tbody></table>
    </body></html>
    """
    race, entries, draw_ok = parse_netkeiba_shutuba(shutuba_html, "202606050610", "2026-12-20")
    assert draw_ok is True
    assert len(entries) == 1
    assert race["venue_name"] == "中山"
    assert race["distance"] == 1800
    assert race["surface"] == "ダート"
    assert entries[0]["horse_id"] == "2020104567"
    assert entries[0]["horse_weight"] == 492

    od_status, od_map = parse_netkeiba_odds_json(
        {"status": "middle", "data": {"odds": {"1": {"01": ["3.4", "0", "1"]}, "2": {"01": ["1.4", "1.9", "1"]}}}}
    )
    assert od_status == "middle"
    assert od_map[1]["win_odds"] == 3.4
    assert od_map[1]["place_odds_min"] == 1.4

    past_html = """
    <table><tbody><tr class="HorseList">
      <td><a href="https://db.netkeiba.com/horse/2020104567">ヴァナルガンド</a></td>
      <td class="Past">
        <div class="Data01"><span>2026.10.17 東京</span><span class="Num">1</span></div>
        <div class="Data02"><a href="#">伊勢佐木S</a></div>
        <div class="Data05">ダ2100 2:11.2 | 良 | 14頭 8番 2人 58.0 490(+2)</div>
      </td>
    </tr></tbody></table>
    """
    past_map = parse_netkeiba_shutuba_past(past_html)
    assert "2020104567" in past_map
    assert past_map["2020104567"][0]["finish_pos"] == 1


def test_run_cycle_saturday_preview_ingests_upcoming_and_updates_date(
    synthetic_win5_dataset, tmp_path: Path, monkeypatch
) -> None:
    events_df, entries_df, _ = synthetic_win5_dataset
    repo = DatabaseRepository(tmp_path / "cycle.db")

    # Seed historical finished events into SQLite
    for row in events_df.to_dict("records"):
        repo.upsert_win5_event(row)
    for rid, grp in entries_df.groupby("race_id", sort=False):
        r0 = grp.iloc[0]
        repo.upsert_race(
            {
                "race_id": str(rid),
                "race_date": str(r0["race_date"]),
                "venue_code": str(r0["venue_code"]),
                "venue_name": str(r0["venue_name"]),
                "race_no": int(r0["race_no"]),
                "race_name": str(r0["race_name"]),
                "grade": str(r0["grade"]),
                "race_class_rank": int(r0["race_class_rank"]),
                "weight_rule": str(r0["weight_rule"]),
                "surface": str(r0["surface"]),
                "distance": int(r0["distance"]),
                "track_condition": str(r0["track_condition"]),
                "prize_1st_man": float(r0["prize_1st_man"]),
                "field_size": int(r0["field_size"]),
            }
        )
        repo.upsert_entries(grp.to_dict("records"))
        repo.upsert_win5_legs(
            [
                {
                    "event_id": str(r0["event_id"]),
                    "leg_no": int(r0["leg_no"]),
                    "race_id": str(rid),
                    "winner_horse_no": int(r0["leg_winner_horse_no"]),
                }
            ]
        )

    # Stub netkeiba upcoming ingest to insert a new upcoming 2026-12-20 event into SQLite
    def fake_ingest_upcoming(repo, phase, target_date=None, fetch_past_races=True):
        new_eid = "20261220"
        new_date = "2026-12-20"
        repo.upsert_win5_event({"event_id": new_eid, "event_date": new_date, "status": "upcoming"})
        legs = []
        for leg_no in range(1, 6):
            rid = f"2026060506{9 + leg_no:02d}"
            repo.upsert_race(
                {
                    "race_id": rid,
                    "race_date": new_date,
                    "venue_code": "06",
                    "venue_name": "中山",
                    "race_no": 9 + leg_no,
                    "race_name": f"朝日杯週WIN{leg_no}",
                    "grade": "G1" if leg_no == 5 else "OP",
                    "race_class_rank": 10 if leg_no == 5 else 6,
                    "surface": "芝",
                    "distance": 1600,
                    "field_size": 8,
                }
            )
            repo.replace_race_entries(
                rid,
                [
                    {
                        "race_id": rid,
                        "horse_no": h,
                        "bracket": ((h - 1) // 2) + 1,
                        "horse_id": f"2021{h:06d}",
                        "horse_name": f"最新馬{leg_no}_{h}",
                        "jockey_name": f"騎手{h}",
                        "win_odds": round(2.2 + h * 1.8, 1),
                        "popularity": h,
                        "finish_pos": None,
                        "finish_status": "UPCOMING",
                    }
                    for h in range(1, 9)
                ],
            )
            legs.append({"event_id": new_eid, "leg_no": leg_no, "race_id": rid})
        repo.upsert_win5_legs(legs)
        return {
            "source": "netkeiba",
            "event_id": new_eid,
            "event_date": new_date,
            "phase": phase,
            "races_ingested": 5,
            "entries_ingested": 40,
            "draw_confirmed": True,
        }

    monkeypatch.setattr("jemi_win.pipeline.ingest_upcoming_win5_netkeiba", fake_ingest_upcoming)
    monkeypatch.setattr("jemi_win.pipeline.fetch_next_scheduled_win5", lambda: None)

    summary = run_scheduled_cycle(
        repo=repo,
        phase="saturday_preview",
        docs_data_dir=tmp_path / "docs_data",
        budget_yen=3200,
    )
    assert summary["ingest_summary"] is not None
    assert summary["target_event_id"] == "20261220"

    pred = json.loads((tmp_path / "docs_data" / "win5_prediction.json").read_text(encoding="utf-8"))
    assert pred["event_id"] == "20261220"
    assert pred["event_date"] == "2026-12-20"
    assert "Ver.2.1" in pred["scoring_system"]
    assert "ver21" in pred["legs"][0]["runners"][0]
    assert "ver21_filter" in pred["legs"][0]


def test_parse_netkeiba_odds_json_with_meta_extracts_official_datetime() -> None:
    from jemi_win.data.netkeiba_upcoming import parse_netkeiba_odds_json_with_meta

    status, od_map, official_dt = parse_netkeiba_odds_json_with_meta(
        {
            "status": "middle",
            "data": {
                "official_datetime": "2026-12-19 22:05:37",
                "odds": {"1": {"03": ["2.6", "0", "1"]}, "2": {"03": ["1.2", "1.5", "1"]}},
            },
        }
    )
    assert status == "middle"
    assert official_dt == "2026-12-19 22:05:37"
    assert od_map[3]["win_odds"] == 2.6
    assert od_map[3]["popularity"] == 1


def test_is_event_post_time_passed_boundary() -> None:
    from datetime import datetime
    from jemi_win.data.netkeiba_upcoming import JST, is_event_post_time_passed

    # Day before -> False
    assert is_event_post_time_passed("2026-12-20", "14:45", now_jst=datetime(2026, 12, 19, 22, 0, tzinfo=JST)) is False
    # 1 minute before WIN1 post time -> False
    assert is_event_post_time_passed("2026-12-20", "14:45", now_jst=datetime(2026, 12, 20, 14, 44, tzinfo=JST)) is False
    # Exact WIN1 post time -> True
    assert is_event_post_time_passed("2026-12-20", "14:45", now_jst=datetime(2026, 12, 20, 14, 45, tzinfo=JST)) is True
    # After WIN1 post time -> True
    assert is_event_post_time_passed("2026-12-20", "14:45", now_jst=datetime(2026, 12, 20, 16, 0, tzinfo=JST)) is True
    # Next day -> True
    assert is_event_post_time_passed("2026-12-20", "14:45", now_jst=datetime(2026, 12, 21, 9, 0, tzinfo=JST)) is True


def test_ingest_upcoming_locks_already_started_and_finished_and_preserves_odds(tmp_path: Path) -> None:
    from datetime import datetime
    from jemi_win.data.netkeiba_upcoming import JST, ingest_upcoming_win5_netkeiba

    win5_html = """
    <html><head><title>WIN5対象レース | 2026年12月20日 レース情報(JRA) - netkeiba</title></head>
    <body>
      <a href="/race/shutuba.html?race_id=202606050610">R1</a>
      <a href="/race/shutuba.html?race_id=202609050610">R2</a>
      <a href="/race/shutuba.html?race_id=202607040611">R3</a>
      <a href="/race/shutuba.html?race_id=202606050611">R4</a>
      <a href="/race/shutuba.html?race_id=202609050611">R5</a>
    </body></html>
    """

    def _shutuba(rid: str, post_hm: str) -> str:
        return f"""
        <html><head><title>テストS 出馬表</title></head>
        <body>
          <h1 class="RaceName">テストS_{rid[-2:]}</h1>
          <div class="RaceData01">{post_hm}発走 / 芝1600m 右 / 天候:晴 / 馬場:良</div>
          <div class="RaceData02">5回 中山 6日目 サラ系3歳以上 3勝クラス 定量 2頭 本賞金:1800万円</div>
          <table><tbody>
            <tr class="HorseList">
              <td class="Waku1 Txt_C">1</td><td class="Umaban1 Txt_C">1</td>
              <td class="HorseInfo"><span class="HorseName"><a href="https://db.netkeiba.com/horse/2020100001">馬A</a></span></td>
              <td class="Barei Txt_C">牡4</td><td class="Txt_C">58.0</td>
              <td class="Jockey"><a href="https://db.netkeiba.com/jockey/result/recent/01001/">騎手A</a></td>
              <td class="Trainer"><a href="https://db.netkeiba.com/trainer/result/recent/01001/">美浦 厩舎A</a></td>
              <td class="Weight">480(0)</td>
            </tr>
          </tbody></table>
        </body></html>
        """

    class _Resp:
        def __init__(self, text: str, status_code: int = 200) -> None:
            self.status_code = status_code
            self.text = text
            self.content = text.encode("utf-8")

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FakeSess:
        def __init__(self, odds_payload: dict) -> None:
            self.odds_payload = odds_payload
            self.odds_urls: list[str] = []

        def get(self, url: str, timeout: int = 15) -> _Resp:
            if "top/win5.html" in url:
                return _Resp(win5_html)
            if "api_get_jra_odds.html" in url:
                self.odds_urls.append(url)
                return _Resp(json.dumps(self.odds_payload))
            if "shutuba.html" in url:
                rid = url.split("race_id=")[-1]
                return _Resp(_shutuba(rid, "14:45"))
            return _Resp("<html></html>")

    repo = DatabaseRepository(tmp_path / "lock_test.db")

    # 1) Pre-post ingest succeeds with real odds (&action=init verified)
    sess_pre = _FakeSess(
        {
            "status": "middle",
            "data": {"official_datetime": "2026-12-20 13:30:00", "odds": {"1": {"01": ["3.5", "0", "1"]}}},
        }
    )
    res_pre = ingest_upcoming_win5_netkeiba(
        repo=repo,
        phase="sunday_final",
        target_date="2026-12-20",
        fetch_past_races=False,
        now_jst=datetime(2026, 12, 20, 13, 35, tzinfo=JST),
        session=sess_pre,
    )
    assert res_pre is not None and res_pre["skipped"] is False
    assert res_pre["first_post_time"] == "14:45"
    assert all("action=init" in u for u in sess_pre.odds_urls)
    assert repo.get_race_entry_odds("202606050610")["2020100001"]["win_odds"] == 3.5

    # 2) Pre-post transient empty odds API must preserve stored 3.5 odds (not erase them)
    sess_empty = _FakeSess({"status": "empty", "data": {}})
    res_empty = ingest_upcoming_win5_netkeiba(
        repo=repo,
        phase="sunday_final",
        target_date="2026-12-20",
        fetch_past_races=False,
        now_jst=datetime(2026, 12, 20, 13, 50, tzinfo=JST),
        session=sess_empty,
    )
    assert res_empty is not None and res_empty["skipped"] is False
    assert "cached" in res_empty["odds_statuses"]
    assert repo.get_race_entry_odds("202606050610")["2020100001"]["win_odds"] == 3.5

    # 3) Post-start (14:50 JST >= 14:45 JST) MUST lock and refuse to overwrite DB odds
    sess_post = _FakeSess(
        {
            "status": "result",
            "data": {"official_datetime": "2026-12-20 15:00:00", "odds": {"1": {"01": ["99.9", "0", "10"]}}},
        }
    )
    res_post = ingest_upcoming_win5_netkeiba(
        repo=repo,
        phase="sunday_final",
        target_date="2026-12-20",
        fetch_past_races=False,
        now_jst=datetime(2026, 12, 20, 14, 50, tzinfo=JST),
        session=sess_post,
    )
    assert res_post is not None and res_post["skipped"] is True
    assert res_post["skipped_reason"] == "already_started"
    assert repo.get_race_entry_odds("202606050610")["2020100001"]["win_odds"] == 3.5


def test_export_dashboard_bundle_locks_started_prediction_and_allows_new_event(
    synthetic_win5_dataset, tmp_path: Path, monkeypatch
) -> None:
    from datetime import datetime
    from jemi_win.data.netkeiba_upcoming import JST
    from jemi_win.pipeline import export_dashboard_bundle, is_existing_prediction_locked

    events_df, entries_df, _ = synthetic_win5_dataset
    repo = DatabaseRepository(tmp_path / "export_lock.db")

    for row in events_df.to_dict("records"):
        repo.upsert_win5_event(row)
    for rid, grp in entries_df.groupby("race_id", sort=False):
        r0 = grp.iloc[0]
        repo.upsert_race(
            {
                "race_id": str(rid),
                "race_date": str(r0["race_date"]),
                "venue_code": str(r0["venue_code"]),
                "venue_name": str(r0["venue_name"]),
                "race_no": int(r0["race_no"]),
                "race_name": str(r0["race_name"]),
                "grade": str(r0["grade"]),
                "race_class_rank": int(r0["race_class_rank"]),
                "weight_rule": str(r0["weight_rule"]),
                "surface": str(r0["surface"]),
                "distance": int(r0["distance"]),
                "track_condition": str(r0["track_condition"]),
                "prize_1st_man": float(r0["prize_1st_man"]),
                "field_size": int(r0["field_size"]),
            }
        )
        repo.upsert_entries(grp.to_dict("records"))
        repo.upsert_win5_legs(
            [
                {
                    "event_id": str(r0["event_id"]),
                    "leg_no": int(r0["leg_no"]),
                    "race_id": str(rid),
                    "post_time": "14:45",
                    "winner_horse_no": int(r0["leg_winner_horse_no"]),
                }
            ]
        )

    # Insert an upcoming event 20261220 with WIN1 post_time 14:45
    repo.upsert_win5_event({"event_id": "20261220", "event_date": "2026-12-20", "status": "upcoming"})
    legs = []
    for leg_no in range(1, 6):
        rid = f"2026060506{9 + leg_no:02d}"
        repo.upsert_race(
            {
                "race_id": rid,
                "race_date": "2026-12-20",
                "venue_code": "06",
                "venue_name": "中山",
                "race_no": 9 + leg_no,
                "race_name": f"テストWIN{leg_no}",
                "grade": "OP",
                "race_class_rank": 6,
                "surface": "芝",
                "distance": 1600,
                "field_size": 8,
            }
        )
        repo.replace_race_entries(
            rid,
            [
                {
                    "race_id": rid,
                    "horse_no": h,
                    "bracket": ((h - 1) // 2) + 1,
                    "horse_id": f"2021{h:06d}",
                    "horse_name": f"馬{leg_no}_{h}",
                    "jockey_name": f"騎手{h}",
                    "win_odds": round(2.0 + h * 1.5, 1),
                    "popularity": h,
                    "finish_pos": None,
                    "finish_status": "UPCOMING",
                }
                for h in range(1, 9)
            ],
        )
        legs.append({"event_id": "20261220", "leg_no": leg_no, "race_id": rid, "post_time": "14:45"})
    repo.upsert_win5_legs(legs)

    monkeypatch.setattr("jemi_win.pipeline.fetch_next_scheduled_win5", lambda: None)

    out_dir = tmp_path / "docs_data"
    # Pre-post export at 13:40 JST -> succeeds and writes first_leg_post_time
    export_dashboard_bundle(
        repo=repo,
        docs_data_dir=out_dir,
        phase="sunday_final",
        event_id="20261220",
        reports_dir=tmp_path / "reports",
        now_jst=datetime(2026, 12, 20, 13, 40, tzinfo=JST),
    )
    pred_path = out_dir / "win5_prediction.json"
    before_text = pred_path.read_text(encoding="utf-8")
    before_json = json.loads(before_text)
    assert before_json["first_leg_post_time"] == "14:45"
    assert before_json["legs"][0]["post_time"] == "14:45"

    # Mutate DB odds drastically, then run export AFTER WIN1 post time (15:00 JST)
    repo.update_entry_odds("202606050610", [{"horse_no": 1, "win_odds": 88.8, "place_odds_min": None, "place_odds_max": None}])
    export_dashboard_bundle(
        repo=repo,
        docs_data_dir=out_dir,
        phase="sunday_final",
        event_id="20261220",
        reports_dir=tmp_path / "reports",
        now_jst=datetime(2026, 12, 20, 15, 0, tzinfo=JST),
    )
    # File MUST be byte-for-byte preserved (no post-start overwrite!)
    assert pred_path.read_text(encoding="utf-8") == before_text

    # Transitioning to a brand-new event_id MUST NOT be blocked by the previous day's lock
    locked_new, _ = is_existing_prediction_locked(
        before_json,
        target_event_id="20261227",
        phase="friday_initial",
        now_jst=datetime(2026, 12, 25, 18, 0, tzinfo=JST),
    )
    assert locked_new is False


def test_web_cache_busting_and_workflow_pages_sync() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    app_tsx = (repo_root / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "cache: 'no-store'" in app_tsx
    assert "t=${cacheBustToken}" in app_tsx

    web_html = (repo_root / "web" / "index.html").read_text(encoding="utf-8")
    assert "no-cache, no-store, must-revalidate" in web_html

    workflow_yml = (repo_root / ".github" / "workflows" / "win5_pipeline.yml").read_text(encoding="utf-8")
    # Pre-day post-draw / afternoon / evening / night schedules
    assert "35 2 * * *" in workflow_yml
    assert "10 6 * * *" in workflow_yml
    assert "40 8 * * *" in workflow_yml
    assert "45 11 * * *" in workflow_yml
    # Race-day morning schedules
    assert "45 22 * * *" in workflow_yml
    assert "15 0 * * *" in workflow_yml
    # Race-day pre-post & midday schedules
    assert "40 1 * * *" in workflow_yml
    assert "5 3 * * *" in workflow_yml
    assert "15 4 * * *" in workflow_yml
    assert "35 4 * * *" in workflow_yml
    # Post-race result schedule & strict shutuba/result gate
    assert "20 12 * * *" in workflow_yml
    assert "win5_gate" in workflow_yml
    assert r"result\.html" in workflow_yml
    assert r"shutuba\.html" in workflow_yml
    assert "pages/builds" in workflow_yml
    assert "buy_sokupat_jemi_win.py" in workflow_yml


def test_default_target_years_rollover_to_2027_and_run_cycle(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime
    from jemi_win.config import JST, get_default_target_years

    assert get_default_target_years(datetime(2026, 12, 31, 23, 59, tzinfo=JST)) == [2025, 2026]
    assert get_default_target_years(datetime(2027, 1, 1, 0, 0, tzinfo=JST)) == [2025, 2026, 2027]
    assert get_default_target_years(datetime(2027, 1, 10, 21, 30, tzinfo=JST)) == [2025, 2026, 2027]

    captured: dict[str, list[int]] = {}

    def fake_ingest_years(repo, years, fetch_horse_history=True, max_workers=6, delay_sec=0.05):
        captured["years"] = list(years)
        return {"newly_ingested_events": 0}

    monkeypatch.setattr("jemi_win.pipeline.ingest_win5_years", fake_ingest_years)
    monkeypatch.setattr("jemi_win.pipeline.export_dashboard_bundle", lambda **kwargs: {})

    repo = DatabaseRepository(tmp_path / "rollover.db")
    summary = run_scheduled_cycle(
        repo=repo,
        phase="sunday_result",
        docs_data_dir=tmp_path / "docs_data",
        now_jst=datetime(2027, 1, 10, 21, 30, tzinfo=JST),
    )
    assert captured["years"] == [2025, 2026, 2027]
    assert summary["target_years"] == [2025, 2026, 2027]


def test_export_blocks_backward_rollback_and_missing_upcoming_fallback(
    synthetic_win5_dataset, tmp_path: Path, monkeypatch
) -> None:
    from datetime import datetime
    from jemi_win.data.netkeiba_upcoming import JST
    from jemi_win.pipeline import export_dashboard_bundle, is_existing_prediction_locked

    existing_20261220 = {
        "event_id": "20261220",
        "event_date": "2026-12-20",
        "event_status": "upcoming",
        "first_leg_post_time": "14:45",
        "legs": [],
    }
    locked, reason = is_existing_prediction_locked(
        existing_20261220,
        target_event_id="20261213",
        target_event_date="2026-12-13",
        phase="sunday_final",
        now_jst=datetime(2026, 12, 20, 19, 23, tzinfo=JST),
    )
    assert locked is True
    assert reason == "older_target_rejected"

    # Also works when target_event_date is omitted (compares 8-digit YYYYMMDD IDs)
    locked_id_only, reason_id_only = is_existing_prediction_locked(
        existing_20261220,
        target_event_id="20261213",
        phase="sunday_final",
        now_jst=datetime(2026, 12, 20, 19, 23, tzinfo=JST),
    )
    assert locked_id_only is True
    assert reason_id_only == "older_target_rejected"

    # Same-event sunday_result phase is NOT blocked
    locked_res, _ = is_existing_prediction_locked(
        existing_20261220,
        target_event_id="20261220",
        target_event_date="2026-12-20",
        phase="sunday_result",
        now_jst=datetime(2026, 12, 20, 21, 30, tzinfo=JST),
    )
    assert locked_res is False

    # Seed DB with historical events and write an existing 2026-12-20 win5_prediction.json
    events_df, entries_df, _ = synthetic_win5_dataset
    repo = DatabaseRepository(tmp_path / "rollback.db")
    for row in events_df.to_dict("records"):
        repo.upsert_win5_event(row)
    for rid, grp in entries_df.groupby("race_id", sort=False):
        r0 = grp.iloc[0]
        repo.upsert_race(
            {
                "race_id": str(rid),
                "race_date": str(r0["race_date"]),
                "venue_code": str(r0["venue_code"]),
                "venue_name": str(r0["venue_name"]),
                "race_no": int(r0["race_no"]),
                "race_name": str(r0["race_name"]),
                "grade": str(r0["grade"]),
                "race_class_rank": int(r0["race_class_rank"]),
                "weight_rule": str(r0["weight_rule"]),
                "surface": str(r0["surface"]),
                "distance": int(r0["distance"]),
                "track_condition": str(r0["track_condition"]),
                "prize_1st_man": float(r0["prize_1st_man"]),
                "field_size": int(r0["field_size"]),
            }
        )
        repo.upsert_entries(grp.to_dict("records"))
        repo.upsert_win5_legs(
            [
                {
                    "event_id": str(r0["event_id"]),
                    "leg_no": int(r0["leg_no"]),
                    "race_id": str(rid),
                    "winner_horse_no": int(r0["leg_winner_horse_no"]),
                }
            ]
        )

    out_dir = tmp_path / "docs_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "win5_prediction.json"
    sentinel_text = json.dumps(existing_20261220, ensure_ascii=False, indent=2)
    pred_path.write_text(sentinel_text, encoding="utf-8")

    # Simulate delayed sunday_final cron where netkeiba discovery returns None
    monkeypatch.setattr("jemi_win.pipeline.ingest_upcoming_win5_netkeiba", lambda **kwargs: None)
    monkeypatch.setattr("jemi_win.pipeline.fetch_next_scheduled_win5", lambda: None)

    reports_dir = tmp_path / "reports"
    # Pre-create empty dummy backtest report so export_dashboard_bundle doesn't retrain unnecessarily
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "walk_forward_report.json").write_text(json.dumps({"events": []}), encoding="utf-8")

    run_scheduled_cycle(
        repo=repo,
        phase="sunday_final",
        docs_data_dir=out_dir,
        now_jst=datetime(2026, 12, 20, 19, 23, tzinfo=JST),
    )
    # Existing 2026-12-20 JSON must be preserved byte-for-byte
    assert pred_path.read_text(encoding="utf-8") == sentinel_text

    # Direct export_dashboard_bundle targeting an older event must also keep 2026-12-20
    oldest_eid = str(events_df["event_id"].iloc[0])
    export_dashboard_bundle(
        repo=repo,
        docs_data_dir=out_dir,
        phase="sunday_final",
        event_id=oldest_eid,
        reports_dir=reports_dir,
        now_jst=datetime(2026, 12, 20, 19, 23, tzinfo=JST),
    )
    assert pred_path.read_text(encoding="utf-8") == sentinel_text


def test_upcoming_event_transitions_to_finished_and_syncs_live_records(
    tmp_path: Path, monkeypatch
) -> None:
    from jemi_win.data.ingest import ingest_win5_years
    from jemi_win.live_records import fetch_all_live_records, sync_live_records_from_backtest

    repo = DatabaseRepository(tmp_path / "transition.db")
    repo.upsert_win5_event({"event_id": "20261220", "event_date": "2026-12-20", "status": "upcoming"})
    repo.upsert_win5_event({"event_id": "20261213", "event_date": "2026-12-13", "status": "finished"})

    assert "20261213" in repo.get_finished_event_ids()
    assert "20261220" not in repo.get_finished_event_ids()
    assert "20261220" in repo.get_existing_event_ids()

    fetched_events: list[str] = []

    def fake_collect(client, target_years):
        return [
            {"event_id": "20261213", "event_date": "2026-12-13", "event_cname": "old"},
            {"event_id": "20261220", "event_date": "2026-12-20", "event_cname": "new"},
        ]

    def fake_fetch_single(client, stub):
        fetched_events.append(stub["event_id"])
        return {
            "event": {
                "event_id": "20261220",
                "event_date": "2026-12-20",
                "status": "finished",
                "payout_yen": 6201500,
                "hit_tickets": 82,
                "hit_combination": "1-15-8-16-13",
            },
            "legs": [],
            "races": [],
        }

    monkeypatch.setattr("jemi_win.data.ingest.collect_win5_event_stubs", fake_collect)
    monkeypatch.setattr("jemi_win.data.ingest._fetch_single_win5_event", fake_fetch_single)

    res = ingest_win5_years(repo=repo, years=[2026], fetch_horse_history=False)
    assert fetched_events == ["20261220"]
    assert res["newly_ingested_events"] == 1
    assert repo.get_event_status("20261220") == "finished"
    assert "20261220" in repo.get_finished_event_ids()

    # Non-destructive live record sync: preserves manual dry_run=0 record, appends 2026-12-19 & 2026-12-20
    repo.upsert_live_record(
        {
            "record_id": "20261213:balance",
            "event_id": "20261213",
            "event_date": "2026-12-13",
            "strategy": "balance",
            "formation_shape": "1×2×4×2×2",
            "num_tickets": 32,
            "cost_yen": 3200,
            "legs_hit": 5,
            "is_win5_hit": 1,
            "payout_yen": 500000,
            "dry_run": 0,
            "notes": "手動実戦記録",
        }
    )
    fake_bt = {
        "events": [
            {
                "event_id": "20261213",
                "event_date": "2026-12-13",
                "hit_combination": "13-10-8-10-1",
                "strategies": {
                    "balance": {"shape": "1×4×2×2×2", "num_tickets": 32, "cost_yen": 3200, "legs_hit": 3, "is_win5_hit": 0, "realized_payout_yen": 0}
                },
            },
            {
                "event_id": "20261219",
                "event_date": "2026-12-19",
                "hit_combination": "1-7-2-5-12",
                "strategies": {
                    "balance": {"shape": "2×2×2×2×2", "num_tickets": 32, "cost_yen": 3200, "legs_hit": 3, "is_win5_hit": 0, "realized_payout_yen": 0}
                },
            },
            {
                "event_id": "20261220",
                "event_date": "2026-12-20",
                "hit_combination": "1-15-8-16-13",
                "strategies": {
                    "balance": {"shape": "1×1×2×4×4", "num_tickets": 32, "cost_yen": 3200, "legs_hit": 2, "is_win5_hit": 0, "realized_payout_yen": 0}
                },
            },
        ]
    }
    added = sync_live_records_from_backtest(repo, fake_bt, strategy="balance")
    assert added == 2
    recs = {r["record_id"]: r for r in fetch_all_live_records(repo)}
    assert set(recs.keys()) == {"20261213:balance", "20261219:balance", "20261220:balance"}
    # Manual live record must be untouched
    assert recs["20261213:balance"]["dry_run"] == 0
    assert recs["20261213:balance"]["payout_yen"] == 500000
    assert recs["20261213:balance"]["notes"] == "手動実戦記録"


def test_evaluate_win5_schedule_gate_boundaries() -> None:
    from datetime import date, datetime
    from jemi_win.data.netkeiba_upcoming import JST, evaluate_win5_schedule_gate

    def make_prober(upcoming: set[date], finished: set[date]):
        def _probe(d: date) -> dict:
            return {
                "has_upcoming": d in upcoming,
                "has_finished": d in finished,
                "shutuba_count": 5 if d in upcoming else 0,
                "result_count": 5 if d in finished else 0,
            }

        return _probe

    sat = date(2026, 12, 26)
    sun = date(2026, 12, 27)
    mon_holiday = date(2027, 1, 11)

    # 1) Pre-day (friday_initial / saturday_preview) passes when tomorrow is WIN5 (Sat/Sun/Mon-holiday)
    g1 = evaluate_win5_schedule_gate(
        "friday_initial",
        now_jst=datetime(2026, 12, 25, 11, 35, tzinfo=JST),
        probe_fn=make_prober({sat, sun}, set()),
    )
    assert g1["should_run"] is True and g1["target_date"] == "2026-12-26" and g1["reason"] == "tomorrow_win5_upcoming"

    g2 = evaluate_win5_schedule_gate(
        "friday_initial",
        now_jst=datetime(2026, 12, 25, 15, 10, tzinfo=JST),
        probe_fn=make_prober({sat}, set()),
    )
    assert g2["should_run"] is True and g2["target_date"] == "2026-12-26"

    g3 = evaluate_win5_schedule_gate(
        "saturday_preview",
        now_jst=datetime(2027, 1, 10, 20, 45, tzinfo=JST),
        probe_fn=make_prober({mon_holiday}, set()),
    )
    assert g3["should_run"] is True and g3["target_date"] == "2027-01-11" and g3["reason"] == "tomorrow_win5_upcoming"

    # 2) Non-WIN5 day skips cleanly for pre-day and morning phases
    g_skip_pre = evaluate_win5_schedule_gate(
        "friday_initial",
        now_jst=datetime(2026, 12, 23, 11, 35, tzinfo=JST),
        probe_fn=make_prober(set(), set()),
    )
    assert g_skip_pre["should_run"] is False and g_skip_pre["reason"] == "no_win5_card"

    g_skip_am = evaluate_win5_schedule_gate(
        "sunday_final",
        now_jst=datetime(2026, 12, 23, 7, 45, tzinfo=JST),
        probe_fn=make_prober(set(), set()),
    )
    assert g_skip_am["should_run"] is False and g_skip_am["reason"] == "no_win5_card"

    # 3) Pre-day cron delayed past midnight JST into race day morning (< 15:00) still runs via today_win5_upcoming
    g_delayed_pre = evaluate_win5_schedule_gate(
        "saturday_preview",
        now_jst=datetime(2026, 12, 27, 3, 20, tzinfo=JST),
        probe_fn=make_prober({sun}, set()),
    )
    assert g_delayed_pre["should_run"] is True and g_delayed_pre["target_date"] == "2026-12-27" and g_delayed_pre["reason"] == "today_win5_upcoming"

    # 4) Race-day morning (07:45 / 09:15 JST) runs ONLY when today is an upcoming WIN5 day
    g_am_ok = evaluate_win5_schedule_gate(
        "sunday_final",
        now_jst=datetime(2026, 12, 26, 7, 45, tzinfo=JST),
        probe_fn=make_prober({sat}, set()),
    )
    assert g_am_ok["should_run"] is True and g_am_ok["target_date"] == "2026-12-26"

    g_am_tmr_only = evaluate_win5_schedule_gate(
        "sunday_final",
        now_jst=datetime(2026, 12, 25, 9, 15, tzinfo=JST),
        probe_fn=make_prober({sat}, set()),
    )
    assert g_am_tmr_only["should_run"] is False and g_am_tmr_only["reason"] == "no_win5_card"

    # 5) Reproduce 063cae6 incident: sunday_result delayed to 03:55 JST on 12/26 (12/25 had NO WIN5) -> SKIP
    g_res_delayed_skip = evaluate_win5_schedule_gate(
        "sunday_result",
        now_jst=datetime(2026, 12, 26, 3, 55, tzinfo=JST),
        probe_fn=make_prober({sat, sun}, set()),
    )
    assert g_res_delayed_skip["should_run"] is False and g_res_delayed_skip["reason"] == "no_finished_win5_card"

    # 6) sunday_result delayed past midnight after a REAL WIN5 day (12/26 finished) -> RUN for 12/26
    g_res_delayed_ok = evaluate_win5_schedule_gate(
        "sunday_result",
        now_jst=datetime(2026, 12, 27, 1, 10, tzinfo=JST),
        probe_fn=make_prober({sun}, {sat}),
    )
    assert g_res_delayed_ok["should_run"] is True and g_res_delayed_ok["target_date"] == "2026-12-26" and g_res_delayed_ok["reason"] == "yesterday_win5_finished"

    # 7) sunday_result during daytime (06:00..15:59 JST) always skips
    g_res_day = evaluate_win5_schedule_gate(
        "sunday_result",
        now_jst=datetime(2026, 12, 26, 10, 0, tzinfo=JST),
        probe_fn=make_prober({sat}, {sat}),
    )
    assert g_res_day["should_run"] is False and g_res_day["reason"] == "before_result_window"

    # 8) sunday_result at 21:20 JST skips if still upcoming, passes once finished
    g_res_not_done = evaluate_win5_schedule_gate(
        "sunday_result",
        now_jst=datetime(2026, 12, 26, 21, 20, tzinfo=JST),
        probe_fn=make_prober({sat}, set()),
    )
    assert g_res_not_done["should_run"] is False and g_res_not_done["reason"] == "no_finished_win5_card"

    g_res_done = evaluate_win5_schedule_gate(
        "sunday_result",
        now_jst=datetime(2026, 12, 26, 21, 20, tzinfo=JST),
        probe_fn=make_prober(set(), {sat}),
    )
    assert g_res_done["should_run"] is True and g_res_done["target_date"] == "2026-12-26" and g_res_done["reason"] == "today_win5_finished"


def test_sunday_result_blocks_backward_rollback() -> None:
    from datetime import datetime
    from jemi_win.data.netkeiba_upcoming import JST
    from jemi_win.pipeline import is_existing_prediction_locked

    existing_upcoming = {
        "event_id": "20261226",
        "event_date": "2026-12-26",
        "event_status": "upcoming",
        "official_result": None,
        "prediction_locked": False,
        "first_leg_post_time": "14:20",
    }
    # Older finished event (2026-12-20) MUST NOT overwrite published upcoming 2026-12-26 even in sunday_result
    locked_old, reason_old = is_existing_prediction_locked(
        existing_upcoming,
        target_event_id="20261220",
        phase="sunday_result",
        now_jst=datetime(2026, 12, 26, 3, 56, tzinfo=JST),
        target_event_date="2026-12-20",
    )
    assert locked_old is True and reason_old == "older_target_rejected"

    # Same-date finalization in sunday_result MUST still be allowed
    locked_same, _ = is_existing_prediction_locked(
        existing_upcoming,
        target_event_id="20261226",
        phase="sunday_result",
        now_jst=datetime(2026, 12, 26, 21, 20, tzinfo=JST),
        target_event_date="2026-12-26",
    )
    assert locked_same is False


