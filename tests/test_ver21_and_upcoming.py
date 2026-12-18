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


def test_candidate_dates_saturday_preview_targets_next_day() -> None:
    # 2026-12-19 execution in saturday_preview MUST probe 2026-12-20 first
    cands = candidate_dates_for_phase("saturday_preview", ref_date=date(2026, 12, 19))
    assert cands[0] == date(2026, 12, 20)
    # 2026-12-20 execution in sunday_final probes 2026-12-20 first
    cands_sun = candidate_dates_for_phase("sunday_final", ref_date=date(2026, 12, 20))
    assert cands_sun[0] == date(2026, 12, 20)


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
      </tbody></table>
    </body></html>
    """
    race, entries, draw_ok = parse_netkeiba_shutuba(shutuba_html, "202606050610", "2026-12-20")
    assert draw_ok is True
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
