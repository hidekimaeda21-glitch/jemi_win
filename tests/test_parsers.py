"""Tests for JRA official HTML parsers (WIN5 list, detail, race result, odds, horse career)."""

from __future__ import annotations

from jemi_win.data.parsers import (
    extract_event_id_from_cname,
    extract_race_id_from_cname,
    infer_grade_and_rank,
    parse_horse_profile,
    parse_race_odds,
    parse_time_to_seconds,
    parse_win5_detail,
    parse_win5_year_list,
)


def test_cname_extractors_and_time_parser() -> None:
    assert extract_race_id_from_cname("pw01sde1006202605041020261213/9F") == "202606050410"
    assert extract_event_id_from_cname("pw17hde01202612131/30") == ("20261213", "2026-12-13")
    assert parse_time_to_seconds("1:51.1") == 111.1
    assert parse_time_to_seconds("58.4") == 58.4
    assert infer_grade_and_rank("有馬記念", "オープン", "GI") == ("G1", 10)
    assert infer_grade_and_rank("師走ステークス", "オープン", "リステッド") == ("L", 7)
    assert infer_grade_and_rank("知立S", "3勝クラス", None) == ("3勝クラス", 5)


def test_parse_win5_year_list_and_detail_carryover() -> None:
    list_html = """
    <div id="win5_result_list">
      <div class="h3"><div class="main">2026年 WIN5 結果一覧</div>
        <div class="nav"><a href="#" onclick="return doAction('/JRADB/access5.html', 'pw17hli002025/97');">前年</a></div>
      </div>
      <table><tbody>
        <tr><th class="date"><a href="#" onclick="return doAction('/JRADB/access5.html', 'pw17hde01202609201/81');">9月20日</a></th></tr>
      </tbody></table>
    </div>
    """
    parsed = parse_win5_year_list(list_html)
    assert parsed["year"] == 2026
    assert parsed["prev_year_cname"] == "pw17hli002025/97"
    assert len(parsed["events"]) == 1
    assert parsed["events"][0]["event_id"] == "20260920"

    detail_html = """
    <div class="contents_header"><h2>2026年9月20日（日曜）</h2></div>
    <div class="win5_data_unit carry"><div class="main">267,163,960<span>円</span></div></div>
    <div class="win5_data_unit child"><div class="cap"><h3>発売票数</h3></div><div class="main">23,352,972<span>票</span></div></div>
    <div class="win5_data_unit child"><div class="cap"><h3>発売金額</h3></div><div class="main">2,335,297,200<span>円</span></div></div>
    <div class="win5_data_unit hit_mark"><div class="main">8-12-10-4-8</div></div>
    <div class="win5_data_unit harai"><div class="main">135,848,000<span>円</span></div></div>
    <div class="win5_data_unit hit_num"><div class="main">14<span>票</span></div></div>
    <div class="win5_data_unit next_carry"><div class="main">0<span>円</span></div></div>
    <div class="result_detail"><table><tbody>
      <tr class="time"><th>発走時刻</th><td>14時50分</td><td>15時00分</td><td>15時10分</td><td>15時25分</td><td>15時45分</td></tr>
      <tr class="race"><th>レース</th>
        <td><a href="/JRADB/accessS.html?CNAME=pw01sde1006202604051020260920/11">R1</a></td>
        <td><a href="/JRADB/accessS.html?CNAME=pw01sde1009202604051020260920/22">R2</a></td>
        <td><a href="/JRADB/accessS.html?CNAME=pw01sde1007202604051120260920/33">R3</a></td>
        <td><a href="/JRADB/accessS.html?CNAME=pw01sde1006202604051120260920/44">R4</a></td>
        <td><a href="/JRADB/accessS.html?CNAME=pw01sde1009202604051120260920/55">R5</a></td>
      </tr>
      <tr class="horse"><th>1着馬</th>
        <td><div class="inner"><div class="num">8</div><div class="name">馬A</div></div></td>
        <td><div class="inner"><div class="num">12</div><div class="name">馬B</div></div></td>
        <td><div class="inner"><div class="num">10</div><div class="name">馬C</div></div></td>
        <td><div class="inner"><div class="num">4</div><div class="name">馬D1</div></div><div class="inner"><div class="num">5</div><div class="name">馬D2</div></div></td>
        <td><div class="inner"><div class="num">8</div><div class="name">馬E</div></div></td>
      </tr>
      <tr class="pop"><th>単勝人気</th><td>2番人気</td><td>1番人気</td><td>5番人気</td><td>3番人気</td><td>4番人気</td></tr>
      <tr class="rest"><th>残り票数</th><td>4,000,000票</td><td>900,000票</td><td>100,000票</td><td>5,000票</td><td>14票</td></tr>
    </tbody></table></div>
    """
    ev, legs = parse_win5_detail(detail_html, event_cname="pw17hde01202609201/81")
    assert ev["carry_over_in_yen"] == 267_163_960
    assert ev["payout_yen"] == 135_848_000
    assert ev["hit_tickets"] == 14
    assert len(legs) == 5
    assert legs[3]["winner_horse_nos"] == "4,5"


def test_parse_odds_and_horse_profile() -> None:
    odds_html = """
    <table class="basic tanpuku"><tbody>
      <tr><td class="num">1</td><td class="odds_tan"><strong>6.1</strong></td>
          <td class="odds_fuku"><span class="min">1.7</span>-<span class="max">2.7</span></td></tr>
      <tr><td class="num">2</td><td class="odds_tan">---</td><td class="odds_fuku">---</td></tr>
    </tbody></table>
    """
    rows = parse_race_odds(odds_html)
    assert len(rows) == 2
    assert rows[0]["win_odds"] == 6.1
    assert rows[0]["place_odds_min"] == 1.7
    assert rows[1]["win_odds"] is None

    horse_html = """
    <div id="horse_detail">
      <div class="profile"><dl><dt>父</dt><dd>ルヴァンスレーヴ</dd></dl><dl><dt>母</dt><dd><a>ハルマッタン</a></dd></dl></div>
      <div id="race_unit"><table><tbody>
        <tr><td>2026年12月13日</td><td>中山</td><td>師走S</td><td>ダ1800</td><td>稍重</td>
            <td>16</td><td>2</td><td>1</td><td>横山 和生</td><td>56.0</td><td>486</td><td>1:51.1</td><td>105</td><td>(ヘニー)</td></tr>
      </tbody></table></div>
    </div>
    """
    prof = parse_horse_profile(horse_html)
    assert prof["sire_name"] == "ルヴァンスレーヴ"
    assert prof["dam_name"] == "ハルマッタン"
    assert len(prof["past_races"]) == 1
    assert prof["past_races"][0]["surface"] == "ダート"
    assert prof["past_races"][0]["distance"] == 1800
    assert prof["past_races"][0]["finish_pos"] == 1
    assert prof["past_races"][0]["rating"] == 105
