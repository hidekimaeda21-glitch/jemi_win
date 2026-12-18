"""HTML parsers for official JRA WIN5 lists, race results, odds, and horse histories."""

from __future__ import annotations

import re
from typing import Any

from bs4 import BeautifulSoup

from jemi_win.config import RACE_CLASS_RANK_MAP, VENUE_NAME_TO_CODE


def _parse_int(text: str | None) -> int | None:
    if not text:
        return None
    cleaned = re.sub(r"[^\d\-]", "", text)
    if not cleaned or cleaned == "-":
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def _parse_float(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else None


def parse_time_to_seconds(text: str | None) -> float | None:
    """Convert JRA time string like '1:51.1' or '58.4' to float seconds."""
    if not text:
        return None
    t = text.strip()
    m = re.match(r"^(\d+):(\d+(?:\.\d+)?)$", t)
    if m:
        return int(m.group(1)) * 60.0 + float(m.group(2))
    m2 = re.match(r"^(\d+(?:\.\d+)?)$", t)
    if m2:
        return float(m2.group(1))
    return None


def parse_jp_date(text: str | None) -> str | None:
    """Convert '2026年12月13日' to '2026-12-13'."""
    if not text:
        return None
    m = re.search(r"(\d{4})年\s*(\d{1,2})月\s*(\d{1,2})日", text)
    if not m:
        return None
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def extract_race_id_from_cname(race_cname: str) -> str | None:
    """Extract canonical 12-digit race_id (YYYYVVKKDDRR) from JRA race CNAME.

    Example: pw01sde1006202605041020261213/9F -> 202606050410
    """
    m = re.search(r"pw01sde\d{2}(\d{2})(\d{4})(\d{2})(\d{2})(\d{2})(\d{8})", race_cname)
    if not m:
        return None
    venue_code, year, kai, day, race_no, _ymd = m.groups()
    return f"{year}{venue_code}{kai}{day}{race_no}"


def extract_event_id_from_cname(event_cname: str) -> tuple[str, str] | None:
    """Extract (event_id, event_date) from JRA WIN5 detail CNAME.

    Example: pw17hde01202612131/30 -> ('20261213', '2026-12-13')
    """
    m = re.search(r"pw17hde\d{2}(\d{4})(\d{2})(\d{2})(\d)/", event_cname)
    if not m:
        return None
    yyyy, mm, dd, seq = m.groups()
    event_date = f"{yyyy}-{mm}-{dd}"
    event_id = f"{yyyy}{mm}{dd}" if seq == "1" else f"{yyyy}{mm}{dd}_{seq}"
    return event_id, event_date


def extract_horse_id_from_href(href: str | None) -> tuple[str | None, str | None]:
    """Return (horse_id, horse_cname) from JRA accessU link."""
    if not href:
        return None, None
    m_cn = re.search(r"CNAME=([^&\"']+)", href)
    cname = m_cn.group(1) if m_cn else None
    if cname:
        m_id = re.search(r"pw01dud\d{2}(\d{10})/", cname)
        if m_id:
            return m_id.group(1), cname
    return None, cname


def infer_grade_and_rank(
    race_name: str,
    class_text: str | None,
    grade_alt: str | None,
) -> tuple[str, int]:
    """Normalize JRA grade/class text into canonical (grade_label, numeric_rank)."""
    combined = f"{grade_alt or ''} {class_text or ''} {race_name or ''}"
    for key, label, rank in [
        ("GI", "G1", 10),
        ("G1", "G1", 10),
        ("GII", "G2", 9),
        ("G2", "G2", 9),
        ("GIII", "G3", 8),
        ("G3", "G3", 8),
        ("リステッド", "L", 7),
        ("オープン", "OP", 6),
        ("3勝クラス", "3勝クラス", 5),
        ("1600万下", "3勝クラス", 5),
        ("2勝クラス", "2勝クラス", 4),
        ("1000万下", "2勝クラス", 4),
        ("1勝クラス", "1勝クラス", 3),
        ("500万下", "1勝クラス", 3),
        ("未勝利", "未勝利", 2),
        ("新馬", "新馬", 1),
    ]:
        # Careful: 'GIII' contains 'GII' and 'GI', so check longest first
        if key in ("GI", "GII"):
            if re.search(rf"(?<![A-Z]){key}(?![I])", combined):
                return label, rank
        elif key in combined:
            return label, rank
    if class_text and class_text.strip() in RACE_CLASS_RANK_MAP:
        lbl = class_text.strip()
        return lbl, RACE_CLASS_RANK_MAP[lbl]
    return (class_text.strip() if class_text else "OP"), 6


def parse_win5_year_list(html: str) -> dict[str, Any]:
    """Parse JRA WIN5 yearly list page (`access5.html`).

    Returns:
        {
            "year": 2026,
            "prev_year_cname": "pw17hli002025/97" | None,
            "events": [{"event_id": ..., "event_date": ..., "event_cname": ...}, ...]
        }
    """
    soup = BeautifulSoup(html, "lxml")
    title_el = soup.select_one("#win5_result_list .h3 .main")
    year_match = re.search(r"(\d{4})年", title_el.get_text() if title_el else "")
    year = int(year_match.group(1)) if year_match else None

    prev_year_cname = None
    for a in soup.select("#win5_result_list .nav a"):
        if "前年" in a.get_text():
            onclick = a.get("onclick") or ""
            m = re.search(r"'(pw17hli[^']+)'", onclick)
            if m:
                prev_year_cname = m.group(1)

    events: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tr in soup.select("#win5_result_list table tbody tr"):
        a = tr.select_one("th.date a")
        if not a:
            continue
        onclick = a.get("onclick") or ""
        m = re.search(r"'(pw17hde[^']+)'", onclick)
        if not m:
            continue
        cname = m.group(1)
        extracted = extract_event_id_from_cname(cname)
        if not extracted:
            continue
        event_id, event_date = extracted
        if event_id in seen:
            continue
        seen.add(event_id)
        events.append(
            {
                "event_id": event_id,
                "event_date": event_date,
                "event_cname": cname,
            }
        )

    return {"year": year, "prev_year_cname": prev_year_cname, "events": events}


def parse_win5_detail(html: str, event_cname: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse a single WIN5 event detail page (`access5.html` with `pw17hde...`).

    Returns `(event_dict, legs_list)`.
    """
    soup = BeautifulSoup(html, "lxml")
    header_h2 = soup.select_one(".contents_header h2")
    event_date = parse_jp_date(header_h2.get_text() if header_h2 else "")
    event_id = None
    if event_cname:
        ext = extract_event_id_from_cname(event_cname)
        if ext:
            event_id, cn_date = ext
            event_date = event_date or cn_date
    if not event_id and event_date:
        event_id = event_date.replace("-", "")

    carry_in = _parse_int(
        (soup.select_one(".win5_data_unit.carry .main") or soup).get_text()
        if soup.select_one(".win5_data_unit.carry .main")
        else None
    ) or 0
    carry_out = _parse_int(
        soup.select_one(".win5_data_unit.next_carry .main").get_text()
        if soup.select_one(".win5_data_unit.next_carry .main")
        else None
    ) or 0

    total_tickets = None
    total_sales = None
    for child in soup.select(".win5_data_unit.child"):
        cap = (child.select_one(".cap") or child).get_text()
        val_el = child.select_one(".main")
        if not val_el:
            continue
        if "発売票数" in cap:
            total_tickets = _parse_int(val_el.get_text())
        elif "発売金額" in cap:
            total_sales = _parse_int(val_el.get_text())

    hit_comb_el = soup.select_one(".win5_data_unit.hit_mark .main")
    hit_combination = hit_comb_el.get_text(strip=True) if hit_comb_el else None

    harai_el = soup.select_one(".win5_data_unit.harai .main")
    payout_yen = _parse_int(harai_el.get_text()) if harai_el else 0
    if payout_yen is None:
        payout_yen = 0

    hit_num_el = soup.select_one(".win5_data_unit.hit_num .main")
    hit_tickets = _parse_int(hit_num_el.get_text()) if hit_num_el else 0
    if hit_tickets is None:
        hit_tickets = 0

    event = {
        "event_id": event_id,
        "event_date": event_date,
        "event_cname": event_cname,
        "carry_over_in_yen": carry_in,
        "carry_over_out_yen": carry_out,
        "total_tickets": total_tickets,
        "total_sales_yen": total_sales,
        "payout_yen": payout_yen,
        "hit_tickets": hit_tickets,
        "hit_combination": hit_combination,
        "status": "finished",
    }

    # Parse 5 legs from `.result_detail table`
    tbl = soup.select_one(".result_detail table")
    legs: list[dict[str, Any]] = []
    if tbl:
        time_tds = tbl.select("tr.time td")
        race_tds = tbl.select("tr.race td")
        horse_tds = tbl.select("tr.horse td")
        pop_tds = tbl.select("tr.pop td")
        rest_tds = tbl.select("tr.rest td")

        # Fallback if horse row doesn't have class "horse"
        if not horse_tds:
            for tr in tbl.select("tbody tr"):
                th = tr.select_one("th")
                if th and "1着" in th.get_text():
                    horse_tds = tr.select("td")
                    break

        for idx in range(min(5, len(race_tds))):
            leg_no = idx + 1
            r_td = race_tds[idx]
            a = r_td.select_one("a[href*='accessS.html']")
            race_cname = None
            race_id = None
            if a and a.get("href"):
                m = re.search(r"CNAME=([^&\"']+)", a["href"])
                if m:
                    race_cname = m.group(1)
                    race_id = extract_race_id_from_cname(race_cname)

            post_time = None
            if idx < len(time_tds):
                tm = re.search(r"(\d{1,2})時(\d{2})分", time_tds[idx].get_text())
                if tm:
                    post_time = f"{int(tm.group(1)):02d}:{tm.group(2)}"

            winner_nos: list[int] = []
            winner_names: list[str] = []
            if idx < len(horse_tds):
                h_td = horse_tds[idx]
                for inner in h_td.select(".inner"):
                    n_el = inner.select_one(".num")
                    nm_el = inner.select_one(".name")
                    wn = _parse_int(n_el.get_text() if n_el else None)
                    if wn is not None:
                        winner_nos.append(wn)
                    if nm_el:
                        winner_names.append(nm_el.get_text(strip=True))

            winner_pop = None
            if idx < len(pop_tds):
                winner_pop = _parse_int(pop_tds[idx].get_text())

            remaining_tickets = None
            if idx < len(rest_tds):
                remaining_tickets = _parse_int(rest_tds[idx].get_text())

            legs.append(
                {
                    "event_id": event_id,
                    "leg_no": leg_no,
                    "race_id": race_id,
                    "race_cname": race_cname,
                    "post_time": post_time,
                    "winner_horse_no": winner_nos[0] if winner_nos else None,
                    "winner_horse_nos": ",".join(str(x) for x in winner_nos) if winner_nos else None,
                    "winner_horse_name": " / ".join(winner_names) if winner_names else None,
                    "winner_popularity": winner_pop,
                    "remaining_tickets": remaining_tickets,
                }
            )

    return event, legs


def parse_race_result(
    html: str,
    race_cname: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Parse JRA race result page (`accessS.html` with `pw01sde...`).

    Returns `(race_dict, entries_list)`.
    """
    soup = BeautifulSoup(html, "lxml")
    unit = soup.select_one("#race_result .race_result_unit") or soup

    # Header date, venue, kai, day
    date_cell = unit.select_one(".date_line .cell.date")
    date_txt = date_cell.get_text(" ", strip=True) if date_cell else ""
    race_date = parse_jp_date(date_txt)

    kai = None
    day = None
    venue_name = ""
    m_vkd = re.search(r"(\d+)回([^\d\s]+?)(\d+)日", date_txt)
    if m_vkd:
        kai = int(m_vkd.group(1))
        venue_name = m_vkd.group(2).strip()
        day = int(m_vkd.group(3))

    venue_code = VENUE_NAME_TO_CODE.get(venue_name)

    # Race number
    race_no = None
    rn_img = unit.select_one(".race_number img")
    if rn_img and rn_img.get("alt"):
        race_no = _parse_int(rn_img["alt"])

    race_id = extract_race_id_from_cname(race_cname) if race_cname else None
    if not race_id and race_date and venue_code and kai and day and race_no:
        race_id = f"{race_date[:4]}{venue_code}{kai:02d}{day:02d}{race_no:02d}"

    # Weather & track condition
    weather = None
    track_condition = None
    w_el = unit.select_one(".cell.baba .weather .txt")
    if w_el:
        weather = w_el.get_text(strip=True)
    for cls in (".turf", ".durt", ".dirt", ".shiba"):
        b_el = unit.select_one(f".cell.baba {cls} .txt")
        if b_el:
            track_condition = b_el.get_text(strip=True)
            break

    # Race name & grade
    rn_el = unit.select_one(".race_title .race_name")
    grade_img = rn_el.select_one(".grade_icon img") if rn_el else None
    grade_alt = grade_img.get("alt") if grade_img else None
    race_name = rn_el.get_text(" ", strip=True) if rn_el else ""

    cat_el = unit.select_one(".race_title .type .category")
    cls_el = unit.select_one(".race_title .type .class")
    wt_el = unit.select_one(".race_title .type .weight")
    course_el = unit.select_one(".race_title .type .course")

    age_category = cat_el.get_text(strip=True) if cat_el else None
    class_text = cls_el.get_text(strip=True) if cls_el else None
    weight_rule = wt_el.get_text(strip=True) if wt_el else None
    grade, race_class_rank = infer_grade_and_rank(race_name, class_text, grade_alt)

    # Surface, distance, direction
    surface = None
    distance = None
    direction = None
    if course_el:
        c_txt = course_el.get_text(" ", strip=True)
        distance = _parse_int(re.search(r"([\d,]+)\s*メートル", c_txt).group(1)) if "メートル" in c_txt else None
        if "芝" in c_txt:
            surface = "芝"
        elif "ダート" in c_txt:
            surface = "ダート"
        elif "障害" in c_txt:
            surface = "障害"
        if "右" in c_txt:
            direction = "右"
        elif "左" in c_txt:
            direction = "左"
        elif "直線" in c_txt:
            direction = "直線"

    # 1st prize
    prize_1st_man = None
    prize_li = unit.select_one("ul.prize ol li .num")
    if prize_li:
        prize_1st_man = _parse_float(prize_li.get_text())

    # Odds CNAME link
    odds_cname = None
    for a in unit.select(".race_related_link a"):
        onclick = a.get("onclick") or ""
        m_od = re.search(r"doAction\('/JRADB/accessO\.html',\s*'(pw151ou[^']+)'\)", onclick)
        if m_od:
            odds_cname = m_od.group(1)
            break

    # Runners table
    entries: list[dict[str, Any]] = []
    tbl = unit.select_one("table.basic")
    if tbl:
        for tr in tbl.select("tbody tr"):
            place_td = tr.select_one("td.place")
            num_td = tr.select_one("td.num")
            horse_td = tr.select_one("td.horse")
            if not num_td or not horse_td:
                continue

            horse_no = _parse_int(num_td.get_text())
            if horse_no is None:
                continue

            place_txt = place_td.get_text(strip=True) if place_td else ""
            finish_pos = _parse_int(place_txt)
            if finish_pos is not None:
                finish_status = "OK"
            elif "取消" in place_txt:
                finish_status = "取消"
                finish_pos = 99
            elif "除外" in place_txt:
                finish_status = "除外"
                finish_pos = 99
            elif "中止" in place_txt:
                finish_status = "中止"
                finish_pos = 99
            elif "失格" in place_txt:
                finish_status = "失格"
                finish_pos = 99
            else:
                finish_status = place_txt or "OK"
                finish_pos = 99

            # Bracket
            bracket = None
            waku_img = tr.select_one("td.waku img")
            if waku_img and waku_img.get("alt"):
                m_w = re.search(r"枠(\d+)", waku_img["alt"])
                if m_w:
                    bracket = int(m_w.group(1))

            # Horse ID & name
            h_a = horse_td.select_one("a[href*='accessU.html']")
            horse_id, horse_cname = extract_horse_id_from_href(h_a.get("href") if h_a else None)
            horse_name = h_a.get_text(strip=True) if h_a else horse_td.get_text(strip=True)

            # Sex & Age
            age_txt = (tr.select_one("td.age").get_text(strip=True) if tr.select_one("td.age") else "")
            sex = None
            age = None
            m_sa = re.match(r"^(牡|牝|せん)(\d+)$", age_txt)
            if m_sa:
                sex = m_sa.group(1)
                age = int(m_sa.group(2))

            burden_weight = _parse_float(
                tr.select_one("td.weight").get_text() if tr.select_one("td.weight") else None
            )

            # Jockey
            j_td = tr.select_one("td.jockey")
            jockey_name = j_td.get_text(strip=True) if j_td else None
            jockey_id = None
            if j_td:
                j_a = j_td.select_one("a")
                if j_a and j_a.get("onclick"):
                    mj = re.search(r"pw04kmk0(\d+)/", j_a["onclick"])
                    if mj:
                        jockey_id = mj.group(1)

            # Trainer
            t_td = tr.select_one("td.trainer")
            trainer_name = t_td.get_text(strip=True) if t_td else None
            trainer_id = None
            if t_td:
                t_a = t_td.select_one("a")
                if t_a and t_a.get("onclick"):
                    mt = re.search(r"pw05cmk0(\d+)/", t_a["onclick"])
                    if mt:
                        trainer_id = mt.group(1)

            # Time & margin
            finish_time_sec = parse_time_to_seconds(
                tr.select_one("td.time").get_text() if tr.select_one("td.time") else None
            )
            margin_text = tr.select_one("td.margin").get_text(strip=True) if tr.select_one("td.margin") else None

            # Corner positions
            corners = [li.get_text(strip=True) for li in tr.select("td.corner li") if li.get_text(strip=True)]
            corner_positions = "-".join(corners) if corners else None

            # Last 3F
            last_3f = _parse_float(
                tr.select_one("td.f_time").get_text() if tr.select_one("td.f_time") else None
            )

            # Horse weight & diff
            horse_weight = None
            horse_weight_diff = None
            hw_td = tr.select_one("td.h_weight")
            if hw_td:
                hw_txt = hw_td.get_text(" ", strip=True)
                m_hw = re.search(r"(\d{3})\s*\(([+\-]?\d+)\)", hw_txt)
                if m_hw:
                    horse_weight = int(m_hw.group(1))
                    horse_weight_diff = int(m_hw.group(2))
                else:
                    m_hw2 = re.search(r"(\d{3})", hw_txt)
                    if m_hw2:
                        horse_weight = int(m_hw2.group(1))

            popularity = _parse_int(tr.select_one("td.pop").get_text() if tr.select_one("td.pop") else None)
            post_race_rating = _parse_int(tr.select_one("td.rat").get_text() if tr.select_one("td.rat") else None)

            entries.append(
                {
                    "race_id": race_id,
                    "horse_no": horse_no,
                    "bracket": bracket,
                    "horse_id": horse_id,
                    "horse_name": horse_name,
                    "horse_cname": horse_cname,
                    "sex": sex,
                    "age": age,
                    "burden_weight": burden_weight,
                    "jockey_id": jockey_id,
                    "jockey_name": jockey_name,
                    "trainer_id": trainer_id,
                    "trainer_name": trainer_name,
                    "horse_weight": horse_weight,
                    "horse_weight_diff": horse_weight_diff,
                    "popularity": popularity,
                    "finish_pos": finish_pos,
                    "finish_status": finish_status,
                    "finish_time_sec": finish_time_sec,
                    "margin_text": margin_text,
                    "corner_positions": corner_positions,
                    "last_3f": last_3f,
                    "post_race_rating": post_race_rating,
                }
            )

    active_runners = [e for e in entries if e["finish_status"] not in ("取消", "除外")]
    race = {
        "race_id": race_id,
        "race_date": race_date,
        "venue_code": venue_code,
        "venue_name": venue_name,
        "kai": kai,
        "day": day,
        "race_no": race_no,
        "race_name": race_name,
        "grade": grade,
        "race_class_rank": race_class_rank,
        "age_category": age_category,
        "weight_rule": weight_rule,
        "surface": surface,
        "distance": distance,
        "direction": direction,
        "weather": weather,
        "track_condition": track_condition,
        "prize_1st_man": prize_1st_man,
        "field_size": len(active_runners) if active_runners else len(entries),
        "race_cname": race_cname,
        "odds_cname": odds_cname,
    }
    return race, entries


def parse_race_odds(html: str) -> list[dict[str, Any]]:
    """Parse JRA 単勝・複勝 odds table (`accessO.html`)."""
    soup = BeautifulSoup(html, "lxml")
    tbl = soup.select_one("table.tanpuku") or soup.select_one("table.basic")
    if not tbl:
        return []
    rows: list[dict[str, Any]] = []
    for tr in tbl.select("tbody tr"):
        num_td = tr.select_one("td.num")
        if not num_td:
            continue
        horse_no = _parse_int(num_td.get_text())
        if horse_no is None:
            continue
        tan_td = tr.select_one("td.odds_tan")
        fuku_td = tr.select_one("td.odds_fuku")
        win_odds = _parse_float(tan_td.get_text() if tan_td else None)
        place_min = None
        place_max = None
        if fuku_td:
            min_el = fuku_td.select_one(".min")
            max_el = fuku_td.select_one(".max")
            place_min = _parse_float(min_el.get_text() if min_el else None)
            place_max = _parse_float(max_el.get_text() if max_el else None)
        rows.append(
            {
                "horse_no": horse_no,
                "win_odds": win_odds,
                "place_odds_min": place_min,
                "place_odds_max": place_max,
            }
        )
    return rows


def parse_horse_profile(html: str) -> dict[str, Any]:
    """Parse JRA horse detail page (`accessU.html`) for sire/dam and career race history."""
    # Slice relevant section so BeautifulSoup does not parse ~125KB of JRA page chrome
    start_idx = html.find('id="horse_detail"')
    if start_idx != -1:
        end_idx = html.find('id="result_unit"', start_idx)
        snippet = "<div " + html[start_idx : end_idx if end_idx != -1 else start_idx + 45000] + "</div>"
    else:
        snippet = html
    soup = BeautifulSoup(snippet, "lxml")
    sire_name = None
    dam_name = None
    for dl in soup.select("#horse_detail .profile dl"):
        dt = dl.select_one("dt")
        dd = dl.select_one("dd")
        if not dt or not dd:
            continue
        key = dt.get_text(strip=True)
        if key == "父":
            sire_name = dd.get_text(strip=True)
        elif key == "母":
            a = dd.select_one("a")
            dam_name = a.get_text(strip=True) if a else dd.get_text(strip=True)

    past_races: list[dict[str, Any]] = []
    tbl = soup.select_one("#race_unit table")
    if tbl:
        for tr in tbl.select("tbody tr"):
            tds = tr.select("td")
            if len(tds) < 12:
                continue
            r_date = parse_jp_date(tds[0].get_text())
            if not r_date:
                continue
            venue_name = tds[1].get_text(strip=True)
            race_name = tds[2].get_text(strip=True)
            dist_txt = tds[3].get_text(strip=True)
            surface = None
            if dist_txt.startswith("芝"):
                surface = "芝"
            elif dist_txt.startswith("ダ"):
                surface = "ダート"
            elif dist_txt.startswith("障"):
                surface = "障害"
            distance = _parse_int(dist_txt)
            track_condition = tds[4].get_text(strip=True) or None
            field_size = _parse_int(tds[5].get_text())
            popularity = _parse_int(tds[6].get_text())
            finish_pos = _parse_int(tds[7].get_text())
            jockey_name = tds[8].get_text(strip=True) or None
            burden_weight = _parse_float(tds[9].get_text())
            horse_weight = _parse_int(tds[10].get_text())
            finish_time_sec = parse_time_to_seconds(tds[11].get_text())
            rating = _parse_int(tds[12].get_text()) if len(tds) > 12 else None

            past_races.append(
                {
                    "race_date": r_date,
                    "venue_name": venue_name,
                    "race_name": race_name,
                    "surface": surface,
                    "distance": distance,
                    "track_condition": track_condition,
                    "field_size": field_size,
                    "popularity": popularity,
                    "finish_pos": finish_pos,
                    "jockey_name": jockey_name,
                    "burden_weight": burden_weight,
                    "horse_weight": horse_weight,
                    "finish_time_sec": finish_time_sec,
                    "rating": rating,
                }
            )

    return {
        "sire_name": sire_name,
        "dam_name": dam_name,
        "past_races": past_races,
    }
