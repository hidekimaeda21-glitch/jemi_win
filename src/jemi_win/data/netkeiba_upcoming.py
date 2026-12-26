"""Upcoming JRA WIN5 auto-ingestor from netkeiba (with live/expected odds & past-race history).

Designed for `friday_initial`, `saturday_preview`, `sunday_final`, and manual
`workflow_dispatch` runs so `run-cycle` always fetches the nearest upcoming
(not-yet-started) WIN5 target date on netkeiba relative to execution date in JST
— including Saturdays, Sundays, and national holidays without weekday filtering.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from jemi_win.config import JRA_USER_AGENT, VENUE_NAME_TO_CODE
from jemi_win.data.parsers import infer_grade_and_rank, parse_time_to_seconds
from jemi_win.db.repository import DatabaseRepository

logger = logging.getLogger(__name__)

JST = timezone(timedelta(hours=9))
NETKEIBA_RACE_BASE = "https://race.netkeiba.com"
DEFAULT_NETKEIBA_DELAY_SEC = 0.5
VENUE_CODE_TO_NAME: dict[str, str] = {v: k for k, v in VENUE_NAME_TO_CODE.items()}


def _build_session() -> requests.Session:
    sess = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retries)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update(
        {
            "User-Agent": JRA_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json,*/*;q=0.8",
            "Accept-Language": "ja,en-US;q=0.8,en;q=0.5",
            "Referer": "https://race.netkeiba.com/top/win5.html",
        }
    )
    return sess


def _decode_netkeiba(content: bytes) -> str:
    head = content[:2048].upper()
    if b"EUC-JP" in head:
        return content.decode("euc-jp", errors="replace")
    return content.decode("utf-8", errors="replace")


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


def candidate_dates_for_phase(
    phase: str,
    ref_date: date | None = None,
    lookahead_days: int = 7,
) -> list[date]:
    """Return ordered candidate dates starting from `ref_date` (JST) with NO weekday filter.

    JRA WIN5 is held not only on Sundays but also on Saturdays and national holidays.
    Regardless of `phase` or day of week, probe chronologically from `today` forward
    (`today`, `today + 1`, ..., `today + lookahead_days`) and pick the nearest
    upcoming (not-yet-started) WIN5 event published on netkeiba.
    """
    _ = phase  # Phase never skips today or restricts to Sundays
    today = ref_date or datetime.now(JST).date()
    return [today + timedelta(days=offset) for offset in range(0, lookahead_days + 1)]


def parse_netkeiba_win5_page(
    html: str,
    expected_date: date,
    upcoming_only: bool = True,
) -> dict[str, Any] | None:
    """Parse `race.netkeiba.com/top/win5.html?date=YYYYMMDD` for its 5 target race IDs.

    When `upcoming_only=True`, requires all 5 target legs to be upcoming (`shutuba.html`)
    with no finished (`result.html`) legs so already-completed WIN5 days are skipped
    automatically in favor of the next upcoming WIN5 date.
    """
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    date_jp = f"{expected_date.year}年{expected_date.month}月{expected_date.day}日"
    if date_jp not in title and expected_date.strftime("%Y%m%d") not in html:
        return None

    shutuba_ids = list(dict.fromkeys(re.findall(r"shutuba\.html\?race_id=(\d{12})", html)))
    result_ids = list(dict.fromkeys(re.findall(r"result\.html\?race_id=(\d{12})", html)))

    if upcoming_only:
        if result_ids or len(shutuba_ids) < 5:
            return None
        race_ids = shutuba_ids[:5]
    else:
        race_ids = list(dict.fromkeys(shutuba_ids + result_ids))
        if len(race_ids) < 5:
            race_ids = list(dict.fromkeys(re.findall(r"race_id=(\d{12})", html)))
        if len(race_ids) < 5:
            return None
        race_ids = race_ids[:5]

    # Carryover detection (if announced on WIN5 page)
    carry_over = 0
    m_co = re.search(r"キャリーオーバー[^\d]{0,30}([\d,]+)\s*円", soup.get_text(" ", strip=True))
    if m_co:
        carry_over = _parse_int(m_co.group(1)) or 0

    return {
        "event_id": expected_date.strftime("%Y%m%d"),
        "event_date": expected_date.isoformat(),
        "race_ids": race_ids,
        "carry_over_in_yen": carry_over,
    }


def probe_netkeiba_win5_status(
    target_date: date,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Probe netkeiba WIN5 page for `target_date` and distinguish upcoming vs finished cards."""
    sess = session or _build_session()
    ymd = target_date.strftime("%Y%m%d")
    url = f"{NETKEIBA_RACE_BASE}/top/win5.html?date={ymd}"
    resp = sess.get(url, timeout=15)
    if resp.status_code != 200:
        return {
            "has_upcoming": False,
            "has_finished": False,
            "shutuba_count": 0,
            "result_count": 0,
        }
    html = _decode_netkeiba(resp.content)
    shutuba_ids = list(dict.fromkeys(re.findall(r"shutuba\.html\?race_id=(\d{12})", html)))
    result_ids = list(dict.fromkeys(re.findall(r"result\.html\?race_id=(\d{12})", html)))
    return {
        "has_upcoming": len(shutuba_ids) >= 5 and len(result_ids) == 0,
        "has_finished": len(result_ids) >= 5,
        "shutuba_count": len(shutuba_ids),
        "result_count": len(result_ids),
    }


def evaluate_win5_schedule_gate(
    phase: str,
    now_jst: datetime | None = None,
    target_date: str | None = None,
    probe_fn: Callable[[date], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Decide whether a scheduled/CLI WIN5 run should proceed for `phase`.

    Distinguishes pre-race (`shutuba.html` x5, `result.html` x0) from finished
    (`result.html` x5) cards so:
    - `friday_initial` / `saturday_preview` pass when tomorrow is an upcoming WIN5 day
      (or today before 15:00 JST for midnight-delayed crons / consecutive WIN5 days).
    - `sunday_final` passes when today is an upcoming WIN5 day.
    - `sunday_result` skips before 16:00 JST, checks yesterday if delayed past midnight
      (`now.hour < 6`), checks today when `now.hour >= 16`, and passes ONLY when the
      card is actually finished (`has_finished=True`).
    """
    if now_jst is None:
        now = datetime.now(JST)
    elif now_jst.tzinfo is None:
        now = now_jst.replace(tzinfo=JST)
    else:
        now = now_jst.astimezone(JST)
    today = now.date()
    prober = probe_fn or probe_netkeiba_win5_status

    if target_date and target_date.strip():
        explicit_d = date.fromisoformat(target_date.strip())
        st = prober(explicit_d)
        if phase == "sunday_result":
            if st.get("has_finished"):
                return {
                    "should_run": True,
                    "target_date": explicit_d.isoformat(),
                    "phase": phase,
                    "reason": "explicit_win5_finished",
                }
            return {
                "should_run": False,
                "target_date": explicit_d.isoformat(),
                "phase": phase,
                "reason": "not_finished_yet",
            }
        if st.get("has_upcoming"):
            return {
                "should_run": True,
                "target_date": explicit_d.isoformat(),
                "phase": phase,
                "reason": "explicit_win5_upcoming",
            }
        return {
            "should_run": False,
            "target_date": explicit_d.isoformat(),
            "phase": phase,
            "reason": "no_win5_card",
        }

    if phase in ("friday_initial", "saturday_preview"):
        tomorrow = today + timedelta(days=1)
        st_tmr = prober(tomorrow)
        if st_tmr.get("has_upcoming"):
            return {
                "should_run": True,
                "target_date": tomorrow.isoformat(),
                "phase": phase,
                "reason": "tomorrow_win5_upcoming",
            }
        if now.hour < 15:
            st_today = prober(today)
            if st_today.get("has_upcoming"):
                return {
                    "should_run": True,
                    "target_date": today.isoformat(),
                    "phase": phase,
                    "reason": "today_win5_upcoming",
                }
        return {
            "should_run": False,
            "target_date": tomorrow.isoformat(),
            "phase": phase,
            "reason": "no_win5_card",
        }

    if phase == "sunday_final":
        st_today = prober(today)
        if st_today.get("has_upcoming"):
            return {
                "should_run": True,
                "target_date": today.isoformat(),
                "phase": phase,
                "reason": "today_win5_upcoming",
            }
        return {
            "should_run": False,
            "target_date": today.isoformat(),
            "phase": phase,
            "reason": "no_win5_card",
        }

    if phase == "sunday_result":
        if 6 <= now.hour < 16:
            return {
                "should_run": False,
                "target_date": today.isoformat(),
                "phase": phase,
                "reason": "before_result_window",
            }
        if now.hour < 6:
            yesterday = today - timedelta(days=1)
            st_yst = prober(yesterday)
            if st_yst.get("has_finished"):
                return {
                    "should_run": True,
                    "target_date": yesterday.isoformat(),
                    "phase": phase,
                    "reason": "yesterday_win5_finished",
                }
            return {
                "should_run": False,
                "target_date": yesterday.isoformat(),
                "phase": phase,
                "reason": "no_finished_win5_card",
            }
        st_today = prober(today)
        if st_today.get("has_finished"):
            return {
                "should_run": True,
                "target_date": today.isoformat(),
                "phase": phase,
                "reason": "today_win5_finished",
            }
        return {
            "should_run": False,
            "target_date": today.isoformat(),
            "phase": phase,
            "reason": "no_finished_win5_card",
        }

    return {
        "should_run": False,
        "target_date": today.isoformat(),
        "phase": phase,
        "reason": "unknown_phase",
    }


def parse_netkeiba_shutuba(
    html: str,
    race_id: str,
    race_date: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Parse netkeiba `shutuba.html` into `(race_dict, entries_list, draw_confirmed)`."""
    soup = BeautifulSoup(html, "lxml")

    venue_code = race_id[4:6]
    venue_name = VENUE_CODE_TO_NAME.get(venue_code, "")
    kai = _parse_int(race_id[6:8])
    day = _parse_int(race_id[8:10])
    race_no = _parse_int(race_id[10:12]) or 10

    rn_el = soup.select_one(".RaceName")
    race_name = rn_el.get_text(" ", strip=True) if rn_el else f"{venue_name}{race_no}R"

    # Grade from icon class or title/RaceData02
    grade_hint = ""
    for icon in soup.select(".Icon_GradeType1, .Icon_GradeType2, .Icon_GradeType3, .Icon_GradeType15"):
        cls = " ".join(icon.get("class") or [])
        if "Icon_GradeType15" in cls:
            grade_hint = "リステッド"
        elif "Icon_GradeType1" in cls:
            grade_hint = "GI"
        elif "Icon_GradeType2" in cls:
            grade_hint = "GII"
        elif "Icon_GradeType3" in cls:
            grade_hint = "GIII"

    rd1_txt = (soup.select_one(".RaceData01").get_text(" ", strip=True) if soup.select_one(".RaceData01") else "")
    rd2_txt = (soup.select_one(".RaceData02").get_text(" ", strip=True) if soup.select_one(".RaceData02") else "")
    title_txt = soup.title.get_text(" ", strip=True) if soup.title else ""

    # Post time, surface, distance, direction, weather, going
    m_time = re.search(r"(\d{1,2}:\d{2})\s*発走", rd1_txt)
    post_time = m_time.group(1) if m_time else None

    surface = None
    distance = None
    m_dist = re.search(r"(芝|ダ|障)\s*(\d{3,4})\s*m", rd1_txt)
    if m_dist:
        s_ch = m_dist.group(1)
        surface = "芝" if s_ch == "芝" else ("ダート" if s_ch == "ダ" else "障害")
        distance = int(m_dist.group(2))

    direction = None
    if "右" in rd1_txt:
        direction = "右"
    elif "左" in rd1_txt:
        direction = "左"
    elif "直" in rd1_txt:
        direction = "直線"

    weather = None
    m_w = re.search(r"天候:([^\s/]+)", rd1_txt)
    if m_w:
        weather = m_w.group(1)

    track_condition = None
    m_b = re.search(r"馬場:(良|稍重|稍|重|不良)", rd1_txt)
    if m_b:
        tc = m_b.group(1)
        track_condition = "稍重" if tc == "稍" else tc

    # Class, age_category, weight_rule, 1st prize
    age_category = None
    m_age = re.search(r"(サラ系)?([２2３3４4]歳以上|[２2]歳|[３3]歳)", rd2_txt)
    if m_age:
        age_category = m_age.group(2).translate(str.maketrans("２３４", "234"))

    weight_rule = None
    for wr in ("ハンデ", "別定", "定量", "馬齢"):
        if wr in rd2_txt:
            weight_rule = wr
            break

    prize_1st_man = None
    m_pr = re.search(r"本賞金:([\d\.]+)", rd2_txt)
    if m_pr:
        prize_1st_man = _parse_float(m_pr.group(1))

    norm_rd2 = rd2_txt.translate(str.maketrans("１２３", "123"))
    norm_title = title_txt.translate(str.maketrans("１２３", "123"))
    grade, race_class_rank = infer_grade_and_rank(
        race_name,
        f"{norm_rd2} {norm_title}",
        grade_hint or None,
    )

    # Parse entries (keep Cancel/excluded rows as 取消/除外 for DB & UI visibility)
    entries: list[dict[str, Any]] = []
    draw_confirmed = True
    seq_no = 0
    for tr in soup.select("tr.HorseList"):
        if not tr.select_one("td.HorseInfo"):
            continue
        tr_classes = set(tr.get("class") or [])
        row_text = tr.get_text(" ", strip=True)
        is_scratched = ("Cancel" in tr_classes) or ("除外" in row_text) or ("取消" in row_text)
        finish_status = "除外" if "除外" in row_text else ("取消" if is_scratched else "UPCOMING")
        seq_no += 1

        waku_td = tr.select_one("td[class*='Waku']")
        uma_td = tr.select_one("td[class*='Umaban']")
        bracket = _parse_int(waku_td.get_text() if waku_td else None)
        horse_no = _parse_int(uma_td.get_text() if uma_td else None)
        if horse_no is None:
            draw_confirmed = False
            horse_no = seq_no
        if bracket is None:
            bracket = min(8, max(1, ((horse_no - 1) // 2) + 1))

        h_a = tr.select_one(".HorseName a") or tr.select_one("a[href*='/horse/']")
        horse_name = h_a.get_text(strip=True) if h_a else ""
        horse_id = None
        if h_a and h_a.get("href"):
            m_hid = re.search(r"/horse/(\d{10})", h_a["href"])
            if m_hid:
                horse_id = m_hid.group(1)
        if not horse_name:
            h_info = tr.select_one("td.HorseInfo")
            horse_name = h_info.get_text(strip=True) if h_info else f"出走馬{horse_no}"

        barei_td = tr.select_one("td.Barei")
        barei_txt = barei_td.get_text(strip=True) if barei_td else ""
        sex = None
        age = None
        m_sa = re.match(r"^(牡|牝|セ|せん)(\d+)$", barei_txt)
        if m_sa:
            sex = "せん" if m_sa.group(1) in ("セ", "せん") else m_sa.group(1)
            age = int(m_sa.group(2))

        # Burden weight (55.0 / 56.0 / 58.0 etc.)
        burden_weight = None
        for td in tr.select("td.Txt_C"):
            t = td.get_text(strip=True)
            if re.match(r"^\d{2}\.\d$", t):
                burden_weight = float(t)
                break

        j_td = tr.select_one("td.Jockey")
        j_a = j_td.select_one("a") if j_td else None
        jockey_name = (j_a or j_td).get_text(strip=True) if (j_a or j_td) else None
        jockey_id = None
        if j_a and j_a.get("href"):
            m_jid = re.search(r"/jockey/(?:result/recent/)?([A-Za-z0-9]+)/", j_a["href"])
            if m_jid:
                jockey_id = m_jid.group(1)

        t_td = tr.select_one("td.Trainer")
        t_a = t_td.select_one("a") if t_td else None
        trainer_name = (t_a or t_td).get_text(strip=True) if (t_a or t_td) else None
        trainer_id = None
        if t_a and t_a.get("href"):
            m_tid = re.search(r"/trainer/(?:result/recent/)?([A-Za-z0-9]+)/", t_a["href"])
            if m_tid:
                trainer_id = m_tid.group(1)

        horse_weight = None
        horse_weight_diff = None
        w_td = tr.select_one("td.Weight")
        if w_td:
            w_txt = w_td.get_text(" ", strip=True)
            m_hw = re.search(r"(\d{3})\s*\(([+\-]?\d+)\)", w_txt)
            if m_hw:
                horse_weight = int(m_hw.group(1))
                horse_weight_diff = int(m_hw.group(2))
            else:
                m_hw2 = re.search(r"(\d{3})", w_txt)
                if m_hw2:
                    horse_weight = int(m_hw2.group(1))

        # Embedded static odds if present in HTML (often overridden by JSON odds API)
        win_odds = None
        pop = None
        pop_td = tr.select_one("td.Popular_Ninki")
        if pop_td:
            pop = _parse_int(pop_td.get_text())
        for td in tr.select("td.Popular"):
            if "Popular_Ninki" not in (td.get("class") or []):
                val = _parse_float(td.get_text())
                if val and val >= 1.0:
                    win_odds = val
                    break

        entries.append(
            {
                "race_id": race_id,
                "horse_no": horse_no,
                "bracket": bracket,
                "horse_id": horse_id,
                "horse_name": horse_name,
                "sex": sex,
                "age": age,
                "burden_weight": burden_weight,
                "jockey_id": jockey_id,
                "jockey_name": jockey_name,
                "trainer_id": trainer_id,
                "trainer_name": trainer_name,
                "horse_weight": horse_weight,
                "horse_weight_diff": horse_weight_diff,
                "win_odds": None if is_scratched else win_odds,
                "place_odds_min": None,
                "place_odds_max": None,
                "popularity": None if is_scratched else pop,
                "finish_pos": None,
                "finish_status": finish_status,
            }
        )

    active_count = sum(1 for e in entries if e["finish_status"] not in ("取消", "除外"))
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
        "field_size": active_count,
        "post_time": post_time,
    }
    return race, entries, draw_confirmed


def parse_netkeiba_odds_json_with_meta(
    payload: dict[str, Any],
) -> tuple[str, dict[int, dict[str, Any]], str | None]:
    """Parse `api_get_jra_odds.html` JSON into `(odds_status, {horse_no: odds_dict}, official_datetime)`."""
    status = str(payload.get("status") or "unknown")
    data = payload.get("data") or {}
    official_dt_raw = data.get("official_datetime")
    official_datetime = str(official_dt_raw).strip() if official_dt_raw else None
    odds_root = data.get("odds") or {}
    tan_map = odds_root.get("1") or {}
    fuku_map = odds_root.get("2") or {}

    parsed: dict[int, dict[str, Any]] = {}
    for k, arr in tan_map.items():
        h_no = _parse_int(str(k))
        if h_no is None or not isinstance(arr, list) or not arr:
            continue
        w_odds = _parse_float(str(arr[0]))
        pop = _parse_int(str(arr[2])) if len(arr) > 2 else None
        f_arr = fuku_map.get(k) if isinstance(fuku_map, dict) else None
        p_min = _parse_float(str(f_arr[0])) if isinstance(f_arr, list) and len(f_arr) > 0 else None
        p_max = _parse_float(str(f_arr[1])) if isinstance(f_arr, list) and len(f_arr) > 1 else None
        parsed[h_no] = {
            "win_odds": w_odds if (w_odds and w_odds >= 1.0) else None,
            "place_odds_min": p_min if (p_min and p_min >= 1.0) else None,
            "place_odds_max": p_max if (p_max and p_max >= 1.0) else None,
            "popularity": pop,
        }
    return status, parsed, official_datetime


def parse_netkeiba_odds_json(
    payload: dict[str, Any],
) -> tuple[str, dict[int, dict[str, Any]]]:
    """Parse `api_get_jra_odds.html` JSON into `(odds_status, {horse_no: odds_dict})`."""
    status, parsed, _ = parse_netkeiba_odds_json_with_meta(payload)
    return status, parsed


def is_event_post_time_passed(
    event_date: str,
    first_post_time: str | None = None,
    now_jst: datetime | None = None,
    default_cutoff_hm: str = "14:30",
) -> bool:
    """Return True if current JST time has reached or passed WIN1 post time (or event_date is in the past)."""
    try:
        ev_d = date.fromisoformat(str(event_date).strip())
    except ValueError:
        return False

    now = (now_jst.astimezone(JST) if now_jst and now_jst.tzinfo else (now_jst.replace(tzinfo=JST) if now_jst else datetime.now(JST)))
    if now.date() > ev_d:
        return True
    if now.date() < ev_d:
        return False

    hm_str = (first_post_time or default_cutoff_hm).strip()
    m = re.match(r"^(\d{1,2}):(\d{2})$", hm_str)
    if not m:
        m = re.match(r"^(\d{1,2}):(\d{2})$", default_cutoff_hm)
    hour = int(m.group(1)) if m else 14
    minute = int(m.group(2)) if m else 30
    cutoff_dt = datetime(ev_d.year, ev_d.month, ev_d.day, hour, minute, tzinfo=JST)
    return now >= cutoff_dt


def parse_netkeiba_shutuba_past(html: str) -> dict[str, list[dict[str, Any]]]:
    """Parse `race.netkeiba.com/race/shutuba_past.html` for recent 5 past races per horse_id."""
    soup = BeautifulSoup(html, "lxml")
    by_horse: dict[str, list[dict[str, Any]]] = {}

    for tr in soup.select("tr.HorseList"):
        h_a = tr.select_one("a[href*='/horse/']")
        if not h_a or not h_a.get("href"):
            continue
        m_hid = re.search(r"/horse/(\d{10})", h_a["href"])
        if not m_hid:
            continue
        horse_id = m_hid.group(1)

        past_list: list[dict[str, Any]] = []
        for td in tr.select("td.Past"):
            txt = td.get_text(" | ", strip=True)
            if not txt:
                continue
            m_date = re.search(r"(\d{4})\.(\d{2})\.(\d{2})\s*([^\s|]+)", txt)
            if not m_date:
                continue
            r_date = f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}"
            venue_name = m_date.group(4).strip()

            # Finish pos appears inside .Num span
            num_el = td.select_one(".Num")
            finish_pos = _parse_int(num_el.get_text() if num_el else None)
            if finish_pos is None:
                continue

            rname_el = td.select_one(".Data02 a") or td.select_one(".Data02")
            race_name = rname_el.get_text(" ", strip=True) if rname_el else f"{venue_name}_{r_date}"

            surface = None
            distance = None
            m_sd = re.search(r"(芝|ダ|障)(\d{3,4})", txt)
            if m_sd:
                s_ch = m_sd.group(1)
                surface = "芝" if s_ch == "芝" else ("ダート" if s_ch == "ダ" else "障害")
                distance = int(m_sd.group(2))

            m_time = re.search(r"(?:芝|ダ|障)\d{3,4}\s+(\d+:\d+\.\d|\d+\.\d)", txt)
            finish_time_sec = parse_time_to_seconds(m_time.group(1)) if m_time else None

            m_going = re.search(r"\|\s*(良|稍重|稍|重|不良)\s*\|", txt)
            track_condition = None
            if m_going:
                tc = m_going.group(1)
                track_condition = "稍重" if tc == "稍" else tc

            m_fs = re.search(r"(\d+)頭", txt)
            field_size = int(m_fs.group(1)) if m_fs else None
            m_pop = re.search(r"(\d+)人", txt)
            popularity = int(m_pop.group(1)) if m_pop else None
            m_bw = re.search(r"(\d{2}\.\d)", txt)
            burden_weight = float(m_bw.group(1)) if m_bw else None
            m_hw = re.search(r"(\d{3})\([+\-]?\d+\)", txt)
            horse_weight = int(m_hw.group(1)) if m_hw else None

            # Extract jockey_name from .Data03 (netkeiba format: "騎手 55.0 ...") or fallback text
            jockey_name = None
            d3_el = td.select_one(".Data03")
            d3_txt = d3_el.get_text(" ", strip=True) if d3_el else ""
            if d3_txt:
                m_jk = re.search(r"([^\s\d/|]+)\s+\d{2}\.\d", d3_txt)
                if m_jk:
                    cand_j = m_jk.group(1).strip()
                    if cand_j and not re.match(r"^(芝|ダ|障|\d+頭)", cand_j):
                        jockey_name = cand_j
            if jockey_name is None:
                m_jk2 = re.search(r"\|\s*([A-Za-zＡ-Ｚ．.\u3040-\u30ff\u4e00-\u9faf]{2,10})\s+(?:\|\s*)?\d{2}\.\d", txt)
                if m_jk2:
                    cand_j = m_jk2.group(1).strip()
                    if cand_j not in ("良", "稍重", "稍", "重", "不良"):
                        jockey_name = cand_j

            # Extract corner_positions (e.g. "3-3-2-2") and last_3f (e.g. "(34.5)") from .Data06 or full text
            d6_el = td.select_one(".Data06")
            d6_txt = d6_el.get_text(" ", strip=True) if d6_el else txt
            corner_positions = None
            m_cp = re.search(r"\b(\d{1,2}(?:-\d{1,2}){1,3})\b", d6_txt)
            if m_cp:
                corner_positions = m_cp.group(1)

            last_3f = None
            for m_l3 in re.finditer(r"\((\d{2}\.\d)\)", d6_txt):
                val = float(m_l3.group(1))
                if 28.0 <= val <= 50.0:
                    last_3f = val
                    break

            past_list.append(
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
                    "corner_positions": corner_positions,
                    "last_3f": last_3f,
                    "rating": None,
                }
            )
        if past_list:
            by_horse[horse_id] = past_list
    return by_horse


def discover_upcoming_win5_netkeiba(
    phase: str = "saturday_preview",
    target_date: str | None = None,
    ref_date: date | None = None,
    session: requests.Session | None = None,
    request_delay_sec: float | None = None,
) -> dict[str, Any] | None:
    """Probe netkeiba WIN5 pages to find the nearest upcoming WIN5 target date & 5 race IDs."""
    sess = session or _build_session()
    delay = (
        request_delay_sec
        if request_delay_sec is not None
        else (0.0 if session is not None else DEFAULT_NETKEIBA_DELAY_SEC)
    )
    if target_date:
        dates_to_try = [date.fromisoformat(target_date)]
    else:
        dates_to_try = candidate_dates_for_phase(phase=phase, ref_date=ref_date)

    for idx, d in enumerate(dates_to_try):
        if idx > 0 and delay > 0:
            time.sleep(delay)
        ymd = d.strftime("%Y%m%d")
        url = f"{NETKEIBA_RACE_BASE}/top/win5.html?date={ymd}"
        try:
            resp = sess.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            html = _decode_netkeiba(resp.content)
            parsed = parse_netkeiba_win5_page(
                html,
                expected_date=d,
                upcoming_only=(target_date is None),
            )
            if parsed is not None:
                logger.info(
                    "Discovered upcoming netkeiba WIN5 event: %s (%s)",
                    parsed["event_date"],
                    parsed["race_ids"],
                )
                return parsed
        except Exception as exc:
            logger.warning("Failed probing netkeiba WIN5 date %s: %s", ymd, exc)
    return None


def _fetch_race_odds_with_retry(
    sess: requests.Session,
    race_id: str,
    delay_sec: float = DEFAULT_NETKEIBA_DELAY_SEC,
    max_attempts: int = 2,
) -> tuple[str, dict[int, dict[str, Any]], str | None]:
    """Fetch netkeiba live/advance odds via `api_get_jra_odds.html` with `&action=init` and retry."""
    odds_url = (
        f"{NETKEIBA_RACE_BASE}/api/api_get_jra_odds.html"
        f"?race_id={race_id}&type=1&action=init&output=json"
    )
    last_status = "unavailable"
    last_dt: str | None = None
    for attempt in range(max_attempts):
        if attempt > 0 and delay_sec > 0:
            time.sleep(delay_sec * 1.5)
        try:
            r_od = sess.get(odds_url, timeout=15)
            if r_od.status_code == 200:
                od_payload = json.loads(r_od.text)
                od_status, od_map, official_dt = parse_netkeiba_odds_json_with_meta(od_payload)
                last_status = od_status
                last_dt = official_dt
                valid_cnt = sum(1 for v in od_map.values() if v.get("win_odds") is not None)
                if valid_cnt > 0:
                    return od_status, od_map, official_dt
        except Exception as exc:
            logger.warning("Failed fetching netkeiba odds API for %s (attempt %d): %s", race_id, attempt + 1, exc)
    return last_status, {}, last_dt


def ingest_upcoming_win5_netkeiba(
    repo: DatabaseRepository,
    phase: str = "saturday_preview",
    target_date: str | None = None,
    ref_date: date | None = None,
    fetch_past_races: bool = True,
    now_jst: datetime | None = None,
    session: requests.Session | None = None,
    request_delay_sec: float | None = None,
) -> dict[str, Any] | None:
    """Fetch & persist the nearest upcoming WIN5 event (5 races, entries, odds, past races) into SQLite.

    Safety guard:
    - Never overwrites an already-finished event (`status == 'finished'`) in non-result phases.
    - Never overwrites DB odds/entries once WIN1 post time (JST) has passed in non-result phases.
    - Preserves previously stored valid odds if netkeiba temporarily returns empty odds.
    """
    sess = session or _build_session()
    delay = (
        request_delay_sec
        if request_delay_sec is not None
        else (0.0 if session is not None else DEFAULT_NETKEIBA_DELAY_SEC)
    )
    effective_now = now_jst or datetime.now(JST)
    effective_ref_date = ref_date or effective_now.astimezone(JST).date()

    event_stub = discover_upcoming_win5_netkeiba(
        phase=phase,
        target_date=target_date,
        ref_date=effective_ref_date,
        session=sess,
        request_delay_sec=delay,
    )
    if event_stub is None:
        logger.warning("No upcoming WIN5 event discovered on netkeiba (phase=%s).", phase)
        return None

    event_id = event_stub["event_id"]
    event_date = event_stub["event_date"]
    race_ids: list[str] = event_stub["race_ids"]
    carry_in = int(event_stub.get("carry_over_in_yen") or 0)

    # Guard 1: Never overwrite already-finished events during prediction phases
    existing_status = repo.get_event_status(event_id)
    existing_first_post = repo.get_event_first_post_time(event_id)
    if existing_status == "finished" and phase != "sunday_result":
        logger.warning(
            "LOCKED: Event %s (%s) is already finished in SQLite; refusing to overwrite entries/odds.",
            event_id,
            event_date,
        )
        return {
            "source": "netkeiba",
            "event_id": event_id,
            "event_date": event_date,
            "phase": phase,
            "skipped": True,
            "skipped_reason": "already_finished",
            "races_ingested": 0,
            "entries_ingested": 0,
            "draw_confirmed": True,
            "first_post_time": existing_first_post,
            "odds_statuses": [],
            "odds_meta_by_race": {},
            "past_races_upserted": 0,
            "carry_over_in_yen": carry_in,
        }

    # Guard 2: Never overwrite if WIN1 post time already passed (when known from DB or past date)
    if phase != "sunday_result" and existing_first_post and is_event_post_time_passed(
        event_date, existing_first_post, now_jst=effective_now
    ):
        logger.warning(
            "LOCKED: Event %s (%s) WIN1 post_time (%s JST) has already passed; skipping overwrite.",
            event_id,
            event_date,
            existing_first_post,
        )
        return {
            "source": "netkeiba",
            "event_id": event_id,
            "event_date": event_date,
            "phase": phase,
            "skipped": True,
            "skipped_reason": "already_started",
            "races_ingested": 0,
            "entries_ingested": 0,
            "draw_confirmed": True,
            "first_post_time": existing_first_post,
            "odds_statuses": [],
            "odds_meta_by_race": {},
            "past_races_upserted": 0,
            "carry_over_in_yen": carry_in,
        }

    # Fetch all 5 shutuba pages first (checking WIN1 post_time before writing anything to SQLite)
    fetched_legs: list[tuple[int, str, dict[str, Any], list[dict[str, Any]], bool, str | None]] = []
    for leg_no, rid in enumerate(race_ids, start=1):
        if delay > 0:
            time.sleep(delay)
        sh_url = f"{NETKEIBA_RACE_BASE}/race/shutuba.html?race_id={rid}"
        r_sh = sess.get(sh_url, timeout=15)
        r_sh.raise_for_status()
        race, entries, draw_confirmed = parse_netkeiba_shutuba(
            _decode_netkeiba(r_sh.content),
            race_id=rid,
            race_date=event_date,
        )
        post_time = race.pop("post_time", None)

        # Guard 2b: Check WIN1 post_time freshly parsed from shutuba.html BEFORE writing DB
        if leg_no == 1 and phase != "sunday_result" and is_event_post_time_passed(
            event_date, post_time, now_jst=effective_now
        ):
            logger.warning(
                "LOCKED: Event %s (%s) WIN1 post_time (%s JST) has already passed; aborting DB update.",
                event_id,
                event_date,
                post_time or "14:30",
            )
            return {
                "source": "netkeiba",
                "event_id": event_id,
                "event_date": event_date,
                "phase": phase,
                "skipped": True,
                "skipped_reason": "already_started",
                "races_ingested": 0,
                "entries_ingested": 0,
                "draw_confirmed": draw_confirmed,
                "first_post_time": post_time,
                "odds_statuses": [],
                "odds_meta_by_race": {},
                "past_races_upserted": 0,
                "carry_over_in_yen": carry_in,
            }
        fetched_legs.append((leg_no, rid, race, entries, draw_confirmed, post_time))

    repo.upsert_win5_event(
        {
            "event_id": event_id,
            "event_date": event_date,
            "carry_over_in_yen": carry_in,
            "status": existing_status or "upcoming",
        }
    )

    legs_rows: list[dict[str, Any]] = []
    total_entries = 0
    odds_statuses: list[str] = []
    odds_meta_by_race: dict[str, dict[str, Any]] = {}
    draw_flags: list[bool] = []
    past_races_added = 0
    first_post_time: str | None = None

    for leg_no, rid, race, entries, draw_confirmed, post_time in fetched_legs:
        if leg_no == 1:
            first_post_time = post_time
        draw_flags.append(draw_confirmed)

        # Snapshot existing DB odds so a transient API miss never wipes prior real odds
        prev_odds_map = repo.get_race_entry_odds(rid)

        if delay > 0:
            time.sleep(delay)
        od_status, od_map, official_dt = _fetch_race_odds_with_retry(sess, rid, delay_sec=delay)
        valid_api_odds = sum(1 for v in od_map.values() if v.get("win_odds") is not None)
        if valid_api_odds > 0:
            odds_statuses.append(od_status)
            for e in entries:
                if e.get("finish_status") in ("取消", "除外"):
                    continue
                od = od_map.get(int(e["horse_no"]))
                if od:
                    if od["win_odds"] is not None:
                        e["win_odds"] = od["win_odds"]
                    if od["place_odds_min"] is not None:
                        e["place_odds_min"] = od["place_odds_min"]
                    if od["place_odds_max"] is not None:
                        e["place_odds_max"] = od["place_odds_max"]
                    if od["popularity"] is not None:
                        e["popularity"] = od["popularity"]
            race_odds_status = od_status
        elif prev_odds_map:
            logger.warning("Odds API returned empty for %s; preserving %d previously stored odds.", rid, len(prev_odds_map))
            for e in entries:
                if e.get("finish_status") in ("取消", "除外"):
                    continue
                hid = str(e.get("horse_id") or "")
                prev = prev_odds_map.get(hid) if hid else None
                if prev and e.get("win_odds") is None:
                    e["win_odds"] = prev["win_odds"]
                    e["place_odds_min"] = prev["place_odds_min"]
                    e["place_odds_max"] = prev["place_odds_max"]
                    e["popularity"] = prev["popularity"]
            race_odds_status = "cached"
            odds_statuses.append("cached")
        else:
            race_odds_status = "unavailable"
            odds_statuses.append("unavailable")

        odds_meta_by_race[rid] = {
            "odds_status": race_odds_status,
            "official_datetime": official_dt,
            "valid_odds_count": sum(1 for e in entries if e.get("win_odds") is not None),
        }

        repo.upsert_race(race)
        # Replace upcoming entries cleanly so pre-draw temp horse_nos never collide with post-draw
        if existing_status != "finished":
            repo.replace_race_entries(rid, entries)
        else:
            repo.upsert_entries(entries)
        total_entries += len(entries)

        legs_rows.append(
            {
                "event_id": event_id,
                "leg_no": leg_no,
                "race_id": rid,
                "post_time": post_time,
            }
        )

        # Fetch past 5 races for all runners from shutuba_past.html (single fast HTTP request!)
        if fetch_past_races:
            if delay > 0:
                time.sleep(delay)
            try:
                rp = sess.get(f"{NETKEIBA_RACE_BASE}/race/shutuba_past.html?race_id={rid}", timeout=15)
                if rp.status_code == 200:
                    past_map = parse_netkeiba_shutuba_past(_decode_netkeiba(rp.content))
                    batch = [
                        (hid, None, None, None, None, p_list)
                        for hid, p_list in past_map.items()
                        if p_list
                    ]
                    if batch:
                        repo.upsert_horse_profiles_batch(batch)
                        past_races_added += sum(len(x[5]) for x in batch)
            except Exception as exc:
                logger.warning("Failed fetching shutuba_past for %s: %s", rid, exc)

    repo.upsert_win5_legs(legs_rows)

    return {
        "source": "netkeiba",
        "event_id": event_id,
        "event_date": event_date,
        "phase": phase,
        "skipped": False,
        "skipped_reason": None,
        "races_ingested": len(legs_rows),
        "entries_ingested": total_entries,
        "draw_confirmed": all(draw_flags) if draw_flags else False,
        "first_post_time": first_post_time,
        "odds_statuses": sorted(set(odds_statuses)),
        "odds_meta_by_race": odds_meta_by_race,
        "past_races_upserted": past_races_added,
        "carry_over_in_yen": carry_in,
    }
