"""Upcoming JRA WIN5 schedule parser for automated Friday/Saturday/Sunday workflows."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from bs4 import BeautifulSoup

from jemi_win.data.jra_client import JRAClient
from jemi_win.data.parsers import parse_jp_date


def parse_upcoming_win5_racelist(html: str) -> list[dict[str, Any]]:
    """Parse JRA `/kouza/win5/info/racelist.html` into upcoming WIN5 event schedules."""
    soup = BeautifulSoup(html, "lxml")
    events: list[dict[str, Any]] = []
    for unit in soup.select(".race_list_unit, table.basic"):
        caption = unit.select_one("caption, h3, h4, .h3, .h4")
        cap_txt = caption.get_text(" ", strip=True) if caption else ""
        ev_date = parse_jp_date(cap_txt)
        if not ev_date:
            continue
        legs: list[dict[str, Any]] = []
        for idx, tr in enumerate(unit.select("tbody tr"), start=1):
            if idx > 5:
                break
            tds = [td.get_text(" ", strip=True) for td in tr.select("th, td")]
            if len(tds) < 3:
                continue
            row_txt = " ".join(tds)
            m_race = re.search(r"(札幌|函館|福島|新潟|東京|中山|中京|京都|阪神|小倉)\s*(\d{1,2})R", row_txt)
            m_time = re.search(r"(\d{1,2})[:時](\d{2})", row_txt)
            legs.append(
                {
                    "leg_no": idx,
                    "venue_name": m_race.group(1) if m_race else "",
                    "race_no": int(m_race.group(2)) if m_race else None,
                    "post_time": f"{int(m_time.group(1)):02d}:{m_time.group(2)}" if m_time else None,
                    "raw_summary": row_txt[:120],
                }
            )
        if len(legs) == 5:
            events.append(
                {
                    "event_id": ev_date.replace("-", ""),
                    "event_date": ev_date,
                    "legs": legs,
                }
            )
    # Deduplicate by event_id
    by_id = {e["event_id"]: e for e in events}
    return sorted(by_id.values(), key=lambda x: x["event_date"])


def fetch_next_scheduled_win5(client: JRAClient | None = None) -> dict[str, Any] | None:
    """Fetch the next upcoming JRA WIN5 schedule on or after today (graceful None on failure)."""
    cli = client or JRAClient()
    try:
        html = cli.fetch_upcoming_win5_list()
    except Exception:
        return None
    upcoming = parse_upcoming_win5_racelist(html)
    today_iso = date.today().isoformat()
    future = [e for e in upcoming if e["event_date"] >= today_iso]
    return future[0] if future else (upcoming[-1] if upcoming else None)
