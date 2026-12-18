"""Polite, retry-capable HTTP client for official JRA web endpoints."""

from __future__ import annotations

import threading
import time
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from jemi_win.config import (
    JRA_BASE_URL,
    JRA_REQUEST_DELAY_SEC,
    JRA_TIMEOUT_SEC,
    JRA_USER_AGENT,
)


class JRAClient:
    """Thread-safe HTTP client for JRA official pages (CP932 / Shift_JIS decoded)."""

    def __init__(
        self,
        delay_sec: float = JRA_REQUEST_DELAY_SEC,
        timeout_sec: int = JRA_TIMEOUT_SEC,
    ) -> None:
        self.delay_sec = delay_sec
        self.timeout_sec = timeout_sec
        self._lock = threading.Lock()
        self._last_req_ts = 0.0
        self._local = threading.local()

    def _get_session(self) -> requests.Session:
        sess: Optional[requests.Session] = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            retries = Retry(
                total=3,
                backoff_factor=0.6,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=("GET", "POST"),
            )
            adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(
                {
                    "User-Agent": JRA_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "ja,en-US;q=0.8,en;q=0.5",
                }
            )
            self._local.session = sess
        return sess

    def _pace(self) -> None:
        if self.delay_sec <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self.delay_sec - (now - self._last_req_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_req_ts = time.monotonic()

    def get_html(self, path_or_url: str) -> str:
        self._pace()
        url = path_or_url if path_or_url.startswith("http") else f"{JRA_BASE_URL}{path_or_url}"
        resp = self._get_session().get(url, timeout=self.timeout_sec)
        resp.raise_for_status()
        return resp.content.decode("cp932", errors="replace")

    def post_jradb(self, endpoint: str, cname: str) -> str:
        """POST a `cname` parameter to a JRA /JRADB/ endpoint."""
        self._pace()
        url = endpoint if endpoint.startswith("http") else f"{JRA_BASE_URL}{endpoint}"
        resp = self._get_session().post(
            url,
            data={"cname": cname},
            timeout=self.timeout_sec,
        )
        resp.raise_for_status()
        return resp.content.decode("cp932", errors="replace")

    def fetch_win5_year_list(self, cname: str = "pw17hli000000/B3") -> str:
        return self.post_jradb("/JRADB/access5.html", cname)

    def fetch_win5_detail(self, event_cname: str) -> str:
        return self.post_jradb("/JRADB/access5.html", event_cname)

    def fetch_race_result(self, race_cname: str) -> str:
        return self.post_jradb("/JRADB/accessS.html", race_cname)

    def fetch_race_odds(self, odds_cname: str) -> str:
        return self.post_jradb("/JRADB/accessO.html", odds_cname)

    def fetch_horse_profile(self, horse_cname: str) -> str:
        return self.post_jradb("/JRADB/accessU.html", horse_cname)

    def fetch_upcoming_win5_list(self) -> str:
        return self.get_html("/kouza/win5/info/racelist.html")
