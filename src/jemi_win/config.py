"""Central configuration and domain constants for jemi_win."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

# Timezone & dynamic year range defaults
JST = timezone(timedelta(hours=9))
DEFAULT_START_YEAR = 2025


def get_default_target_years(
    now_jst: datetime | None = None,
    start_year: int = DEFAULT_START_YEAR,
) -> list[int]:
    """Return inclusive year range `[start_year .. current_year_jst]` for WIN5 ingestion."""
    if now_jst is None:
        dt_jst = datetime.now(JST)
    elif now_jst.tzinfo is None:
        dt_jst = now_jst.replace(tzinfo=JST)
    else:
        dt_jst = now_jst.astimezone(JST)
    end_year = max(start_year, dt_jst.year)
    return list(range(start_year, end_year + 1))


# Repository paths
PACKAGE_DIR = Path(__file__).resolve().parent
SRC_DIR = PACKAGE_DIR.parent
REPO_ROOT = SRC_DIR.parent
DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = DATA_DIR / "reports"
DEFAULT_DB_PATH = DATA_DIR / "jemi_win.db"
DEFAULT_DB_GZ_PATH = DATA_DIR / "jemi_win.db.gz"

# JRA WIN5 official rules & payout mathematics
WIN5_NUM_LEGS = 5
WIN5_UNIT_YEN = 100
WIN5_PAYOUT_RATE = 0.70  # 70% return pool (JRA WIN5 statutory payout ratio)
WIN5_MAX_PAYOUT_YEN = 600_000_000  # 600M yen cap per 100-yen ticket
DEFAULT_EXPECTED_TICKETS = 6_500_000  # Fallback pool size when live sales unavailable

# Budget & optimizer defaults
DEFAULT_BUDGET_YEN = 3_200  # Standard 32 tickets (3,200 yen)
MIN_BUDGET_YEN = 1_000
MAX_BUDGET_YEN = 20_000
MAX_PICKS_PER_LEG = 8

# OOS-calibrated model & Ver.2.1 blending defaults (110-event walk-forward benchmark)
DEFAULT_CALIBRATION_METHOD = "temperature"
DEFAULT_VER21_WEIGHT = 0.10
DEFAULT_VER21_WEIGHT_PRE_DRAW = 0.35
DEFAULT_VER21_SOFTMAX_TEMP = 10.5

# Entropy / chaos classification thresholds (normalized Shannon entropy in [0, 1])
CHAOS_SOLID_MAX_NORM_ENTROPY = 0.68
CHAOS_SOLID_MIN_TOP1_PROB = 0.34
CHAOS_CHAOTIC_MIN_NORM_ENTROPY = 0.84
CHAOS_CHAOTIC_MAX_TOP1_PROB = 0.22

# JRA scraping settings (polite pacing)
JRA_BASE_URL = "https://www.jra.go.jp"
JRA_TIMEOUT_SEC = 20
JRA_REQUEST_DELAY_SEC = 0.08
JRA_MAX_WORKERS = 6
JRA_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

# Race class hierarchy (higher = stronger class)
RACE_CLASS_RANK_MAP: dict[str, int] = {
    "新馬": 1,
    "未勝利": 2,
    "1勝クラス": 3,
    "500万下": 3,
    "2勝クラス": 4,
    "1000万下": 4,
    "3勝クラス": 5,
    "1600万下": 5,
    "オープン": 6,
    "リステッド": 7,
    "L": 7,
    "GIII": 8,
    "G3": 8,
    "GII": 9,
    "G2": 9,
    "GI": 10,
    "G1": 10,
}

# Venue code mapping (JRA official 2-digit codes)
VENUE_NAME_TO_CODE: dict[str, str] = {
    "札幌": "01",
    "函館": "02",
    "福島": "03",
    "新潟": "04",
    "東京": "05",
    "中山": "06",
    "中京": "07",
    "京都": "08",
    "阪神": "09",
    "小倉": "10",
}
