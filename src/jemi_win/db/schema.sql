-- ジェミWIN (jemi_win) SQLite Schema
-- Strictly designed for JRA WIN5 1st-place win prediction, overlay simulation,
-- walk-forward validation, and live tracking without future data leakage.

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

-- 1. WIN5 event-level official data (1 row per WIN5 day)
CREATE TABLE IF NOT EXISTS win5_events (
    event_id TEXT PRIMARY KEY,              -- YYYYMMDD (or YYYYMMDD_N if multi)
    event_date TEXT NOT NULL,               -- YYYY-MM-DD
    event_cname TEXT,                       -- JRA access5.html CNAME token
    carry_over_in_yen INTEGER NOT NULL DEFAULT 0,   -- Carryover brought INTO this event
    carry_over_out_yen INTEGER NOT NULL DEFAULT 0,  -- Carryover rolled OUT to next event
    total_tickets INTEGER,                  -- Official tickets sold
    total_sales_yen INTEGER,                -- Official total sales (total_tickets * 100)
    payout_yen INTEGER,                     -- Official payout per 100 yen (0/NULL if no winner)
    hit_tickets INTEGER,                    -- Number of winning tickets
    hit_combination TEXT,                   -- Winning horse numbers e.g. "13-10-8-10-1"
    status TEXT NOT NULL DEFAULT 'finished', -- 'upcoming' | 'finished'
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_win5_events_date ON win5_events(event_date);

-- 2. Races table (all WIN5 target races + any auxiliary races)
CREATE TABLE IF NOT EXISTS races (
    race_id TEXT PRIMARY KEY,               -- YYYY + venue(2) + kai(2) + day(2) + race_no(2)
    race_date TEXT NOT NULL,                -- YYYY-MM-DD
    venue_code TEXT,                        -- 01..10
    venue_name TEXT NOT NULL,               -- 中山, 東京, 阪神, etc.
    kai INTEGER,
    day INTEGER,
    race_no INTEGER NOT NULL,
    race_name TEXT NOT NULL,
    grade TEXT,                             -- G1, G2, G3, L, OP, 3勝クラス, 2勝クラス, 1勝クラス
    race_class_rank INTEGER,                -- Numeric hierarchy (1..10)
    age_category TEXT,                      -- 3歳以上, 2歳, 3歳, etc.
    weight_rule TEXT,                       -- ハンデ, 別定, 定量, 馬齢
    surface TEXT,                           -- 芝, ダート, 障害
    distance INTEGER,                       -- meters e.g. 1800
    direction TEXT,                         -- 右, 左, 直線
    weather TEXT,                           -- 晴, 曇, 雨, 小雨, 雪
    track_condition TEXT,                   -- 良, 稍重, 重, 不良
    prize_1st_man REAL,                     -- 1st prize in 10,000 yen
    field_size INTEGER,                     -- Number of starters (excluding scratches if known)
    race_cname TEXT,                        -- JRA accessS.html CNAME
    odds_cname TEXT,                        -- JRA accessO.html CNAME
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_races_date ON races(race_date);
CREATE INDEX IF NOT EXISTS idx_races_course ON races(venue_name, surface, distance);

-- 3. Mapping between WIN5 events and their 5 target races (WIN1..WIN5)
CREATE TABLE IF NOT EXISTS win5_legs (
    event_id TEXT NOT NULL,
    leg_no INTEGER NOT NULL CHECK (leg_no BETWEEN 1 AND 5),
    race_id TEXT NOT NULL,
    race_cname TEXT,
    post_time TEXT,                         -- e.g. "14:45"
    winner_horse_no INTEGER,                -- Primary winner horse number
    winner_horse_nos TEXT,                  -- Comma-separated if dead heat (同着)
    winner_horse_name TEXT,
    winner_popularity INTEGER,
    remaining_tickets INTEGER,              -- Official remaining live WIN5 tickets after this leg
    PRIMARY KEY (event_id, leg_no),
    FOREIGN KEY (event_id) REFERENCES win5_events(event_id) ON DELETE CASCADE,
    FOREIGN KEY (race_id) REFERENCES races(race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_win5_legs_race ON win5_legs(race_id);

-- 4. Race entries (1 row per runner in a race)
CREATE TABLE IF NOT EXISTS entries (
    race_id TEXT NOT NULL,
    horse_no INTEGER NOT NULL,
    bracket INTEGER,
    horse_id TEXT,                          -- JRA 10-digit horse ID e.g. 2022105823
    horse_name TEXT NOT NULL,
    horse_cname TEXT,                       -- JRA accessU.html CNAME
    sex TEXT,                               -- 牡, 牝, せん
    age INTEGER,
    burden_weight REAL,                     -- kg e.g. 56.0
    jockey_id TEXT,
    jockey_name TEXT,
    trainer_id TEXT,
    trainer_name TEXT,
    horse_weight INTEGER,                   -- kg e.g. 486
    horse_weight_diff INTEGER,              -- kg e.g. +2
    win_odds REAL,                          -- 単勝オッズ
    place_odds_min REAL,                    -- 複勝下限オッズ
    place_odds_max REAL,                    -- 複勝上限オッズ
    popularity INTEGER,                     -- 単勝人気
    finish_pos INTEGER,                     -- 1..18 (NULL if upcoming, 99 if DNF/scratched)
    finish_status TEXT NOT NULL DEFAULT 'OK', -- 'OK', '取消', '除外', '中止', '失格', 'UPCOMING'
    finish_time_sec REAL,                   -- Post-race ONLY (never used as current-race feature)
    margin_text TEXT,                       -- Post-race ONLY
    corner_positions TEXT,                  -- Post-race ONLY e.g. "7-7-5-6"
    last_3f REAL,                           -- Post-race ONLY
    post_race_rating INTEGER,               -- Post-race ONLY (explicitly excluded from features)
    PRIMARY KEY (race_id, horse_no),
    FOREIGN KEY (race_id) REFERENCES races(race_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_entries_horse ON entries(horse_id);
CREATE INDEX IF NOT EXISTS idx_entries_jockey ON entries(jockey_id);
CREATE INDEX IF NOT EXISTS idx_entries_trainer ON entries(trainer_id);

-- 5. Horse career past races (from JRA accessU.html)
-- Always queried with strict `race_date < target_race_date` to guarantee zero leakage.
CREATE TABLE IF NOT EXISTS horse_past_races (
    horse_id TEXT NOT NULL,
    race_date TEXT NOT NULL,                -- YYYY-MM-DD
    venue_name TEXT,
    race_name TEXT NOT NULL,
    surface TEXT,                           -- 芝, ダート, 障害
    distance INTEGER,
    track_condition TEXT,
    field_size INTEGER,
    popularity INTEGER,
    finish_pos INTEGER,
    jockey_name TEXT,
    burden_weight REAL,
    horse_weight INTEGER,
    finish_time_sec REAL,
    corner_positions TEXT,                  -- Past race corner passing order e.g. "3-3-2-2"
    last_3f REAL,                           -- Past race final 3F time (seconds)
    rating INTEGER,                         -- Past race rating (safe when race_date < target)
    PRIMARY KEY (horse_id, race_date, race_name)
);

CREATE INDEX IF NOT EXISTS idx_horse_past_horse_date ON horse_past_races(horse_id, race_date);

-- 6. Horse fetch tracking (so ingestion is idempotent and resumable)
CREATE TABLE IF NOT EXISTS horses (
    horse_id TEXT PRIMARY KEY,
    horse_name TEXT,
    horse_cname TEXT,
    sire_name TEXT,
    dam_name TEXT,
    history_fetched_at TEXT
);

-- 7. Walk-forward backtest run summaries
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    model_version TEXT NOT NULL,
    budget_yen INTEGER NOT NULL,
    num_events INTEGER NOT NULL,
    metrics_json TEXT NOT NULL              -- Full JSON summary for dashboard consumption
);

-- 8. Per-event walk-forward evaluation log
CREATE TABLE IF NOT EXISTS backtest_event_results (
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    strategy TEXT NOT NULL,                 -- 'uniform' | 'balance' | 'solid' | 'high_payout'
    formation_shape TEXT NOT NULL,          -- e.g. "1x2x4x2x2"
    num_tickets INTEGER NOT NULL,
    cost_yen INTEGER NOT NULL,
    predicted_hit_prob REAL NOT NULL,
    expected_value REAL NOT NULL,
    legs_hit INTEGER NOT NULL,              -- 0..5
    is_win5_hit INTEGER NOT NULL,           -- 0 or 1
    actual_payout_yen INTEGER NOT NULL DEFAULT 0,
    picks_json TEXT NOT NULL,
    PRIMARY KEY (run_id, event_id, strategy),
    FOREIGN KEY (run_id) REFERENCES backtest_runs(run_id) ON DELETE CASCADE
);

-- 9. Live operational betting records (non-destructive merge for Phase 2 Tab 4)
CREATE TABLE IF NOT EXISTS live_records (
    record_id TEXT PRIMARY KEY,             -- "{event_id}:{strategy}"
    event_id TEXT NOT NULL,
    event_date TEXT NOT NULL,
    strategy TEXT NOT NULL,
    formation_shape TEXT NOT NULL,
    num_tickets INTEGER NOT NULL,
    cost_yen INTEGER NOT NULL,
    legs_hit INTEGER,
    is_win5_hit INTEGER,
    payout_yen INTEGER NOT NULL DEFAULT 0,
    dry_run INTEGER NOT NULL DEFAULT 1,
    notes TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
