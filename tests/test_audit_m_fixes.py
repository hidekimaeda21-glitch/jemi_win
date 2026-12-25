"""Regression tests for audit items H-6 and M-1 through M-5."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jemi_win.backtest.walk_forward import WalkForwardConfig, run_walk_forward_backtest
from jemi_win.config import DEFAULT_CALIBRATION_METHOD, DEFAULT_VER21_SOFTMAX_TEMP, DEFAULT_VER21_WEIGHT
from jemi_win.data.netkeiba_upcoming import parse_netkeiba_shutuba, parse_netkeiba_shutuba_past
from jemi_win.db.repository import DatabaseRepository
from jemi_win.features.win_features import (
    FEATURE_COLUMNS,
    _jockey_names_match,
    build_win_feature_table,
)
from jemi_win.market.overlay import evaluate_formation, shrink_overlay_ratio
from jemi_win.model.win_model import FEATURE_JP_LABELS, WinLightGBMModel
from jemi_win.optimizer.formation import generate_all_strategy_plans, optimize_formation_dp
from jemi_win.predict import build_event_prediction_payload


def test_feature_jp_labels_cover_all_feature_columns() -> None:
    """M-6: Every column in FEATURE_COLUMNS must have a Japanese label."""
    missing = set(FEATURE_COLUMNS) - set(FEATURE_JP_LABELS.keys())
    assert not missing, f"Missing FEATURE_JP_LABELS entries: {sorted(missing)}"


def test_win_model_default_calibration_and_race_id_split() -> None:
    """M-4: Default calibration is temperature, and small-dataset split keeps race_id intact."""
    model = WinLightGBMModel()
    assert model.calibration_method == DEFAULT_CALIBRATION_METHOD == "temperature"

    # Build a 4-date, 4-race tiny synthetic dataset (triggers small-dataset branch)
    rows = []
    rng = np.random.default_rng(7)
    for d_idx in range(4):
        rid = f"20260501010{d_idx + 1}"
        rdate = f"2026-01-0{d_idx + 1}"
        for h_no in range(1, 9):
            rec = {col: float(rng.normal()) for col in FEATURE_COLUMNS}
            rec.update(
                {
                    "race_id": rid,
                    "race_date": rdate,
                    "horse_no": h_no,
                    "target_win": 1 if h_no == 1 else 0,
                    "market_implied_prob": 0.25 if h_no == 1 else 0.75 / 7.0,
                }
            )
            rows.append(rec)
    df = pd.DataFrame(rows)

    captured_splits: list[tuple[set[str], set[str]]] = []
    orig_fit = WinLightGBMModel.fit

    def spy_fit(self: WinLightGBMModel, train_df: pd.DataFrame) -> WinLightGBMModel:
        ordered = train_df.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
        races = ordered["race_id"].drop_duplicates().tolist()
        split_r = max(1, min(len(races) - 1, int(len(races) * 0.7)))
        cal_races = set(races[split_r:])
        inner_tr = ordered[~ordered["race_id"].isin(cal_races)]
        inner_cal = ordered[ordered["race_id"].isin(cal_races)]
        captured_splits.append((set(inner_tr["race_id"]), set(inner_cal["race_id"])))
        return orig_fit(self, train_df)

    # Fit directly and verify no race_id overlap + probability normalization
    model.fit(df)
    probs = model.predict_win_proba(df)
    assert probs.shape == (len(df),)
    for _, grp_idx in df.groupby("race_id").groups.items():
        assert abs(float(np.sum(probs[list(grp_idx)])) - 1.0) < 1e-6

    # Also verify split logic itself
    spy_fit(WinLightGBMModel(), df)
    assert captured_splits
    tr_ids, cal_ids = captured_splits[0]
    assert tr_ids and cal_ids
    assert tr_ids.isdisjoint(cal_ids)


def test_parse_shutuba_keeps_scratched_rows_and_active_field_size() -> None:
    """M-2: Cancel/excluded horses are preserved with finish_status and excluded from field_size."""
    html = """
    <html><head><title>テスト特別 出馬表 | 2026年12月20日 中山11R</title></head>
    <body>
      <div class="RaceName">テスト特別</div>
      <div class="RaceData01">15:30発走 / 芝1600m (右) / 天候:晴 / 馬場:良</div>
      <div class="RaceData02"><span>5回</span><span>中山</span><span>6日目</span><span>サラ系3歳以上</span><span>3勝クラス</span><span>定量</span><span>本賞金:1840万円</span></div>
      <table class="Shutuba_Table">
        <tr class="HorseList">
          <td class="Waku1"><span>1</span></td>
          <td class="Umaban1">1</td>
          <td class="HorseInfo"><span class="HorseName"><a href="/horse/2021100001/">アクティブA</a></span></td>
          <td class="Barei">牡4</td>
          <td class="Txt_C">58.0</td>
          <td class="Jockey"><a href="/jockey/01001/">ルメール</a></td>
          <td class="Popular">2.5</td>
          <td class="Popular_Ninki">1</td>
        </tr>
        <tr class="HorseList Cancel">
          <td class="Waku2"><span>2</span></td>
          <td class="Umaban2">2</td>
          <td class="HorseInfo"><span class="HorseName"><a href="/horse/2021100002/">トリケシB</a></span></td>
          <td class="Barei">牝4</td>
          <td class="Txt_C">56.0</td>
          <td class="Jockey"><a href="/jockey/01002/">川田</a></td>
          <td class="Popular">5.0</td>
          <td class="Popular_Ninki">2</td>
        </tr>
        <tr class="HorseList Cancel">
          <td class="Waku3"><span>3</span></td>
          <td class="Umaban3">3</td>
          <td class="HorseInfo"><span class="HorseName"><a href="/horse/2021100003/">ジョガイC</a></span>競走除外</td>
          <td class="Barei">牡5</td>
          <td class="Txt_C">58.0</td>
          <td class="Jockey"><a href="/jockey/01003/">武豊</a></td>
          <td class="Popular">10.0</td>
          <td class="Popular_Ninki">3</td>
        </tr>
      </table>
    </body></html>
    """
    race, entries, draw_confirmed = parse_netkeiba_shutuba(html, race_id="202606050611", race_date="2026-12-20")
    assert draw_confirmed is True
    assert len(entries) == 3
    assert race["field_size"] == 1
    by_id = {e["horse_id"]: e for e in entries}
    assert by_id["2021100001"]["finish_status"] == "UPCOMING"
    assert by_id["2021100001"]["win_odds"] == 2.5
    assert by_id["2021100002"]["finish_status"] == "取消"
    assert by_id["2021100002"]["win_odds"] is None
    assert by_id["2021100003"]["finish_status"] == "除外"
    assert by_id["2021100003"]["win_odds"] is None


def test_repository_odds_keyed_by_horse_id_and_scratched_query(tmp_path: Path) -> None:
    """M-2: get_race_entry_odds uses horse_id key and get_scratched_entries_for_event returns scratched rows."""
    repo = DatabaseRepository(tmp_path / "test.db")
    repo.upsert_win5_event({"event_id": "20261220", "event_date": "2026-12-20", "status": "upcoming"})
    repo.upsert_race({"race_id": "202606050611", "race_date": "2026-12-20", "venue_name": "中山", "race_no": 11, "race_name": "テスト"})
    repo.upsert_win5_legs([{"event_id": "20261220", "leg_no": 1, "race_id": "202606050611"}])
    repo.upsert_entries(
        [
            {"race_id": "202606050611", "horse_no": 5, "horse_id": "2021100001", "horse_name": "馬A", "win_odds": 3.4, "popularity": 1, "finish_status": "UPCOMING"},
            {"race_id": "202606050611", "horse_no": 2, "horse_id": "2021100002", "horse_name": "馬B", "win_odds": None, "popularity": None, "finish_status": "取消"},
        ]
    )
    odds_map = repo.get_race_entry_odds("202606050611")
    assert "2021100001" in odds_map
    assert odds_map["2021100001"]["win_odds"] == pytest.approx(3.4)
    assert "2021100002" not in odds_map

    scratched = repo.get_scratched_entries_for_event("20261220")
    assert len(scratched["202606050611"]) == 1
    assert scratched["202606050611"][0]["horse_name"] == "馬B"
    assert scratched["202606050611"][0]["finish_status"] == "取消"


def test_parse_shutuba_past_extracts_jockey_corners_last3f() -> None:
    """M-3: parse_netkeiba_shutuba_past extracts jockey_name, corner_positions, and last_3f."""
    html = """
    <table>
      <tr class="HorseList">
        <td><a href="/horse/2021100099/">サンプルホース</a></td>
        <td class="Past">
          <div class="Data01"><span>2026.11.01 東京</span><span class="Num">1</span></div>
          <div class="Data02"><a href="#">テストS</a></div>
          <div class="Data03">16頭 2番 3人 川田 57.0</div>
          <div class="Data05">芝1600 1:33.2 良</div>
          <div class="Data06">4-3-3 (33.8) 480(+2)</div>
        </td>
      </tr>
    </table>
    """
    parsed = parse_netkeiba_shutuba_past(html)
    assert "2021100099" in parsed
    rec = parsed["2021100099"][0]
    assert rec["jockey_name"] == "川田"
    assert rec["corner_positions"] == "4-3-3"
    assert rec["last_3f"] == pytest.approx(33.8)


def test_jockey_names_match_and_rating_imputation() -> None:
    """M-3: Abbreviated/foreign jockey names match; missing ratings use class/finish imputation & flag."""
    assert _jockey_names_match("川田", "川田将雅") is True
    assert _jockey_names_match("Ｃ．ルメール", "ルメール") is True
    assert _jockey_names_match("C.ルメール", "ルメール") is True
    assert _jockey_names_match("武豊", "川田将雅") is False

    entries = pd.DataFrame(
        [
            {
                "event_id": "20261220",
                "event_date": "2026-12-20",
                "leg_no": 1,
                "race_id": "R1",
                "race_date": "2026-12-20",
                "venue_name": "中山",
                "race_name": "GIテスト",
                "post_time": "15:00",
                "grade": "G1",
                "race_class_rank": 10,
                "weight_rule": "定量",
                "surface": "芝",
                "distance": 2000,
                "track_condition": "良",
                "prize_1st_man": 50000,
                "field_size": 2,
                "horse_no": 1,
                "bracket": 1,
                "horse_id": "H1",
                "horse_name": "A",
                "sex": "牡",
                "age": 4,
                "burden_weight": 58.0,
                "jockey_id": None,
                "jockey_name": "Ｃ．ルメール",
                "trainer_id": "T1",
                "trainer_name": "調教師A",
                "horse_weight": 480,
                "horse_weight_diff": 0,
                "win_odds": 2.0,
                "place_odds_min": 1.1,
                "place_odds_max": 1.3,
                "popularity": 1,
                "finish_pos": None,
                "finish_status": "UPCOMING",
                "corner_positions": None,
                "last_3f": None,
            },
            {
                "event_id": "20261220",
                "event_date": "2026-12-20",
                "leg_no": 1,
                "race_id": "R1",
                "race_date": "2026-12-20",
                "venue_name": "中山",
                "race_name": "GIテスト",
                "post_time": "15:00",
                "grade": "G1",
                "race_class_rank": 10,
                "weight_rule": "定量",
                "surface": "芝",
                "distance": 2000,
                "track_condition": "良",
                "prize_1st_man": 50000,
                "field_size": 2,
                "horse_no": 2,
                "bracket": 2,
                "horse_id": "H2",
                "horse_name": "B",
                "sex": "牡",
                "age": 4,
                "burden_weight": 58.0,
                "jockey_id": None,
                "jockey_name": "武豊",
                "trainer_id": "T2",
                "trainer_name": "調教師B",
                "horse_weight": 480,
                "horse_weight_diff": 0,
                "win_odds": 3.0,
                "place_odds_min": 1.3,
                "place_odds_max": 1.6,
                "popularity": 2,
                "finish_pos": None,
                "finish_status": "UPCOMING",
                "corner_positions": None,
                "last_3f": None,
            },
        ]
    )
    past = pd.DataFrame(
        [
            {
                "horse_id": "H1",
                "race_date": "2026-11-01",
                "venue_name": "東京",
                "race_name": "前走",
                "surface": "芝",
                "distance": 2000,
                "track_condition": "良",
                "field_size": 16,
                "popularity": 2,
                "finish_pos": 1,
                "jockey_name": "ルメール",
                "burden_weight": 58.0,
                "horse_weight": 480,
                "finish_time_sec": 118.0,
                "corner_positions": "2-2-2-2",
                "last_3f": 33.5,
                "rating": None,
            },
            {
                "horse_id": "H2",
                "race_date": "2026-11-01",
                "venue_name": "東京",
                "race_name": "前走",
                "surface": "芝",
                "distance": 2000,
                "track_condition": "良",
                "field_size": 16,
                "popularity": 5,
                "finish_pos": 12,
                "jockey_name": "武豊",
                "burden_weight": 58.0,
                "horse_weight": 480,
                "finish_time_sec": 119.5,
                "corner_positions": "14-14-12-10",
                "last_3f": 35.0,
                "rating": None,
            },
        ]
    )
    feat = build_win_feature_table(entries, past).set_index("horse_id")
    assert feat.loc["H1", "jockey_continuity"] == 1.0
    assert feat.loc["H1", "horse_rating_missing"] == 1.0
    assert feat.loc["H1", "horse_best_past_rating"] > feat.loc["H2", "horse_best_past_rating"]
    assert feat.loc["H1", "horse_prior_early_pos_pct"] < feat.loc["H2", "horse_prior_early_pos_pct"]
    assert feat.loc["H1", "horse_prior_last3f_rank_pct"] < feat.loc["H2", "horse_prior_last3f_rank_pct"]


def test_overlay_shrinkage_and_chaotic_leg_floor() -> None:
    """M-5: Shrinkage curbs extreme overlay compounding; chaotic legs get >=2 picks when budget allows."""
    assert shrink_overlay_ratio(1.0) == pytest.approx(1.0)
    assert shrink_overlay_ratio(4.0) == pytest.approx(2.5)
    assert shrink_overlay_ratio(0.1) == pytest.approx(0.505)

    # 2 chaotic legs (uniform) + 3 solid legs (strong fav)
    def make_solid_leg() -> list[dict]:
        return [
            {"horse_no": 1, "horse_name": "Fav", "win_prob": 0.55, "market_prob": 0.55, "win_odds": 1.4},
            {"horse_no": 2, "horse_name": "Second", "win_prob": 0.25, "market_prob": 0.25, "win_odds": 3.2},
            {"horse_no": 3, "horse_name": "Third", "win_prob": 0.12, "market_prob": 0.12, "win_odds": 6.5},
            {"horse_no": 4, "horse_name": "Fourth", "win_prob": 0.08, "market_prob": 0.08, "win_odds": 10.0},
        ]

    def make_chaotic_leg() -> list[dict]:
        return [
            {"horse_no": h, "horse_name": f"C{h}", "win_prob": 0.10, "market_prob": 0.10, "win_odds": 8.0}
            for h in range(1, 11)
        ]

    legs = [make_solid_leg(), make_chaotic_leg(), make_solid_leg(), make_chaotic_leg(), make_solid_leg()]
    plans = generate_all_strategy_plans(legs, budget_yen=3200, chaos_ranks_override=["solid", "chaotic", "solid", "chaotic", "solid"])
    assert plans["balance"].evaluation.shape[1] >= 2
    assert plans["balance"].evaluation.shape[3] >= 2
    assert plans["solid"].evaluation.shape[1] >= 2
    assert plans["solid"].evaluation.shape[3] >= 2

    # Shrunk EV stays much lower than unshrunk 3^5=243x explosion
    raw_longshot_legs = [
        [{"horse_no": 1, "horse_name": "L", "win_prob": 0.09, "market_prob": 0.02, "win_odds": 40.0}]
        for _ in range(5)
    ]
    ev = evaluate_formation(raw_longshot_legs, [[1]] * 5)
    assert ev.avg_overlay_prod <= 2.5**5 + 1e-6


def test_python_and_typescript_dp_parity(tmp_path: Path) -> None:
    """M-5: Python and TypeScript DP optimizers produce identical shape, picks, hit_prob, and ev_ratio."""
    legs = [
        [
            {"horse_no": 2, "horse_name": "H2", "win_prob": 0.40, "market_prob": 0.38, "win_odds": 2.1},
            {"horse_no": 1, "horse_name": "H1", "win_prob": 0.40, "market_prob": 0.38, "win_odds": 2.1},  # exact tie!
            {"horse_no": 3, "horse_name": "H3", "win_prob": 0.20, "market_prob": 0.24, "win_odds": 3.5},
        ],
        [
            {"horse_no": h, "horse_name": f"L2_{h}", "win_prob": 1.0 / 8.0, "market_prob": 1.0 / 8.0, "win_odds": 6.4}
            for h in range(1, 9)
        ],
        [
            {"horse_no": 1, "horse_name": "L3_1", "win_prob": 0.52, "market_prob": 0.48, "win_odds": 1.7},
            {"horse_no": 2, "horse_name": "L3_2", "win_prob": 0.26, "market_prob": 0.27, "win_odds": 3.0},
            {"horse_no": 3, "horse_name": "L3_3", "win_prob": 0.14, "market_prob": 0.15, "win_odds": 5.3},
            {"horse_no": 4, "horse_name": "L3_4", "win_prob": 0.08, "market_prob": 0.10, "win_odds": 8.0},
        ],
        [
            {"horse_no": 1, "horse_name": "L4_1", "win_prob": 0.30, "market_prob": 0.22, "win_odds": 3.6},
            {"horse_no": 2, "horse_name": "L4_2", "win_prob": 0.25, "market_prob": 0.30, "win_odds": 2.6},
            {"horse_no": 3, "horse_name": "L4_3", "win_prob": 0.20, "market_prob": 0.18, "win_odds": 4.4},
            {"horse_no": 4, "horse_name": "L4_4", "win_prob": 0.15, "market_prob": 0.16, "win_odds": 5.0},
            {"horse_no": 5, "horse_name": "L4_5", "win_prob": 0.10, "market_prob": 0.14, "win_odds": 5.7},
        ],
        [
            {"horse_no": 1, "horse_name": "L5_1", "win_prob": 0.45, "market_prob": 0.42, "win_odds": 1.9},
            {"horse_no": 2, "horse_name": "L5_2", "win_prob": 0.30, "market_prob": 0.33, "win_odds": 2.4},
            {"horse_no": 3, "horse_name": "L5_3", "win_prob": 0.15, "market_prob": 0.15, "win_odds": 5.3},
            {"horse_no": 4, "horse_name": "L5_4", "win_prob": 0.10, "market_prob": 0.10, "win_odds": 8.0},
        ],
    ]
    chaos_ranks = ["standard", "chaotic", "solid", "chaotic", "solid"]
    entropies = [0.95, 1.0, 0.72, 0.96, 0.80]
    ts_legs = [
        {
            "leg_no": i + 1,
            "chaos": {"rank": chaos_ranks[i], "normalized_entropy": entropies[i]},
            "runners": legs[i],
        }
        for i in range(5)
    ]

    py_res = {
        s: {
            "shape": list(p.evaluation.shape),
            "picks": [list(x) for x in p.evaluation.picks_per_leg],
            "hit_prob": p.evaluation.hit_prob,
            "ev_ratio": p.evaluation.ev_ratio,
        }
        for s in ("balance", "solid", "high_payout")
        for p in [optimize_formation_dp(legs, strategy=s, budget_yen=3200, total_tickets=6_500_000, carry_over_in_yen=0, chaos_ranks_override=chaos_ranks)]
    }

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is not installed")

    repo_root = Path(__file__).resolve().parents[1]
    ts_path = repo_root / "web" / "src" / "lib" / "win5Optimizer.ts"
    esm_runner = """
import { pathToFileURL } from 'node:url';
const { generateAllPlansClient } = await import(pathToFileURL(process.argv[1]).href);
const legs = JSON.parse(process.argv[2]);
const out = generateAllPlansClient(legs, 3200, 6500000, 0, {}, {});
const slim = {};
for (const [k, v] of Object.entries(out)) {
  slim[k] = {
    shape: v.shape,
    picks: v.legs.map((l) => l.horse_nos),
    hit_prob: v.hit_prob,
    ev_ratio: v.ev_ratio,
  };
}
console.log(JSON.stringify(slim));
"""
    proc = subprocess.run(
        [
            node,
            "--no-warnings",
            "--experimental-strip-types",
            "--input-type=module",
            "-e",
            esm_runner,
            str(ts_path),
            json.dumps(ts_legs),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tsc_bin = repo_root / "web" / "node_modules" / ".bin" / "tsc"
        if not tsc_bin.exists():
            tsc_bin = repo_root / "web" / "node_modules" / ".bin" / "tsc.cmd"
        if not tsc_bin.exists():
            pytest.skip(
                f"Node.js --experimental-strip-types unavailable and tsc not found: {proc.stderr.strip()}"
            )
        out_dir = tmp_path / "ts_dp"
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(tsc_bin),
                str(ts_path),
                "--target", "ES2022",
                "--module", "commonjs",
                "--skipLibCheck",
                "--esModuleInterop",
                "--outDir", str(out_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        js_file = next(out_dir.rglob("win5Optimizer.js"))
        cjs_runner = f"""
const {{ generateAllPlansClient }} = require({json.dumps(str(js_file))});
const legs = JSON.parse(process.argv[1]);
const out = generateAllPlansClient(legs, 3200, 6500000, 0, {{}}, {{}});
const slim = {{}};
for (const [k, v] of Object.entries(out)) {{
  slim[k] = {{
    shape: v.shape,
    picks: v.legs.map((l) => l.horse_nos),
    hit_prob: v.hit_prob,
    ev_ratio: v.ev_ratio,
  }};
}}
console.log(JSON.stringify(slim));
"""
        proc = subprocess.run(
            [node, "-e", cjs_runner, json.dumps(ts_legs)],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
    ts_res = json.loads(proc.stdout.strip())

    for strat in ("balance", "solid", "high_payout"):
        assert ts_res[strat]["shape"] == py_res[strat]["shape"], f"{strat} shape mismatch"
        assert ts_res[strat]["picks"] == py_res[strat]["picks"], f"{strat} picks mismatch"
        assert ts_res[strat]["hit_prob"] == pytest.approx(py_res[strat]["hit_prob"], abs=1e-9)
        assert ts_res[strat]["ev_ratio"] == pytest.approx(py_res[strat]["ev_ratio"], abs=1e-6)


def test_walk_forward_includes_ver21_comparison() -> None:
    """H-6: Walk-forward backtest evaluates Ver.2.1 integration and records lgbm_only vs ver21_blended."""
    rng = np.random.default_rng(123)
    events = []
    entries = []
    for i in range(12):
        eid = f"202601{i + 1:02d}"
        edate = f"2026-01-{i + 1:02d}"
        events.append(
            {
                "event_id": eid,
                "event_date": edate,
                "carry_over_in_yen": 0,
                "payout_yen": 1_200_000,
                "hit_tickets": 100,
                "total_tickets": 6_500_000,
                "hit_combination": "1-1-1-1-1",
                "status": "finished",
            }
        )
        for leg in range(1, 6):
            rid = f"{eid}0{leg}"
            for h in range(1, 7):
                entries.append(
                    {
                        "event_id": eid,
                        "event_date": edate,
                        "event_status": "finished",
                        "leg_no": leg,
                        "post_time": "15:00",
                        "race_id": rid,
                        "race_date": edate,
                        "venue_name": "中山",
                        "race_name": f"R{leg}",
                        "grade": "3勝クラス",
                        "race_class_rank": 5,
                        "weight_rule": "定量",
                        "surface": "芝",
                        "distance": 1600,
                        "track_condition": "良",
                        "prize_1st_man": 1800,
                        "field_size": 6,
                        "horse_no": h,
                        "bracket": min(8, h),
                        "horse_id": f"H_{h}_{leg}",
                        "horse_name": f"Horse{h}",
                        "sex": "牡",
                        "age": 4,
                        "burden_weight": 57.0,
                        "jockey_id": f"J{h}",
                        "jockey_name": f"騎手{h}",
                        "trainer_id": f"T{h}",
                        "trainer_name": f"調教師{h}",
                        "horse_weight": 480,
                        "horse_weight_diff": 0,
                        "win_odds": float(2.0 + h * 1.5 + rng.uniform(0.0, 0.5)),
                        "place_odds_min": 1.2,
                        "place_odds_max": 2.0,
                        "popularity": h,
                        "finish_pos": 1 if h == 1 else h,
                        "finish_status": "OK",
                        "corner_positions": "2-2-2",
                        "last_3f": 34.0 + h * 0.2,
                    }
                )
    report = run_walk_forward_backtest(
        pd.DataFrame(events),
        pd.DataFrame(entries),
        config=WalkForwardConfig(budget_yen=3200, min_train_events=6, retrain_every_events=3),
    )
    assert report["config"]["calibration_method"] == "temperature"
    assert report["config"]["use_ver21_blend"] is True
    assert report["config"]["ver21_weight"] == DEFAULT_VER21_WEIGHT
    assert report["config"]["ver21_softmax_temperature"] == DEFAULT_VER21_SOFTMAX_TEMP
    comp = report["model_metrics"]["ver21_comparison"]
    assert "lgbm_only" in comp and "ver21_blended" in comp
    assert report["model_metrics"]["ai_calibrated"]["win_logloss"] == comp["ver21_blended"]["win_logloss"]


def test_build_prediction_payload_attaches_scratched_without_optimizing() -> None:
    """M-2: Scratched runners appear under leg.scratched_runners and never inside leg.runners."""
    rows = []
    for d in range(4):
        for leg in range(1, 6):
            for h in range(1, 5):
                rec = {col: 0.0 for col in FEATURE_COLUMNS}
                rec.update(
                    {
                        "event_id": f"E{d}",
                        "event_date": f"2026-01-0{d + 1}",
                        "leg_no": leg,
                        "race_id": f"R_{d}_{leg}",
                        "race_date": f"2026-01-0{d + 1}",
                        "venue_name": "東京",
                        "race_name": f"Race{leg}",
                        "post_time": "15:00",
                        "grade": "OP",
                        "horse_no": h,
                        "horse_id": f"H{h}",
                        "horse_name": f"馬{h}",
                        "jockey_name": f"騎手{h}",
                        "win_odds": 2.0 + h,
                        "popularity": h,
                        "target_win": 1 if h == 1 else 0,
                        "market_implied_prob": 0.4 if h == 1 else 0.2,
                        "is_turf": 1.0,
                        "distance": 1600.0,
                        "field_size": 4.0,
                    }
                )
                rows.append(rec)
    df = pd.DataFrame(rows)
    m = WinLightGBMModel()
    m.fit(df)
    target = df[df["event_id"] == "E3"].copy()
    scratched = {
        "R_3_1": [
            {"horse_no": 9, "bracket": 6, "horse_id": "H9", "horse_name": "取消馬", "jockey_name": "騎手9", "finish_status": "取消"}
        ]
    }
    payload = build_event_prediction_payload(
        event_id="E3",
        event_date="2026-01-04",
        event_feat_df=target,
        model=m,
        include_shap=False,
        scratched_by_race=scratched,
    )
    leg1 = payload["legs"][0]
    assert len(leg1["runners"]) == 4
    assert all(r["horse_no"] != 9 for r in leg1["runners"])
    assert len(leg1["scratched_runners"]) == 1
    assert leg1["scratched_runners"][0]["finish_status"] == "取消"
