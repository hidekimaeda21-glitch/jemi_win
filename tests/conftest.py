"""Shared deterministic synthetic WIN5 fixtures for fast offline unit tests."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest


@pytest.fixture()
def synthetic_win5_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate a realistic 30-event (150-race) WIN5 dataset with known true win probabilities."""
    rng = np.random.default_rng(2026)
    start_dt = date(2025, 1, 5)

    events_rows = []
    entries_rows = []
    past_rows = []

    horse_pool = [f"2021{i:06d}" for i in range(1, 221)]
    jockey_pool = [f"01{i:03d}" for i in range(1, 21)]
    trainer_pool = [f"02{i:03d}" for i in range(1, 21)]
    venues = ["東京", "中山", "阪神", "京都", "中京"]

    # Intrinsic horse ability & win-conversion propensity
    horse_skill = {h: float(rng.normal(0.0, 1.0)) for h in horse_pool}
    horse_closer = {h: float(rng.uniform(0.1, 0.9)) for h in horse_pool}

    # Pre-seed historical career races in 2024 so every horse has prior history
    for h in horse_pool:
        n_hist = int(rng.integers(4, 12))
        for k in range(n_hist):
            r_dt = date(2024, 1, 10) + timedelta(days=int(k * 25 + rng.integers(0, 10)))
            base_p = 1.0 / (1.0 + np.exp(-horse_skill[h]))
            fpos = 1 if rng.random() < 0.08 + 0.25 * base_p else int(rng.integers(2, 15))
            past_rows.append(
                {
                    "horse_id": h,
                    "race_date": r_dt.isoformat(),
                    "venue_name": venues[k % len(venues)],
                    "race_name": f"過去戦{k+1}",
                    "surface": "芝" if k % 2 == 0 else "ダート",
                    "distance": 1600 if k % 2 == 0 else 1800,
                    "track_condition": "良",
                    "field_size": 14,
                    "popularity": int(np.clip(round(8 - horse_skill[h] * 3 + rng.normal(0, 2)), 1, 14)),
                    "finish_pos": fpos,
                    "jockey_name": f"騎手{jockey_pool[k % len(jockey_pool)]}",
                    "burden_weight": 56.0,
                    "horse_weight": 480,
                    "finish_time_sec": 95.0,
                    "rating": 95 + int(round(horse_skill[h] * 6)),
                }
            )

    for ev_idx in range(30):
        ev_dt = start_dt + timedelta(days=ev_idx * 7)
        ev_date = ev_dt.isoformat()
        ev_id = ev_date.replace("-", "")
        carry_in = 200_000_000 if ev_idx in (10, 22) else 0
        total_tickets = 12_000_000 if carry_in > 0 else 6_000_000

        winning_nos = []
        winning_q_prod = 1.0

        for leg_no in range(1, 6):
            race_id = f"{ev_dt.year}0{(leg_no % 5) + 1}0101{9 + leg_no:02d}{ev_idx:02d}"
            n_runners = 12
            chosen_horses = rng.choice(horse_pool, size=n_runners, replace=False).tolist()
            # Vary chaos across legs: leg 1 solid, leg 3 chaotic
            temp = 0.55 if leg_no == 1 else (1.8 if leg_no == 3 else 1.0)
            raw_strength = np.array([horse_skill[h] for h in chosen_horses]) / temp
            raw_strength -= np.max(raw_strength)
            true_probs = np.exp(raw_strength) / np.sum(np.exp(raw_strength))

            # Market probabilities = noisy version of true probabilities
            mkt_noise = np.exp(rng.normal(0.0, 0.25, size=n_runners))
            mkt_probs = (true_probs * mkt_noise)
            mkt_probs /= np.sum(mkt_probs)
            win_odds = np.round(np.clip(0.80 / mkt_probs, 1.2, 250.0), 1)
            pops = pd.Series(win_odds).rank(method="first").astype(int).tolist()

            winner_idx = int(rng.choice(n_runners, p=true_probs))
            # Build finish order
            other_indices = [i for i in range(n_runners) if i != winner_idx]
            rng.shuffle(other_indices)
            finish_order = {winner_idx: 1}
            for rank_i, idx_r in enumerate(other_indices, start=2):
                finish_order[idx_r] = rank_i

            winning_nos.append(winner_idx + 1)
            winning_q_prod *= float(mkt_probs[winner_idx])

            for i, h in enumerate(chosen_horses):
                pos = finish_order[i]
                jid = jockey_pool[(ev_idx + i) % len(jockey_pool)]
                tid = trainer_pool[(ev_idx + i * 2) % len(trainer_pool)]
                c1 = int(np.clip(round(1 + horse_closer[h] * (n_runners - 1)), 1, n_runners))
                entries_rows.append(
                    {
                        "event_id": ev_id,
                        "event_date": ev_date,
                        "leg_no": leg_no,
                        "post_time": f"15:{leg_no*10:02d}",
                        "leg_winner_horse_no": winner_idx + 1,
                        "leg_winner_horse_nos": str(winner_idx + 1),
                        "remaining_tickets": 1000,
                        "race_id": race_id,
                        "race_date": ev_date,
                        "venue_code": f"0{(leg_no % 5) + 1}",
                        "venue_name": venues[leg_no - 1],
                        "kai": 1,
                        "day": 1,
                        "race_no": 9 + leg_no,
                        "race_name": f"テストWIN{leg_no}特別",
                        "grade": "OP" if leg_no < 5 else "G3",
                        "race_class_rank": 6 if leg_no < 5 else 8,
                        "age_category": "3歳以上",
                        "weight_rule": "ハンデ" if leg_no == 3 else "別定",
                        "surface": "芝" if leg_no % 2 == 1 else "ダート",
                        "distance": 1600 if leg_no % 2 == 1 else 1800,
                        "direction": "右",
                        "weather": "晴",
                        "track_condition": "良",
                        "prize_1st_man": 2400.0,
                        "field_size": n_runners,
                        "horse_no": i + 1,
                        "bracket": (i // 2) + 1,
                        "horse_id": h,
                        "horse_name": f"テスト馬{h[-3:]}",
                        "sex": "牡" if i % 2 == 0 else "牝",
                        "age": 4,
                        "burden_weight": 55.0 + (i % 4),
                        "jockey_id": jid,
                        "jockey_name": f"騎手{jid}",
                        "trainer_id": tid,
                        "trainer_name": f"調教師{tid}",
                        "horse_weight": 480 + (i % 5) * 4,
                        "horse_weight_diff": (i % 3 - 1) * 2,
                        "win_odds": float(win_odds[i]),
                        "place_odds_min": round(max(1.1, float(win_odds[i]) * 0.25), 1),
                        "place_odds_max": round(max(1.3, float(win_odds[i]) * 0.40), 1),
                        "popularity": pops[i],
                        "finish_pos": pos,
                        "finish_status": "OK",
                        "corner_positions": f"{c1}-{c1}-{max(1, c1-1)}-{pos}",
                        "last_3f": round(34.5 + 0.2 * pos, 1),
                    }
                )

        est_hits = max(1, int(round(total_tickets * winning_q_prod)))
        payout = int(min(600_000_000, (0.70 * 100 * total_tickets + carry_in) / est_hits))
        payout = (payout // 10) * 10
        events_rows.append(
            {
                "event_id": ev_id,
                "event_date": ev_date,
                "event_cname": f"pw17hde01{ev_id}1/00",
                "carry_over_in_yen": carry_in,
                "carry_over_out_yen": 0,
                "total_tickets": total_tickets,
                "total_sales_yen": total_tickets * 100,
                "payout_yen": payout,
                "hit_tickets": est_hits,
                "hit_combination": "-".join(str(x) for x in winning_nos),
                "status": "finished",
            }
        )

    return pd.DataFrame(events_rows), pd.DataFrame(entries_rows), pd.DataFrame(past_rows)
