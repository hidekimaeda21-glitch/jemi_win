# ジェミWIN (`jemi_win`) アーキテクチャ設計書

## 1. システム概要
「ジェミWIN」は JRA の **WIN5（5重勝単勝式）** のみに完全特化した独立システムである。
通常のワイド・3連複予想とは数学的構造が根本的に異なるため、以下の4層でゼロベース設計している。

1. **1着（勝利）完全特化AIモデル (`src/jemi_win/features`, `src/jemi_win/model`)**
   - 目的変数：$y \in \{0, 1\}$（1着＝1、2着以下＝0）。複勝ターゲットは一切使用しない。
   - 「善戦マン（2〜3着は多いが勝ち切れない馬）」と「勝ち切り馬」を分離する専用特徴量（勝ち切り指数 `win_rate / place_rate`、クラス別・コース別1着傾向、騎手1着勝負度、脚質・展開適性など）。
   - LightGBM生スコアをレース内温度付きSoftmaxで合計100%に正規化し、時系列OOF（Out-Of-Fold）を用いて厳密に確率校正（Temperature + Isotonic / Platt + Market-blended calibration）を行う。

2. **WIN5市場歪み（オーバーレイ）＆払戻シミュレータ (`src/jemi_win/market`)**
   - 単勝オッズから控除率を除去して市場支持率 $q_{r,i}$ を推定し、オーバーレイ倍率 $\text{OV}_{r,i} = p_{r,i} / q_{r,i}$ を算出。
   - 5頭組み合わせ $(i_1,\dots,i_5)$ に対し、的中確率 $P_{\text{hit}} = \prod_{r=1}^5 p_{r,i_r}$、市場シェア積 $Q = \prod_{r=1}^5 q_{r,i_r}$、推定払戻金
     $$\hat{R}(i_1,\dots,i_5) = \min\!\left(6\times 10^8,\ \frac{0.70 \times 100 \times N_{\text{tickets}} + \text{CarryOver}}{\max(1,\ N_{\text{tickets}} \cdot Q)}\right)$$
     と WIN5期待値（EV）を算出する。

3. **5レース傾斜配分オプティマイザ (`src/jemi_win/optimizer`)**
   - 各レースの正規化シャノンエントロピー $H_{\text{norm}}$ と上位馬勝率集中度（Top-1 / Top-2 確率）から「鉄板」「標準」「波乱」を自動判定。
   - 動的計画法（DP）により、指定予算（デフォルト 3,200円〜4,800円、UI可変 1,000円〜20,000円）および任意の強制採用（ロック）／強制除外（消し）制約のもとで、3戦略プラン（`balance` / `solid` / `high_payout`）を厳密最適化する。

4. **厳密な時系列ウォークフォワード検証 (`src/jemi_win/backtest`)**
   - 未来データ漏洩（リーク）ゼロの時系列検証（全特徴量は対象レース日より前のデータのみで計算、各フォールドの学習・校正も厳密に過去開催日のみ）。
   - 均等買い（2×2×2×2×2＝32点）と傾斜配分最適化（32点以内）を同一予算・同一開催日で比較監査する。

## 2. ディレクトリ構成

```text
jemi_win/
├── docs/
│   └── architecture.md
├── src/jemi_win/
│   ├── config.py
│   ├── cli.py
│   ├── db/
│   │   ├── schema.sql
│   │   └── repository.py
│   ├── data/
│   │   ├── jra_client.py
│   │   ├── parsers.py
│   │   └── ingest.py
│   ├── features/
│   │   └── win_features.py
│   ├── model/
│   │   ├── calibration.py
│   │   ├── win_model.py
│   │   └── metrics.py
│   ├── market/
│   │   └── overlay.py
│   ├── optimizer/
│   │   ├── entropy.py
│   │   └── formation.py
│   └── backtest/
│       └── walk_forward.py
├── data/
│   ├── jemi_win.db          (ローカル作業DB / .gitignore)
│   ├── jemi_win.db.gz       (圧縮シードDB / GitHub Release db-seed 互換)
│   └── reports/
│       ├── walk_forward_report.json
│       └── walk_forward_report.md
├── tests/
├── scripts/                 (Phase 2: buy_sokupat_jemi_win.py 等)
└── web/                     (Phase 2: React + TypeScript + Vite ダッシュボード)
```

## 3. SQLite データベーススキーマ概要
- `win5_events`: 開催日単位の公式WIN5結果（発売票数、発売金額、払戻金、的中票数、持越/繰越キャリーオーバー）
- `win5_legs`: WIN1〜WIN5 の対象レース紐付け、発走時刻、勝ち馬、各レース後の残り票数
- `races`: 対象レース条件（開催場、距離、芝/ダート、クラス、斤量規定、馬場状態、1着賞金、頭数）
- `entries`: 全出走馬データ（枠・馬番、性齢、斤量、騎手/調教師、馬体重、単勝・複勝オッズ、人気、確定着順・通過順位・上り3F）
- `horse_past_races`: JRA公式馬プロフィールから取得した全過去走履歴（常に `race_date < target_race_date` でフィルタ）
- `horses`: 競走馬マスタ（血統・履歴取得済フラグ）
- `backtest_runs` / `backtest_event_results`: ウォークフォワード検証結果の永続化
- `live_records`: 週次実戦成績の非破壊マージ管理（Phase 2 Tab 4用）
