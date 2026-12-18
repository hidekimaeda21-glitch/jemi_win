# ジェミWIN (`jemi_win`)

JRA **WIN5（5重勝単勝式）** に完全特化した独立予想エンジン・4タブWebダッシュボード・自動運用＆安全即PAT連携システム。
通常のワイド・3連複予想を流用せず、「5レースすべての1着を当て、かつ高配当の期待値（EV）を最大化する」WIN5特有の数学的構造に特化してゼロから設計されています。

## システム構成（Phase 1 + Phase 2 完了）

1. **1着（勝利）完全特化AIモデル** ([`win_features.py`](src/jemi_win/features/win_features.py), [`win_model.py`](src/jemi_win/model/win_model.py), [`calibration.py`](src/jemi_win/model/calibration.py))
   - 目的変数を `1着=1 / 2着以下=0` に完全特化（複勝予測は不使用）。
   - 善戦マンと勝ち切り馬を分離する「勝ち切り指数（1着÷3着内）」、騎手1着勝負度、過去コーナー通過順位による逃げ切り/差し切り展開適性、レース内Zスコアを **未来データ漏洩ゼロ（`past_race_date < target_race_date`）** で計算。
   - 純粋1着能力LightGBM＋Benter型レース内多項ロジットNLL＋Platt/Isotonic確率校正（全レース勝率合計 100.0000% 厳密保証）＋SHAP根拠抽出。
2. **WIN5市場歪み（オーバーレイ）＆払戻シミュレータ** ([`overlay.py`](src/jemi_win/market/overlay.py))
   - 単勝オッズから控除率除去した市場支持率・オーバーレイ倍率を算出。
   - JRA公式払戻率70%・6億円上限・キャリーオーバー・ポアソン的中票数期待値モデル（公式JRA 108開催比較で対数相関 `r = 0.9787`）。
3. **5レース傾斜配分オプティマイザ** ([`entropy.py`](src/jemi_win/optimizer/entropy.py), [`formation.py`](src/jemi_win/optimizer/formation.py), [`win5Optimizer.ts`](web/src/lib/win5Optimizer.ts))
   - シャノンエントロピー＋上位集中度で各レースを「鉄板／標準／波乱」に自動分類。
   - 動的計画法（DP）により予算上限（標準 **3,200円**、1,000〜20,000円可変）および強制採用（ロック）／強制除外（消し）制約下で **①バランス最適化／②堅実・的中優先／③高配当・一撃狙い** の3プランを同時生成。
4. **4タブ Webダッシュボード（React + TypeScript + Vite → `docs/` GitHub Pages出力）**
   - **① WIN5司令室**: 5レース俯瞰・3戦略切替・予算スライダー＆クイックプリセット（1,600 / 3,200 / 4,800 / 10,000円）・ブラウザ上リアルタイムDP再計算（ロック／消し対応）。
   - **② レース別・勝ち切り詳細分析**: 全出走馬ソート表・4レーン脚質展開マップ・SHAPプラス／マイナス根拠バー。
   - **③ バックテスト & モデル監査**: 110開催日ウォークフォワード検証（均等買い vs 傾斜配分比較表、キャリブレーション曲線SVG、払戻シミュレータ監査、開催日別履歴）。
   - **④ 実戦成績・収支管理**: 非破壊マージ蓄積（`live_records`）・累計収支推移グラフ・累計リセット＆日付指定復元・JSONバックアップ。
5. **GitHub Actions 自動運用 & 安全即PATスクリプト**
   - [`.github/workflows/win5_pipeline.yml`](.github/workflows/win5_pipeline.yml): 金曜夕（枠順確定）・土曜夜（前日予想）・日曜13:40（直前最終）・日曜夜（結果取得＆シードDB更新）＋手動実行対応。
   - [`scripts/buy_sokupat_jemi_win.py`](scripts/buy_sokupat_jemi_win.py): デフォルト `DRY_RUN = True`（安全停止）、`MAX_WIN5_YEN` 上限ロック、開催日単位の二重購入防止キー（SHA-256 idempotency lock）実装済。

## クイックスタート

```bash
# 1. Python環境構築
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. 圧縮シードDBからSQLiteを復元
.venv/bin/jemi-win db-unpack --src jemi_win_seed.db.gz

# 3. 予想JSON出力 & バックテスト
.venv/bin/jemi-win export-web --budget 3200 --phase sunday_final
.venv/bin/jemi-win backtest --budget 3200

# 4. 即PATドライラン安全検算（実発注なし）
.venv/bin/python scripts/buy_sokupat_jemi_win.py --plan balance --budget 3200

# 5. Webダッシュボード ビルド（docs/ 出力）
npm --prefix web ci
npm --prefix web run lint
npm --prefix web run build

# 6. 自動テスト（全30件）
.venv/bin/pytest
```

## GitHub 新規リポジトリ（`jemi_win`）への反映手順

```bash
# 1. ZIPを展開し、新規リポジトリ jemi_win へプッシュ
unzip jemi_win_package.zip -d jemi_win
cd jemi_win
git init -b main && git add -A && git commit -m "Initial release: ジェミWIN (Phase 1 + Phase 2)"
git remote add origin https://github.com/<your-account>/jemi_win.git
git push -u origin main

# 2. GitHub Release (db-seed) に圧縮シードDBをアップロード
gh release create db-seed ../jemi_win_seed.db.gz \
  --title "ジェミWIN SQLite シードDB (db-seed)" \
  --notes "2025〜2026年 JRA WIN5公式データ＋馬別過去走履歴 (156開催日 / 780レース)"

# 3. GitHub リポジトリ Settings > Pages で Source を "Deploy from a branch" -> "main" / "/docs" に設定
```

詳細アーキテクチャは [`ARCHITECTURE.md`](ARCHITECTURE.md) を参照してください。
