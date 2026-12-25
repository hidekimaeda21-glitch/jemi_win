"""1st-place (WIN) specialized LightGBM model with OOF calibration and SHAP explanations."""

from __future__ import annotations

from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from jemi_win.config import DEFAULT_CALIBRATION_METHOD
from jemi_win.features.win_features import FEATURE_COLUMNS, FUNDAMENTAL_FEATURE_COLUMNS
from jemi_win.model.calibration import RaceWinCalibrator

FEATURE_JP_LABELS: dict[str, str] = {
    "horse_career_starts": "通算出走数（経験値）",
    "horse_career_wins": "通算勝利数",
    "horse_win_conversion_index": "勝ち切り指数（1着/3着内率）",
    "horse_win_rate": "通算1着率",
    "horse_place_rate": "通算複勝率（3着内率）",
    "horse_recent3_win_rate": "直近3走1着率",
    "horse_recent5_win_rate": "直近5走1着率",
    "horse_recent5_win_conversion": "直近5走の勝ち切り力",
    "horse_win_streak": "連勝勢い",
    "horse_last_was_win": "前走1着勢い",
    "horse_last_finish_pct": "前走着順パーセンタイル",
    "horse_last_pop_overperf": "前走人気比パフォーマンス",
    "horse_surface_win_rate": "同馬場（芝/ダ）1着率",
    "horse_surface_win_conversion": "同馬場の勝ち切り力",
    "horse_venue_win_rate": "同コース1着率",
    "horse_dist_band_win_rate": "同距離帯1着率",
    "horse_going_win_rate": "馬場適性（良/道悪）",
    "horse_best_past_rating": "過去最高レーティング",
    "horse_last_past_rating": "前走レーティング",
    "horse_rating_missing": "レーティング欠損フラグ",
    "horse_dist_change": "前走からの距離増減",
    "horse_second_third_rate": "2〜3着善戦率（勝ち切れなさ）",
    "jockey_win_rate": "騎手1着率",
    "jockey_win_conversion": "騎手1着勝負度",
    "jockey_venue_win_rate": "騎手コース1着率",
    "jockey_stakes_win_rate": "騎手OP/重賞1着率",
    "trainer_win_rate": "調教師1着率",
    "trainer_win_conversion": "調教師1着勝負度",
    "jockey_continuity": "騎手継続騎乗",
    "pace_front_advantage": "展開・逃げ切り適性",
    "pace_closer_advantage": "展開・差し切り適性",
    "race_front_runner_count": "想定先行勢頭数",
    "race_front_runner_ratio": "想定先行勢比率",
    "horse_prior_early_pos_pct": "先行力（過去コーナー位置）",
    "horse_prior_closing_gain": "捲り・差し切り力",
    "horse_prior_last3f_rank_pct": "上がり3F切れ味",
    "market_implied_prob": "市場単勝支持率",
    "log_win_odds": "単勝オッズ評価",
    "win_to_place_odds_ratio": "単勝/複勝オッズ比（勝ち切り支持）",
    "odds_rank_pct": "人気順パーセンタイル",
    "log_odds_gap_to_fav": "1番人気とのオッズ差",
    "field_size": "出走頭数",
    "distance": "競走距離（m）",
    "is_turf": "芝レースフラグ",
    "is_handicap": "ハンデ戦フラグ",
    "is_soft_going": "道悪馬場フラグ",
    "race_class_rank": "レースクラス階層",
    "prize_1st_man": "1着賞金（万円）",
    "bracket_pct": "枠番相対位置",
    "horse_no_pct": "馬番相対位置",
    "age": "馬齢",
    "is_mare": "牝馬フラグ",
    "is_gelding": "せん馬フラグ",
    "burden_weight": "負担重量（斤量）",
    "horse_weight": "馬体重（kg）",
    "horse_weight_diff": "馬体重増減（kg）",
    "horse_win_rate_z": "レース内1着率相対値",
    "horse_win_conversion_z": "レース内勝ち切り指数相対値",
    "horse_recent5_win_rate_z": "レース内近走勝率相対値",
    "jockey_win_rate_z": "レース内騎手勝率相対値",
    "horse_best_past_rating_z": "レース内最高レーティング相対値",
    "burden_diff_from_mean": "斤量有利不利",
    "horse_days_since_last": "ローテーション（休養間隔）",
}


class WinLightGBMModel:
    """1st-place specialized LightGBM + temporal OOF race calibrator.

    Strictly predicts binary target `y = 1` if finish_pos == 1 else `0`.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        calibration_method: Literal["platt", "isotonic", "temperature"] = DEFAULT_CALIBRATION_METHOD,
        use_market_blend: bool = True,
        random_state: int = 42,
        lgb_params: dict[str, Any] | None = None,
    ) -> None:
        if feature_cols is not None:
            self.feature_cols = list(feature_cols)
        else:
            self.feature_cols = list(FUNDAMENTAL_FEATURE_COLUMNS if use_market_blend else FEATURE_COLUMNS)
        self.calibration_method = calibration_method
        self.use_market_blend = use_market_blend
        self.random_state = random_state

        default_params: dict[str, Any] = {
            "objective": "binary",
            "metric": "binary_logloss",
            "boosting_type": "gbdt",
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 2.0,
            "reg_lambda": 5.0,
            "n_estimators": 300,
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": 4,
        }
        if lgb_params:
            default_params.update(lgb_params)
        self.lgb_params = default_params

        self.booster_: lgb.LGBMClassifier | None = None
        self.calibrator_: RaceWinCalibrator | None = None
        self._fitted: bool = False

    def _prepare_X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_cols].copy()
        for col in self.feature_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        return X

    def fit(self, train_df: pd.DataFrame) -> "WinLightGBMModel":
        """Fit LightGBM strictly on past races and calibrate on held-out temporal tail.

        To avoid calibrating on in-sample predictions, we split `train_df`
        chronologically into ~75% inner-train and ~25% calibration fold, fit
        the calibrator strictly out-of-fold, then refit the final booster on
        100% of `train_df` using the tuned iteration count.
        """
        df = train_df.sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
        unique_dates = sorted(df["race_date"].unique().tolist())

        # Temporal calibration split (strictly future dates within training window)
        if len(unique_dates) >= 8:
            split_idx = max(4, int(len(unique_dates) * 0.75))
            cal_dates = set(unique_dates[split_idx:])
            inner_tr = df[~df["race_date"].isin(cal_dates)]
            inner_cal = df[df["race_date"].isin(cal_dates)]
        else:
            # Small dataset fallback: split by unique race_id so no single race is torn across folds
            ordered_races = df["race_id"].drop_duplicates().tolist()
            if len(ordered_races) >= 2:
                split_r = max(1, min(len(ordered_races) - 1, int(len(ordered_races) * 0.7)))
                cal_races = set(ordered_races[split_r:])
                inner_tr = df[~df["race_id"].isin(cal_races)]
                inner_cal = df[df["race_id"].isin(cal_races)]
            else:
                split_row = max(1, min(len(df) - 1, int(len(df) * 0.7)))
                inner_tr = df.iloc[:split_row]
                inner_cal = df.iloc[split_row:]

        X_tr = self._prepare_X(inner_tr)
        y_tr = inner_tr["target_win"].to_numpy(dtype=int)
        X_cal = self._prepare_X(inner_cal)
        y_cal = inner_cal["target_win"].to_numpy(dtype=int)

        # Stage 1: fit inner model with early stopping on calibration fold
        inner_model = lgb.LGBMClassifier(**self.lgb_params)
        try:
            inner_model.fit(
                X_tr,
                y_tr,
                eval_X=X_cal,
                eval_y=y_cal,
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
        except TypeError:
            inner_model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_cal, y_cal)],
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
        best_iter = int(inner_model.best_iteration_ or self.lgb_params["n_estimators"])
        best_iter = max(25, min(best_iter, int(self.lgb_params["n_estimators"])))

        # Stage 2: Fit race-aware calibrator on OOF calibration logits
        cal_logits = inner_model.predict(X_cal, raw_score=True)
        cal_market = (
            inner_cal["market_implied_prob"].to_numpy(dtype=float)
            if "market_implied_prob" in inner_cal.columns
            else None
        )
        calibrator = RaceWinCalibrator(
            method=self.calibration_method,
            use_market_blend=self.use_market_blend,
        )
        calibrator.fit(
            raw_logits=cal_logits,
            y_true=y_cal,
            race_ids=inner_cal["race_id"].to_numpy(),
            market_probs=cal_market,
        )

        # Stage 3: Refit final booster on full training window using best_iter
        final_params = {**self.lgb_params, "n_estimators": best_iter}
        final_model = lgb.LGBMClassifier(**final_params)
        X_all = self._prepare_X(df)
        y_all = df["target_win"].to_numpy(dtype=int)
        final_model.fit(X_all, y_all)

        self.booster_ = final_model
        self.calibrator_ = calibrator
        self._fitted = True
        return self

    def predict_win_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict strictly calibrated, race-normalized 1st-place probabilities summing to 1.0."""
        if not self._fitted or self.booster_ is None or self.calibrator_ is None:
            raise RuntimeError("WinLightGBMModel must be fitted before predict_win_proba().")
        X = self._prepare_X(df)
        raw_logits = self.booster_.predict(X, raw_score=True)
        market_probs = (
            df["market_implied_prob"].to_numpy(dtype=float)
            if "market_implied_prob" in df.columns
            else None
        )
        return self.calibrator_.transform(
            raw_logits=raw_logits,
            race_ids=df["race_id"].to_numpy(),
            market_probs=market_probs,
        )

    def get_feature_importance(self, top_n: int = 20) -> list[dict[str, Any]]:
        if not self._fitted or self.booster_ is None:
            return []
        gains = self.booster_.booster_.feature_importance(importance_type="gain")
        total = float(np.sum(gains)) or 1.0
        pairs = sorted(
            zip(self.feature_cols, gains),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:top_n]
        return [
            {
                "feature": f,
                "label": FEATURE_JP_LABELS.get(f, f),
                "gain": round(float(g), 2),
                "share": round(float(g) / total, 4),
            }
            for f, g in pairs
        ]

    def explain_runners(self, df: pd.DataFrame, top_k: int = 3) -> list[dict[str, Any]]:
        """Compute per-runner SHAP top positive/negative factors for winning 1st place."""
        if not self._fitted or self.booster_ is None or df.empty:
            return []
        import shap

        X = self._prepare_X(df)
        explainer = shap.TreeExplainer(self.booster_)
        shap_vals = explainer.shap_values(X)
        # LightGBM binary SHAP may return list [neg, pos] or 2D array
        if isinstance(shap_vals, list):
            sv = np.asarray(shap_vals[-1], dtype=float)
        else:
            sv = np.asarray(shap_vals, dtype=float)
        if sv.ndim == 3:
            sv = sv[:, :, -1]

        out: list[dict[str, Any]] = []
        for i in range(len(df)):
            row_sv = sv[i]
            pos_idx = np.argsort(-row_sv)[:top_k]
            neg_idx = np.argsort(row_sv)[:top_k]
            positives = [
                {
                    "feature": self.feature_cols[j],
                    "label": FEATURE_JP_LABELS.get(self.feature_cols[j], self.feature_cols[j]),
                    "shap": round(float(row_sv[j]), 4),
                }
                for j in pos_idx
                if row_sv[j] > 0.01
            ]
            negatives = [
                {
                    "feature": self.feature_cols[j],
                    "label": FEATURE_JP_LABELS.get(self.feature_cols[j], self.feature_cols[j]),
                    "shap": round(float(row_sv[j]), 4),
                }
                for j in neg_idx
                if row_sv[j] < -0.01
            ]
            out.append({"positives": positives, "negatives": negatives})
        return out
