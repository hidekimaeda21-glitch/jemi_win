"""1着（勝利）完全特化特徴量エンジニアリング."""

from .win_features import (
    FEATURE_COLUMNS,
    LEAKAGE_FORBIDDEN_COLUMNS,
    build_win_feature_table,
)

__all__ = [
    "FEATURE_COLUMNS",
    "LEAKAGE_FORBIDDEN_COLUMNS",
    "build_win_feature_table",
]
