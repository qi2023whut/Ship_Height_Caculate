# Core/alerting/__init__.py
"""
桥梁超高预警模块

    config.py     配置（净空 / 绝对高度等级 / 联系人）+ JSON 持久化
    evaluator.py  判定与事件生成
"""
from .config import (
    DEFAULT_CLEARANCE_M,
    DEFAULT_LEVEL_RATIOS,
    LEVEL_COLORS_BGR,
    LEVEL_COLOR_PALETTE,
    LEVEL_ORDER,
    AlertContact,
    BridgeAlertConfig,
    default_level_thresholds,
    level_color_bgr,
    level_rank,
)
from .evaluator import (
    OverHeightEvent,
    classify,
    evaluate,
    now_string,
    summarize_events,
)

__all__ = [
    'AlertContact',
    'BridgeAlertConfig',
    'OverHeightEvent',
    'DEFAULT_CLEARANCE_M',
    'DEFAULT_LEVEL_RATIOS',
    'LEVEL_ORDER',
    'LEVEL_COLORS_BGR',
    'LEVEL_COLOR_PALETTE',
    'default_level_thresholds',
    'level_color_bgr',
    'level_rank',
    'classify',
    'evaluate',
    'now_string',
    'summarize_events',
]
