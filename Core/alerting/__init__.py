# Core/alerting/__init__.py
"""
桥梁超高预警模块

    config.py     配置（净空 / 绝对高度等级 / 联系人 / 邮件参数）+ JSON 持久化
    evaluator.py  判定与事件生成
    notifier.py   邮件通知（SMTP 实际发送）
"""
from .config import (
    DEFAULT_CLEARANCE_M,
    DEFAULT_LEVEL_RATIOS,
    LEVEL_COLORS_BGR,
    LEVEL_COLOR_PALETTE,
    LEVEL_ORDER,
    AlertContact,
    BridgeAlertConfig,
    EmailSettings,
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
from .notifier import (
    MailError,
    build_alert_email,
    collect_recipients,
    send_email,
    send_test_email,
)

__all__ = [
    'AlertContact',
    'BridgeAlertConfig',
    'EmailSettings',
    'OverHeightEvent',
    'MailError',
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
    'build_alert_email',
    'collect_recipients',
    'send_email',
    'send_test_email',
]
