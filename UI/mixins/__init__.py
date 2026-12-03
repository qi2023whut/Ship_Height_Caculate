# UI/mixins/__init__.py
"""
主窗口功能分组（mixin）

每个 mixin 对应 UI/main_window.py 中的一组方法，
主窗口通过多继承组合它们，避免单文件过长、难以审阅。
"""
from .common import *  # noqa: F401,F403
from .ais_ops import AisOpsMixin
from .database_ops import DatabaseOpsMixin
from .features_ops import FeaturesOpsMixin
from .hardware_ops import HardwareOpsMixin
from .media_ops import MediaOpsMixin
from .result_ops import ResultOpsMixin
from .screen_ops import ScreenOpsMixin
from .ui_builders import UiBuildersMixin
from .view_ops import ViewOpsMixin

__all__ = [
    "AisOpsMixin",
    "DatabaseOpsMixin",
    "FeaturesOpsMixin",
    "HardwareOpsMixin",
    "MediaOpsMixin",
    "ResultOpsMixin",
    "ScreenOpsMixin",
    "UiBuildersMixin",
    "ViewOpsMixin",
]
