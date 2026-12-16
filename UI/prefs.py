# UI/prefs.py
"""
应用偏好设置（持久化）

企业的交付件不能是"每次启动都要重新点一遍"的那种 demo：
主题、缩放、检测频率、上次打开的目录这些都该记住。

配置存放在用户数据目录下的 ``preferences.json``，
读不到 / 读坏了都退回默认值，**绝不让程序因为配置坏掉而起不来**。
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from Core.utils.app_paths import get_user_data_root

#: 偏好文件名
PREFS_FILENAME = 'preferences.json'

#: 允许的检测频率档位（Hz）
DETECT_HZ_STEPS: List[int] = [1, 2, 5, 10]


@dataclass
class AppPreferences:
    """
    用户偏好

    :param theme: 主题（system / light / dark）
    :param ui_scale: 界面缩放系数
    :param detect_hz: 视频检测频率（Hz）
    :param auto_load_last_dir: 启动时自动回到上次打开的目录
    :param confirm_delete: 删除前弹确认框
    :param autosave_to_db: 测量结果自动写入数据库
    :param record_metric_samples: 采集精度统计样本
    :param last_dir: 上次打开的目录
    :param last_model: 上次选中的检测模型
    :param last_segmentation_model: 上次选中的分割模型
    :param window_geometry: 主窗口几何（编码成字符串保存）
    :param db_path: 数据库文件路径（空 = 默认位置）
    :param logs_dir: 日志目录（空 = 默认位置）
    :param export_dir: 导出目录（空 = 默认位置）
    :param last_ais_csv: 上次使用的 AIS 数据文件（空 = 不预填）
    """

    theme: str = 'system'
    ui_scale: float = 1.0
    detect_hz: int = 1
    auto_load_last_dir: bool = True
    confirm_delete: bool = True
    autosave_to_db: bool = True
    record_metric_samples: bool = True
    last_dir: str = ''
    last_model: str = ''
    last_segmentation_model: str = ''
    window_geometry: str = ''
    db_path: str = ''
    logs_dir: str = ''
    export_dir: str = ''
    last_ais_csv: str = ''

    # ------------------------------------------------------------------
    @staticmethod
    def prefs_path() -> str:
        """偏好文件路径"""
        return os.path.join(get_user_data_root(), PREFS_FILENAME)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AppPreferences':
        """从字典构造（逐字段兜底，任何异常类型都不致命）"""
        data = data if isinstance(data, dict) else {}

        def _get(key: str, default: Any, caster):
            try:
                raw = data.get(key, default)
                if caster is bool:
                    if isinstance(raw, bool):
                        return raw
                    if isinstance(raw, int) and raw in (0, 1):
                        return bool(raw)
                    if isinstance(raw, str):
                        value = raw.strip().lower()
                        if value in ('true', '1'):
                            return True
                        if value in ('false', '0'):
                            return False
                    return default
                if caster is str:
                    return raw if isinstance(raw, str) else default
                return caster(raw)
            except Exception:
                return default

        hz = _get('detect_hz', 1, int)
        if hz not in DETECT_HZ_STEPS:
            hz = 1
        scale = _get('ui_scale', 1.0, float)
        # 与界面缩放滑块的行程一致（50% ~ 150%）
        if not (0.5 <= scale <= 1.5):
            scale = 1.0
        theme = _get('theme', 'system', str)
        if theme not in ('system', 'light', 'dark'):
            theme = 'system'

        return cls(
            theme=theme,
            ui_scale=scale,
            detect_hz=hz,
            auto_load_last_dir=_get('auto_load_last_dir', True, bool),
            confirm_delete=_get('confirm_delete', True, bool),
            autosave_to_db=_get('autosave_to_db', True, bool),
            record_metric_samples=_get('record_metric_samples', True, bool),
            last_dir=_get('last_dir', '', str),
            last_model=_get('last_model', '', str),
            last_segmentation_model=_get('last_segmentation_model', '', str),
            window_geometry=_get('window_geometry', '', str),
            db_path=_get('db_path', '', str),
            logs_dir=_get('logs_dir', '', str),
            export_dir=_get('export_dir', '', str),
            last_ais_csv=_get('last_ais_csv', '', str),
        )

    @classmethod
    def load(cls, path: Optional[str] = None) -> 'AppPreferences':
        """
        读取偏好；文件不存在或损坏时返回默认偏好

        :param path: 可选的自定义路径（测试用）
        """
        path = path or cls.prefs_path()
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as fh:
                    return cls.from_dict(json.load(fh))
        except Exception as exc:
            print(f"[偏好] 读取失败，改用默认设置: {exc}")
        return cls()

    def save(self, path: Optional[str] = None) -> bool:
        """
        保存偏好；失败返回 False（不抛异常，避免打断用户操作）

        :param path: 可选的自定义路径（测试用）
        """
        path = path or self.prefs_path()
        temp_path = None
        try:
            folder = os.path.dirname(path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            # 同目录原子替换，避免保存失败时截断原配置。
            with tempfile.NamedTemporaryFile(
                    mode='w', encoding='utf-8', dir=folder or '.', delete=False) as fh:
                temp_path = fh.name
                json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2,
                          allow_nan=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(temp_path, path)
            return True
        except Exception as exc:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
            print(f"[偏好] 保存失败: {exc}")
            return False

    def update(self, **kwargs) -> 'AppPreferences':
        """就地更新若干字段并返回自身（链式调用方便）"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self
