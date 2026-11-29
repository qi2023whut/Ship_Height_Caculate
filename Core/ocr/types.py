# Core/ocr/types.py
"""
OCR 相关的数据类型定义

单独成文件，便于 UI / 数据库 / 测试模块直接引用，避免相互 import 整个识别器。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class OCRBackend(Enum):
    """可选的 OCR 后端"""

    AUTO = "auto"          # 自动选择（当前实现：唯一后端 RapidOCR）
    RAPID = "rapid"        # RapidOCR（ONNX Runtime，离线，项目默认）
    NONE = "none"          # 无可用后端


@dataclass
class OCRTextItem:
    """单条 OCR 识别结果"""

    text: str
    score: float = 0.0
    bbox: Optional[Any] = None      # 文本框坐标（4 点多边形或 None）


@dataclass
class ImageParamRecognitionResult:
    """一次图像参数识别的完整结果"""

    success: bool = False
    message: str = ""
    backend: str = OCRBackend.NONE.value

    raw_texts: List[OCRTextItem] = field(default_factory=list)
    merged_text: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    used_rois: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    debug_images: Dict[str, np.ndarray] = field(default_factory=dict)
    identified_keys: List[str] = field(default_factory=list)


#: 一次识别中可能出现的参数字段（用于统计与展示）
PARAM_KEYS: Tuple[str, ...] = (
    "laser_distance",
    "f_mm",
    "pan_deg",
    "tilt_deg",
    "fov_deg",
    "zoom_ratio",
    "zoom_current",
    "zoom_max",
    "timestamp",
)
