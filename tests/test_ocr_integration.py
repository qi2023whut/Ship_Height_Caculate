# tests/test_ocr_integration.py
"""
OSD 文字识别集成测试
====================

用一张合成的「OSD 文本图」验证 RapidOCR 链路是否可用。
依赖 rapidocr-onnxruntime 与 assets/ocr_models/onnx 下的模型；
缺失时自动跳过（pytest.importorskip / skipif）。
"""
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from Core.image_param_recognizer import ImageParamRecognizer  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OCR_MODEL_DIR = PROJECT_ROOT / "assets" / "ocr_models" / "onnx"

pytestmark = pytest.mark.skipif(
    not OCR_MODEL_DIR.exists(),
    reason="缺少 OCR 模型目录 assets/ocr_models/onnx",
)


def _synthetic_osd() -> np.ndarray:
    """合成一张带 OSD 文字的图"""
    img = np.zeros((100, 400, 3), dtype=np.uint8)
    cv2.putText(img, "2024-04-24 12:00:00", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def test_recognizer_initialises():
    recognizer = ImageParamRecognizer(backend="rapid")
    assert recognizer.actual_backend


def test_recognize_from_synthetic_osd():
    recognizer = ImageParamRecognizer(backend="rapid")
    result = recognizer.recognize_from_image(_synthetic_osd())
    assert result.success, f"识别失败: {result.merged_text}"
    assert result.merged_text
