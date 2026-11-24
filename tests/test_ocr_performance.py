# tests/test_ocr_performance.py
"""
RapidOCR 识别性能基准
=====================

运行:
    python -m pytest tests/test_ocr_performance.py -s

输出 10 次识别的耗时统计（平均 / 中位 / 最快 / 最慢）。
"""
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
RapidOCR = pytest.importorskip("rapidocr_onnxruntime").RapidOCR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OCR_MODEL_DIR = PROJECT_ROOT / "assets" / "ocr_models" / "onnx"

pytestmark = pytest.mark.skipif(
    not OCR_MODEL_DIR.exists(),
    reason="缺少 OCR 模型目录 assets/ocr_models/onnx",
)

ROUNDS = 10


def _synthetic_osd() -> np.ndarray:
    img = np.zeros((400, 800, 3), dtype=np.uint8)
    cv2.putText(img, "Time: 2026-04-24 12:00:00", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(img, "F:150mm  P:12.5  T: -5.0", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img


def test_ocr_latency_benchmark(capsys):
    engine = RapidOCR(
        det_model_path=str(OCR_MODEL_DIR / "ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=str(OCR_MODEL_DIR / "ch_PP-OCRv4_rec_infer.onnx"),
    )
    image = _synthetic_osd()

    # 预热一次，避免把首次初始化算进统计
    engine(image)

    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        engine(image)
        times.append(time.perf_counter() - start)

    with capsys.disabled():
        print("\n  OCR 单帧耗时:")
        print(f"    平均   : {statistics.mean(times) * 1000:.1f} ms")
        print(f"    中位   : {statistics.median(times) * 1000:.1f} ms")
        print(f"    最快   : {min(times) * 1000:.1f} ms")
        print(f"    最慢   : {max(times) * 1000:.1f} ms")

    assert statistics.mean(times) < 5.0, "单帧识别超过 5s，性能异常"
