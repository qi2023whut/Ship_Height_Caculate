# Core/utils/cv_runtime.py
"""
OpenCV 运行时线程配置

把 OpenCV 的并行线程数设为 **min(4, 核数)**：OpenCV 内部的 ``parallel_for_``
区（Canny / 双边滤波 / 光流 / CLAHE / 高斯模糊…）按此并行，全幅 1080p 图上
实测 Canny 37→22 ms、双边滤波 71→29 ms、Farneback 626→372 ms、CLAHE 6→1.4 ms。

取 4 而不是"核数"：再往上会与 torch（YOLO 推理）、ONNX Runtime（OCR）抢核。
检测主链路以 torch 为主，1 线程与 4 线程的中位耗时基本持平（82 vs 84~88 ms），
收益主要落在**可选**的增强/超分与全帧边缘先验上。
现场要退回单线程就设 ``SHIPHEIGHT_CV_THREADS=1``。

注意：本模块**不是**原生崩溃（退出码 ``0xC0000409``）的修复措施。
那个崩溃的真正根因是精度统计面板的实时高度曲线重绘 ——
旧版 ``fig.tight_layout()`` 与工作线程并发时 matplotlib 原生层直接 ``abort()``，
现已改为固定边距（``Figure.subplots_adjust``），
详见 ``tools/repro_matplotlib_crash.py``。
"""
from __future__ import annotations

import os
from typing import Optional

#: OpenCV 默认并行线程数：min(4, 核数)。
#:
#: 上限取 4 是因为再往上会和 torch / ONNX Runtime 抢核；
#: 实测全幅 OpenCV 算子（双边滤波 / 光流 / CLAHE）能拿到 1.6~4 倍。
def _default_threads() -> int:
    return max(1, min(4, os.cpu_count() or 1))


DEFAULT_MAX_THREADS = _default_threads()

#: 环境变量名：现场若需临时恢复 OpenCV 多线程，可设 ``SHIPHEIGHT_CV_THREADS=4``
ENV_KEY = "SHIPHEIGHT_CV_THREADS"


def _resolve_threads() -> int:
    """确定 OpenCV 可用的并行线程数（环境变量优先）。"""
    raw = os.environ.get(ENV_KEY, "").strip()
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_MAX_THREADS


def configure_cv_runtime(max_threads: Optional[int] = None) -> int:
    """
    配置 OpenCV 的并行线程数，返回实际生效的线程数（0 表示配置失败）。

    本函数是**幂等**的，可以重复调用；必须在**创建任何 OpenCV 并行区之前**
    调用（即在加载 YOLO / OCR 之前）。

    :param max_threads: 线程数上限；``None`` 表示按环境变量/默认值决定。
    """
    try:
        import cv2
    except Exception:  # pragma: no cover - 没装 OpenCV 时不该影响启动
        return 0

    threads = _resolve_threads() if max_threads is None else max(1, int(max_threads))
    try:
        cv2.setNumThreads(threads)
        return int(cv2.getNumThreads())
    except Exception:
        return 0


__all__ = ["configure_cv_runtime", "DEFAULT_MAX_THREADS", "ENV_KEY"]
