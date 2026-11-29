# Core/utils/cv_runtime.py
"""
OpenCV 运行时线程配置

⚠️ 关于"这个模块是不是崩溃修复"的更正
--------------------------------------
本模块**不是**那个原生崩溃（退出码 ``0xC0000409``）的修复措施。

早先的说明把崩溃归因为"OpenCV 与 PyTorch 各带一份 Intel OpenMP 运行时，
OpenCV 在子线程里第一次初始化 OpenMP 并行区时 abort"。**该结论已被证伪**：

* 进程内枚举已加载的原生模块，只有 **一份** ``libiomp5md.dll``（torch 自带），
  conda 的 MKL 那份并没有被加载；
* 实测 ``cv2.getNumThreads()`` 在主线程与视频线程里**都是 1**
  （ultralytics 在 import 时就全局调了 ``cv2.setNumThreads(0)``），
  也就是说 OpenCV 的并行区**从来没有被创建过**，谈不上"初始化冲突"；
* 把 ``cv2.resize`` 短路掉（不做缩放）后仍然崩。

真正的崩溃根因是**精度统计面板的实时高度曲线重绘**：旧版
``UI/panels_stats.py::_plot()`` 调用 ``fig.tight_layout()``，
它会在渲染时逐个文本算紧包围盒；这一步与工作线程
（OpenCV / PyTorch / ONNX Runtime）并发时，matplotlib 的原生层直接
``abort()``。现在已改为固定边距（``Figure.subplots_adjust``），
详见 ``UI/panels_stats.py`` 里 ``_plot()`` 的注释与
``tools/repro_matplotlib_crash.py``。

为什么本模块仍然保留
--------------------
把 OpenCV 的并行线程数限制为 1 本身无害，而且：

* 避免在不同 CPU 核数/不同 OpenCV 构建（conda / pip wheel）下
  ``parallel_for_`` 的线程数漂移，行为可预测；
* 大图缩放退化为单线程，实测 1080p → 1024 宽约 5~8 ms，
  对 25fps 的视频回放完全够用（YOLO / OCR 各自用自己的线程池）。

现场若需临时恢复多线程，可设环境变量 ``SHIPHEIGHT_CV_THREADS=4``。
"""
from __future__ import annotations

import os
from typing import Optional

#: OpenCV 默认并行线程数。
#:
#: 1 = 关闭 OpenCV 内部的并行区（``parallel_for_`` 退化为串行）。
#: 这是本项目的默认值，原因见模块 docstring。
DEFAULT_MAX_THREADS = 1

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
