#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/bench_ocr.py —— OCR 参数识别耗时自测脚本

用途
----
量化 Core/ocr/recognizer.py 的识别耗时，并给出**优化前 / 优化后**的对比。

脚本做四件事：

1. 找一张真实样图（优先 data/ship/test/images/*.jpg，其次 test_example_data/*.jpg，
   最后 data/ 下任意图片）；
2. 跑 N=3 次识别，分别打印：
   * 冷启动耗时（第一次识别；为了公平，冷启动在**独立子进程**里测，
     否则后跑的那条路径会白捡前一条已经预热好的 ONNX Runtime）
   * 后续平均耗时（热启动，每次都清缓存，走完整条 OCR 链路）
   * 缓存命中耗时（同一张图不清缓存重复识别）
3. 打印识别出的参数键列表与 ``last_timing`` 分段耗时明细；
4. 内置一个"旧实现"参考路径（统一 2 倍放大 + 串行 ROI + 无缓存），
   与新实现在同一张图上跑同样的次数，给出前后对比结论。

用法::

    python tools/bench_ocr.py                 # 自动找图，默认 3 次
    python tools/bench_ocr.py --image a.jpg   # 指定图片
    python tools/bench_ocr.py --runs 5        # 跑 5 次
"""
from __future__ import annotations

import argparse
import glob
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np

from Core.ocr.recognizer import ImageParamRecognizer, ROI_REGIONS
from Core.utils.image_io import imread_unicode

# ----------------------------------------------------------------------
# 找图
# ----------------------------------------------------------------------
CANDIDATE_PATTERNS = [
    "data/ship/test/images/*.jpg",
    "data/ship/test/images/*.png",
    "test_example_data/*.jpg",
    "data/**/*.jpg",
    "data/**/*.png",
]


def find_sample_image() -> str:
    """按优先级找一张真实样图"""
    for pattern in CANDIDATE_PATTERNS:
        files = sorted(glob.glob(pattern, recursive=True))
        if files:
            return files[0]
    return ""


def load_image(path: str) -> np.ndarray:
    """读图（中文路径走 imread_unicode）"""
    img = imread_unicode(path)
    if img is None:
        img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"无法读取图片: {path}")
    return img


# ----------------------------------------------------------------------
# 旧实现参考路径（用于前后对比，不改动生产代码）
# ----------------------------------------------------------------------
def legacy_preprocess(img: np.ndarray) -> np.ndarray:
    """旧版 preprocess_for_ocr：统一 2 倍放大"""
    img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.medianBlur(enhanced, 3)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def legacy_recognize(rec: ImageParamRecognizer, img: np.ndarray):
    """旧版识别流程：串行 ROI（统一 2 倍放大）+ 整图兜底（统一 2 倍放大）"""
    H, W = img.shape[:2]
    items = []
    roi_images, _ = rec.extract_param_regions(img)
    for name in ROI_REGIONS:
        roi = roi_images.get(name)
        if roi is None:
            continue
        items.extend(rec.engine.recognize(legacy_preprocess(roi)))

    merged = rec.merge_ocr_texts(items)
    preview = rec.parser.parse(merged)
    identified = preview.get("identified_params", {})
    found_core = sum(1 for k in ("f_mm", "fov_deg", "pan_deg", "tilt_deg") if k in identified)
    if found_core < 2:
        items.extend(rec.engine.recognize(legacy_preprocess(img)))
        merged = rec.merge_ocr_texts(items)

    parsed = rec.parser.parse(merged, img_shape=(H, W))
    keys = [k for k in ("laser_distance", "f_mm", "pan_deg", "tilt_deg", "fov_deg",
                        "zoom_ratio", "zoom_current", "zoom_max", "timestamp")
            if parsed.get(k) is not None]
    return keys


# ----------------------------------------------------------------------
# 冷启动：放到独立子进程里测，避免"后跑的路径白捡已预热的 ONNX Runtime"
# ----------------------------------------------------------------------
def run_cold_subprocess(variant: str, image: str) -> float:
    """在独立进程里跑一次识别，返回耗时（毫秒）；失败返回 -1"""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__),
         "--variant", variant, "--cold", "--image", image],
        capture_output=True, text=True, encoding="utf-8", env=env,
    )
    for line in (proc.stdout or "").splitlines():
        if line.startswith("COLD_MS="):
            return float(line.split("=", 1)[1])
    return -1.0


def cold_worker(variant: str, image: str) -> int:
    """子进程入口：冷启动只识别一次"""
    img = load_image(image)
    rec = ImageParamRecognizer(backend="auto")
    t0 = time.perf_counter()
    if variant == "legacy":
        keys = legacy_recognize(rec, img)
    else:
        keys = list(rec.recognize_from_image(img).identified_keys)
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"COLD_MS={dt:.3f}")
    print(f"KEYS={keys}")
    return 0


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def fmt_ms(v: float) -> str:
    return f"{v:.1f} ms"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OCR 参数识别耗时自测")
    parser.add_argument("--image", default="", help="指定测试图片（默认自动查找）")
    parser.add_argument("--runs", type=int, default=3, help="识别次数，默认 3")
    parser.add_argument("--variant", default="all", choices=["all", "new", "legacy"],
                        help="内部使用：冷启动子进程的变体")
    parser.add_argument("--cold", action="store_true", help="内部使用：只跑一次冷启动")
    args = parser.parse_args(argv)

    path = args.image or find_sample_image()
    if not path:
        print("[bench] 未找到任何可用样图，请用 --image 指定")
        return 1

    if args.cold:
        return cold_worker(args.variant, path)

    img = load_image(path)
    H, W = img.shape[:2]
    print("=" * 78)
    print("OCR 参数识别耗时自测")
    print("=" * 78)
    print(f"样图: {path}")
    print(f"尺寸: {W}x{H}")
    print(f"识别次数: {args.runs}")
    print("-" * 78)

    rec = ImageParamRecognizer(backend="auto")
    print(f"实际 OCR 后端: {rec.engine.actual_backend.value}")

    # ---- 新实现：热启动（每次清缓存，走完整链路）+ 缓存命中 ----
    durations = []
    keys = []
    for i in range(args.runs):
        if i > 0:
            # 清缓存，测量"真正的热启动"（仍然要跑完整条 OCR 链路）
            rec.clear_cache()
        t0 = time.perf_counter()
        result = rec.recognize_from_image(img)
        dt = (time.perf_counter() - t0) * 1000.0
        durations.append(dt)
        keys = list(result.identified_keys)
        label = "第1次" if i == 0 else f"第{i + 1}次(清缓存后重算)"
        print(f"  新实现 {label}: {fmt_ms(dt)}")

    # 进程内第 1 次即"冷"路径（含首次推理的懒加载开销）
    inproc_cold_ms = durations[0]
    hot_list = durations[1:] if len(durations) > 1 else durations
    hot_avg_ms = statistics.mean(hot_list)

    # ---- 缓存命中：同一张图不清缓存再识别一次 ----
    # 先把"非缓存命中"的 last_timing 存下来（缓存命中会覆盖它）
    timing_snapshot = {k: (dict(v) if isinstance(v, dict) else v)
                       for k, v in rec.last_timing.items()}
    t0 = time.perf_counter()
    cached_result = rec.recognize_from_image(img)
    cache_ms = (time.perf_counter() - t0) * 1000.0
    cached_keys = list(cached_result.identified_keys)

    # ---- 旧实现参考：串行 + 统一 2 倍放大 + 无缓存 ----
    legacy_rec = ImageParamRecognizer(backend="auto")
    legacy_durations = []
    legacy_keys = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        legacy_keys = legacy_recognize(legacy_rec, img)
        legacy_durations.append((time.perf_counter() - t0) * 1000.0)
    legacy_hot = statistics.mean(legacy_durations)

    # ---- 冷启动：两个变体各起一个独立子进程，保证公平 ----
    cold_new = run_cold_subprocess("new", path)
    cold_legacy = run_cold_subprocess("legacy", path)

    print("-" * 78)
    print(f"新实现 冷启动(独立进程): {fmt_ms(cold_new)}")
    print(f"新实现 热启动平均      : {fmt_ms(hot_avg_ms)}  (共 {len(hot_list)} 次，每次清缓存)")
    print(f"新实现 缓存命中        : {fmt_ms(cache_ms)}")
    print(f"识别出的参数键 ({len(keys)}): {keys}")
    print(f"缓存命中返回的参数键  : {cached_keys}")

    # ---- last_timing 分段耗时 ----
    t = timing_snapshot
    print("-" * 78)
    print("last_timing 分段耗时（最近一次非缓存命中的识别）:")
    print(f"  roi_preprocess_ms : {t.get('roi_preprocess_ms', 0.0):.1f}")
    roi_ms = t.get("roi_ocr_ms") or {}
    for k, v in roi_ms.items():
        print(f"  roi_ocr_ms[{k}] : {v:.1f}")
    print(f"  fallback_ms       : {t.get('fallback_ms', 0.0):.1f}")
    print(f"  total_ms          : {t.get('total_ms', 0.0):.1f}")

    print("-" * 78)
    print("优化前（旧实现：统一 2 倍放大 + 串行 ROI + 整图兜底 2 倍放大 + 无缓存）:")
    print(f"  旧实现 冷启动(独立进程): {fmt_ms(cold_legacy)}")
    print(f"  旧实现 热启动平均      : {fmt_ms(legacy_hot)}")
    print(f"  旧实现 参数键          : {legacy_keys}")
    print("优化后（新实现：分级预处理 + 三路 ROI 并行 + 整图先检测后识别 + LRU 缓存）:")
    print(f"  新实现 冷启动(独立进程): {fmt_ms(cold_new)}")
    print(f"  新实现 热启动平均      : {fmt_ms(hot_avg_ms)}")
    print(f"  新实现 缓存命中        : {fmt_ms(cache_ms)}")
    print(f"  新实现 参数键          : {keys}")

    # ---- 对比结论 ----
    print("-" * 78)
    print("对比结论:")
    if cold_legacy > 0 and cold_new > 0:
        print(f"  冷启动: {fmt_ms(cold_legacy)} -> {fmt_ms(cold_new)} "
              f"(加速 {cold_legacy / cold_new:.2f}x)")
    if legacy_hot > 0:
        print(f"  热启动: {fmt_ms(legacy_hot)} -> {fmt_ms(hot_avg_ms)} "
              f"(加速 {legacy_hot / max(hot_avg_ms, 1e-6):.2f}x)")
    if cache_ms > 0:
        print(f"  缓存命中: {fmt_ms(cache_ms)}，相对热启动再快 "
              f"{hot_avg_ms / cache_ms:.2f}x")
    same_keys = set(legacy_keys) == set(keys)
    print(f"  识别参数键: 旧 {len(legacy_keys)} 项 / 新 {len(keys)} 项 "
          f"-> {'一致' if same_keys else '不一致（需人工确认）'}")
    if not same_keys:
        print(f"    旧: {legacy_keys}")
        print(f"    新: {keys}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
