# tools/bench_round26_pipeline.py
"""
第二十六轮：测高链路性能基准（帧级耗时分解 + 优化前后 A/B 对照）

用途：
1. 给"优化代码运行效率"提供**实测**依据（改前 / 改后对比）；
2. 回归时监控视频链路的单帧耗时，防止后续改动把性能拖垮。

第二十六轮做过的三处性能优化（A/B 对照就是把它们逐一退回旧行为）：

  ① 稠密光流：整幅图 Farneback → 船框附近 ±40 px 裁剪区域
     （`ShipEdgeExtractor.full_frame_flow`）
  ② ORB 特征：整图 detectAndCompute → 按掩码外接矩形裁剪后检测
     （`ShipAttitudeErrorCorrector._detect_orb_features`）
  ③ 候选参考帧取特征：每帧都算 → 只在"可能成为参考帧"时才算
     （`ShipAttitudeErrorCorrector.candidate_throttle_enabled`）
  ④ ORB 进程内首次调用 ~1.2 s 的一次性初始化 → 移到启动时的后台线程热身

用法::

    # 单次测量
    D:/Anaconda_XQQ/envs/ship/python.exe tools/bench_round26_pipeline.py \
        --frames 20 --mode video

    # 优化前后 A/B 对照（同一进程、同一段视频、同一批帧）
    D:/Anaconda_XQQ/envs/ship/python.exe tools/bench_round26_pipeline.py \
        --frames 20 --compare

输出：各阶段耗时（中位数 / 均值）与整帧耗时。
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from Core.measurement.detector import ShipDetector  # noqa: E402
from Core.utils.app_paths import find_model_file  # noqa: E402

DEFAULT_VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')

MANUAL_PARAMS = {'f_y': 1200.0, 'c_x': 960.0, 'c_y': 540.0,
                 'params_identified': True, 'auto_extract': False}


def _median(values):
    return float(statistics.median(values)) if values else 0.0


def _mean(values):
    return float(sum(values) / len(values)) if values else 0.0


def _read_frames(video_path, count):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < count:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def _build_detector(optical=True):
    detector = ShipDetector(model_path=find_model_file('best.pt'),
                            use_error_correction=True,
                            use_optical_flow=bool(optical))
    detector.set_source_context('video', DEFAULT_VIDEO)
    return detector


def bench_frames(detector, frames, warmup=2):
    """对给定帧序列跑一遍检测，返回每帧耗时（毫秒），不含预热帧"""
    times = []
    for idx, frame in enumerate(frames):
        t0 = time.perf_counter()
        detector.detect_ships(frame, 1500.0,
                              manual_params=dict(MANUAL_PARAMS),
                              distance_source='manual')
        dt = (time.perf_counter() - t0) * 1000.0
        if idx >= warmup:
            times.append(dt)
    return times


def enable_legacy_mode(detector):
    """把第二十六轮的三处性能优化逐一退回旧行为（用于 A/B 对照）"""
    corrector = detector.height_corrector.ship_attitude_corrector
    # ③ 取消候选参考帧取特征的节流
    corrector.candidate_throttle_enabled = False
    # ① 稠密光流回到整幅图
    detector.edge_extractor.full_frame_flow = True
    # ② ORB 回到整图检测
    def _full_frame_orb(gray, mask):
        if gray is None:
            return None, None
        return corrector._get_orb().detectAndCompute(gray, mask)

    corrector._detect_orb_features = _full_frame_orb
    return corrector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=DEFAULT_VIDEO)
    ap.add_argument('--frames', type=int, default=10)
    ap.add_argument('--mode', default='video', choices=['video'])
    ap.add_argument('--waterline', type=int, default=1)
    ap.add_argument('--optical', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=2,
                    help='预热帧数（不计入统计），用于滤掉一次性初始化开销')
    ap.add_argument('--compare', action='store_true',
                    help='A/B 对照：优化后 vs 退回优化前')
    args = ap.parse_args()

    if not os.path.exists(args.video):
        print(f'[基准] 找不到视频: {args.video}')
        return 1

    total_frames = args.frames + args.warmup
    frames = _read_frames(args.video, total_frames)
    if not frames:
        print('[基准] 没有读到任何帧')
        return 1

    if not args.compare:
        detector = _build_detector(optical=bool(args.optical))
        detector.use_waterline_detection = bool(args.waterline)
        detector.edge_extractor.use_optical_flow = bool(args.optical)
        detector.set_source_context('video', args.video)
        times = bench_frames(detector, frames, warmup=args.warmup)
        if not times:
            print('[基准] 没有统计到任何帧')
            return 1
        print(f'[基准] 帧数 {len(times)} | 单帧总耗时 中位数 {_median(times):.1f} ms '
              f'| 均值 {_mean(times):.1f} ms | 最大 {max(times):.1f} ms')
        print(f'[基准] 水线检测={bool(args.waterline)} 光流法={bool(args.optical)}')
        return 0

    # ---------------- A/B 对照 ----------------
    detector_new = _build_detector(optical=bool(args.optical))
    detector_new.use_waterline_detection = bool(args.waterline)
    detector_new.edge_extractor.use_optical_flow = bool(args.optical)
    detector_new.set_source_context('video', args.video)
    new_times = bench_frames(detector_new, frames, warmup=args.warmup)

    detector_old = _build_detector(optical=bool(args.optical))
    detector_old.use_waterline_detection = bool(args.waterline)
    detector_old.edge_extractor.use_optical_flow = bool(args.optical)
    detector_old.set_source_context('video', args.video)
    enable_legacy_mode(detector_old)
    old_times = bench_frames(detector_old, frames, warmup=args.warmup)

    if not new_times or not old_times:
        print('[基准] 没有统计到任何帧')
        return 1

    print('=' * 68)
    print(f'[A/B] 帧数 {len(new_times)}（另加 {args.warmup} 帧预热，不计入统计）')
    print(f'[A/B] 优化前（退回第二十六轮之前的实现）: '
          f'中位数 {_median(old_times):.1f} ms | 均值 {_mean(old_times):.1f} ms '
          f'| 最大 {max(old_times):.1f} ms')
    print(f'[A/B] 优化后（第二十六轮现状）          : '
          f'中位数 {_median(new_times):.1f} ms | 均值 {_mean(new_times):.1f} ms '
          f'| 最大 {max(new_times):.1f} ms')
    if _median(old_times) > 0:
        drop = (1.0 - _median(new_times) / _median(old_times)) * 100.0
        print(f'[A/B] 单帧中位耗时下降 {drop:.1f}% '
              f'（加速 {_median(old_times) / max(_median(new_times), 1e-6):.2f}×）')
    print('=' * 68)
    return 0


if __name__ == '__main__':
    sys.exit(main())
