# -*- coding: utf-8 -*-
"""高度链路诊断：逐帧打印水线/像素高度/米制高度。

用法::

    D:/Anaconda_XQQ/envs/ship/python.exe scratch/diag_height.py \
        --start 0 --count 120 --step 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from Core.measurement.detector import ShipDetector  # noqa: E402
from Core.distance.integrated_distance_calculator import AISDataReader  # noqa: E402
from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.utils.timeparse import parse_timestamp_ms  # noqa: E402

MMSI = '413289060'
SAMPLE_DIR = os.path.join(ROOT, 'test_example_data')
VIDEO = os.path.join(SAMPLE_DIR, '413289060示例数据片段1.mp4')
CSV = os.path.join(SAMPLE_DIR, '413289060示例数据.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', default=VIDEO)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=120)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--out', default='')
    ap.add_argument('--no-optical', action='store_true')
    ap.add_argument('--no-seg', action='store_true')
    ap.add_argument('--no-correct', action='store_true')
    args = ap.parse_args()

    reader = AISDataReader(CSV)
    reader.load_data()

    detector = ShipDetector(model_path=find_model_file('best.pt'),
                            use_error_correction=not args.no_correct,
                            use_optical_flow=not args.no_optical,
                            use_segmentation=not args.no_seg)
    detector.set_source_context('video', args.video)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    idx = 0
    want = args.start + (args.count - 1) * args.step + 1
    while idx < want:
        ok, fr = cap.read()
        if not ok:
            break
        if idx >= args.start and (idx - args.start) % args.step == 0:
            frames.append((idx, fr))
        idx += 1
    cap.release()
    print(f'[诊断] 读取到 {len(frames)} 帧（fps={fps}）', flush=True)

    # 首帧跑一次 OCR，拿到 OSD 参数与时间戳（与界面同口径）
    ocr = detector._ocr_extract(frames[0][1], None) or {}
    print('[诊断] OCR 参数:', json.dumps(
        {k: v for k, v in ocr.items()}, ensure_ascii=False, default=str), flush=True)
    ts = ocr.get('timestamp')
    base_ms = parse_timestamp_ms(str(ts)) if ts else None
    print(f'[诊断] OSD 时间戳 {ts} -> {base_ms}', flush=True)

    rows = []
    for fidx, fr in frames:
        abs_ms = base_ms + int(fidx / fps * 1000) if base_ms else None
        dist = None
        if abs_ms:
            dist, note = reader.get_interpolated_distance_at_time(
                MMSI, abs_ms, max_time_diff_ms=300000)
        manual = dict(ocr)
        manual['auto_extract'] = False
        manual['laser_distance'] = 0.0
        _, ships, params = detector.detect_ships(
            fr, dist, manual_params=manual, distance_source='ais')
        for s in ships:
            ei = s.edge_info or {}
            fus = (ei.get('waterline_fusion') or {})
            row = {
                'frame': fidx,
                'dist': round(dist, 1) if dist else None,
                'bbox': list(s.bbox),
                'y_top': s.y_top,
                'y_water': s.y_water,
                'px_bbox': s.raw_pixel_height,
                'px_final': s.pixel_height,
                'h_raw': s.raw_height,
                'h': s.height,
                'dev_pct': s.perspective_deviation_pct,
                'track': s.track_id,
                'method': ei.get('waterline_method'),
                'we': ei.get('water_edge'),
                'wef': ei.get('water_edge_float'),
                'conf': ei.get('waterline_confidence'),
                'roi': ei.get('waterline_roi'),
                'shift': ei.get('flow_shift'),
                'pred': ei.get('flow_predicted_y'),
                'hold': ei.get('waterline_hold'),
                'derived': ei.get('waterline_derived'),
                'fm': fus.get('mode'),
                'agree': fus.get('agree'),
                'yf': fus.get('y_flow'),
                'yd': fus.get('y_density'),
                'cf': fus.get('conf_flow'),
                'cd': fus.get('conf_density'),
                'hyst': fus.get('hysteresis'),
                'bf': fus.get('boundary_flow'),
                'bd': fus.get('boundary_density'),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False, default=str), flush=True)
        if not ships:
            print(json.dumps({'frame': fidx, 'ships': 0}, ensure_ascii=False),
                  flush=True)

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(rows, f, ensure_ascii=False, indent=1, default=str)
        print(f'[诊断] 已写入 {args.out}')


if __name__ == '__main__':
    main()
