# -*- coding: utf-8 -*-
"""逐帧打印误差改正明细（e1/e2/各项），看起始段是否有异常分量。"""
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
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--count', type=int, default=40)
    ap.add_argument('--step', type=int, default=1)
    args = ap.parse_args()

    reader = AISDataReader(CSV)
    reader.load_data()
    detector = ShipDetector(model_path=find_model_file('best.pt'),
                            use_error_correction=True,
                            use_optical_flow=True,
                            use_segmentation=True)
    detector.set_source_context('video', VIDEO)

    cap = cv2.VideoCapture(VIDEO)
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

    ocr = detector._ocr_extract(frames[0][1], None) or {}
    ts = ocr.get('timestamp')
    base_ms = parse_timestamp_ms(str(ts)) if ts else None

    for fidx, fr in frames:
        abs_ms = base_ms + int(fidx / fps * 1000) if base_ms else None
        dist, _ = reader.get_interpolated_distance_at_time(
            MMSI, abs_ms, max_time_diff_ms=300000) if abs_ms else (None, '')
        manual = dict(ocr)
        manual['auto_extract'] = False
        manual['laser_distance'] = 0.0
        _, ships, params = detector.detect_ships(
            fr, dist, manual_params=manual, distance_source='ais')
        det = detector.get_error_correction_details()
        for s in ships:
            ei = s.edge_info or {}
            print(json.dumps({
                'frame': fidx,
                'd': round(dist, 1) if dist else None,
                'y_top': s.y_top, 'y_water': s.y_water,
                'px_bbox': s.raw_pixel_height, 'px_final': round(s.pixel_height, 2),
                'h_raw': s.raw_height, 'h': s.height,
                'edge_sources': (det.get('edge_sources') or {}),
                'correction': det,
                'method': ei.get('waterline_method'),
                'conf': ei.get('waterline_confidence'),
            }, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
