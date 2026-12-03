# scratch/r32_probe.py
"""在真实视频 + 真实 AIS 上跑一遍生产链路，把每帧的诊断量打出来。

只做诊断，不改生产代码。
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import cv2
import numpy as np

from Core.utils.app_paths import find_model_file
from Core.measurement.detector import ShipDetector
from Core.distance.integrated_distance_calculator import AISDataReader

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
CSV = os.path.join(ROOT, 'test_example_data', '413289060示例数据.csv')
MMSI = '413289060'

STEP = int(os.environ.get('STEP', '30'))     # 每 N 帧检测一次
MAXF = int(os.environ.get('MAXF', '2400'))
USE_FLOW = os.environ.get('FLOW', '1') == '1'
USE_SEG = os.environ.get('SEG', '1') == '1'
OUT = os.environ.get('OUT', 'scratch/r32_series.json')


def main():
    reader = AISDataReader(CSV)
    reader.load_data()

    det = ShipDetector(model_path=find_model_file('best.pt'))
    det.use_optical_flow = USE_FLOW
    det.use_waterline_detection = True
    det.use_segmentation = USE_SEG
    det.set_source_context('video', VIDEO)

    cap = cv2.VideoCapture(VIDEO)
    rows = []
    idx = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % STEP != 0:
            continue
        if idx > MAXF:
            break

        # AIS 距离：按视频时间插值（视频 OSD 时间锚点未知，先用索引近似）
        t_ms = 1774426471000 + int(idx / 30.0 * 1000)
        try:
            d, note = reader.get_interpolated_distance_at_time(MMSI, t_ms)
        except Exception:
            d, note = None, 'err'
        d = float(d) if d else 0.0

        try:
            _img, ships, params = det.detect_ships(frame, distance_m=d,
                                                    distance_source='ais')
        except Exception as exc:
            print('frame %d detect failed: %s' % (idx, exc))
            continue

        for s in ships:
            ea = s.error_analysis or {}
            rand = ea.get('random_errors', {}) or {}
            att = ea.get('attitude_analysis', {}) or {}
            edge = ea.get('edge_analysis', {}) or {}
            rows.append({
                'frame': idx,
                't_ms': t_ms,
                'dist': d,
                'bbox': list(s.bbox),
                'y_top': s.y_top,
                'y_water': s.y_water,
                'conf': round(float(s.confidence), 3),
                'raw_h': round(float(s.raw_height), 3),
                'h': round(float(s.height), 3),
                'f_y': params.get('f_y'),
                'c_y': params.get('c_y'),
                'params_valid': params.get('valid'),
                'edge_sources': (ea.get('edge_analysis', {}) or {}).get('edge_sources')
                                or (edge.get('edge_sources')),
                'slewl': rand.get('slew_limited'),
                'resync': rand.get('slew_resync'),
                'att_trusted': att.get('pose_trusted'),
                'att_theta': att.get('theta_deg'),
                'e1': ea.get('e1_edge'),
                'e2': ea.get('e2_attitude'),
                'method': (ea.get('edge_analysis', {}) or {}).get('method'),
            })
        if len(ships) == 0:
            rows.append({'frame': idx, 't_ms': t_ms, 'dist': d, 'ships': 0})

    with open(os.path.join(ROOT, OUT), 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)

    # 打印摘要
    good = [r for r in rows if 'ships' not in r]
    print('帧数 %d，检出 %d' % (len(rows), len(good)))
    for r in good[:40]:
        print('f%4d d=%7.1f bbox=%s ytop=%s ywat=%s h=%6.2f raw=%6.2f '
              'src=%s' % (r['frame'], r['dist'], r['bbox'], r['y_top'],
                          r['y_water'], r['h'], r['raw_h'], r['edge_sources']))


if __name__ == '__main__':
    main()
