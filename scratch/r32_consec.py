# scratch/r32_consec.py
"""对照实验：把"上一检测帧"换成"上一**视频**帧"，看光流判据能否正常工作。

生产链路里 detector.prev_img 是**上一次检测**的帧（1 Hz ⇒ 相隔 30 帧），
光流在这么远的帧对上算出来的是噪声。本脚本喂**相邻视频帧**，
看光流判据的落点与高度曲线会变成什么样。
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2

from Core.utils.app_paths import find_model_file
from Core.measurement.detector import ShipDetector
from Core.waterline.optical_flow import ShipEdgeExtractor
from Core.distance.integrated_distance_calculator import AISDataReader

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
CSV = os.path.join(ROOT, 'test_example_data', '413289060示例数据.csv')
MMSI = '413289060'
STEP = int(os.environ.get('STEP', '30'))
MAXF = int(os.environ.get('MAXF', '2400'))
USE_FLOW = os.environ.get('FLOW', '1') == '1'
CONSEC = os.environ.get('CONSEC', '1') == '1'
OUT = os.environ.get('OUT', 'scratch/r32_consec.json')
T0 = int(os.environ.get('T0', '1774426471000'))

LAST = {}
_orig = ShipEdgeExtractor.extract_refined_edges


def _patched(self, image, bbox, prev_image=None, **kw):
    res = _orig(self, image, bbox, prev_image, **kw)
    LAST.clear()
    LAST.update(res)
    return res


ShipEdgeExtractor.extract_refined_edges = _patched


def main():
    reader = AISDataReader(CSV)
    reader.load_data()
    det = ShipDetector(model_path=find_model_file('best.pt'))
    det.use_optical_flow = USE_FLOW
    det.use_waterline_detection = True
    det.set_source_context('video', VIDEO)

    cap = cv2.VideoCapture(VIDEO)
    rows = []
    idx = -1
    prev_video = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % STEP != 0:
            if CONSEC:
                prev_video = frame.copy()
            continue
        if idx > MAXF:
            break

        if CONSEC and prev_video is not None:
            det.prev_img = prev_video

        t_ms = T0 + int(idx / 30.0 * 1000)
        try:
            d, _ = reader.get_interpolated_distance_at_time(MMSI, t_ms)
        except Exception:
            d = None
        d = float(d) if d else 0.0

        _img, ships, params = det.detect_ships(frame, distance_m=d,
                                                distance_source='ais')
        if CONSEC:
            prev_video = frame.copy()
        if not ships:
            rows.append({'frame': idx, 'ships': 0})
            continue
        s = ships[0]
        fus = LAST.get('waterline_fusion') or {}
        rows.append({
            'frame': idx, 'dist': round(d, 1), 'bbox': list(s.bbox),
            'y_top': s.y_top, 'y_water': s.y_water,
            'h': round(float(s.height), 3), 'raw': round(float(s.raw_height), 3),
            'px': s.y_water - s.y_top,
            'method': LAST.get('waterline_method'),
            'conf': round(float(LAST.get('waterline_confidence') or 0), 3),
            'fusion_mode': fus.get('mode'),
            'y_flow': fus.get('y_flow'), 'y_density': fus.get('y_density'),
            'delta': fus.get('delta_px'),
            'cflow': round(float(fus.get('conf_flow') or 0), 3),
            'cdens': round(float(fus.get('conf_density') or 0), 3),
            'held': LAST.get('waterline_held'),
            'derived': LAST.get('waterline_derived'),
        })

    with open(os.path.join(ROOT, OUT), 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=1)

    for r in rows:
        if r.get('ships') == 0:
            continue
        print('%-6d %-8s %-6s %-6s %-6s %-8s %-14s %-9s %-7s %-7s %-6s' % (
            r['frame'], r['dist'], r['y_top'], r['y_water'], r['px'], r['h'],
            r['method'], r['fusion_mode'], _f(r['y_flow']), _f(r['y_density']),
            _f(r['delta'])))


def _f(v):
    return '-' if v is None else ('%.1f' % v)


if __name__ == '__main__':
    main()
