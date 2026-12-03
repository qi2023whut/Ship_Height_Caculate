# scratch/r32_wl.py
"""光流/密度两条水线判据在真实视频上的逐帧对照。

关注点：视频**起始阶段**光流水线是否把水线判高（→ 高度偏高）。
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from Core.utils.app_paths import find_model_file
from Core.measurement.detector import ShipDetector
from Core.waterline.optical_flow import _to_gray

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
STEP = int(os.environ.get('STEP', '5'))
MAXF = int(os.environ.get('MAXF', '400'))
OUT = os.environ.get('OUT', 'scratch/r32_wl.json')


def main():
    det = ShipDetector(model_path=find_model_file('best.pt'))
    det.use_optical_flow = True
    det.use_waterline_detection = True
    det.set_source_context('video', VIDEO)

    cap = cv2.VideoCapture(VIDEO)
    wd = det.edge_extractor.waterline_detector

    prev_video = None
    prev_detected = None
    idx = -1
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % STEP != 0:
            continue
        if idx > MAXF:
            break

        gray = _to_gray(frame)

        # 用检测器拿到 bbox（只跑 YOLO，不跑全链路，省时间）
        boxes = det._run_detection(frame, frame, {'scale_x': 1.0, 'scale_y': 1.0})
        if not boxes:
            continue
        box = max(boxes, key=lambda b: b.get('confidence', 0))['bbox']
        x1, y1, x2, y2 = [int(v) for v in box]
        roi = wd.get_waterline_search_roi((x1, y1, x2, y2), frame.shape[:2],
                                         anchor_bottom=y2)

        rec = {'frame': idx, 'bbox': [x1, y1, x2, y2], 'roi': list(roi)}

        # A) 光流：上一**视频**帧
        if prev_video is not None:
            fi = wd.detect_waterline_by_flow(_to_gray(prev_video), gray, roi,
                                             frame.shape[1], prior_row=None,
                                             anchor_row=y2)
            rec['y_flow_video'] = fi['y_float'] if fi else None
            rec['conf_flow_video'] = round(fi['confidence'], 3) if fi else None
            rec['cam_vy_video'] = round(fi['camera_vy'], 3) if fi else None

        # B) 光流：上一**检测**帧（生产行为：prev_img 在每次检测末尾更新）
        if prev_detected is not None:
            fi = wd.detect_waterline_by_flow(_to_gray(prev_detected), gray, roi,
                                             frame.shape[1], prior_row=None,
                                             anchor_row=y2)
            rec['y_flow_det'] = fi['y_float'] if fi else None
            rec['conf_flow_det'] = round(fi['confidence'], 3) if fi else None

        # C) 密度法
        di = wd.detect_waterline_detailed(frame[roi[1]:roi[3], roi[0]:roi[2]],
                                          roi, frame.shape[1], prior_row=None)
        rec['y_density'] = di['y_float'] if di else None
        rec['conf_density'] = round(di['confidence'], 3) if di else None

        # D) 融合（光流 + 密度），传上一视频帧
        if prev_video is not None:
            fu = wd.detect_waterline_fused(frame, roi, prev_frame=prev_video,
                                           frame_width=frame.shape[1],
                                           anchor_bottom=y2, ship_id=0)
            if fu:
                rec['y_fused_video'] = fu['y_float']
                rec['mode'] = fu['fusion']['mode']
                rec['conf_fused'] = round(fu['confidence'], 3)
            else:
                rec['y_fused_video'] = None

        rows.append(rec)
        prev_video = frame.copy()
        prev_detected = frame.copy()

    with open(os.path.join(ROOT, OUT), 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=1)

    hdr = ('frame', 'bbox_bot', 'y_flowVid', 'conf', 'y_flowDet', 'y_dens',
           'conf_d', 'y_fused', 'mode')
    print('%-6s %-9s %-11s %-6s %-11s %-8s %-6s %-8s %s' % hdr)
    for r in rows:
        print('%-6d %-9d %-11s %-6s %-11s %-8s %-6s %-8s %s' % (
            r['frame'], r['bbox'][3],
            _f(r.get('y_flow_video')), _f(r.get('conf_flow_video')),
            _f(r.get('y_flow_det')), _f(r.get('y_density')),
            _f(r.get('conf_density')), _f(r.get('y_fused_video')),
            r.get('mode')))


def _f(v):
    if v is None:
        return '-'
    return ('%.1f' % v) if isinstance(v, float) else str(v)


if __name__ == '__main__':
    main()
