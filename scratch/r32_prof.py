# -*- coding: utf-8 -*-
"""第三十二轮：把逐帧的光流剖面**dump 出来**，供离线网格搜索判据参数。

相邻帧（生产口径），每帧记录一条剖面 + 密度法参照落点。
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
import numpy as np  # noqa: E402

from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.waterline.optical_flow import ShipWaterlineDetector, _to_gray  # noqa: E402

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
DIAG = os.path.join(ROOT, 'scratch', 'diag_full.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=150)
    ap.add_argument('--out', default='scratch/r32_prof.json')
    ap.add_argument('--start', type=int, default=0)
    args = ap.parse_args()

    rows = json.load(open(DIAG, encoding='utf-8'))
    refs = {int(r['frame']): r for r in rows if r.get('bbox')}

    det = ShipWaterlineDetector(find_model_file('best.pt'))
    cap = cv2.VideoCapture(VIDEO)
    idx = -1
    prev = None
    out = []
    while len(out) < args.count:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        ref = refs.get((idx // 5) * 5)
        if ref is None or prev is None or idx < args.start:
            prev = fr
            continue
        box = tuple(int(v) for v in ref['bbox'])
        H, W = fr.shape[:2]
        rx1, ry1, rx2, ry2 = det.get_waterline_search_roi(
            box, fr.shape[:2], anchor_bottom=box[3])
        cy1 = max(0, ry1 - det.flow_ctx_up)
        cy2 = min(H, ry2 + det.flow_ctx_down)
        cx1 = max(0, rx1 - det.flow_ctx_x)
        cx2 = min(W, rx2 + det.flow_ctx_x)
        flow = det.compute_optical_flow(_to_gray(prev)[cy1:cy2, cx1:cx2],
                                        _to_gray(fr)[cy1:cy2, cx1:cx2])
        vx = flow[:, :, 0].astype(np.float64)
        vy = flow[:, :, 1].astype(np.float64)
        row_mx = np.median(vx, axis=1)
        row_my = np.median(vy, axis=1)
        ch = vy.shape[0]
        anchor = int(box[3])
        hlo = max(0, min(ch, ry1 - cy1))
        hhi = max(hlo + 1, min(ch, anchor - cy1))
        cam_x = float(np.median(row_mx[hlo:hhi]))
        cam_y = float(np.median(row_my[hlo:hhi]))
        q25, q75 = np.percentile(vy - cam_y, [25, 75], axis=1)
        roi = det.get_waterline_search_roi(box, fr.shape[:2], anchor_bottom=box[3])
        di = det.detect_waterline_detailed(fr[roi[1]:roi[3], roi[0]:roi[2]],
                                           roi, fr.shape[1], prior_row=None)
        out.append({
            'frame': idx, 'bbox': list(box), 'anchor': anchor, 'cy1': cy1,
            'hlo': hlo, 'hhi': hhi, 'ch': ch,
            'row_mx': [round(float(v), 5) for v in row_mx],
            'row_my': [round(float(v), 5) for v in row_my],
            'spread': [round(float(v), 5) for v in np.maximum(q75 - q25, 0.0)],
            'cam_x': round(cam_x, 5), 'cam_y': round(cam_y, 5),
            'yd': None if di is None else round(float(di['y_float']), 3),
        })
        prev = fr
    cap.release()
    with open(os.path.join(ROOT, args.out), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    print('wrote', args.out, len(out))


if __name__ == '__main__':
    main()
