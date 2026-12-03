# -*- coding: utf-8 -*-
"""对比多种流场信号在船-水交界处的表现，找出真正能定位水线的那个。"""
from __future__ import annotations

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
Y0, Y1 = 555, 615


def signals(prev, curr, box, det):
    H, W = curr.shape[:2]
    rx1, ry1, rx2, ry2 = det.get_waterline_search_roi(box, curr.shape,
                                                       anchor_bottom=box[3])
    cy1 = max(0, ry1 - 45)
    cy2 = min(H, ry2 + 45)
    cx1 = max(0, rx1 - 12)
    cx2 = min(W, rx2 + 12)
    flow = det.compute_optical_flow(_to_gray(prev)[cy1:cy2, cx1:cx2],
                                    _to_gray(curr)[cy1:cy2, cx1:cx2])
    vy = flow[:, :, 1].astype(np.float64)
    vx = flow[:, :, 0].astype(np.float64)
    mag = np.sqrt(vx * vx + vy * vy)
    anchor_row = box[3]
    hull_lo = max(0, min(vy.shape[0], ry1 - cy1))
    hull_hi = max(hull_lo + 1, min(vy.shape[0], anchor_row - cy1))
    cam = float(np.median(np.median(vy, axis=1)[hull_lo:hull_hi]))
    resid = vy - cam
    out = {
        'cam': cam,
        'turb_iqr': np.percentile(resid, 75, axis=1) - np.percentile(resid, 25, axis=1),
        'std_vy': resid.std(axis=1),
        'absmed_vy': np.abs(np.median(resid, axis=1)),
        'meanabs_vy': np.abs(resid).mean(axis=1),
        'mag': mag.mean(axis=1),
        'mag_med': np.median(mag, axis=1),
        'iqr_vx': np.percentile(vx, 75, axis=1) - np.percentile(vx, 25, axis=1),
    }
    return out, cy1


def main():
    cap = cv2.VideoCapture(VIDEO)
    frames = []
    for _ in range(60):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    det = ShipWaterlineDetector(find_model_file('best.pt'))
    box = (515, 412, 1169, 585)

    for pair in [(10, 11), (30, 33), (40, 43)]:
        sig, cy1 = signals(frames[pair[0]], frames[pair[1]], box, det)
        print(f'\n===== frames {pair} -> {pair[1]} (cam={sig["cam"]:.3f}) =====')
        hdr = ''.join(f'{k:>13}' for k in sig if k != 'cam')
        print(f'{"row":>5}{hdr}')
        for g in range(Y0, Y1):
            i = g - cy1
            if i < 0 or i >= len(sig['mag']):
                continue
            vals = ''.join(f'{sig[k][i]:13.4f}' for k in sig if k != 'cam')
            mark = ''
            if g in (585, 586, 587, 588):
                mark = '  <== 候选水线'
            print(f'{g:5d}{vals}{mark}')


if __name__ == '__main__':
    main()
