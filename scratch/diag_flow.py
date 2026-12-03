# -*- coding: utf-8 -*-
"""光流判据内部剖面诊断：为什么 Farneback 判据判不出水线。"""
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


def main():
    cap = cv2.VideoCapture(VIDEO)
    frames = []
    for _ in range(40):
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()

    det = ShipWaterlineDetector(find_model_file('best.pt'))
    box = (515, 412, 1169, 585)
    prev = frames[10]
    curr = frames[11]

    roi = det.get_waterline_search_roi(box, curr.shape, anchor_bottom=box[3])
    print('ROI-B =', roi)

    H, W = curr.shape[:2]
    rx1, ry1, rx2, ry2 = [int(v) for v in roi]
    cy1 = max(0, ry1 - det.flow_ctx_up)
    cy2 = min(H, ry2 + det.flow_ctx_down)
    cx1 = max(0, rx1 - det.flow_ctx_x)
    cx2 = min(W, rx2 + det.flow_ctx_x)
    print('crop rows', cy1, cy2, 'cols', cx1, cx2)

    flow = det.compute_optical_flow(_to_gray(prev)[cy1:cy2, cx1:cx2],
                                    _to_gray(curr)[cy1:cy2, cx1:cx2])
    vy = flow[:, :, 1].astype(np.float64)
    ch = vy.shape[0]
    row_med = np.median(vy, axis=1)
    anchor_row = box[3]
    hull_lo = max(0, min(ch, ry1 - cy1))
    hull_hi = max(hull_lo + 1, min(ch, anchor_row - cy1))
    band = row_med[hull_lo:hull_hi]
    camera_vy = float(np.median(band))
    resid = vy - camera_vy
    q25, q75 = np.percentile(resid, [25, 75], axis=1)
    turb = np.maximum(q75 - q25, 0.0)
    hull_turb = turb[hull_lo:hull_hi]
    base = float(np.percentile(hull_turb, 30))
    print(f'camera_vy={camera_vy:.3f} base={base:.4f} hull_lo={hull_lo} hull_hi={hull_hi}')

    anchor_crop = anchor_row - cy1
    roi_bottom_crop = ry2 - cy1
    search_lo = max(hull_lo, min(ch - 1, hull_hi - 1))
    search_hi = min(ch - 1, roi_bottom_crop,
                    max(anchor_crop, roi_bottom_crop) + det.flow_max_below_anchor)
    print(f'search rows {search_lo}..{search_hi} (global {cy1+search_lo}..{cy1+search_hi})')

    band_rows = max(3, int(det.flow_water_band_rows))
    print(f'\n{"row":>5} {"glob":>5} {"turb":>8} {"med":>8} {"thr":>8} '
          f'{"t[r-1]":>8} {"ok?":>4}')
    for r in range(search_lo + 1, search_hi + 1):
        below = turb[r:r + band_rows]
        if below.size < 3:
            print(r, 'below.size<3')
            break
        w_level = float(np.median(below))
        if w_level < det.flow_turb_floor:
            thr = None
            print(f'{r:5d} {cy1+r:5d} {turb[r]:8.4f} {w_level:8.4f} '
                  f'{"-":>8} {turb[r-1]:8.4f}  w<f')
            continue
        cand_thr = max(det.flow_turb_k * base,
                       det.flow_turb_rel * w_level,
                       det.flow_turb_floor)
        tail = turb[r + 1: r + 1 + det.flow_sustain_rows]
        ok_prev = turb[r - 1] <= cand_thr * det.flow_ramp_ratio
        ok_cross = turb[r] > cand_thr
        ok_tail = tail.size >= det.flow_sustain_rows and float(np.mean(tail)) > cand_thr
        print(f'{r:5d} {cy1+r:5d} {turb[r]:8.4f} {w_level:8.4f} {cand_thr:8.4f} '
              f'{turb[r-1]:8.4f}  '
              f'{"PASS" if (ok_prev and ok_cross and ok_tail) else "-"} '
              f'[prev={ok_prev} cross={ok_cross} tail={ok_tail} '
              f'tailmean={float(np.mean(tail)) if tail.size else -1:.4f}]')

    print('\n船体带湍动:', np.round(hull_turb, 4))
    print('\n全剖面 turb（全局行号: 值）:')
    for i in range(hull_lo - 3, min(ch, hull_hi + 40)):
        print(f'  {cy1+i:5d} {turb[i]:8.4f}')


if __name__ == '__main__':
    main()
