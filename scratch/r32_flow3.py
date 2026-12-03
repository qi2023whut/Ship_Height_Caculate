# -*- coding: utf-8 -*-
"""第三十二轮：光流判据重写前的信号选型实验。

用真实视频 + 已有的检测框，对比几种"船-水交界"信号在**真实水线**附近的
表现，目标是找到一个**单调、跨帧稳定**的判据，取代当前那个
"湍动突增"（实测方向是反的）判据。

参考真值：密度塌陷法的落点 ``yd``（来自 diag_full.json）。

用法::

    D:/Anaconda_XQQ/envs/ship/python.exe scratch/r32_flow3.py --frames 20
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


def load_refs():
    rows = json.load(open(DIAG, encoding='utf-8'))
    return {int(r['frame']): r for r in rows if r.get('bbox')}


def profile(prev, curr, box, det):
    """返回 (cy1, coh, ratio, spread, row_med, camera_vy, hull_lo, hull_hi)"""
    H, W = curr.shape[:2]
    rx1, ry1, rx2, ry2 = det.get_waterline_search_roi(
        box, curr.shape, anchor_bottom=box[3])
    cy1 = max(0, ry1 - det.flow_ctx_up)
    cy2 = min(H, ry2 + det.flow_ctx_down)
    cx1 = max(0, rx1 - det.flow_ctx_x)
    cx2 = min(W, rx2 + det.flow_ctx_x)
    flow = det.compute_optical_flow(_to_gray(prev)[cy1:cy2, cx1:cx2],
                                    _to_gray(curr)[cy1:cy2, cx1:cx2])
    vy = flow[:, :, 1].astype(np.float64)
    row_med = np.median(vy, axis=1)
    ch = vy.shape[0]
    anchor_row = int(box[3])
    hull_lo = max(0, min(ch, ry1 - cy1))
    hull_hi = max(hull_lo + 1, min(ch, anchor_row - cy1))
    camera_vy = float(np.median(row_med[hull_lo:hull_hi]))
    resid = vy - camera_vy
    q25, q75 = np.percentile(resid, [25, 75], axis=1)
    spread = np.maximum(q75 - q25, 0.0)
    coh = np.abs(row_med - camera_vy)
    ratio = coh / (spread + 1e-3)
    return cy1, coh, ratio, spread, row_med, camera_vy, hull_lo, hull_hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=20)
    ap.add_argument('--step', type=int, default=40)
    ap.add_argument('--dump', default='')
    args = ap.parse_args()

    refs = load_refs()
    det = ShipWaterlineDetector(find_model_file('best.pt'))

    cap = cv2.VideoCapture(VIDEO)
    prev = None
    idx = -1
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if prev is not None and idx in refs and (idx % args.step == 0):
            ref = refs[idx]
            box = tuple(int(v) for v in ref['bbox'])
            cy1, coh, ratio, spread, row_med, cam, hlo, hhi = profile(
                prev, fr, box, det)
            anchor = int(box[3])
            rows = []
            for g in range(anchor - 14, anchor + 22):
                i = g - cy1
                if i < 0 or i >= len(coh):
                    continue
                rows.append({'row': g, 'coh': round(float(coh[i]), 5),
                             'ratio': round(float(ratio[i]), 3),
                             'spread': round(float(spread[i]), 4),
                             'in_hull': bool(hlo <= i < hhi)})
            rec = {'frame': idx, 'bbox': list(box), 'anchor': anchor,
                   'yd': ref.get('yd'), 'cam': round(cam, 4),
                   'hull_lo': hlo, 'hull_hi': hhi, 'rows': rows}
            out.append(rec)
            print(f'--- frame {idx} anchor={anchor} yd={ref.get("yd")} '
                  f'cam={cam:.4f}')
            for r in rows:
                mark = '  H' if r['in_hull'] else ''
                print(f'   row {r["row"]:5d} coh={r["coh"]:9.5f} '
                      f'ratio={r["ratio"]:9.3f} spread={r["spread"]:8.4f}{mark}')
            if len(out) >= args.frames:
                break
        prev = fr
    cap.release()

    if args.dump:
        with open(args.dump, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print('wrote', args.dump)


if __name__ == '__main__':
    main()
