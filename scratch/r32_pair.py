# -*- coding: utf-8 -*-
"""第三十二轮：按**生产口径**（相邻帧）统计两条水线判据的表现。

生产链路里光流判据拿到的是**上一检测帧**（相邻帧），
所以必须在 step=1 的条件下重新统计"光流落点 vs 密度落点"，
否则会低估光流判据的触发率与偏差。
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
    ap.add_argument('--count', type=int, default=200)
    ap.add_argument('--out', default='')
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--k', type=float, default=0.0)
    ap.add_argument('--pct', type=int, default=0)
    args = ap.parse_args()

    rows = json.load(open(DIAG, encoding='utf-8'))
    refs = {int(r['frame']): r for r in rows if r.get('bbox')}

    det = ShipWaterlineDetector(find_model_file('best.pt'))
    if args.k > 0:
        det.flow_coh_k = args.k
    if args.pct > 0:
        det.flow_coh_pct = args.pct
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
        if ref is None or prev is None or idx % args.step:
            prev = fr
            continue
        box = tuple(int(v) for v in ref['bbox'])
        roi = det.get_waterline_search_roi(box, fr.shape[:2], anchor_bottom=box[3])
        rec = {'frame': idx, 'bbox': list(box)}
        fi = det.detect_waterline_by_flow(_to_gray(prev), _to_gray(fr), roi,
                                         fr.shape[1], prior_row=None,
                                         anchor_row=box[3])
        rec['yf'] = None if fi is None else round(float(fi['y_float']), 2)
        rec['cf'] = 0.0 if fi is None else round(float(fi['confidence']), 3)
        di = det.detect_waterline_detailed(fr[roi[1]:roi[3], roi[0]:roi[2]],
                                           roi, fr.shape[1], prior_row=None)
        rec['yd'] = None if di is None else round(float(di['y_float']), 2)
        rec['cd'] = 0.0 if di is None else round(float(di['confidence']), 3)
        out.append(rec)
        prev = fr
    cap.release()

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=1)

    n = len(out)
    hits = [r for r in out if r['yf'] is not None and r['yd'] is not None]
    print(f'帧数 {n}；光流命中 {sum(1 for r in out if r["yf"] is not None)}；'
          f'密度命中 {sum(1 for r in out if r["yd"] is not None)}；'
          f'两者都有 {len(hits)}')
    if hits:
        d = np.array([r['yf'] - r['yd'] for r in hits])
        print('光流−密度：均值 %.2f 中位 %.2f 最小 %.2f 最大 %.2f 标准差 %.2f'
              % (d.mean(), np.median(d), d.min(), d.max(), d.std()))
        for r in hits:
            print('  f%-5d yf=%8.2f yd=%8.2f d=%+6.2f cf=%.2f cd=%.2f'
                  % (r['frame'], r['yf'], r['yd'], r['yf'] - r['yd'],
                     r['cf'], r['cd']))


if __name__ == '__main__':
    main()
