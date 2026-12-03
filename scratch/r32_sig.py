# -*- coding: utf-8 -*-
"""第三十二轮：光流判据的**信号选型**（决定性实验）。

在**相邻帧**（生产口径）上，对多种光流统计量做同样的"自上而下找交界"，
用密度塌陷法的落点 ``yd`` 作参照，比较各信号的

    命中率、落点偏差（均值/中位/最大绝对误差）、虚假早触发率

胜出的信号将被写进 ``detect_waterline_by_flow``。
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

# 每个信号： (名称, 是否"越大越是水", 阈值相对系数 k)
SIGNALS = ['coh_y', 'coh2', 'ratio_y', 'ratio2', 'turb', 'mag_med', 'med_abs_vx']


def build(prev, curr, box, det):
    H, W = curr.shape[:2]
    rx1, ry1, rx2, ry2 = det.get_waterline_search_roi(
        box, curr.shape, anchor_bottom=box[3])
    cy1 = max(0, ry1 - det.flow_ctx_up)
    cy2 = min(H, ry2 + det.flow_ctx_down)
    cx1 = max(0, rx1 - det.flow_ctx_x)
    cx2 = min(W, rx2 + det.flow_ctx_x)
    flow = det.compute_optical_flow(_to_gray(prev)[cy1:cy2, cx1:cx2],
                                    _to_gray(curr)[cy1:cy2, cx1:cx2])
    vx = flow[:, :, 0].astype(np.float64)
    vy = flow[:, :, 1].astype(np.float64)
    ch = vy.shape[0]
    anchor = int(box[3])

    row_mx = np.median(vx, axis=1)
    row_my = np.median(vy, axis=1)
    # 相机运动用**船体带**（ROI 顶部 → 框底）估计
    hlo = max(0, min(ch, ry1 - cy1))
    hhi = max(hlo + 1, min(ch, anchor - cy1))
    cam_x = float(np.median(row_mx[hlo:hhi]))
    cam_y = float(np.median(row_my[hlo:hhi]))

    rx = vx - cam_x
    ry = vy - cam_y
    q25, q75 = np.percentile(ry, [25, 75], axis=1)
    spread = np.maximum(q75 - q25, 0.0)
    mag = np.sqrt(vx * vx + vy * vy)

    sig = {
        'coh_y': np.abs(row_my - cam_y),
        'coh2': np.hypot(row_mx - cam_x, row_my - cam_y),
        'turb': spread,
        'mag_med': np.median(mag, axis=1),
        'med_abs_vx': np.abs(row_mx),
    }
    sig['ratio_y'] = sig['coh_y'] / (spread + 1e-3)
    sig['ratio2'] = sig['coh2'] / (mag.mean(axis=1) + 1e-3)

    # 船体参考带：取裁剪区**上半段**（框底以上 8 行以外），一定是船体
    hull_end = max(1, min(ch, anchor - 8 - cy1))
    ref = slice(0, hull_end)
    return sig, ref, cy1, anchor, hlo, hhi, ch


def crossing(sig, ref, cy1, anchor, hlo, hhi, ch, k=2.5, sustain=2,
             higher_is_water=True):
    """自船体下沿往下找第一个"越过阈值并持续"的行"""
    s = sig
    base_vals = s[ref]
    if base_vals.size == 0:
        return None, 0.0
    if higher_is_water:
        base = float(np.percentile(base_vals, 75))
        thr = max(k * base, 1e-9)
    else:
        base = float(np.percentile(base_vals, 25))
        thr = base / max(k, 1e-9)
    lo = max(hlo, min(ch - 1, hhi - 1))
    hi = min(ch - 1, anchor - cy1 + 25)
    for r in range(lo + 1, hi + 1):
        v = float(s[r])
        ok = (v > thr) if higher_is_water else (v < thr)
        if not ok:
            continue
        tail = s[r + 1: r + 1 + sustain]
        if tail.size < sustain:
            break
        if not all((float(t) > thr) if higher_is_water else (float(t) < thr)
                   for t in tail):
            continue
        return cy1 + r, thr
    return None, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=120)
    ap.add_argument('--k', type=float, default=2.5)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    rows = json.load(open(DIAG, encoding='utf-8'))
    refs = {int(r['frame']): r for r in rows if r.get('bbox')}

    det = ShipWaterlineDetector(find_model_file('best.pt'))
    cap = cv2.VideoCapture(VIDEO)
    idx = -1
    prev = None
    recs = []
    while len(recs) < args.count:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        ref = refs.get((idx // 5) * 5)
        if ref is None or prev is None:
            prev = fr
            continue
        box = tuple(int(v) for v in ref['bbox'])
        roi = det.get_waterline_search_roi(box, fr.shape[:2], anchor_bottom=box[3])
        di = det.detect_waterline_detailed(fr[roi[1]:roi[3], roi[0]:roi[2]],
                                           roi, fr.shape[1], prior_row=None)
        yd = None if di is None else float(di['y_float'])
        sig, ref_slice, cy1, anchor, hlo, hhi, ch = build(prev, fr, box, det)
        rec = {'frame': idx, 'yd': yd}
        for name in SIGNALS:
            higher = name not in ('turb',)
            y, thr = crossing(sig[name], ref_slice, cy1, anchor, hlo, hhi, ch,
                              k=args.k, higher_is_water=higher)
            rec[name] = None if y is None else round(float(y), 2)
        recs.append(rec)
        prev = fr
    cap.release()

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(recs, f, ensure_ascii=False, indent=1)

    print(f'{"signal":>12} {"命中":>6} {"命中率":>7} {"均值偏差":>9} {"中位偏差":>9} '
          f'{"MAE":>7} {"最大AE":>7}')
    for name in SIGNALS:
        ds = [r[name] - r['yd'] for r in recs
              if r[name] is not None and r['yd'] is not None]
        hit = sum(1 for r in recs if r[name] is not None)
        if not ds:
            print(f'{name:>12} {hit:6d} {hit / len(recs):7.2%}      ——')
            continue
        arr = np.array(ds)
        print(f'{name:>12} {len(ds):6d} {len(ds) / len(recs):7.2%} '
              f'{arr.mean():9.2f} {np.median(arr):9.2f} '
              f'{np.abs(arr).mean():7.2f} {np.abs(arr).max():7.2f}')


if __name__ == '__main__':
    main()
