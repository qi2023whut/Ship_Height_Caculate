# -*- coding: utf-8 -*-
"""第三十二轮：判据参数精细网格搜索（围绕 abs_my_res 展开）。

额外扫描：
  · 船体参考带的取法（裁剪区顶部 / ROI 顶部）
  · 阈值系数 k（阈值 = 参考带水平 / k）
  · 持续行数 sustain
  · 亚像素插值（开关）
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_signal(rec):
    mx = np.array(rec['row_mx'])
    my = np.array(rec['row_my'])
    sp = np.array(rec['spread'])
    cam_x, cam_y = rec['cam_x'], rec['cam_y']
    return {
        'abs_my_res': np.abs(my - cam_y),
        'abs_mx_res': np.abs(mx - cam_x),
        'coh2': np.hypot(mx - cam_x, my - cam_y),
        'coh2_over_spread': np.hypot(mx - cam_x, my - cam_y) / (sp + 1e-3),
    }


def hull_band(rec, mode):
    ch, cy1, anchor = rec['ch'], rec['cy1'], rec['anchor']
    hlo = rec['hlo']
    if mode == 'crop':
        end = max(1, min(ch, anchor - 8 - cy1))
        return 0, end
    if mode == 'roi':
        return hlo, max(hlo + 1, min(ch, anchor - 3 - cy1))
    if mode == 'crop_wide':
        end = max(1, min(ch, anchor - 20 - cy1))
        return 0, end
    return 0, max(1, min(ch, anchor - 8 - cy1))


def crossing(s, rec, k, band, base_pct, sustain, subpix):
    ch, cy1, anchor = rec['ch'], rec['cy1'], rec['anchor']
    hlo, hhi = rec['hlo'], rec['hhi']
    b0, b1 = hull_band(rec, band)
    vals = s[b0:b1]
    if vals.size == 0:
        return None
    base = float(np.percentile(vals, base_pct))
    thr = base / k
    lo = max(hlo, min(ch - 1, hhi - 1))
    hi = min(ch - 1, anchor - cy1 + 25)
    for r in range(lo + 1, hi + 1):
        v = float(s[r])
        if v <= thr:
            continue
        tail = s[r + 1: r + 1 + sustain]
        if tail.size < sustain:
            break
        if not all(float(t) > thr for t in tail):
            continue
        if subpix and r - 1 >= 0:
            v0 = float(s[r - 1])
            denom = v - v0
            frac = 0.0 if denom <= 0 else min(max((thr - v0) / denom, 0.0), 1.0)
            return cy1 + (r - 1) + frac
        return cy1 + r
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prof', default=os.path.join(ROOT, 'scratch', 'r32_prof.json'))
    ap.add_argument('--top', type=int, default=20)
    args = ap.parse_args()

    recs = json.load(open(args.prof, encoding='utf-8'))
    sigs = [build_signal(r) for r in recs]
    results = []
    for name in ('abs_my_res', 'abs_mx_res', 'coh2', 'coh2_over_spread'):
        for band in ('crop', 'roi', 'crop_wide'):
            for base_pct in (50, 60, 75, 85):
                for k in (1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5):
                    for sustain in (2, 3):
                        for subpix in (False, True):
                            ds, hits = [], 0
                            for rec, s in zip(recs, sigs):
                                y = crossing(s[name], rec, k, band, base_pct,
                                             sustain, subpix)
                                if y is None:
                                    continue
                                hits += 1
                                if rec['yd'] is not None:
                                    ds.append(y - rec['yd'])
                            if len(ds) < 0.5 * len(recs):
                                continue
                            arr = np.array(ds)
                            results.append({
                                'sig': name, 'band': band, 'bp': base_pct,
                                'k': k, 'sus': sustain, 'sub': subpix,
                                'hit': hits / len(recs), 'bias': float(arr.mean()),
                                'mae': float(np.abs(arr).mean()),
                                'p90': float(np.percentile(np.abs(arr), 90)),
                                'maxae': float(np.abs(arr).max()),
                                'sd': float(arr.std()),
                            })
    results.sort(key=lambda r: (r['mae'], r['sd']))
    print(f'{"signal":>16} {"band":>9} {"bp":>3} {"k":>4} {"sus":>3} {"sub":>5} '
          f'{"命中":>6} {"偏差":>7} {"MAE":>6} {"P90":>6} {"最大":>6} {"SD":>5}')
    for r in results[:args.top]:
        print(f'{r["sig"]:>16} {r["band"]:>9} {r["bp"]:3d} {r["k"]:4.1f} '
              f'{r["sus"]:3d} {str(r["sub"]):>5} {r["hit"]:6.1%} {r["bias"]:7.2f} '
              f'{r["mae"]:6.2f} {r["p90"]:6.2f} {r["maxae"]:6.2f} {r["sd"]:5.2f}')


if __name__ == '__main__':
    main()
