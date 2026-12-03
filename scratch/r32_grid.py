# -*- coding: utf-8 -*-
"""第三十二轮：判据参数的**离线网格搜索**（基于 r32_prof.json）。

对每种信号 / 方向 / 阈值系数组合，统计
    命中率、平均偏差、MAE、最大绝对误差
目标是找到"命中率高 + 偏差接近 0"的组合。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def signals(rec):
    mx = np.array(rec['row_mx'])
    my = np.array(rec['row_my'])
    sp = np.array(rec['spread'])
    cam_x = rec['cam_x']
    cam_y = rec['cam_y']
    return {
        'abs_mx': np.abs(mx),
        'abs_mx_res': np.abs(mx - cam_x),
        'abs_my': np.abs(my),
        'abs_my_res': np.abs(my - cam_y),
        'spread': sp,
        'ratio_mx': np.abs(mx) / (sp + 1e-3),
    }


def crossing(s, rec, k, higher, base_pct, sustain=2, offset=0):
    ch = rec['ch']
    hlo, hhi = rec['hlo'], rec['hhi']
    cy1, anchor = rec['cy1'], rec['anchor']
    # 船体参考带：裁剪区顶部 → 框底以上 8 行
    hull_end = max(1, min(ch, anchor - 8 - cy1))
    base_vals = s[:hull_end]
    if base_vals.size == 0:
        return None
    if higher:
        base = float(np.percentile(base_vals, base_pct))
        thr = base / k if k > 0 else base
    else:
        base = float(np.percentile(base_vals, 100 - base_pct))
        thr = base * k if k > 0 else base
    lo = max(hlo, min(ch - 1, hhi - 1))
    hi = min(ch - 1, anchor - cy1 + 25)
    for r in range(lo + 1, hi + 1):
        v = float(s[r])
        ok = (v > thr) if higher else (v < thr)
        if not ok:
            continue
        tail = s[r + 1: r + 1 + sustain]
        if tail.size < sustain:
            break
        if not all((float(t) > thr) if higher else (float(t) < thr) for t in tail):
            continue
        return cy1 + r + offset
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prof', default=os.path.join(ROOT, 'scratch', 'r32_prof.json'))
    ap.add_argument('--top', type=int, default=15)
    args = ap.parse_args()

    recs = json.load(open(args.prof, encoding='utf-8'))
    sigs = {name: signals(r) for name, r in
            ((n, r) for n, r in enumerate(recs))} if False else None

    results = []
    for name in ('abs_mx', 'abs_mx_res', 'abs_my', 'abs_my_res', 'spread',
                 'ratio_mx'):
        for higher in (True, False):
            for base_pct in (25, 50, 75):
                for k in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5,
                          2.0, 3.0):
                    for offset in (0,):
                        ds, hits = [], 0
                        for rec in recs:
                            s = signals(rec)
                            y = crossing(s[name], rec, k, higher, base_pct,
                                         offset=offset)
                            if y is None:
                                continue
                            hits += 1
                            if rec['yd'] is not None:
                                ds.append(y - rec['yd'])
                        if not ds:
                            continue
                        arr = np.array(ds)
                        results.append({
                            'sig': name, 'higher': higher, 'base_pct': base_pct,
                            'k': k, 'offset': offset,
                            'hit': hits / len(recs),
                            'bias': float(arr.mean()),
                            'mae': float(np.abs(arr).mean()),
                            'maxae': float(np.abs(arr).max()),
                            'p90': float(np.percentile(np.abs(arr), 90)),
                        })

    # 先按命中率过滤（命中率低的不可能进生产），再按 MAE 排
    good = [r for r in results if r['hit'] >= 0.5]
    good.sort(key=lambda r: (r['mae'], -r['hit']))
    print(f'{"signal":>11} {"hi?":>5} {"bp":>3} {"k":>5} {"命中":>6} '
          f'{"偏差":>7} {"MAE":>6} {"P90":>6} {"最大":>6}')
    for r in good[:args.top]:
        print(f'{r["sig"]:>11} {str(r["higher"]):>5} {r["base_pct"]:3d} '
              f'{r["k"]:5.2f} {r["hit"]:6.1%} {r["bias"]:7.2f} {r["mae"]:6.2f} '
              f'{r["p90"]:6.2f} {r["maxae"]:6.2f}')

    print('\n--- 不限命中率的 Top10 ---')
    results.sort(key=lambda r: (r['mae'], -r['hit']))
    for r in results[:10]:
        print(f'{r["sig"]:>11} {str(r["higher"]):>5} {r["base_pct"]:3d} '
              f'{r["k"]:5.2f} {r["hit"]:6.1%} {r["bias"]:7.2f} {r["mae"]:6.2f} '
              f'{r["p90"]:6.2f} {r["maxae"]:6.2f}')


if __name__ == '__main__':
    main()
