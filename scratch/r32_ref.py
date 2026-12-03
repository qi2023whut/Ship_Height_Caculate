# -*- coding: utf-8 -*-
"""客观参照：船体轮廓下沿（最暗→最亮的一跳）在哪里。

船在画面里是个**暗色剪影**，船体没入水面处会出现"暗→亮"的强亮度跃变，
这条跃变就是**可见的水线**。用它作为第三方参照，比较
密度法落点与光流落点谁更接近它。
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

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
DIAG = os.path.join(ROOT, 'scratch', 'diag_full.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--step', type=int, default=120)
    ap.add_argument('--band', type=int, default=30)
    args = ap.parse_args()

    rows = json.load(open(DIAG, encoding='utf-8'))
    refs = {int(r['frame']): r for r in rows if r.get('bbox')}

    cap = cv2.VideoCapture(VIDEO)
    idx = -1
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if idx not in refs or idx % args.step:
            continue
        ref = refs[idx]
        x1, y1, x2, y2 = [int(v) for v in ref['bbox']]
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float64)
        # 取船体中段（避开首尾），横向平均
        mx1 = x1 + int((x2 - x1) * 0.25)
        mx2 = x1 + int((x2 - x1) * 0.75)
        top = y2 - args.band
        bot = min(y2 + args.band, gray.shape[0])
        prof = gray[top:bot, mx1:mx2].mean(axis=1)
        # 梯度（向下为正 = 变亮）
        grad = np.diff(prof)
        # 最强的"变亮"跳变（船体 → 水面）
        k = int(np.argmax(grad))
        jump_row = top + k + 1
        # 最强的"变暗"跳变（水面 → 船体阴影/吃水线）
        k2 = int(np.argmin(grad))
        jump_dark = top + k2 + 1
        out.append({'frame': idx, 'bbox': [x1, y1, x2, y2],
                    'yd': ref.get('yd'), 'yf': ref.get('yf'),
                    'jump_up_row': jump_row, 'jump_up_val': round(float(grad[k]), 2),
                    'jump_dn_row': jump_dark, 'jump_dn_val': round(float(grad[k2]), 2),
                    'profile': [round(float(v), 1) for v in prof],
                    'top': top})
        print(f'frame {idx}: bbox_bot={y2} yd={ref.get("yd")} '
              f'yf={ref.get("yf")} | 变亮跳变 row={jump_row} '
              f'(Δ{grad[k]:+.1f}) | 变暗跳变 row={jump_dark} (Δ{grad[k2]:+.1f})')
        print('   prof ' + ' '.join(f'{v:.0f}' for v in prof))
        if len(out) >= args.frames:
            break
    cap.release()
    with open(os.path.join(ROOT, 'scratch', 'r32_ref.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
