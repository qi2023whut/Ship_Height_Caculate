#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/render_label_preview.py —— 标注可视化预览

交付反馈里最直观的两条意见是：

* 「船舶的标注框看的不清晰，颜色太鲜亮了」
* 「框的字体也太大了，会有遮挡」

这个脚本**不依赖相机、不依赖视频**，直接造一张合成画面，用项目自己的
绘制代码（``Core.measurement.drawing``）渲染出来，输出到 ``out/`` 目录，
用来在不开相机的情况下核对：

1. 检测框在浅色船体 / 深色海面上是否都看得清；
2. 标签卡片的高度相对船体高度是多少（遮挡比例）；
3. 航迹尾迹、残影框、分割掩膜叠加是不是"太亮"。

同时把量化指标打印出来（调色板饱和度、字号、卡片高度占比）。

运行：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/render_label_preview.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import cv2  # noqa: E402

from Core.measurement.drawing import (  # noqa: E402
    TRACK_PALETTE, draw_results, default_draw_options,
)
from Core.measurement.types import ShipDetectionResult  # noqa: E402


def _synthetic_scene(w: int = 1920, h: int = 1080) -> np.ndarray:
    """造一张"海面 + 白船体"的合成画面（够用来看标注对比度）"""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # 天空（上半）→ 海面（下半）
    for y in range(h):
        if y < h // 2:
            t = y / max(1, h // 2)
            img[y, :] = (int(190 - 30 * t), int(170 - 20 * t), int(140 - 10 * t))
        else:
            t = (y - h // 2) / max(1, h - h // 2)
            img[y, :] = (int(120 - 40 * t), int(70 - 25 * t), int(45 - 15 * t))
    # 几条波浪线
    rng = np.random.RandomState(3)
    for _ in range(40):
        y = int(rng.randint(h // 2, h))
        x = int(rng.randint(0, w - 200))
        cv2.line(img, (x, y), (x + int(rng.randint(80, 220)), y),
                 (int(rng.randint(70, 140)), int(rng.randint(60, 110)),
                  int(rng.randint(40, 80)), 1))
    # 一条白色船体（浅色 —— 最容易让细线框"消失"）
    x1, y1, x2, y2 = 520, 700, 1180, 830
    cv2.rectangle(img, (x1, y1), (x2, y2), (238, 238, 240), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (180, 180, 185), 2)
    # 桅杆
    cv2.rectangle(img, (830, 560), (852, y1), (225, 225, 230), -1)
    return img


def _ship(bbox, height: float, raw: float, track_id: int = 1,
          mmsi: str = '') -> ShipDetectionResult:
    x1, y1, x2, y2 = bbox
    return ShipDetectionResult(
        bbox=tuple(int(v) for v in bbox),
        confidence=0.87,
        height=height,
        y_water=int(y2),
        y_top=int(y1),
        used_distance=1500.0,
        raw_height=raw,
        track_id=track_id,
        mmsi=mmsi,
        error_analysis={
            'raw_height': raw,
            'corrected_height': height,
            'correction_amount': height - raw,
            'correction_ratio': (height - raw) / raw * 100.0 if raw else 0.0,
            'e1_edge': height - raw,
            'e2_attitude': 0.0,
            'e_total': height - raw,
            'e1_edge_px': 6.0,
            'e1_edge_equivalent_m': height - raw,
            'meters_per_pixel': 0.02,
            'corrections_enabled': {'edge': True, 'ship_attitude': True},
        },
    )


def main() -> int:
    out_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'out')
    os.makedirs(out_dir, exist_ok=True)

    img = _synthetic_scene()
    ships = [
        _ship((520, 700, 1180, 830), 12.86, 12.31, track_id=1),
        _ship((1320, 760, 1620, 860), 8.42, 8.42, track_id=2, mmsi='413000001'),
    ]

    trails = {
        1: [(520 + i * 12, 700 + i * 2, 1180 + i * 12, 830 + i * 2)
            for i in range(12)],
        2: [(1320 - i * 10, 760, 1620 - i * 10, 860) for i in range(8)],
    }

    opts = default_draw_options()
    opts['show_labels'] = True
    opts['show_trails'] = True
    opts['show_height_dimension'] = True
    opts['show_segmentation'] = True

    out = draw_results(img.copy(), ships, {}, {'original_size': (1080, 1920)},
                       trails=trails, options=opts)
    path = os.path.join(out_dir, 'label_preview.png')
    cv2.imwrite(path, out)
    print(f'预览图已保存: {path}')

    # ---- 量化指标 ----
    print('\n[调色板饱和度]（越高越刺眼；目标：明显低于系统原色）')
    max_sat = 0.0
    for color in TRACK_PALETTE:
        b, g, r = [float(c) for c in color]
        mx, mn = max(b, g, r), min(b, g, r)
        sat = 0.0 if mx <= 0 else (mx - mn) / mx
        max_sat = max(max_sat, sat)
        print(f'  BGR{color}  饱和度 {sat:.2f}')
    print(f'  最大饱和度 {max_sat:.2f}（原系统色为 1.00）')

    print('\n[遮挡比例]（标签卡片高度 / 船体像素高度）')
    h_img = img.shape[0]
    ref = max(640, min(img.shape[1], h_img))
    scale = max(0.6, ref / 1000.0)
    fs_body = max(11, int(round(13 * scale)))
    fs_small = max(10, int(round(11 * scale)))
    fs_head = max(11, fs_body)
    fs_value = max(12, fs_body + 1)
    fs_note = max(9, fs_small)
    # 复算卡片高度（与 _draw_ship_label 的排版一致）
    from Core.measurement.drawing import _text_size
    head_h = _text_size('船舶 #1', fs_head, True)[1]
    r1_h = max(_text_size('12.86 m', fs_value, True)[1],
               _text_size('距离 1500 m', fs_note, False)[1])
    r2_h = max(_text_size('原始 12.31 m', fs_note, False)[1],
               _text_size('改正 +0.55 m', fs_note, False)[1],
               _text_size('置信度 87%', fs_note, False)[1])
    pad, gap = 7, 3
    card_h = max(head_h, r2_h) + pad * 2 + gap + r1_h + gap + r2_h
    ship_h = 830 - 700
    print(f'  字号: 正文 {fs_body}px / 数值 {fs_value}px / 脚注 {fs_note}px')
    print(f'  卡片高度 {card_h}px，船体高度 {ship_h}px → 遮挡 {card_h / ship_h:.0%}')

    ok = True
    if max_sat > 0.75:
        print('  ✗ 调色板仍然过于鲜艳')
        ok = False
    else:
        print('  ✓ 调色板已降到低饱和')
    if card_h / ship_h > 0.6:
        print('  ✗ 标签卡片仍然过大，遮挡明显')
        ok = False
    else:
        print('  ✓ 标签卡片高度已降到可接受范围')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
