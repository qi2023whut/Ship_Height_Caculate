# -*- coding: utf-8 -*-
"""把船底附近的区域放大画出来，标出行号，供肉眼确认真实水线。"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
OUT = os.path.join(ROOT, 'scratch')

Y0, Y1 = 555, 625
X0, X1 = 600, 1100


def main():
    cap = cv2.VideoCapture(VIDEO)
    for i in range(11):
        ok, fr = cap.read()
        if not ok:
            break
    cap.release()

    crop = fr[Y0:Y1, X0:X1]
    scale = 3
    big = cv2.resize(crop, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_NEAREST)
    for y in range(Y0, Y1):
        yy = (y - Y0) * scale
        cv2.line(big, (0, yy), (big.shape[1], yy), (0, 255, 255), 1)
        if y % 5 == 0:
            cv2.putText(big, str(y), (4, yy + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)
    path = os.path.join(OUT, 'crop_bottom.png')
    cv2.imwrite(path, big)
    print('wrote', path, big.shape)

    # 水平边缘密度剖面（Canny）
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    band = edges[Y0:Y1, X0:X1]
    dens = band.sum(axis=1) / 255.0
    print('\n行  水平边缘数')
    for i, d in enumerate(dens):
        y = Y0 + i
        bar = '#' * int(d / 12)
        print(f'{y:4d} {d:7.0f} {bar}')


if __name__ == '__main__':
    main()
