# scratch/r32_profile.py
"""逐行剖面：把 ROI 内每一行的灰度统计打出来，用于人工判定"真正的水线行"。

同时打印密度法与光流法的落点，便于对照。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from Core.utils.app_paths import find_model_file
from Core.measurement.detector import ShipDetector
from Core.waterline.optical_flow import _to_gray

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
FRAME = int(os.environ.get('FRAME', '300'))


def main():
    det = ShipDetector(model_path=find_model_file('best.pt'))
    det.use_optical_flow = True
    cap = cv2.VideoCapture(VIDEO)
    prev = None
    cur = None
    i = -1
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i == FRAME - 1:
            prev = f.copy()
        if i == FRAME:
            cur = f.copy()
            break

    boxes = det._run_detection(cur, cur, {'scale_x': 1.0, 'scale_y': 1.0})
    box = max(boxes, key=lambda b: b.get('confidence', 0))['bbox']
    x1, y1, x2, y2 = [int(v) for v in box]
    print('frame', FRAME, 'bbox', box)

    wd = det.edge_extractor.waterline_detector
    roi = wd.get_waterline_search_roi((x1, y1, x2, y2), cur.shape[:2],
                                     anchor_bottom=y2)
    print('roi', roi, '  (框底=%d, ROI 上=%d, 下=%d)' % (y2, roi[1], roi[3]))

    roi_img = cur[roi[1]:roi[3], roi[0]:roi[2]]
    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    print('%6s %8s %8s %8s %8s' % ('row', 'mean', 'std', 'sobY', 'lap'))
    for r in range(gray.shape[0]):
        print('%6d %8.1f %8.1f %8.1f %8.1f' % (
            roi[1] + r, gray[r].mean(), gray[r].std(),
            sobel_y[r].mean(), lap[r].mean()))

    di = wd.detect_waterline_detailed(roi_img, roi, cur.shape[1], prior_row=None)
    print('密度法 ->', di['y_float'] if di else None, 'conf',
          di['confidence'] if di else None)
    fi = wd.detect_waterline_by_flow(_to_gray(prev), _to_gray(cur), roi,
                                     cur.shape[1], prior_row=None, anchor_row=y2)
    if fi:
        print('光流法 ->', fi['y_float'], 'conf', fi['confidence'])
        p = fi['profile']
        print('base=%.4f thr=%.4f cross_row=%s cam_vy=%.3f' % (
            p['base'], p['threshold'], p['cross_row'], p['camera_vy']))
        turb = p['turbulence']
        print('turbulence profile:')
        for k, v in enumerate(turb):
            print('   %4d  %.4f' % (roi[1] - 45 + k, v))
    else:
        print('光流法 -> None')


if __name__ == '__main__':
    main()
