# scratch/r32_cmp.py
"""三方对照：分割下沿（prior） / 密度法水线 / 光流法水线 / 行剖面。

用行剖面（灰度 std + 水平梯度）作为"客观参照"，判断哪个判据更贴近真实交界。
"""
import os
import sys
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

from Core.utils.app_paths import find_model_file
from Core.measurement.detector import ShipDetector
from Core.waterline.optical_flow import ShipEdgeExtractor, _to_gray

VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
STEP = int(os.environ.get('STEP', '30'))
MAXF = int(os.environ.get('MAXF', '1200'))

LAST = {}
_orig = ShipEdgeExtractor.extract_refined_edges


def _patched(self, image, bbox, prev_image=None, **kw):
    res = _orig(self, image, bbox, prev_image, **kw)
    LAST.clear()
    LAST.update(res)
    LAST['_prior_bottom'] = kw.get('prior_bottom')
    LAST['_bbox'] = bbox
    return res


ShipEdgeExtractor.extract_refined_edges = _patched


def profile_truth(img, x1, x2, y1, y2):
    """在船底窄带里找"结构→平滑"的过渡行：std 掉到 hull 水平的一半以下。

    返回 (std 序列, 过渡行)
    """
    band = img[max(0, y1 - 30):min(img.shape[0], y2 + 30), x1:x2]
    gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    std = gray.std(axis=1)
    base = float(np.median(std[:max(1, len(std) // 2)]))
    cross = None
    for i, v in enumerate(std):
        if v < 0.55 * base:
            cross = i + max(0, y1 - 30)
            break
    return std, base, cross


def main():
    det = ShipDetector(model_path=find_model_file('best.pt'))
    det.use_optical_flow = True
    det.set_source_context('video', VIDEO)
    cap = cv2.VideoCapture(VIDEO)
    wd = det.edge_extractor.waterline_detector
    idx = -1
    prev = None
    print('%6s %6s %8s %8s %8s %8s %8s' % (
        'frame', 'bboxBot', 'prior', 'density', 'flow', 'std-cross', 'hullStd'))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % STEP != 0:
            prev = frame.copy() if prev is None or True else prev
            continue
        if idx > MAXF:
            break
        prev = frame.copy()

        boxes = det._run_detection(frame, frame, {'scale_x': 1.0, 'scale_y': 1.0})
        if not boxes:
            continue
        box = max(boxes, key=lambda b: b.get('confidence', 0))['bbox']
        x1, y1, x2, y2 = [int(v) for v in box]
        roi = wd.get_waterline_search_roi((x1, y1, x2, y2), frame.shape[:2],
                                         anchor_bottom=y2)
        di = wd.detect_waterline_detailed(frame[roi[1]:roi[3], roi[0]:roi[2]],
                                          roi, frame.shape[1], prior_row=None)
        fi = wd.detect_waterline_by_flow(_to_gray(prev), _to_gray(frame), roi,
                                         frame.shape[1], prior_row=None,
                                         anchor_row=y2)
        std, base, cross = profile_truth(frame, x1 + 20, x2 - 20, y1, y2)
        print('%6d %6d %8s %8s %8s %8s %8.1f' % (
            idx, y2, '-', _f(di['y_float'] if di else None),
            _f(fi['y_float'] if fi else None), _f(cross), base))


def _f(v):
    return '-' if v is None else ('%.1f' % v)


if __name__ == '__main__':
    main()
