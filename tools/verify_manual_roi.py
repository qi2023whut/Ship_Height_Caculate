# tools/verify_manual_roi.py
"""
验收脚本：验证「手动绘制矩形框 → 框内检测 + 跟踪」（需求 18）

覆盖：
1. 核心层：``ShipDetector.detect_in_rois`` 在 ROI 内检出目标，
   且**不影响**自动检测的结果（两边各自独立）；
2. ROI 航迹与全局航迹互不冲突（航迹号不重复、跟踪器相互独立）；
3. 界面层：``RoiCanvasLabel`` 能把控件坐标正确换算成图像坐标，
   拖拽产生的 ROI 落在预期位置；
4. 视频线程：ROI 指令能下发到线程。

用法：
    python tools/verify_manual_roi.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))


def section(title):
    print(f'\n=== {title} ===')


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.path.join(ROOT, 'test_example_data', '413289060示例数据.jpg')


# ----------------------------------------------------------------------
section('1. 核心层：ROI 内检测与跟踪')
detector = None
try:
    from Core.measurement.detector import ShipDetector
    from Core.measurement.drawing import draw_roi_results
    import cv2

    img = cv2.imread(IMAGE)
    check('样例图可读', img is not None)

    detector = ShipDetector(model_path=os.path.join(ROOT, 'models', 'best.pt'))

    # 自动检测（作为基线）
    _, ships_auto, params = detector.detect_ships(img, 100.0)
    print(f'  自动检测到 {len(ships_auto)} 艘船')
    check('自动检测能跑通并返回结果', isinstance(ships_auto, list))

    # 手动 ROI：框住画面里那条船
    roi = (480, 380, 1210, 620)
    detector.set_manual_rois([roi])
    check('set_manual_rois 生效', detector.get_manual_rois() == [roi],
          str(detector.get_manual_rois()))

    roi_results = detector.detect_in_rois(img, [roi], params=params,
                                          distance_m=100.0)
    check('detect_in_rois 返回一个 ROI 结果', len(roi_results) == 1)
    roi_ships = roi_results[0].get('ships') or []
    print(f'  ROI 内检出 {len(roi_ships)} 艘船')
    check('ROI 内至少检出一艘船', len(roi_ships) >= 1)

    if roi_ships:
        rx1, ry1, rx2, ry2 = roi_ships[0].bbox
        check('ROI 内船的检测框落在 ROI 范围内',
              rx1 >= roi[0] - 2 and ry1 >= roi[1] - 2 and
              rx2 <= roi[2] + 2 and ry2 <= roi[3] + 2,
              f'{roi_ships[0].bbox} vs {roi}')

    # ── 关键：自动检测结果不受影响 ──
    _, ships_auto2, _ = detector.detect_ships(img, 100.0)
    auto_boxes = [tuple(s.bbox) for s in ships_auto]
    auto_boxes2 = [tuple(s.bbox) for s in ships_auto2]
    check('做 ROI 检测后，自动检测结果不变',
          auto_boxes == auto_boxes2, f'{auto_boxes} vs {auto_boxes2}')

    # ── 航迹号不冲突 ──
    auto_ids = [int(s.track_id) for s in ships_auto2]
    roi_ids = [int(s.track_id) for s in roi_ships]
    check('ROI 航迹号与全局航迹号不冲突',
          not (set(auto_ids) & set(roi_ids)), f'auto={auto_ids} roi={roi_ids}')
    check('ROI 内的局部航迹号单独记录',
          all(int(s.roi_index) == 0 and int(s.roi_track_id) >= 0
              for s in roi_ships),
          str([(s.roi_index, s.roi_track_id) for s in roi_ships]))

    # ── ROI 跟踪器独立 ──
    check('ROI 使用独立跟踪器', len(detector._roi_trackers) == 1)
    check('ROI 跟踪器不挂航迹库（不落库）',
          detector._roi_trackers[0]._track_store is None)

    # ── 连续两帧：ROI 内的航迹号应当保持（跟踪生效）──
    roi_results2 = detector.detect_in_rois(img, [roi], params=params,
                                           distance_m=100.0)
    roi_ships2 = roi_results2[0].get('ships') or []
    ids1 = [int(s.track_id) for s in roi_ships]
    ids2 = [int(s.track_id) for s in roi_ships2]
    check('ROI 内航迹跨帧连续', ids1 == ids2, f'{ids1} vs {ids2}')

    # ── 清空 ──
    detector.clear_manual_rois()
    check('clear_manual_rois 清空 ROI', detector.get_manual_rois() == [])
    check('清空后 detect_in_rois 返回空', detector.detect_in_rois(img) == [])

    # ── 绘制不报错 ──
    detector.set_manual_rois([roi])
    res = detector.detect_in_rois(img, [roi], params=params, distance_m=100.0)
    canvas = img.copy()
    out = draw_roi_results(canvas, res, params, params.get('size_info') or {})
    check('draw_roi_results 能正常绘制', out is not None and out.shape == img.shape)

except Exception as exc:
    import traceback
    traceback.print_exc()
    check(f'核心层 ROI 检测执行: {exc}', False)


# ----------------------------------------------------------------------
section('2. 界面层：RoiCanvasLabel 坐标换算')
try:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import Qt, QPoint
    from PyQt5.QtGui import QPixmap, QImage, QColor
    from UI.dialogs import RoiCanvasLabel

    app = QApplication.instance() or QApplication([])

    label = RoiCanvasLabel()
    label.resize(400, 300)
    # 造一张 200x100 的画面（画面按控件大小**等比缩放**显示）
    img = QImage(200, 100, QImage.Format_RGB888)
    img.fill(QColor(20, 20, 20))
    label.setPixmap(QPixmap.fromImage(img))
    label.set_image_size(200, 100)
    label.set_draw_enabled(True)

    # 画面在控件里的实际矩形（等比缩放后居中）：控件 400x300、画面 200x100
    # → 放大 2 倍铺满宽度 → 400x200，纵向居中 → (0, 50, 400, 200)
    px, py, pw, ph = label._pixmap_geometry()
    check('画面按控件大小等比缩放居中',
          (pw, ph) == (400, 200) and (px, py) == (0, 50),
          f'画面矩形 = {(px, py, pw, ph)}')

    # 拖一个框：控件 (110,110) → (210,160)
    # ⇒ 图像 (110-0)*200/400=55, (110-50)*100/200=30 → (105, 55)
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtCore import QEvent

    def send(kind, x, y):
        ev = QMouseEvent(kind, QPoint(x, y), Qt.LeftButton, Qt.LeftButton,
                         Qt.NoModifier)
        app.sendEvent(label, ev)

    send(QEvent.MouseButtonPress, 110, 110)
    send(QEvent.MouseMove, 210, 160)
    send(QEvent.MouseButtonRelease, 210, 160)

    rois = label.get_rois()
    check('拖拽后产生一个 ROI', len(rois) == 1, str(rois))
    if rois:
        x1, y1, x2, y2 = rois[0]
        check('ROI 图像坐标换算正确',
              abs(x1 - 55) <= 1 and abs(y1 - 30) <= 1 and
              abs(x2 - 105) <= 1 and abs(y2 - 55) <= 1, str(rois))

    # 拖到画面外 → 不产生 ROI（画面上方留白区）
    send(QEvent.MouseButtonPress, 5, 5)
    send(QEvent.MouseButtonRelease, 380, 280)
    check('画面外的拖拽不产生 ROI', len(label.get_rois()) == 1)

    # 信号
    got = []
    label.rois_changed.connect(lambda r: got.append(list(r)))
    send(QEvent.MouseButtonPress, 150, 120)
    send(QEvent.MouseButtonRelease, 250, 180)
    check('rois_changed 信号发出', len(got) == 1)

    # 关闭绘制模式后不再响应拖拽
    label.set_draw_enabled(False)
    before = len(label.get_rois())
    send(QEvent.MouseButtonPress, 150, 120)
    send(QEvent.MouseButtonRelease, 250, 180)
    check('关闭绘制模式后拖拽无效', len(label.get_rois()) == before)

except Exception as exc:
    import traceback
    traceback.print_exc()
    check(f'界面层 ROI 画布执行: {exc}', False)


# ----------------------------------------------------------------------
section('3. 视频线程：ROI 指令下发')
try:
    from UI.threads.video import VideoProcessThread

    class _FakeDetector:
        use_super_resolution = False
        use_image_enhancement = False
        use_optical_flow = False
        use_segmentation = True

    thread = VideoProcessThread('dummy.mp4', _FakeDetector(), {}, {})
    thread.set_manual_rois([(10, 10, 100, 100), (5, 5, 5, 5), (1, 2, 3, 4)])
    check('线程接收合法 ROI 并丢弃过小的框',
          thread._manual_rois == [(10, 10, 100, 100)],
          str(thread._manual_rois))
    thread.set_manual_rois([])
    check('线程可清空 ROI', thread._manual_rois == [])
    thread.request_detect()
    # 墙钟节流之后"立刻重检"靠的是强制标志，而不是帧计数器
    check('request_detect 能触发一次检测',
          getattr(thread, '_force_detect', False) is True)
except Exception as exc:
    import traceback
    traceback.print_exc()
    check(f'视频线程 ROI 指令执行: {exc}', False)


# ----------------------------------------------------------------------
print('\n=== 汇总 ===')
print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
for f in FAIL:
    print('  失败：' + f)
sys.exit(1 if FAIL else 0)
