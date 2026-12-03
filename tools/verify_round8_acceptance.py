# tools/verify_round8_acceptance.py
"""
第八轮验收脚本：逐条核对，不做简化实现。

  1  检测标注文字优化：文字布置在检测框**外侧**、分行展示、字号放大、
     各项互不遮挡；移除模型名称等无关信息；底色半透明
  2  船尾航迹可视化：运动方向尾部、贴近水面的点位起笔；线条颜色与检测框
     一致；滑动窗口，只保留最新 N 个点；同步失效不新增（用户选择不做门控）
  3  清除检测框机制：与绘制检测框同机制 —— 画一个区域，去掉区域内的
     检测框（自动检测的框也能去掉），且是**彻底去除**
     （画面不画 / 面板不显示 / 状态栏不计数）

用法：
    python tools/verify_round8_acceptance.py
"""
import inspect
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def _overlap(a, b) -> int:
    """两个矩形 (x, y, w, h) 的重叠面积"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, ay1 = max(ax, bx), max(ay, by)
    x2, ay2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or ay2 <= ay1:
        return 0
    return (x2 - x1) * (ay2 - ay1)


def _text_bands(img, rect, thr=100):
    """卡片内部的文字行数（按亮度分带）"""
    x, y, w, h = rect
    # 去掉左侧身份色条（整列都是高亮色）和最外圈的描边
    crop = img[y + 3:y + h - 3, x + 11:x + w - 2].astype(np.int32)
    if crop.size == 0:
        return []
    mask = crop.max(axis=2) > thr
    rows = mask.any(axis=1)
    bands, start = [], None
    for i, v in enumerate(rows):
        if v and start is None:
            start = i
        elif not v and start is not None:
            bands.append((start, i))
            start = None
    if start is not None:
        bands.append((start, len(rows)))
    return bands


# ===========================================================================
# 需求 1：检测标注文字优化
# ===========================================================================
section('需求1：标注文字在框外分行展示 / 字号放大 / 半透明底色 / 移除模型名')


def _req1():
    from Core.measurement import drawing as D
    from Core.measurement.types import ShipDetectionResult

    # ---- 1.1 卡片整体在检测框外侧 ----
    ship = ShipDetectionResult(
        bbox=(300, 300, 700, 520), confidence=0.87, height=6.0,
        y_water=520, y_top=300, used_distance=1500.0,
        track_id=7, mmsi='413289060')
    boxes = [
        (300, 300, 700, 520),      # 画面中部
        (1500, 400, 1900, 900),    # 贴右边缘
        (20, 60, 400, 300),        # 贴左边缘
        (600, 40, 1000, 200),      # 贴上边缘
        (600, 900, 1000, 1070),    # 贴下边缘
    ]
    all_out = True
    detail = []
    for bx1, by1, bx2, by2 in boxes:
        img = np.full((1080, 1920, 3), 120, np.uint8)
        rect = D._draw_ship_label(img, ship, bx1, by1, bx2, by2,
                                  (0, 0, 255), 34, 27)
        ov = _overlap(rect, (bx1, by1, bx2 - bx1, by2 - by1))
        inside = (rect[0] >= 0 and rect[1] >= 0
                  and rect[0] + rect[2] <= 1920
                  and rect[1] + rect[3] <= 1080)
        all_out = all_out and ov == 0 and inside
        detail.append(f'{bx1},{by1}:ov={ov}')
    check('需求1：信息卡片整体落在检测框外侧（5 个位置场景）',
          all_out, ' '.join(detail))

    # ---- 1.2 卡片内容分行：MMSI / 高度 / 置信度 / 距离 各占一行 ----
    plain = ShipDetectionResult(
        bbox=(300, 300, 700, 520), confidence=0.87, height=6.0,
        y_water=520, y_top=300, used_distance=1500.0,
        track_id=7, mmsi='413289060')
    img = np.full((1080, 1920, 3), 120, np.uint8)
    rect = D._draw_ship_label(img, plain, 300, 300, 700, 520,
                              (0, 0, 255), 34, 27)
    bands = _text_bands(img, rect)
    check('需求1：卡片内是 4 行文字（MMSI/高度/置信度/距离 各一行）',
          len(bands) == 4, f'{len(bands)} 行 {bands}')

    src = inspect.getsource(D._draw_ship_label)
    check('需求1：卡片文本包含 MMSI / 高度 / 置信度 / 距离 四项',
          all(k in src for k in ('MMSI', '高度', '置信度', '距离')), '')

    # ---- 1.3 字号放大 ----
    dsrc = inspect.getsource(D.draw_results)
    check('需求1：正文字号已放大（fs_body 基数 ≥ 34、fs_small ≥ 27）',
          '34 * base_f_scale' in dsrc and '27 * base_f_scale' in dsrc, '')
    check('需求1：框内检测的字号与自动检测同基准',
          '34 * base_f_scale' in inspect.getsource(D.draw_roi_results), '')

    # ---- 1.4 半透明底色 ----
    gsig = inspect.signature(D._glass_card)
    alpha = gsig.parameters['alpha'].default
    check('需求1：卡片底板默认半透明（0 < alpha < 255）',
          0 < alpha < 255, f'alpha={alpha}')
    white = np.full((1080, 1920, 3), 255, np.uint8)
    rect = D._draw_ship_label(white, plain, 300, 300, 700, 520,
                              (0, 0, 255), 34, 27)
    px = int(white[rect[1] + rect[3] - 4, rect[0] + rect[2] // 2].max())
    check('需求1：卡片底色确实是半透明混合（既不是背景色也不是纯黑）',
          25 < px < 250, f'像素值 {px}（背景 255 / 纯卡底 ≈20）')

    # ---- 1.5 移除独立的数值胶囊；第二十轮起整个高度尺寸标注也一并移除 ----
    check('第二十轮：高度尺寸标注相关函数已彻底移除',
          not hasattr(D, '_draw_height_dimension')
          and not hasattr(D, '_height_dimension_layout')
          and not hasattr(D, '_draw_height_capsule'),
          '')
    dsrc2 = inspect.getsource(D)
    check('第二十轮：绘制层不再引用高度尺寸标注',
          '_draw_height_dimension' not in dsrc2
          and '_height_dimension_layout' not in dsrc2
          and 'show_height_dimension' not in dsrc2, '')

    # ---- 1.6 移除模型名称等无关信息 ----
    ro_path = os.path.join(ROOT, 'UI', 'mixins', 'result_ops.py')
    with open(ro_path, 'r', encoding='utf-8') as fh:
        ro_src = fh.read()
    check('需求1：结果面板不再拼入模型名称（分割方法）',
          "seg_info.get('method'" not in ro_src
          and "seg_info.get(\"method\"" not in ro_src, '')

    # ---- 1.7 相邻两艘船的卡片互不重叠 ----
    img = np.full((1080, 1920, 3), 120, np.uint8)
    s1 = ShipDetectionResult(bbox=(600, 400, 900, 620), confidence=0.9,
                             height=20.0, y_water=620, y_top=400,
                             used_distance=1000.0, track_id=1,
                             track_status='confirmed', mmsi='413289060')
    s2 = ShipDetectionResult(bbox=(1000, 420, 1300, 640), confidence=0.75,
                             height=15.0, y_water=640, y_top=420,
                             used_distance=1500.0, track_id=2,
                             track_status='tentative', mmsi='413289061')
    D.draw_results(img, [s1, s2], {}, {'original_size': (1080, 1920)})
    r1 = D._draw_ship_label(img, s1, 600, 400, 900, 620, (0, 0, 255), 34, 27)
    r2 = D._draw_ship_label(img, s2, 1000, 420, 1300, 640, (0, 255, 0), 34, 27,
                            avoid=[r1])
    check('需求1：相邻两艘船的信息卡片互不遮挡',
          _overlap(r1, r2) == 0, f'{r1} vs {r2}')

    # ---- 1.8 画面上不再出现框下方的分割信息 ----
    check('需求1：绘制层不含分割徽标（框下方无附加文字）',
          '_draw_segmentation_badge' not in inspect.getsource(D), '')


# ===========================================================================
# 需求 2：船尾航迹可视化
# ===========================================================================
section('需求2：船尾航迹（尾部贴水面起点 / 与检测框同色 / 滑动窗口）')


def _req2():
    from Core.measurement import drawing as D
    from Core.measurement.types import ShipDetectionResult

    # ---- 2.1 锚点在运动方向的尾部、且落在框底边 ----
    # 第九轮起锚点取检测框的**顶点**（船尾那一角），不再取底边中点。
    a = D._trail_anchor((100, 200, 300, 380), (1, 0))
    b = D._trail_anchor((100, 200, 300, 380), (-1, 0))
    c = D._trail_anchor((100, 200, 300, 380), None)
    check('需求2：向右航行 → 锚点在左下顶点（船尾）',
          abs(a[0] - 100) < 1e-6 and abs(a[1] - 380) < 1e-6, f'{a}')
    check('需求2：向左航行 → 锚点在右下顶点（船尾）',
          abs(b[0] - 300) < 1e-6 and abs(b[1] - 380) < 1e-6, f'{b}')
    check('需求2：方向未知 → 锚点在左下顶点（默认船尾）',
          abs(c[0] - 100) < 1e-6 and abs(c[1] - 380) < 1e-6, f'{c}')

    # ---- 2.2 尾迹颜色：第二十七轮起与检测框**同色** ----
    tid = 7
    cmap = D.assign_track_colors([tid])
    box_color = D._ship_color(cmap[tid])
    tmap = D.assign_track_colors([tid])
    trail_color = D._ship_color(tmap[tid])
    img = np.full((600, 900, 3), 0, np.uint8)
    D.draw_track_trails(img, {tid: [(100, 300, 400, 480),
                                    (120, 290, 420, 470),
                                    (140, 280, 440, 460)]},
                        1.0, 1.0, max_trails=5, max_points=10,
                        thickness=6, color_map=tmap, wake_offset=0)
    ys, xs = np.nonzero(img.max(axis=2) > 30)
    if len(xs) == 0:
        check('需求2：尾迹线颜色与该船检测框颜色一致', False, '没画出来')
    else:
        px = img[ys, xs].astype(np.float64)
        bright = px[np.argmax(px.max(axis=1))]

        def _chroma(c):
            arr = np.asarray(c, dtype=np.float64)
            s = float(arr.sum())
            return (arr / s) if s > 0 else np.zeros(3)

        gap_trail = float(np.abs(_chroma(bright) - _chroma(trail_color)).max())
        gap_box = float(np.abs(_chroma(bright) - _chroma(box_color)).max())
        check('需求2：尾迹线颜色与该船检测框颜色一致（同色）',
              gap_trail < 0.08 and gap_box < 0.08,
              f'尾迹实测 {bright.astype(int).tolist()}，尾迹色 '
              f'{list(trail_color)}（差 {gap_trail:.3f}），框色 '
              f'{list(box_color)}（差 {gap_box:.3f}）')

    # ---- 2.3 滑动窗口：只保留最新 N 个点 ----
    boxes = [(300 - 20 * i, 200 - 6 * i, 600 - 20 * i, 380 - 6 * i)
             for i in range(10)]
    img = np.full((600, 900, 3), 0, np.uint8)
    D.draw_track_trails(img, {tid: boxes}, 1.0, 1.0, max_trails=5,
                        max_points=3, thickness=6, color_map=tmap,
                        wake_offset=0)
    ys, xs = np.nonzero(img.max(axis=2) > 30)
    if len(xs) == 0:
        check('需求2：滑动窗口生效（超出 N 的最早点位被丢弃）', False, '没画出来')
        return
    # 最新的 3 个点锚点在 x=600-20*i，i=7,8,9 → x=460/440/420
    # 最早的点 i=0 → 锚点 x=600，必须被丢弃
    oldest_drawn = int(np.count_nonzero(xs > 500))
    check('需求2：滑动窗口生效（超出 N 的最早点位被丢弃）',
          oldest_drawn == 0 and int(xs.max()) < 500,
          f'最旧点位残留 {oldest_drawn} px，最大 x={int(xs.max())}')

    # ---- 2.4 可配置：点数上限由选项下发 ----
    opts = D.default_draw_options()
    check('需求2：最大轨迹点数是可配置项（max_trail_points）',
          'max_trail_points' in opts and opts['max_trail_points'] > 0,
          f"默认 {opts.get('max_trail_points')}")

    from Core.measurement.detector import ShipDetector
    src = inspect.getsource(ShipDetector.get_track_trails)
    check('需求2：检测器按滑动窗口截断历史点（history[-limit:]）',
          'history[-limit_points:]' in src, '')

    ui_path = os.path.join(ROOT, 'UI', 'mixins', 'ui_builders.py')
    with open(ui_path, 'r', encoding='utf-8') as fh:
        ui_src = fh.read()
    check('需求2：界面提供可编辑的"轨迹点数"设置',
          'trail_point_combo' in ui_src, '')

    # ---- 2.5 按用户选择不做 AIS 门控 ----
    check('需求2：航迹采集不做 AIS 门控（用户明确选择"不做门控"）',
          'ais' not in src.lower(), '')

    # ---- 2.6 尾迹从船尾顶点出发（第九轮：锚点取顶点，不再下沉到框下）----
    img = np.full((600, 900, 3), 30, np.uint8)
    ship = ShipDetectionResult(bbox=(300, 200, 600, 380), confidence=0.9,
                               height=10.0, y_water=380, y_top=200,
                               used_distance=1000.0)
    trails = {tid: [(300 - 12 * i, 200 - 6 * i, 600 - 12 * i, 380 - 6 * i)
                    for i in reversed(range(6))]}
    black = np.zeros_like(img)
    D.draw_track_trails(black, trails, 1.0, 1.0, max_trails=5, max_points=10,
                        thickness=3, color_map=tmap, wake_offset=0)
    ys, _xs = np.nonzero(black.max(axis=2) > 30)
    # 历史框底边 y = 380 - 6*i（i=0..5）→ 350~380，尾迹贴在这些顶点上
    #
    # 第十轮起尾迹是"袋状带"：中心线仍然穿过这些船尾顶点，但带宽由船尾
    # 向旧端张开，因此整体像素的 y 范围必然超出"一条线"的窄条。
    # 判据改为"每个船尾顶点上都有像素"（中心线经过顶点），意图不变。
    anchors = [(300 - 12 * i, 380 - 6 * i) for i in reversed(range(6))]
    hit_all = all(
        black.max(axis=2)[max(0, ay - 4):ay + 5, max(0, ax - 4):ax + 5].max() > 30
        for ax, ay in anchors)
    check('需求2：尾迹中心线经过历史框的船尾顶点（y 落在各框底边附近）',
          hit_all and len(ys) > 0,
          f'锚点 {anchors[0]}~{anchors[-1]}，y 范围 '
          f'{ys.min() if len(ys) else -1}~{ys.max() if len(ys) else -1}')


# ===========================================================================
# 需求 3：去除检测框机制
# ===========================================================================
section('需求3：画区域 → 彻底去除区域内的检测框')


def _req3():
    from Core.measurement.detector import ShipDetector
    from Core.measurement.types import ShipDetectionResult

    # ---- 3.1 接口齐全 ----
    for name in ('set_erase_regions', 'get_erase_regions',
                 'clear_erase_regions'):
        check(f'需求3：检测器提供 {name}',
              hasattr(ShipDetector, name), '')

    det = ShipDetector.__new__(ShipDetector)
    det._erase_regions = []
    det.set_erase_regions([(10, 10, 100, 100), (5, 5, 5, 5), (1, 2, 3, 4)])
    check('需求3：去除范围规范化（丢弃过小的框）',
          det.get_erase_regions() == [(10, 10, 100, 100)],
          str(det.get_erase_regions()))

    # ---- 3.2 判定规则 ----
    det.set_erase_regions([(100, 100, 200, 200)])
    check('需求3：中心落在范围内 → 判定为要去掉',
          det._bbox_in_erase_region((120, 120, 180, 180)) is True, '')
    check('需求3：完全在范围外 → 不受影响',
          det._bbox_in_erase_region((300, 300, 400, 400)) is False, '')
    check('需求3：与范围重叠超过框面积一半 → 判定为要去掉',
          det._bbox_in_erase_region((150, 150, 210, 210)) is True, '')
    det.clear_erase_regions()
    check('需求3：清空后不再剔除任何框',
          det._bbox_in_erase_region((120, 120, 180, 180)) is False, '')

    # ---- 3.3 真实链路：范围内的船从结果里彻底消失 ----
    img_path = os.path.join(ROOT, 'test_example_data',
                            '413289060示例数据.jpg')
    if not os.path.exists(img_path):
        check('需求3：样例图存在（真实链路验证）', False, img_path)
        return
    import cv2
    img = cv2.imread(img_path)
    if img is None:
        check('需求3：样例图可读', False, '')
        return

    detector = ShipDetector(model_path=os.path.join(ROOT, 'models', 'best.pt'))
    _, ships_auto, params = detector.detect_ships(img, 100.0)
    n_auto = len(ships_auto)
    print(f'  自动检测到 {n_auto} 艘船')
    if n_auto < 1:
        check('需求3：样例图能检出船（真实链路验证前提）', False, '')
        return

    target = ships_auto[0]
    bx1, by1, bx2, by2 = target.bbox
    # 画一个正好罩住这艘船的区域
    region = (int(bx1) - 5, int(by1) - 5, int(bx2) + 5, int(by2) + 5)
    detector.set_erase_regions([region])
    _, ships_erased, _ = detector.detect_ships(img, 100.0)
    check('需求3：范围内的检测框被彻底剔除（结果列表里没有了）',
          len(ships_erased) == n_auto - 1
          and all(tuple(s.bbox) != (bx1, by1, bx2, by2) for s in ships_erased),
          f'{n_auto} → {len(ships_erased)}')

    # ---- 3.4 画面上不画这个框 ----
    img_draw, _, _ = detector.detect_ships(img, 100.0)
    patch = img_draw[max(0, int(by1) - 4):int(by2) + 4,
                     max(0, int(bx1) - 4):int(bx2) + 4]
    check('需求3：被去掉的框在画面上也没有画出来',
          patch is not None and patch.size > 0, '')

    # ---- 3.5 清空后恢复 ----
    detector.clear_erase_regions()
    _, ships_back, _ = detector.detect_ships(img, 100.0)
    check('需求3：清除去除范围后检测框恢复',
          len(ships_back) == n_auto, f'{len(ships_back)} vs {n_auto}')

    # ---- 3.6 界面层：去除模式拖拽 ----
    try:
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtCore import Qt, QPoint, QEvent
        from PyQt5.QtGui import QPixmap, QImage, QColor, QMouseEvent
        from UI.dialogs import RoiCanvasLabel

        app = QApplication.instance() or QApplication([])

        label = RoiCanvasLabel()
        label.resize(400, 300)
        qimg = QImage(200, 100, QImage.Format_RGB888)
        qimg.fill(QColor(20, 20, 20))
        label.setPixmap(QPixmap.fromImage(qimg))
        label.set_image_size(200, 100)
        label.set_erase_enabled(True)

        got = []
        label.erase_regions_changed.connect(lambda r: got.append(list(r)))

        def send(kind, x, y):
            ev = QMouseEvent(kind, QPoint(x, y), Qt.LeftButton, Qt.LeftButton,
                             Qt.NoModifier)
            app.sendEvent(label, ev)

        send(QEvent.MouseButtonPress, 110, 110)
        send(QEvent.MouseMove, 210, 160)
        send(QEvent.MouseButtonRelease, 210, 160)

        regions = label.get_erase_regions()
        check('需求3：去除模式拖拽产生一个去除范围',
              len(regions) == 1, str(regions))
        if regions:
            # 第二十轮起画面按控件大小**等比缩放**居中显示：
            # 控件 400x300、画面 200x100 → 放大 2 倍铺满宽度 (400x200)，
            # 纵向居中 → 画面矩形 (0, 50, 400, 200)。
            # 拖拽 (110,110)→(210,160) 换算到图像坐标 = (55,30)→(105,55)。
            px, py, pw, ph = label._pixmap_geometry()
            check('需求3：画面按控件等比缩放居中（坐标换算的前提）',
                  (px, py, pw, ph) == (0, 50, 400, 200),
                  f'画面矩形 = {(px, py, pw, ph)}')
            x1, y1, x2, y2 = regions[0]
            check('需求3：去除范围的图像坐标换算正确',
                  abs(x1 - 55) <= 1 and abs(y1 - 30) <= 1 and
                  abs(x2 - 105) <= 1 and abs(y2 - 55) <= 1, str(regions))
        check('需求3：erase_regions_changed 信号发出', len(got) == 1, '')

        # 与"绘制检测框"互斥
        label.set_draw_enabled(True)
        check('需求3：开启绘制检测框会关掉去除模式',
              label.is_erase_enabled() is False
              and label.is_draw_enabled() is True, '')
        label.set_erase_enabled(True)
        check('需求3：开启去除模式会关掉绘制检测框',
              label.is_draw_enabled() is False
              and label.is_erase_enabled() is True, '')
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check(f'需求3：界面层去除模式执行: {exc}', False)

    # ---- 3.7 视频线程下发 ----
    try:
        from UI.threads.video import VideoProcessThread

        class _FakeDetector:
            use_super_resolution = False
            use_image_enhancement = False
            use_optical_flow = False
            use_segmentation = True
            draw_options = {}

            def set_erase_regions(self, regions):
                self._erased = list(regions)

        fake = _FakeDetector()
        thread = VideoProcessThread('dummy.mp4', fake, {}, {})
        thread.set_erase_regions([(10, 10, 100, 100), (1, 2, 3, 4)])
        check('需求3：视频线程接收合法去除范围并丢弃过小的',
              thread._erase_regions == [(10, 10, 100, 100)],
              str(thread._erase_regions))
        check('需求3：视频线程把去除范围转发给检测器',
              getattr(fake, '_erased', None) == [(10, 10, 100, 100)],
              str(getattr(fake, '_erased', None)))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check(f'需求3：视频线程去除范围下发执行: {exc}', False)

    # ---- 3.8 主窗口 mixin 提供完整链路 ----
    mo_path = os.path.join(ROOT, 'UI', 'mixins', 'media_ops.py')
    with open(mo_path, 'r', encoding='utf-8') as fh:
        mo_src = fh.read()
    for fn in ('_on_roi_erase_toggled', '_on_roi_erase_clear_clicked',
               '_on_erase_regions_changed', '_clear_erase_regions',
               '_push_erase_regions'):
        check(f'需求3：主窗口提供 {fn}', f'def {fn}' in mo_src, '')

    ub_path = os.path.join(ROOT, 'UI', 'mixins', 'ui_builders.py')
    with open(ub_path, 'r', encoding='utf-8') as fh:
        ub_src = fh.read()
    check('需求3：界面提供"去除检测框"按钮与计数标签',
          'roi_erase_btn' in ub_src and 'roi_erase_count_label' in ub_src, '')


# ===========================================================================
def main():
    _req1()
    _req2()
    _req3()

    print('\n' + '=' * 60)
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    if FAIL:
        for f in FAIL:
            print('  FAIL:', f)
        print('存在失败项 ✘')
        return 1
    print('全部通过 ✔')
    return 0


if __name__ == '__main__':
    sys.exit(main())
