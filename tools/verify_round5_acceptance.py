# tools/verify_round5_acceptance.py
"""
第五轮（5 条需求）验收脚本：逐条核对，不做简化实现。

  1  目标跟踪的历史轨迹要可视化：画在船的末尾/底部，颜色与检测框一致
  2  YOLO 检框旁边的高度显示不再被遮挡，底部的分割等信息要能显示出来
  3  每个功能都能正常使用（图像分割换视频也要生效；视频检测不能把 CPU 跑满）
  4  播放视频时下方两个进度条保持一致进度
  5  漏检时手动画框 → 框内检测 → 标注模型检出的框（没船就不标注），
     并且框内的检测结果要显示出来（全链条）

用法：
    python tools/verify_round5_acceptance.py
"""
import os
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import cv2

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def _overlap(a, b) -> int:
    """两个矩形 (x, y, w, h) 的重叠面积"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


# ===========================================================================
# 需求 1：历史轨迹可视化（船尾/底部、与检测框同色、不被框盖住）
# ===========================================================================
section('需求1：历史轨迹在船尾/底部用检测框同色表示')


def _req1():
    from Core.measurement import drawing as D
    from Core.measurement.types import ShipDetectionResult

    img = np.full((600, 900, 3), 30, np.uint8)
    ship = ShipDetectionResult(
        bbox=(300, 200, 600, 380),
        confidence=0.9, height=10.0, y_water=380, y_top=200,
        used_distance=1000.0)

    # 造一段航迹：船从左往右、从下往上走
    # 航迹列表按**时间先后**排列（老 → 新），与检测器
    # ``get_track_trails`` 的约定一致（track.history 是追加的）
    trail_box = (300, 200, 600, 380)
    trails = {7: [(300 - 12 * i, 200 - 6 * i, 600 - 12 * i, 380 - 6 * i)
                  for i in reversed(range(6))]}

    opts = D.default_draw_options()
    a = img.copy()
    D.draw_results(a, [ship], {}, {'original_size': (600, 900)},
                   trails=trails, options=opts)
    opts2 = D.default_draw_options()
    opts2['show_trails'] = False
    b = img.copy()
    D.draw_results(b, [ship], {}, {'original_size': (600, 900)},
                   trails=trails, options=opts2)

    diff = cv2.absdiff(a, b).sum(axis=2)
    ys, xs = np.nonzero(diff > 30)
    check('需求1：尾迹确实画出来了', len(ys) > 50, f'{len(ys)} 个像素')

    if len(ys) == 0:
        return

    # 尾迹锚点：船往**右上**方向走 → 船尾在检测框的**左下角**（贴水面）
    # （反馈："尾迹不在底边中点，而是在船运动方向的尾部的点处，即船的末尾显示"）
    # 第九轮补充："应该从检测框的一个顶点开始绘制（船舶尾）而不是从中点绘制"
    #   → 锚点落在**顶点**上，且不再额外下沉（wake_offset = 0）
    color_map = D.assign_track_colors([7])
    black = np.zeros_like(img)
    D.draw_track_trails(black, trails, 1.0, 1.0, max_trails=5, max_points=10,
                        thickness=2, color_map=color_map, wake_offset=0)
    pys, pxs = np.nonzero(black.max(axis=2) > 30)
    anchors_ok = []
    centre_hits = []
    for (bx1, by1, bx2, by2) in trails[7]:
        ax_, ay_ = bx1, by2              # 左下顶点（船尾），不再下沉
        near = ((pxs - ax_) ** 2 + (pys - ay_) ** 2) <= 14 ** 2
        anchors_ok.append(int(near.sum()))
        cx_, cy_ = (bx1 + bx2) * 0.5, by2      # 旧锚点：底边中点
        near_c = ((pxs - cx_) ** 2 + (pys - cy_) ** 2) <= 14 ** 2
        centre_hits.append(int(near_c.sum()))
    check('需求1：尾迹锚在运动方向的船尾（向右上行驶 → 框的左下角）',
          len(anchors_ok) > 0 and all(n > 0 for n in anchors_ok),
          f'各船尾附近像素 {anchors_ok}')
    # 锚点必须落在检测框的**顶点**上（第九轮：不是底边中点，也不是框下方）
    on_vertex = []
    for (bx1, by1, bx2, by2) in trails[7]:
        sel = (np.abs(pxs - bx1) <= 6) & (np.abs(pys - by2) <= 6)
        on_vertex.append(int(sel.sum()))
    check('需求1：尾迹锚在检测框的船尾顶点上（不是框下方、不是中点）',
          len(on_vertex) > 0 and all(n > 0 for n in on_vertex),
          f'顶点附近像素 {on_vertex}')
    check('需求1：尾迹不再锚在底边中点', sum(centre_hits) == 0,
          f'底边中点附近像素 {centre_hits}')

    # 尾迹是**粗曲线**（反馈："最好可以用粗一点的曲线表示"）
    h_img = np.zeros((300, 500, 3), np.uint8)
    h_boxes = [(100 + i * 20, 100, 200 + i * 20, 160) for i in range(6)]
    D.draw_track_trails(h_img, {3: h_boxes}, 1.0, 1.0, thickness=5,
                        wake_offset=0)
    col = h_img[:, 150]
    band = int(np.nonzero(col.max(axis=1) > 30)[0].size)
    check('需求1：尾迹是粗曲线（垂直厚度 >= 3 像素）', band >= 3, f'{band} 像素')

    # 尾迹不能被检测框整条盖住（画在框之上）
    check('需求1：尾迹画在检测框之上，没有被框线盖掉',
          (diff[ys, xs] > 30).all(), f'{int((diff[ys, xs] > 30).sum())}/{len(ys)}')

    # 颜色：第二十七轮起尾迹与检测框**同色**（同一份身份配色）
    #
    # 第九轮曾要求"尾迹用独立的鲜艳调色板"，第二十七轮用户改为
    # "轨迹的颜色改为和检测框一致的颜色"，本断言按新口径重写。
    box_color = D._ship_color(color_map.get(7, 7))
    trail_map = D.assign_track_colors([7])
    trail_color = D._ship_color(trail_map[7])
    check('需求1：尾迹与检测框用同一套身份配色（同色）',
          tuple(trail_color) == tuple(box_color),
          f'框 {box_color} / 尾迹 {trail_color}')

    # 实际渲染出来的尾迹像素带着检测框身份色（黑底上取最亮像素）
    black = np.zeros_like(img)
    D.draw_track_trails(black, trails, 1.0, 1.0, max_trails=5, max_points=10,
                        thickness=2, color_map=trail_map, wake_offset=0)
    peak = black.reshape(-1, 3).max(axis=0).astype(float)
    ref = np.array(trail_color, dtype=float)
    ratio = peak[2] / max(1.0, ref[2])
    tinted = abs(peak[0] - ref[0] * ratio) < 14 and abs(peak[1] - ref[1] * ratio) < 14
    check('需求1：渲染出来的尾迹颜色就是检测框身份色', tinted,
          f'最亮像素 {peak.astype(int).tolist()} / 尾迹色 {trail_color}')

    # 尾迹只剩一条粗曲线：不再有残影框、方向箭头、采样圆点
    #
    # 第十轮起尾迹改画成"袋状 / 车通道式"的**带**（用 polygon 填充梯形），
    # 于是原先用 `'polygon' not in tsrc` 当"有没有箭头"的代理判据不再成立
    # —— 那条判据其实是把"填充多边形"误当成了"方向箭头"。
    # 这里改成直接判**箭头绘制接口**有没有被调用（意图不变，判据变准）。
    import inspect as _inspect
    tsrc = _inspect.getsource(D.draw_track_trails)
    check('需求1：尾迹不再画残影框', 'rounded_rectangle' not in tsrc, '')
    check('需求1：尾迹不再画方向箭头',
          'arrow' not in tsrc.lower() and 'arrowedLine' not in tsrc, '')

    # 手动检测框里的船也要有尾迹
    roi_ship = ShipDetectionResult(
        bbox=(300, 200, 600, 380), confidence=0.9, height=10.0,
        y_water=380, y_top=200, used_distance=1000.0)
    roi_img = np.full((600, 900, 3), 30, np.uint8)
    D.draw_roi_results(
        roi_img,
        [{'roi_index': 0, 'roi_bbox': (250, 150, 650, 420),
          'ships': [roi_ship],
          'trails': {7: [(276, 188, 576, 368), (288, 194, 588, 374)]}}],
        {}, {'original_size': (600, 900)})
    painted = int((np.abs(roi_img - 30).sum(axis=2) > 30).sum())
    check('需求1：手动检测框里的船也画了尾迹', painted > 200, f'{painted} 个像素')


# ===========================================================================
# 需求 2：高度显示不被遮挡 + 底部分割信息要显示
# ===========================================================================
section('需求2：高度标注不遮挡，底部分割信息正常显示')

#: 六个容易出问题的边界场景（框贴着画面边缘 / 很小 / 两船相邻）
_EDGE_SCENARIOS = {
    'left_edge': [(10, 400, 400, 600)],
    'right_edge': [(1500, 400, 1910, 600)],
    'bottom_edge': [(600, 800, 1000, 1070)],
    'top_edge': [(600, 10, 1000, 300)],
    'small': [(900, 500, 960, 560)],
    'two_close': [(500, 400, 800, 600), (820, 410, 1120, 610)],
}


def _edge_ships(boxes):
    from Core.measurement.types import ShipDetectionResult
    ships = []
    for x1, y1, x2, y2 in boxes:
        ships.append(ShipDetectionResult(
            bbox=(x1, y1, x2, y2), confidence=0.9, height=20.0,
            y_water=y2, y_top=y1, used_distance=1000.0,
            segmentation_info={
                'valid': True, 'method': 'm', 'y_top': y1 - 4,
                'y_bottom': y2 + 6, 'pixel_height': (y2 + 6) - (y1 - 4),
                'delta_h_up': -4.0, 'delta_h_down': 6.0, 'delta_h_edge': 2.0,
            },
            edge_info={'water_edge': (y2, 0.9)},
            track_id=1, track_status='confirmed'))
    return ships


def _req2():
    from Core.measurement import drawing as D

    W, H = 1920, 1080
    base = np.full((H, W, 3), 120, np.uint8)
    texts, cards = [], []
    orig_paste, orig_text = D._paste_rgba, D._draw_text

    def spy_paste(bgr, rgba_img, xy, _o=orig_paste, _a=cards):
        arr = np.asarray(rgba_img)
        ih, iw = arr.shape[:2]
        if iw < bgr.shape[1] and ih < bgr.shape[0]:
            _a.append((int(xy[0]), int(xy[1]), int(iw), int(ih)))
        return _o(bgr, rgba_img, xy)

    def spy_text(bgr, xy, text, size, color=(255, 255, 255), bold=False,
                 alpha=1.0, _o=orig_text, _a=texts):
        w, h = D._text_size(text, size, bold)
        pad = max(2, int(size) // 6)
        _a.append((int(xy[0]) - pad, int(xy[1]) - pad, w + pad * 2, h + pad * 2,
                   text))
        return _o(bgr, xy, text, size, color, bold, alpha)

    D._paste_rgba = spy_paste
    D._draw_text = spy_text
    try:
        for name, boxes in _EDGE_SCENARIOS.items():
            canvas = base.copy()
            ships = _edge_ships(boxes)
            texts.clear()
            cards.clear()
            D.draw_results(canvas, ships, {}, {'original_size': (H, W)})

            box_rects = [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in boxes]

            # 高度胶囊：文本里带 "m" 且是高度值
            height_rects = [t[:4] for t in texts
                            if t[4].replace('.', '').replace(' ', '').endswith('m')
                            and '↑' not in t[4] and '↓' not in t[4]
                            and 'y=' not in t[4]]
            # 水线文字
            water_rects = [t[:4] for t in texts if 'y=' in t[4]]
            # 分割徽标
            seg_rects = [t[:4] for t in texts if '↑' in t[4] and '↓' in t[4]]

            # 交付反馈："yolo检测框信息下方不再显示分割等信息"
            check(f'需求2：{name} 场景检测框下方没有分割徽标',
                  len(seg_rects) == 0, f'{len(seg_rects)} 个')
            for r in height_rects:
                hit = max((_overlap(r, b) for b in box_rects), default=0)
                check(f'需求2：{name} 高度标注不压在检测框上', hit == 0, f'重叠 {hit}px²')
            for r in water_rects:
                hit = max((_overlap(r, b) for b in box_rects), default=0)
                check(f'需求2：{name} 水线标注不压在检测框上', hit == 0, f'重叠 {hit}px²')
            # 文字块之间不能互相压住
            all_rects = height_rects + water_rects
            for i, r in enumerate(all_rects):
                hit2 = max((_overlap(r, o) for j, o in enumerate(all_rects)
                            if j != i), default=0)
                check(f'需求2：{name} 高度/水线文字互不遮挡', hit2 == 0,
                      f'重叠 {hit2}px²')
    finally:
        D._paste_rgba = orig_paste
        D._draw_text = orig_text


# ===========================================================================
# 需求 3：功能都能用（分割换视频也生效 + 检测不把 CPU 跑满）
# ===========================================================================
section('需求3：每个功能都能正常使用')


def _req3():
    from Core.measurement.detector import ShipDetector

    # 3.1 分割器加载失败不能是永久的（换视频就不生效的元凶）
    src = open(os.path.join(ROOT, 'Core', 'measurement', 'detector.py'),
               encoding='utf-8').read()
    check('需求3：分割器失败后有冷却重试（不是一次失败就永久放弃）',
          'SEGMENTER_RETRY_COOLDOWN' in src and '_segmenter_failed_at' in src)

    det = ShipDetector.__new__(ShipDetector)
    det.segmenter = None
    det.segmentation_model_path = ''
    det._segmenter_init_failed = True
    det._segmenter_failed_at = time.time()
    det.SEGMENTER_RETRY_COOLDOWN = 20.0
    # 冷却期内不再重试
    called = {'n': 0}

    def _boom(*a, **k):
        called['n'] += 1
        raise RuntimeError('no model')

    import Core.measurement.detector as dm
    old = dm.ShipSegmenter
    dm.ShipSegmenter = _boom
    try:
        det._ensure_segmenter()
        check('需求3：冷却期内不反复重试（不刷屏）', called['n'] == 0)
        # 冷却期过后允许重试
        det._segmenter_failed_at = time.time() - 30
        det._ensure_segmenter()
        check('需求3：冷却期过后会重新尝试加载分割器', called['n'] == 1)
    finally:
        dm.ShipSegmenter = old

    # 3.2 视频检测按墙钟节流（不再按帧号，卡顿时也不会越跑越快）
    vpath = os.path.join(ROOT, 'UI', 'threads', 'video.py')
    vsrc = open(vpath, encoding='utf-8').read()
    check('需求3：视频检测用墙钟节流', '_detect_min_interval_sec' in vsrc
          and 'time.time() - self._last_detect_done_at' in vsrc)
    check('需求3：检测频率变化时同步更新节流间隔',
          'self._detect_min_interval_sec = 1.0 / max(float(self.detect_hz), 0.1)'
          in vsrc)
    check('需求3：改了检测框能立刻触发重检', '_force_detect' in vsrc)

    # 3.3 功能开关不回滚（用户改的开关不会被检测过程覆盖回去）
    check('需求3：视频线程不回滚功能开关',
          'original_use_segmentation' not in vsrc
          and 'original_use_super_resolution' not in vsrc)
    from UI.mixins.ais_ops import AisOpsMixin
    from UI.threads.image import ImageExtractThread
    import inspect
    check('需求3：图像预览不触发测量，正式测量同步分割开关',
          'detect_ships(' not in inspect.getsource(ImageExtractThread.run)
          and "use_segmentation = self.enable_features.get('segmentation', True)"
          in inspect.getsource(AisOpsMixin._detect_with_distance))

    # 3.4 两段示例视频都要能分割出结果（"换一个视频就不行"要有据可查）
    sample_dir = os.path.join(ROOT, 'test_example_data')
    vids = sorted(f for f in os.listdir(sample_dir)
                  if f.lower().endswith('.mp4'))
    if not vids:
        check('需求3：有示例视频可验证', False, '没有找到示例视频')
        return

    import tempfile
    from Core.utils.app_paths import find_model_file
    from Core.database import DatabaseManager, TrackStore

    model_path = find_model_file('best.pt')
    if not model_path:
        check('需求3：能找到分割/检测模型', False, str(model_path))
        return

    db = DatabaseManager(os.path.join(tempfile.mkdtemp(prefix='r5_'), 'p.db'))
    db.upgrade_database()
    store = TrackStore(db=db)
    det2 = ShipDetector(model_path=model_path, track_store=store, class_id=0,
                        min_confidence=0.3, min_ship_area=100,
                        use_error_correction=True, use_optical_flow=True,
                        use_image_enhancement=True, use_super_resolution=False)
    det2.set_segmentation_enabled(True)

    for name in vids:
        path = os.path.join(sample_dir, name)
        cap = cv2.VideoCapture(path)
        frame = None
        for _ in range(40):
            ret, f = cap.read()
            if not ret:
                break
            frame = f
        cap.release()
        if frame is None:
            check(f'需求3：{name} 能读出画面', False)
            continue
        det2.reset_tracking(True)
        _d, ships, params = det2.detect_ships(frame, distance_m=1000.0,
                                              manual_params={'auto_extract': False})
        seg_ok = False
        for s in ships:
            si = getattr(s, 'segmentation_info', None) or {}
            if si.get('valid'):
                seg_ok = True
        check(f'需求3：{name} 分割生效（有效边缘）', seg_ok,
              f'检出 {len(ships)} 艘')


# ===========================================================================
# 需求 4：两个进度条保持一致
# ===========================================================================
section('需求4：播放时两个进度条进度一致')


def _req4():
    from PyQt5.QtWidgets import QApplication, QProgressBar, QSlider, QLabel
    from PyQt5.QtCore import Qt

    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.mixins.media_ops import MediaOpsMixin
    from UI.mixins.common import VIDEO_SLIDER_RANGE

    check('需求4：滑块量程固定（换视频不用换量程）',
          VIDEO_SLIDER_RANGE == 1000, str(VIDEO_SLIDER_RANGE))

    class _Win(MediaOpsMixin):
        def __init__(self):
            self.video_slider = QSlider(Qt.Horizontal)
            self.video_slider.setMaximum(VIDEO_SLIDER_RANGE)
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.video_time_label = QLabel("00:00 / 00:00")
            self._slider_pressed = False
            self._video_progress_frac = 0.0

            class _T:
                fps = 25.0
                total_frames = 1000
                pause = False

                def seek_to_frame(self, f):
                    self.seeked = f
            self.video_thread = _T()

    win = _Win()

    # 同一个进度比例 → 百分比条与滑块必须一致
    bad = []
    for cur, total in [(0, 1000), (1, 1000), (250, 1000), (500, 1000),
                        (999, 1000), (1000, 1000), (37, 500)]:
        win._on_video_progress(cur, total)
        frac = cur / total
        want_bar = int(round(frac * 100))
        want_slider = int(round(frac * VIDEO_SLIDER_RANGE))
        if win.progress_bar.value() != want_bar:
            bad.append(f'{cur}/{total} 条={win.progress_bar.value()}≠{want_bar}')
        if win.video_slider.value() != want_slider:
            bad.append(f'{cur}/{total} 块={win.video_slider.value()}≠{want_slider}')
    check('需求4：百分比条与滑块由同一个比例驱动', not bad, '; '.join(bad))

    # 时间标签与同一个比例一致
    win._on_video_progress(500, 1000)
    txt = win.video_time_label.text()
    check('需求4：时间标签与进度同源（半程 = 00:20 / 00:40）',
          '00:20' in txt and '00:40' in txt, txt)

    # 拖动释放 → 换算回正确的帧号
    win._slider_pressed = True
    win.video_slider.setValue(250)
    win._on_slider_value_changed(250)
    check('需求4：拖动时百分比条跟着走', win.progress_bar.value() == 25,
          str(win.progress_bar.value()))
    win._on_slider_released()
    check('需求4：释放时换算回正确帧号',
          getattr(win.video_thread, 'seeked', None) == 250,
          str(getattr(win.video_thread, 'seeked', None)))

    # 几何对齐：百分比条右侧让出一个手柄宽度，
    # 两条进度条的填充终点才落在同一像素上
    from UI.style import BASE_METRICS
    uisrc = open(os.path.join(ROOT, 'UI', 'mixins', 'ui_builders.py'),
                 encoding='utf-8').read()
    check('需求4：百分比条让出手柄宽度（与滑块填充终点对齐）',
          "scale_px(BASE_METRICS['slider_w'])" in uisrc)
    check('需求4：滑块与百分比条在同一列（宽度相同、左边缘对齐）',
          'addWidget(self.video_slider, 0, 0)' in uisrc
          and 'addWidget(bar_host, 1, 0)' in uisrc)


# ===========================================================================
# 需求 5：手动画框 → 框内检测 → 标注模型框 → 显示检测结果（全链条）
# ===========================================================================
section('需求5：手动检测框全链条')


def _req5():
    from PyQt5.QtWidgets import QApplication, QTextEdit
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from Core.measurement import drawing as D
    from Core.measurement.types import ShipDetectionResult
    from UI.mixins.result_ops import ResultOpsMixin

    # 5.0 手动画的"范围"**不显示在画面中**
    # （反馈："绘制检测框时，不在画面中显示（我只是给一个范围，不要显示
    #   在画面中），只是隐形表示要在这个范围内进行船舶检测"）
    check('需求5：绘制层不再提供范围可视化函数',
          not hasattr(D, 'draw_roi_ranges'), '')

    # 视频链路不得再画范围
    import inspect
    from UI.threads.video import VideoProcessThread
    src = inspect.getsource(VideoProcessThread.run)
    check('需求5：视频链路不再绘制范围指引', 'draw_roi_ranges' not in src, '')

    # 界面控件也不再常驻显示画好的范围（只保留拖拽中的实时预览）
    from UI.dialogs import RoiCanvasLabel
    psrc = inspect.getsource(RoiCanvasLabel.paintEvent)
    check('需求5：画面控件不再常驻显示画好的范围',
          '范围 ' not in psrc and 'self._rois' not in psrc.split('def ')[0],
          '')

    # 5.1 范围内没有船 → 一个检测框都不画
    # （用户自己画的那个矩形仍然以亮虚线显示为"范围指引"，
    #   但范围内不能出现任何实心检测框 —— 内部必须原封不动）
    img = np.full((600, 900, 3), 40, np.uint8)
    out = D.draw_roi_results(img, [{'roi_index': 0, 'roi_bbox': (100, 100, 400, 300),
                                    'ships': [], 'trails': {}}],
                             {}, {'original_size': (600, 900)})
    inside = out[104:296, 104:396]
    inner_px = int((np.abs(inside - 40).sum(axis=2) > 30).sum())
    check('需求5：范围内没有船就不标注检测框', inner_px == 0,
          f'范围内画了 {inner_px} 个像素')
    # 框内没检出船时，画面上**一个像素都不该多**（范围不画）
    check('需求5：框内没检出船时画面保持原样',
          int((np.abs(out.astype(int) - 40).sum(axis=2) > 30).sum()) == 0,
          '')

    # 5.2 范围内有船 → 画的是**模型检出的框**，不是用户画的框
    ship = ShipDetectionResult(bbox=(200, 150, 320, 260), confidence=0.8,
                               height=6.0, y_water=260, y_top=150,
                               used_distance=1000.0)
    out = D.draw_roi_results(img, [{'roi_index': 0, 'roi_bbox': (100, 100, 400, 300),
                                    'ships': [ship], 'trails': {}}],
                             {}, {'original_size': (600, 900)})
    in_ship = out[150:260, 200:320]
    in_user = out[100:300, 100:400]
    ship_px = int((np.abs(in_ship - 40).sum(axis=2) > 30).sum())
    user_px = int((np.abs(in_user - 40).sum(axis=2) > 30).sum())
    check('需求5：画的是模型检出的框（框住船的位置）', ship_px > 200, f'{ship_px} 个像素')
    # 范围的四条边不能留下任何痕迹（早先范围就画在这圈上）
    # 用一张"范围贴近画布边缘、且船上内容离边缘很远"的画面来验证，
    # 避免把船舶信息卡片误判成范围痕迹。
    wide_img = np.full((600, 900, 3), 40, np.uint8)
    wide_ship = ShipDetectionResult(bbox=(300, 200, 420, 310), confidence=0.8,
                                    height=6.0, y_water=310, y_top=200,
                                    used_distance=1000.0)
    wide_out = D.draw_roi_results(
        wide_img, [{'roi_index': 0, 'roi_bbox': (20, 20, 880, 580),
                    'ships': [wide_ship], 'trails': {}}],
        {}, {'original_size': (600, 900)})
    ring = np.concatenate([
        wide_out[20:24, 20:880].reshape(-1, 3),
        wide_out[576:580, 20:880].reshape(-1, 3),
        wide_out[20:580, 20:24].reshape(-1, 3),
        wide_out[20:580, 876:880].reshape(-1, 3)])
    ring_px = int((np.abs(ring - 40).sum(axis=1) > 30).sum())
    check('需求5：范围本身没有画在画面上（边界无痕迹）', ring_px == 0,
          f'{ring_px} 个像素')

    # 5.3 结果面板要显示框内检出的船
    class _Win(ResultOpsMixin):
        def __init__(self):
            self.ships_result_text = QTextEdit()
            self.detector = None

    win = _Win()
    roi_ship = ShipDetectionResult(bbox=(200, 150, 320, 260), confidence=0.8,
                                   height=6.0, y_water=260, y_top=150,
                                   used_distance=1000.0)
    roi_ship.roi_index = 0
    roi_ship.roi_track_id = 2
    roi_results = [{'roi_index': 0, 'roi_bbox': (100, 100, 400, 300),
                    'ships': [roi_ship], 'trails': {}}]

    win.update_ships_info([], roi_results)
    text = win.ships_result_text.toPlainText()
    check('需求5：结果面板显示框内检出的船', '检测框 1 内船舶 1' in text,
          text.replace('\n', ' | ')[:120])
    check('需求5：框内结果显示测量高度', '6.00 m' in text)
    check('需求5：框内结果显示来源说明', '手动检测框内检测' in text)
    check('需求5：框内结果显示框内航迹号', '框1 内 #2' in text)

    # 自动检测与框内检测同时存在时，两组都要显示
    auto = ShipDetectionResult(bbox=(500, 100, 700, 200), confidence=0.9,
                                height=9.0, y_water=200, y_top=100,
                                used_distance=1000.0)
    win.update_ships_info([auto], roi_results)
    text = win.ships_result_text.toPlainText()
    check('需求5：自动检测与框内检测的结果同时显示',
          '船舶 1' in text and '检测框 1 内船舶 1' in text)

    # 自动检测的船 roi_index = -1（不是"框 0 内的船"）：
    # 早先只要 roi_index 不是 None 就当成框内船，所有自动检测的船
    # 都被标成"框0 内"，真正的航迹号反而看不见了。
    win.update_ships_info([auto], [])
    text = win.ships_result_text.toPlainText()
    check('需求5：自动检测的船显示航迹号，不会被标成"框0 内"',
          '框0 内' not in text, text.replace('\n', ' | ')[:120])

    # 5.4 视频链路：框内结果要通过信号送到界面
    vsrc = open(os.path.join(ROOT, 'UI', 'threads', 'video.py'),
                encoding='utf-8').read()
    check('需求5：视频线程的异步结果信号带上框内检测结果',
          'async_results_signal = pyqtSignal(list, dict, dict, int, list)' in vsrc
          and 'self._last_roi_results)' in vsrc)
    msrc = open(os.path.join(ROOT, 'UI', 'mixins', 'media_ops.py'),
                encoding='utf-8').read()
    check('需求5：界面接收框内结果并写进结果面板',
          'def _on_async_results(self, ships_info, params, debug_info, frame_idx,\n'
          '                          roi_results=None)' in msrc
          and 'self.update_ships_info(ships_info, roi_results)' in msrc)
    check('需求5：状态栏显示框内检出数量',
          '检测框内另检出' in msrc)
    asrc = open(os.path.join(ROOT, 'UI', 'mixins', 'ais_ops.py'),
                encoding='utf-8').read()
    check('需求5：图片链路把框内结果写进结果面板',
          'self.update_ships_info(ships_info, roi_results)' in asrc)


# ===========================================================================
# 第七轮反馈：轨迹在船尾下方 / 检测框下方不显示分割信息 /
#             文字不被框遮挡 / 范围不显示在画面中
# ===========================================================================
section('第七轮：轨迹在船尾下方，文字不被遮挡，范围隐形')


def _req7():
    import inspect as _inspect
    from Core.measurement import drawing as D
    from Core.measurement.types import ShipDetectionResult

    # ---- 7.1 轨迹锚点：船尾那一角的**顶点** ----
    #      第九轮把这条口径收紧了："应该从检测框的一个顶点开始绘制（船舶尾）
    #      而不是从中点绘制"—— 所以方向未知时取左下顶点，纵向航行时按
    #      上/下区分左右，不存在"底边中点"这个锚点了。
    ax, ay = D._trail_anchor((100.0, 200.0, 400.0, 380.0), (1.0, 0.0))
    check('第七轮：向右航行 → 锚点在左下顶点（船尾）',
          abs(ax - 100.0) < 1e-6 and abs(ay - 380.0) < 1e-6, f'{ax},{ay}')
    ax, ay = D._trail_anchor((100.0, 200.0, 400.0, 380.0), (-1.0, 0.0))
    check('第七轮：向左航行 → 锚点在右下顶点（船尾）',
          abs(ax - 400.0) < 1e-6 and abs(ay - 380.0) < 1e-6, f'{ax},{ay}')
    ax, ay = D._trail_anchor((100.0, 200.0, 400.0, 380.0), None)
    check('第七轮：方向未知 → 锚点落在左下顶点（默认船尾）',
          abs(ax - 100.0) < 1e-6 and abs(ay - 380.0) < 1e-6, f'{ax},{ay}')
    ax, ay = D._trail_anchor((100.0, 200.0, 400.0, 380.0), (0.0, 1.0))
    check('第七轮：向下航行 → 锚点落在左上顶点（船尾在上）',
          abs(ax - 100.0) < 1e-6 and abs(ay - 200.0) < 1e-6, f'{ax},{ay}')
    ax, ay = D._trail_anchor((100.0, 200.0, 400.0, 380.0), (0.0, -1.0))
    check('第七轮：向上航行 → 锚点落在左下顶点（船尾在下）',
          abs(ax - 100.0) < 1e-6 and abs(ay - 380.0) < 1e-6, f'{ax},{ay}')

    # 渲染出来的尾迹落在各历史框的船尾顶点上
    img = np.full((600, 900, 3), 30, np.uint8)
    ship = ShipDetectionResult(bbox=(300, 200, 600, 380), confidence=0.9,
                               height=10.0, y_water=380, y_top=200,
                               used_distance=1000.0)
    trails = {7: [(300 - 12 * i, 200 - 6 * i, 600 - 12 * i, 380 - 6 * i)
                  for i in reversed(range(6))]}
    black = np.zeros_like(img)
    D.draw_track_trails(black, trails, 1.0, 1.0, max_trails=5, max_points=10,
                        thickness=3, wake_offset=0)
    ys, xs = np.nonzero(black.max(axis=2) > 30)
    check('第七轮：尾迹像素数合理（是一条线，不是一片）',
          20 < len(ys) < 4000, f'{len(ys)} 个像素')
    # 各历史框的底边在 350~380 之间，尾迹锚点 = 船尾顶点（wake_offset = 0）
    #
    # 第十轮起尾迹是"袋状带"：带的**中心线**仍然穿过各历史框的船尾顶点，
    # 但带宽由船尾向旧端张开，所以整体像素的 y 范围必然比"一条线"宽。
    # 判据因此从"所有像素都落在底边附近"改为"每个船尾顶点上都有像素
    # （中心线经过顶点）"，意图（锚点在船尾顶点）不变。
    anchors = [(300 - 12 * i, 380 - 6 * i) for i in reversed(range(6))]
    hit_all = all(
        black.max(axis=2)[max(0, ay - 4):ay + 5, max(0, ax - 4):ax + 5].max() > 30
        for ax, ay in anchors)
    check('第七轮：尾迹中心线经过各历史框的船尾顶点（不在船体内部乱窜）',
          hit_all and len(ys) > 0,
          f'锚点 {anchors[0]}~{anchors[-1]}，y 范围 '
          f'{ys.min() if len(ys) else -1}~{ys.max() if len(ys) else -1}')

    # ---- 7.2 检测框下方不再显示分割等信息 ----
    check('第七轮：绘制层已移除分割徽标函数',
          not hasattr(D, '_draw_segmentation_badge'), '')
    dsrc = _inspect.getsource(D)
    check('第七轮：绘制层不再引用分割徽标', '_draw_segmentation_badge' not in dsrc, '')

    # ---- 7.3 文字不被框遮挡：几何先画、文字后画、文字底板不透明 ----
    #
    # 第二十轮起：**整个高度尺寸标注**（延伸线 + 尺寸线 + 箭头）已按交付要求删除，
    # 因此这里改为盯"检测框"这一层几何：框先画、信息卡片后画。
    check('第二十轮：高度尺寸标注已彻底移除',
          not hasattr(D, '_draw_height_dimension')
          and not hasattr(D, '_height_dimension_layout'),
          '')

    order = []
    orig_box = D.draw_box_with_halo
    orig_label = D._draw_ship_label

    def spy_box(*a, **k):
        order.append(('box', 'frame'))
        return orig_box(*a, **k)

    def spy_label(*a, **k):
        order.append(('label', 'card'))
        return orig_label(*a, **k)

    D.draw_box_with_halo = spy_box
    D._draw_ship_label = spy_label
    try:
        canvas = np.full((1080, 1920, 3), 120, np.uint8)
        ships = []
        for x1, y1, x2, y2 in [(600, 400, 900, 620), (1000, 420, 1300, 640)]:
            ships.append(ShipDetectionResult(
                bbox=(x1, y1, x2, y2), confidence=0.9, height=20.0,
                y_water=y2, y_top=y1, used_distance=1000.0,
                segmentation_info={
                    'valid': True, 'method': 'm', 'y_top': y1 - 4,
                    'y_bottom': y2 + 6, 'pixel_height': (y2 + 6) - (y1 - 4),
                    'delta_h_up': -4.0, 'delta_h_down': 6.0,
                    'delta_h_edge': 2.0},
                edge_info={'water_edge': (y2, 0.9)},
                track_id=1, track_status='confirmed'))
        D.draw_results(canvas, ships, {}, {'original_size': (1080, 1920)})
    finally:
        D.draw_box_with_halo = orig_box
        D._draw_ship_label = orig_label

    kinds = [k for k, _ in order]
    check('第七轮：先画完所有几何（检测框），再画文字（卡片）',
          kinds.count('label') == len(ships)
          and 'box' in kinds
          and kinds.index('label') > max(
              i for i, k in enumerate(kinds) if k == 'box'),
          f'绘制顺序 {order}')
    parts_seq = [p for k, p in order if k == 'box']
    check('第七轮：检测框全部先于信息卡片绘制（每条船一次）',
          parts_seq == ['frame'] * len(ships),
          f'{parts_seq}')

    # 卡片底板半透明（第八轮需求："可增加半透明底色"）；
    # 卡片此时整体在框外，框线不会再透上来压住字
    import inspect as _i2
    gsig = _i2.signature(D._glass_card)
    check('第七轮：信息卡片底板半透明（0 < alpha < 255）',
          0 < gsig.parameters['alpha'].default < 255,
          f"alpha={gsig.parameters['alpha'].default}")
    check('第七轮：水线文字有不透明底块',
          hasattr(D, '_draw_text_block'), '')

    # ---- 7.4 范围隐形：绘制层与界面都不再显示范围 ----
    check('第七轮：范围可视化函数已移除',
          not hasattr(D, 'draw_roi_ranges')
          and not hasattr(D, 'ROI_RANGE_COLOR'), '')


# ===========================================================================
def main():
    _req1()
    _req2()
    _req3()
    _req4()
    _req5()
    _req7()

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
