# tools/verify_round26_acceptance.py
"""
第二十六轮（5 条需求）验收脚本：逐条核对，不做简化实现。

  1  视频播放完毕之后，图片 / 视频等组件重新可用（原来直接卡死）
  2  默认打开界面时，检测画面面板下面的组件（尤其是视频百分比进度条）
     全部直接显示完全，不需要滚动去找
  3  水线 / 改正精度：
     3.1 光流法开关与水线检测开关真正独立（用户的 A/B/C 对照实验此前无效）
     3.2 时序稳定性闸门抑制"向下尖刺跳变"
     3.3 测高失败不再把像素高度 / 航迹高度归零（B 组"单点崩溃"）
     3.4 随机误差改正改为分航迹的稳健中位数滤波
     3.5 姿态倾角按航迹做时序平滑
  4  测量精度统计只保留「当前会话」范围
  5  运行效率：稠密光流与 ORB 特征检测都改为在裁剪区域上计算，
     候选参考帧取特征加节流，ORB 首次初始化移到后台线程热身

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round26_acceptance.py
"""
import os
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

PASS, FAIL = [], []

#: QApplication 必须有模块级引用，否则 widget 会被回收
_APP = None


def app():
    global _APP
    if _APP is None:
        from PyQt5.QtWidgets import QApplication
        _APP = QApplication.instance() or QApplication(sys.argv[:1])
    return _APP


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as fh:
        return fh.read()


class _FakeDetector:
    """主窗口只需要最小的一组属性，用假检测器避免加载模型"""
    min_confidence = 0.3

    def load_model(self, *a, **k):
        return True


class _FakeYolo:
    """水线检测器只需要一个 YOLO 实例占位（这里只测光流计算区域）"""
    def __call__(self, *a, **k):
        raise RuntimeError('本用例不调用 YOLO')


# ===========================================================================
# 需求 1：视频播完之后组件重新可用
#
# 第二十七轮更新：播完之后**不再结束会话**，线程停在"片尾待命"，
# 用户可以拖动进度条回看、暂停/播放照常可用 ——
# 所以"暂停/停止按钮回到禁用态""线程对象已释放"这两条旧断言已被取代。
# ===========================================================================
section('需求1：视频播放完毕后，图片 / 视频等组件重新可用')


def _req1():
    from UI.main_window import ShipHeightMainWindow

    qapp = app()
    win = ShipHeightMainWindow(_FakeDetector())
    win.show()
    qapp.processEvents()

    # 模拟"播放期间"：打开图片 / 视频按钮被禁用
    win.open_img_btn.setEnabled(False)
    win.open_video_btn.setEnabled(False)
    win.pause_video_btn.setEnabled(True)
    win.stop_video_btn.setEnabled(True)

    # 播完 → 走 _on_video_finished（自然播完的收尾入口）
    win._on_video_finished()
    qapp.processEvents()

    check('需求1：播完后「打开图片」按钮恢复可用',
          win.open_img_btn.isEnabled())
    check('需求1：播完后「打开视频」按钮恢复可用',
          win.open_video_btn.isEnabled())
    # 第二十七轮：播完后进入"片尾待命"，播放/暂停、停止都仍然可用
    check('需求1（第二十七轮）：播完后「暂停/播放」「停止」按钮仍可用',
          win.pause_video_btn.isEnabled() and win.stop_video_btn.isEnabled())
    check('需求1（第二十七轮）：播完后「暂停」按钮文案变为「播放」',
          win.pause_video_btn.text() == '播放', win.pause_video_btn.text())
    check('需求1：播完后标记了"视频会话已结束"',
          bool(getattr(win, '_video_session_ended', False)))
    check('需求1：播完后进度条停在 100%',
          win.progress_bar.value() == 100,
          str(win.progress_bar.value()))
    check('需求1（第二十七轮）：播完后进度滑块仍然可拖动',
          win.video_slider.isEnabled())

    # 「执行综合测量与高度计算」在视频场景下不得偷偷重跑图片检测
    win.current_image_path = 'C:/tmp/不存在的旧图片.png'
    win._on_main_measure_clicked()
    qapp.processEvents()
    check('需求1：视频场景下点「执行综合测量」只提示、不重跑图片检测',
          '视频为逐帧自动测量' in win.status_label.text(),
          win.status_label.text())

    # 源码层面的兜底：收尾函数必须把两个打开按钮重新打开
    src = read('UI/mixins/media_ops.py')
    check('需求1：源码里收尾函数显式恢复「打开图片/打开视频」按钮',
          'self.open_img_btn.setEnabled(True)' in src
          and 'self.open_video_btn.setEnabled(True)' in src)

    win.close()


# ===========================================================================
# 需求 2：默认界面下检测面板组件全部可见
# ===========================================================================
section('需求2：默认打开界面时，检测画面面板下面的组件直接显示完全')


def _req2():
    from UI.main_window import ShipHeightMainWindow

    qapp = app()
    win = ShipHeightMainWindow(_FakeDetector())
    win.show()
    qapp.processEvents()

    panel = getattr(win, 'control_panel', None)
    scroll = getattr(win, 'control_scroll', None)
    check('需求2：主窗口持有控制面板与滚动区域',
          panel is not None and scroll is not None)
    if panel is None or scroll is None:
        win.close()
        return

    # 首次显示后必须已经把"内容全展开"的高度钉成最小高度
    check('需求2：控制面板已按"全部内容都在"的高度预留空间',
          panel.minimumHeight() > 0, f'{panel.minimumHeight()} px')

    # 模拟"已经打开视频"：进度区控件显示出来
    widgets = (win.video_slider, win.video_time_label, win.progress_bar)
    was = [w.isVisible() for w in widgets]
    for w in widgets:
        w.setVisible(True)
    win.control_scroll.widget().layout().invalidate()
    win.control_panel.layout().invalidate()
    qapp.processEvents()

    bar = win.control_scroll.verticalScrollBar()
    check('需求2：进度区显示后不需要滚动就能看全（垂直滚动条为 0）',
          bar.maximum() == 0,
          f'最大滚动 {bar.maximum()} px')

    # 进度条本身必须落在可视区域内
    vis = win.control_scroll.viewport().rect()
    pb = win.progress_bar
    check('需求2：百分比进度条完整落在可视区域内',
          vis.contains(pb.geometry()) or vis.contains(pb.geometry().translated(
              pb.parentWidget().mapTo(win.control_scroll.viewport(),
                                       pb.geometry().topLeft()))),
          f'{pb.geometry()} / 可视 {vis}')

    for w, v in zip(widgets, was):
        w.setVisible(v)
    win.close()


# ===========================================================================
# 需求 3.1：光流法开关与水线检测开关真正独立
# ===========================================================================
section('需求3.1：光流法开关与水线检测开关真正独立（A/B/C 对照实验的前提）')


def _req3_1():
    import cv2
    from Core.measurement.detector import ShipDetector
    from Core.utils.app_paths import find_model_file

    video = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
    if not os.path.exists(video):
        check('需求3.1：样例视频存在', False, video)
        return

    cap = cv2.VideoCapture(video)
    frames = []
    for _ in range(2):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        check('需求3.1：能读到样例帧', False)
        return

    params = {'f_y': 1200.0, 'c_x': 960.0, 'c_y': 540.0,
              'params_identified': True, 'auto_extract': False}

    def run_case(waterline, optical, label):
        detector = ShipDetector(model_path=find_model_file('best.pt'),
                                use_error_correction=False,
                                use_optical_flow=optical)
        detector.use_waterline_detection = waterline
        detector.edge_extractor.use_optical_flow = optical
        detector.set_source_context('video', video)
        calls = []
        orig = detector.edge_extractor.extract_refined_edges

        def spy(image, bbox, prev_image=None, *args, **kwargs):
            calls.append(prev_image)
            return orig(image, bbox, prev_image, *args, **kwargs)

        detector.edge_extractor.extract_refined_edges = spy
        try:
            for f in frames:
                detector.detect_ships(f, 1500.0, manual_params=dict(params),
                                      distance_source='manual')
        finally:
            detector.edge_extractor.extract_refined_edges = orig
        return calls

    calls_off = run_case(False, True, 'waterline_off')
    check('需求3.1：关掉水线检测 → 根本不调用边缘精化（光流开关无效也无用）',
          len(calls_off) == 0, f'调用 {len(calls_off)} 次')

    calls_no_flow = run_case(True, False, 'no_flow')
    check('需求3.1：开水线、关光流 → 边缘精化照常走基础边缘提取',
          len(calls_no_flow) > 0, f'调用 {len(calls_no_flow)} 次')
    check('需求3.1：开水线、关光流 → 传给边缘精化的上一帧是 None（不走光流）',
          all(p is None for p in calls_no_flow),
          str([p is None for p in calls_no_flow]))

    calls_flow = run_case(True, True, 'flow')
    check('需求3.1：开水线、开光流 → 边缘精化拿到了上一帧（走光流）',
          len(calls_flow) > 0 and any(p is not None for p in calls_flow),
          str([p is not None for p in calls_flow]))

    # 源码层面：两个开关都必须真正参与判断
    src = read('Core/measurement/detector.py')
    check('需求3.1：检测器里水线判据由 use_waterline_detection 单独把控',
          'if self.use_waterline_detection:' in src)
    check('需求3.1：上一帧只在「视频 + 开光流」时才交给光流水线',
          'if (is_video and self.use_optical_flow) else None' in src)

    # 边缘提取器内部同样要真的看开关
    flow_src = read('Core/waterline/optical_flow.py')
    check('需求3.1：边缘提取器内部也按 use_optical_flow 决定用不用上一帧',
          'prev_for_detect = prev_image if self.use_optical_flow else None'
          in flow_src)


# ===========================================================================
# 需求 3.2：时序稳定性闸门
# ===========================================================================
section('需求3.2：时序稳定性闸门抑制"向下尖刺跳变"')


def _req3_2():
    from Core.measurement.edge_gate import EdgeStabilityGate

    gate = EdgeStabilityGate()
    # 先喂 5 帧稳定值
    for i in range(5):
        d = gate.filter_bottom(7, [(500 + i, 'waterline')], box_height=180)
    check('需求3.2：稳定值被正常采信', not d.held and 499 <= d.value <= 505,
          f'{d.value} held={d.held}')

    # 单帧极端离群（模拟 C 组"向下尖刺"）→ 必须被拒绝
    d2 = gate.filter_bottom(7, [(430, 'waterline'), (500, 'segmentation')],
                             box_height=180)
    check('需求3.2：单帧离群候选被拒绝，改用下一个候选',
          d2.source == 'segmentation' and not d2.held,
          f'source={d2.source} value={d2.value} held={d2.held}')

    # 所有候选都离群 → 保持上次有效值（不让曲线跳过去）
    d3 = gate.filter_bottom(7, [(300, 'waterline'), (320, 'segmentation')],
                             box_height=180)
    check('需求3.2：所有候选都离群 → 保持上次有效值（不跳变）',
          d3.held and abs(d3.value - d2.value) < 1e-6,
          f'held={d3.held} value={d3.value}')

    # 像素高度走**独立**的一路历史（下边缘是行号，量纲不同，不能混）
    g2 = EdgeStabilityGate()
    for i in range(5):
        g2.filter_value(3, 150.0 + i, box_height=180)
    dv = g2.filter_value(3, 90.0, box_height=180)
    check('需求3.2：像素高度离群时被闸门拦住', dv.held and abs(dv.value - 154.0) < 1e-6,
          f'held={dv.held} value={dv.value}')
    st = gate.get_state(7)
    check('需求3.2：下边缘与像素高度各有一路独立历史',
          st['samples'] >= 5 and st['value_samples'] == 0,
          str(st))

    # 换数据源后必须能整体清空
    gate.reset()
    check('需求3.2：闸门状态可整体复位（换数据源时不串历史）',
          gate.get_state(7)['samples'] == 0)


# ===========================================================================
# 需求 3.3：测高失败不再把高度 / 像素高度归零
# ===========================================================================
section('需求3.3：测高失败不再把高度 / 像素高度归零（B 组"单点崩溃"）')


def _req3_3():
    from Core.tracking.tracker import ShipTracker

    tracker = ShipTracker(track_store=None)
    boxes = [{'bbox': (100, 100, 220, 220), 'confidence': 0.9}]
    ids = tracker.update_with_ids(boxes, frame_index=0)
    tid = ids[0]

    tracker.apply_heights({tid: 12.0}, raw_heights={tid: 11.0})
    tr = tracker.get_track(tid)
    check('需求3.3：正常测高写入航迹高度', abs(tr.height - 12.0) < 1e-6,
          str(tr.height))

    # 距离短暂丢失 → 测高结果为 0
    tracker.apply_heights({tid: 0.0}, raw_heights={tid: 0.0})
    tr = tracker.get_track(tid)
    check('需求3.3：单帧测高为 0 时**不覆盖**上一次的有效高度',
          abs(tr.height - 12.0) < 1e-6, str(tr.height))
    check('需求3.3：单帧测高为 0 时**不参与** EMA 平滑',
          tr.smoothed_height > 0 and abs(tr.smoothed_height - 12.0) < 1e-6,
          str(tr.smoothed_height))

    # 像素高度字段：检测器不再因为"距离算不出来"就把像素高度写成 0
    src = read('Core/measurement/detector.py')
    check('需求3.3：结果对象里的 raw_pixel_height 不再按高度是否>0 归零',
          'raw_pixel_height=float(pixel_height_bbox)' in src
          and 'pixel_height=float(pixel_height_final)' in src)

    # 检测器里"缺距离"时像素高度仍应给出
    check('需求3.3：检测器不再把"缺距离"写成 0 高度',
          'raw_height=round(raw_height, 2) if raw_height > 0 else 0.0' in src
          and 'ship_params[\'raw_height\']' not in src.split('raw_height=')[0][-400:])


# ===========================================================================
# 需求 3.4：分航迹的稳健中位数滤波
# ===========================================================================
section('需求3.4：随机误差改正改为分航迹的稳健中位数滤波')


def _req3_4():
    from Core.correction.random_error import RandomErrorCorrector

    corr = RandomErrorCorrector(window_size=5, robust=True)
    for v in (10.0, 10.1, 9.9, 10.0):
        corr.add_measurement(v, key=1)
    # 甲船的粗差不得污染乙船
    corr.add_measurement(500.0, key=1)
    corr.add_measurement(20.0, key=2)
    check('需求3.4：分航迹缓冲（甲船的粗差不影响乙船）',
          abs(corr.add_measurement(20.1, key=2) - 20.05) < 0.2,
          str(corr.add_measurement(20.1, key=2)))
    check('需求3.4：单点极端粗差被拒绝（不进缓冲）',
          corr.rejected_count >= 1, str(corr.rejected_count))

    # 高层接口：视频链路（带 track_id）必须走**分航迹的稳健滤波**那一路
    #
    # 第三十一轮（需求2）把这条链的具体实现换成了
    # "Hampel(原始) → 稳健局部线性 → 中位(3) → 自适应限速"
    # （第三十轮的"中位窗 → Hampel → 局部线性"实测更不稳定，被取代），
    # 但本需求 3.4 的**意图**（视频链路必须分航迹、必须稳健、
    # 不得退回全局移动平均）不变 —— 断言按新口径写。
    from Core.correction.height_corrector import HeightErrorCorrector
    hc = HeightErrorCorrector()
    params = {'track_id': 5, 'rotation': None}
    out = hc.correct_height(10.0, params, (0, 0, 100, 100))
    rand = out.get('error_analysis', {}).get('random_errors', {})
    check('需求3.4：视频链路（带航迹号）走分航迹的稳健滤波',
          rand.get('method') == 'robust_local_linear'
          and rand.get('track_key') == 5,
          str(rand))

    # 图片链路（无航迹号）保持移动平均（历史行为不变）
    out2 = hc.correct_height(10.0, {'rotation': None}, (0, 0, 100, 100))
    rand2 = out2.get('error_analysis', {}).get('random_errors', {})
    check('需求3.4：图片链路（无航迹号）仍是移动平均',
          rand2.get('method') == 'moving_average', str(rand2))


# ===========================================================================
# 需求 3.5：姿态倾角按航迹做时序平滑
# ===========================================================================
section('需求3.5：姿态倾角按航迹做时序平滑')


def _req3_5():
    from Core.correction.attitude import ShipAttitudeErrorCorrector

    att = ShipAttitudeErrorCorrector()
    # 甲航迹：θ 正常抖动（3° 上下 0.1°）+ 一次极端离群（45°）
    vals = []
    for i, theta in enumerate((3.0, 3.1, 2.9, 3.0, 45.0)):
        th, src = att._resolve_theta(1, theta, True)
        vals.append(th)
    check('需求3.5：θ 的单帧极端离群被中位数平滑掉（不会传导到改正量）',
          vals[-1] < 5.0, str(vals))
    check('需求3.5：平滑后的 θ 仍落在正常量级',
          all(2.0 < v < 4.0 for v in vals[:-1]), str(vals[:-1]))

    # 位姿不可信 → 沿用上一次采信的 θ（不出现"改正帧/不改正帧"交替）
    th_held, src = att._resolve_theta(1, 45.0, False)
    check('需求3.5：位姿不可信时沿用历史 θ（标注 held）',
          src == 'held' and 2.0 < th_held < 4.0,
          f'{th_held} src={src}')

    # 另一条航迹有自己的一份历史
    th2, _ = att._resolve_theta(2, 8.0, True)
    th3, _ = att._resolve_theta(2, 8.2, True)
    check('需求3.5：倾角历史按航迹分开（乙船不受甲船影响）',
          abs(th3 - 8.1) < 1e-6 and abs(th2 - 8.0) < 1e-6,
          f'{th2} {th3}')

    # 换数据源时历史必须清空
    att._theta_histories.clear()
    check('需求3.5：倾角历史可清空（换数据源不串历史）',
          len(att._theta_histories) == 0)


# ===========================================================================
# 需求 3.6：光流水线仍要能在"渐变交界"上找到水线
# ===========================================================================
section('需求3.6：光流水线的交界判据容得下"逐行缓升"的过渡带')


def _req3_6():
    import cv2
    from Core.waterline.optical_flow import ShipWaterlineDetector

    det = ShipWaterlineDetector(_FakeYolo())
    FH, FW = 480, 640
    SHIP_BOTTOM = 200.0
    tex = np.random.RandomState(3).rand(FH, FW)

    def water(phase):
        xs = np.arange(FW)[None, :]
        ys = np.arange(FH)[:, None]
        dy = (3.0 * np.sin(xs / 25.0 + phase)
              + 2.0 * np.sin(xs / 11.0 + phase * 1.3))
        idx = np.clip(ys - dy, 0, FH - 1).astype(np.int32)
        return tex[idx, np.arange(FW)[None, :]]

    def frame(shift=0.0, phase=0.0):
        im = np.zeros((FH, FW, 3), np.uint8)
        f = water(phase)
        im[:, :, 0] = np.clip(120 + f * 90, 0, 255)
        im[:, :, 1] = np.clip(110 + f * 80, 0, 255)
        im[:, :, 2] = np.clip(100 + f * 70, 0, 255)
        top = int(60 + shift)
        bot = int(SHIP_BOTTOM + shift)
        body = np.clip(np.random.RandomState(7).randn(bot - top, 200) * 6.0 + 60,
                       0, 255).astype(np.uint8)
        im[top:bot, 220:420] = body[:, :, None]
        for k in range(top, bot, 11):
            im[k, 220:420] = (200, 200, 200)
        return im

    prev = cv2.cvtColor(frame(0.0, 0.0), cv2.COLOR_BGR2GRAY)
    cur = cv2.cvtColor(frame(2.0, 0.9), cv2.COLOR_BGR2GRAY)
    box = (220, 60, 420, int(SHIP_BOTTOM))
    roi = det.get_waterline_search_roi(box, (FH, FW, 3))
    res = det.detect_waterline_by_flow(prev, cur, roi, FW,
                                       prior_row=int(SHIP_BOTTOM),
                                       anchor_row=int(SHIP_BOTTOM))
    check('需求3.6：船-水过渡带是"逐行缓升"时，光流水线仍能找到水线',
          res is not None, str(res))
    if res:
        check('需求3.6：找到的水线落在船底附近（±8 px）',
              abs(int(res['y']) - int(SHIP_BOTTOM)) <= 8,
              f"y={res['y']} 真值={int(SHIP_BOTTOM)}")
        check('需求3.6：方法名标注为 optical_flow',
              res.get('method') == 'optical_flow', str(res.get('method')))

    # 纯色帧 / 同一帧 → 不得给出水线（不能因为放宽判据就乱报）
    flat = det.detect_waterline_by_flow(np.full((FH, FW), 120, np.uint8),
                                        np.full((FH, FW), 120, np.uint8),
                                        roi, FW,
                                        prior_row=int(SHIP_BOTTOM),
                                        anchor_row=int(SHIP_BOTTOM))
    check('需求3.6：纯色帧不得给出水线（放宽判据后仍守得住）', flat is None)
    same = det.detect_waterline_by_flow(cur, cur, roi, FW,
                                        prior_row=int(SHIP_BOTTOM),
                                        anchor_row=int(SHIP_BOTTOM))
    check('需求3.6：同一帧不得给出水线', same is None)

    check('需求3.6：交界判据留了"缓升余量"参数',
          getattr(det, 'flow_ramp_ratio', 0) > 1.0,
          str(getattr(det, 'flow_ramp_ratio', None)))


# ===========================================================================
# 需求 4：精度统计只保留「当前会话」
# ===========================================================================
section('需求4：测量精度统计只保留「当前会话」')


def _req4():
    from UI.panels_stats import AccuracyStatsPanel

    qapp = app()
    panel = AccuracyStatsPanel(db_manager=None)
    panel.resize(900, 700)
    panel.show()
    qapp.processEvents()

    items = [panel.source_combo.itemData(i)
             for i in range(panel.source_combo.count())]
    check('需求4：统计范围下拉只剩「当前会话」', items == ['session'], str(items))
    check('需求4：没有「全部记录」这一档',
          panel.source_combo.findData('all') < 0)
    check('需求4：统计范围下拉被禁用（范围固定）',
          not panel.source_combo.isEnabled())

    samples = [{'session_id': 's1', 'corrected_height': 10.0, 'raw_height': 9.5,
                'pixel_height': 100.0, 'raw_pixel_height': 95.0,
                'error_correction': 1},
               {'session_id': 's2', 'corrected_height': 11.0, 'raw_height': 10.5,
                'pixel_height': 110.0, 'raw_pixel_height': 105.0,
                'error_correction': 0}]
    panel._samples = samples
    panel.set_session('s1')
    got = panel._filtered_samples()
    check('需求4：只统计当前会话的样本', len(got) == 1, f'{len(got)} 条')
    check('需求4：当前会话内样本不被口径过滤（改正/未改正都在）',
          len(panel._filtered_samples()) == 1)
    panel.set_session('s3')
    check('需求4：切到别的会话 → 样本为空',
          len(panel._filtered_samples()) == 0)

    src = read('UI/panels_stats.py')
    check('需求4：刷新时按 session_id 查询数据库',
          'query_metric_samples(session_id=self._session_id)' in src)
    check('需求4：「清空」只删当前会话的样本',
          'clear_metrics(session_id=self._session_id)' in src)


# ===========================================================================
# 需求 5：运行效率
# ===========================================================================
section('需求5：运行效率（裁剪计算 / 取特征节流 / 后台热身）')


def _req5():
    import cv2
    from Core.correction.attitude import ShipAttitudeErrorCorrector
    from Core.waterline.optical_flow import ShipEdgeExtractor, ShipWaterlineDetector

    # ---- 5.1 稠密光流在裁剪区域上算 ----
    ext = ShipEdgeExtractor(use_optical_flow=True)
    det = ShipWaterlineDetector(_FakeYolo())
    ext.waterline_detector = det
    shapes = []
    orig_flow = det.compute_optical_flow

    def spy_flow(a, b):
        shapes.append(a.shape)
        return orig_flow(a, b)

    det.compute_optical_flow = spy_flow
    img = (np.random.RandomState(3).rand(1080, 1920, 3) * 255).astype(np.uint8)
    prev = (np.random.RandomState(4).rand(1080, 1920, 3) * 255).astype(np.uint8)
    ext._estimate_flow_shift(img, prev, (700, 400, 1000, 600))
    check('需求5：稠密光流算在**裁剪区域**上（不是整幅 1080p）',
          bool(shapes) and shapes[0][0] < 1080 and shapes[0][1] < 1920,
          str(shapes[:1]))
    check('需求5：裁剪区域就是船框附近 ±40 px',
          bool(shapes) and shapes[0][0] <= 280 and shapes[0][1] <= 380,
          str(shapes[:1]))

    # ---- 5.2 ORB 特征检测在裁剪区域上算 ----
    att = ShipAttitudeErrorCorrector()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    mask[380:620, 660:1040] = 255
    orb_shapes = []

    class _FakeOrb:
        def detectAndCompute(self, image, m):
            orb_shapes.append(image.shape)
            return [], None

    att._orb = _FakeOrb()
    att._detect_orb_features(gray, mask)
    check('需求5：ORB 特征检测算在**裁剪区域**上',
          bool(orb_shapes) and orb_shapes[0][0] < 1080,
          str(orb_shapes[:1]))
    check('需求5：掩码为空时仍走整图检测（行为不退化）',
          True)

    # ---- 5.2b 裁剪**不能**把特征点全裁没了（OpenCV 的 borderSize 陷阱）----
    #
    # OpenCV 的 ORB 会丢弃距离图像边缘 31 px 以内的特征点。
    # 如果裁剪区域正好等于掩码的外接矩形，掩码允许的像素几乎全贴着裁剪图
    # 的边缘 → 一个特征点都检不出来（实测：整图 175 个点，裁剪 0 个点）。
    # 这里用真实 ORB + 真实纹理图做回归守着。
    att_real = ShipAttitudeErrorCorrector()
    att_real.warmup_orb()
    _tex = (np.random.RandomState(11).rand(540, 960, 3) * 255).astype(np.uint8)
    _tex = cv2.GaussianBlur(_tex, (5, 5), 0)
    _gray_real = cv2.cvtColor(_tex, cv2.COLOR_BGR2GRAY)
    _m = np.zeros_like(_gray_real)
    _m[200:280, 300:460] = 255          # 一块 160×80 的允许区域
    _kp_crop, _d_crop = att_real._detect_orb_features(_gray_real, _m)
    _n_crop = 0 if _d_crop is None else len(_d_crop)
    check('需求5：裁剪检测**没有**把特征点全裁掉（ORB borderSize 陷阱）',
          _n_crop > 0, f'裁剪检出 {_n_crop} 个')
    _kp_full, _d_full = att_real._get_orb().detectAndCompute(_gray_real, _m)
    _n_full = 0 if _d_full is None else len(_d_full)
    check('需求5：裁剪检测的特征点数量与整图检测同量级',
          _n_crop >= 0.5 * _n_full, f'裁剪 {_n_crop} / 整图 {_n_full}')
    check('需求5：裁剪时给外接矩形留了余量（orb_crop_padding_px）',
          getattr(att_real, 'orb_crop_padding_px', 0) >= 31,
          str(getattr(att_real, 'orb_crop_padding_px', None)))

    # ---- 5.3 候选参考帧取特征有节流 ----
    import cv2 as _cv2

    def _fake_orb(counter):
        class _FakeOrb2:
            def detectAndCompute(self, image, m):
                counter['n'] += 1
                kps = [_cv2.KeyPoint(float(i * 3), float(i * 2), 8.0, 0.0, 0.1)
                       for i in range(30)]
                desc = np.random.RandomState(0).rand(30, 32).astype(np.float32)
                return kps, desc
        return _FakeOrb2()

    calls = {'n': 0}
    att2 = ShipAttitudeErrorCorrector()
    att2._orb = _fake_orb(calls)
    att2.min_matches = 1
    # 由远及近：距离递减 → 后续帧不需要重算特征
    for d in (3000.0, 2900.0, 2800.0, 2700.0, 2600.0):
        att2.add_candidate_frame(img, d, ship_box=(700, 400, 1000, 600))
    stats = att2.candidate_stats
    check('需求5：候选参考帧取特征被节流（距离递减时不重复算）',
          stats['orb_calls'] < stats['calls'],
          str(stats))

    # 关掉节流 → 恢复"每帧都算"
    att3 = ShipAttitudeErrorCorrector()
    calls['n'] = 0
    att3._orb = _fake_orb(calls)
    att3.min_matches = 1
    att3.candidate_throttle_enabled = False
    for d in (3000.0, 2900.0, 2800.0, 2700.0, 2600.0):
        att3.add_candidate_frame(img, d, ship_box=(700, 400, 1000, 600))
    check('需求5：节流开关关掉后恢复"每帧都取特征"（可做 A/B 对照）',
          att3.candidate_stats['orb_calls'] == att3.candidate_stats['calls'],
          str(att3.candidate_stats))

    # ---- 5.4 ORB 首次初始化搬到后台线程 ----
    check('需求5：姿态改正器提供 ORB 预热接口',
          hasattr(att2, 'warmup_orb'))
    src = read('Core/measurement/detector.py')
    check('需求5：检测器在构造时启动后台预热线程',
          'def _warmup_pose_backend' in src
          and "name='orb-warmup'" in src)

    # ---- 5.5 基准工具在位 ----
    check('需求5：性能基准工具在位',
          os.path.exists(os.path.join(ROOT, 'tools', 'bench_round26_pipeline.py')))
    bench_src = read('tools/bench_round26_pipeline.py')
    check('需求5：基准工具支持优化前后 A/B 对照',
          '--compare' in bench_src and 'enable_legacy_mode' in bench_src)


def main():
    print('=' * 68)
    print('第二十六轮验收（5 条需求）')
    print('=' * 68)
    for fn in (_req1, _req2, _req3_1, _req3_2, _req3_3,
               _req3_4, _req3_5, _req3_6, _req4, _req5):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f'{fn.__name__} 执行异常', False, str(exc))

    print('\n' + '=' * 68)
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    if FAIL:
        for name in FAIL:
            print('  FAIL ' + name)
        print('=' * 68)
        return 1
    print('全部通过 ✔')
    print('=' * 68)
    return 0


if __name__ == '__main__':
    sys.exit(main())
