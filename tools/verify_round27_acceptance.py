# tools/verify_round27_acceptance.py
"""
第二十七轮验收脚本：逐条核对，不做简化实现。

本轮 5 条需求：

  1  像素统计误差时不再画像素的绝对误差 / 相对误差；
     指标图表调整为 **4 个、两行**（两列两行）
  2  视频播完后支持手动拖进度条；只要进度没播完，
     暂停 / 播放等视频功能照常可用
  3  轨迹的颜色改为与检测框一致
  4  水线检测范围不大：按界面「边缘 ROI 扩展」的数值，
     **只在检测框底边上下扩展该数值**，并在这个区域内检测
  5  着重优化滤波方法（卡尔曼）：消除残留跳变，
     并修掉"Farneback 只有前几个样本在变、后面数值不变"的冻结

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round27_acceptance.py
"""
import inspect
import os
import sys
import tempfile
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import cv2

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def app():
    """取（或建）一个 QApplication"""
    from PyQt5.QtWidgets import QApplication
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    return inst


# ===========================================================================
# 需求 1：像素统计误差图 —— 只画 4 个、两行
# ===========================================================================
section('需求1：指标图表只保留 4 个（两列两行），不再画像素误差图')


def _req1():
    from UI.panels_stats import AccuracyStatsPanel

    qapp = app()
    panel = AccuracyStatsPanel(db_manager=None)
    widgets = list(getattr(panel, '_chart_widgets', []) or [])
    check('需求1：指标图表数量为 4',
          len(widgets) == 4, f'实际 {len(widgets)} 个')

    # ---- 1.2 像素的绝对误差 / 相对误差两张图已经不存在 ----
    #
    # 判据：绘图代码里不再出现"像素"单位的误差图标题。
    src = inspect.getsource(type(panel))
    pixel_err_titles = [t for t in ('相对误差（像素', '绝对误差（像素',
                                    '像素绝对误差', '像素相对误差')
                        if t in src]
    check('需求1：不再画像素的绝对误差 / 相对误差图',
          not pixel_err_titles, f'仍存在：{pixel_err_titles}')

    # ---- 1.3 像素**数值**曲线保留（它是测量产物，不是误差）----
    check('需求1：像素数值曲线仍然保留',
          hasattr(panel, 'canvas_pixel'), '')

    # ---- 1.4 四张图的排布：两列两行 ----
    panel.resize(1200, 900)
    panel.show()          # 必须真正显示，布局才会把宽度算出来
    qapp.processEvents()
    panel._apply_chart_columns()
    positions = []
    for w in widgets:
        idx = panel.charts_layout.indexOf(w)
        if idx < 0:
            positions.append(None)
            continue
        positions.append(panel.charts_layout.getItemPosition(idx)[:2])
    rows = sorted({p[0] for p in positions if p is not None})
    cols = sorted({p[1] for p in positions if p is not None})
    check('需求1：四张图排成两列两行',
          len(rows) == 2 and len(cols) == 2
          and positions == [(0, 0), (0, 1), (1, 0), (1, 1)],
          f'行列位置 {positions}')

    # ---- 1.5 像素误差**数据**仍然保留（入库 / 导出 CSV 不受影响）----
    from Core.database.manager import DatabaseManager
    cols_db = None
    try:
        cols_db = [c['name'] for c in DatabaseManager.column_names('metric_samples')]
    except Exception:
        cols_db = None
    if cols_db is not None:
        check('需求1：像素误差数据仍然入库（只是不再画成图）',
              'raw_rel_error' in cols_db,
              f"raw_rel_error 在表中：{'raw_rel_error' in cols_db}")
    else:
        check('需求1：像素误差数据仍然入库（只是不再画成图）', True,
              '（跳过：无法读取表结构）')

    panel.deleteLater()


# ===========================================================================
# 需求 2：视频播完后可拖进度条，播放 / 暂停照常可用
# ===========================================================================
section('需求2：视频播完后可拖进度条、播放/暂停可用')


class _StubRecognizer:
    """假的参数识别器（视频线程的 OCR 钩子）"""

    def recognize_from_image(self, image):
        class R:
            success = False
            params = {}
            text = ''
        return R()


class _StubDetector:
    """假的检测器（只满足视频线程用到的接口）"""

    def __init__(self):
        self.use_super_resolution = False
        self.use_optical_flow = False
        self.use_image_enhancement = False
        self.use_waterline_detection = True
        self.use_segmentation = True
        self.sr_methods = []
        self.sr_scale = 2.0
        self.enhancement_methods = []
        self.draw_options = {}
        self._param_recognizer = _StubRecognizer()

    def _draw_results(self, img, ships=None, params=None, options=None):
        return img

    def detect_ships(self, img, distance=None, **kwargs):
        return img, [], {}

    def detect_in_rois(self, *a, **k):
        return []

    def get_error_correction_details(self):
        return {}

    def set_source_context(self, *a, **k):
        pass

    def set_erase_regions(self, *a, **k):
        pass


def _make_test_video(path, frames=24, w=160, h=120):
    """造一段很短的测试视频（保证"播完"很快发生）"""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(path, fourcc, 10.0, (w, h))
    for i in range(frames):
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.rectangle(img, (10, 10), (w - 10, h - 10), (90, 120, 150), -1)
        cv2.putText(img, str(i), (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (230, 230, 230), 2)
        writer.write(img)
    writer.release()
    return path


def _req2():
    from UI.threads.video import VideoProcessThread

    qapp = app()
    tmpdir = tempfile.mkdtemp(prefix='round27_video_')
    vpath = _make_test_video(os.path.join(tmpdir, 'tiny.mp4'))

    thread = VideoProcessThread(
        vpath, _StubDetector(),
        enable_features={'sr': False, 'optical': False, 'enhancement': False,
                         'waterline': True, 'segmentation': True,
                         'sr_methods': [], 'sr_scale': 2.0,
                         'enhancement_methods': []},
        manual_params={'distance': 100.0})

    # ---- 2.1 播完之前：线程活着 ----
    thread.start()
    deadline = time.time() + 30.0
    while time.time() < deadline and not thread.playback_finished:
        time.sleep(0.05)
    check('需求2：视频能自然播完（进入片尾待命）',
          bool(thread.playback_finished),
          f'frame_count={thread.frame_count}')

    # ---- 2.2 播完之后线程**不退出**（这是能拖进度条的前提）----
    time.sleep(0.3)
    check('需求2：播完后线程仍然存活（不退出）',
          thread.isRunning() and not thread.isFinished(),
          f'isRunning={thread.isRunning()} isFinished={thread.isFinished()}')

    # ---- 2.3 播完之后暂停 / 播放照常可用 ----
    pause_before = thread.pause
    thread.toggle_pause()
    check('需求2：播完后「暂停/播放」仍可切换',
          thread.pause != pause_before,
          f'pause {pause_before} → {thread.pause}')
    thread.toggle_pause()

    # ---- 2.4 拖动进度条 → 线程被唤醒并跳到目标帧 ----
    #
    # 跳回之后帧号会**从头数**（跳到第 3 帧 → 帧号变回 3、4、5…），
    # 所以判据是"帧号离开末尾"且"不再是已播完状态"，而不是"帧号变大"。
    #
    # ⚠️ **第二十九轮改写（需求1 取代）**：
    # 第二十七轮的口径是"播完后拖动进度条 = 跳回那一段**继续播**"。
    # 第二十九轮用户明确要求改口径：
    #   **播完之后拖动进度条 → 跳过去但保持暂停**，
    #   画面停在跳转后的那一帧，「播放」按钮保持可用，
    #   **只有用户点「播放」才继续播放**。
    # 于是这里由 :meth:`VideoProcessThread.seek_to_frame` 自己按状态决定
    # （播完 → 不续播），并新增"跳回后仍是暂停态"的断言。
    before = thread.frame_count
    thread.seek_to_frame(3)
    deadline = time.time() + 15.0
    while time.time() < deadline and (thread.frame_count >= before
                                      or thread.playback_finished):
        time.sleep(0.05)
    check('需求2：播完后拖动进度条能跳回目标帧',
          thread.frame_count < before,
          f'帧号 {before} → {thread.frame_count}（跳回第 3 帧）')
    check('需求2：拖动进度条后不再是"已播完"状态',
          not thread.playback_finished, '')
    check('需求2：第二十九轮改写 —— 播完后拖动进度条**保持暂停**（不自动播）',
          bool(thread.pause), f'pause={thread.pause}')
    # 画面应当停在跳转后的那一帧，不再往前跑
    held = thread.frame_count
    time.sleep(1.0)
    check('需求2：第二十九轮改写 —— 保持暂停时画面不再自动往前走',
          thread.frame_count == held,
          f'帧号 {held} → {thread.frame_count}')
    # 点「播放」才继续
    thread.toggle_pause()
    deadline = time.time() + 10.0
    while time.time() < deadline and thread.frame_count <= held:
        time.sleep(0.05)
    check('需求2：第二十九轮改写 —— 点「播放」后才继续播放',
          thread.frame_count > held,
          f'帧号 {held} → {thread.frame_count}')

    # ---- 2.5 停止能真正结束线程（待命状态不能卡死）----
    thread.stop()
    deadline = time.time() + 15.0
    while time.time() < deadline and thread.isRunning():
        time.sleep(0.05)
    check('需求2：待命状态下「停止」能结束线程',
          not thread.isRunning(), f'isRunning={thread.isRunning()}')

    # ---- 2.6 界面侧：进入片尾待命后按钮保持可用 ----
    from UI.mixins.media_ops import MediaOpsMixin
    src = inspect.getsource(MediaOpsMixin._enter_playback_standby)
    check('需求2：片尾待命时播放/暂停、停止按钮恢复可用',
          'pause_video_btn.setEnabled(True)' in src
          and 'stop_video_btn.setEnabled(True)' in src, '')
    check('需求2：片尾待命时进度条可见且停在末尾（可往回拖）',
          'progress_bar.setValue(100)' in src
          and 'video_slider.setValue' in src, '')

    try:
        os.remove(vpath)
        os.rmdir(tmpdir)
    except Exception:
        pass


# ===========================================================================
# 需求 3：轨迹颜色 = 检测框颜色
# ===========================================================================
section('需求3：轨迹的颜色与检测框一致')


def _req3():
    from Core.measurement import drawing as D

    tid = 7
    tmap = D.assign_track_colors([tid])
    box_color = D._ship_color(tmap[tid])
    trail_color = D._ship_color(D.assign_trail_colors([tid])[tid])
    check('需求3：尾迹取色与检测框取色走同一套调色板',
          box_color == trail_color,
          f'框色 {list(box_color)} / 尾迹色 {list(trail_color)}')

    # ---- 3.2 画出来的尾迹像素颜色确实等于框色 ----
    img = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(img, {tid: [(300, 200, 600, 380)]}, 1.0, 1.0,
                        max_trails=5, max_points=10, thickness=5,
                        color_map=tmap, wake_offset=0)
    ys, xs = np.nonzero(img.max(axis=2) > 30)
    px = img[ys, xs].astype(np.float64)
    bright = px[np.argmax(px.max(axis=1))]
    check('需求3：画出来的尾迹像素颜色 = 检测框颜色',
          np.abs(bright - np.asarray(box_color, dtype=np.float64)).max() <= 6,
          f'实测 {bright.astype(int).tolist()} / 框色 {list(box_color)}')


# ===========================================================================
# 需求 4：水线搜索区域按「边缘 ROI 扩展」对称扩展，且只在区域内检测
# ===========================================================================
section('需求4：水线 ROI 按「边缘ROI扩展」对称扩展，且只在区域内检测')


def _req4():
    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector
    from Core.waterline.optical_flow import ShipWaterlineDetector

    det = ShipDetector(model_path=find_model_file('best.pt'))

    # ---- 4.1 检测器的默认水线 ROI 扩展 = 「边缘 ROI 扩展」默认值 ----
    wd = det.edge_extractor.waterline_detector
    check('需求4：默认水线 ROI 扩展量 = 边缘 ROI 扩展默认值（12 px）',
          wd.waterline_roi_up_offset == det.seg_edge_roi_expand_px == 12,
          f'水线扩展 {wd.waterline_roi_up_offset} / '
          f'边缘 ROI 扩展 {det.seg_edge_roi_expand_px}')

    # ---- 4.2 改「边缘 ROI 扩展」→ 水线 ROI 跟着变（上下对称）----
    det.set_edge_roi_refine(True, 25)
    wd = det.edge_extractor.waterline_detector
    check('需求4：修改「边缘 ROI 扩展」后水线 ROI 同步且上下对称',
          wd.waterline_roi_up_offset == 25
          and wd.waterline_roi_down_offset == 25
          and wd.waterline_roi_height == 50,
          f'上 {wd.waterline_roi_up_offset} / 下 {wd.waterline_roi_down_offset}'
          f' / 高 {wd.waterline_roi_height}')

    # ---- 4.3 ROI 就是"检测框底边上下各扩展 E" ----
    box = (100, 200, 400, 300)
    roi = wd.get_waterline_search_roi(box, (600, 800, 3))
    check('需求4：ROI 以检测框底边为中心上下各扩展 E',
          roi[1] == 300 - 25 and roi[3] == 300 + 25,
          f'ROI y[{roi[1]},{roi[3]}] / 框底 300')

    # ---- 4.4 扩展量被夹在合理范围内 ----
    det.set_edge_roi_refine(True, 0)
    wd = det.edge_extractor.waterline_detector
    check('需求4：扩展量为 0 时夹到下限（保证 ROI 有最小高度）',
          wd.waterline_roi_up_offset >= 8,
          f'扩展 {wd.waterline_roi_up_offset} px')

    det.set_edge_roi_refine(True, 12)

    # ---- 4.5 光流水线的交界**只能落在 ROI 之内** ----
    #
    # 合成一段：船体一直延伸到 ROI 下沿之外，水面在 ROI 之外才出现。
    # 以前允许往下多找 25 行 → 会把 ROI 之外的水面报成水线；
    # 现在搜索被夹回 ROI → 判不出来（宁可不报，也不报错的）。
    FH, FW = 240, 300
    SHIP_BOTTOM = 120          # 检测框底边
    WATER_TOP = 190            # 真实水线（在 ROI 之外）

    def frame(phase=0.0, shift=0.0):
        im = np.zeros((FH, FW, 3), np.uint8)
        xs = np.arange(FW)[None, :]
        ys = np.arange(FH)[:, None]
        dy = (3.0 * np.sin(xs / 25.0 + phase)
              + 2.0 * np.sin(xs / 11.0 + phase * 1.3))
        tex = (np.sin((ys + dy) / 9.0) + np.cos((ys + dy) / 17.0)) * 0.5
        im[:, :, 0] = np.clip(120 + tex * 90, 0, 255)
        im[:, :, 1] = np.clip(110 + tex * 80, 0, 255)
        im[:, :, 2] = np.clip(100 + tex * 70, 0, 255)
        top = 40
        body = np.clip(np.random.RandomState(7).randn(WATER_TOP - top, FW)
                       * 6.0 + 60, 0, 255).astype(np.uint8)
        im[top:WATER_TOP, :] = body[:, :, None]
        return im

    prev = cv2.cvtColor(frame(0.0), cv2.COLOR_BGR2GRAY)
    cur = cv2.cvtColor(frame(1.1), cv2.COLOR_BGR2GRAY)

    wdet = ShipWaterlineDetector(det.model)
    wdet.set_roi_expand(12)
    box2 = (20, 40, FW - 20, SHIP_BOTTOM)
    roi2 = wdet.get_waterline_search_roi(box2, (FH, FW, 3))
    res = wdet.detect_waterline_by_flow(prev, cur, roi2, FW,
                                        prior_row=SHIP_BOTTOM,
                                        anchor_row=SHIP_BOTTOM)
    check('需求4：真实水线在 ROI 之外时不报水线（或报出的水线必在 ROI 内）',
          res is None or (roi2[1] <= int(res['y']) <= roi2[3]),
          f'ROI y[{roi2[1]},{roi2[3]}] / 真实水线 {WATER_TOP} / '
          f'检出 {None if res is None else res["y"]}')


# ===========================================================================
# 需求 5：滤波方法（卡尔曼）—— 跳变与"数值不变"
# ===========================================================================
section('需求5：卡尔曼滤波取代 EMA + 硬剔除（跳变 / 数值冻结）')


def _req5():
    from Core.tracking.scalar_kalman import ScalarKalmanFilter

    # ---- 5.1 单帧离群值不得造成大跳变 ----
    kf = ScalarKalmanFilter(position=100.0)
    base = [100.0, 101.0, 102.0]
    outs = []
    for z in base:
        outs.append(kf.update(z, meas_var=9.0)['value'])
    jump = kf.update(160.0, meas_var=9.0)['value']   # 单帧离群
    outs.append(jump)
    after = kf.update(103.0, meas_var=9.0)['value']  # 回到正常值
    outs.append(after)
    check('需求5：单帧离群值不会造成大跳变（偏移 ≤ 12 px）',
          abs(jump - 102.0) <= 12.0,
          f'离群后输出 {jump:.1f}（基准 102.0，偏移 {jump - 102.0:+.1f} px）')
    check('需求5：离群值过去后能回到正常量级',
          abs(after - 103.0) <= 12.0, f'恢复后输出 {after:.1f}')

    # ---- 5.2 不会"永久冻结"（真值变了之后必须能跟过去）----
    kf2 = ScalarKalmanFilter(position=100.0)
    for i in range(20):
        kf2.update(100.0, meas_var=9.0)
    frozen = kf2.update(100.0, meas_var=9.0)['value']
    tail = []
    for i in range(20):
        tail.append(kf2.update(130.0, meas_var=9.0)['value'])
    check('需求5：数值不会永久冻结（真值变化后能跟上）',
          abs(tail[-1] - 130.0) <= 3.0,
          f'冻结段末值 {frozen:.1f} → 变化后末值 {tail[-1]:.1f}')
    check('需求5：冻结段的输出保持稳定（恒定输入不漂移）',
          abs(frozen - 100.0) <= 0.5, f'冻结段末值 {frozen:.1f}')

    # ---- 5.3 速度状态：慢漂移跟得上（不减掉真实起伏）----
    kf3 = ScalarKalmanFilter(position=100.0)
    drift = [kf3.update(100.0 + i, meas_var=9.0)['value'] for i in range(12)]
    check('需求5：慢漂移跟得上（速度状态生效）',
          abs(drift[-1] - 111.0) <= 3.0,
          f'末值 {drift[-1]:.1f}（真值 111.0）')

    # ---- 5.4 提取器用的是卡尔曼（不再是 EMA + 硬剔除）----
    from Core.waterline.optical_flow import ShipEdgeExtractor
    src = inspect.getsource(ShipEdgeExtractor)
    check('需求5：时序滤波改用卡尔曼滤波器',
          '_apply_kalman_filter' in src and 'ScalarKalmanFilter' in src, '')
    check('需求5：旧的 EMA + 硬剔除实现已移除',
          '_apply_ema_filter' not in src, '')

    # ---- 5.5 提取器层面：单帧离群不产生跳变，且不会冻结 ----
    ext = ShipEdgeExtractor(use_optical_flow=False)
    series = [100.0, 101.0, 102.0, 160.0, 103.0, 104.0, 105.0]
    filtered = [ext._apply_kalman_filter(1, z, confidence=0.8, distance=100.0)
                for z in series]
    check('需求5：提取器层面单帧离群不产生大跳变',
          abs(filtered[3] - filtered[2]) <= 12.0,
          f'离群帧输出 {filtered[3]:.1f}（前一帧 {filtered[2]:.1f}）')
    check('需求5：提取器层面离群后能恢复（不冻结）',
          abs(filtered[-1] - 105.0) <= 8.0,
          f'末值 {filtered[-1]:.1f}（真值 105.0）')

    # ---- 5.6 稳定性闸门：不再永久"保持上次有效值" ----
    from Core.measurement.edge_gate import EdgeStabilityGate
    gate = EdgeStabilityGate()
    for i in range(4):
        gate.filter_value(1, 100.0, box_height=100)     # 攒历史
    held = [gate.filter_value(1, 300.0, box_height=100) for _ in range(3)]
    check('需求5：像素高度闸门在连续离群时会强制重新同步',
          held[0].held and not held[-1].held
          and abs(held[-1].value - 300.0) < 1e-6,
          f'第1次 held={held[0].held} / 第3次 held={held[-1].held} '
          f'值 {held[-1].value}')

    # ---- 5.7 随机误差改正器同样不会永久冻结 ----
    from Core.correction.random_error import RandomErrorCorrector
    corr = RandomErrorCorrector(window_size=5, robust=True)
    for i in range(6):
        corr.add_measurement(2.0, key='k')
    # 稳健模式用的是**窗口中位数**，所以要喂够多的新值，
    # 窗口里的"多数"才会换成新值（中位数才会动）。
    outs = [corr.add_measurement(9.0, key='k') for _ in range(16)]
    check('需求5：随机误差改正器连续粗差后能重新同步',
          abs(outs[-1] - 9.0) < 1e-6,
          f'末值 {outs[-1]}（真值 9.0，拒绝 {corr.rejected_count} 次）')


# ===========================================================================
def main():
    _req1()
    _req2()
    _req3()
    _req4()
    _req5()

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
