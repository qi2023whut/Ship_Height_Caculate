# tools/verify_round29_acceptance.py
"""
第二十九轮验收脚本：逐条核对，不做简化实现。

本轮 3 条需求：

  1  视频进度条：
     · 播放中拖动 → 接着播放；
     · **播完**后拖动 → 跳过去但**保持暂停**，「播放」按钮可用，
       只有用户点「播放」才继续；
  2  精度统计里的高度曲线仍有强烈变化：
     · Lucas-Kanade 下"某些时段后持续走高"；
     · Farneback 下"某个时段内走低、然后回来"。
     本轮把**位移估计口径**统一到船体带、切断**滤波自反馈**、
     给 σ̂ 的影响封顶，并给出可复现的合成回归；
  3  组件在不同屏幕（笔记本 / 大屏）之间保持不错乱、不换行、不显示不全，
     大屏上能**自动放大**。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round29_acceptance.py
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
# 需求 1：视频进度条语义
# ===========================================================================
section('需求1：播放中拖动续播 / 播完后拖动保持暂停')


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


def _req1():
    from UI.threads.video import VideoProcessThread

    qapp = app()
    tmpdir = tempfile.mkdtemp(prefix='round29_video_')
    vpath = _make_test_video(os.path.join(tmpdir, 'tiny.mp4'))

    # ---- 1.1 接口：seek_to_frame 支持 resume -------------------------
    sig = inspect.signature(VideoProcessThread.seek_to_frame)
    check('需求1：seek_to_frame 支持 resume 参数（播完→不续播由线程自决）',
          'resume' in sig.parameters, str(sig))

    thread = VideoProcessThread(
        vpath, _StubDetector(),
        enable_features={'sr': False, 'optical': False, 'enhancement': False,
                         'waterline': True, 'segmentation': True,
                         'sr_methods': [], 'sr_scale': 2.0,
                         'enhancement_methods': []},
        manual_params={'distance': 100.0})
    thread.start()
    deadline = time.time() + 30.0
    while time.time() < deadline and not thread.playback_finished:
        time.sleep(0.05)
    check('需求1：视频能自然播完（进入片尾待命）',
          bool(thread.playback_finished), f'frame_count={thread.frame_count}')

    # ---- 1.2 播完后线程不退出（能拖进度条的前提）--------------------
    time.sleep(0.3)
    check('需求1：播完后线程仍然存活（不退出）',
          thread.isRunning() and not thread.isFinished(),
          f'isRunning={thread.isRunning()}')

    # ---- 1.3 播完后拖动进度条 → 保持暂停 ------------------------------
    before = thread.frame_count
    thread.seek_to_frame(3)
    deadline = time.time() + 15.0
    while time.time() < deadline and (thread.frame_count >= before
                                      or thread.playback_finished):
        time.sleep(0.05)
    check('需求1：播完后拖动进度条能跳回目标帧',
          thread.frame_count < before,
          f'帧号 {before} → {thread.frame_count}')
    check('需求1：拖动后不再是"已播完"状态',
          not thread.playback_finished, '')
    check('需求1：播完后拖动进度条**保持暂停**（不自动播）',
          bool(thread.pause), f'pause={thread.pause}')

    held = thread.frame_count
    time.sleep(1.0)
    check('需求1：保持暂停时画面不再自动往前走',
          thread.frame_count == held,
          f'帧号 {held} → {thread.frame_count}')

    # ---- 1.4 点「播放」才继续 ----------------------------------------
    thread.toggle_pause()
    deadline = time.time() + 10.0
    while time.time() < deadline and thread.frame_count <= held:
        time.sleep(0.05)
    check('需求1：点「播放」后才继续播放',
          thread.frame_count > held, f'帧号 {held} → {thread.frame_count}')

    # ---- 1.5 播放中拖动 → 接着播放 ------------------------------------
    thread.seek_to_frame(5)
    deadline = time.time() + 10.0
    while time.time() < deadline and (thread.frame_count <= 5
                                      or thread.playback_finished):
        time.sleep(0.05)
    check('需求1：播放中拖动进度条 → 跳到目标帧',
          5 <= thread.frame_count < 12,
          f'帧号 {thread.frame_count}')
    check('需求1：播放中拖动进度条 → **接着播放**（不被暂停）',
          not thread.pause, f'pause={thread.pause}')
    nxt = thread.frame_count
    deadline = time.time() + 10.0
    while time.time() < deadline and thread.frame_count <= nxt:
        time.sleep(0.05)
    check('需求1：播放中拖动后画面继续往前走',
          thread.frame_count > nxt, f'帧号 {nxt} → {thread.frame_count}')

    thread.stop()
    deadline = time.time() + 15.0
    while time.time() < deadline and thread.isRunning():
        time.sleep(0.05)
    check('需求1：停止能结束线程', not thread.isRunning(), '')

    # ---- 1.6 界面侧：按钮 / 进度条状态 --------------------------------
    from UI.mixins.media_ops import MediaOpsMixin
    src_press = inspect.getsource(MediaOpsMixin._on_slider_pressed)
    src_release = inspect.getsource(MediaOpsMixin._on_slider_released)
    src_sync = inspect.getsource(MediaOpsMixin._sync_pause_ui)
    src_standby = inspect.getsource(MediaOpsMixin._enter_playback_standby)

    check('需求1：按下进度条时记下"拖动前是否已播完"',
          '_slider_ended_before' in src_press, '')
    check('需求1：已播完时释放滑块 → 明确要求"不要续播"（resume=False）',
          'resume=False' in src_release, '')
    check('需求1：未播完时释放滑块 → 由线程自己决定是否续播',
          'seek_to_frame(target_frame)' in src_release, '')
    check('需求1：片尾待命时播放/暂停、停止按钮恢复可用',
          'pause_video_btn.setEnabled(True)' in src_standby
          and 'stop_video_btn.setEnabled(True)' in src_standby, '')
    check('需求1：片尾待命时进度条停在末尾（可以往回拖）',
          'progress_bar.setValue(100)' in src_standby, '')

    # ---- 1.7 界面侧行为：播完后拖动 → 传给线程的是 resume=False ------
    win = _make_window()
    try:
        class _FakeThread:
            def __init__(self):
                self.pause = False
                self.playback_finished = True
                self.total_frames = 100
                self.frame_count = 0
                self.calls = []

            def seek_to_frame(self, frame_number, resume=None):
                self.calls.append((frame_number, resume))

            def isRunning(self):
                return False

            def isFinished(self):
                return True

            def stop(self):
                pass

        fake = _FakeThread()
        win.video_thread = fake
        win.video_slider.setValue(300)     # 千分比 → 第 30 帧
        win._on_slider_pressed()
        check('需求1：按下时记住了"已播完"',
              win._slider_ended_before is True, '')
        win._on_slider_released()
        check('需求1：播完后拖动 → 线程收到 resume=False',
              fake.calls and fake.calls[-1][1] is False,
              f'calls={fake.calls}')
        check('需求1：播完后拖动 → 跳转帧号按总帧数换算正确',
              fake.calls and fake.calls[-1][0] == 30,
              f'calls={fake.calls}')

        # 播放中拖动 → 走"由线程自决"的路径
        fake2 = _FakeThread()
        fake2.playback_finished = False
        fake2.pause = False
        win.video_thread = fake2
        win.video_slider.setValue(500)
        win._on_slider_pressed()
        check('需求1：播放中按下时记住了"未播完"',
              win._slider_ended_before is False, '')
        win._on_slider_released()
        check('需求1：播放中拖动 → 线程自己决定续播（resume=None）',
              fake2.calls and fake2.calls[-1][1] is None,
              f'calls={fake2.calls}')

        # ---- 1.8 暂停态下「播放」按钮必须可用（功能核验）------------
        win._sync_pause_ui(True)
        btn = getattr(win, 'pause_video_btn', None)
        check('需求1：暂停时「播放」按钮可用且文案为「播放」',
              btn is not None and btn.isEnabled() and btn.text() == '播放',
              f'按钮 {None if btn is None else btn.text()!r} '
              f'enabled={None if btn is None else btn.isEnabled()}')
        win._sync_pause_ui(False)
        check('需求1：播放中按钮文案变回「暂停」',
              btn is not None and btn.text() == '暂停',
              f'按钮 {None if btn is None else btn.text()!r}')
        win._sync_pause_ui(True)
    finally:
        win.video_thread = None
        _destroy_window(win)

    try:
        os.remove(vpath)
        os.rmdir(tmpdir)
    except Exception:
        pass


# ===========================================================================
# 需求 2：光流位移口径 + 滤波自反馈 + σ̂ 封顶
# ===========================================================================
section('需求2：高度曲线不再"持续走高 / 先走低再回来"')


def _make_extractor(method='fb'):
    from Core.waterline.optical_flow import (ShipEdgeExtractor,
                                              ShipWaterlineDetector)
    ext = ShipEdgeExtractor(use_optical_flow=True)
    ext.set_method(method)
    ext.waterline_detector = ShipWaterlineDetector(None)
    ext.set_waterline_roi_expand(12)
    return ext


def _synthetic_hull_move(dy=4, size=(200, 220)):
    """造两帧：船体整体下移 dy 像素，**水面不动**

    船体占 rows 100..120（框底 = 120），水面占 rows 120..180。
    检测框取 (20, 100, 200, 150) —— 框里一半是船体、一半是水面，
    所以"整框取中位数"（旧 LK 口径）与"取框正中那一行"（旧 FB 口径）
    量到的都是**水面**的位移（0），只有"贴着框底的船体带"才量得到 dy。
    """
    h, w = size
    rng = np.random.RandomState(11)
    texture = rng.randint(0, 255, (h, w)).astype(np.float32)
    # 让纹理在垂直方向上"成块"，LK 才有点可跟
    texture = cv2.GaussianBlur(texture, (5, 5), 0)

    prev = np.zeros((h, w), np.float32)
    cur = np.zeros((h, w), np.float32)
    prev[100:121, :] = texture[100:121, :]
    cur[100 + dy:121 + dy, :] = texture[100:121, :]
    # 水面：两帧都有固定的波纹纹理（**不随船体移动**）
    wave = rng.randint(0, 255, (h, w)).astype(np.float32)
    prev[121:, :] = wave[121:, :]
    cur[121:, :] = wave[121:, :]
    prev = np.clip(prev, 0, 255).astype(np.uint8)
    cur = np.clip(cur, 0, 255).astype(np.uint8)
    prev = cv2.cvtColor(prev, cv2.COLOR_GRAY2BGR)
    cur = cv2.cvtColor(cur, cv2.COLOR_GRAY2BGR)
    return prev, cur, (20, 100, 200, 150)


def _old_style_estimates(prev, cur, box, anchor):
    """复现**旧口径**的位移估计，返回 (整框 LK 中位数, 正中行 FB 中位数)

    旧实现：LK 在**整个船框**上取位移中位数、FB 取**框正中那一行**。
    框里既有船体也有水面，量到的多半是水面的位移 —— 与水线判据用的
    ``camera_vy``（船体带）根本不是一回事。
    """
    from Core.waterline.optical_flow import ShipWaterlineDetector
    wd = ShipWaterlineDetector(None)
    x1, y1, x2, y2 = box
    g1 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
    # 旧 LK：整框取特征点，取位移中位数
    pts = cv2.goodFeaturesToTrack(g1[y1:y2, x1:x2], maxCorners=120,
                                  qualityLevel=0.01, minDistance=8, blockSize=7)
    old_lk = 0.0
    if pts is not None and len(pts):
        pts = pts.reshape(-1, 2).astype(np.float32)
        pts[:, 0] += x1
        pts[:, 1] += y1
        status, _err, flow_pts = wd.compute_optical_flow_lk(g1, g2, pts)
        if status is not None:
            ok = status.astype(bool)
            if np.count_nonzero(ok) >= 5:
                dy = flow_pts[ok, 1] - pts[ok, 1]
                dy = dy[np.isfinite(dy)]
                if dy.size:
                    old_lk = float(np.median(dy))
    # 旧 FB：框正中那一行
    flow = wd.compute_optical_flow(g1, g2)
    vy = flow[:, :, 1].astype(np.float64)
    mid = (y1 + y2) // 2
    old_fb = float(np.median(vy[mid, x1:x2]))
    return old_lk, old_fb


def _req2():
    from Core.waterline.optical_flow import ShipEdgeExtractor

    # ---- 2.1 位移估计：LK / FB 都只量船体带 -------------------------
    prev, cur, box = _synthetic_hull_move(dy=4)
    est = {}
    for method in ('lk', 'fb'):
        ext = _make_extractor(method)
        val = ext._estimate_flow_shift(cur, prev, box, anchor_bottom=120)
        est[method] = val
        check(f'需求2：{method} 位移估计只量**船体带**（水面不动不污染结果）',
              abs(val - 4.0) <= 1.2, f'实测 {val:+.2f} px（真值 +4 px）')

    # ---- 2.1b 旧口径量到的是水面（≈0），与新口径差出一截 ------------
    old_lk, old_fb = _old_style_estimates(prev, cur, box, 120)
    check('需求2：旧口径（整框 / 正中行）量的是水面位移（≈0）',
          abs(old_lk) <= 1.0 and abs(old_fb) <= 1.0,
          f'旧 LK {old_lk:+.2f} / 旧 FB {old_fb:+.2f}')
    check('需求2：新口径与旧口径差出一截（说明确实换了测量对象）',
          abs(est['lk'] - old_lk) >= 2.0
          and abs(est['fb'] - old_fb) >= 2.0,
          f'新 LK {est["lk"]:+.2f} / 旧 LK {old_lk:+.2f}；'
          f'新 FB {est["fb"]:+.2f} / 旧 FB {old_fb:+.2f}')

    # ---- 2.2 两个光流方法口径一致（同一段带、同一套符号）------------
    v_lk = est['lk']
    v_fb = est['fb']
    check('需求2：LK 与 Farneback 的位移口径一致（差 ≤ 1 px）',
          abs(v_lk - v_fb) <= 1.0, f'LK {v_lk:+.2f} / FB {v_fb:+.2f}')

    # ---- 2.3 LK 失败时退回 Farneback，口径不变 ----------------------
    src = inspect.getsource(ShipEdgeExtractor._estimate_flow_shift)
    check('需求2：LK 跟踪不上时退回 Farneback（且是同一条带）',
          "_lk_shift_on_band" in src and "flow_method == 'lk'" in src, '')
    check('需求2：存在 _lk_shift_on_band（带内 LK 位移中位数）',
          hasattr(ShipEdgeExtractor, '_lk_shift_on_band'), '')

    # ---- 2.4 切断"滤波自反馈"：判据失败时输出不再爬升 ----------------
    #
    # 合成场景：水线判据**连续失败**（模拟"检不出水线的那一段"），
    # 位移估计带**固定偏差** +0.5 px/帧（模拟旧 LK 口径的系统偏差）。
    # 旧实现把"滤波输出"当基准、又把推算值喂回滤波器 → 正反馈 →
    # 位置一路爬升（用户说的"持续走高"）。
    ext = _make_extractor('lk')
    ext.waterline_detector.process_box = lambda *a, **k: (None, None, None)
    ext._estimate_flow_shift = lambda *a, **k: 0.5
    ext._apply_kalman_filter(7, 100.0, confidence=0.9, distance=100.0)
    vals = []
    img = np.zeros((240, 320, 3), np.uint8)
    for _ in range(60):
        r = ext.extract_refined_edges(img, (40, 60, 280, 150), prev_image=img,
                                      ship_id=7, distance=100.0)
        vals.append(r['water_edge'][0])
    drift = vals[-1] - vals[0]
    check('需求2：判据失败 + 位移有偏时，输出**不再持续爬升**（漂移 ≤ 1 px）',
          abs(drift) <= 1.0,
          f'60 帧漂移 {drift:+.1f} px（首 {vals[0]} / 末 {vals[-1]}）')

    # ---- 2.5 旧口径复现：同样的场景下旧实现确实会爬升 ---------------
    #
    # 这一条是为了证明 2.4 不是"断言写松了"：
    # 复现**第二十九轮之前**的那条路径 ——
    # ① 基准取"上一次输出"（滤波输出）；
    # ② 推算值 = 基准 + 光流位移；
    # ③ 推算值重新**喂回卡尔曼**当测量（正反馈）；
    # ④ 推算期间不推进卡尔曼位置。
    # 同样的输入就会复现出 +29 px 的爬升。
    ext_old = _make_extractor('lk')
    ext_old.waterline_detector.process_box = lambda *a, **k: (None, None, None)
    ext_old._estimate_flow_shift = lambda *a, **k: 0.5

    def _old_base(sid):
        v = ext_old.ship_histories.get(sid)
        return None if v is None else float(v)

    def _old_record(sid, value):
        # 旧实现：推算值 = 基准 + 光流位移，并回灌卡尔曼
        base = ext_old.ship_histories.get(sid)
        derived = (float(base) + 0.5) if base is not None else float(value)
        return ext_old._apply_kalman_filter(sid, derived, confidence=0.4,
                                            distance=100.0)

    ext_old._dead_reckoning_base = _old_base
    ext_old._record_derived = _old_record
    ext_old._advance_kalman_position = lambda *a, **k: None
    ext_old._apply_kalman_filter(7, 100.0, confidence=0.9, distance=100.0)
    old_vals = []
    for _ in range(60):
        r = ext_old.extract_refined_edges(img, (40, 60, 280, 150),
                                          prev_image=img, ship_id=7,
                                          distance=100.0)
        old_vals.append(r['water_edge'][0])
    old_drift = old_vals[-1] - old_vals[0]
    check('需求2：旧口径（基准=滤波输出、推算值回灌）在同一场景下确实爬升'
          '（说明上一条断言有效）',
          old_drift > 10.0,
          f'旧口径 60 帧漂移 {old_drift:+.1f} px（新口径 {drift:+.1f} px）')

    # ---- 2.6 推算值不进实测历史 / 不进卡尔曼 ------------------------
    ext2 = _make_extractor('lk')
    ext2.waterline_detector.process_box = lambda *a, **k: (None, None, None)
    ext2._estimate_flow_shift = lambda *a, **k: 0.5
    ext2._apply_kalman_filter(8, 100.0, confidence=0.9, distance=100.0)
    for _ in range(10):
        ext2.extract_refined_edges(img, (40, 60, 280, 150), prev_image=img,
                                   ship_id=8, distance=100.0)
    measured = list(ext2.value_histories.get(8, []))
    derived = list(ext2.derived_histories.get(8, []))
    check('需求2：判据失败时推算值**不写进实测历史**',
          measured == [100.0], f'实测历史 {measured}')
    check('需求2：推算值单独存在推算历史里（可诊断）',
          len(derived) == 10, f'推算历史 {len(derived)} 条')

    src_apply = inspect.getsource(ShipEdgeExtractor._apply_kalman_filter)
    src_extract = inspect.getsource(ShipEdgeExtractor.extract_refined_edges)
    check('需求2：滤波器只接受真实测量（接口里没有 derived 入口）',
          'derived' not in inspect.signature(
              ShipEdgeExtractor._apply_kalman_filter).parameters, '')
    check('需求2：判据失败的分支调用 _record_derived 而不是 _apply_kalman_filter',
          '_record_derived(' in src_extract
          and src_extract.count('_apply_kalman_filter(') == 1, '')

    # ---- 2.7 推算基准只由实测驱动 ------------------------------------
    ext3 = _make_extractor('lk')
    ext3._apply_kalman_filter(3, 120.0, confidence=0.9, distance=100.0)
    base = ext3._dead_reckoning_base(3)
    check('需求2：推算基准取卡尔曼位置（只由实测驱动）',
          base is not None and abs(base - 120.0) <= 2.0, f'基准 {base}')
    check('需求2：没有实测记录时推算基准为 None',
          ext3._dead_reckoning_base(999) is None, '')

    # ---- 2.8 σ̂ 对测量噪声的影响封顶（不再"先走低、然后回来"）--------
    #
    # 旧口径：``R = 基准R · (σ̂ / σ_ref)`` **没有上限** ——
    # 抖动一段之后 σ̂ 涨到 9 → R 涨到基准的 3 倍 → 卡尔曼"不信"测量 →
    # 输出**落在真实值后面**（曲线看着"走低了一段"）；
    # 等抖动结束 σ̂ 塌回 → R 缩回 → 输出又**追上来**（"然后回来"）。
    # 本轮给 σ̂ 的影响封顶（``kalman_sigma_gain_cap``）。
    from Core.waterline.optical_flow import ShipEdgeExtractor as _Ext
    check('需求2：σ̂ 的影响有上限（kalman_sigma_gain_cap 存在且 ≤ 3）',
          0 < _Ext(use_optical_flow=False).kalman_sigma_gain_cap <= 3.0,
          f'上限 {_Ext(use_optical_flow=False).kalman_sigma_gain_cap}')

    def _capture_meas_var(ext, sid, cap, sigma=8.0, frames=24):
        """喂一段带噪测量，返回卡尔曼实际收到的 meas_var 序列"""
        ext.kalman_sigma_gain_cap = cap
        rng = np.random.RandomState(5)
        ext._apply_kalman_filter(sid, 100.0, confidence=0.8, distance=100.0)
        captured = []
        kf = ext.kalman_filters[sid]
        orig_update = kf.update

        def _spy(z, meas_var=None, **kw):
            captured.append(meas_var)
            return orig_update(z, meas_var=meas_var, **kw)

        kf.update = _spy
        try:
            for _ in range(frames):
                z = 100.0 + rng.normal(0.0, sigma)
                ext._apply_kalman_filter(sid, z, confidence=0.8,
                                         distance=100.0)
        finally:
            kf.update = orig_update
        return captured

    ext4 = _make_extractor('fb')
    mv_new = _capture_meas_var(ext4, 11, 2.0)
    # 基准 R = kalman_meas_var / 置信度（置信度 0.8），σ̂ 的影响封顶在 2 倍
    base_mv = 9.0 / 0.8
    check('需求2：σ̂ 撑大测量噪声时**被封顶**（≤ 基准 × 上限）',
          max(mv_new) <= base_mv * 2.05 + 1e-6,
          f'最大 meas_var {max(mv_new):.1f}（基准 {base_mv:.2f} × 2）')

    ext5 = _make_extractor('fb')
    mv_old = _capture_meas_var(ext5, 12, 1e9)     # 旧口径：σ̂ 无上限
    check('需求2：旧口径（σ̂ 无上限）确实会把测量噪声撑大'
          '（说明上一条断言有效）',
          max(mv_old) > base_mv * 2.05,
          f'旧口径最大 meas_var {max(mv_old):.1f} / 新口径 {max(mv_new):.1f}')

    # ---- 2.9 判据"失败一段 → 又成功"时不能出现"先走低、然后回来" ----
    #
    # 这正是用户看到的形状：
    # 判据失效的那一段，输出被航位推算值接管，
    # 而基准若恒等于"最后一次实测"，输出就会**冻住不动** ——
    # 船体明明随波在动，曲线却停在那里 → 高度曲线**先凹下去一段**；
    # 判据恢复后滤波器落后一大截 → 输出**再跳回来**。
    #
    # 修法：判据失效期间把帧间位移**累加**进卡尔曼的位置
    # （只推进位置、不动速度状态、不产生新息），
    # 于是推算链逐帧推进，判据恢复时滤波器已经跟上了 → 没有台阶。
    def _run_gap(ext, sid, advance=True):
        state = {'t': 0}

        def _process_box(*a, **k):
            t = state['t']
            state['t'] += 1
            if 10 <= t < 20:          # 中间 10 帧判据失效
                return None, None, None
            real = 100.0 + 0.5 * t
            return (None, real, 0.0, 0.0), real, {'camera_vy': 0.5,
                                                   'confidence': 0.8}

        ext.waterline_detector.process_box = _process_box
        ext._estimate_flow_shift = lambda *a, **k: 0.5
        if not advance:
            # 旧口径：推算期间**不推进**滤波器位置（基准恒为最后一次实测）
            ext._advance_kalman_position = lambda *a, **k: None
        img = np.zeros((240, 320, 3), np.uint8)
        outs = []
        for _ in range(30):
            r = ext.extract_refined_edges(img, (40, 60, 280, 150),
                                          prev_image=img, ship_id=sid,
                                          distance=100.0)
            outs.append(r['water_edge'][0])
        return outs

    ext6 = _make_extractor('fb')
    new_outs = _run_gap(ext6, 20)
    truth = [100.0 + 0.5 * t for t in range(30)]
    gap_dev = max(abs(o - t) for o, t in zip(new_outs[10:20], truth[10:20]))
    check('需求2：判据失效的那一段输出**不凹下去**（不偏离真实值 > 2 px）',
          gap_dev <= 2.0, f'失效段最大偏离 {gap_dev:.2f} px')
    step = abs(new_outs[20] - new_outs[19])
    check('需求2：判据恢复时输出**不跳回来**（单帧步进 ≤ 2 px）',
          step <= 2.0, f'恢复瞬间步进 {step:.2f} px')
    gap_steps = [abs(new_outs[i + 1] - new_outs[i]) for i in range(10, 19)]
    gap_advance = new_outs[19] - new_outs[10]
    check('需求2：判据失效期间输出**跟着船体逐帧走**（不平冻结）',
          gap_advance >= 3.0,
          f'失效段累计推进 {gap_advance:.1f} px'
          f'（实测速度 0.5 px/帧 × 9 帧 ≈ 4.5 px）')
    check('需求2：判据失效期间输出**没有台阶**（单帧步进 ≤ 2 px）',
          max(gap_steps) <= 2.0,
          f'失效段逐帧步进最大 {max(gap_steps):.1f} px')

    ext7 = _make_extractor('fb')
    old_outs = _run_gap(ext7, 21, advance=False)
    old_dev = max(abs(o - t) for o, t in zip(old_outs[10:20], truth[10:20]))
    old_step = abs(old_outs[20] - old_outs[19])
    check('需求2：旧口径（推算期间不推进位置）凹得更深、跳得更狠'
          '（说明上面两条断言有效）',
          old_dev > gap_dev + 1.0 and old_step > step + 1.0,
          f'旧口径 偏离 {old_dev:.2f} px / 步进 {old_step:.2f} px；'
          f'新口径 偏离 {gap_dev:.2f} px / 步进 {step:.2f} px')

    # ---- 2.10 推算值抖动被中位数压住 ---------------------------------
    ext6 = _make_extractor('fb')
    ext6.waterline_detector.process_box = lambda *a, **k: (None, None, None)
    ext6._estimate_flow_shift = lambda *a, **k: 0.0
    ext6._apply_kalman_filter(13, 100.0, confidence=0.9, distance=100.0)
    for _ in range(4):
        ext6.extract_refined_edges(img, (40, 60, 280, 150), prev_image=img,
                                   ship_id=13, distance=100.0)
    # 单帧尖刺：位移估计突然跳 +12 px
    ext6._estimate_flow_shift = lambda *a, **k: 12.0
    spike = ext6.extract_refined_edges(img, (40, 60, 280, 150),
                                       prev_image=img, ship_id=13,
                                       distance=100.0)['water_edge'][0]
    ext6._estimate_flow_shift = lambda *a, **k: 0.0
    after = ext6.extract_refined_edges(img, (40, 60, 280, 150),
                                       prev_image=img, ship_id=13,
                                       distance=100.0)['water_edge'][0]
    check('需求2：推算值的单帧尖刺被"最近 3 个取中位数"压住',
          abs(spike - 100.0) <= 6.0,
          f'尖刺帧输出 {spike}（基准 100）')
    check('需求2：尖刺过后输出立刻回到基准',
          abs(after - 100.0) <= 1.0, f'尖刺后输出 {after}')


# ===========================================================================
# 需求 3：屏幕自适应
# ===========================================================================
section('需求3：不同屏幕下组件不错乱、不换行、不显示不全，大屏自动放大')


def _make_window():
    """建一个真实的主窗口（离屏）"""
    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector
    from UI.main_window import create_main_window
    qapp = app()
    detector = ShipDetector(model_path=find_model_file('best.pt'))
    qapp, win = create_main_window(detector)
    win.show()
    qapp.processEvents()
    return win


def _destroy_window(win):
    try:
        win.close()
        win.deleteLater()
        app().processEvents()
    except Exception:
        pass


def _req3():
    """
    需求3（第二十九轮）→ **第三十一轮需求1 取代**

    第二十九轮的做法是"按屏幕大小推导几何缩放系数"（2560×1440 → 1.33、
    3840×2160 → 1.50）。用户反馈"屏幕自动缩放没有处理好，这是个大问题
    （使用主流软件的处理方式）"。

    第三十一轮改用主流软件的处理方式：
    **不按屏幕大小整体放大界面**，而是
    ① 窗口铺满屏幕可用区域；
    ② 画面区吸收多余空间、操作面板宽度稳定（布局自适应）；
    ③ 字号与间距固定（物理 DPI 交给 Qt）；
    ④ 用户滑块是**唯一**的整体缩放入口（浏览器式缩放）。

    因此本节的断言按新口径重写，"取代关系"在文档里同步登记。
    """
    from UI.style import (AUTO_SCALE_MAX, AUTO_SCALE_MIN, compute_auto_scale,
                          get_auto_scale, get_effective_scale, get_ui_scale,
                          scale_px, set_auto_scale, set_ui_scale)

    # ---- 3.1 缩放系数推导：不再按屏幕大小放大 -----------------------
    check('需求3：1920×1080（设计基准）→ 自动缩放 1.0',
          abs(compute_auto_scale(1920, 1080) - 1.0) < 1e-6,
          f'{compute_auto_scale(1920, 1080):.3f}')
    check('需求3：2560×1440 → **不再**自动放大（主流做法，恒为 1.0）',
          abs(compute_auto_scale(2560, 1440) - 1.0) < 1e-6,
          f'{compute_auto_scale(2560, 1440):.3f}')
    check('需求3：3840×2160 → **不再**自动放大（恒为 1.0）',
          abs(compute_auto_scale(3840, 2160) - 1.0) < 1e-6,
          f'{compute_auto_scale(3840, 2160):.3f}')
    check('需求3：小屏（1366×768）同样不缩小（恒为 1.0）',
          abs(compute_auto_scale(1366, 768) - AUTO_SCALE_MIN) < 1e-6,
          f'{compute_auto_scale(1366, 768):.3f}')
    check('需求3：非法输入退回 1.0',
          abs(compute_auto_scale(0, 0) - 1.0) < 1e-6
          and abs(compute_auto_scale(-1, 100) - 1.0) < 1e-6, '')

    old_auto = get_auto_scale()
    try:
        set_auto_scale(99.0)
        check('需求3：自动缩放被钳制到上限（上限 = 1.0，不再自动放大）',
              abs(get_auto_scale() - AUTO_SCALE_MAX) < 1e-6
              and abs(AUTO_SCALE_MAX - 1.0) < 1e-6,
              f'{get_auto_scale()}')
        set_auto_scale(0.2)
        check('需求3：自动缩放**恒为 1.0**（既不放大也不缩小）',
              abs(get_auto_scale() - AUTO_SCALE_MIN) < 1e-6
              and abs(AUTO_SCALE_MIN - 1.0) < 1e-6,
              f'{get_auto_scale()}')
        set_auto_scale(1.25)
        set_ui_scale(1.0)
        check('需求3：实际缩放 = 自动缩放 × 用户缩放（自动缩放已是 1.0）',
              abs(get_effective_scale() - 1.0) < 1e-6,
              f'{get_effective_scale()}')
        set_ui_scale(1.2)
        check('需求3：用户滑块仍是**唯一**的整体缩放入口',
              abs(get_effective_scale() - 1.2) < 1e-6,
              f'{get_effective_scale()}')
        set_ui_scale(1.5)
        check('需求3：scale_px 走的是**实际缩放**（用户滑块生效）',
              scale_px(100) == 150, f'scale_px(100)={scale_px(100)}')
        set_ui_scale(1.0)
    finally:
        set_auto_scale(old_auto)
        set_ui_scale(1.0)

    # ---- 3.2 主窗口：屏幕变化 → 只重新摆位，**不重建界面** ----------
    from UI.main_window import SCREEN_CHANGE_EVENT_TYPES
    check('需求3：主窗口监听"窗口换屏"事件（PyQt5 没有枚举名，按编号判断）',
          216 in SCREEN_CHANGE_EVENT_TYPES, str(SCREEN_CHANGE_EVENT_TYPES))

    win = _make_window()
    try:
        qapp = app()
        # 离屏环境的"屏幕"通常很小，这里用**虚拟屏幕**把大屏场景
        # 复现出来（否则测的只是离屏平台那个 800×600 的小屏）。
        real_size = win._screen_available_size

        def _use_virtual_screen(w, h):
            win._screen_available_size = lambda: (w, h)

        _use_virtual_screen(1920, 1080)
        win._on_screen_changed()
        qapp.processEvents()
        base_min = win.right_panel.minimumWidth()
        check('需求3：1920×1080 下自动缩放为 1.0（界面不放大）',
              abs(get_auto_scale() - 1.0) < 1e-6, f'{get_auto_scale()}')
        check('需求3：1920×1080 下右面板下限是基准值',
              base_min == 640, f'{base_min} px')

        # 模拟"窗口被拖到大屏"：界面**不重建**、尺寸**不放大**
        _use_virtual_screen(3840, 2160)
        win._on_screen_changed()
        qapp.processEvents()
        big_min = win.right_panel.minimumWidth()
        check('需求3：屏幕变大后自动缩放**仍是 1.0**（不整体放大界面）',
              abs(get_auto_scale() - 1.0) < 1e-6, f'{get_auto_scale()}')
        check('需求3：屏幕变大后右面板下限**不变**（字号、布局固定）',
              big_min == base_min,
              f'{base_min} → {big_min} px')
        check('需求3：换屏后界面仍然可用（选项卡数量不变）',
              win.tab_widget.count() == 8, f'{win.tab_widget.count()} 页')

        # 表格列宽**不**随屏幕大小变（跟着变的是"窗口内的可用空间"）
        col2 = win.db_table.columnWidth(2)
        check('需求3：表格列宽**不随屏幕大小**变化（固定逻辑像素）',
              col2 < 220 * 1.4, f'时间列宽 {col2} px')

        # 表格列宽之和不得小于表格本身的宽度（否则列被挤扁、文字显示不全）
        #
        # 最后一列是 Stretch 列，它会吸收窗口宽度的余量，
        # 因此"列宽之和"允许比表宽少几个像素（余量被 Stretch 列吃掉）。
        total = sum(win.db_table.columnWidth(i)
                    for i in range(win.db_table.columnCount()))
        check('需求3：表格列宽不被挤扁（列宽之和 ≥ 表宽 − 4 px）',
              total >= win.db_table.width() - 4,
              f'列宽和 {total} / 表宽 {win.db_table.width()}')

        # 窗口不超出屏幕
        win._fit_window_to_screen()
        size = win._screen_available_size()
        check('需求3：窗口尺寸不超出屏幕可用区域',
              size is None or (win.width() <= size[0] + 1
                               and win.height() <= size[1] + 1),
              f'窗口 {win.width()}×{win.height()} / 屏幕 {size}')
        check('需求3：窗口**铺满**屏幕可用区域（大屏上不再缩在左上角）',
              size is None or (win.width() >= size[0] - 60
                               and win.height() >= size[1] - 60),
              f'窗口 {win.width()}×{win.height()} / 屏幕 {size}')

        # ---- 3.3 屏幕扫描：三种屏幕下都没有控件被裁 -----------------
        from PyQt5.QtWidgets import (QCheckBox, QComboBox, QGroupBox,
                                     QLabel, QPushButton, QRadioButton)
        watch = (QLabel, QPushButton, QCheckBox, QGroupBox, QRadioButton,
                 QComboBox)
        for screen in ((1920, 1080), (2560, 1440), (3840, 2160)):
            auto = compute_auto_scale(screen[0], screen[1])
            _use_virtual_screen(*screen)
            win._on_screen_changed()
            qapp.processEvents()
            win.resize(int(screen[0] * 0.92), int(screen[1] * 0.86))
            for _ in range(6):
                qapp.processEvents()
            clipped = []
            for w in win.findChildren(object):
                if not isinstance(w, watch) or not w.isVisible():
                    continue
                text = (w.text() if hasattr(w, 'text') else '') or ''
                if not text.strip():
                    continue
                if isinstance(w, QLabel) and w.wordWrap():
                    need_h = w.heightForWidth(max(1, w.width()))
                    if w.height() + 1 < need_h:
                        clipped.append(('换行裁切', text[:20]))
                    continue
                if w.width() + 1 < w.sizeHint().width():
                    clipped.append(('控件截断', text[:20]))
            check(f'需求3：{screen[0]}×{screen[1]}（自动缩放 {auto:.2f}）下'
                  f'没有控件被裁 / 换行裁切',
                  not clipped, f'{len(clipped)} 处：{clipped[:3]}')

            # 两侧面板随窗口自适应拉伸：画面区在大屏上真的变大，
            # 而不是把整块界面等比放大（那才是"没处理好"的根因）。
            left_w = (win.left_panel.width()
                      if getattr(win, 'left_panel', None) is not None else 0)
            check(f'需求3：{screen[0]}×{screen[1]} 下画面区随窗口变大'
                  f'（布局自适应，不是整体放大）',
                  left_w > 0 and win.right_panel.width() > 0
                  and win.right_panel.width() >= win.width() * 0.4,
                  f'右面板 {win.right_panel.width()} / '
                  f'左画面 {left_w} / 窗口 {win.width()}')
    finally:
        try:
            win._screen_available_size = real_size
        except Exception:
            pass
        set_auto_scale(1.0)
        set_ui_scale(1.0)
        _destroy_window(win)

    # ---- 3.4 启动画面（ProgressWindow）跟随缩放，且不被浮点字号搞崩 ---
    #
    # 回归背景：第二十九轮把缩放系数改成 float（自动缩放 × 用户缩放），
    # 而启动画面里写的是 ``QFont(family, 24 * _s)`` ——
    # QFont 的 pointSize 重载只接受 **int**，传 float 会直接抛
    # ``TypeError: argument 2 has unexpected type 'float'``，
    # 程序在启动第一步（ProgressWindow）就崩掉。
    # 这里用 setPointSizeF 修掉，并把"三档缩放下都能建出来"钉成断言。
    #
    # 第三十一轮：自动缩放层取消，这三档改成**用户滑块**的三档
    # （100% / 125% / 150%），语义变成"用户显式缩放"。
    from UI.progress_window import ProgressWindow
    qapp = app()
    try:
        for user in (1.0, 1.25, 1.5):
            set_auto_scale(1.0)
            set_ui_scale(user)
            try:
                pw = ProgressWindow()
            except Exception as exc:                      # pragma: no cover
                check(f'需求3：启动画面在用户缩放 {user:.3f} 下能正常创建',
                      False, f'{type(exc).__name__}: {exc}')
                continue
            try:
                # 字号走 QSS（全局 `QWidget { font-size }` 会盖掉 setFont），
                # 所以这里读的是**最终解析出来的**像素字号
                brand_px = pw.brand_label.font().pixelSize()
                title_px = pw.title_label.font().pixelSize()
                status_px = pw.status_label.font().pixelSize()
                check(f'需求3：启动画面在用户缩放 {user:.3f} 下能正常创建',
                      True, f'品牌 {brand_px}px')
                check(f'需求3：启动画面字号按用户缩放放大（{user:.3f}）',
                      brand_px == scale_px(32)
                      and title_px == scale_px(15)
                      and status_px == scale_px(13),
                      f'品牌 {brand_px} / 副标 {title_px} / '
                      f'状态 {status_px} px')
                check(f'需求3：启动画面窗口尺寸按用户缩放放大（{user:.3f}）',
                      pw.width() == scale_px(640)
                      and pw.height() == scale_px(320),
                      f'{pw.width()}×{pw.height()} px')
            finally:
                pw.close()
                pw.deleteLater()
                qapp.processEvents()
    finally:
        set_auto_scale(1.0)
        set_ui_scale(1.0)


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
