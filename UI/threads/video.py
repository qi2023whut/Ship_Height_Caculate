# UI/threads/video.py
"""
视频处理线程

把视频解码、OCR 异步识别、异步检测、播放节奏控制放在独立线程，
避免阻塞 UI。
"""
import cv2
import numpy as np
import threading
import time
from PyQt5.QtCore import QThread, pyqtSignal

from Core.utils.timeparse import parse_timestamp_ms


class VideoProcessThread(QThread):
    """视频处理线程（避免UI卡顿）"""
    # frame_signal: frame, params, ships, debug_info, is_detect_frame
    frame_signal = pyqtSignal(np.ndarray, dict, list, dict, bool)
    detect_signal = pyqtSignal(int, int, bool)  # frame_idx, total_frames, is_detect_frame
    params_signal = pyqtSignal(dict)
    ships_signal = pyqtSignal(list)
    error_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int, int)  # current, total
    ocr_params_only_signal = pyqtSignal(dict)  # 专门通知 UI 识别到了新时间
    async_results_signal = pyqtSignal(list, dict, dict, int, list)  # ships_info, params, debug_info, frame_idx, roi_results
    finished_signal = pyqtSignal()  # 视频自然播放完毕（不是被用户停止）

    def __init__(self, video_path, detector, enable_features, manual_params=None,
                 detect_hz=1, ais_reader=None, target_mmsi=None):
        super().__init__()
        self.video_path = video_path
        self.detector = detector
        self.enable_features = enable_features
        self.manual_params = manual_params or {}
        self.detect_hz = detect_hz  # 每秒检测次数（Hz）
        self.ais_reader = ais_reader
        self.target_mmsi = target_mmsi
        self._base_timestamp_ms = None  # 视频时间锚点 (ms)
        self.is_running = True
        self.pause = False
        self.frame_count = 0
        self.total_frames = 0
        self.target_frame = 0
        self._should_seek = False
        self.fps = 30  # 默认30fps
        self._ocr_worker = self._detect_worker = None
        self._stop_ocr_threads = False  # 控制后台OCR线程的停止信号
        #: 视频是否**自然播放完毕**（播到片尾）。播完不再自动重播。
        self.playback_finished = False
        #: 最后一帧显示画面（播完时保留画面，不刷成黑屏）
        self._last_display_frame = None
        # ── 播完后的"可拖动"状态（第二十七轮）────────────────────
        # 播完之后线程**不退出**，停在"片尾待命"状态：用户把进度条拖回中间 →
        # :meth:`seek_to_frame` 唤醒线程 → 跳到那一帧继续播（以前播完就 break
        # 出循环、按钮全被禁用，"往回拖进度条看看"根本做不到）。
        self._finished_event = threading.Event()
        #: 播完信号是否已经发过（防止重复发）
        self._finished_notified = False

        # ── 检测节流（按**视频时间**，墙钟只作兜底）──
        # 以前是"每 N 帧检测一次"，N = fps / detect_hz：视频卡顿时帧率掉，
        # 实际检测频率反而变高，检测与播放抢 CPU，画面越播越卡。
        # 第三十轮修正：墙钟基准算的是**真实世界**的每秒，而逐帧渲染 +
        # 图像增强把播放拖到 0.3~0.5 倍速，于是 1 Hz 照样产出 70+ 条样本。
        # 用户设的是"**每秒检测几次**"，就按**视频时间**算：
        # 每 1 s **视频内容**检测一次 → 60 s 视频 ≈ 60 条样本（墙钟只作兜底）。
        self._detect_min_interval_sec = 1.0 / max(float(detect_hz), 0.1)
        self._last_detect_done_at = 0.0   # 上一次检测**结束**的时刻（墙钟，兜底用）
        self._last_detect_video_sec = -1.0  # 上一次检测触发时的**视频时间**（秒）
        self._force_detect = False        # 改了检测框等情况要立刻重检

        # ── 异步 OCR 缓存与状态 ────────────────────────────
        self._cached_ocr_params = {}     # 最近一次成功的 OCR 参数
        self._param_miss_counts = {}     # 参数连续丢失计数器
        self._ocr_running = False        # 标志 OCR 是否正在工作
        self._last_ocr_sec = -999.0      # 上次 OCR 时间，设为 -999 强制首帧执行
        # 异步 OCR 的最小间隔（秒）= **检测间隔**：视频 1 Hz → 每秒识别一次。
        self._ocr_interval_sec = 1.0 / max(float(detect_hz), 0.1)

        # 保存最后一帧的检测结果，用于非检测帧显示
        self._last_ships_info = []
        self._last_params = {}

        # ── 手动框选的 ROI（需求 18）──
        # 坐标是**视频原始帧**坐标（界面那边已经换算过了）
        self._manual_rois = []
        self._erase_regions = []
        self._last_roi_results = []
        #: 视频原始帧尺寸（界面换算 ROI 坐标时要用）
        self.frame_size = (0, 0)

        # ── 异步检测状态 ──
        self._detect_running = False
        self._last_size_info = None

        # ── 视频专用增强器（独立状态，防止与检测线程互相干扰导致闪烁） ──
        from Core.enhancement.image_enhancement import ImageEnhancer
        self.video_enhancer = ImageEnhancer()
        self._current_raw_frame = None  # 当前原始帧，用于暂停时刷新增强效果
        self._should_refresh = False    # 暂停时刷新的标志位

    # ------------------------------------------------------------------
    def run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.error_signal.emit("无法打开视频文件")
                return

            # 获取视频总帧数
            self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = cap.get(cv2.CAP_PROP_FPS)
            if self.fps <= 0:
                self.fps = 30  # 默认30fps

            # 原始帧尺寸（界面换算手动 ROI 坐标时要用）
            self.frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

            # 检测频率按**墙钟**控制（见 __init__ 里的节流说明）：
            # 每秒最多检测 detect_hz 次，与视频帧率无关。

            print(f"视频信息: {self.total_frames} 帧, {self.fps} fps, "
                  f"检测频率 {self.detect_hz}Hz (每 {self._detect_min_interval_sec:.3f}s 一次)")

            frame_idx = 0
            # ── 播放计时器 ──
            start_real_time = time.time()
            start_frame_idx = 0

            while self.is_running and cap.isOpened():
                # 首先检查是否应该停止（在检查pause之前）
                if not self.is_running:
                    break

                # 处理跳转请求
                # （拖到最开头要能回到第 0 帧，所以这里不能拿帧号当"有没有跳转"的判据）
                seeked = False
                if self._should_seek:
                    # 跳转前等待旧任务结束，避免旧时间点的参数覆盖新帧。
                    for worker in (self._ocr_worker, self._detect_worker):
                        if worker and worker.is_alive():
                            worker.join()
                    if not self.is_running:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, self.target_frame)
                    frame_idx = self.target_frame

                    # 重置播放计时器，防止快进后产生巨大的 expected_real 导致长时间休眠
                    start_real_time = time.time()
                    start_frame_idx = frame_idx

                    # 当用户拖动进度条（不管前移后移），强制重置 OCR 时间戳
                    # 解决"视频后退时，当前时间 < 上次识别时间"导致 OCR 死锁的问题
                    self._last_ocr_sec = -999.0
                    self._param_miss_counts = {}
                    self._cached_ocr_params = {}
                    self._last_ships_info = []
                    self._last_params = {}
                    self._last_roi_results = []
                    self._force_detect = True

                    # 视频时间被跳过了，节流基准必须重置，否则"往回拖"之后
                    # `current_sec - _last_detect_video_sec` 会变成负数 —— 之后一段视频都不再触发检测。
                    self._last_detect_video_sec = -1.0

                    self._should_seek = False
                    self.target_frame = 0
                    seeked = True

                # 检查暂停状态（同时检查is_running，确保暂停时也能响应停止请求）
                if self.pause:
                    if not self.is_running:
                        break

                    if seeked:
                        # **暂停状态下跳转**：读出目标帧并渲染一次，但**保持暂停**。
                        # 以前这里直接 continue 把跳转"吃掉"了，"暂停 + 拖进度条"
                        # 看起来像是没反应。
                        ret, frame = cap.read()
                        if not ret:
                            # 跳到了末尾之后：保持暂停，画面不动
                            QThread.msleep(50)
                            start_real_time = time.time()
                            start_frame_idx = frame_idx
                            continue
                        # 帧号与播放路径保持一致（cap.read() 取的是第 target 帧）
                        frame_idx += 1
                        self.frame_count = frame_idx
                        self._current_raw_frame = frame
                        goto_render = True
                    # 暂停期间如果点击了增强功能，则允许重新渲染当前帧
                    elif self._should_refresh and self._current_raw_frame is not None:
                        self._should_refresh = False
                        # 跳出暂停等待，去执行下方的"渲染与增强"逻辑
                        frame = self._current_raw_frame.copy()
                        goto_render = True
                    else:
                        QThread.msleep(50)
                        # 暂停期间不断重置计时器，确保取消暂停后 elapsed_real 重新从 0 开始
                        start_real_time = time.time()
                        start_frame_idx = frame_idx
                        continue
                else:
                    goto_render = False

                if not self.is_running:
                    break

                if not goto_render:
                    ret, frame = cap.read()
                    if not ret:
                        # 视频播放完毕 —— **不再自动从头重播**（以前循环播放，
                        # 检测把同一段画面重算一遍，超高事件记录里出现成片重复记录）。
                        # 第二十七轮：播完后**线程不退出**，停在"片尾待命"，
                        # 用户把进度条拖回中间，线程就跳过去继续播。
                        self.playback_finished = True
                        self._notify_playback_finished()
                        # 等到"用户拖了进度条"或"用户按了停止"再醒
                        self._finished_event.clear()
                        if not self.is_running:
                            break
                        self._finished_event.wait()
                        self._finished_event.clear()
                        if not self.is_running:
                            break
                        # 被唤醒 = 用户拖了进度条 → 回到循环顶部处理跳转
                        self.playback_finished = False
                        self._finished_notified = False
                        continue

                    frame_idx += 1
                    self.frame_count = frame_idx
                    # 保存原始备份用于暂停刷新。这里**不复制**整帧：本循环后续只读不写，
                    # 直接持引用即可（1920x1080 一帧 6MB，少一次拷贝能降低内存抖动）。
                    self._current_raw_frame = frame

                # 每一帧都发送进度信号，确保进度条平滑更新
                self.progress_signal.emit(self.frame_count, self.total_frames)

                # ── 异步 OCR 调度：每秒提取一次画面文本 ──────────
                current_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                current_sec = current_msec / 1000.0
                if not self._ocr_running and (current_sec - self._last_ocr_sec >= self._ocr_interval_sec):
                    self._last_ocr_sec = current_sec
                    # OCR 只读不改原帧，直接传引用，省掉一次整帧拷贝
                    self._trigger_async_ocr(frame, cap_pos_msec=current_msec)

                # ── 检测节流：基准是**视频时间** ──────────────────
                # 每隔 `1/detect_hz` 秒**视频内容**才检测一次（视频时间取自
                # CAP_PROP_POS_MSEC）；该值不可用时退回墙钟节流，保证"绝不每帧都检测"。
                _interval = self._detect_min_interval_sec
                if current_msec > 0:
                    if self._last_detect_video_sec < 0:
                        should_detect = True          # 首帧总是检测
                    else:
                        should_detect = (current_sec - self._last_detect_video_sec
                                         >= _interval)
                else:
                    should_detect = (time.time() - self._last_detect_done_at
                                     >= _interval)

                if (should_detect or self._force_detect) and not self._detect_running:
                    self._force_detect = False
                    # 触发时记下视频时间：节流基准是"上一次**触发**时刻"，不是"检测结束时刻"。
                    if current_msec > 0:
                        self._last_detect_video_sec = current_sec
                    self._trigger_async_detect(frame.copy(), frame_idx, current_msec)

                # 对所有帧（无论是发送给检测还是仅仅显示），使用当前 frame 和 _last_ships_info 渲染
                # 以保证平滑播放和实时追踪框
                updated_params = self._last_params.copy()
                for k, v in self._cached_ocr_params.copy().items():
                    if k != 'laser_distance' or 'used_distance' not in updated_params:
                        updated_params[k] = v

                # ── 性能优化：缩放适配（集成超分辨率设置） ──
                h_orig, w_orig = frame.shape[:2]
                target_w = 1024

                # 获取超分方法，如果开启了超分，则在缩放时使用用户指定的算法（如 Lanczos）
                interp = cv2.INTER_AREA
                sr_boost_sharpen = 0.0
                if self.detector.use_super_resolution:
                    methods = self.enable_features.get('sr_methods') or ['bicubic']
                    method_str = methods[-1]
                    if 'lanczos' in method_str:
                        interp = cv2.INTER_LANCZOS4
                    elif 'bicubic' in method_str:
                        interp = cv2.INTER_CUBIC
                    # 开启超分时，额外增加锐化强度，使视觉效果更"明显"
                    sr_boost_sharpen = 0.4

                if w_orig > target_w:
                    scale = target_w / w_orig
                    target_h = int(h_orig * scale)
                    display_frame = cv2.resize(frame, (target_w, target_h), interpolation=interp)
                else:
                    display_frame = frame.copy()

                # ── 让主视频流也能看到增强效果 ──
                if self.detector.use_image_enhancement or self.detector.use_super_resolution:
                    try:
                        from Core.enhancement.image_enhancement import build_enhancement_methods
                        # 与检测链路共用同一份映射，
                        # 否则会出现"检测用双边滤波、显示用高斯滤波"这类不一致
                        methods = build_enhancement_methods(
                            self.detector.enhancement_methods,
                            force_sharpen=self.detector.use_super_resolution,
                        )

                        if methods:
                            res = self.video_enhancer.enhance(
                                display_frame,
                                methods,
                                parameters={
                                    'dehaze_fast': True,
                                    'dehaze_omega': 0.4,
                                    'clahe_clip_limit': 1.3,
                                    'sharpen_amount': 0.8 + sr_boost_sharpen,
                                    'sharpen_sigma': 0.6,
                                    'gaussian_kernel': 3,
                                    'auto_contrast_clip': 1.0,
                                }
                            )
                            if res and res.enhanced_img is not None:
                                display_frame = res.enhanced_img
                    except Exception:
                        pass

                if hasattr(self.detector, '_draw_results') and self._last_ships_info and self._last_size_info:
                    display_frame = self.detector._draw_results(
                        display_frame, self._last_ships_info, updated_params, self._last_size_info)

                # ── 手动 ROI：框内检测结果（与自动检测分开画）──
                # **范围本身不画在画面上**（用户只要一个范围），画面上只出现模型检出的船。
                try:
                    from Core.measurement.drawing import draw_roi_results
                    if self._last_roi_results:
                        display_frame = draw_roi_results(
                            display_frame, self._last_roi_results,
                            updated_params, self._last_size_info or {},
                            options=self.detector.draw_options)
                except Exception as exc:
                    print(f"[ROI] 绘制 ROI 结果失败: {exc}")

                # 不再使用 self._last_drawn_frame 作为备选方案：以前没搜到船时会回退
                # 到后台线程发来的 stale 增强帧，导致 1Hz 闪烁。

                # 发送非检测帧信号（如果正好刚刚 dispatched detect，也是作为非检测帧先显示生图）
                self._last_display_frame = display_frame
                self.frame_signal.emit(display_frame, updated_params, self._last_ships_info, {}, False)
                self.detect_signal.emit(frame_idx, self.total_frames, False)

                # ── 精确速度控制 ──
                # 计算从开始播放到现在，理论上应该播放到第几秒
                elapsed_real = time.time() - start_real_time
                # 理论耗时 (基于帧率)
                expected_real = (frame_idx - start_frame_idx) / self.fps if self.fps > 0 else 0

                # 如果我们跑快了，就睡一会儿；如果跑慢了，就不睡，全力追赶
                wait_time_ms = int((expected_real - elapsed_real) * 1000)
                if wait_time_ms > 0:
                    QThread.msleep(wait_time_ms)
                elif wait_time_ms < -100:
                    # 落后超过 100ms，全速追赶
                    pass

        except Exception as e:
            self.error_signal.emit(f"视频处理错误: {str(e)}")
            print(f"视频处理错误: {e}")
        finally:
            # 0. 线程退出时必须把"自己还在跑"的标志清掉 —— 第二十六轮修的 bug：
            # 自然播完后 ``is_running`` 一直是 True，"视频已经结束"看不出来。
            self.is_running = False
            self._stop_ocr_threads = True
            # 切换媒体前先回收推理线程，避免旧帧继续操作新会话的检测器。
            for worker in (self._ocr_worker, self._detect_worker):
                if worker and worker.is_alive():
                    worker.join()

            # 1. 在释放之前，先获取并保存宽和高
            w, h = 640, 480

            if cap is not None and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # 2. 现在可以安全地释放资源了。注意 ``cap`` 可能是 None，直接
            # cap.release() 会在 finally 里再抛 AttributeError，逃出 QThread.run()
            # 会让整个进程 abort。
            if cap is not None:
                cap.release()

            # 3. 使用刚才保存的 w 和 h 创建空帧
            empty_frame = np.zeros((h, w, 3), dtype=np.uint8)

            # 4. 发送信号。自然播完时**保留最后一帧**（黑屏是"用户按了停止"的语义）。
            if self.playback_finished and self._last_display_frame is not None:
                self.frame_signal.emit(self._last_display_frame, {}, [], {}, False)
                if not self._finished_notified:
                    self._finished_notified = True
                    self.finished_signal.emit()
            else:
                self.frame_signal.emit(empty_frame, {}, [], {}, False)

    # ------------------------------------------------------------------
    def _notify_playback_finished(self):
        """播完时通知界面：补发最后一帧 + 发一次"播完"信号

        第二十七轮：播完不再结束会话，线程停在"片尾待命"，
        界面据此把暂停/停止按钮恢复可用、允许拖动进度条。
        """
        if self._finished_notified:
            return
        self._finished_notified = True
        if self._last_display_frame is not None:
            self.frame_signal.emit(self._last_display_frame, {}, [], {}, False)
        self.finished_signal.emit()

    # ------------------------------------------------------------------
    def _trigger_async_ocr(self, frame_copy, cap_pos_msec=0):
        """异步执行 OCR 以提取最新的相机参数和时间，不阻塞视频播放"""
        import threading

        # 先在这里置位（而不是在 worker 线程里）：worker 启动有延迟，
        # 主循环会在这个窗口里再触发一次 OCR，导致同时跑好几个线程。
        self._ocr_running = True

        def worker():
            try:
                # 检查停止信号，不要启动已被中止的线程
                if self._stop_ocr_threads:
                    return

                print("[视频检测] 后台OCR已启动...")
                ocr_result = self.detector._param_recognizer.recognize_from_image(frame_copy)

                # 再次检查停止信号，防止向已关闭的UI发送信号
                if self._stop_ocr_threads:
                    return

                readings = dict(ocr_result.params) if ocr_result.success else {}
                # 失败和缺键也算漏读，避免一直使用最后一次激光读数。
                readings.setdefault('laser_distance', None)
                if readings:
                    # 增量更新缓存，带有过期机制
                    for k, v in readings.items():
                        if v is not None:
                            self._cached_ocr_params[k] = v
                            self._param_miss_counts[k] = 0
                        else:
                            # 如果该参数未能识别到，增加丢失计数
                            if k in self._cached_ocr_params and self._cached_ocr_params[k] is not None:
                                self._param_miss_counts[k] = self._param_miss_counts.get(k, 0) + 1
                                # 激光测距如果连续 3 次（约 3 秒）未识别到，判定为激光关闭，清空缓存
                                if k == 'laser_distance' and self._param_miss_counts[k] >= 3:
                                    self._cached_ocr_params[k] = None
                                    print("[视频检测] 激光测距长时间未识别，已清空缓存")

                    # ── 锚定视频起始时间 ──
                    ts = self._cached_ocr_params.get('timestamp') or self._cached_ocr_params.get('timestamp_str')
                    if ts and self._base_timestamp_ms is None:
                        ts_ms = parse_timestamp_ms(ts)
                        if ts_ms is not None:
                            # 绝对物理时间 = 第一帧识别结果 - 此时的偏移量
                            # （cap_pos_msec 是外层参数，闭包直接可见）
                            current_offset = cap_pos_msec
                            self._base_timestamp_ms = ts_ms - current_offset
                            print(f"[视频检测] 锚点时间已确定: {ts}, 基准毫秒: {self._base_timestamp_ms}")

                    # 兼容性适配
                    if 'fov_deg' in self._cached_ocr_params:
                        self._cached_ocr_params['fov_w_deg'] = self._cached_ocr_params['fov_deg']

                    # ── 将新参数即时同步给 UI，触发自动同步联动 ──
                    if not self._stop_ocr_threads:
                        self.ocr_params_only_signal.emit(dict(self._cached_ocr_params))
                    print(f"[视频检测] 后台OCR成功并发送信号，参数: {ts}")
            except Exception as e:
                print(f"[视频检测] 后台OCR运行报错: {e}")
            finally:
                self._ocr_running = False

        self._ocr_worker = threading.Thread(target=worker, daemon=True)
        self._ocr_worker.start()

    # ------------------------------------------------------------------
    def _trigger_async_detect(self, frame_copy, frame_idx, current_msec):
        """异步执行船舶检测（YOLO+图像增强），不阻塞主视频流播放"""
        import threading

        # "正在检测"标志必须在这里（**调用方线程**）置位：原来在 worker 线程里
        # 置，主循环下一帧就可能看到 False，于是同一个检测被并发触发两次，
        # 两次各写一条样本，样本数凭空翻倍。
        self._detect_running = True

        def worker():
            try:
                if not self.is_running:
                    return
                self._detect_running = True

                # 执行检测+计算
                img_draw, ships_info, params, debug_info = self._detect_with_debug(
                    frame_copy, current_msec=current_msec)

                if not self.is_running:
                    return

                # 保存结果
                self._last_ships_info = ships_info
                self._last_params = params
                if params and 'size_info' in params:
                    self._last_size_info = params['size_info']

                # 后台线程不再发送 frame_signal，避免其 stale frame 覆盖视频导致闪烁
                # 改为发送专门的数据信号，让 UI 更新数据但不切换画面
                self.async_results_signal.emit(ships_info, params, debug_info,
                                               frame_idx, self._last_roi_results)
                self.detect_signal.emit(frame_idx, self.total_frames, True)

            except Exception as e:
                if self.is_running:
                    self.error_signal.emit(f"第 {frame_idx} 帧检测失败：{e}")
                print(f"[异步检测] 报错: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self._detect_running = False
                # 计时点放在**检测结束**，保证两次检测的间隔按墙钟计算
                self._last_detect_done_at = time.time()

        self._detect_worker = threading.Thread(target=worker, daemon=True)
        self._detect_worker.start()

    # ------------------------------------------------------------------
    def _detect_with_debug(self, frame, current_msec=0):
        """执行检测并返回调试信息 (视频模式下利用缓存 OCR)"""
        # 1. 动态优先级：优先尝试动态 AIS 同步
        distance_m = None
        distance_source = None

        # 手填拍摄时间以首次应用时的帧为锚点，之后按视频时钟推进。
        manual_ts = self.manual_params.get('timestamp')
        if manual_ts != getattr(self, '_manual_timestamp', None):
            self._manual_timestamp = manual_ts
            ts_ms = parse_timestamp_ms(manual_ts) if manual_ts else None
            self._base_timestamp_ms = ts_ms - current_msec if ts_ms is not None else None

        # 如果已加载 AIS 读卡器、有目标 MMSI
        if self.ais_reader and self.target_mmsi:
            # 如果尚未锚定起始时间，但当前缓存中有 OCR 时间，则立即尝试锚定
            if self._base_timestamp_ms is None and self._cached_ocr_params.get('timestamp'):
                ts = self._cached_ocr_params['timestamp']
                ts_ms = parse_timestamp_ms(ts)
                if ts_ms is not None:
                    # 基准时间 = 当前识别到的绝对时间 - 当前视频已播放毫秒数
                    self._base_timestamp_ms = ts_ms - current_msec
                    print(f"[视频动态AIS] 探测到 OCR 时间，成功补全锚点: {ts}")

            # ── 执行动态查找 ──
            if self._base_timestamp_ms is not None:
                abs_time_ms = self._base_timestamp_ms + current_msec
                try:
                    d_val, _msg = self.ais_reader.get_interpolated_distance_at_time(
                        self.target_mmsi, abs_time_ms, max_time_diff_ms=300000
                    )
                    if d_val is not None:
                        distance_m = d_val
                        distance_source = 'ais'
                        print(f"[视频动态AIS] 时间:{abs_time_ms}, 结果:{distance_m:.1f}m")
                except Exception:
                    pass

        # 2. 如果 AIS 没查到，检查手动输入。没有手动输入时必须让 distance_m
        # 保持 None，底层的 detector 才会去读取刚更新的 OCR 缓存（_cached_ocr_params）。
        if distance_m is None:
            if self.manual_params and self.manual_params.get('laser_distance') is not None:
                distance_m = self.manual_params['laser_distance']
                distance_source = 'manual'

        # 应用用户选择的特性：这些开关**不回滚** —— 以前检测结束时把开关恢复成
        # "检测前的值"，用户在检测过程中改的开关会被覆盖，表现为"关掉的开关
        # 又自己开回来"。现在检测器上的开关始终等于界面上的开关。
        self.detector.use_super_resolution = self.enable_features.get('sr', False)
        self.detector.use_optical_flow = self.enable_features.get('optical', False)
        # 船体水线检测（Canny 结构密度塌陷法），独立于光流
        self.detector.use_waterline_detection = self.enable_features.get('waterline', True)
        self.detector.use_image_enhancement = self.enable_features.get('enhancement', False)
        # 图像分割（上下边缘精化）：默认开启，可在"增强功能"页取消
        self.detector.use_segmentation = self.enable_features.get('segmentation', True)

        # 传递具体的子选项
        self.detector.sr_methods = self.enable_features.get('sr_methods', [])
        self.detector.sr_scale = self.enable_features.get('sr_scale', 2.0)
        self.detector.enhancement_methods = self.enable_features.get('enhancement_methods', [])

        # 核心逻辑：合并解析好的 OCR 参数
        pass_params = self.manual_params.copy() if self.manual_params else {}
        for k, v in self._cached_ocr_params.copy().items():
            if pass_params.get(k) is None:  # 如果手动参数没填，则用 OCR 的
                pass_params[k] = v
        from Core.hardware.hardware_interface import get_hardware_manager
        for key, value in get_hardware_manager().read_measurement_params().items():
            if pass_params.get(key) is None:
                pass_params[key] = value
        # 强制禁用同步检测（视频模式禁止在这里阻塞跑 OCR）
        pass_params['auto_extract'] = False

        # 告诉检测器这一帧的来源：超高事件要记"哪段视频的第几帧"，
        # 只存路径字符串，不存图片快照（视频逐帧截图会吃光内存）
        try:
            self.detector.set_source_context(
                'video', str(getattr(self, 'video_path', '') or ''))
        except Exception:
            pass

        # 执行检测
        img_draw, ships_info, params = self.detector.detect_ships(
            frame, distance_m,
            manual_params=pass_params,
            distance_source=distance_source,
            # 视频模式用不到这份整帧标注（界面自己画），跳过省 10~40 ms
            draw=False,
        )

        # ── 手动 ROI 框内检测（需求 18）──
        # 与自动检测完全独立：单独跟踪、不落库、不影响上面的结果
        roi_results = []
        try:
            if self._manual_rois:
                roi_results = self.detector.detect_in_rois(
                    frame, self._manual_rois, params=params,
                    distance_m=distance_m)
        except Exception as exc:
            print(f"[ROI] 框内检测失败: {exc}")
        self._last_roi_results = roi_results

        # 收集调试信息
        debug_info = {
            'sr_used': self.detector.use_super_resolution,
            'optical_used': self.detector.use_optical_flow,
            'enhancement_used': self.detector.use_image_enhancement,
            'error_correction_details': (
                self.detector.get_error_correction_details()
                if hasattr(self.detector, 'get_error_correction_details') else {}
            ),
            'ocr_text': params.get('ocr_text', ''),
            'processing_time': 0.0,
        }

        return img_draw, ships_info, params, debug_info

    # ------------------------------------------------------------------
    def stop(self):
        self._stop_ocr_threads = True
        self.is_running = False
        # 唤醒"片尾待命"的线程（第二十七轮）：否则它会一直卡在 wait() 上，
        # 线程退不出来，视频文件也一直占着。
        self._finished_event.set()

    def toggle_pause(self):
        self.pause = not self.pause

    def seek_to_frame(self, frame_number, resume=None):
        """跳转到指定帧

        :param frame_number: 目标帧号
        :param resume: 跳转后是否**继续播放**。

            · ``None``（默认）：**由线程自己的状态决定** ——
              正在播 → 跳过去接着播；已经播完（片尾待命）→ 跳过去但
              **保持暂停**，用户点「播放」才继续；
            · ``True`` / ``False``：显式指定（界面层用得上）。

            第二十九轮需求1：以前这两种场景走的是**同一条路** ——
            拖动释放时无条件把 ``pause`` 恢复成"拖动前的值"。
            可"播完之后"线程并没有处于"暂停"状态（它是自然播完、
            停在片尾待命），于是 ``pause`` 被恢复成 ``False``，
            线程一被唤醒就直接往下播 —— 用户明明只想"往回看看"，
            画面却自己动了起来。

            修法：把"播完"单独记成一个状态，跳转时按状态决定去留；
            并且**先置好 pause 再唤醒线程** —— 唤醒与置位之间存在
            竞态，顺序反了线程可能在看到 ``pause=True`` 之前就开始播。
        """
        if resume is None:
            # 默认：正在播就续播，已经播完就保持暂停
            resume = not bool(self.playback_finished)
        self.target_frame = frame_number
        self._should_seek = True
        self._should_refresh = True  # 跳转后强制刷新一次画面
        if not resume:
            # 顺序要紧：先置 pause，再唤醒（否则线程可能抢先开播）
            self.pause = True
        # 第二十七轮：播完之后线程停在"片尾待命"，这里把它唤醒 ——
        # 拖动进度条 = 跳回那一段（播完后默认**保持暂停**，由用户点播放继续）。
        self._finished_event.set()

    def refresh(self):
        """手动请求刷新当前画面（用于暂停时切换增强效果）"""
        self._should_refresh = True

    def update_detect_hz(self, detect_hz):
        """更新检测频率（Hz：每秒检测N次）"""
        self.detect_hz = detect_hz
        # 墙钟节流间隔：真正起作用的那个（与视频帧率无关）
        self._detect_min_interval_sec = 1.0 / max(float(self.detect_hz), 0.1)
        # OSD OCR 的识别节奏跟着检测频率走，并同步给检测器。
        self._ocr_interval_sec = 1.0 / max(float(self.detect_hz), 0.1)
        try:
            self.detector.set_detection_hz(detect_hz)
        except Exception:
            pass
        print(f"[视频线程] 检测频率已更新: {detect_hz}Hz, "
              f"每 {self._detect_min_interval_sec:.3f}s 检测一次, "
              f"每 {self._ocr_interval_sec:.3f}s 识别一次 OSD, fps={self.fps}")

    def update_manual_params(self, manual_params):
        """更新手动参数（用于视频播放时动态调整参数）"""
        self.manual_params = manual_params or {}
        print(f"[视频线程] 手动参数已更新: {list(self.manual_params.keys())}")

    # ------------------------------------------------------------------
    def set_manual_rois(self, rois):
        """
        设置手动框选的 ROI（视频原始帧坐标）

        需求："在图片或者视频中手动绘制矩形框，然后在这个框内进行
        船舶检测、目标跟踪等操作" —— 视频里同样支持。
        """
        cleaned = []
        for r in (rois or []):
            try:
                x1, y1, x2, y2 = [int(v) for v in r]
            except (TypeError, ValueError):
                continue
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                cleaned.append((x1, y1, x2, y2))
        self._manual_rois = cleaned
        print(f"[视频线程] 手动 ROI 已更新: {len(cleaned)} 个")

    def set_erase_regions(self, regions):
        """
        设置"要去掉"的区域（视频原始帧坐标）

        交付需求："清除检测框的机制和绘制检测框的机制一样，需要我绘制区域，
        然后去除这个区域内的检测框，包括自动检测的框也可以通过这种方式去除"。
        范围内的检测框会被彻底剔除（画面 / 面板 / 计数都没有）。
        """
        cleaned = []
        for r in (regions or []):
            try:
                x1, y1, x2, y2 = [int(v) for v in r]
            except (TypeError, ValueError):
                continue
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                cleaned.append((x1, y1, x2, y2))
        self._erase_regions = cleaned
        # 剔除逻辑在检测器里（自动检测与框内检测都走同一套）
        if self.detector is not None \
                and hasattr(self.detector, 'set_erase_regions'):
            try:
                self.detector.set_erase_regions(cleaned)
            except Exception as exc:
                print(f"[视频线程] 下发去除范围失败: {exc}")
        print(f"[视频线程] 去除范围已更新: {len(cleaned)} 个")

    def request_detect(self):
        """请求下一帧就做检测（改了 ROI 之后让结果尽快刷新）"""
        # 墙钟节流下"立刻重检"必须用独立的强制标志，
        # 不能靠帧计数器（帧计数器只影响下一次调度的间隔）
        self._force_detect = True
        self._should_refresh = True
