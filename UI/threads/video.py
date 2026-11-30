# UI/threads/video.py
"""
视频处理线程

把视频解码、OCR 异步识别、异步检测、播放节奏控制放在独立线程，
避免阻塞 UI。
"""
import cv2
import numpy as np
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
        self._stop_ocr_threads = False  # 控制后台OCR线程的停止信号

        # ── 检测节流（按**墙钟**而不是帧号）──
        #
        # 以前是"每 N 帧检测一次"，N = fps / detect_hz。视频卡顿时帧率会掉，
        # 于是实际检测频率反而变高，检测线程和播放线程抢 CPU，
        # 画面越播越卡（用户看到的"电脑卡"）。
        # 改成按墙钟计时后，检测频率就是配置的 detect_hz，
        # 无论机器快慢都一致，播放永远有富余算力。
        self._detect_min_interval_sec = 1.0 / max(float(detect_hz), 0.1)
        self._last_detect_done_at = 0.0   # 上一次检测**结束**的时刻（墙钟）
        self._force_detect = False        # 改了检测框等情况要立刻重检

        # ── 异步 OCR 缓存与状态 ────────────────────────────
        self._cached_ocr_params = {}     # 最近一次成功的 OCR 参数
        self._param_miss_counts = {}     # 参数连续丢失计数器
        self._ocr_running = False        # 标志 OCR 是否正在工作
        self._last_ocr_sec = -999.0      # 上次 OCR 时间，设为 -999 强制首帧执行
        # 异步 OCR 的最小间隔（秒）。
        # 交付要求："OCR 识别尽量每一帧都要进行" —— 这里把间隔压到
        # 0.2 s，配合"上一次没跑完就跳过"的机制，实际效果是
        # **能跑多快就跑多快**（OCR 一结束，下一帧立刻续上）。
        # 识别器内部还有按图像内容的缓存，重复帧不会重复算。
        self._ocr_interval_sec = 0.2

        # 保存最后一帧的检测结果，用于非检测帧显示
        self._last_drawn_frame = None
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
            self._delay_ms = 0

            print(f"视频信息: {self.total_frames} 帧, {self.fps} fps, "
                  f"检测频率 {self.detect_hz}Hz (每 {self._detect_min_interval_sec:.3f}s 一次)")

            # 初始化高度缓冲（用于平均值计算）
            self._height_buffers = {}
            self._current_avg_heights = {}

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
                if self._should_seek:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, self.target_frame)
                    frame_idx = self.target_frame

                    # 重置播放计时器，防止快进后产生巨大的 expected_real 导致长时间休眠
                    start_real_time = time.time()
                    start_frame_idx = frame_idx

                    # 当用户拖动进度条（不管前移后移），强制重置 OCR 时间戳
                    # 解决"视频后退时，当前时间 < 上次识别时间"导致 OCR 死锁的问题
                    self._last_ocr_sec = -999.0
                    self._param_miss_counts = {}

                    self._should_seek = False
                    self.target_frame = 0

                # 检查暂停状态（同时检查is_running，确保暂停时也能响应停止请求）
                if self.pause:
                    if not self.is_running:
                        break

                    # 暂停期间如果点击了增强功能，则允许重新渲染当前帧
                    if self._should_refresh and self._current_raw_frame is not None:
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
                        # 视频结束，重新开始（循环播放）
                        cap.release()
                        cap = cv2.VideoCapture(self.video_path)
                        if not cap.isOpened():
                            break
                        frame_idx = 0
                        self._height_buffers = {}  # 清空高度缓冲
                        self._current_avg_heights = {}
                        # 重启视频时重置 OCR 计时器，否则 current_sec - last_ocr_sec 会是负数，导致不再触发 OCR
                        self._last_ocr_sec = -999.0
                        start_real_time = time.time()
                        start_frame_idx = 0
                        continue

                    frame_idx += 1
                    self.frame_count = frame_idx
                    # 保存原始备份用于暂停刷新。
                    # 这里**不复制**整帧：``cap.read()`` 每次都会新分配一块数组，
                    # 而本循环后续只读不写（display_frame 要么是 resize 的新数组，
                    # 要么是 frame.copy()），直接持引用即可。
                    # 1920x1080 一帧 6MB，每帧少一次拷贝能显著降低内存抖动。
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

                # 每指定帧数才进行检测，但第一帧总是检测
                should_detect = (time.time() - self._last_detect_done_at
                                 >= self._detect_min_interval_sec)

                if (should_detect or self._force_detect) and not self._detect_running:
                    self._force_detect = False
                    self._trigger_async_detect(frame.copy(), frame_idx, current_msec)

                # 对所有帧（无论是发送给检测还是仅仅显示），使用当前 frame 和 _last_ships_info 渲染
                # 以保证平滑播放和实时追踪框
                updated_params = self._last_params.copy()
                for k, v in self._cached_ocr_params.items():
                    updated_params[k] = v

                # ── 性能优化：缩放适配（集成超分辨率设置） ──
                h_orig, w_orig = frame.shape[:2]
                target_w = 1024

                # 获取超分方法，如果开启了超分，则在缩放时使用用户指定的算法（如 Lanczos）
                interp = cv2.INTER_AREA
                sr_boost_sharpen = 0.0
                if self.detector.use_super_resolution:
                    method_str = getattr(self.detector, 'sr_method', 'bicubic').lower()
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
                #
                # **范围本身不画在画面上**（交付反馈："绘制检测框时，不在
                # 画面中显示（我只是给一个范围，不要显示在画面中）"）：
                # 范围只是限定模型去哪一块找船的隐形条件，画出来会和
                # 真正的检测框混淆。画面上只出现**模型检出的船**的检测框。
                try:
                    from Core.measurement.drawing import draw_roi_results
                    if self._last_roi_results:
                        display_frame = draw_roi_results(
                            display_frame, self._last_roi_results,
                            updated_params, self._last_size_info or {},
                            options=self.detector.draw_options)
                except Exception as exc:
                    print(f"[ROI] 绘制 ROI 结果失败: {exc}")

                # 不再使用 self._last_drawn_frame 作为备选方案
                # 之前当 _last_ships_info 为空（没搜到船）时，会回退到后台线程发来的 stale 增强帧，导致 1Hz 闪烁
                # 现在始终使用当前视频流处理后的 display_frame

                # 发送非检测帧信号（如果正好刚刚 dispatched detect，也是作为非检测帧先显示生图）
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
            # 1. 在释放之前，先获取并保存宽和高
            w, h = 640, 480

            if cap is not None and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # 2. 现在可以安全地释放资源了
            # 注意：``cap`` 可能是 None（VideoCapture 构造本身抛异常时），
            # 直接 cap.release() 会在 finally 里再抛一次 AttributeError，
            # 异常逃出 QThread.run() 会让整个进程 abort。
            if cap is not None:
                cap.release()

            # 3. 使用刚才保存的 w 和 h 创建空帧
            empty_frame = np.zeros((h, w, 3), dtype=np.uint8)

            # 4. 发送信号
            self.frame_signal.emit(empty_frame, {}, [], {}, False)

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

                if ocr_result.success:
                    # 增量更新缓存，带有过期机制
                    for k, v in ocr_result.params.items():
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
                            # （cap_pos_msec 是外层函数的参数，闭包直接可见；
                            #   原来写 'cap_pos_msec' in locals() 是在 worker
                            #   自己的局部作用域里找，永远找不到 → 偏移恒为 0）
                            current_offset = cap_pos_msec
                            self._base_timestamp_ms = ts_ms - current_offset
                            print(f"[视频检测] 锚点时间已确定: {ts}, 基准毫秒: {self._base_timestamp_ms}")

                    # 兼容性适配
                    if 'fov_deg' in self._cached_ocr_params:
                        self._cached_ocr_params['fov_w_deg'] = self._cached_ocr_params['fov_deg']

                    # ── 将新参数即时同步给 UI，触发自动同步联动 ──
                    if not self._stop_ocr_threads:
                        self.ocr_params_only_signal.emit(self._cached_ocr_params)
                    print(f"[视频检测] 后台OCR成功并发送信号，参数: {ts}")
            except Exception as e:
                print(f"[视频检测] 后台OCR运行报错: {e}")
            finally:
                self._ocr_running = False

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    def _trigger_async_detect(self, frame_copy, frame_idx, current_msec):
        """异步执行船舶检测（YOLO+图像增强），不阻塞主视频流播放"""
        import threading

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
                self._last_drawn_frame = img_draw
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
                print(f"[异步检测] 报错: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self._detect_running = False
                # 计时点放在**检测结束**，保证两次检测的间隔按墙钟计算
                self._last_detect_done_at = time.time()

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    def _detect_with_debug(self, frame, current_msec=0):
        """执行检测并返回调试信息 (视频模式下利用缓存 OCR)"""
        # 1. 动态优先级：优先尝试动态 AIS 同步
        distance_m = None
        distance_source = None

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

        # 2. 如果 AIS 没查到，检查手动输入。
        # 如果没有手动输入，必须让 distance_m 保持 None，
        # 这样底层的 detector 才会去读取我们刚刚更新的 OCR 缓存（_cached_ocr_params）。
        if distance_m is None:
            if self.manual_params and self.manual_params.get('laser_distance') is not None:
                distance_m = self.manual_params['laser_distance']
                distance_source = 'manual'

        # 应用用户选择的特性
        #
        # 这些开关**不回滚**：以前检测结束时把开关恢复成"检测前的值"，
        # 用户在检测过程中改的开关会被这一次恢复覆盖掉，
        # 表现为"关掉的开关又自己开回来""换一个视频功能就不一样"。
        # 现在检测器上的开关始终等于界面上的开关。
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
        for k, v in self._cached_ocr_params.items():
            if pass_params.get(k) is None:  # 如果手动参数没填，则用 OCR 的
                pass_params[k] = v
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
        self.is_running = False

    def toggle_pause(self):
        self.pause = not self.pause

    def seek_to_frame(self, frame_number):
        """跳转到指定帧"""
        self.target_frame = frame_number
        self._should_seek = True
        self._should_refresh = True  # 跳转后强制刷新一次画面

    def refresh(self):
        """手动请求刷新当前画面（用于暂停时切换增强效果）"""
        self._should_refresh = True

    def update_detect_hz(self, detect_hz):
        """更新检测频率（Hz：每秒检测N次）"""
        self.detect_hz = detect_hz
        # 墙钟节流间隔：真正起作用的那个（与视频帧率无关）
        self._detect_min_interval_sec = 1.0 / max(float(self.detect_hz), 0.1)
        self._delay_ms = 0
        print(f"[视频线程] 检测频率已更新: {detect_hz}Hz, "
              f"每 {self._detect_min_interval_sec:.3f}s 检测一次, fps={self.fps}")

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

