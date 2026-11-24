# UI/main_window.py
"""
船舶水上高度测量系统 - 主界面
功能：实现目标检测、相机参数显示、船舶高度测量、误差修正等功能
版本：v1.0
"""
import sys
import os
import cv2
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QLineEdit, QGroupBox,
    QGridLayout, QScrollArea, QSplitter, QTextEdit,
    QSizePolicy, QCheckBox, QComboBox, QTabWidget,
    QProgressBar, QFrame, QButtonGroup, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QDateTimeEdit, QAbstractItemView, QMessageBox
)
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPalette, QDragEnterEvent, QDropEvent, QFontDatabase
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QDateTime, QMimeData

from qt_material import apply_stylesheet
from Core.detector import ShipDetector  # type: ignore
from Core.hardware_interface import (
    HardwareManager, HardwareType, get_hardware_manager
)  # type: ignore
# 在现有导入下添加
from Core.database_manager import DatabaseManager
from Core.app_paths import get_logs_dir
from Core.integrated_distance_calculator import AISDataReader, CAMERA_LAT, CAMERA_LON, haversine
from PyQt5.QtWidgets import QDialog


def _find_default_ais_csv() -> str:
    """在项目 data/ 目录中寻找一个可用的 AIS CSV 作为默认路径"""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    if not os.path.isdir(data_dir):
        return ""
    for name in sorted(os.listdir(data_dir)):
        if name.lower().endswith(".csv"):
            return os.path.join(data_dir, name)
    return ""


class MMSIDistanceDialog(QDialog):
    """AIS 船舶距离计算窗口"""
    distance_selected = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AIS 船舶距离计算")
        self.setMinimumSize(600, 450)
        self.reader = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # 文件选择区域
        file_group = QGroupBox("数据文件")
        file_layout = QHBoxLayout(file_group)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("选择 AIS .csv 文件")
        default_csv = _find_default_ais_csv()
        if default_csv:
            self.file_edit.setText(default_csv)
            
        self.file_btn = QPushButton("浏览...")
        self.file_btn.clicked.connect(self._browse_file)
        self.load_btn = QPushButton("加载数据")
        self.load_btn.setStyleSheet("background-color: #4a90d9; color: white; border-radius: 4px; padding: 4px 12px;")
        self.load_btn.clicked.connect(self._load_data)
        file_layout.addWidget(self.file_edit)
        file_layout.addWidget(self.file_btn)
        file_layout.addWidget(self.load_btn)
        layout.addWidget(file_group)

        # 船号输入区域
        mmsi_group = QGroupBox("查询")
        mmsi_layout = QHBoxLayout(mmsi_group)
        mmsi_layout.addWidget(QLabel("船号(MMSI):"))
        self.mmsi_edit = QLineEdit()
        self.mmsi_edit.setPlaceholderText("请输入 MMSI")
        self.calc_btn = QPushButton("查询轨迹与距离")
        self.calc_btn.setStyleSheet("background-color: #28a745; color: white; border-radius: 4px; padding: 4px 12px;")
        self.calc_btn.clicked.connect(self._calc_distance)
        mmsi_layout.addWidget(self.mmsi_edit)
        mmsi_layout.addWidget(self.calc_btn)
        layout.addWidget(mmsi_group)

        # 结果表格
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["时间", "经度", "纬度", "距离(m)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.table)
        
        hint = QLabel("提示：双击表格中的某一行，即可将该距离返回应用到主界面的手动参数中。")
        hint.setStyleSheet("color: #666; font-size: 9pt;")
        layout.addWidget(hint)

    def _browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择AIS数据", "", "CSV Files (*.csv)")
        if file_path:
            self.file_edit.setText(file_path)

    def _load_data(self):
        file_path = self.file_edit.text().strip()
        if not os.path.exists(file_path):
            QMessageBox.warning(self, "错误", "文件不存在")
            return
        
        try:
            self.reader = AISDataReader(file_path)
            self.reader.load_data()
            QMessageBox.information(self, "成功", f"成功加载 {len(self.reader.mmsi_index)} 艘船舶数据")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载数据失败: {str(e)}")

    def _calc_distance(self):
        if not hasattr(self, 'reader') or self.reader is None or not self.reader.is_loaded:
            QMessageBox.warning(self, "错误", "请先加载数据")
            return
        mmsi_str = self.mmsi_edit.text().strip()
        if not mmsi_str:
            QMessageBox.warning(self, "提示", "请输入有效的 MMSI")
            return
            
        trajectory = self.reader.get_ship_trajectory(mmsi_str)
        if not trajectory:
            QMessageBox.warning(self, "提示", "找不到该船轨迹或该船在数据中没有记录")
            self.table.setRowCount(0)
            return
        
        self.table.setRowCount(len(trajectory))
        for row, point in enumerate(trajectory):
            ship_lat = point['latitude']
            ship_lon = point['longitude']
            record_time = point['datetime_str']
            dist = haversine(CAMERA_LAT, CAMERA_LON, ship_lat, ship_lon)
            
            self.table.setItem(row, 0, QTableWidgetItem(record_time))
            self.table.setItem(row, 1, QTableWidgetItem(f"{ship_lon:.6f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{ship_lat:.6f}"))
            
            dist_item = QTableWidgetItem(f"{dist:.2f}")
            dist_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 3, dist_item)

    def _on_item_double_clicked(self, item):
        row = item.row()
        dist_str = self.table.item(row, 3).text()
        try:
            dist_val = float(dist_str)
            self.distance_selected.emit(dist_val)
            self.accept()
        except ValueError:
            pass
class DragDropLabel(QLabel):
    """支持拖拽上传的Label组件"""
    file_dropped = pyqtSignal(str)  # 当文件被拖入时发出信号

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent):
        """拖拽进入事件"""
        if event.mimeData().hasUrls():
            # 检查文件类型
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                ext = os.path.splitext(file_path)[1].lower()
                if ext in ('.bmp', '.jpg', '.jpeg', '.png', '.mp4', '.avi', '.mov', '.mkv'):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent):
        """拖拽放下事件"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                ext = os.path.splitext(file_path)[1].lower()
                if ext in ('.bmp', '.jpg', '.jpeg', '.png'):
                    self.file_dropped.emit(file_path)
                    event.acceptProposedAction()
                elif ext in ('.mp4', '.avi', '.mov', '.mkv'):
                    self.file_dropped.emit(file_path)
                    event.acceptProposedAction()


class VideoProcessThread(QThread):
    """视频处理线程（避免UI卡顿）"""
    # frame_signal: frame, params, ships, debug_info, is_detect_frame
    frame_signal = pyqtSignal(np.ndarray, dict, list, dict, bool)
    detect_signal = pyqtSignal(int, int, bool)  # frame_idx, total_frames, is_detect_frame
    params_signal = pyqtSignal(dict)
    ships_signal = pyqtSignal(list)
    error_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int, int)  # current, total
    ocr_params_only_signal = pyqtSignal(dict) # 新增：专门通知 UI 识别到了新时间
    async_results_signal = pyqtSignal(list, dict, dict, int) # ships_info, params, debug_info, frame_idx

    def __init__(self, video_path, detector, enable_features, manual_params=None, detect_hz=1, ais_reader=None, target_mmsi=None):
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
        self._detect_frame_counter = 0  # 检测帧计数器
        self._stop_ocr_threads = False  # 🔴 新增：控制后台OCR线程的停止信号
        
        # ── 异步 OCR 缓存与状态 ────────────────────────────
        self._cached_ocr_params = {}     # 最近一次成功的 OCR 参数
        self._param_miss_counts = {}     # 参数连续丢失计数器
        self._ocr_running = False        # 标志 OCR 是否正在工作
        self._last_ocr_sec = -999.0      # 上次 OCR 时间，设为 -999 强制首帧执行
        self._ocr_interval_sec = 1.0     # 异步模式：每秒尝试提取一次，全速运转

        # 保存最后一帧的检测结果，用于非检测帧显示
        self._last_drawn_frame = None
        self._last_ships_info = []
        self._last_params = {}
        
        # ── 异步检测状态 ──
        self._detect_running = False
        self._last_size_info = None
        
        # ── 视频专用增强器（独立状态，防止与检测线程互相干扰导致闪烁） ──
        from Core.image_enhancement import ImageEnhancer
        self.video_enhancer = ImageEnhancer()
        self._current_raw_frame = None # 记录当前原始帧，用于暂停时刷新增强效果
        self._should_refresh = False   # 暂停时刷新的标志位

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

            # 根据detect_hz计算检测频率（Hz：每秒检测N次）
            if self.detect_hz >= self.fps:
                # 如果Hz大于等于视频fps，每帧都检测
                self._detect_interval_frames = 1
                self._delay_ms = 0
            else:
                # 每秒检测detect_hz次，所以每帧间隔为fps/detect_hz帧
                self._detect_interval_frames = max(1, int(self.fps / self.detect_hz))
                self._delay_ms = 0  # 不需要额外延迟，通过帧数控制频率

            print(f"视频信息: {self.total_frames} 帧, {self.fps} fps, {self.detect_hz}Hz (每{self._detect_interval_frames}帧检测一次)")

            # 初始化帧计数器
            self._detect_frame_counter = 0

            # 初始化高度缓冲（用于平均值计算）
            self._height_buffers = {}
            self._current_avg_heights = {}

            frame_idx = 0
            # ── 播放计时器 ──
            import time
            start_real_time = time.time()
            start_frame_idx = 0
            
            while self.is_running and cap.isOpened():
                # 首先检查是否应该停止（在检查pause之前）
                if not self.is_running:
                    break

                # 处理跳转请求
                if self._should_seek and self.target_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, self.target_frame)
                    frame_idx = self.target_frame
                    self._detect_frame_counter = 0  # 重置检测计数器
                    
                    # 🔴 关键修复：重置播放计时器，防止快进后产生巨大的 expected_real 导致长时间休眠
                    start_real_time = time.time()
                    start_frame_idx = frame_idx
                    
                    # 🔴 当用户拖动进度条（不管前移后移），强制重置 OCR 时间戳
                    # 解决“视频后退时，当前时间 < 上次识别时间”导致 OCR 死锁的问题
                    self._last_ocr_sec = -999.0
                    self._param_miss_counts = {}
                    
                    self._should_seek = False
                    self.target_frame = 0

                # 检查暂停状态（同时检查is_running，确保暂停时也能响应停止请求）
                if self.pause:
                    if not self.is_running:
                        break
                    
                    # 🔴 关键修复：暂停期间如果点击了增强功能，则允许重新渲染当前帧
                    if self._should_refresh and self._current_raw_frame is not None:
                        self._should_refresh = False
                        # 跳出暂停等待，去执行下方的渲染逻辑（但因为ret=None或frame已读，需要特殊处理）
                        frame = self._current_raw_frame.copy()
                        # 执行下方的“渲染与增强”逻辑
                        goto_render = True
                    else:
                        QThread.msleep(50)
                        # 🔴 关键修复：暂停期间不断重置计时器，确保取消暂停后 elapsed_real 重新从 0 开始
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
                        self._detect_frame_counter = 0  # 重置检测计数器
                        self._height_buffers = {}  # 清空高度缓冲
                        self._current_avg_heights = {}
                        # 🔴 关键修复：重启视频时重置 OCR 计时器，否则 current_sec - last_ocr_sec 会是负数，导致不再触发 OCR
                        self._last_ocr_sec = -999.0
                        start_real_time = time.time()
                        start_frame_idx = 0
                        continue

                    frame_idx += 1
                    self._detect_frame_counter += 1
                    self.frame_count = frame_idx
                    self._current_raw_frame = frame.copy() # 保存原始备份用于暂停刷新

                # 每一帧都发送进度信号，确保进度条平滑更新
                self.progress_signal.emit(self.frame_count, self.total_frames)

                # ── 异步 OCR 调度：每 5 秒提取一次画面文本 ──────────
                current_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                current_sec = current_msec / 1000.0
                if not self._ocr_running and (current_sec - self._last_ocr_sec >= self._ocr_interval_sec):
                    self._last_ocr_sec = current_sec
                    self._trigger_async_ocr(frame.copy(), cap_pos_msec=current_msec)

                # 每指定帧数（_detect_interval_frames帧）才进行检测
                # 但第一帧（frame_idx == 1）总是检测
                should_detect = (self._detect_frame_counter >= self._detect_interval_frames)

                if should_detect or frame_idx == 1:
                    if not self._detect_running:
                        self._detect_frame_counter = 0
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
                    if 'lanczos' in method_str: interp = cv2.INTER_LANCZOS4
                    elif 'bicubic' in method_str: interp = cv2.INTER_CUBIC
                    # 🔴 核心修复：开启超分时，额外增加锐化强度，使视觉效果更"明显"
                    sr_boost_sharpen = 0.4

                if w_orig > target_w:
                    scale = target_w / w_orig
                    target_h = int(h_orig * scale)
                    display_frame = cv2.resize(frame, (target_w, target_h), interpolation=interp)
                else:
                    display_frame = frame.copy()

                # ── 关键修复：让主视频流也能看到增强效果 ──
                if self.detector.use_image_enhancement or self.detector.use_super_resolution:
                    try:
                        from Core.image_enhancement import EnhancementMethod
                        methods = []
                        # 如果开启了超分，强制开启锐化以增强视觉感知
                        if self.detector.use_super_resolution:
                            methods.append(EnhancementMethod.SHARPEN)

                        if 'dehaze' in self.detector.enhancement_methods: methods.append(EnhancementMethod.DEHAZE)
                        if 'denoise' in self.detector.enhancement_methods: methods.append(EnhancementMethod.DENOISE_GAUSSIAN)
                        if 'clahe' in self.detector.enhancement_methods: methods.append(EnhancementMethod.CLAHE)
                        if 'sharpen' in self.detector.enhancement_methods:
                            if EnhancementMethod.SHARPEN not in methods: methods.append(EnhancementMethod.SHARPEN)
                        if 'auto_contrast' in self.detector.enhancement_methods: methods.append(EnhancementMethod.AUTO_CONTRAST)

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
                                    'auto_contrast_clip': 1.0
                                }
                            )
                            if res and res.enhanced_img is not None:
                                display_frame = res.enhanced_img
                    except: pass
                
                if hasattr(self.detector, '_draw_results') and self._last_ships_info and self._last_size_info:
                    display_frame = self.detector._draw_results(display_frame, self._last_ships_info, updated_params, self._last_size_info)
                
                # 🔴 关键修复：不再使用 self._last_drawn_frame 作为备选方案
                # 之前当 _last_ships_info 为空（没搜到船）时，会回退到后台线程发来的 stale 增强帧，导致 1Hz 闪烁
                # 现在始终使用当前视频流处理后的 display_frame
                
                # 发送非检测帧信号（如果正好刚刚 dispatched detect，也是作为非检测帧先显示生图）
                self.frame_signal.emit(display_frame, updated_params, self._last_ships_info, {}, False)
                self.detect_signal.emit(frame_idx, self.total_frames, False)

                # ── 精确速度控制 ──
                # 计算从开始播放到现在，理论上应该播放到第几秒
                # 实际耗时
                elapsed_real = time.time() - start_real_time
                # 理论耗时 (基于帧率)
                expected_real = (frame_idx - start_frame_idx) / self.fps if self.fps > 0 else 0
                
                # 如果我们跑快了，就睡一会儿；如果跑慢了，就不睡，全力追赶
                wait_time_ms = int((expected_real - elapsed_real) * 1000)
                if wait_time_ms > 0:
                    QThread.msleep(wait_time_ms)
                elif wait_time_ms < -100: # 如果落后超过 100ms，可以考虑重置计时器或跳帧，这里先尝试全力追赶
                    pass

        except Exception as e:
            self.error_signal.emit(f"视频处理错误: {str(e)}")
            print(f"视频处理错误: {e}")
        finally:
            """if cap is not None:
                cap.release()
            # 发送结束信号 - 标记为非检测帧
            self.frame_signal.emit(None, {}, [], {}, False)"""

            # 1. 在释放之前，先获取并保存宽和高
            # 初始化默认值，防止万一 cap 为 None
            w, h = 640, 480

            if cap is not None and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # 2. 现在可以安全地释放资源了
            cap.release()

            # --- 修改结束 ---

            # 3. 使用刚才保存的 w 和 h 创建空帧
            empty_frame = np.zeros((h, w, 3), dtype=np.uint8)

            # 4. 发送信号
            self.frame_signal.emit(empty_frame, {}, [], {}, False)


    def _trigger_async_ocr(self, frame_copy, cap_pos_msec=0):
        """异步执行 OCR 以提取最新的相机参数和时间，不阻塞视频播放"""
        import threading
        def worker():
            try:
                # 🔴 检查停止信号，不要启动已被中止的线程
                if self._stop_ocr_threads:
                    return
                    
                self._ocr_running = True
                print("[视频检测] 后台OCR已启动...")
                ocr_result = self.detector._param_recognizer.recognize_from_image(frame_copy)
                
                # 🔴 再次检查停止信号，防止向已关闭的UI发送信号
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
                        try:
                            from datetime import datetime
                            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y%m%d %H:%M:%S"):
                                try:
                                    dt = datetime.strptime(ts, fmt)
                                    # 绝对物理时间 = 第一帧识别结果 - 此时的偏移量
                                    current_offset = cap_pos_msec if 'cap_pos_msec' in locals() else 0
                                    self._base_timestamp_ms = dt.timestamp() * 1000.0 - current_offset
                                    print(f"[视频检测] 锚点时间已确定: {ts}, 基准毫秒: {self._base_timestamp_ms}")
                                    break
                                except: continue
                        except: pass

                    # 兼容性适配
                    if 'fov_deg' in self._cached_ocr_params:
                        self._cached_ocr_params['fov_w_deg'] = self._cached_ocr_params['fov_deg']
                    
                    # ── 核心修复：将新参数即时同步给 UI，触发自动同步联动 ──
                    # ⚠️ 检查停止信号，不要向已停止的线程发信号
                    if not self._stop_ocr_threads:
                        self.ocr_params_only_signal.emit(self._cached_ocr_params)
                    print(f"[视频检测] 后台OCR成功并发送信号，参数: {ts}")
            except Exception as e:
                print(f"[视频检测] 后台OCR运行报错: {e}")
            finally:
                self._ocr_running = False
        
        threading.Thread(target=worker, daemon=True).start()

    def _trigger_async_detect(self, frame_copy, frame_idx, current_msec):
        """异步执行船舶检测（YOLO+图像增强），不阻塞主视频流播放"""
        import threading
        def worker():
            try:
                if not self.is_running:
                    return
                self._detect_running = True
                
                # 执行检测+计算
                img_draw, ships_info, params, debug_info = self._detect_with_debug(frame_copy, current_msec=current_msec)
                
                if not self.is_running:
                    return
                    
                # 保存结果
                self._last_drawn_frame = img_draw
                self._last_ships_info = ships_info
                self._last_params = params
                if params and 'size_info' in params:
                    self._last_size_info = params['size_info']
                    
                # 🔴 核心修复：后台线程不再发送 frame_signal，避免其 stale frame 覆盖视频导致闪烁
                # 改为发送专门的数据信号，让 UI 更新数据但不切换画面
                self.async_results_signal.emit(ships_info, params, debug_info, frame_idx)
                self.detect_signal.emit(frame_idx, self.total_frames, True)
                
            except Exception as e:
                print(f"[异步检测] 报错: {e}")
                import traceback
                traceback.print_exc()
            finally:
                self._detect_running = False
                
        threading.Thread(target=worker, daemon=True).start()

    def _detect_with_debug(self, frame, current_msec=0):
        """执行检测并返回调试信息 (视频模式下利用缓存 OCR)"""
        # 1. 动态优先级：优先尝试动态 AIS 同步
        distance_m = None
        
        # 如果已加载 AIS 读卡器、有目标 MMSI
        if self.ais_reader and self.target_mmsi:
            # ── 强化：如果尚未锚定起始时间，但当前缓存中有 OCR 时间，则立即尝试锚定 ──
            if self._base_timestamp_ms is None and self._cached_ocr_params.get('timestamp'):
                ts = self._cached_ocr_params['timestamp']
                try:
                    from datetime import datetime
                    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y%m%d %H:%M:%S"):
                        try:
                            dt = datetime.strptime(ts, fmt)
                            # 基准时间 = 当前识别到的绝对时间 - 当前视频已播放毫秒数
                            self._base_timestamp_ms = dt.timestamp() * 1000.0 - current_msec
                            print(f"[视频动态AIS] 探测到 OCR 时间，成功补全锚点: {ts}")
                            break
                        except: continue
                except: pass

            # ── 执行动态查找 ──
            if self._base_timestamp_ms is not None:
                abs_time_ms = self._base_timestamp_ms + current_msec
                try:
                    d_val, msg = self.ais_reader.get_interpolated_distance_at_time(
                        self.target_mmsi, abs_time_ms, max_time_diff_ms=300000
                    )
                    if d_val is not None:
                        distance_m = d_val
                        print(f"[视频动态AIS] 时间:{abs_time_ms}, 结果:{distance_m:.1f}m")
                except: pass

        # 2. 如果 AIS 没查到，检查手动输入。
        # 如果没有手动输入，必须让 distance_m 保持 None。
        # 这样底层的 detector 才会去读取我们刚刚更新的 OCR 缓存（_cached_ocr_params）。
        if distance_m is None:
            if self.manual_params and self.manual_params.get('laser_distance') is not None:
                distance_m = self.manual_params['laser_distance']
            # 不要在这里强行赋 fixed_laser_distance，detector 内部已有完美的后备处理逻辑。

        # 保存原始状态
        original_use_sr = self.detector.use_super_resolution
        original_use_optical = self.detector.use_optical_flow
        original_use_enhancement = self.detector.use_image_enhancement

        # 应用用户选择的特性
        self.detector.use_super_resolution = self.enable_features.get('sr', False)
        self.detector.use_optical_flow = self.enable_features.get('optical', False)
        self.detector.use_image_enhancement = self.enable_features.get('enhancement', False)
        
        # 新增：传递具体的子选项
        self.detector.sr_methods = self.enable_features.get('sr_methods', [])
        self.detector.sr_scale = self.enable_features.get('sr_scale', 2.0)
        self.detector.enhancement_methods = self.enable_features.get('enhancement_methods', [])

        # 核心逻辑：合并解析好的 OCR 参数
        pass_params = self.manual_params.copy() if self.manual_params else {}
        for k, v in self._cached_ocr_params.items():
            if pass_params.get(k) is None:  # 如果手动参数没填，则用 OCR 的
                pass_params[k] = v
        # 强制禁用同步检测（非常重要：视频模式禁止在这里阻塞 5 秒跑 OCR）
        pass_params['auto_extract'] = False

        try:
            # 执行检测
            img_draw, ships_info, params = self.detector.detect_ships(
                frame, distance_m,
                manual_params=pass_params
            )

            # 收集调试信息
            debug_info = {
                'sr_used': self.detector.use_super_resolution,
                'optical_used': self.detector.use_optical_flow,
                'enhancement_used': self.detector.use_image_enhancement,
                'error_correction_details': self.detector.get_error_correction_details() if hasattr(self.detector, 'get_error_correction_details') else {},
                'ocr_text': params.get('ocr_text', ''),
                'processing_time': 0.0
            }

            return img_draw, ships_info, params, debug_info
        finally:
            # 恢复原始状态
            self.detector.use_super_resolution = original_use_sr
            self.detector.use_optical_flow = original_use_optical
            self.detector.use_image_enhancement = original_use_enhancement

    def stop(self):
        self.is_running = False

    def toggle_pause(self):
        self.pause = not self.pause

    def seek_to_frame(self, frame_number):
        """跳转到指定帧"""
        self.target_frame = frame_number
        self._should_seek = True
        self._should_refresh = True # 跳转后强制刷新一次画面
        
    def refresh(self):
        """手动请求刷新当前画面（用于暂停时切换增强效果）"""
        self._should_refresh = True

    def update_detect_hz(self, detect_hz):
        """更新检测频率（Hz：每秒检测N次）"""
        self.detect_hz = detect_hz
        # 计算每多少帧检测一次
        if self.detect_hz >= self.fps:
            # 如果Hz大于等于视频fps，每帧都检测
            self._detect_interval_frames = 1
            self._delay_ms = 0
        else:
            # 每秒检测detect_hz次，所以每帧间隔为fps/detect_hz帧
            self._detect_interval_frames = max(1, int(self.fps / self.detect_hz))
            self._delay_ms = 0  # 不需要额外延迟，通过帧数控制频率
        self._detect_frame_counter = 0
        print(f"[视频线程] 检测频率已更新: {detect_hz}Hz, 每{self._detect_interval_frames}帧检测一次, fps={self.fps}")

    def update_manual_params(self, manual_params):
        """更新手动参数（用于视频播放时动态调整参数）"""
        self.manual_params = manual_params or {}
        print(f"[视频线程] 手动参数已更新: {list(self.manual_params.keys())}")



class ImageExtractThread(QThread):
    """图像参数提取线程 — 两阶段设计，保证体验流畅：
    • 阶段1：只跑 OCR，极速（~1s），立即 emit params_only 信号通知UI更新拍摄时间
    • 阶段2：跑 YOLO 船只检测，emit params_ready 信号附带标注图
    """
    params_only   = pyqtSignal(dict)                      # 阶段1完成：仅拍摄时间/倍率等
    params_ready  = pyqtSignal(object, object, dict)      # 阶段2完成：(img_draw, ships_info, params)
    error_signal  = pyqtSignal(str)

    def __init__(self, file_path, detector, enable_features, distance_m=None):
        super().__init__()
        self.file_path = file_path
        self.detector = detector
        self.enable_features = enable_features
        self.distance_m = distance_m

    def run(self):
        try:
            img = cv2.imread(self.file_path)
            if img is None:
                self.error_signal.emit("无法读取图片文件，请检查路径或文件格式")
                return

            # ── 阶段1：只跑 OCR，获取拍摄时间和焦距等参数 ──────────────────
            ocr_params = {}
            try:
                if not hasattr(self.detector, '_param_recognizer'):
                    from Core.image_param_recognizer import ImageParamRecognizer
                    self.detector._param_recognizer = ImageParamRecognizer(backend="auto")
                ocr_result = self.detector._param_recognizer.recognize_from_image(img)
                if ocr_result.success:
                    ocr_params = ocr_result.params
                    print("[Phase-1 OCR] 抽取成功:", list(ocr_result.identified_keys))
                else:
                    print("[Phase-1 OCR] 未识别到有效参数:", ocr_result.message)
            except Exception as e:
                print(f"[Phase-1 OCR] 调用失败: {e}")

            # 立即通知 UI 更新时间显示 —— 用户不需要等 YOLO 完成
            self.params_only.emit(ocr_params)

            # ── 阶段2：跑 YOLO 船只检测 ──────────────────────────────────
            original_sr  = self.detector.use_super_resolution
            original_opt = self.detector.use_optical_flow
            original_enh = self.detector.use_image_enhancement
            self.detector.use_super_resolution  = self.enable_features.get('sr', False)
            self.detector.use_optical_flow      = self.enable_features.get('optical', False)
            self.detector.use_image_enhancement = self.enable_features.get('enhancement', False)
            
            # 新增：传递具体的子选项
            self.detector.sr_methods = self.enable_features.get('sr_methods', [])
            self.detector.sr_scale = self.enable_features.get('sr_scale', 2.0)
            self.detector.enhancement_methods = self.enable_features.get('enhancement_methods', [])

            try:
                # 把已有 OCR 结果传进去，避免重复跑 OCR
                # 生成一份附带 fov_w_deg 的副本来作为 manual_params 进行重载计算
                pass_params = ocr_params.copy()
                if 'fov_deg' in pass_params:
                    pass_params['fov_w_deg'] = pass_params['fov_deg']
                pass_params['auto_extract'] = False  # OCR 已在 Phase-1 单独跑过
                
                img_draw, ships_info, params = self.detector.detect_ships(
                    img, self.distance_m,
                    manual_params=pass_params
                )
                
                # 为保证完整性，将提取结果补齐到 params
                for k in ('timestamp', 'zoom_ratio', 'zoom_current', 'zoom_max',
                          'f_mm', 'pan_deg', 'tilt_deg', 'fov_deg', 'laser_distance'):
                    if ocr_params.get(k) is not None and params.get(k) is None:
                        params[k] = ocr_params[k]

            finally:
                self.detector.use_super_resolution  = original_sr
                self.detector.use_optical_flow      = original_opt
                self.detector.use_image_enhancement = original_enh

            self.params_ready.emit(img_draw, ships_info, params)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_signal.emit(f"图像信息提取失败: {str(e)}")



class EnhancedDisplayPanel(QWidget):
    """增强显示面板 - 用于显示详细信息"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 12, 12, 12)

        # 设置面板背景
        self.setStyleSheet("""
            background-color: #f8f9fa;
            border-radius: 4px;
            border: 1px solid #dee2e6;
        """)

        # 标题
        title = QLabel("增强功能状态")
        title.setStyleSheet("font-weight: bold; font-size: 10pt; color: #495057;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background-color: #dee2e6; height: 1px;")
        layout.addWidget(line)

        # 功能状态列表
        self.features_info = QLabel("未启用任何增强功能")
        self.features_info.setStyleSheet("color: #666; font-size: 9pt; padding: 6px;")
        self.features_info.setWordWrap(True)
        layout.addWidget(self.features_info)

        layout.addStretch()


class ErrorCorrectionPanel(QWidget):
    """误差修正面板 - 显示详细的误差修正信息"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.error_details = {}
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(10, 10, 10, 10)

        # 标题
        title = QLabel("误差改正详情")
        title.setStyleSheet("font-weight: bold; font-size: 10pt; color: #495057;")
        title.setAlignment(Qt.AlignCenter)
        title.setFixedHeight(24)
        layout.addWidget(title)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background-color: #dee2e6; height: 1px;")
        layout.addWidget(line)

        # 误差详情显示
        self.error_text = QTextEdit()
        self.error_text.setReadOnly(True)
        self.error_text.setStyleSheet("""
            font-size: 10pt;
            background-color: white;
            border: 1px solid #dee2e6;
            border-radius: 4px;
            padding: 8px;
        """)
        self.error_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.error_text)

    def update_error_details(self, error_details: Dict, ships_info: List):
        """更新误差修正详情"""
        html = ""

        if not error_details and not ships_info:
            self.error_text.setHtml("""
                <div style='text-align: center; padding: 20px; color: #718096;'>
                    <p style='font-size: 12pt;'>暂无误差改正数据</p>
                    <p style='font-size: 9pt;'>请导入图片或视频进行检测</p>
                </div>
            """)
            return

        # 显示每个船舶的误差信息
        if ships_info:
            for i, ship in enumerate(ships_info):
                # 计算原始高度和改正后高度
                if ship.error_analysis:
                    raw_height = ship.error_analysis.get('raw_height', ship.raw_height)
                    corrected_height = ship.height
                else:
                    raw_height = ship.raw_height if hasattr(ship, 'raw_height') and ship.raw_height > 0 else ship.height
                    corrected_height = ship.height

                # 改正后高度的颜色
                height_color = "#28a745" if corrected_height > 0 else "#dc3545"

                html += f"""
                <div style='background: white; border: 1px solid #28a745; border-radius: 3px; padding: 8px; margin-bottom: 8px;'>
                    <div style='background: #28a745; color: white; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                        <span style='font-weight: bold; font-size: 10pt;'>船舶{i + 1}</span>
                        <span style='float: right; font-size: 9pt;'>原始: <span style='color: #f6ad55;'>{raw_height:.4f} m</span> | 改正后: <span style='color: #ffffff; font-weight: bold;'>{corrected_height:.4f} m</span></span>
                    </div>
                """

                # 误差信息
                if ship.error_analysis:
                    # 使用error_analysis中的correction_amount作为总改正量
                    correction_amount = ship.error_analysis.get('correction_amount', 0)
                    correction_ratio = ship.error_analysis.get('correction_ratio', 0)

                    # 误差类型详情 - 核心误差数据
                    systematic = ship.error_analysis.get('systematic_errors', {})
                    attitude = ship.error_analysis.get('attitude_analysis', {})
                    distortion = ship.error_analysis.get('distortion_analysis', {})
                    env_errors = ship.error_analysis.get('environmental_errors', {})
                    tilt_analysis = ship.error_analysis.get('tilt_analysis', {})

                    # 获取原始高度用于计算各分项误差
                    raw_height_val = ship.error_analysis.get('raw_height', ship.raw_height) if ship.error_analysis else ship.raw_height
                    corrected_height_val = ship.height

                    # 重新计算各分项误差（基于原始高度计算，确保加起来等于总改正量）
                    # 这样各分项误差加起来会等于总改正量
                    total_correction = corrected_height_val - raw_height_val if raw_height_val > 0 else correction_amount

                    # 计算各分项在总改正量中的占比（按原始代码中的顺序）
                    # 姿态、透视、畸变、系统、环境
                    # 这些值需要重新计算以确保加起来等于total_correction
                    total_att = attitude.get('total_correction', 0) if attitude else 0
                    perspective = tilt_analysis.get('total_correction', 0) if tilt_analysis else 0
                    dist_corr = distortion.get('distortion_correction', 0) if distortion else 0
                    total_sys = sum(systematic.values()) if systematic else 0
                    total_env = sum(env_errors.values()) if env_errors else 0

                    # 计算当前各分项之和
                    current_sum = total_att + perspective + dist_corr + total_sys + total_env

                    # 如果当前总和不等于总改正量，按比例重新分配
                    if abs(current_sum) > 0.0001 and abs(total_correction) > 0.0001:
                        # 按比例调整各分项
                        ratio = total_correction / current_sum
                        total_att = total_att * ratio
                        perspective = perspective * ratio
                        dist_corr = dist_corr * ratio
                        total_sys = total_sys * ratio
                        total_env = total_env * ratio
                    elif abs(current_sum) < 0.0001 and abs(total_correction) > 0.0001:
                        # 如果各分项都是0但总改正量不为0，则将总改正量全部显示为系统误差
                        total_sys = total_correction
                        total_att = 0
                        perspective = 0
                        dist_corr = 0
                        total_env = 0

                    # 颜色逻辑：各分项误差用灰色，总改正用红色
                    error_color = "#4a5568"  # 灰色用于各分项误差
                    total_color = "#dc3545"   # 红色用于总改正

                    # 显示核心误差表格（每行3个字段，增大间距）
                    html += f"""
                    <table style='width: 100%; font-size: 10pt; color: #333; border-collapse: separate; border-spacing: 50px 12px;' cellpadding='8'>
                    """

                    # 误差行：姿态 + 透视 + 畸变 + 总改正（四列显示在一行）
                    html += f"""<tr>
                        <td style='color: #4a5568; width: 25%; padding: 12px;'>姿态: <span style='color: {error_color}; font-weight: bold;'>{total_att:+.4f}m</span></td>
                        <td style='color: #4a5568; width: 25%; padding: 12px;'>透视: <span style='color: {error_color}; font-weight: bold;'>{perspective:+.4f}m</span></td>
                        <td style='color: #4a5568; width: 25%; padding: 12px;'>畸变: <span style='color: {error_color}; font-weight: bold;'>{dist_corr:+.4f}m</span></td>
                        <td style='color: #dc3545; width: 25%; font-weight: bold; padding: 12px;'>总改正: <span style='font-size: 11pt;'>{total_correction:+.4f}m ({correction_ratio:+.2f}%)</span></td>
                    </tr>"""

                    html += "</table>"
                else:
                    # 没有误差分析时只显示测量高度
                    html += f"""
                    <table style='width: 100%; font-size: 10pt; color: #333;' cellpadding='3'>
                        <tr>
                            <td style='color: #666;'>测量高度:</td>
                            <td style='color: #28a745; font-weight: bold;'>{ship.height:.3f} m</td>
                            <td style='color: #666;'>置信度:</td>
                            <td>{ship.confidence:.1%}</td>
                        </tr>
                    </table>
                    """

                html += "</div>"

        self.error_text.setHtml(html)


class MeasurementHistoryPanel(QWidget):
    """测量历史面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.history = []
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(12, 12, 12, 12)

        # 标题
        title = QLabel("测量历史")
        title.setStyleSheet("font-weight: bold; font-size: 12pt; color: #4a5568;")
        title.setAlignment(Qt.AlignCenter)
        title.setFixedHeight(32)
        layout.addWidget(title)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background-color: #e2e8f0; height: 1px;")
        layout.addWidget(line)

        # 历史记录显示
        self.history_text = QTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setStyleSheet("""
            font-size: 10pt;
            background-color: #f7fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 8px;
        """)
        layout.addWidget(self.history_text)

    def add_measurement(self, timestamp: str, ships_info: List, params: Dict):
        """添加测量记录"""
        # 记录完整的时间戳（包含日期）
        full_timestamp = QDateTime.currentDateTime().toString("yyyy-MM-dd hh:mm:ss")

        record = {
            'timestamp': timestamp,
            'full_timestamp': full_timestamp,
            'ships_info': ships_info,
            'params': params
        }

        self.history.append(record)

        # 记录到文件（追加模式）
        self._append_to_file(record)

        self.update_display()

    def _append_to_file(self, record: Dict):
        """将测量记录追加到CSV文件"""
        import os
        try:
            # 创建日志文件夹
            log_dir = get_logs_dir()
            print(f"[CSV保存] 日志目录: {log_dir}")

            # 生成文件名（按日期）
            from datetime import datetime
            date_str = datetime.now().strftime("%Y%m%d")
            csv_file = os.path.join(log_dir, f"measurements_{date_str}.csv")
            print(f"[CSV保存] 文件路径: {csv_file}")

            # 检查文件是否存在（用于决定是否写入表头）
            file_exists = os.path.exists(csv_file)
            print(f"[CSV保存] 文件已存在: {file_exists}")

            # 使用utf-8-sig编码，让Excel正确识别中文（带BOM）
            with open(csv_file, 'a', encoding='utf-8-sig', newline='') as f:
                # 如果文件不存在，写入表头
                if not file_exists:
                    f.write("时间,船舶编号,原始高度(m),改正后高度(m),改正量(m),置信度,激光距离(m),焦距(mm),视场角(度),云台水平角(度),云台俯仰角(度)\n")

                # 写入每艘船舶的记录
                ships = record.get('ships_info', [])
                params = record.get('params', {})

                if ships:
                    for i, ship in enumerate(ships):
                        raw_height = ship.raw_height if hasattr(ship, 'raw_height') and ship.raw_height > 0 else ship.height
                        corrected_height = ship.height
                        # 计算改正量：改正后高度 - 原始高度
                        correction_amount = corrected_height - raw_height if raw_height > 0 else 0
                        confidence = ship.confidence if hasattr(ship, 'confidence') else 0.0
                        used_distance = ship.used_distance if hasattr(ship, 'used_distance') else params.get('laser_distance', 0)

                        f.write(f"{record['full_timestamp']},{i+1},{raw_height:.4f},{corrected_height:.4f},{correction_amount:+.4f},"
                                f"{confidence:.2%},{used_distance:.1f},"
                                f"{params.get('f_mm', 0):.1f},{params.get('fov_w_deg', 0):.2f},"
                                f"{params.get('pan_deg', 0):.2f},{params.get('tilt_deg', 0):.2f}\n")
                        print(f"[CSV保存] 写入船舶记录: {i+1}")
                else:
                    # 未检测到船舶
                    f.write(f"{record['full_timestamp']},无船舶检测,—,—,—,—,—,—,—,—,—\n")
                    print(f"[CSV保存] 写入无船舶记录")
            print(f"[CSV保存] 完成")
        except Exception as e:
            import traceback
            print(f"记录保存失败: {e}")
            traceback.print_exc()

    def update_display(self):
        """更新历史记录显示 - 显示原始高度和改正后高度"""
        if not self.history:
            self.history_text.setHtml("""
                <div style='text-align: center; padding: 30px; color: #718096;'>
                    <p style='font-size: 14pt;'>暂无测量记录</p>
                    <p style='font-size: 10pt;'>请导入图片或视频进行检测</p>
                    <p style='font-size: 9pt; color: #a0aec0;'>记录将自动保存到 logs 文件夹</p>
                </div>
            """)
            return

        # 显示记录统计信息
        total_records = len(self.history)
        html = f"""
        <div style='background: #e6fffa; border: 1px solid #38b2ac; border-radius: 4px; padding: 8px; margin-bottom: 10px;'>
            <span style='color: #234e52; font-size: 10pt;'>共记录 {total_records} 条测量数据</span>
            <span style='color: #2c7a7b; font-size: 9pt; margin-left: 10px;'>数据已保存到 logs 文件夹</span>
        </div>
        """

        # 只显示最近的50条记录在UI中（避免UI卡顿），但所有记录都会保存到文件
        display_records = list(reversed(self.history))[:50]

        for record in display_records:  # 最新的在前面
            # 使用完整时间戳
            timestamp = record.get('full_timestamp', record.get('timestamp', ''))

            ships = record['ships_info']
            if ships:
                # 每个时间点的记录作为一个卡片
                html += f"""
                <div style='background: white; border: 1px solid #e2e8f0; border-radius: 4px; padding: 10px; margin-bottom: 8px;'>
                    <div style='background: #4a90d9; color: white; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                        <span style='font-weight: bold; font-size: 9pt;'>{timestamp}</span>
                    </div>
                """

                for i, ship in enumerate(ships):
                    raw_height = ship.raw_height if hasattr(ship, 'raw_height') and ship.raw_height > 0 else ship.height
                    corrected_height = ship.height

                    # 如果原始高度和改正后高度相同，说明没有进行误差改正
                    if abs(raw_height - corrected_height) < 0.001:
                        html += f"""
                        <div style='padding: 4px 6px; margin: 2px 0; background: #f8f9fa; border-radius: 2px; font-size: 9pt;'>
                            <span style='font-weight: bold; color: #333;'>船舶{i+1}:</span>
                            <span style='color: #28a745; font-weight: bold;'> {corrected_height:.4f} m</span>
                            <span style='color: #666;'> (置信度: {ship.confidence:.1%})</span>
                        </div>
                        """
                    else:
                        correction = corrected_height - raw_height
                        correction_pct = (correction / raw_height * 100) if raw_height > 0 else 0
                        html += f"""
                        <div style='padding: 4px 6px; margin: 2px 0; background: #f8f9fa; border-radius: 2px; font-size: 9pt;'>
                            <span style='font-weight: bold; color: #333;'>船舶{i+1}:</span>
                            <span style='color: #4a5568;'> 原始: {raw_height:.4f}m</span>
                            ->
                            <span style='color: #28a745; font-weight: bold;'>改正后: {corrected_height:.4f}m</span>
                            <span style='color: #4a5568; font-size: 8pt;'> ({correction:+.4f}m, {correction_pct:+.2f}%)</span>
                        </div>
                        """

                html += "</div>"
            else:
                html += f"""
                <div style='background: white; border: 1px solid #e2e8f0; border-radius: 4px; padding: 10px; margin-bottom: 8px;'>
                    <div style='background: #4a90d9; color: white; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                        <span style='font-weight: bold; font-size: 9pt;'>{timestamp}</span>
                    </div>
                    <div style='color: #718096;'>未检测到船舶</div>
                </div>
                """

        self.history_text.setHtml(html)


class ShipHeightMainWindow(QMainWindow):
    """主UI窗口（全面可视化版）"""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.video_thread = None
        self.distance_m = 0  # 初始为0，表示未设置
        self.enable_features = {
            'sr': False,
            'optical': False,
            'enhancement': False
        }

        # 模型相关
        self.custom_model_path = None
        self.current_model_path = None  # 当前使用的模型路径

        # 视频检测频率（Hz），默认1Hz
        self.detect_hz = 1

        # 视频进度条拖动状态
        self._slider_pressed = False
        self._slider_max_set = False

        # 视频参数缓存（用于非检测帧时保持显示）
        self._cached_video_params = {}

        # 手动参数
        self.manual_params = {}

        # 硬件管理器
        self.hardware_manager = get_hardware_manager()
        self.use_hardware = False  # 硬件使能开关

        # 在 __init__ 方法中，self.hardware_manager = ... 之后添加
        # 数据库管理器
        self.db_manager = DatabaseManager()

        # 图片切换相关
        self.current_image_path = None
        self.image_folder = None
        self.image_files = []
        self.current_image_index = -1

        # Phase-1 提取缓存（后台线程写入，Phase-2 检测时读取）
        self._extracted_params = {}
        self._extract_thread = None
        # AIS 数据读取器（框二持有，_create_ais_distance_card 中初始化）
        self._ais_reader = None

        # ── 状态锁：标记该图片是否已执行过“综合测量” ──
        self._image_measurement_active = False 


        # 窗口基础设置
        self.setWindowTitle("智测千帆——基于视觉感知的船舶水上高度测量软件 V1.0")
        self.setMinimumSize(1280, 800)
        self.setStyleSheet(self._get_main_stylesheet())

        # 初始化UI
        self._init_ui()

    def _format_distance(self, distance):
        """格式化激光距离显示，未设置时返回'--'"""
        if distance and distance > 0:
            return f"{distance:.0f} m"
        return "--"

    def _get_main_stylesheet(self):
        """获取主样式表 - 简洁学术风格"""
        return """
            /* 全局背景 */
            QMainWindow { background-color: #f8f9fa; }

            /* 按钮样式 - 简洁学术风格 */
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-size: 10pt;
                min-height: 28px;
            }
            QPushButton:hover {
                background-color: #3a7bc8;
            }
            QPushButton:pressed {
                background-color: #2d6cb5;
            }
            QPushButton:disabled {
                background-color: #c0c0c0;
                color: #808080;
            }

            /* 特殊按钮样式 */
            QPushButton#primary_btn {
                background-color: #28a745;
            }
            QPushButton#primary_btn:hover {
                background-color: #218838;
            }

            QPushButton#success_btn {
                background-color: #17a2b8;
            }
            QPushButton#success_btn:hover {
                background-color: #138496;
            }

            QPushButton#warning_btn {
                background-color: #ffc107;
                color: #333;
            }
            QPushButton#warning_btn:hover {
                background-color: #e0a800;
            }

            QPushButton#danger_btn {
                background-color: #dc3545;
            }
            QPushButton#danger_btn:hover {
                background-color: #c82333;
            }

            /* 输入框样式 */
            QLineEdit {
                border: 1px solid #ced4da;
                border-radius: 4px;
                padding: 6px 10px;
                font-size: 10pt;
                background-color: #ffffff;
                color: #333;
            }
            QLineEdit:focus {
                border: 1px solid #4a90d9;
            }

            /* 文本编辑框 */
            QTextEdit {
                border: 1px solid #ced4da;
                border-radius: 4px;
                padding: 8px;
                font-size: 10pt;
                background-color: white;
                color: #333;
            }

            /* 分组框 - 简洁风格 */
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                border: 1px solid #dee2e6;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 12px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 8px;
                color: #495057;
            }

            /* 复选框 */
            QCheckBox {
                spacing: 6px;
                font-size: 10pt;
                color: #495057;
                padding: 4px;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border: 1px solid #adb5bd;
                border-radius: 3px;
                background-color: white;
            }
            QCheckBox::indicator:hover {
                border-color: #4a90d9;
            }
            QCheckBox::indicator:checked {
                background-color: #4a90d9;
                border-color: #4a90d9;
            }

            /* 下拉框 */
            QComboBox {
                border: 1px solid #ced4da;
                border-radius: 4px;
                padding: 6px 10px;
                font-size: 10pt;
                background-color: white;
                color: #333;
            }
            QComboBox:hover {
                border: 1px solid #4a90d9;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QComboBox::down-arrow {
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid #6c757d;
            }

            /* 进度条 */
            QProgressBar {
                border: none;
                border-radius: 4px;
                text-align: center;
                background-color: #e9ecef;
                height: 10px;
            }
            QProgressBar::chunk {
                background-color: #4a90d9;
                border-radius: 4px;
            }

            /* 滑块 */
            QSlider::groove:horizontal {
                border: none;
                height: 6px;
                background: #dee2e6;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #4a90d9;
                width: 14px;
                height: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::handle:horizontal:hover {
                background: #3a7bc8;
            }
            QSlider::sub-page:horizontal {
                background: #4a90d9;
                border-radius: 3px;
            }

            /* 选项卡 */
            QTabWidget::pane {
                border: 1px solid #dee2e6;
                border-radius: 6px;
                background-color: white;
            }
            QTabBar::tab {
                background-color: #e9ecef;
                border: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 6px 16px 10px 16px; /* 增加底部余量，防止中文字符基准线下沉导致阻挡 */
                margin-right: 2px;
                font-size: 10pt;
                color: #6c757d;
                min-height: 36px;
                alignment: center;
            }
            QTabBar::tab:selected {
                background-color: #4a90d9;
                color: white;
                min-height: 36px;
            }
            QTabBar::tab:hover:!selected {
                background-color: #dee2e6;
                color: #495057;
            }

            /* 滚动区域 */
            QScrollArea {
                border: none;
                background-color: transparent;
            }

            /* 标签 */
            QLabel {
                color: #333;
                font-size: 10pt;
            }
            QLabel[heading="true"] {
                font-size: 14pt;
                font-weight: bold;
                color: #212529;
            }
            QLabel[subheading="true"] {
                font-size: 12pt;
                font-weight: bold;
                color: #495057;
            }
        """

    def _init_ui(self):
        """初始化UI界面"""
        # 中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(12)
        main_layout.setContentsMargins(12, 12, 12, 12)

        # 主分割器
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(main_splitter)

        # ========== 左侧：画面显示区 ==========
        left_widget = self._create_left_panel()
        main_splitter.addWidget(left_widget)

        # ========== 右侧：信息显示区 ==========
        right_widget = self._create_right_panel()
        main_splitter.addWidget(right_widget)

        # 设置分割器比例
        main_splitter.setSizes([700, 900])

    def _create_left_panel(self):
        """创建左侧画面显示区"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(2)  # 减小间距
        layout.setContentsMargins(1, 1, 1, 1)  # 最小化边距

        # 画面显示标签
        # 使用支持拖拽的Label组件
        self.frame_label = DragDropLabel()
        self.frame_label.file_dropped.connect(self._on_file_dropped)
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setMinimumSize(300, 450)
        self.frame_label.setStyleSheet("""
            QLabel {
                border: 1px solid #4a90d9;
                border-radius: 2px;
                background-color: #1a1a1a;
            }
            QLabel:hover {
                border: 1px solid #3a7bc8;
            }
        """)
        self.frame_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # 添加提示文字（缩小padding和字体）
        self.frame_label.setText("<html><body style='color: #aaa; text-align: center; padding: 40px;'><p style='font-size: 14pt;'>智测千帆——基于视觉感知的船舶水上高度测量软件 V1.0</p><p style='font-size: 11pt;'>请导入图片或视频开始检测</p><p style='font-size: 9pt; color: #666;'>支持拖拽文件到此处</p></body></html>")
        layout.addWidget(self.frame_label)

        # 控制面板
        control_panel = QFrame()
        control_panel.setStyleSheet("""
            QFrame {
                background-color: white;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                padding: 4px;
            }
        """)
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(3)

        # 按钮行（紧凑布局）
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        # 按钮样式（紧凑）
        btn_style = """
            QPushButton {
                background-color: #4a90d9;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 14px;
                font-size: 10pt;
            }
            QPushButton:hover {
                background-color: #3a7bc8;
            }
            QPushButton:pressed {
                background-color: #2d6cb5;
            }
            QPushButton:disabled {
                background-color: #c0c0c0;
                color: #808080;
            }
        """

        # 基本控制按钮
        self.open_img_btn = QPushButton("图片")
        self.open_img_btn.setStyleSheet(btn_style)
        self.open_img_btn.clicked.connect(self.open_image)
        btn_row.addWidget(self.open_img_btn)

        self.prev_img_btn = QPushButton("上一张")
        self.prev_img_btn.setStyleSheet(btn_style)
        self.prev_img_btn.clicked.connect(self.prev_image)
        self.prev_img_btn.setEnabled(False)
        btn_row.addWidget(self.prev_img_btn)

        self.next_img_btn = QPushButton("下一张")
        self.next_img_btn.setStyleSheet(btn_style)
        self.next_img_btn.clicked.connect(self.next_image)
        self.next_img_btn.setEnabled(False)
        btn_row.addWidget(self.next_img_btn)

        self.open_video_btn = QPushButton("视频")
        self.open_video_btn.setStyleSheet(btn_style)
        self.open_video_btn.clicked.connect(self.open_video)
        btn_row.addWidget(self.open_video_btn)

        self.pause_video_btn = QPushButton("暂停")
        self.pause_video_btn.setStyleSheet(btn_style)
        self.pause_video_btn.clicked.connect(self.toggle_video_pause)
        self.pause_video_btn.setEnabled(False)
        btn_row.addWidget(self.pause_video_btn)

        self.stop_video_btn = QPushButton("停止")
        self.stop_video_btn.setStyleSheet(btn_style)
        self.stop_video_btn.clicked.connect(self.stop_video)
        self.stop_video_btn.setEnabled(False)
        btn_row.addWidget(self.stop_video_btn)

        # 状态标签（紧凑）
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("""
            font-weight: bold;
            color: #38a169;
            font-size: 9pt;
            padding: 4px 10px;
            background-color: #c6f6d5;
            border-radius: 15px;
        """)
        btn_row.addWidget(self.status_label)

        btn_row.addStretch()

        control_layout.addLayout(btn_row)

        # 模型选择和检测频率控制（加大字体）
        model_freq_row = QHBoxLayout()
        model_freq_row.setSpacing(10)

        # 模型选择
        model_label = QLabel("模型:")
        model_label.setStyleSheet("font-weight: bold; font-size: 11pt; color: #4a5568;")
        model_freq_row.addWidget(model_label)

        self.model_combo = QComboBox()
        self.model_combo.setStyleSheet("""
            QComboBox {
                border: 1px solid #e2e8f0;
                border-radius: 4px;
                padding: 3px 6px;
                font-size: 11pt;
                min-width: 140px;
            }
            QComboBox:hover {
                border: 1px solid #4a90d9;
            }
        """)
        self.model_combo.addItem("默认模型", "default")
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_freq_row.addWidget(self.model_combo)

        # 导入自定义模型按钮
        self.import_model_btn = QPushButton("导入")
        self.import_model_btn.setStyleSheet("""
            QPushButton {
                background-color: #48bb78;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 3px 10px;
                font-size: 11pt;
            }
            QPushButton:hover {
                background-color: #38a169;
            }
        """)
        self.import_model_btn.clicked.connect(self._import_custom_model)
        model_freq_row.addWidget(self.import_model_btn)

        model_freq_row.addSpacing(20)

        # 检测频率
        freq_label = QLabel("检测频率:")
        freq_label.setStyleSheet("font-weight: bold; font-size: 11pt; color: #4a5568;")
        model_freq_row.addWidget(freq_label)

        self.freq_combo = QComboBox()
        self.freq_combo.setStyleSheet("""
            QComboBox {
                border: 1px solid #e2e8f0;
                border-radius: 4px;
                padding: 3px 6px;
                font-size: 11pt;
                min-width: 80px;
            }
            QComboBox:hover {
                border: 1px solid #4a90d9;
            }
            QComboBox:disabled {
                background-color: #f0f0f0;
                color: #aaa;
                border: 1px solid #e0e0e0;
            }
        """)
        self.freq_combo.addItems(["1Hz", "2Hz", "5Hz", "10Hz"])
        self.freq_combo.setCurrentIndex(0)
        self.freq_combo.currentIndexChanged.connect(self._on_freq_changed)
        self.freq_combo.setEnabled(False)  # 初始禁用，视频播放时启用
        model_freq_row.addWidget(self.freq_combo)

        # 频率提示
        self.freq_hint = QLabel("(仅视频)")
        self.freq_hint.setStyleSheet("font-size: 9pt; color: #aaa;")
        model_freq_row.addWidget(self.freq_hint)

        model_freq_row.addStretch()
        control_layout.addLayout(model_freq_row)

        # 视频进度条（可拖动）
        self.video_slider = QSlider(Qt.Horizontal)
        self.video_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #d1d5db;
                height: 8px;
                background: #e5e7eb;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #3b82f6;
                border: 1px solid #2563eb;
                width: 16px;
                margin: -5px 0;
                border-radius: 8px;
            }
            QSlider::handle:horizontal:hover {
                background: #2563eb;
            }
            QSlider::sub-page:horizontal {
                background: #3b82f6;
                border-radius: 4px;
            }
        """)
        self.video_slider.setVisible(False)
        self.video_slider.setMinimum(0)
        self.video_slider.setMaximum(100)
        self.video_slider.setValue(0)
        self.video_slider.sliderPressed.connect(self._on_slider_pressed)
        self.video_slider.sliderReleased.connect(self._on_slider_released)
        self.video_slider.valueChanged.connect(self._on_slider_value_changed)

        # 视频时间标签
        self.video_time_label = QLabel("00:00 / 00:00")
        self.video_time_label.setStyleSheet("font-size: 8pt; color: #6b7280;")
        self.video_time_label.setVisible(False)

        # 视频进度区域（滑块 + 时间）
        video_progress_layout = QHBoxLayout()
        video_progress_layout.setSpacing(5)
        video_progress_layout.addWidget(self.video_slider)
        video_progress_layout.addWidget(self.video_time_label)
        control_layout.addLayout(video_progress_layout)

        # 进度条（保留用于显示）
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: none;
                border-radius: 4px;
                background-color: #edf2f7;
                height: 6px;
            }
            QProgressBar::chunk {
                background-color: #48bb78;
                border-radius: 4px;
            }
        """)
        self.progress_bar.setVisible(False)
        control_layout.addWidget(self.progress_bar)

        layout.addWidget(control_panel)

        return widget

    def _create_right_panel(self):
        """创建右侧信息显示区"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(8)

        # 创建选项卡
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet("""
            QTabWidget::pane {
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                background-color: white;
            }
            QTabBar::tab {
                background-color: #edf2f7;
                border: 1px solid #e2e8f0;
                border-bottom-color: #e2e8f0;
                padding: 8px 16px 12px 16px; /* 调整内边距，增加底部空间以容纳中文字符 */
                margin-right: 4px;
                font-size: 11pt;
                font-weight: bold;
                min-width: 150px;
                min-height: 40px; /* 显式设置最小高度 */
            }
            QTabBar::tab:selected {
                background-color: #4299e1;
                color: white;
                border-bottom-color: #4299e1;
                min-height: 40px;
            }
            QTabBar::tab:hover:!selected {
                background-color: #bee3f8;
                min-height: 40px;
            }
        """)

        # 选项卡1：检测结果（包含船舶信息和相机参数）
        tab_result = self._create_result_tab()
        self.tab_widget.addTab(tab_result, "检测结果")

        # 选项卡2：误差修正详情
        tab_error = self._create_error_tab()
        self.tab_widget.addTab(tab_error, "误差改正")

        # 选项卡3：增强功能控制
        tab_features = self._create_features_tab()
        self.tab_widget.addTab(tab_features, "增强功能")

        # 选项卡4：测量历史
        tab_history = self._create_history_tab()
        self.tab_widget.addTab(tab_history, "测量记录")

        # 在 self.tab_widget.addTab(tab_history, "测量记录") 之后添加
        # 选项卡5：数据库查询
        tab_database = self._create_database_tab()
        self.tab_widget.addTab(tab_database, "数据库查询")

        layout.addWidget(self.tab_widget)

        return widget


    def _create_result_tab(self):
        """创建检测结果选项卡 — 两步流程：先提取图像信息，再用AIS计算距离并检测"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(8)

        # 框一：图像信息提取区
        info_card = self._create_image_info_card()
        layout.addWidget(info_card)

        # 框二：手动参数修正区 (插入的新模块)
        manual_card = self._create_manual_input_card()
        layout.addWidget(manual_card)

        # 框三：AIS距离计算区
        ais_card = self._create_ais_distance_card()
        layout.addWidget(ais_card)

        # ── 新增加的检测触发按钮 ──
        self.main_measure_btn = QPushButton("🚀 执行综合测量与高度计算")
        self.main_measure_btn.setMinimumHeight(45)
        self.main_measure_btn.setStyleSheet("""
            QPushButton {
                background-color: #6b46c1; color: white;
                border: none; border-radius: 6px;
                font-size: 12pt; font-weight: bold;
                margin: 4px 0px;
            }
            QPushButton:hover { background-color: #553c9a; }
            QPushButton:pressed { background-color: #44337a; }
        """)
        self.main_measure_btn.clicked.connect(self._on_main_measure_clicked)
        layout.addWidget(self.main_measure_btn)

        # 硬件接口控制卡片（保留）
        hardware_card = self._create_hardware_control_card()
        layout.addWidget(hardware_card)

        # 船舶检测结果卡片
        ships_card = self._create_ships_result_card()
        layout.addWidget(ships_card, 1)

        return tab

    # ── 框一：图像信息提取 ──────────────────────────────────────────────
    def _create_image_info_card(self):
        """框一：显示从图片中自动提取的相机参数与拍摄时间"""
        group = QGroupBox("① 图像信息提取")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 10pt;
                border: 1px solid #4a90d9; border-radius: 4px;
                margin-top: 8px; padding-top: 8px;
                background-color: #f0f6ff;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 10px;
                padding: 0 6px; color: #2c5282;
            }
        """)
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # ── 参数行 1：焦距 / 视场角 / 放大倍数 / 拍摄时间 ──
        label_style = "color:#555; font-size:9pt;"
        val_style   = "font-weight:bold; color:#1a365d; font-size:9pt;"

        def make_pair(key, col, row):
            lbl = QLabel(key + ":")
            lbl.setStyleSheet(label_style)
            val = QLabel("--")
            val.setStyleSheet(val_style)
            layout.addWidget(lbl, row, col*2)
            layout.addWidget(val, row, col*2 + 1)
            return val

        self.camera_params = {}
        self.camera_params["物理焦距"]   = make_pair("物理焦距(mm)", 0, 1)
        self.camera_params["视场角"]     = make_pair("视场角度(°)",  1, 1)
        self.camera_params["放大倍数"]   = make_pair("放大(×)",      2, 1)

        # 拍摄时间 — 用于AIS时间匹配
        lbl_t = QLabel("拍摄时间:")
        lbl_t.setStyleSheet(label_style)
        self.img_timestamp_label = QLabel("--")
        self.img_timestamp_label.setStyleSheet("font-weight:bold; color:#744210; font-size:9pt;")
        layout.addWidget(lbl_t, 1, 6)
        layout.addWidget(self.img_timestamp_label, 1, 7)

        # ── 参数行 2：云台水平角 / 俯仰角 / 分辨率 / 参数状态 ──
        self.camera_params["云台水平角"] = make_pair("云台水平角(°)", 0, 2)
        # 移除让用户困惑的“像素焦距”内部变量显示，将分辨率占位前移
        self.camera_params["图像分辨率"] = make_pair("分辨率",        1, 2)

        lbl_s = QLabel("参数状态:")
        lbl_s.setStyleSheet(label_style)
        self.camera_params["参数状态"] = QLabel("--")
        self.camera_params["参数状态"].setStyleSheet(val_style)
        layout.addWidget(lbl_s, 2, 4)
        layout.addWidget(self.camera_params["参数状态"], 2, 5)

        # ── 距离显示行 ──
        lbl_d = QLabel("距离:")
        lbl_d.setStyleSheet("color:#374151; font-size:9pt; font-weight:bold;")
        self.laser_distance_label = QLabel(self._format_distance(self.distance_m))
        self.laser_distance_label.setStyleSheet("font-weight:bold; color:#1a7f37; font-size:10pt;")
        layout.addWidget(lbl_d, 3, 0)
        layout.addWidget(self.laser_distance_label, 3, 1, 1, 3)

        return group

    # ── 框二：AIS距离计算 ───────────────────────────────────────────────

        # ── 框二：手动参数修正 ──────────────────────────────────────────────
    def _create_manual_input_card(self):
        """框二：手动修正参数，用于备选方案或OCR纠错"""
        group = QGroupBox("② 手动参数修正/输入 (可选)")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 10pt;
                border: 1px solid #ed8936; border-radius: 4px;
                margin-top: 8px; padding-top: 8px;
                background-color: #fffaf0;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 10px;
                padding: 0 6px; color: #9c4221;
            }
        """)
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # 启用开关
        self.manual_override_checkbox = QCheckBox("启用手动修正 (勾选后将覆盖图像提取结果)")
        self.manual_override_checkbox.setStyleSheet("font-weight: bold; color: #c05621; font-size: 9pt;")
        self.manual_override_checkbox.toggled.connect(self._on_manual_override_toggled)
        layout.addWidget(self.manual_override_checkbox, 0, 0, 1, 6)

        label_style = "color:#744210; font-size:9pt;"
        edit_style = "background:white; border:1px solid #cbd5e0; padding:2px 4px; font-size:9pt;"

        self.manual_input_widgets = {}

        def add_entry(name, key, row, col, placeholder=""):
            lbl = QLabel(name + ":")
            lbl.setStyleSheet(label_style)
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.setStyleSheet(edit_style)
            edit.setEnabled(False) 
            layout.addWidget(lbl, row, col*2)
            layout.addWidget(edit, row, col*2 + 1)
            self.manual_input_widgets[key] = edit

        add_entry("物理距离", "laser_distance", 1, 0, "m")
        add_entry("视场角", "fov_w_deg", 1, 1, "deg")
        add_entry("放大倍数", "zoom_ratio", 1, 2, "1.0")

        add_entry("拍摄时间", "timestamp", 2, 0, "2024-03-25 10:00:00")
        add_entry("物理焦距", "f_mm", 2, 1, "mm")
        add_entry("水平/俯仰", "pan_deg", 2, 2, "deg")

        add_entry("分辨率", "resolution", 3, 0, "1280x1024")

        # ── 确定按钮 ──
        self.apply_manual_button = QPushButton("应用手动修正参数")
        self.apply_manual_button.setStyleSheet("""
            QPushButton {
                background-color: #ed8936; color: white; font-weight: bold; padding: 6px;
                border-radius: 4px; font-size: 10pt;
            }
            QPushButton:hover { background-color: #dd6b20; }
            QPushButton:disabled { background-color: #cbd5e0; }
        """)
        self.apply_manual_button.setEnabled(False)
        self.apply_manual_button.clicked.connect(self._on_manual_param_changed)
        layout.addWidget(self.apply_manual_button, 3, 0, 1, 6)

        return group

    def _on_manual_override_toggled(self, checked):
        """开关手动修正模式"""
        if not hasattr(self, 'manual_input_widgets'): return
        for edit in self.manual_input_widgets.values():
            edit.setEnabled(checked)
        self.apply_manual_button.setEnabled(checked)
        
        if hasattr(self, 'camera_params') and '参数状态' in self.camera_params:
            if checked:
                self.camera_params['参数状态'].setText("已开启手动")
                self.camera_params['参数状态'].setStyleSheet("color:#c05621; font-weight:bold;")
            else:
                self.camera_params['参数状态'].setText("已识别" if getattr(self, 'current_image_path', None) else "--")
                self.camera_params['参数状态'].setStyleSheet("color:#1a365d; font-weight:bold;")
        
        if not checked:
            # 1. 取消勾选时，强制清空所有手动输入框的文本
            if hasattr(self, 'manual_input_widgets'):
                for edit in self.manual_input_widgets.values():
                    edit.clear()
            
            # 2. 清空内部手动参数缓存，并同步到视频线程
            self.manual_params = {}
            if hasattr(self, 'video_thread') and self.video_thread:
                self.video_thread.update_manual_params({})

            # 3. 立即恢复界面显示为自动识别出的 OCR 结果
            # 优先使用提取出的参数包，如果没有，使用备份的视频参数
            params = getattr(self, '_extracted_params', {}) or getattr(self, '_cached_video_params', {}) or {}
            self.update_camera_params(params)

    def _on_manual_param_changed(self):
        """手动输入框内容变化回调"""
        if not hasattr(self, 'manual_override_checkbox') or not self.manual_override_checkbox.isChecked():
            return
        try:
            m_params = {}
            for k, w in self.manual_input_widgets.items():
                val = w.text().strip()
                if not val: 
                    # 如果用户主动清空了某个已经被自动填充的参数，我们要显式把它置为 None，
                    # 防止下方的 fake_params 再次从历史缓存继承这个值，导致其他参数的起效被屏蔽。
                    m_params[k] = None
                    # 特殊情况连带清空
                    if k == 'pan_deg': m_params['tilt_deg'] = None
                    if k == 'zoom_ratio': 
                        m_params['zoom_current'] = None
                        m_params['zoom_max'] = None
                    continue
                if k == 'timestamp': m_params[k] = val
                elif k == 'pan_deg' and '/' in val:
                    # 特殊处理 "307.840/-0.640" 这种格式
                    pts = val.split('/')
                    try:
                        m_params['pan_deg'] = float(pts[0].strip())
                        if len(pts) > 1:
                            m_params['tilt_deg'] = float(pts[1].strip())
                    except:
                        pass
                elif k == 'zoom_ratio' and '/' in val:
                    # 处理 "8.26/10.00/1.0" 这种格式
                    pts = val.split('/')
                    try:
                        m_params['zoom_current'] = float(pts[0].strip())
                        if len(pts) > 1: m_params['zoom_max'] = float(pts[1].strip())
                        if len(pts) > 2: m_params['zoom_ratio'] = float(pts[2].strip())
                        else: m_params['zoom_ratio'] = 1.0 # 默认倍数
                    except: pass
                elif k == 'resolution':
                    if 'x' in val.lower():
                        pts = val.lower().split('x')
                        m_params['W_img'], m_params['H_img'] = int(pts[0]), int(pts[1])
                else: 
                    try:
                        m_params[k] = float(val)
                    except:
                        pass

            # 1. 更新内部手动参数缓存
            self.manual_params = m_params
            if hasattr(self, 'video_thread') and self.video_thread:
                self.video_thread.manual_params = m_params
            
            # 将手动参数与当前提取的参数合并，构建完整的“虚假”参数包
            fake_params = (getattr(self, '_extracted_params', {}) or {}).copy()
            fake_params.update(m_params)
            # 强制标记为 valid 以便UI逻辑使用
            fake_params['valid'] = True
            
            # 2. 手动执行主UI参数显示更新
            self.update_camera_params(fake_params)
            
            # 3. 核心联动：如果当前已经有检测结果，利用新参数【原地重算】高度
            if hasattr(self, 'ships_info') and self.ships_info:
                # 获取最新的合并参数（包含手动覆盖）
                current_p = self.detector.params.copy()
                current_p.update(fake_params)
                
                # 更新探测器内部参数，确保后续计算准确
                self.detector.update_params(current_p)
                
                # 遍历所有船舶执行重算
                for ship in self.ships_info:
                    # 调用探测器重新计算该船舶的高度（不重新检测框，只重算数）
                    self.detector.calculate_ship_height(ship)
                
                # 立即刷新下方结果面板
                self.update_ships_info(self.ships_info)
                
                # 加入到测量历史中，让手动改正的结果也能保存和看到
                self._add_measurement_record(self.ships_info, self.detector.params)
                print(f"[测量记录] 已记录手动修改后的最新结果。")
            
            # 4. 如果涉及时间变化，由于时间会改变距离，距离会改变高度，触发AIS重算链条
            if 'timestamp' in m_params:
                self._auto_update_ais_distance()
            
            # 5. 按钮成功的视觉反馈
            if hasattr(self, 'apply_manual_button'):
                self.apply_manual_button.setText("√ 已应用修正")
                self.apply_manual_button.setStyleSheet("background-color: #28a745; color: white; font-weight: bold; padding: 6px; border-radius: 4px;")
                QTimer.singleShot(1500, lambda: (
                    self.apply_manual_button.setText("应用手动修正参数"),
                    self.apply_manual_button.setStyleSheet("background-color: #ed8936; color: white; font-weight: bold; padding: 6px; border-radius: 4px;")
                ))
        except Exception as e:
            QMessageBox.warning(self, "应用失败", f"参数解析错误: {e}")

    def _create_ais_distance_card(self):
        """框三：加载AIS数据、输入MMSI、按时间匹配插值计算距离，然后触发完整检测"""
        group = QGroupBox("③ AIS距离提取（MMSI追踪）")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold; font-size: 10pt;
                border: 1px solid #28a745; border-radius: 4px;
                margin-top: 8px; padding-top: 8px;
                background-color: #f0fff4;
            }
            QGroupBox::title {
                subcontrol-origin: margin; left: 10px;
                padding: 0 6px; color: #1e7e34;
            }
        """)
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # ── 第一行：数据文件选择 ──
        layout.addWidget(QLabel("AIS数据文件:"), 0, 0)
        self.ais_csv_edit = QLineEdit()
        self.ais_csv_edit.setPlaceholderText("选择或拖入 .csv 数据文件")
        default_csv = r"D:\Ship_Project\1555_1640_shifted.csv"
        if os.path.exists(default_csv):
            self.ais_csv_edit.setText(default_csv)
        self.ais_csv_edit.setStyleSheet("font-size:9pt; padding:4px;")
        layout.addWidget(self.ais_csv_edit, 0, 1, 1, 3) # 占据 3 列

        self.ais_browse_btn = QPushButton(" 浏览... ")
        self.ais_browse_btn.setMinimumWidth(80) # 足够宽，防止截断
        self.ais_browse_btn.setStyleSheet("""
            QPushButton {
                background-color: #ebf4ff; color: #2b6cb0;
                border: 1px solid #bee3f8; border-radius: 4px;
                padding: 4px; font-weight: bold;
            }
            QPushButton:hover { background-color: #bee3f8; }
        """)
        self.ais_browse_btn.clicked.connect(self._ais_browse_file)
        layout.addWidget(self.ais_browse_btn, 0, 4)

        self.ais_load_btn = QPushButton(" 加载数据 ")
        self.ais_load_btn.setMinimumWidth(100) # 足够宽，防止截断
        self.ais_load_btn.setStyleSheet("""
            QPushButton {
                background-color: #3182ce; color: white;
                border-radius: 4px; padding: 4px 12px; font-weight: bold;
            }
            QPushButton:hover { background-color: #2b6cb0; }
        """)
        self.ais_load_btn.clicked.connect(self._ais_load_data)
        layout.addWidget(self.ais_load_btn, 0, 5)

        # ── MMSI 行 ──
        layout.addWidget(QLabel("追踪船号(MMSI):"), 1, 0)
        self.ais_mmsi_edit = QLineEdit()
        self.ais_mmsi_edit.setPlaceholderText("输入目标船MMSI")
        self.ais_mmsi_edit.setFixedWidth(200)
        self.ais_mmsi_edit.setStyleSheet("font-size:10pt; padding:4px;")
        self.ais_mmsi_edit.textChanged.connect(self._on_mmsi_input_changed)
        layout.addWidget(self.ais_mmsi_edit, 1, 1)

        # 新增：MMSI 实时验证状态标签
        self.ais_mmsi_status = QLabel("等待输入...")
        self.ais_mmsi_status.setStyleSheet("color:#718096; font-size:9pt; margin-left: 10px;")
        layout.addWidget(self.ais_mmsi_status, 1, 2, 1, 2)

        # 新增：AIS 数据加载状态标签 (修复闪退)
        self.ais_load_status = QLabel("")
        self.ais_load_status.setStyleSheet("color:#718096; font-size:9pt; margin-left: 10px;")
        layout.addWidget(self.ais_load_status, 1, 4, 1, 2)

        # 设置列伸缩
        layout.setColumnStretch(1, 1) # 让文件路径框所在的列尽可能伸展
        layout.setColumnStretch(5, 0) # 保持按钮所在的列最小

        # ── 计算 & 检测按钮 ──
        self.ais_detect_btn = QPushButton("✅ 确认目标并同步")
        self.ais_detect_btn.setMinimumHeight(36)
        self.ais_detect_btn.setStyleSheet("""
            QPushButton {
                background-color: #28a745; color: white;
                border-radius: 4px; font-size: 11pt; font-weight: bold;
                padding: 6px 20px;
            }
            QPushButton:hover { background-color: #218838; }
            QPushButton:disabled { background-color: #adb5bd; }
        """)
        self.ais_detect_btn.clicked.connect(self._compute_ais_and_detect)
        layout.addWidget(self.ais_detect_btn, 2, 0, 1, 4) # 横跨左侧区域

        # ── 结果 / 错误状态行 ──
        self.ais_result_label = QLabel("")
        self.ais_result_label.setWordWrap(True)
        self.ais_result_label.setStyleSheet("font-size:9pt; padding-left:12px;")
        layout.addWidget(self.ais_result_label, 2, 4, 1, 2) # 对应右侧按钮的宽度区域

        # 内部状态存储
        self._ais_reader = None
        # 如果默认csv存在，预加载
        if os.path.exists(default_csv):
            try:
                from Core.integrated_distance_calculator import AISDataReader
                self._ais_reader = AISDataReader(default_csv)
                self._ais_reader.load_data()
                self.ais_load_status.setText("✅ 已加载默认 AIS 数据")
                self.ais_load_status.setStyleSheet("color:#28a745; font-size:9pt; font-weight:bold;")
            except Exception:
                pass

        return group


    # ── AIS 框二的事件处理器 ───────────────────────────────────────────

    def _ais_browse_file(self):
        """浏览并选择 AIS CSV 文件"""
        path, _ = QFileDialog.getOpenFileName(self, "选择AIS数据文件", "", "CSV Files (*.csv)")
        if path:
            self.ais_csv_edit.setText(path)

    def _ais_load_data(self):
        """加载 AIS CSV 数据"""
        path = self.ais_csv_edit.text().strip()
        if not os.path.exists(path):
            return
        try:
            from Core.integrated_distance_calculator import AISDataReader
            self.ais_load_status.setText("⏳ 正在加载...")
            self.ais_load_status.setStyleSheet("color:#718096; font-size:9pt;")
            QApplication.processEvents()
            self._ais_reader = AISDataReader(path)
            self._ais_reader.load_data()
            n = len(self._ais_reader.mmsi_index)
            self.ais_load_status.setText("✅ AIS 数据加载成功")
            self.ais_load_status.setStyleSheet("color:#28a745; font-size:9pt; font-weight:bold;")
            # 同步更新视频线程中的 reader (如果视频正在播放)
            if hasattr(self, 'video_thread') and self.video_thread and self.video_thread.isRunning():
                self.video_thread.ais_reader = self._ais_reader

        except Exception as e:
            self.ais_load_status.setText(f"❌ 加载失败: {str(e)[:40]}")
            self.ais_load_status.setStyleSheet("color:#dc3545; font-size:9pt;")

    def _compute_ais_and_detect(self, silent=False):
        """框二按钮：根据MMSI + 图片拍摄时间，插值计算AIS距离，然后触发完整检测 (支持静默模式)"""
        # ① 检查数据基础：图片已加载 OR 正在放视频
        is_video = hasattr(self, 'video_thread') and self.video_thread and self.video_thread.isRunning()
        if not self.current_image_path and not is_video:
            # 如果都没有，才报错
            QMessageBox.warning(self, "提示", "请先导入图片或播放视频！")
            return

        # ② 检查 AIS 数据
        if not self._ais_reader or not self._ais_reader.is_loaded:
            QMessageBox.warning(self, "提示", "请先加载AIS数据文件！")
            return

        mmsi = self.ais_mmsi_edit.text().strip()
        if not mmsi:
            return

        # ④ 解析图片时间戳（从框一的拍摄时间标签获取）
        ts_str = self.img_timestamp_label.text().strip()
        target_time_ms = None

        if ts_str and ts_str != "--":
            try:
                from datetime import datetime
                for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y%m%d %H:%M:%S"):
                    try:
                        dt = datetime.strptime(ts_str, fmt)
                        target_time_ms = dt.timestamp() * 1000.0
                        break
                    except ValueError:
                        continue
            except Exception:
                pass

        if target_time_ms is None:
            # 无法解析时间 — 静默处理或简单提示
            return

        # ⑤ 插值计算距离
        try:
            distance_m, msg = self._ais_reader.get_interpolated_distance_at_time(
                mmsi, target_time_ms, max_time_diff_ms=300000
            )
        except Exception as e:
            self._set_ais_error(f"AIS计算异常: {e}")
            return

        if distance_m is None:
            self._set_ais_error(f"❌ {msg}")
            return

        # ⑥ 成功 — 更新距离显示
        self.distance_m = distance_m
        self.laser_distance_label.setText(self._format_distance(distance_m))
        # 同时更新顶栏的 AIS 距离显示
        if hasattr(self, 'camera_params') and 'AIS距离' in self.camera_params:
            self.camera_params['AIS距离'].setText(self._format_distance(distance_m))
            
        self.ais_result_label.setText(
            f"✅ 距离: {distance_m:.1f} m\n{msg}"
        )
        self.ais_result_label.setStyleSheet("color:#1e7e34; font-size:9pt; font-weight: bold;")

        # ⑦ 同步到线程
        if is_video:
            # 视频模式：同步 MMSI 和 AIS Reader，并强制锚定基准时间（如果还没锚定）
            self.video_thread.target_mmsi = mmsi
            self.video_thread.ais_reader = self._ais_reader
            self.status_label.setText(f"✅ 已确认目标 {mmsi}，正在同步视频 AIS...")
            # 标记为锁定追踪状态
            self._ais_tracking_active = True
        else:
            # 图片模式：保存 MMSI 和 AIS Reader，供后续检测使用
            self._target_mmsi = mmsi
            self.status_label.setText(f"✅ 已同步 AIS 距离: {distance_m:.1f}m，请点击下方按钮开始检测")
            # 标记追踪激活，以便后续自动刷新
            self._ais_tracking_active = True


    def _on_mmsi_input_changed(self, text):
        """MMSI 输入框内容变化回调：自动触发距离更新 (极致防御版，杜绝闪退)"""
        try:
            # 1. 安全同步视频线程中的 MMSI
            # 使用 getattr 避免直接访问可能不存在或已被销毁的对象
            v_thread = getattr(self, 'video_thread', None)
            if v_thread and hasattr(v_thread, 'isRunning'):
                # 只有线程正在运行才同步，且需要保证此时对象未被 Python 垃圾回收
                try:
                    if v_thread.isRunning():
                        v_thread.target_mmsi = text.strip()
                        v_thread.ais_reader = getattr(self, '_ais_reader', None)

                except (RuntimeError, AttributeError):
                    pass # 这里的 RuntimeError 通常代表 C++ 对象已被销毁
            
            # 2. 尝试自动计算当前画面的距离
            self._auto_update_ais_distance()

            # 3. 实时验证 MMSI 是否在库中
            m_text = text.strip()
            if not m_text:
                self.ais_mmsi_status.setText("等待输入...")
                self.ais_mmsi_status.setStyleSheet("color:#718096; font-size:9pt;")
            elif getattr(self, '_ais_reader', None) and self._ais_reader.is_loaded:
                # 检查输入是否在索引中 (需要确保类型一致，MMSI 在索引中通常是字符串)
                if m_text in self._ais_reader.mmsi_index or (m_text.isdigit() and int(m_text) in self._ais_reader.mmsi_index):
                    self.ais_mmsi_status.setText("✅ 目标在库中")
                    self.ais_mmsi_status.setStyleSheet("color:#28a745; font-size:9pt; font-weight:bold;")
                else:
                    self.ais_mmsi_status.setText("❌ 库中无此 MMSI")
                    self.ais_mmsi_status.setStyleSheet("color:#dc3545; font-size:9pt; font-weight:bold;")
            else:
                self.ais_mmsi_status.setText("⚠️ 请先加载数据文件")
                self.ais_mmsi_status.setStyleSheet("color:#ed8936; font-size:9pt;")

            # 如果手动清空了 MMSI，取消追踪锁定
            if not m_text:
                self._ais_tracking_active = False
        except Exception:
            # 极致兜底：输入框逻辑绝不允许导致主程序由于任何未知异常而闪退
            pass

    def _auto_update_ais_distance(self):
        """核心：根据当前画面时间和当前 MMSI，自动更新 AIS 距离"""
        try:
            # 1. 检查数据基础
            if not getattr(self, '_ais_reader', None) or not self._ais_reader.is_loaded:
                return
            
            mmsi = self.ais_mmsi_edit.text().strip()
            if not mmsi or len(mmsi) < 5: 
                return
                
            # 2. 检查时间显示标签
            if not hasattr(self, 'img_timestamp_label'):
                return
            ts_str = self.img_timestamp_label.text().strip()
            if not ts_str or ts_str == "--":
                return
                
            # 3. 执行计算 (静默运行)
            from datetime import datetime
            
            # ── 预处理增强：自动修复日期与时间间缺失空格的情况 (例如 2026-03-2516:14:15) ──
            import re
            # 更通用的正则：日期部分 (4-2-2 或 4-1-1) 紧跟时间部分 (2:2:2)
            if re.match(r"^\d{4}[-\./]\d{1,2}[-\./]\d{1,2}\d{1,2}:\d{1,2}", ts_str):
                # 在日期和时间之间插入缺失的空格
                match = re.search(r"(\d{4}[-\./]\d{1,2}[-\./]\d{1,2})(\d{1,2}:)", ts_str)
                if match:
                    ts_str = match.group(1) + " " + ts_str[len(match.group(1)):]

            target_time_ms = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y%m%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(ts_str, fmt)
                    target_time_ms = dt.timestamp() * 1000.0
                    break
                except ValueError: continue
            
            if target_time_ms:
                distance_m, msg = self._ais_reader.get_interpolated_distance_at_time(
                    mmsi, target_time_ms, max_time_diff_ms=300000
                )
                if distance_m:
                    # ── 基本状态同步 ──
                    self.distance_m = distance_m
                    if hasattr(self, 'laser_distance_label'):
                        self.laser_distance_label.setText(self._format_distance(distance_m))
                    if hasattr(self, 'ais_result_label'):
                        status_msg = "✅ 距离: {:.1f} m (动态同步中)".format(distance_m)
                        self.ais_result_label.setText(status_msg)
                        self.ais_result_label.setStyleSheet("color:#1e7e34; font-size:9pt; font-weight: bold;")

                    # ── 核心逻辑：通知用户距离已更新 ──
                    if getattr(self, '_ais_tracking_active', False):
                        if self.current_image_path:
                             # self._detect_with_distance(self.current_image_path, distance_m) # 移除自动触发，改为手动
                             self.status_label.setText(f"✅ [AIS数据就绪] 点击下方「执行综合测量」即可获取高度结论")
                else:
                    # ── 错误反馈：明确告知用户为何无法同步 (针对 16:14 等缺失数据的情况) ──
                    self.distance_m = 0
                    if hasattr(self, 'ais_result_label'):
                        self.ais_result_label.setText(f"❌ {msg}")
                        self.ais_result_label.setStyleSheet("color:#dc3545; font-size:9pt; font-weight: bold;")
        except Exception as e:
            print(f"AIS 自动更新失败: {e}")

    def _set_ais_error(self, msg):
        """在框二显示 AIS 错误信息"""
        self.ais_result_label.setText(msg)
        self.ais_result_label.setStyleSheet("color:#dc3545; font-size:9pt; font-weight:bold;")

    def _on_main_measure_clicked(self):
        """用户独立控制：点击触发最终的综合测量与高度计算"""
        if not self.current_image_path:
            self.status_label.setText("⚠ 请在「图片模式」或暂停视频时执行测量")
            return

        # 确定使用的距离来源
        use_dist = 0
        source_name = "未获得有效距离"
        
        # 1. 如果 AIS 锁定且有值 -> 优先用 AIS
        if getattr(self, '_ais_tracking_active', False) and getattr(self, 'distance_m', 0) > 0:
            use_dist = self.distance_m
            source_name = "AIS 同步距离"
        # 2. 否则尝试使用图中识别到的激光/OCR 距离
        else:
            # 兼容逻辑：如果没有 AIS 同步，回退到图中获取的激光距离
            use_dist = self._extracted_params.get('laser_distance', 0)
            source_name = "图中激光距离"

        if use_dist <= 0:
             self.status_label.setText("❌ 无法测量：当前缺乏有效距离 (AIS 未同步且图中无激光数值)")
             return
             
        self.status_label.setText(f"🚀 正在使用【{source_name}】{use_dist:.1f}m 重计算高度及展示结论...")
        
        # ── 持久化：更新全局距离并激活“自动刷新”锁 ──
        self.distance_m = use_dist
        self._image_measurement_active = True
        
        self._detect_with_distance(self.current_image_path, use_dist)

    def _detect_with_distance(self, file_path, distance_m):
        """Phase-2: 带AIS距离重新运行完整检测，更新船舶结果面板"""
        try:
            img = cv2.imread(file_path)
            if img is None:
                return

            original_sr  = self.detector.use_super_resolution
            original_opt = self.detector.use_optical_flow
            original_enh = self.detector.use_image_enhancement
            self.detector.use_super_resolution  = self.enable_features.get('sr', False)
            self.detector.use_optical_flow      = self.enable_features.get('optical', False)
            self.detector.use_image_enhancement = self.enable_features.get('enhancement', False)
            
            # 新增：传递具体的子选项
            self.detector.sr_methods = self.enable_features.get('sr_methods', [])
            self.detector.sr_scale = self.enable_features.get('sr_scale', 2.0)
            self.detector.enhancement_methods = self.enable_features.get('enhancement_methods', [])
            self.detector.optical_methods = self.enable_features.get('optical_methods', [])

            try:
                # 正确处理手动覆盖逻辑
                if hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked():
                    m_params = self.manual_params
                else:
                    m_params = self._extracted_params if hasattr(self, '_extracted_params') else {}
                    
                # 使用提取参数或手动参数 + AIS距离
                # 如果没有有效距离，尝试使用AIS进行插值（先插值再检测）
                use_distance = distance_m
                if not use_distance or use_distance <= 0:
                    if hasattr(self, '_ais_reader') and self._ais_reader and hasattr(self, '_target_mmsi') and self._target_mmsi:
                        # 从m_params中尝试获取时间戳进行AIS插值
                        ocr_timestamp = m_params.get('timestamp') if m_params else None
                        if ocr_timestamp:
                            try:
                                from datetime import datetime
                                for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y%m%d %H:%M:%S", "%Y%m%d%H%M%S"):
                                    try:
                                        dt = datetime.strptime(str(ocr_timestamp), fmt)
                                        target_time_ms = dt.timestamp() * 1000.0
                                        ais_dist, ais_msg = self._ais_reader.get_interpolated_distance_at_time(
                                            self._target_mmsi, target_time_ms, max_time_diff_ms=300000
                                        )
                                        if ais_dist is not None:
                                            use_distance = ais_dist
                                            print(f"[AIS插值] 使用时间戳 {ocr_timestamp} 插值计算距离: {ais_dist:.1f}m")
                                            break
                                    except ValueError:
                                        continue
                            except Exception as e:
                                print(f"[AIS插值] 时间戳解析失败: {e}")

                # 先插值AIS距离，再执行检测（确保AIS距离立即生效）
                final_distance = use_distance if use_distance and use_distance > 0 else None

                img_draw, ships_info, params = self.detector.detect_ships(
                    img, final_distance,
                    manual_params=m_params
                )
            finally:
                self.detector.use_super_resolution  = original_sr
                self.detector.use_optical_flow      = original_opt
                self.detector.use_image_enhancement = original_enh

            self.show_frame(img_draw)
            self.update_camera_params(params)
            self.update_ships_info(ships_info)
            self._update_error_panel(ships_info)
            self._add_measurement_record(ships_info, params)
            self.status_label.setText(f"✅ 检测完成：检测到 {len(ships_info)} 艘船舶")

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_label.setText("检测出错")
            self.ships_result_text.setText(f"错误：{str(e)}")



    def _create_hardware_control_card(self):
        """创建硬件接口控制卡片"""
        group = QGroupBox("硬件接口")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                border: 1px solid #27ae60;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #f0f8f0;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #27ae60;
            }
        """)
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 15, 10, 10)
        layout.setSpacing(6)

        # 硬件使能开关
        self.hardware_enable_checkbox = QCheckBox("启用硬件接口")
        self.hardware_enable_checkbox.setStyleSheet("font-weight: bold; color: #27ae60;")
        self.hardware_enable_checkbox.stateChanged.connect(self._on_hardware_enable_changed)
        layout.addWidget(self.hardware_enable_checkbox, 0, 0, 1, 3)

        # 激光测距仪、云台控制、相机参数 - 放在一行
        # 激光测距
        self.hardware_laser_checkbox = QCheckBox("激光")
        self.hardware_laser_checkbox.setStyleSheet("font-size: 9pt;")
        self.hardware_laser_checkbox.setEnabled(False)
        self.hardware_laser_checkbox.stateChanged.connect(self._on_hardware_checkbox_changed)
        layout.addWidget(self.hardware_laser_checkbox, 1, 0)

        # 云台控制
        self.hardware_ptz_checkbox = QCheckBox("云台")
        self.hardware_ptz_checkbox.setStyleSheet("font-size: 9pt;")
        self.hardware_ptz_checkbox.setEnabled(False)
        self.hardware_ptz_checkbox.stateChanged.connect(self._on_hardware_checkbox_changed)
        layout.addWidget(self.hardware_ptz_checkbox, 1, 1)

        # 相机参数
        self.hardware_camera_checkbox = QCheckBox("相机")
        self.hardware_camera_checkbox.setStyleSheet("font-size: 9pt;")
        self.hardware_camera_checkbox.setEnabled(False)
        self.hardware_camera_checkbox.stateChanged.connect(self._on_hardware_checkbox_changed)
        layout.addWidget(self.hardware_camera_checkbox, 1, 2)

        # ===== 硬件参数配置区域（默认隐藏）=====
        self.hardware_config_widget = QWidget()
        config_layout = QGridLayout(self.hardware_config_widget)
        config_layout.setContentsMargins(0, 5, 0, 0)
        config_layout.setSpacing(6)

        # 激光测距仪配置
        laser_config_label = QLabel("激光配置:")
        laser_config_label.setStyleSheet("font-size: 9pt; color: #555;")
        config_layout.addWidget(laser_config_label, 0, 0)

        self.hardware_laser_interface_combo = QComboBox()
        self.hardware_laser_interface_combo.addItems(["串口", "网络", "模拟"])
        self.hardware_laser_interface_combo.setStyleSheet("font-size: 8pt;")
        self.hardware_laser_interface_combo.setFixedWidth(100)
        config_layout.addWidget(self.hardware_laser_interface_combo, 0, 1)

        self.hardware_laser_port_edit = QLineEdit()
        self.hardware_laser_port_edit.setPlaceholderText("COM1")
        self.hardware_laser_port_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_laser_port_edit.setFixedWidth(120)
        config_layout.addWidget(self.hardware_laser_port_edit, 0, 2)

        self.hardware_laser_baudrate_combo = QComboBox()
        self.hardware_laser_baudrate_combo.addItems(["9600", "19200", "38400", "57600", "115200"])
        self.hardware_laser_baudrate_combo.setCurrentText("9600")
        self.hardware_laser_baudrate_combo.setStyleSheet("font-size: 8pt;")
        self.hardware_laser_baudrate_combo.setFixedWidth(100)
        config_layout.addWidget(self.hardware_laser_baudrate_combo, 0, 3)

        self.hardware_laser_ip_edit = QLineEdit()
        self.hardware_laser_ip_edit.setPlaceholderText("192.168.1.100")
        self.hardware_laser_ip_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_laser_ip_edit.setFixedWidth(140)
        self.hardware_laser_ip_edit.hide()
        config_layout.addWidget(self.hardware_laser_ip_edit, 0, 4)

        self.hardware_laser_netport_edit = QLineEdit()
        self.hardware_laser_netport_edit.setPlaceholderText("端口")
        self.hardware_laser_netport_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_laser_netport_edit.setFixedWidth(80)
        self.hardware_laser_netport_edit.hide()
        config_layout.addWidget(self.hardware_laser_netport_edit, 0, 5)

        # 云台控制器配置
        ptz_config_label = QLabel("云台配置:")
        ptz_config_label.setStyleSheet("font-size: 8pt; color: #555;")
        config_layout.addWidget(ptz_config_label, 1, 0)

        self.hardware_ptz_interface_combo = QComboBox()
        self.hardware_ptz_interface_combo.addItems(["串口", "网络", "模拟"])
        self.hardware_ptz_interface_combo.setStyleSheet("font-size: 8pt;")
        self.hardware_ptz_interface_combo.setFixedWidth(100)
        config_layout.addWidget(self.hardware_ptz_interface_combo, 1, 1)

        self.hardware_ptz_port_edit = QLineEdit()
        self.hardware_ptz_port_edit.setPlaceholderText("COM2")
        self.hardware_ptz_port_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_ptz_port_edit.setFixedWidth(120)
        config_layout.addWidget(self.hardware_ptz_port_edit, 1, 2)

        self.hardware_ptz_baudrate_combo = QComboBox()
        self.hardware_ptz_baudrate_combo.addItems(["2400", "4800", "9600", "19200", "38400"])
        self.hardware_ptz_baudrate_combo.setCurrentText("2400")
        self.hardware_ptz_baudrate_combo.setStyleSheet("font-size: 8pt;")
        self.hardware_ptz_baudrate_combo.setFixedWidth(100)
        config_layout.addWidget(self.hardware_ptz_baudrate_combo, 1, 3)

        self.hardware_ptz_ip_edit = QLineEdit()
        self.hardware_ptz_ip_edit.setPlaceholderText("192.168.1.101")
        self.hardware_ptz_ip_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_ptz_ip_edit.setFixedWidth(140)
        self.hardware_ptz_ip_edit.hide()
        config_layout.addWidget(self.hardware_ptz_ip_edit, 1, 4)

        self.hardware_ptz_netport_edit = QLineEdit()
        self.hardware_ptz_netport_edit.setPlaceholderText("端口")
        self.hardware_ptz_netport_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_ptz_netport_edit.setFixedWidth(80)
        self.hardware_ptz_netport_edit.hide()
        config_layout.addWidget(self.hardware_ptz_netport_edit, 1, 5)

        # 相机配置
        camera_config_label = QLabel("相机配置:")
        camera_config_label.setStyleSheet("font-size: 8pt; color: #555;")
        config_layout.addWidget(camera_config_label, 2, 0)

        self.hardware_camera_interface_combo = QComboBox()
        self.hardware_camera_interface_combo.addItems(["GigE", "USB", "模拟"])
        self.hardware_camera_interface_combo.setStyleSheet("font-size: 8pt;")
        self.hardware_camera_interface_combo.setFixedWidth(100)
        config_layout.addWidget(self.hardware_camera_interface_combo, 2, 1)

        self.hardware_camera_ip_edit = QLineEdit()
        self.hardware_camera_ip_edit.setPlaceholderText("192.168.1.100")
        self.hardware_camera_ip_edit.setStyleSheet("font-size: 8pt; padding: 2px;")
        self.hardware_camera_ip_edit.setFixedWidth(140)
        self.hardware_camera_ip_edit.hide()
        config_layout.addWidget(self.hardware_camera_ip_edit, 2, 2)

        self.hardware_camera_id_combo = QComboBox()
        self.hardware_camera_id_combo.addItems(["0", "1", "2", "3"])
        self.hardware_camera_id_combo.setStyleSheet("font-size: 8pt;")
        self.hardware_camera_id_combo.setFixedWidth(80)
        self.hardware_camera_id_combo.hide()
        config_layout.addWidget(self.hardware_camera_id_combo, 2, 2)

        # 连接按钮
        self.hardware_connect_btn = QPushButton("连接硬件")
        self.hardware_connect_btn.setStyleSheet("""
            QPushButton {
                background-color: #27ae60;
                color: white;
                border: none;
                border-radius: 4px;
                font-weight: bold;
                padding: 4px 12px;
            }
            QPushButton:hover {
                background-color: #219a52;
            }
        """)
        self.hardware_connect_btn.setEnabled(False)
        self.hardware_connect_btn.clicked.connect(self._on_hardware_connect_clicked)
        config_layout.addWidget(self.hardware_connect_btn, 2, 4, 1, 2)

        # 隐藏配置区域
        self.hardware_config_widget.hide()
        layout.addWidget(self.hardware_config_widget, 2, 0, 1, 6)

        # 连接接口类型变化信号
        self.hardware_laser_interface_combo.currentTextChanged.connect(self._on_laser_interface_changed)
        self.hardware_ptz_interface_combo.currentTextChanged.connect(self._on_ptz_interface_changed)
        self.hardware_camera_interface_combo.currentTextChanged.connect(self._on_camera_interface_changed)

        return group

    def _on_hardware_enable_changed(self, state):
        """硬件使能开关变化"""
        self.use_hardware = (state == 2)  # 2 = Qt.Checked

        # 启用/禁用各硬件复选框
        self.hardware_laser_checkbox.setEnabled(self.use_hardware)
        self.hardware_ptz_checkbox.setEnabled(self.use_hardware)
        self.hardware_camera_checkbox.setEnabled(self.use_hardware)

        # 显示/隐藏配置参数区域
        if self.use_hardware:
            self.hardware_config_widget.show()
            self.hardware_connect_btn.setEnabled(True)
        else:
            self.hardware_config_widget.hide()
            self.hardware_connect_btn.setEnabled(False)
            # 禁用硬件时断开连接
            self._disconnect_hardware()

    def _on_hardware_checkbox_changed(self):
        """硬件复选框变化 - 选择要使用的硬件"""
        if not self.use_hardware:
            return

        # 只更新硬件管理器的使能状态，不自动连接
        # 用户需要点击"连接硬件"按钮才真正连接
        self.hardware_manager.enable_hardware(HardwareType.LASER_RANGEFINDER, self.hardware_laser_checkbox.isChecked() and self.use_hardware)
        self.hardware_manager.enable_hardware(HardwareType.PTZ_CONTROLLER, self.hardware_ptz_checkbox.isChecked() and self.use_hardware)
        self.hardware_manager.enable_hardware(HardwareType.CAMERA, self.hardware_camera_checkbox.isChecked() and self.use_hardware)

    def _connect_hardware(self):
        """连接硬件设备（使用配置参数）"""
        # 更新各硬件的启用状态并连接
        laser_enabled = self.hardware_laser_checkbox.isChecked()
        ptz_enabled = self.hardware_ptz_checkbox.isChecked()
        camera_enabled = self.hardware_camera_checkbox.isChecked()

        self.hardware_manager.enable_hardware(HardwareType.LASER_RANGEFINDER, laser_enabled)
        self.hardware_manager.enable_hardware(HardwareType.PTZ_CONTROLLER, ptz_enabled)
        self.hardware_manager.enable_hardware(HardwareType.CAMERA, camera_enabled)

        # 读取激光测距仪配置
        laser_interface = self.hardware_laser_interface_combo.currentText()
        if laser_interface == "串口":
            laser_port = self.hardware_laser_port_edit.text() or "COM1"
            laser_baudrate = int(self.hardware_laser_baudrate_combo.currentText())
            if laser_enabled:
                self.hardware_manager.connect_hardware(
                    HardwareType.LASER_RANGEFINDER,
                    interface_type="serial",
                    port=laser_port,
                    baudrate=laser_baudrate
                )
        elif laser_interface == "网络":
            laser_host = self.hardware_laser_ip_edit.text() or "192.168.1.100"
            laser_port = int(self.hardware_laser_netport_edit.text() or "9000")
            if laser_enabled:
                self.hardware_manager.connect_hardware(
                    HardwareType.LASER_RANGEFINDER,
                    interface_type="network",
                    host=laser_host,
                    port=laser_port
                )
        else:  # 模拟
            if laser_enabled:
                self.hardware_manager.connect_hardware(HardwareType.LASER_RANGEFINDER, interface_type="simulated")

        # 读取云台控制器配置
        ptz_interface = self.hardware_ptz_interface_combo.currentText()
        if ptz_interface == "串口":
            ptz_port = self.hardware_ptz_port_edit.text() or "COM2"
            ptz_baudrate = int(self.hardware_ptz_baudrate_combo.currentText())
            if ptz_enabled:
                self.hardware_manager.connect_hardware(
                    HardwareType.PTZ_CONTROLLER,
                    interface_type="serial",
                    port=ptz_port,
                    baudrate=ptz_baudrate
                )
        elif ptz_interface == "网络":
            ptz_host = self.hardware_ptz_ip_edit.text() or "192.168.1.101"
            ptz_port = int(self.hardware_ptz_netport_edit.text() or "9001")
            if ptz_enabled:
                self.hardware_manager.connect_hardware(
                    HardwareType.PTZ_CONTROLLER,
                    interface_type="network",
                    host=ptz_host,
                    port=ptz_port
                )
        else:  # 模拟
            if ptz_enabled:
                self.hardware_manager.connect_hardware(HardwareType.PTZ_CONTROLLER, interface_type="simulated")

        # 读取相机配置
        camera_interface = self.hardware_camera_interface_combo.currentText()
        if camera_interface == "GigE":
            camera_ip = self.hardware_camera_ip_edit.text() or "192.168.1.100"
            if camera_enabled:
                self.hardware_manager.connect_hardware(
                    HardwareType.CAMERA,
                    interface_type="gige",
                    camera_ip=camera_ip
                )
        elif camera_interface == "USB":
            camera_id = int(self.hardware_camera_id_combo.currentText())
            if camera_enabled:
                self.hardware_manager.connect_hardware(
                    HardwareType.CAMERA,
                    interface_type="usb",
                    camera_id=camera_id
                )
        else:  # 模拟
            if camera_enabled:
                self.hardware_manager.connect_hardware(HardwareType.CAMERA, interface_type="simulated")

        print(f"[UI] 硬件已连接: 激光={laser_interface}({laser_enabled}), 云台={ptz_interface}({ptz_enabled}), 相机={camera_interface}({camera_enabled})")

    def _disconnect_hardware(self):
        """断开硬件设备"""
        self.hardware_manager.disconnect_all()
        print("[UI] 硬件已断开")

    def _on_laser_interface_changed(self, interface_type):
        """激光接口类型变化"""
        if interface_type == "串口":
            self.hardware_laser_port_edit.show()
            self.hardware_laser_baudrate_combo.show()
            self.hardware_laser_ip_edit.hide()
            self.hardware_laser_netport_edit.hide()
        elif interface_type == "网络":
            self.hardware_laser_port_edit.hide()
            self.hardware_laser_baudrate_combo.hide()
            self.hardware_laser_ip_edit.show()
            self.hardware_laser_netport_edit.show()
        else:  # 模拟
            self.hardware_laser_port_edit.hide()
            self.hardware_laser_baudrate_combo.hide()
            self.hardware_laser_ip_edit.hide()
            self.hardware_laser_netport_edit.hide()

    def _on_ptz_interface_changed(self, interface_type):
        """云台接口类型变化"""
        if interface_type == "串口":
            self.hardware_ptz_port_edit.show()
            self.hardware_ptz_baudrate_combo.show()
            self.hardware_ptz_ip_edit.hide()
            self.hardware_ptz_netport_edit.hide()
        elif interface_type == "网络":
            self.hardware_ptz_port_edit.hide()
            self.hardware_ptz_baudrate_combo.hide()
            self.hardware_ptz_ip_edit.show()
            self.hardware_ptz_netport_edit.show()
        else:  # 模拟
            self.hardware_ptz_port_edit.hide()
            self.hardware_ptz_baudrate_combo.hide()
            self.hardware_ptz_ip_edit.hide()
            self.hardware_ptz_netport_edit.hide()

    def _on_camera_interface_changed(self, interface_type):
        """相机接口类型变化"""
        if interface_type == "GigE":
            self.hardware_camera_ip_edit.show()
            self.hardware_camera_id_combo.hide()
        elif interface_type == "USB":
            self.hardware_camera_ip_edit.hide()
            self.hardware_camera_id_combo.show()
        else:  # 模拟
            self.hardware_camera_ip_edit.hide()
            self.hardware_camera_id_combo.hide()

    def _on_hardware_connect_clicked(self):
        """连接按钮点击事件"""
        self._connect_hardware()

    def _create_ships_result_card(self):
        """创建船舶检测结果卡片"""
        group = QGroupBox("船舶检测结果")
        group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                border: 1px solid #28a745;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #f8f9fa;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #1e7e34;
            }
        """)

        layout = QVBoxLayout(group)
        layout.setContentsMargins(10, 12, 10, 10)
        layout.setSpacing(6)

        # 船舶检测结果文本（更大）
        self.ships_result_text = QTextEdit()
        self.ships_result_text.setReadOnly(True)
        self.ships_result_text.setStyleSheet("""
            QTextEdit {
                border: 1px solid #c3dafe;
                border-radius: 4px;
                padding: 8px;
                font-size: 10pt;
                background-color: white;
                color: #1a365d;
                line-height: 1.4;
            }
        """)
        self.ships_result_text.setMinimumHeight(450)  # 调整高度
        self.ships_result_text.setText("等待检测...")
        layout.addWidget(self.ships_result_text)

        return group


    def _create_error_tab(self):
        """创建误差修正选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        self.error_panel = ErrorCorrectionPanel()
        self.error_panel.setMinimumHeight(500)  # 增大高度
        layout.addWidget(self.error_panel)

        return tab

    def _create_features_tab(self):
        """创建增强功能控制选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(12)

        # 使用滚动区域，以便在小屏幕上也能显示完整内容
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none;")

        scroll_content = QWidget()
        scroll_content.setMinimumWidth(800)
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(12)

        # 功能控制组 - 超分辨率
        sr_group = QGroupBox("超分辨率重建")
        sr_group.setMinimumHeight(160)
        sr_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        sr_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                border: 1px solid #4a90d9;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #f8f9fa;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #2c5282;
            }
        """)
        sr_layout = QVBoxLayout(sr_group)
        sr_layout.setContentsMargins(12, 12, 12, 12)
        sr_layout.setSpacing(8)

        # 超分辨率 - 拆分成三个独立选项
        self.sr_bicubic_checkbox = QCheckBox("双三次插值 (Bicubic)")
        self.sr_bicubic_checkbox.toggled.connect(lambda: self._toggle_feature_sr())
        sr_layout.addWidget(self.sr_bicubic_checkbox)

        sr_scale_row1 = QHBoxLayout()
        sr_scale_row1.addWidget(QLabel("  倍数:"))
        self.sr_scale_combo = QComboBox()
        self.sr_scale_combo.addItems(["1.5x", "2.0x", "2.5x", "3.0x"])
        self.sr_scale_combo.setCurrentIndex(1)
        self.sr_scale_combo.setEnabled(False)
        self.sr_scale_combo.currentIndexChanged.connect(lambda: self._toggle_feature_sr())
        sr_scale_row1.addWidget(self.sr_scale_combo)
        sr_scale_row1.addStretch()
        sr_layout.addLayout(sr_scale_row1)

        self.sr_lanczos_checkbox = QCheckBox("Lanczos插值")
        self.sr_lanczos_checkbox.toggled.connect(lambda: self._toggle_feature_sr())
        sr_layout.addWidget(self.sr_lanczos_checkbox)

        self.sr_inter_area_checkbox = QCheckBox("区域插值 (Inter Area)")
        self.sr_inter_area_checkbox.toggled.connect(lambda: self._toggle_feature_sr())
        sr_layout.addWidget(self.sr_inter_area_checkbox)

        # 保存原来的复选框引用（保持兼容性）
        self.sr_checkbox = self.sr_bicubic_checkbox
        self.sr_method_combo = self.sr_scale_combo

        # 将超分辨率组添加到滚动区域
        scroll_layout.addWidget(sr_group)

        # 功能控制组 - 光流法
        optical_group = QGroupBox("光流法边缘优化")
        optical_group.setMinimumHeight(160)
        optical_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        optical_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                border: 1px solid #4a90d9;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #f8f9fa;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #2c5282;
            }
        """)
        optical_layout = QVBoxLayout(optical_group)
        optical_layout.setContentsMargins(12, 12, 12, 12)
        optical_layout.setSpacing(8)

        # 光流法 - 拆分成两个选项
        self.optical_lk_checkbox = QCheckBox("Lucas-Kanade 方法")
        self.optical_lk_checkbox.toggled.connect(self._toggle_feature_optical)
        optical_layout.addWidget(self.optical_lk_checkbox)

        self.optical_farneback_checkbox = QCheckBox("Farneback 方法")
        self.optical_farneback_checkbox.toggled.connect(self._toggle_feature_optical)
        optical_layout.addWidget(self.optical_farneback_checkbox)

        # 保存原来的复选框引用
        self.optical_checkbox = self.optical_lk_checkbox
        self.optical_method_combo = QComboBox()
        self.optical_method_combo.addItems(["lucas_kanade", "farneback"])
        self.optical_method_combo.setVisible(False)

        # 将光流法组添加到滚动区域
        scroll_layout.addWidget(optical_group)

        # 功能控制组 - 图像增强
        enhancement_group = QGroupBox("图像增强处理")
        enhancement_group.setMinimumHeight(250)
        enhancement_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        enhancement_group.setStyleSheet("""
            QGroupBox {
                font-weight: bold;
                font-size: 10pt;
                border: 1px solid #4a90d9;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
                background-color: #f8f9fa;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
                color: #2c5282;
            }
        """)
        enhancement_layout = QVBoxLayout(enhancement_group)
        enhancement_layout.setContentsMargins(12, 12, 12, 12)
        enhancement_layout.setSpacing(8)

        # 图像增强 - 拆分成三个独立选项
        self.enhancement_checkbox = QCheckBox("启用图像增强")
        self.enhancement_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.enhancement_checkbox)

        self.dehaze_checkbox = QCheckBox("  去雾 (Dehaze)")
        self.dehaze_checkbox.setEnabled(False)
        self.dehaze_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.dehaze_checkbox)

        self.denoise_checkbox = QCheckBox("  降噪 (Denoise)")
        self.denoise_checkbox.setEnabled(False)
        self.denoise_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.denoise_checkbox)

        self.sharpen_checkbox = QCheckBox("  锐化 (Sharpen)")
        self.sharpen_checkbox.setEnabled(False)
        self.sharpen_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.sharpen_checkbox)

        self.clahe_checkbox = QCheckBox("  自适应对比度 (CLAHE)")
        self.clahe_checkbox.setEnabled(False)
        self.clahe_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.clahe_checkbox)

        scroll_layout.addWidget(enhancement_group)

        # 功能状态显示
        self.feature_panel = EnhancedDisplayPanel()
        scroll_layout.addWidget(self.feature_panel)

        scroll_layout.addStretch()

        # 将滚动区域添加到tab
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        return tab

    def _apply_manual_params(self):
        """旧方法保留兼容性 — 在新的两步流程中不再需要手动应用参数。
        参数现在由框一自动提取（Phase-1），距离由框二AIS计算（Phase-2）。"""
        pass

    def _clear_manual_params(self, checked=False, update_status_text=True):
        """旧方法保留兼容性 — 重置AIS距离标记。"""
        self.distance_m = 0
        if hasattr(self, 'laser_distance_label'):
            self.laser_distance_label.setText("--")
        self.manual_params = {}
        self._extracted_params = {}


    def _create_history_tab(self):
        """创建测量历史选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        self.history_panel = MeasurementHistoryPanel()
        self.history_panel.setMinimumHeight(600)  # 增大高度
        layout.addWidget(self.history_panel)

        return tab

    def _create_database_tab(self):
        """创建数据库查询选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        # --- 1. 搜索控制区 ---
        search_group = QGroupBox("查询条件")
        search_layout = QGridLayout(search_group)

        # 第一行：时间范围
        search_layout.addWidget(QLabel("开始时间:"), 0, 0)
        self.db_start_time = QDateTimeEdit()
        self.db_start_time.setCalendarPopup(True)
        self.db_start_time.setDateTime(QDateTime.currentDateTime().addDays(-7))
        self.db_start_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        search_layout.addWidget(self.db_start_time, 0, 1)

        search_layout.addWidget(QLabel("结束时间:"), 0, 2)
        self.db_end_time = QDateTimeEdit()
        self.db_end_time.setCalendarPopup(True)
        self.db_end_time.setDateTime(QDateTime.currentDateTime())
        self.db_end_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        search_layout.addWidget(self.db_end_time, 0, 3)

        # 第二行：高度范围 & 数据类型 (新增)
        search_layout.addWidget(QLabel("最小高度:"), 1, 0)
        self.db_min_height = QLineEdit()
        self.db_min_height.setPlaceholderText("例如: 10.0")
        search_layout.addWidget(self.db_min_height, 1, 1)

        search_layout.addWidget(QLabel("最大高度:"), 1, 2)
        self.db_max_height = QLineEdit()
        self.db_max_height.setPlaceholderText("例如: 50.0")
        search_layout.addWidget(self.db_max_height, 1, 3)

        # 新增：数据类型筛选
        search_layout.addWidget(QLabel("数据类型:"), 2, 0)
        self.db_source_type_combo = QComboBox()
        self.db_source_type_combo.addItems(["全部", "从图片截取", "从视频截取"])
        search_layout.addWidget(self.db_source_type_combo, 2, 1, 1, 3)  # 跨3列

        # 第三行：按钮组 (新增删除和批量删除)
        self.db_search_btn = QPushButton("查询")
        self.db_search_btn.clicked.connect(self._on_database_search)
        search_layout.addWidget(self.db_search_btn, 3, 0)

        self.db_delete_btn = QPushButton("删除选中")
        self.db_delete_btn.setStyleSheet("background-color: #dc3545; color: white;")  # 红色警告样式
        self.db_delete_btn.clicked.connect(self._on_database_delete_selected)
        search_layout.addWidget(self.db_delete_btn, 3, 1)

        self.db_batch_delete_btn = QPushButton("批量删除(时间范围)")
        self.db_batch_delete_btn.setStyleSheet("background-color: #dc3545; color: white;")
        self.db_batch_delete_btn.clicked.connect(self._on_database_batch_delete)
        search_layout.addWidget(self.db_batch_delete_btn, 3, 2, 1, 2)  # 跨2列

        # 第四行：导出CSV按钮
        self.db_export_csv_btn = QPushButton("导出CSV")
        self.db_export_csv_btn.setStyleSheet("background-color: #28a745; color: white; font-weight: bold; padding: 8px;")
        self.db_export_csv_btn.clicked.connect(self._on_database_export_csv)
        search_layout.addWidget(self.db_export_csv_btn, 4, 0, 1, 4)  # 跨4列

        layout.addWidget(search_group)

        # --- 2. 结果显示区 ---
        self.db_table = QTableWidget()
        # 修改列数：增加一列“来源”
        self.db_table.setColumnCount(12)
        self.db_table.setHorizontalHeaderLabels([
            "ID", "来源", "时间", "MMSI","原始高度", "改正高度", "改正量",
            "置信度", "距离", "焦距", "水平角", "俯仰角"
        ])
        self.db_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.db_table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        # 设置表格属性
        horizontal_header = self.db_table.horizontalHeader()
        horizontal_header.setSectionResizeMode(QHeaderView.Interactive)
        self.db_table.setColumnWidth(0, 80)   # ID 列继续加宽一点
        self.db_table.setColumnWidth(1, 60)   # 来源
        
        # 绝对写死时间列和 MMSI 列的宽度
        self.db_table.setColumnWidth(2, 220)  # 时间 (加宽到 220，显示完整 yyyy-mm-dd hh:mm:ss)
        self.db_table.setColumnWidth(3, 150)  # MMSI (加宽到 150，显示完整 9 位号码)

        layout.addWidget(self.db_table)

        # --- 3. 复用定位按钮区 (新增) ---
        locate_layout = QHBoxLayout()
        self.db_locate_btn = QPushButton("复用定位")
        self.db_locate_btn.setStyleSheet("background-color: #17a2b8; color: white; font-weight: bold; padding: 8px;")
        self.db_locate_btn.clicked.connect(self._on_database_locate)
        self.db_locate_btn.setEnabled(False)  # 初始禁用，选中行后启用
        locate_layout.addWidget(self.db_locate_btn)
        locate_layout.addStretch()
        layout.addLayout(locate_layout)

        # 连接表格点击事件，用于启用定位按钮和记录当前选中行
        self.db_table.itemClicked.connect(self._on_db_table_clicked)

        return tab

    #3.22 12 01 改动，原功能存档
    """def _create_database_tab(self):
        #创建数据库查询选项卡
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        # 搜索控制区
        search_group = QGroupBox("查询条件")
        search_layout = QGridLayout(search_group)

        # 时间范围
        search_layout.addWidget(QLabel("开始时间:"), 0, 0)
        self.db_start_time = QDateTimeEdit()
        self.db_start_time.setCalendarPopup(True)
        self.db_start_time.setDateTime(QDateTime.currentDateTime().addDays(-7))
        self.db_start_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        search_layout.addWidget(self.db_start_time, 0, 1)

        search_layout.addWidget(QLabel("结束时间:"), 0, 2)
        self.db_end_time = QDateTimeEdit()
        self.db_end_time.setCalendarPopup(True)
        self.db_end_time.setDateTime(QDateTime.currentDateTime())
        self.db_end_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        search_layout.addWidget(self.db_end_time, 0, 3)

        # 高度范围
        search_layout.addWidget(QLabel("最小高度:"), 1, 0)
        self.db_min_height = QLineEdit()
        self.db_min_height.setPlaceholderText("例如: 10.0")
        search_layout.addWidget(self.db_min_height, 1, 1)

        search_layout.addWidget(QLabel("最大高度:"), 1, 2)
        self.db_max_height = QLineEdit()
        self.db_max_height.setPlaceholderText("例如: 50.0")
        search_layout.addWidget(self.db_max_height, 1, 3)

        # 查询按钮
        self.db_search_btn = QPushButton("查询")
        self.db_search_btn.clicked.connect(self._on_database_search)
        search_layout.addWidget(self.db_search_btn, 2, 0, 1, 4)

        layout.addWidget(search_group)

        # 结果显示区
        self.db_table = QTableWidget()
        self.db_table.setColumnCount(10)
        self.db_table.setHorizontalHeaderLabels([
            "ID", "时间", "原始高度", "改正高度", "改正量",
            "置信度", "激光距离", "焦距", "水平角", "俯仰角"
        ])
        self.db_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.db_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        #self.db_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        # 2. 获取水平表头对象
        horizontal_header = self.db_table.horizontalHeader()

        # 3. 关键修改：设置表头可交互（可点击、可拖动调整宽度）
        horizontal_header.setSectionResizeMode(QHeaderView.Interactive)

        # 4. 设置初始列宽（可选，为了美观）
        # ID列窄一点，时间列宽一点
        self.db_table.setColumnWidth(0, 50)  # ID
        self.db_table.setColumnWidth(1, 150)  # 时间 (加宽以显示完整时间)
        # 其他列使用默认宽度或根据内容自适应

        # 5. 启用滚动条（确保内容超出时可以滚动查看）
        self.db_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.db_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # --- 修改结束 ---

        layout.addWidget(self.db_table)

        return tab"""

    """def _create_database_tab(self):
        #创建数据库查询选项卡
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        # 搜索控制区 (保持不变)
        search_group = QGroupBox("查询条件")
        search_layout = QGridLayout(search_group)
        # ... (搜索控件的代码保持不变) ...
        layout.addWidget(search_group)

        # 结果显示区
        self.db_table = QTableWidget()
        self.db_table.setColumnCount(10)
        self.db_table.setHorizontalHeaderLabels([
            "ID", "时间", "原始高度", "改正高度", "改正量",
            "置信度", "激光距离", "焦距", "水平角", "俯仰角"
        ])

        # --- 修改开始 ---

        # 1. 设置选择行为
        self.db_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.db_table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        # 2. 获取水平表头对象
        horizontal_header = self.db_table.horizontalHeader()

        # 3. 关键修改：设置表头可交互（可点击、可拖动调整宽度）
        horizontal_header.setSectionResizeMode(QHeaderView.Interactive)

        # 4. 设置初始列宽（可选，为了美观）
        # ID列窄一点，时间列宽一点
        self.db_table.setColumnWidth(0, 50)  # ID
        self.db_table.setColumnWidth(1, 150)  # 时间 (加宽以显示完整时间)
        # 其他列使用默认宽度或根据内容自适应

        # 5. 启用滚动条（确保内容超出时可以滚动查看）
        self.db_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.db_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # --- 修改结束 ---

        layout.addWidget(self.db_table)

        return tab"""

    """def _on_database_search(self):
        #执行数据库查询
        try:
            start_time = self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
            end_time = self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")

            min_height = None
            if self.db_min_height.text():
                min_height = float(self.db_min_height.text())

            max_height = None
            if self.db_max_height.text():
                max_height = float(self.db_max_height.text())

            results = self.db_manager.search_measurements(
                start_time=start_time,
                end_time=end_time,
                min_height=min_height,
                max_height=max_height,
                limit=1000
            )

            # 更新表格显示
            self.db_table.setRowCount(len(results))
            for row_idx, record in enumerate(results):
                self.db_table.setItem(row_idx, 0, QTableWidgetItem(str(record['id'])))
                self.db_table.setItem(row_idx, 1, QTableWidgetItem(record['timestamp']))
                self.db_table.setItem(row_idx, 2, QTableWidgetItem(f"{record['raw_height']:.4f}"))
                self.db_table.setItem(row_idx, 3, QTableWidgetItem(f"{record['corrected_height']:.4f}"))
                self.db_table.setItem(row_idx, 4, QTableWidgetItem(f"{record['correction_amount']:+.4f}"))
                self.db_table.setItem(row_idx, 5, QTableWidgetItem(f"{record['confidence']:.2%}"))
                self.db_table.setItem(row_idx, 6, QTableWidgetItem(f"{record['laser_distance']:.1f}"))
                self.db_table.setItem(row_idx, 7, QTableWidgetItem(f"{record['focal_length_mm']:.1f}"))
                self.db_table.setItem(row_idx, 8, QTableWidgetItem(f"{record['pan_deg']:.2f}"))
                self.db_table.setItem(row_idx, 9, QTableWidgetItem(f"{record['tilt_deg']:.2f}"))

            self.status_label.setText(f"查询完成，共找到 {len(results)} 条记录")
        except Exception as e:
            print(f"数据库查询错误: {e}")
            self.status_label.setText("查询失败")"""

    #3.22 12 04 存档
    """def _on_database_search(self):
        #执行数据库查询
        try:
            start_time = self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
            end_time = self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")

            min_height = None
            if self.db_min_height.text():
                min_height = float(self.db_min_height.text())

            max_height = None
            if self.db_max_height.text():
                max_height = float(self.db_max_height.text())

            results = self.db_manager.search_measurements(
                start_time=start_time,
                end_time=end_time,
                min_height=min_height,
                max_height=max_height,
                limit=1000
            )

            # 更新表格显示
            self.db_table.setRowCount(len(results))
            for row_idx, record in enumerate(results):
                # 安全地格式化每个字段值
                self.db_table.setItem(row_idx, 0, QTableWidgetItem(str(record.get('id', '--'))))
                self.db_table.setItem(row_idx, 1, QTableWidgetItem(record.get('timestamp', '--')))

                # 处理原始高度
                raw_height = record.get('raw_height')
                raw_height_str = f"{raw_height:.4f}" if raw_height is not None else "--"
                self.db_table.setItem(row_idx, 2, QTableWidgetItem(raw_height_str))

                # 处理改正高度
                corrected_height = record.get('corrected_height')
                corrected_height_str = f"{corrected_height:.4f}" if corrected_height is not None else "--"
                self.db_table.setItem(row_idx, 3, QTableWidgetItem(corrected_height_str))

                # 处理改正量
                correction_amount = record.get('correction_amount')
                correction_str = f"{correction_amount:+.4f}" if correction_amount is not None else "--"
                self.db_table.setItem(row_idx, 4, QTableWidgetItem(correction_str))

                # 处理置信度
                confidence = record.get('confidence')
                confidence_str = f"{confidence:.2%}" if confidence is not None else "--"
                self.db_table.setItem(row_idx, 5, QTableWidgetItem(confidence_str))

                # 处理激光距离
                laser_distance = record.get('laser_distance')
                distance_str = f"{laser_distance:.1f}" if laser_distance is not None else "--"
                self.db_table.setItem(row_idx, 6, QTableWidgetItem(distance_str))

                # 处理焦距
                focal_length = record.get('focal_length_mm')
                focal_str = f"{focal_length:.1f}" if focal_length is not None else "--"
                self.db_table.setItem(row_idx, 7, QTableWidgetItem(focal_str))

                # 处理水平角
                pan_deg = record.get('pan_deg')
                pan_str = f"{pan_deg:.2f}" if pan_deg is not None else "--"
                self.db_table.setItem(row_idx, 8, QTableWidgetItem(pan_str))

                # 处理俯仰角
                tilt_deg = record.get('tilt_deg')
                tilt_str = f"{tilt_deg:.2f}" if tilt_deg is not None else "--"
                self.db_table.setItem(row_idx, 9, QTableWidgetItem(tilt_str))

            self.status_label.setText(f"查询完成，共找到 {len(results)} 条记录")
        except Exception as e:
            print(f"数据库查询错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.setText("查询失败")"""

    #3.22 12 12新添加
    def _on_database_search(self):
        """执行数据库查询"""
        try:
            start_time = self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
            end_time = self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")

            min_height = None
            if self.db_min_height.text():
                min_height = float(self.db_min_height.text())

            max_height = None
            if self.db_max_height.text():
                max_height = float(self.db_max_height.text())

            # 获取数据类型筛选条件
            source_type_text = self.db_source_type_combo.currentText()
            source_type_filter = None
            if source_type_text == "从图片截取":
                source_type_filter = 'image'
            elif source_type_text == "从视频截取":
                source_type_filter = 'video'

            # 调用数据库管理器的查询方法
            # 注意：这里假设 DatabaseManager.search_measurements 已经支持 source_type 参数
            # 如果尚未支持，请参考之前的数据库修改步骤更新 Core/database_manager.py
            results = self.db_manager.search_measurements(
                start_time=start_time,
                end_time=end_time,
                min_height=min_height,
                max_height=max_height,
                source_type=source_type_filter,  # 传入筛选条件
                limit=1000
            )

            # 更新表格显示
            self.db_table.setRowCount(len(results))
            for row_idx, record in enumerate(results):
                # ID
                self.db_table.setItem(row_idx, 0, QTableWidgetItem(str(record.get('id', '--'))))

                # 来源 (新增列)
                source_type = record.get('source_type', 'image')
                source_text = "图片" if source_type == 'image' else "视频"
                self.db_table.setItem(row_idx, 1, QTableWidgetItem(source_text))

                # 时间
                self.db_table.setItem(row_idx, 2, QTableWidgetItem(record.get('timestamp', '--')))

                # 在时间列后添加MMSI列
                mmsi = record.get('mmsi')
                mmsi_str = str(mmsi) if mmsi is not None else "--"
                self.db_table.setItem(row_idx, 3, QTableWidgetItem(mmsi_str))

                # 原始高度
                raw_height = record.get('raw_height')
                raw_height_str = f"{raw_height:.4f}" if raw_height is not None else "--"
                self.db_table.setItem(row_idx, 4, QTableWidgetItem(raw_height_str))

                # 改正高度
                corrected_height = record.get('corrected_height')
                corrected_height_str = f"{corrected_height:.4f}" if corrected_height is not None else "--"
                self.db_table.setItem(row_idx, 5, QTableWidgetItem(corrected_height_str))

                # 改正量
                correction_amount = record.get('correction_amount')
                correction_str = f"{correction_amount:+.4f}" if correction_amount is not None else "--"
                self.db_table.setItem(row_idx, 6, QTableWidgetItem(correction_str))

                # 置信度
                confidence = record.get('confidence')
                confidence_str = f"{confidence:.2%}" if confidence is not None else "--"
                self.db_table.setItem(row_idx, 7, QTableWidgetItem(confidence_str))

                # 激光距离
                laser_distance = record.get('laser_distance')
                distance_str = f"{laser_distance:.1f}" if laser_distance is not None else "--"
                self.db_table.setItem(row_idx, 8, QTableWidgetItem(distance_str))

                # 焦距
                focal_length = record.get('focal_length_mm')
                focal_str = f"{focal_length:.1f}" if focal_length is not None else "--"
                self.db_table.setItem(row_idx, 9, QTableWidgetItem(focal_str))

                # 水平角
                pan_deg = record.get('pan_deg')
                pan_str = f"{pan_deg:.2f}" if pan_deg is not None else "--"
                self.db_table.setItem(row_idx, 10, QTableWidgetItem(pan_str))

                # 俯仰角
                tilt_deg = record.get('tilt_deg')
                tilt_str = f"{tilt_deg:.2f}" if tilt_deg is not None else "--"
                self.db_table.setItem(row_idx, 11, QTableWidgetItem(tilt_str))

                # 将完整数据存储在第一列(ID)的UserRole中，方便后续获取
                self.db_table.item(row_idx, 0).setData(Qt.UserRole, record)

            self.status_label.setText(f"查询完成，共找到 {len(results)} 条记录")
        except Exception as e:
            print(f"数据库查询错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.setText("查询失败")

    #3.22 12 06 添加辅助方法
    def _on_db_table_clicked(self, item):
        """表格点击事件：启用定位按钮，并记录当前选中的行数据"""
        # 获取点击的行索引
        row = item.row()

        # 获取该行第一列(ID)存储的完整数据
        record_item = self.db_table.item(row, 0)
        if record_item:
            self.current_db_record = record_item.data(Qt.UserRole)

            # 只有来源是图片时才启用定位按钮
            if self.current_db_record.get('source_type') == 'image':
                self.db_locate_btn.setEnabled(True)
                self.db_locate_btn.setText("复用定位 (图片)")
            else:
                self.db_locate_btn.setEnabled(False)
                self.db_locate_btn.setText("复用定位 (仅限图片)")

    def _on_database_delete_selected(self):
        """删除选中的数据"""
        selected_items = self.db_table.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "提示", "请先在表格中选择要删除的数据行")
            return

        # 确认对话框
        reply = QMessageBox.question(
            self, '确认删除',
            '确定要删除选中的数据吗？此操作不可恢复。',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            try:
                # 获取选中行的ID
                ids_to_delete = []
                selected_rows = set()  # 去重

                for item in selected_items:
                    row = item.row()
                    if row not in selected_rows:
                        selected_rows.add(row)
                        # 获取ID列(第0列)的数据
                        id_item = self.db_table.item(row, 0)
                        if id_item:
                            record_id = int(id_item.text())
                            ids_to_delete.append(record_id)

                # 执行删除
                success_count = 0
                for record_id in ids_to_delete:
                    if self.db_manager.delete_measurement(record_id):
                        success_count += 1

                # 刷新表格
                self._on_database_search()

                self.status_label.setText(f"成功删除 {success_count} 条记录")
                QMessageBox.information(self, "成功", f"已删除 {success_count} 条数据")
            except Exception as e:
                print(f"删除数据失败: {e}")
                QMessageBox.critical(self, "错误", f"删除失败: {str(e)}")

    def _on_database_batch_delete(self):
        """批量删除指定时间范围的数据"""
        start_time = self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        end_time = self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")

        # 确认对话框
        reply = QMessageBox.question(
            self, '确认批量删除',
            f'确定要删除 {start_time} 至 {end_time} 期间的所有数据吗？\n此操作不可恢复！',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            try:
                # 这里需要 DatabaseManager 支持按时间范围删除的方法
                # 如果尚未实现，请先在 DatabaseManager 中添加 delete_measurements_by_time_range 方法
                deleted_count = self.db_manager.delete_measurements_by_time_range(start_time, end_time)

                # 刷新表格
                self._on_database_search()

                self.status_label.setText(f"批量删除完成，共删除 {deleted_count} 条记录")
                QMessageBox.information(self, "成功", f"已删除 {deleted_count} 条数据")
            except Exception as e:
                print(f"批量删除失败: {e}")
                QMessageBox.critical(self, "错误", f"批量删除失败: {str(e)}")

    def _on_database_export_csv(self):
        """将数据库中的数据导出为CSV文件"""
        start_time = self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        end_time = self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")

        # 获取高度筛选条件
        min_height = None
        max_height = None
        try:
            if self.db_min_height.text().strip():
                min_height = float(self.db_min_height.text().strip())
            if self.db_max_height.text().strip():
                max_height = float(self.db_max_height.text().strip())
        except ValueError:
            QMessageBox.warning(self, "提示", "请输入有效的数字高度值")
            return

        # 获取数据类型筛选条件
        source_type_text = self.db_source_type_combo.currentText()
        source_type_filter = None
        if source_type_text == "从图片截取":
            source_type_filter = 'image'
        elif source_type_text == "从视频截取":
            source_type_filter = 'video'

        try:
            # 查询数据库中的数据
            results = self.db_manager.search_measurements(
                start_time=start_time,
                end_time=end_time,
                min_height=min_height,
                max_height=max_height,
                source_type=source_type_filter,
                limit=100000  # 导出不限制数量
            )

            if not results:
                QMessageBox.information(self, "提示", "查询范围内没有数据")
                return

            # 选择保存路径
            from PyQt5.QtWidgets import QFileDialog
            default_filename = f"measurements_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出CSV文件", default_filename,
                "CSV Files (*.csv);;All Files (*)"
            )

            if not file_path:
                return  # 用户取消

            # 写入CSV文件
            def safe_float(val, fmt='.4f'):
                """安全转换为浮点数格式字符串"""
                if val is None or val == '' or val == '—':
                    return '—'
                try:
                    return f"{float(val):{fmt}}"
                except (ValueError, TypeError):
                    return '—'

            def safe_percent(val):
                """安全转换为百分比格式字符串"""
                if val is None or val == '' or val == '—':
                    return '—'
                try:
                    return f"{float(val):.2%}"
                except (ValueError, TypeError):
                    return '—'

            with open(file_path, 'w', encoding='utf-8-sig', newline='') as f:
                # 写入表头
                f.write("ID,来源,时间,MMSI,原始高度(m),改正高度(m),改正量(m),"
                        "置信度,距离(m),焦距(mm),水平角(度),俯仰角(度),图片路径\n")

                # 写入数据行
                for row in results:
                    source = "图片" if row.get('source_type') == 'image' else "视频"
                    f.write(f"{row.get('id', '')},{source},{row.get('timestamp', '')},"
                            f"{row.get('mmsi', '')},{safe_float(row.get('raw_height'))},"
                            f"{safe_float(row.get('corrected_height'))},{safe_float(row.get('correction_amount'), '+.4f')},"
                            f"{safe_percent(row.get('confidence'))},{safe_float(row.get('distance'), '.1f')},"
                            f"{safe_float(row.get('focal_length_mm'), '.1f')},{safe_float(row.get('pan_deg'), '.2f')},"
                            f"{safe_float(row.get('tilt_deg'), '.2f')},{row.get('image_path', '')}\n")

            self.status_label.setText(f"✅ 导出成功：已导出 {len(results)} 条记录到 {file_path}")
            QMessageBox.information(self, "成功", f"已导出 {len(results)} 条记录到：\n{file_path}")

        except Exception as e:
            print(f"导出CSV失败: {e}")
            QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")

    def _on_database_locate(self):
        """复用定位功能：加载图片并显示检测结果"""
        if not hasattr(self, 'current_db_record') or not self.current_db_record:
            return

        record = self.current_db_record

        # 1. 检查是否为图片数据
        if record.get('source_type') != 'image':
            QMessageBox.warning(self, "提示", "复用定位功能仅支持从图片截取的数据")
            return

        image_path = record.get('image_path')
        if not image_path or not os.path.exists(image_path):
            QMessageBox.warning(self, "错误", f"找不到图片文件：{image_path}")
            return

        try:
            # 2. 停止当前视频（如果有）
            self._force_stop_video()

            # 3. 加载并显示图片
            self.current_image_path = image_path
            self.show_frame(cv2.imread(image_path))

            # 4. 恢复并显示历史检测结果
            # 从数据库记录中恢复参数
            params = {
                'f_mm': record.get('focal_length_mm'),
                'fov_w_deg': record.get('fov_deg'),
                'pan_deg': record.get('pan_deg'),
                'tilt_deg': record.get('tilt_deg'),
                'valid': True
            }

            # 更新UI上的参数显示
            self.update_camera_params(params)

            # 更新手动参数输入框（可选，为了方便用户查看）
            self.manual_laser_edit.setText(str(record.get('laser_distance', '')))
            self.manual_focal_edit.setText(str(record.get('focal_length_mm', '')))
            self.manual_fov_edit.setText(str(record.get('fov_deg', '')))
            self.manual_pan_edit.setText(str(record.get('pan_deg', '')))
            self.manual_tilt_edit.setText(str(record.get('tilt_deg', '')))

            # 5. 在“检测结果”文本框中显示历史高度信息
            # 由于我们只存了高度值，没有存完整的 ships_info 对象（如 bbox 等），
            # 这里我们手动构建一个简化的显示文本
            raw_height = record.get('raw_height')
            corrected_height = record.get('corrected_height')
            correction = corrected_height - raw_height if raw_height is not None else 0

            html = f"""
            <div style='background: white; border: 1px solid #28a745; border-radius: 4px; padding: 10px; margin-bottom: 10px;'>
                <div style='background: #28a745; color: white; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                    <span style='font-weight: bold; font-size: 10pt;'>历史检测结果 (ID: {record['id']})</span>
                    <span style='float: right; font-size: 9pt;'>时间: {record['timestamp']}</span>
                </div>
                <table style='width: 100%; font-size: 10pt; color: #333; white-space: nowrap; border-collapse: separate; border-spacing: 60px 12px;' cellpadding='6'>
                    <tr>
                        <td style='color: #4a5568;'>原始高度:</td>
                        <td style='color: #4a5568;'>{raw_height:.4f} m</td>
                    </tr>
                    <tr>
                        <td style='color: #4a5568;'>改正高度:</td>
                        <td style='color: #28a745; font-weight: bold;'>{corrected_height:.4f} m</td>
                    </tr>
                    <tr>
                        <td style='color: #4a5568;'>改正量:</td>
                        <td style='color: #dc3545;'>{correction:+.4f} m</td>
                    </tr>
                </table>
            </div>
            """
            self.ships_result_text.setHtml(html)

            # 6. 切换到“检测结果”选项卡
            self.tab_widget.setCurrentIndex(0)  # 假设“检测结果”是第一个Tab

            self.status_label.setText(f"已加载历史数据: ID {record['id']}")

        except Exception as e:
            print(f"复用定位失败: {e}")
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "错误", f"加载失败: {str(e)}")

    def _create_separator(self):
        """创建分隔线"""
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setStyleSheet("color: #e2e8f0;")
        return line

    def _toggle_feature_sr(self, checked=None):
        """切换超分辨率功能"""
        # 收集具体的方法
        methods = []
        if self.sr_bicubic_checkbox.isChecked(): methods.append('bicubic')
        if self.sr_lanczos_checkbox.isChecked(): methods.append('lanczos')
        if self.sr_inter_area_checkbox.isChecked(): methods.append('inter_area')

        # 检查是否启用了任何超分辨率方法
        sr_enabled = len(methods) > 0
        self.enable_features['sr'] = sr_enabled
        self.enable_features['sr_methods'] = methods
        
        try:
            scale_text = self.sr_scale_combo.currentText()
            # 兼容 "2.0x" 格式
            scale_val = float(scale_text.replace('x', ''))
            self.enable_features['sr_scale'] = scale_val
        except:
            self.enable_features['sr_scale'] = 2.0

        # 启用/禁用倍数选择器
        self.sr_scale_combo.setEnabled(sr_enabled)

        self._update_feature_status()
        self._refresh_current_detection()

    def _toggle_feature_optical(self, checked):
        """切换光流法功能"""
        # 收集具体的方法
        methods = []
        if self.optical_lk_checkbox.isChecked(): methods.append('lk')
        if self.optical_farneback_checkbox.isChecked(): methods.append('fb')

        # 检查是否启用了任何光流方法
        optical_enabled = len(methods) > 0
        self.enable_features['optical'] = optical_enabled
        self.enable_features['optical_methods'] = methods

        self._update_feature_status()
        self._refresh_current_detection()

    def _toggle_feature_enhancement(self, checked=None):
        """切换图像增强功能"""
        # 忽略信号参数，直接根据 UI 状态读取
        checked = self.enhancement_checkbox.isChecked()
        self.enable_features['enhancement'] = checked

        # 启用/禁用子选项
        self.dehaze_checkbox.setEnabled(checked)
        self.denoise_checkbox.setEnabled(checked)
        self.sharpen_checkbox.setEnabled(checked)
        self.clahe_checkbox.setEnabled(checked)

        # 收集具体方法
        methods = []
        if checked:
            if self.dehaze_checkbox.isChecked(): methods.append('dehaze')
            if self.denoise_checkbox.isChecked(): methods.append('denoise')
            if self.sharpen_checkbox.isChecked(): methods.append('sharpen')
            if self.clahe_checkbox.isChecked(): methods.append('clahe')
        self.enable_features['enhancement_methods'] = methods
        
        # 🔴 关键修复：立即同步给 detector，确保视频线程能实时感知到勾选变化
        if hasattr(self, 'detector'):
            self.detector.enhancement_methods = methods
            self.detector.use_image_enhancement = checked
            
        # 🔴 关键修复：如果当前是视频暂停状态，请求刷新当前帧以显示增强效果
        if hasattr(self, 'video_thread') and self.video_thread and self.video_thread.pause:
            self.video_thread.refresh()

        # 如果禁用了主选项，取消选中子选项
        if not checked:
            # 暂时屏蔽信号以防递归调用
            self.dehaze_checkbox.blockSignals(True)
            self.denoise_checkbox.blockSignals(True)
            self.sharpen_checkbox.blockSignals(True)
            self.clahe_checkbox.blockSignals(True)
            self.dehaze_checkbox.setChecked(False)
            self.denoise_checkbox.setChecked(False)
            self.sharpen_checkbox.setChecked(False)
            self.clahe_checkbox.setChecked(False)
            self.dehaze_checkbox.blockSignals(False)
            self.denoise_checkbox.blockSignals(False)
            self.sharpen_checkbox.blockSignals(False)
            self.clahe_checkbox.blockSignals(False)

        self._update_feature_status()
        self._refresh_current_detection()

    def _refresh_current_detection(self):
        """当功能开关变化时，刷新当前显示的检测结果（针对静态图像和视频）"""
        if hasattr(self, 'current_image_path') and self.current_image_path:
            # 如果是视频模式，不在此处处理（视频线程已实时处理增强）
            is_video = hasattr(self, 'video_thread') and self.video_thread and self.video_thread.isRunning()
            if is_video:
                return

            # 图片模式：检查是否有检测结果需要刷新
            has_prior_detection = hasattr(self, '_last_ships_info') and self._last_ships_info
            if getattr(self, '_image_measurement_active', False) or has_prior_detection:
                self._detect_with_distance(self.current_image_path, self.distance_m)
            else:
                # 如果没有测量任务锁，只做基础预览（如超分或增强的图片预览，不带结果框，除非是第一遍识别）
                # 由于 _detect_image 现在已经包含了 Phase-1，这里保持默认静默，避免重复浪费时间
                pass

    def _update_feature_status(self):
        """更新功能状态显示"""
        status = []

        # 超分辨率状态
        if self.sr_bicubic_checkbox.isChecked():
            scale = self.sr_scale_combo.currentText()
            status.append(f"[开] 双三次插值: {scale}")
        if self.sr_lanczos_checkbox.isChecked():
            status.append("[开] Lanczos插值")
        if self.sr_inter_area_checkbox.isChecked():
            status.append("[开] 区域插值")

        # 光流法状态
        if self.optical_lk_checkbox.isChecked():
            status.append("[开] Lucas-Kanade光流")
        if self.optical_farneback_checkbox.isChecked():
            status.append("[开] Farneback光流")

        if self.enable_features['enhancement']:
            methods = []
            if self.dehaze_checkbox.isChecked():
                methods.append("去雾")
            if self.denoise_checkbox.isChecked():
                methods.append("降噪")
            if self.sharpen_checkbox.isChecked():
                methods.append("锐化")
            if methods:
                status.append(f"[开] 图像增强: {', '.join(methods)}")
            else:
                status.append(f"[关] 图像增强: 已启用（未选择具体方法）")

        if not status:
            status = ["未启用任何增强功能"]

        self.feature_panel.features_info.setText('\n'.join(status))

    # ========== 功能函数 ==========

    """def open_image(self):
        #打开图片并检测
        try:
            # 先停止视频（如果正在播放）
            self._force_stop_video()

            # 禁用检测频率选项（图片检测不需要）
            self.freq_combo.setEnabled(False)
            self.freq_hint.setText("(仅视频)")
            self.freq_hint.setStyleSheet("font-size: 8pt; color: #aaa;")

            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择图片", "", "Image Files (*.bmp *.jpg *.png *.jpeg)"
            )
            if not file_path:
                return

            # 扫描同文件夹下的所有图片
            import os
            folder = os.path.dirname(file_path)
            self.image_folder = folder
            self.image_files = []
            for f in os.listdir(folder):
                if f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png')):
                    self.image_files.append(os.path.join(folder, f))
            self.image_files.sort()

            # 找到当前图片的索引
            self.current_image_index = self.image_files.index(file_path) if file_path in self.image_files else 0
            self.current_image_path = file_path

            # 更新按钮状态
            self._update_image_navigation_buttons()

            # 执行检测
            self._detect_image(file_path)
        except Exception as e:
            print(f"打开图片错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.setText("打开图片失败")
            self._force_stop_video()"""

    def open_image(self):
        """打开图片并检测"""
        try:
            # 先停止视频（如果正在播放）
            self._force_stop_video()
            # 再停止旧的图片提取线程
            self._stop_extract_thread()

            # 禁用检测频率选项（图片检测不需要）
            self.freq_combo.setEnabled(False)
            self.freq_hint.setText("(仅视频)")
            self.freq_hint.setStyleSheet("font-size: 8pt; color: #aaa;")

            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择图片", "", "Image Files (*.bmp *.jpg *.png *.jpeg)"
            )
            if not file_path:
                return

            # 扫描同文件夹下的所有图片
            import os
            folder = os.path.dirname(file_path)
            self.image_folder = folder
            self.image_files = []
            for f in os.listdir(folder):
                if f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png')):
                    self.image_files.append(os.path.join(folder, f))
            self.image_files.sort()

            # 找到当前图片的索引
            self.current_image_index = self.image_files.index(file_path) if file_path in self.image_files else 0
            self.current_image_path = file_path

            # 更新按钮状态
            self._update_image_navigation_buttons()

            # 执行检测
            self._detect_image(file_path)
        except Exception as e:
            print(f"打开图片错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.setText("打开图片失败")
            # 确保视频线程被正确停止
            self._force_stop_video()

    """def _force_stop_video(self):
        #强制停止视频播放（用于切换到图片模式
        # 如果没有视频线程，直接返回
        if not hasattr(self, 'video_thread') or self.video_thread is None:
            return

        # 先标记线程停止，防止它继续发送信号
        try:
            self.video_thread.is_running = False
        except:
            pass

        # 如果视频处于暂停状态，必须先恢复播放以便线程能检测到is_running=False
        if hasattr(self.video_thread, 'pause') and self.video_thread.pause:
            try:
                self.video_thread.pause = False
                QThread.msleep(200)
            except:
                pass

        # 安全地断开信号连接
        try:
            self.video_thread.frame_signal.disconnect()
        except:
            pass
        try:
            self.video_thread.detect_signal.disconnect()
        except:
            pass
        try:
            self.video_thread.progress_signal.disconnect()
        except:
            pass
        try:
            self.video_thread.error_signal.disconnect()
        except:
            pass

        # 重置滑块状态
        if hasattr(self, '_slider_max_set'):
            self._slider_max_set = False

        # 停止视频线程
        try:
            if self.video_thread and self.video_thread.isRunning():
                self.video_thread.stop()
                if not self.video_thread.wait(2000):
                    self.video_thread.terminate()
                    self.video_thread.wait(1000)
        except:
            pass

        self.video_thread = None

        # 重置所有视频相关UI状态
        self.open_img_btn.setEnabled(True)
        self.open_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.pause_video_btn.setText("暂停")
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.video_slider.setVisible(False)
        self.video_time_label.setVisible(False)
        self.video_slider.setValue(0)
        self.status_label.setText("就绪")

        # 重置图片导航按钮
        self.prev_img_btn.setEnabled(False)
        self.next_img_btn.setEnabled(False)

        # 清空显示区域（等待新图片）
        self.frame_label.setText("<html><body style='color: #aaa; text-align: center; padding: 80px;'><p style='font-size: 14pt;'>基于视觉感知的船舶水上测度测量软件 V1.0</p><p style='font-size: 11pt;'>请导入图片或视频开始检测</p><p style='font-size: 10pt; color: #666;'>支持拖拽文件到此处</p></body></html>") """

    def _force_stop_video(self):
        """强制停止视频播放（用于切换到图片模式）"""
        # 如果没有视频线程，直接返回
        if not hasattr(self, 'video_thread') or self.video_thread is None:
            return

        # 🔴 第一步：通知后台OCR线程停止
        try:
            self.video_thread._stop_ocr_threads = True
            print("[停止视频] 已通知后台OCR线程停止")
        except Exception as e:
            print(f"[停止视频] 通知OCR线程停止失败: {e}")

        # 第二步：标记主线程停止，防止它继续发送信号
        try:
            self.video_thread.is_running = False
        except Exception as e:
            print(f"[停止视频] 标记线程停止失败: {e}")

        # 第三步：如果视频处于暂停状态，必须先恢复播放以便线程能检测到is_running=False
        if hasattr(self.video_thread, 'pause') and self.video_thread.pause:
            try:
                self.video_thread.pause = False
                # 给线程一些时间来处理状态变化
                QThread.msleep(100)
            except Exception as e:
                print(f"[停止视频] 恢复播放失败: {e}")

        # 第四步：等待一小段时间，让线程有机会检测到停止信号
        QThread.msleep(100)

        # 第五步：安全地断开所有信号连接
        try:
            self.video_thread.frame_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.detect_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.progress_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.error_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.ocr_params_only_signal.disconnect()
        except Exception:
            pass

        # 第六步：重置滑块状态
        if hasattr(self, '_slider_max_set'):
            self._slider_max_set = False

        # 第七步：停止视频线程 (❌ 修复：不存在 stop() 方法，只设置标志)
        try:
            if self.video_thread and self.video_thread.isRunning():
                # ❌ 移除不存在的 stop() 调用
                # ✅ 改为等待线程，最多等待3秒
                if not self.video_thread.wait(3000):
                    # 如果线程没有正常结束，强制终止
                    print("[停止视频] 线程响应超时，强制终止")
                    self.video_thread.terminate()
                    self.video_thread.wait(1000)
        except Exception as e:
            print(f"[停止视频] 停止线程时出错: {e}")
            import traceback
            traceback.print_exc()

        self.video_thread = None

        # 重置所有视频相关UI状态
        self.open_img_btn.setEnabled(True)
        self.open_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.pause_video_btn.setText("暂停")
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.video_slider.setVisible(False)
        self.video_time_label.setVisible(False)
        self.video_slider.setValue(0)
        self.status_label.setText("就绪")

        # 重置图片导航按钮
        self.prev_img_btn.setEnabled(False)
        self.next_img_btn.setEnabled(False)

        # 清空显示区域（等待新图片）
        self.frame_label.setText(
            "<html><body style='color: #aaa; text-align: center; padding: 80px;'><p style='font-size: 14pt;'>基于视觉感知的船舶水上测度测量软件 V1.0</p><p style='font-size: 11pt;'>请导入图片或视频开始检测</p><p style='font-size: 10pt; color: #666;'>支持拖拽文件到此处</p></body></html>")

    def _stop_extract_thread(self):
        """安全停止图片参数提取线程（防止闪退）"""
        if not hasattr(self, '_extract_thread') or self._extract_thread is None:
            return

        try:
            # 首先断开所有信号连接，防止已完成的线程向UI发送信号导致冲突
            try:
                self._extract_thread.params_only.disconnect()
            except:
                pass
            try:
                self._extract_thread.params_ready.disconnect()
            except:
                pass
            try:
                self._extract_thread.error_signal.disconnect()
            except:
                pass

            # 等待线程完成（最多等待2秒）
            if self._extract_thread.isRunning():
                if not self._extract_thread.wait(2000):
                    # 如果线程未正常完成，强制终止
                    print("[提取线程清理] 线程响应超时，进行强制终止")
                    self._extract_thread.terminate()
                    self._extract_thread.wait(1000)
        except Exception as e:
            print(f"[提取线程清理] 错误: {e}")
        finally:
            self._extract_thread = None
            
            # ━━━ 额外的安全措施：确保线程完全释放 ━━━
            # 给系统一些时间来完全释放线程资源
            QThread.msleep(100)
    
    def _detect_image(self, file_path):
        """Phase-1: 在后台线程提取图像信息（不阻塞UI），填充框一参数。
        Phase-2 (完整检测) 将在用户点击框二的「计算距离并检测」后触发。"""
        if not file_path or not os.path.exists(file_path):
            return

        # ── 关键修复：停止旧的图片提取线程，防止闪退 ──
        self._stop_extract_thread()

        # ── 关键重置：打开新图片时，必须清空上一张图的所有状态 ──
        self._image_measurement_active = False 
        self._ais_tracking_active = False   # 重置 AIS 锁定状态
        self.distance_m = 0                 # 清空全局距离，防止显示旧图数据
        self._extracted_params_cache = {}   # 清空参数合并缓存，防止旧参数残留
        
        if hasattr(self, 'ais_result_label'):
            self.ais_result_label.setText("等待同步...")
            self.ais_result_label.setStyleSheet("color:#666; font-size:9pt;")

        # 清空上一次的参数缓存
        self._extracted_params = {}

        # 更新框一状态为"提取中"
        for lbl in self.camera_params.values():
            lbl.setText("--")
        self.img_timestamp_label.setText("--")
        self.laser_distance_label.setText("--")
        self.status_label.setText("提取图像信息中...")

        # 先把原图显示到左侧预览
        img_preview = cv2.imread(file_path)
        if img_preview is not None:
            self.show_frame(img_preview)

        # 停止上一次可能残留的提取线程
        if hasattr(self, '_extract_thread') and self._extract_thread and self._extract_thread.isRunning():
            self._extract_thread.wait(500)

        # 启动后台异步提取线程（两阶段：OCR先快速回报，YOLO后返回标注图）
        # 如果当前已锁定 AIS 追踪，将距离传递给后台线程 (针对 Phase-2 快速重新同步)
        dist_m = self.distance_m if getattr(self, '_ais_tracking_active', False) else None
        self._extract_thread = ImageExtractThread(file_path, self.detector, self.enable_features, dist_m)
        self._extract_thread.params_only.connect(self._on_ocr_params_only)   # Phase-1: OCR完成
        self._extract_thread.params_ready.connect(self._on_image_params_ready)  # Phase-2: YOLO完成
        self._extract_thread.error_signal.connect(self._on_image_extract_error)
        self._extract_thread.start()

    def _on_ocr_params_only(self, ocr_params: dict):
        """Phase-1 回调（OCR完成，~1-2s）：立即更新拍摄时间和相机参数，无需等待YOLO。"""
        # 1. 缓存提取出的参数包，以便手动模式关闭后恢复
        if not hasattr(self, '_extracted_params'): self._extracted_params = {}
        self._extracted_params.update(ocr_params)

        # 2. 第一时间把 OCR 解析出来的相机参数（比如视角、焦距、倍率）显示到界面上
        self.update_camera_params(ocr_params)

        # 2. 提取并显示时间戳
        ts = (ocr_params.get('timestamp') or ocr_params.get('timestamp_str')
              or ocr_params.get('capture_time') or "")
        if ts:
            old_ts = self.img_timestamp_label.text().strip()
            # 只有不在手动模式下，才自动更新标签
            has_manual = hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked()
            if not (has_manual and self.manual_params.get('timestamp')):
                self.img_timestamp_label.setText(ts)
            
            # 💡 核心联动：如果处于锁定追踪状态且时间确实更新了，自动执行一键同步
            if getattr(self, '_ais_tracking_active', False) and ts != old_ts:
                self.status_label.setText(f"✅ [自动同步] 时间更新为 {ts}，正在重算 AIS 距离...")
                # 模拟点击确认按钮的全部逻辑 (silent=True 屏蔽弹窗)
                self._compute_ais_and_detect(silent=True)
            else:
                self._auto_update_ais_distance()
        else:
            self.status_label.setText("OCR完成，YOLO检测中…")

    def _on_image_params_ready(self, img_draw, ships_info, params):
        """Phase-2 回调（YOLO完成）：显示标注图并更新全部参数。"""
        self._extracted_params = params

        # 显示带检测框的标注图
        if img_draw is not None:
            self.show_frame(img_draw)

        # 更新框一各参数标签
        self.update_camera_params(params)

        # 时间戳：Phase-1 已经写过一遍，这里以最终 params 为准再覆盖一次
        ts = params.get('timestamp') or params.get('timestamp_str') or params.get('capture_time') or ""
        if not ts:
            for key in ('datetime_str', 'osd_time', 'time_str'):
                val = params.get(key, '')
                if val:
                    ts = val
                    break
        # 时间戳显示：只有不在手动模式下且解析到新时间时才更新显示
        has_manual = hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked()
        if not (has_manual and self.manual_params.get('timestamp')):
            if ts:
                self.img_timestamp_label.setText(ts)
            # 若 Phase-2 没识别到时间，则沿用 Phase-1 已经在 update_camera_params 中设置好的缓存值，不强制清空

        # 更新状态
        self.status_label.setText("✅ 图像框一提取完毕，请在框二计算AIS距离并执行检测。")

        # 若先前已计算过AIS距离，自动触发Phase-2
        if self.distance_m and self.distance_m > 0:
            self.laser_distance_label.setText(self._format_distance(self.distance_m))

    def _on_image_extract_error(self, msg):
        """Phase-1 提取失败的回调"""
        self.status_label.setText("图像信息提取失败")



    def _update_image_navigation_buttons(self):
        """更新图片导航按钮状态"""
        has_multiple = len(self.image_files) > 1
        self.prev_img_btn.setEnabled(has_multiple and self.current_image_index > 0)
        self.next_img_btn.setEnabled(has_multiple and self.current_image_index < len(self.image_files) - 1)

    def prev_image(self):
        """切换到上一张图片"""
        if self.current_image_index > 0:
            # 先停止旧的提取线程
            self._stop_extract_thread()
            
            self.current_image_index -= 1
            self.current_image_path = self.image_files[self.current_image_index]
            self._update_image_navigation_buttons()
            self._detect_image(self.current_image_path)

    def next_image(self):
        """切换到下一张图片"""
        if self.current_image_index < len(self.image_files) - 1:
            # 先停止旧的提取线程
            self._stop_extract_thread()
            
            self.current_image_index += 1
            self.current_image_path = self.image_files[self.current_image_index]
            self._update_image_navigation_buttons()
            self._detect_image(self.current_image_path)

    def _on_file_dropped(self, file_path: str):
        """处理拖拽文件事件"""
        import os
        if not file_path or not os.path.exists(file_path):
            return

        # 停止当前视频和图片处理
        self.stop_video()
        self._stop_extract_thread()

        # 根据文件类型执行相应操作
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ('.bmp', '.jpg', '.jpeg', '.png'):
            # 图片文件 - 禁用检测频率选项
            self.freq_combo.setEnabled(False)
            self.freq_hint.setText("(仅视频)")
            self.freq_hint.setStyleSheet("font-size: 8pt; color: #aaa;")

            # 扫描同文件夹下的所有图片（先设置好，再检测）
            folder = os.path.dirname(file_path)
            self.image_folder = folder
            self.image_files = []
            for f in os.listdir(folder):
                if f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png')):
                    self.image_files.append(os.path.join(folder, f))
            self.image_files.sort()
            # 找到当前图片的索引
            if file_path in self.image_files:
                self.current_image_index = self.image_files.index(file_path)
            else:
                self.current_image_index = 0
            self.current_image_path = file_path

            # 更新导航按钮
            self._update_image_navigation_buttons()

            # 执行检测
            self._detect_image(file_path)
        elif ext in ('.mp4', '.avi', '.mov', '.mkv'):
            # 视频文件 - 启用检测频率选项
            self.freq_combo.setEnabled(True)
            self.freq_hint.setText("(视频检测间隔)")
            self.freq_hint.setStyleSheet("font-size: 8pt; color: #718096;")
            self.camera_params["参数状态"].setText("--")
            # 禁用图片导航按钮（视频模式下不允许切换图片）
            self.prev_img_btn.setEnabled(False)
            self.next_img_btn.setEnabled(False)

            # 注入当前 AIS 读卡器和目标 MMSI
            mmsi = self.ais_mmsi_edit.text().strip()
            self.video_thread = VideoProcessThread(
                file_path, self.detector, self.enable_features,
                self.manual_params, self.detect_hz,
                ais_reader=self._ais_reader,
                target_mmsi=mmsi
            )
            self.video_thread.frame_signal.connect(self._on_video_frame)
            self.video_thread.detect_signal.connect(self._on_video_detect)
            self.video_thread.progress_signal.connect(self._on_video_progress)
            self.video_thread.error_signal.connect(self._on_video_error)
            self.video_thread.ocr_params_only_signal.connect(self._on_ocr_params_only) # 重要：连接 OCR 刷新信号

            # 更新按钮状态
            self.open_img_btn.setEnabled(False)
            self.open_video_btn.setEnabled(False)
            self.pause_video_btn.setEnabled(True)
            self.stop_video_btn.setEnabled(True)
            self.progress_bar.setVisible(True)
            self.video_slider.setVisible(True)
            self.video_time_label.setVisible(True)
            self.video_slider.setValue(0)
            self.video_time_label.setText("00:00 / 00:00")

            # 启动线程
            self.video_thread.start()
            self.status_label.setText("播放中...")

    def open_video(self):
        """打开视频并检测"""
        self._force_stop_video()
        self._stop_extract_thread()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if not file_path:
            return

        # 启用检测频率选项（视频检测需要）
        self.freq_combo.setEnabled(True)
        self.freq_hint.setText("(视频检测间隔)")
        self.freq_hint.setStyleSheet("font-size: 8pt; color: #718096;")

        # 清空上一个源的参数缓存，防止手动开关后恢复到旧参数
        self._extracted_params = {}
        self._cached_video_params = {}
        self.manual_params = {}  # 加强：打开新视频时同时清空手动参数，回归全自动状态
        if hasattr(self, 'manual_override_checkbox'):
            self.manual_override_checkbox.setChecked(False) # 强制关闭手动勾选

        # 创建视频线程（传递参数和检测频率，注入 AIS 同步）
        mmsi = self.ais_mmsi_edit.text().strip()
        self.video_thread = VideoProcessThread(
            file_path, self.detector, self.enable_features,
            self.manual_params, self.detect_hz,
            ais_reader=self._ais_reader,
            target_mmsi=mmsi
        )
        self.video_thread.frame_signal.connect(self._on_video_frame)
        self.video_thread.detect_signal.connect(self._on_video_detect)
        self.video_thread.progress_signal.connect(self._on_video_progress)
        self.video_thread.error_signal.connect(self._on_video_error)
        self.video_thread.async_results_signal.connect(self._on_async_results)
        self.video_thread.ocr_params_only_signal.connect(self._on_ocr_params_only)

        # 更新按钮状态
        self.open_img_btn.setEnabled(False)
        self.open_video_btn.setEnabled(False)
        self.pause_video_btn.setEnabled(True)
        self.pause_video_btn.setText("暂停")
        self.stop_video_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.video_slider.setVisible(True)
        self.video_time_label.setVisible(True)
        self.video_slider.setValue(0)
        self.video_time_label.setText("00:00 / 00:00")

        # 禁用图片导航按钮（视频模式下不允许切换图片）
        self.prev_img_btn.setEnabled(False)
        self.next_img_btn.setEnabled(False)

        # 启动线程
        self.video_thread.start()
        self.status_label.setText("播放中...")

    def _on_video_frame(self, frame, params, ships_info, debug_info, is_detect_frame=False):
        """处理视频帧更新"""
        if frame is None:
            return

        # 调试输出
        print(f"[UI接收] frame.shape={frame.shape if frame is not None else None}, ships={len(ships_info)}, params.valid={params.get('valid') if params else None}, is_detect={is_detect_frame}")

        # 缓存有效的相机参数，用于非检测帧时保持显示
        if params and params.get('valid'):
            self._cached_video_params = params
            # 同步更新提取出的参数缓存，供手动开关逻辑使用
            self._extracted_params = params
        elif (not params or not params.get('valid')) and self._cached_video_params:
            # 如果当前帧没有参数，使用缓存的参数
            params = self._cached_video_params
            self._extracted_params = params

        # 更新UI - 显示带标注的视频帧
        self.show_frame(frame)

        # 更新船舶信息面板
        if ships_info:
            print(f"[UI] 显示{len(ships_info)}艘船舶的高度信息")
            for i, ship in enumerate(ships_info):
                print(f"  船舶{i+1}: height={ship.height:.3f}m, raw_height={ship.raw_height:.3f}m, used_distance={ship.used_distance:.0f}m")

        self.update_camera_params(params)
        self.update_ships_info(ships_info)
        self._update_error_panel(ships_info, debug_info.get('error_correction_details', {}))

        # 更新状态标签，显示检测到的船舶数量
        if is_detect_frame:
            if ships_info:
                ship_count = len(ships_info)
                self.status_label.setText(f"检测到 {ship_count} 艘船舶")
            else:
                self.status_label.setText("未检测到船舶")

        # 只在真正的检测帧时添加测量记录到历史
        if is_detect_frame and ships_info and params:
            self._add_measurement_record(ships_info, params)
            print(f"[测量记录] 已记录检测结果 (检测帧)")

    def _on_async_results(self, ships_info, params, debug_info, frame_idx):
        """处理后台检测产生的数据结果，不涉及画面更新"""
        if not self.video_thread or not self.video_thread.is_running:
            return
            
        # 更新状态栏
        if ships_info:
            self.status_label.setText(f"检测到 {len(ships_info)} 艘船 (第 {frame_idx} 帧)")
        else:
            self.status_label.setText(f"未检测到船舶 (第 {frame_idx} 帧)")
            
        # 即使不更新画面，也要更新数据面板和记录
        self.update_camera_params(params)
        self.update_ships_info(ships_info)
        self._update_error_panel(ships_info, debug_info.get('error_correction_details', {}))
        
        # 添加历史记录
        if ships_info and params:
            self._add_measurement_record(ships_info, params)

    def _on_video_progress(self, current, total):
        """处理视频进度更新"""
        try:
            if total > 0:
                self.progress_bar.setValue(int(current * 100 // total))
                # 更新滑块
                # 设置最大值为total（只设置一次）
                if not hasattr(self, '_slider_max_set') or not self._slider_max_set:
                    self.video_slider.setMaximum(total)
                    self._slider_max_set = True
                # 只有在不拖动时才更新滑块位置
                if not self._slider_pressed:
                    self.video_slider.setValue(current)

                # 更新时间标签（格式：超过60s显示分秒，超过60min显示时分秒）
                if self.video_thread:
                    fps = self.video_thread.fps if hasattr(self.video_thread, 'fps') else 30
                    if fps <= 0:
                        fps = 30
                    current_time_sec = current / fps
                    total_time_sec = total / fps

                    # 格式化总时间（先判断，决定整体格式）
                    if total_time_sec >= 3600:  # 超过1小时，总时间显示HH:MM:SS
                        total_str = f"{int(total_time_sec//3600):02d}:{int((total_time_sec%3600)//60):02d}:{int(total_time_sec%60):02d}"
                        # 当前时间也显示HH:MM:SS
                        current_str = f"{int(current_time_sec//3600):02d}:{int((current_time_sec%3600)//60):02d}:{int(current_time_sec%60):02d}"
                    elif total_time_sec >= 60:  # 超过1分钟，总时间显示MM:SS
                        total_str = f"{int(total_time_sec//60):02d}:{int(total_time_sec%60):02d}"
                        # 当前时间也显示MM:SS
                        current_str = f"{int(current_time_sec//60):02d}:{int(current_time_sec%60):02d}"
                    else:  # 不到1分钟
                        total_str = f"00:{int(total_time_sec):02d}"
                        current_str = f"00:{int(current_time_sec):02d}"

                    self.video_time_label.setText(f"{current_str} / {total_str}")
            else:
                self.progress_bar.setValue(0)
        except:
            self.progress_bar.setValue(0)

    def _on_slider_pressed(self):
        """滑块按下时暂停视频"""
        self._slider_pressed = True
        if self.video_thread:
            self.video_thread.pause = True

    def _on_slider_released(self):
        """滑块释放时跳转并继续播放"""
        self._slider_pressed = False
        if self.video_thread:
            # 跳转到指定帧
            target_frame = self.video_slider.value()
            self.video_thread.seek_to_frame(target_frame)
            # 重置滑块最大值标记，确保进度条正确更新
            self._slider_max_set = False
            # 恢复播放
            if hasattr(self.video_thread, 'pause'):
                self.video_thread.pause = False

    def _on_slider_value_changed(self, value):
        """滑块值改变时更新显示"""
        # 当用户拖动滑块时，显示当前位置
        if self._slider_pressed and self.video_thread:
            total = self.video_thread.total_frames if hasattr(self.video_thread, 'total_frames') else 0
            if total > 0:
                # 更新进度条百分比
                progress_percent = int(value * 100 // total)
                self.progress_bar.setValue(progress_percent)

                fps = self.video_thread.fps if hasattr(self.video_thread, 'fps') and self.video_thread.fps > 0 else 30
                current_time_sec = value / fps
                total_time_sec = total / fps

                # 格式化总时间（先判断，决定整体格式）
                if total_time_sec >= 3600:  # 超过1小时，总时间显示HH:MM:SS
                    total_str = f"{int(total_time_sec//3600):02d}:{int((total_time_sec%3600)//60):02d}:{int(total_time_sec%60):02d}"
                    current_str = f"{int(current_time_sec//3600):02d}:{int((current_time_sec%3600)//60):02d}:{int(current_time_sec%60):02d}"
                elif total_time_sec >= 60:  # 超过1分钟，总时间显示MM:SS
                    total_str = f"{int(total_time_sec//60):02d}:{int(total_time_sec%60):02d}"
                    current_str = f"{int(current_time_sec//60):02d}:{int(current_time_sec%60):02d}"
                else:  # 不到1分钟
                    total_str = f"00:{int(total_time_sec):02d}"
                    current_str = f"00:{int(current_time_sec):02d}"

                self.video_time_label.setText(f"{current_str} / {total_str}")

    def _on_video_detect(self, frame_idx, total_frames, is_detect_frame):
        """处理视频检测状态更新（仅用于高度实时刷新，不需要更新状态栏）"""
        # 高度实时刷新已经在_on_video_frame中实现
        # 这里只需要确保播放状态显示正确即可
        if is_detect_frame:
            self.status_label.setText("播放中... (实时检测)")
        else:
            self.status_label.setText("播放中...")

    def _on_video_error(self, error_msg):
        """处理视频错误"""
        self.status_label.setText("错误")
        self.ships_result_text.setText(f"错误：{error_msg}")
        # 恢复按钮状态
        self._force_stop_video()

    def stop_video(self):
        #停止视频播放
        # 重置滑块状态
        self._slider_pressed = False
        self._slider_max_set = False
        self.video_slider.setMaximum(100)
        self.video_slider.setValue(0)

        # 禁用检测频率选项
        self.freq_combo.setEnabled(False)
        self.freq_hint.setText("(仅视频)")
        self.freq_hint.setStyleSheet("font-size: 8pt; color: #aaa;")

        # 先标记线程停止
        if self.video_thread:
            try:
                self.video_thread.is_running = False
            except:
                pass

        if self.video_thread:
            try:
                if self.video_thread.isRunning():
                    # ✅ 修复：不存在 stop() 方法，直接等待
                    if not self.video_thread.wait(3000):
                        self.video_thread.terminate()
                        self.video_thread.wait(1000)
            except Exception as e:
                print(f"等待线程失败: {e}")

            # 断开所有信号连接
            try:
                self.video_thread.frame_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.detect_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.progress_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.error_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.ocr_params_only_signal.disconnect()
            except (TypeError, RuntimeError):
                pass

        self.video_thread = None
        self.open_img_btn.setEnabled(True)
        self.open_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.pause_video_btn.setText("暂停")
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.video_slider.setVisible(False)
        self.video_time_label.setVisible(False)
        self.video_slider.setValue(0)
        self.status_label.setText("就绪")

        # 重置视频相关状态
        self.video_slider.setMaximum(100)
        self.current_image_path = None
        self.image_folder = None
        self.image_files = []
        self.current_image_index = -1
        self._update_image_navigation_buttons()

    def toggle_video_pause(self):
        """暂停/继续视频"""
        try:
            if self.video_thread and self.video_thread.isRunning():
                self.video_thread.toggle_pause()
                if self.video_thread.pause:
                    self.status_label.setText("已暂停")
                    self.pause_video_btn.setText("播放")
                    # 暂停时可以导入图片和视频
                    self.open_img_btn.setEnabled(True)
                    self.open_video_btn.setEnabled(True)
                else:
                    self.status_label.setText("播放中...")
                    self.pause_video_btn.setText("暂停")
                    self.open_img_btn.setEnabled(False)
                    self.open_video_btn.setEnabled(False)
        except Exception as e:
            print(f"暂停视频错误: {e}")
            import traceback
            traceback.print_exc()

    def _apply_enhancements(self, img):
        """应用用户选择的增强功能"""
        if img is None or img.size == 0:
            return img

        if not any(self.enable_features.values()):
            return img

        try:
            # 超分辨率
            if self.enable_features['sr']:
                from Core.super_resolution import SuperResolutionEnhancer
                method = self.sr_method_combo.currentText()
                scale = float(self.sr_scale_combo.currentText().replace('x', ''))
                sr_enhancer = SuperResolutionEnhancer(method=method)
                result = sr_enhancer.enhance(img, scale)
                img = result.sr_image

            # 图像增强
            if self.enable_features['enhancement']:
                from Core.image_enhancement import ImageEnhancer, EnhancementMethod
                enhancer = ImageEnhancer()

                methods = []
                if self.dehaze_checkbox.isChecked():
                    methods.append(EnhancementMethod.DEHAZE)
                if self.denoise_checkbox.isChecked():
                    methods.append(EnhancementMethod.DENOISE_GAUSSIAN)
                if self.sharpen_checkbox.isChecked():
                    methods.append(EnhancementMethod.SHARPEN)

                # 如果没有选择任何方法，使用默认方法
                if not methods:
                    methods = [EnhancementMethod.CLAHE, EnhancementMethod.SHARPEN]

                if methods:
                    result = enhancer.enhance(img, methods)
                    img = result.enhanced_img
        except Exception as e:
            print(f"图像增强失败: {e}")
            # 增强失败时返回原始图像
            return img

        return img

    def show_frame(self, frame):
        """显示画面到UI"""
        if frame is None:
            return

        try:
            # 转换颜色空间
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape

            # 缩放适配（保持比例）
            label_size = self.frame_label.size()
            label_w = max(label_size.width(), 1)
            label_h = max(label_size.height(), 1)

            # 确保有有效的尺寸
            if w <= 0 or h <= 0:
                return

            scale = min(label_w / w, label_h / h)
            # 确保scale有效
            if scale <= 0 or scale > 10:
                scale = 1.0

            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))

            scaled_frame = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # 转换为QPixmap
            qt_img = QImage(scaled_frame.data, new_w, new_h, new_w * ch, QImage.Format_RGB888)
            self.frame_label.setPixmap(QPixmap.fromImage(qt_img))
        except Exception as e:
            print(f"显示帧错误: {e}")

    def update_camera_params(self, params):
        """更新相机参数显示 (增加合并逻辑，防止部分更新导致其他字段变空)"""
        # 1. 维护一个持久的提取参数缓存
        if not hasattr(self, '_extracted_params_cache'):
            self._extracted_params_cache = {}
        
        # 将新参数合并到缓存中（仅更新非空值，加入类型安全检查防止NumPy数组导致闪退）
        import numpy as np
        for k, v in params.items():
            if v is not None:
                # 针对 NumPy 数组或列表，不能直接用 != "" 比较
                if isinstance(v, (np.ndarray, list)):
                    self._extracted_params_cache[k] = v
                elif isinstance(v, str) and v.strip() == "":
                    continue # 跳过空字符串
                else:
                    # 数值或已验证的非空字符串
                    self._extracted_params_cache[k] = v
        
        # 最终使用的参数集合 = 历史缓存 + 当前传入
        # 策略：当前传入仅在有新值时覆盖缓存，避免后续检测循环中因局部参数缺失导致 UI 闪烁或被抹除
        merged_params = self._extracted_params_cache.copy()
        for k, v in params.items():
            if v is not None:
                if isinstance(v, str) and v.strip() == "":
                    continue
                merged_params[k] = v

        valid = merged_params.get('valid', False)
        from_fallback = merged_params.get('from_fallback', False)

        # 检查手动开关
        has_manual = hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked()

        # 2. 更新状态标签
        if has_manual:
            status_text, status_color = "手动模式", "#4a90d9"
        elif valid and from_fallback:
            status_text, status_color = "默认参数", "#ed8936"
        elif valid:
            status_text, status_color = "已设置", "#48bb78"
        else:
            status_text, status_color = "未设置", "#e53e3e"

        if "参数状态" in self.camera_params:
            self.camera_params["参数状态"].setText(status_text)
            self.camera_params["参数状态"].setStyleSheet(f"font-weight: bold; color: {status_color}; font-size: 9pt;")

        # 后续所有显示逻辑统一使用 merged_params 变量
        params = merged_params

        # 更新拍摄时间显示 (支持手动优先)
        if has_manual and self.manual_params.get('timestamp'):
            ts = self.manual_params.get('timestamp')
        else:
            ts = params.get('timestamp')

        if ts:
            if hasattr(self, 'img_timestamp_label'):
                self.img_timestamp_label.setText(str(ts))
            # 同时更新可能存在的属性映射
            if hasattr(self, 'camera_params') and "拍摄时间" in self.camera_params:
                self.camera_params["拍摄时间"].setText(str(ts))

        # 1. 放大倍数 (支持手动复合格式显示)
        zoom_val = params.get('zoom_ratio')
        z_curr = params.get('zoom_current')
        z_max = params.get('zoom_max')

        if has_manual:
            if self.manual_params.get('zoom_ratio') is not None:
                zoom_val = self.manual_params.get('zoom_ratio')
            if self.manual_params.get('zoom_current') is not None:
                z_curr = self.manual_params.get('zoom_current')
            if self.manual_params.get('zoom_max') is not None:
                z_max = self.manual_params.get('zoom_max')

        if zoom_val is not None:
            if z_curr is not None and z_max is not None:
                # 显式显示复合格式
                self.camera_params["放大倍数"].setText(f"{z_curr:.2f}/{z_max:.2f} ×{zoom_val:.1f}")
            else:
                self.camera_params["放大倍数"].setText(f"{zoom_val:.1f}×")
        else:
            self.camera_params["放大倍数"].setText("--")

        # 2. 云台角度 (水平/俯仰)
        p_val = params.get('pan_deg')
        t_val = params.get('tilt_deg', 0)
        
        if has_manual:
            if self.manual_params.get('pan_deg') is not None:
                p_val = self.manual_params.get('pan_deg')
            if self.manual_params.get('tilt_deg') is not None:
                t_val = self.manual_params.get('tilt_deg')
                
        if p_val is not None:
            # 兼容带有方向信息的显示
            direction = params.get('direction', "")
            d_angle = params.get('direction_angle')
            t_val_safe = t_val if t_val is not None else 0.0 # 增加安全检测
            
            if d_angle is not None and not has_manual: # 手动模式不显示方向补偿，除非逻辑需要
                self.camera_params["云台水平角"].setText(f"{p_val:.3f}° / {t_val_safe:+.3f}° {direction}{d_angle:.2f}°")
            else:
                self.camera_params["云台水平角"].setText(f"{p_val:.3f}° / {t_val_safe:+.3f}°")
        else:
            self.camera_params["云台水平角"].setText("-- / --")

        # 3. 视场角 (FOV)
        fov_val = params.get('fov_w_deg') or params.get('fov_deg')
        if has_manual and self.manual_params.get('fov_w_deg') is not None:
            fov_val = self.manual_params.get('fov_w_deg')
            
        if fov_val is not None:
            self.camera_params["视场角"].setText(f"{fov_val:.2f}°")
        else:
            self.camera_params["视场角"].setText("--")

        # 焦距
        if has_manual and self.manual_params.get('f_mm') is not None:
            f_mm = self.manual_params.get('f_mm')
            self.camera_params["物理焦距"].setText(f"{f_mm:.0f}mm")
        else:
            f_mm = params.get('f_mm')
            if f_mm is not None:
                self.camera_params["物理焦距"].setText(f"{f_mm:.0f}mm")
            else:
                self.camera_params["物理焦距"].setText("--")

        W_img = params.get('W_img', 0)
        H_img = params.get('H_img', 0)
        if W_img > 0 and H_img > 0:
            # 如果启用了超分且尺寸发生了变化，在括号中显示处理后的分辨率
            size_info = params.get('size_info')
            if size_info and size_info.get('processed_size'):
                h_proc, w_proc = size_info['processed_size']
                if w_proc != W_img or h_proc != H_img:
                    self.camera_params["图像分辨率"].setText(f"{W_img}×{H_img} (超分: {w_proc}×{h_proc})")
                else:
                    self.camera_params["图像分辨率"].setText(f"{W_img}×{H_img}")
            else:
                self.camera_params["图像分辨率"].setText(f"{W_img}×{H_img}")
        else:
            self.camera_params["图像分辨率"].setText("--")

        # ── 新增：实时更新显示距离 ──
        # 优先判断全局同步状态 (AIS 锁定模式)
        if getattr(self, '_ais_tracking_active', False) and getattr(self, 'distance_m', 0) > 0:
            dist_to_show = self.distance_m
            source = "AIS"
        # 其次使用探测器上报的实际距离 (手动模式或 OCR 自动完成模式)
        elif params.get('used_distance') is not None:
            dist_to_show = params['used_distance']
            source = params.get('laser_distance_source', "OCR")
        else:
            dist_to_show = params.get('laser_distance')
            source = params.get('laser_distance_source', "OCR")

        if dist_to_show is not None:
             self.laser_distance_label.setText(self._format_distance(dist_to_show))
             # 同步更新框二的状态文字（保持全局连动）
             if source == "AIS":
                 self.ais_result_label.setText(f"✅ 距离: {dist_to_show:.1f} m (动态同步中)")
                 self.ais_result_label.setStyleSheet("color:#1e7e34; font-size:9pt; font-weight: bold;")

        # ── 新增：自动将提取值预填充到手动输入框 ──
        # 仅在非手动模式下进行预填充，即用户尚未接管控制权时，方便用户随时开启手动修改
        if not has_manual and hasattr(self, 'manual_input_widgets'):
            # 物理焦距
            f_val = params.get('f_mm')
            if f_val is not None:
                self.manual_input_widgets['f_mm'].setText(f"{f_val:.1f}")
            # 视场角
            fov_ext = params.get('fov_w_deg') or params.get('fov_deg')
            if fov_ext is not None:
                self.manual_input_widgets['fov_w_deg'].setText(f"{fov_ext:.2f}")
            # 放大倍数 (复合格式)
            if params.get('zoom_ratio') is not None:
                zr, zc, zm = params.get('zoom_ratio'), params.get('zoom_current'), params.get('zoom_max')
                if zc is not None and zm is not None:
                    self.manual_input_widgets['zoom_ratio'].setText(f"{zc:.2f}/{zm:.2f}/{zr:.1f}")
                else:
                    self.manual_input_widgets['zoom_ratio'].setText(f"{zr:.1f}")
            # 激光距离 (新增)
            ldist = params.get('laser_distance')
            if ldist is not None:
                self.manual_input_widgets['laser_distance'].setText(f"{ldist:.1f}")
            # 拍摄时间
            if ts:
                self.manual_input_widgets['timestamp'].setText(str(ts))
            # 云台角度 (水平/俯仰)
            if params.get('pan_deg') is not None:
                p_ext = params['pan_deg']
                t_ext = params.get('tilt_deg')
                t_ext_safe = t_ext if t_ext is not None else 0.0
                self.manual_input_widgets['pan_deg'].setText(f"{p_ext:.2f}/{t_ext_safe:+.2f}")
            # 分辨率
            W_ext, H_ext = params.get('W_img', 0), params.get('H_img', 0)
            if W_ext > 0 and H_ext > 0:
                self.manual_input_widgets['resolution'].setText(f"{W_ext}x{H_ext}")

    def update_ships_info(self, ships_info):
        """更新船舶检测结果"""
        if not ships_info:
            self.ships_result_text.setHtml("""
                <div style='text-align: center; padding: 20px; color: #718096;'>
                    <p style='font-size: 14pt;'>暂无检测结果</p>
                    <p style='font-size: 10pt;'>请导入图片或视频进行检测</p>
                </div>
            """)
            return

        # 构建结果文本
        html = ""

        for i, ship in enumerate(ships_info):
            x1, y1, x2, y2 = ship.bbox
            pixel_height = ship.y_water - ship.y_top

            # 船舶标题 - 置信度和测量高度
            if ship.height > 0:
                height_text = f"{ship.height:.2f} m"
            else:
                height_text = "未计算"

            # 原始高度
            raw_height_text = f"{ship.raw_height:.2f} m" if ship.raw_height > 0 else "--"

            # 距离
            distance_text = f"{ship.used_distance:.0f} m" if ship.used_distance > 0 else "--"

            # 改正量 - 只有这个用红色标注
            correction_text = "--"
            if ship.error_analysis:
                correction_amount = ship.error_analysis.get('correction_amount', 0)
                correction_ratio = ship.error_analysis.get('correction_ratio', 0)
                if abs(correction_amount) > 0.0001:
                    correction_text = f"<span style='color: #4a5568; font-weight: bold;'>{correction_amount:+.4f} m ({correction_ratio:+.2f}%)</span>"

            # 高度高亮显示（带背景色）
            if ship.height > 0:
                height_display = f"<span style='background: #c6f6d5; color: #22543d; padding: 2px 8px; border-radius: 4px; font-weight: bold;'>{ship.height:.2f} m</span>"
            else:
                height_display = f"<span style='background: #fed7d7; color: #742a2a; padding: 2px 8px; border-radius: 4px; font-weight: bold;'>未计算</span>"

            html += f"""
            <div style='background: white; border: 1px solid #28a745; border-radius: 3px; padding: 10px; margin-bottom: 10px;'>
                <div style='background: #28a745; color: white; padding: 6px 10px; border-radius: 2px; margin-bottom: 8px;'>
                    <span style='font-weight: bold; font-size: 11pt;'>船舶{i + 1}</span>
                    <span style='float: right; font-size: 10pt;'>置信度: {ship.confidence:.2%} | 高度: {height_display}</span>
                </div>

                <table style='width: 100%; font-size: 10pt; color: #333; white-space: nowrap; border-collapse: separate; border-spacing: 60px 12px;' cellpadding='6'>
                    <tr>
                        <td style='color: #4a5568;'>检测框: x1={x1}, y1={y1}, x2={x2}, y2={y2}</td>
                        <td style='color: #4a5568;'>像素高度: {pixel_height} px</td>
                    </tr>
                    <tr>
                        <td style='color: #4a5568;'>原始高度: {raw_height_text}</td>
                        <td style='color: #4a5568;'>测量高度: {height_text}</td>
                    </tr>
                    <tr>
                        <td style='color: #4a5568;'>距离: {distance_text}</td>
                        <td style='color: #4a5568;'>改正量: {correction_text}</td>
                    </tr>
 """

            html += "</table></div>"

        self.ships_result_text.setHtml(html)

    def update_ocr_info(self, params):
        """更新参数信息显示"""
        valid = params.get('valid', False)
        params_identified = params.get('params_identified', False)
        identified_params = params.get('identified_params', {})

        # 构建显示文本
        display_text = ""

        # 参数设置状态
        if valid:
            display_text += "[状态] 相机参数设置成功\n"
        elif params_identified:
            display_text += "[状态] 部分参数已设置\n"
        else:
            display_text += "[状态] 相机参数未设置\n"

        display_text += "\n"

        # 已设置的参数
        if identified_params:
            display_text += "[已设置参数]\n"
            for key, value in identified_params.items():
                display_text += f"  {key}: {value}\n"
        else:
            display_text += "[已设置参数] (空)\n"

        self.ocr_text.setText(display_text)

    def _update_error_panel(self, ships_info, error_details=None):
        """更新误差修正面板"""
        if error_details is None:
            error_details = {}

        self.error_panel.update_error_details(error_details, ships_info)

    #3.22 12 23存档
    """def _add_measurement_record(self, ships_info, params):
        #添加测量记录到历史
        timestamp = QDateTime.currentDateTime().toString("hh:mm:ss")
        self.history_panel.add_measurement(timestamp, ships_info, params)

        # 新增：写入数据库
        if ships_info and params:
            # 1. 获取当前文件路径
            current_file = self.current_image_path
            is_image_mode = True  # 默认标记为图片模式

            # 如果没有图片路径，尝试获取视频路径
            if not current_file:
                if hasattr(self, 'video_thread') and self.video_thread:
                    current_file = self.video_thread.video_path
                    is_image_mode = False  # 标记为视频模式

            # 只有获取到了有效文件路径才进行数据库操作
            if current_file:
                for ship in ships_info:
                    try:
                        # 2. 根据模式决定填入哪个字段
                        img_path = current_file if is_image_mode else None
                        vid_path = None if is_image_mode else current_file

                        self.db_manager.insert_measurement(
                            raw_height=ship.raw_height,
                            corrected_height=ship.height,
                            confidence=ship.confidence,
                            laser_distance=ship.used_distance,
                            focal_length_mm=params.get('f_mm', 0),
                            fov_deg=params.get('fov_w_deg', 0),
                            pan_deg=params.get('pan_deg', 0),
                            tilt_deg=params.get('tilt_deg', 0),
                            image_path=img_path,
                            video_path=vid_path
                        )
                    except Exception as e:
                        print(f"数据库写入失败: {e}")"""
    #3.22 12 34 更新
    def _add_measurement_record(self, ships_info, params):
        """添加测量记录到历史"""
        timestamp = QDateTime.currentDateTime().toString("hh:mm:ss")
        self.history_panel.add_measurement(timestamp, ships_info, params)

        # 新增：写入数据库
        if ships_info and params:
            #3.22 23 23更新
            # 新增：写入数据库
            # 1. 基础验证：确保有船舶信息和参数
            if not ships_info or not params:
                return

            # 2. 参数有效性验证：确保参数中包含必要字段
            required_params = ['f_mm', 'fov_w_deg', 'pan_deg', 'tilt_deg']
            if not all(key in params for key in required_params):
                print(f"[数据库写入] 参数不完整，跳过写入")
                return

            # 3. 船舶信息验证：确保至少有一艘船舶且高度有效
            valid_ships = [ship for ship in ships_info if ship.height > 0 and ship.confidence > 0]
            if not valid_ships:
                print(f"[数据库写入] 没有有效的船舶数据，跳过写入")
                return
            # 4. 判断当前是图片模式还是视频模式
            # 逻辑：优先检查是否有正在运行的视频线程，如果有，则视为视频模式
            is_video_mode = False
            if hasattr(self, 'video_thread') and self.video_thread is not None and self.video_thread.isRunning():
                is_video_mode = True

            # 2. 获取当前文件路径
            current_file = None
            if is_video_mode:
                # 视频模式：从视频线程获取路径
                if hasattr(self, 'video_thread') and self.video_thread:
                    current_file = self.video_thread.video_path
            else:
                # 图片模式：从主窗口获取路径
                current_file = self.current_image_path

            # 只有获取到了有效文件路径才进行数据库操作
            if current_file:
                for ship in ships_info:
                    try:
                        # 3. 根据模式决定填入哪个字段
                        img_path = current_file if not is_video_mode else None
                        vid_path = current_file if is_video_mode else None

                        # 4. 获取OSD时间戳
                        osd_time = self.img_timestamp_label.text().strip()
                        if osd_time == "--":
                            osd_time = None
                        
                        # 5. 获取MMSI (如果AIS追踪开启)
                        current_mmsi = '0'
                        if hasattr(self, '_ais_tracking_active') and self._ais_tracking_active:
                            if hasattr(self, 'ais_mmsi_edit'):
                                current_mmsi = self.ais_mmsi_edit.text().strip() or '0'
                            elif hasattr(self, 'mmsi_input'):
                                current_mmsi = self.mmsi_input.text().strip() or '0'

                        # 6. 关键修改：显式指定 source_type 和 custom_timestamp
                        source_type = 'video' if is_video_mode else 'image'

                        self.db_manager.insert_measurement(
                            raw_height=ship.raw_height,
                            corrected_height=ship.height,
                            confidence=ship.confidence,
                            laser_distance=ship.used_distance,
                            focal_length_mm=params.get('f_mm', 0),
                            fov_deg=params.get('fov_w_deg', 0),
                            pan_deg=params.get('pan_deg', 0),
                            tilt_deg=params.get('tilt_deg', 0),
                            image_path=img_path,
                            video_path=vid_path,
                            source_type=source_type,
                            mmsi=current_mmsi,
                            custom_timestamp=osd_time
                        )
                    except Exception as e:
                        print(f"数据库写入失败: {e}")

    def _import_custom_model(self):
        """导入自定义模型文件"""
        from PyQt5.QtWidgets import QFileDialog
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "模型文件 (*.pt *.pth);;所有文件 (*)"
        )
        if file_path:
            self.custom_model_path = file_path
            # 添加到下拉框（如果尚未添加）
            model_name = file_path.split("/")[-1].split("\\")[-1]
            existing_items = [self.model_combo.itemText(i) for i in range(self.model_combo.count())]
            if model_name not in existing_items:
                self.model_combo.addItem(model_name, file_path)
                # 选中新添加的模型
                self.model_combo.setCurrentIndex(self.model_combo.count() - 1)
            else:
                # 选中已存在的模型
                index = existing_items.index(model_name)
                self.model_combo.setCurrentIndex(index)

    def _on_model_changed(self, index):
        """模型切换处理"""
        model_data = self.model_combo.itemData(index)
        if model_data == "default":
            # 使用默认模型
            self.current_model_path = None
            self.detector.load_model(None)  # 恢复默认模型
            self.status_label.setText("已切换到默认模型")
            self.status_label.setStyleSheet("""
                font-weight: bold;
                color: #38a169;
                font-size: 11pt;
                padding: 6px 16px;
                background-color: #c6f6d5;
                border-radius: 20px;
            """)
        else:
            # 使用自定义模型
            self.current_model_path = model_data
            self.detector.load_model(model_data)  # 加载自定义模型
            model_name = self.model_combo.currentText()
            self.status_label.setText(f"已加载: {model_name}")
            self.status_label.setStyleSheet("""
                font-weight: bold;
                color: #3182ce;
                font-size: 11pt;
                padding: 6px 16px;
                background-color: #bee3f8;
                border-radius: 20px;
            """)

    def _on_freq_changed(self, index):
        """检测频率切换处理（Hz：每秒检测N次）"""
        freq_text = self.freq_combo.currentText()
        # Hz格式: 1Hz=每秒1次, 2Hz=每秒2次, 5Hz=每秒5次, 10Hz=每秒10次

        # 解析频率值（Hz）
        old_hz = self.detect_hz
        if "1HZ" in freq_text.upper():
            self.detect_hz = 1
        elif "2HZ" in freq_text.upper():
            self.detect_hz = 2
        elif "5HZ" in freq_text.upper():
            self.detect_hz = 5
        elif "10HZ" in freq_text.upper():
            self.detect_hz = 10

        print(f"[频率切换] 从 {old_hz}Hz 切换到 {self.detect_hz}Hz")

        self.status_label.setText(f"检测频率: {freq_text}")

        # 如果视频线程存在，直接更新检测频率（每秒检测N次）
        if hasattr(self, 'video_thread') and self.video_thread is not None:
            try:
                # 直接调用更新方法
                self.video_thread.update_detect_hz(self.detect_hz)
                print(f"[频率切换] 已更新视频线程的检测频率")
            except Exception as e:
                print(f"[频率切换] 更新失败: {e}")
        else:
            print(f"[频率切换] 视频线程不存在，跳过更新")

    def closeEvent(self, event):
        """关闭窗口时停止视频线程"""
        self.stop_video()
        event.accept()


# ========== 必须的创建窗口函数 ==========
def create_main_window(detector):
    """创建主窗口 (如果已存在 app 则复用)"""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    
    try:
        apply_stylesheet(app, theme='light_blue_600.xml')  # 美化主题
    except Exception as e:
        print(f"应用主题失败: {e}")
        
    window = ShipHeightMainWindow(detector)
    return app, window
