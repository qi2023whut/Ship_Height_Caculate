# Core/measurement/detector.py
"""
船舶检测与高度测量引擎

严格按照交底书《基于视觉感知的船舶水上高度测量方法》的 A~F 步骤组织：

    步骤 A  预处理       暗通道去雾 / CLAHE / 高斯-中值-NLM-双边降噪 / Unsharp
    步骤 B  目标检测     YOLO11n，CIoU 损失，NMS 0.45，置信度 0.25~0.35
    步骤 C  水线定位     ROI(Δp=10~20px) + ESPCN 超分 + HED + Farneback/LK 光流
                        + Hough 水线 + 加权最小二乘 + 卡尔曼时序滤波
    步骤 D  参数获取     内参 K、外参 R|t、激光测距距离 D
    步骤 E  高度计算     针孔模型 H = h·d/f，四坐标系 WCS/CCS/ICS/PCS
    步骤 F  误差改正     F1 边缘(分割) / F2 姿态(远近距离图匹配) / F3 终式

在此基础上，本模块额外整合：
- **目标跟踪**（Core/tracking）：卡尔曼 + 匈牙利匹配，跨帧连续航迹
- **图像分割**（Core/segmentation）：HED 边缘先验 + Mask R-CNN/SFT + 精确轮廓
- **姿态改正**（Core/correction）：远景参考图 ↔ 近景待校正图的 ORB 匹配与透视纠正
- **数据库持久化**（Core/database）：航迹与观测写库
"""
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from ..utils.app_paths import get_debug_log_path
from ..utils.fov import DEFAULT_SENSOR_WIDTH_MM, FOV_AXIS_HORIZONTAL
from ..camera.params_parser import parse_camera_params
from ..correction import HeightErrorCorrector
from ..enhancement.image_enhancement import ImageEnhancer
from ..segmentation import ShipSegmenter
from ..tracking import ShipTracker
from ..tracking.signal_filters import MedianWindowFilter
from ..waterline.optical_flow import ShipEdgeExtractor
from .drawing import default_draw_options, draw_results
from .edge_gate import EdgeStabilityGate
from .geometry import PinholeHeightModel
from .types import ShipDetectionResult


# ============================================================================
# 激光测距配置（重要：后续修改位置）
# ============================================================================

# 固定激光距离（单位：米）
# 0表示未设置，用户必须在手动参数中输入或从硬件获取
DEFAULT_LASER_DISTANCE = 0.0

# 激光测距数据来源配置
# 'manual': 手动输入（默认）
# 'hardware': 从硬件获取
LASER_DISTANCE_SOURCE = 'manual'

# 激光测距误差参数
LASER_ERROR_MODEL = {
    'systematic_error': 0.01,     # 系统误差（1%）
    'random_error': 0.005,         # 随机误差（0.5%）
    'range_dependent': True,       # 是否考虑距离相关性
}


class ShipDetector:

    #: 去除范围（类级兜底）：部分构造出来的检测器（自检脚本里的最小实例）
    #: 也读得到这个属性，不会因为 AttributeError 而把尾迹整条吞掉
    _erase_regions: Tuple[Tuple[int, int, int, int], ...] = ()
    """船舶检测器（A~F 全流程）"""

    # ------------------------------------------------------------------
    # 分割精化 / 边缘融合的可调参数（类属性，实例上可覆盖）
    # ------------------------------------------------------------------

    #: 分割给出的上/下边缘要达到的最低置信度，低于该值则该边缘不采用
    seg_edge_min_confidence: float = 0.3

    #: 精化边缘允许超出检测框的最大比例（相对框高 bh）。
    #: 例：框高 100 px、expand_ratio=0.5 → 上边缘最多比框顶高 50 px，
    #:     下边缘最多比框底低 50 px。超出说明分割证据不可信，退回检测框。
    seg_edge_expand_ratio: float = 0.5

    #: 上下边缘 ROI 精细分割：检测框的上/下边缘各向外扩展的像素数。
    #: 扩展出来的窄带正好罩住桅杆顶与水线，是检测框最容易偏的两处，
    #: 窄带内再做一次精细分割（GrabCut），像素高度因此更准。
    seg_edge_roi_expand_px: int = 12

    #: 是否启用上下边缘 ROI 精细分割
    seg_edge_roi_refine: bool = True

    #: 光流水线的最低置信度，低于该值视为"不可信"，回退到分割下边缘
    flow_min_confidence: float = 0.5

    #: 光流水线相对检测框底边的最大跳变比例，超过则判为跳变并丢弃
    flow_max_jump_ratio: float = 0.3

    #: 分割器加载失败后的重试冷却（秒）。
    #: 加载失败可能是瞬时故障（文件被占用、内存紧张），
    #: 冷却结束后允许再试一次，避免一次偶发失败就整个会话都放弃分割。
    SEGMENTER_RETRY_COOLDOWN: float = 20.0

    #: 距离平滑窗口的**唯一**键（第三十一轮）。
    #: 距离来源（AIS / OCR / 手动 / 固定值）会逐帧翻转，
    #: 按来源分路会让每条路的窗口几乎都是冷的，"平滑"形同虚设。
    DISTANCE_FILTER_KEY: str = 'distance'

    # ------------------------------------------------------------------
    def __init__(self,
                 model_path: str = None,
                 class_id: int = 0,
                 min_confidence: float = 0.25,
                 min_ship_area: int = 100,
                 use_error_correction: bool = True,
                 use_optical_flow: bool = False,
                 use_image_enhancement: bool = False,
                 use_super_resolution: bool = False,
                 load_progress_callback=None,
                 use_tracking: bool = True,
                 use_segmentation: bool = True,
                 track_store: Optional[Any] = None,
                 segmentation_model: Optional[str] = None):
        """
        初始化船舶检测器

        :param model_path: YOLO模型路径
        :param class_id: 船舶类别ID（根据数据集调整）
        :param min_confidence: 最小置信度阈值（0-1）。
            交底书步骤 B 规定置信度取 **0.25~0.35**，这里取下限 0.25：
            多船画面里远处的船置信度本来就低，用 0.3 会把第二、三条船
            直接滤掉，用户看到的就是"只检测出一条"。
        :param min_ship_area: 最小船舶面积（像素）
        :param use_error_correction: 是否使用误差改正
        :param use_optical_flow: 是否使用光流法边缘检测
        :param use_image_enhancement: 是否使用图像增强
        :param use_super_resolution: 是否使用超分辨率重建
        :param use_tracking: 是否启用多目标跟踪（跨帧连续航迹）
        :param use_segmentation: 是否启用图像分割精化边缘
        :param track_store: 可选的 TrackStore，用于把航迹写库
        :param segmentation_model: 分割模型权重路径（None 自动搜索）
        """
        if model_path is None:
            raise ValueError("必须指定模型路径")

        if load_progress_callback:
            load_progress_callback(30, "正在加载 YOLO11 模型并检测 GPU 环境...")
        self.model = YOLO(model_path)

        # 检测参数
        self.min_confidence = min_confidence
        self.min_ship_area = min_ship_area
        self._configured_class_id = class_id
        self.class_id = self._ship_class(self.model, class_id)

        # 激光测距参数
        self.laser_distance = DEFAULT_LASER_DISTANCE
        self.laser_distance_source = LASER_DISTANCE_SOURCE
        self.fixed_laser_distance = DEFAULT_LASER_DISTANCE  # UI兼容属性

        # 功能开关
        self.use_error_correction = use_error_correction
        self.use_optical_flow = use_optical_flow
        self.use_image_enhancement = use_image_enhancement
        self.use_super_resolution = use_super_resolution
        self.use_tracking = use_tracking
        self.use_segmentation = use_segmentation
        # 水线检测（Canny 船体结构密度塌陷法）开关。
        # 它与"光流"是两件事：光流只负责帧间运动补偿，
        # 水线检测负责在当前帧定位船-水交界，因此独立开关、默认开启。
        self.use_waterline_detection = True
        # ---- OSD OCR 的识别节奏：跟随检测频率 ----
        # 需求："OCR 识别最好还是一帧识别一次（根据检测频率来，
        # 例如视频 1 Hz 那就每秒识别一次）"：detect_hz=1 → 每 1 秒识别一次，
        # detect_hz=10 → 每 0.1 秒一次；set_ocr_refresh_interval() 可覆盖。
        # 计时从**一次识别的开始**算起（单次 OCR 要 ~1 s，从结束算起则节流失效）。
        self.detect_hz: float = 1.0
        self._ocr_interval_override: Optional[float] = None
        self.ocr_refresh_interval: float = 1.0 / self.detect_hz
        self._ocr_param_cache: Optional[Dict] = None
        self._ocr_param_cache_time: float = 0.0
        # 按航迹缓存"分割精化结果"：
        # 分割（GrabCut）是整条视频链路最耗时的一步（单船约 2 s），
        # 而同一艘船的"上/下边缘相对检测框的偏移"在若干帧内基本不变。
        # 因此按 track_id 缓存偏移量，隔若干帧才重新分割一次。
        self.seg_cache_frames = 10          # 缓存有效期（帧）
        self._seg_cache: Dict[int, Dict] = {}
        self._frame_index = 0

        # ---- 手动框选的 ROI（需求 18）----
        # 用户在画面上拖出来的矩形框，框内单独做检测 + 跟踪，
        # 用来补模型漏检的船；与自动检测完全独立。
        self._manual_rois: List[Tuple[int, int, int, int]] = []
        self._roi_trackers: Dict[int, Any] = {}

        # ---- 去除范围（交付需求：画一个区域，去掉区域内的检测框）----
        # 用户在画面上拖出来的"要去掉"矩形，落在里面的检测框
        # （**自动检出的也算**）会被彻底剔除：不画框、不进结果面板、
        # 不计入状态栏计数。
        self._erase_regions: List[Tuple[int, int, int, int]] = []

        # 记录具体的增强和超分选项
        self.sr_methods = []       # e.g., ['bicubic']
        self.sr_scale = 2.0
        self.enhancement_methods = []  # e.g., ['dehaze', 'sharpen']
        self.optical_methods = []      # e.g., ['lk', 'fb']

        # 标注绘制选项（尾迹开关、尾迹条数等，由界面下发）
        self.draw_options: Dict[str, Any] = default_draw_options()

        # 子模块初始化
        self.height_corrector = HeightErrorCorrector() if use_error_correction else None
        self.edge_extractor = ShipEdgeExtractor(use_optical_flow=use_optical_flow)
        self.edge_extractor.set_shared_model(self.model)  # 共享YOLO模型避免重复加载
        # 第二十七轮（需求4）：水线搜索 ROI 的扩展量 = 「边缘 ROI 扩展」
        # （默认 12 px）—— 检测框底边上下各扩展同样的数值。
        self.edge_extractor.set_waterline_roi_expand(
            self.seg_edge_roi_expand_px)        # ── 时序稳定性闸门（第二十六轮新增）────────────────────────────
        #
        # 三组对照实验的共同结论：问题不在"某个算法的精度"，
        # 而在**逐帧独立取值** —— 每帧都挑一个当帧最优下边缘，
        # 帧与帧之间可以差十几像素，时序曲线上于是全是毛刺。
        #
        # 闸门按航迹维护"最近若干帧被采信过的值"，
        # 用中位数 + MAD 判离群：离群就换下一个候选，
        # 全都离群就保持上次有效值（宁可短暂沿用，也不让曲线跳）。
        self._edge_gate = EdgeStabilityGate()
        # ---- 上边缘的时序闸门（第二十八轮需求3）--------------------------
        #
        # 以前只有**下边缘**与**像素高度**两道闸门，**上边缘**是直接
        # 取分割掩膜的顶行 —— 分割掩膜的顶行逐帧会抖（船顶的桅杆、
        # 栏杆、集装箱边界都在那附近），抖动直接进到像素高度里。
        # 现在上边缘也走一道**独立**的闸门（独立实例 = 独立历史，
        # 不会与下边缘/像素高度互相污染）。
        self._top_gate = EdgeStabilityGate(history_size=12, abs_tolerance=5.0)
        # ---- 第三十轮（需求2）：距离的稳健平滑 ----------------------------
        #
        # 高度 H = h·d/f 对距离是 **1:1 线性**的 ——
        # 距离抖 3%，高度就抖 3%（几米量级），
        # 与像素抖动同量级甚至更大。OCR 测距最容易抖。
        #
        # 第三十一轮：**单一**窗口（不再按来源分路）——
        # 距离来源会逐帧翻转，分路时每条路的窗口几乎都是冷的，
        # "平滑"退化成照抄原值，距离抖动 1:1 传进高度。
        # "换设置"的场景由 20% 突变规则兜住（清窗 + 直接采信）。
        self._distance_filter = MedianWindowFilter(window=3, hampel=True,
                                                   n_sigma=3.0)
        self._distance_last_raw: Dict[str, float] = {}
        self.image_enhancer = ImageEnhancer()

        # ---- ORB 预热（第二十六轮性能优化）------------------------------
        #
        # OpenCV 的 ORB 在进程内第一次 detectAndCompute 要 ~1.2 s
        # （一次性初始化，与图像大小无关）。这 1.2 s 落在视频第一帧上，
        # 用户看到的就是"开头卡一下"。这里用后台线程提前热身。
        self._warmup_pose_backend()

        # ---- 目标跟踪（Core/tracking）----
        self.track_store = track_store
        # auto_persist=False：落库统一在测高之后做一次（_sync_track_heights），
        # 否则每帧每条船会写两遍库，且第一遍写的是测高前的旧高度。
        self.tracker = ShipTracker(track_store=track_store, auto_persist=False) if use_tracking else None

        # ---- 图像分割（Core/segmentation）----
        self.segmentation_model_path = segmentation_model
        self.segmenter: Optional[ShipSegmenter] = None
        self._segmenter_init_failed = False
        self._segmenter_failed_at = 0.0
        if use_segmentation:
            self._ensure_segmenter()

        # 前一帧（用于光流法）
        self.prev_img = None

        # 统计信息
        self.detection_count = 0
        self.total_height = 0.0

        # 保存默认模型路径
        self.default_model_path = model_path

        # 姿态改正（F2）：远景参考图管理
        self._pose_frame_interval = 5   # 每隔几帧做一次参考图候选评估
        self._last_pose_distance: Optional[float] = None
        self._pose_info: Dict = {}

        # 参数缓存
        self.params: Dict = {}

        # ---- 目标船身份（MMSI）----
        # 统一用 MMSI 作为船的身份标识：界面显示、数据库主键、航迹 UID 都用它，
        # 这样同一艘船换一段视频/换一次会话，ID 不会又变一次。
        self.target_mmsi: str = ''

        # ---- 桥梁超高预警 ----
        # 阈值由界面设置；超了就回调通知（只记时刻信息，不存图片）
        self.bridge_threshold_m: float = 0.0
        #: 各等级的绝对触发高度 ``{等级名: 米}``（空 = 按净空取默认值）
        self.bridge_levels: Dict[str, float] = {}
        self.alert_enabled: bool = True
        self.alert_callback = None      # Callable[[dict], None]

        # 当前数据来源（超高事件要记"哪段视频的第几帧"）
        # 只存路径字符串 —— 不存图片快照，视频逐帧截图会吃光内存
        self.source_context: Dict[str, Any] = {
            'source_type': 'image',
            'source_path': '',
        }

        self._lock = threading.RLock()

        # 强制预初始化并暖机 OCR 模型（保证主界面出来后极速响应）
        self._warmup_ocr(load_progress_callback)

    # ------------------------------------------------------------------
    def set_optical_methods(self, methods) -> list:
        """设置水线检测用的光流方法

        界面「增强功能 → 光流法」里勾的是 Lucas-Kanade 还是 Farneback，
        由这里**统一下发**给边缘/水线提取器。

        以前界面只是把选择写进 ``self.optical_methods``，而只有 AIS 重检测
        那一路会去读它 —— 图片、视频的常规测高一直用默认的 Farneback，
        界面上勾的 Lucas-Kanade 实际不生效。现在所有测高链路共用这里。

        :param methods: ``['lk']`` / ``['fb']``（可同时给两个，取第一个）
        :return: 实际生效的方法列表
        """
        allowed = ('lk', 'fb', 'lucas_kanade', 'farneback')
        picked = []
        for m in (methods or []):
            key = str(m).strip().lower()
            if key in allowed and key not in picked:
                picked.append(key)
        self.optical_methods = picked
        try:
            self.edge_extractor.set_method(picked[0] if picked else 'fb')
        except Exception as exc:
            print(f"[光流] 设置光流方法失败: {exc}")
        return self.optical_methods

    # ------------------------------------------------------------------
    def _warmup_ocr(self, load_progress_callback):
        """预热 OCR 模型"""
        if load_progress_callback:
            load_progress_callback(70, "正在加载极速 OCR 引擎并预热...")
        try:
            from ..ocr import ImageParamRecognizer, get_ocr_model_dirs
            m_root, _, _ = get_ocr_model_dirs()
            self._param_recognizer = ImageParamRecognizer(backend="rapid", model_root=m_root)

            dummy = np.zeros((1024, 1280, 3), dtype=np.uint8)
            cv2.putText(dummy, "WARMUP TEST", (100, 100), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 255, 255), 2)
            self._param_recognizer.recognize_from_image(dummy)
            print("OCR 深度热身完成！")
            if load_progress_callback:
                load_progress_callback(100, "系统就绪")
        except Exception as e:
            print(f"OCR初始化遇到问题: {e}")

    # ------------------------------------------------------------------
    def _debug_log(self, message: str):
        try:
            with open(get_debug_log_path(), 'a', encoding='utf-8') as f:
                f.write(message)
        except Exception:
            pass

    # ==================================================================
    # 步骤 D：参数管理
    # ==================================================================
    def update_params(self, new_params: Dict):
        """
        更新计算引擎的全局参数，并强制重算内参

        :param new_params: 包含焦距、角度等的新参数字典
        """
        if not hasattr(self, 'params') or self.params is None:
            self.params = {}

        for k, v in (new_params or {}).items():
            if v is not None:
                self.params[k] = v

        if 'laser_distance' in self.params:
            self.set_laser_distance(self.params['laser_distance'])

        p = self.params
        W_img = float(p.get('W_img')) if p.get('W_img') is not None else 1280.0
        H_img = float(p.get('H_img')) if p.get('H_img') is not None else 1024.0

        c_x = float(p.get('c_x')) if p.get('c_x') is not None else W_img / 2.0
        c_y = float(p.get('c_y')) if p.get('c_y') is not None else H_img / 2.0

        p['W_img'], p['H_img'] = W_img, H_img
        p['c_x'], p['c_y'] = c_x, c_y

        # 优先级1：视场角 FOV → 像素焦距
        if p.get('fov_w_deg') is not None and str(p.get('fov_w_deg')).strip():
            try:
                fov_rad = math.radians(float(p['fov_w_deg']))
                if fov_rad > 0:
                    f_y = W_img / (2 * math.tan(fov_rad / 2))
                    p['f_y'] = f_y
                    p['f_x'] = f_y
                    p['valid'] = True
                    print(f"[引擎] 基于 FOV ({p['fov_w_deg']}°) 重算像素焦距: {f_y:.2f}")
                    self._debug_log(f"Updated f_y from FOV to: {f_y}\n")
            except Exception as e:
                print(f"FOV解析失败: {e}")
                self._debug_log(f"FOV parse error: {e}\n")

        # 优先级2：物理焦距 f_mm（没有视场角时，借传感器宽度反推像素焦距）
        elif p.get('f_mm') is not None and str(p.get('f_mm')).strip():
            try:
                f_mm = float(p.get('f_mm'))
                W_sensor = p.get('W_sensor')

                # W_sensor 缺失或为 0 都视为"未知"
                if not W_sensor:
                    old_fov = p.get('fov_w_deg') or p.get('fov_deg')
                    if old_fov:
                        W_sensor = 2 * f_mm * math.tan(math.radians(float(old_fov)) / 2)
                    else:
                        # 缺省传感器宽度是**假设值**（约 1/1.8 英寸靶面），
                        # 不是标定结果 —— 打标记，界面需提示。
                        W_sensor = DEFAULT_SENSOR_WIDTH_MM
                        p['sensor_width_assumed'] = True

                s = W_sensor / W_img
                f_y = f_mm / s
                p['f_y'] = f_y
                p['f_x'] = f_y
                p['valid'] = True
                p['W_sensor'] = W_sensor

                computed_fov = math.degrees(2 * math.atan(W_sensor / (2 * f_mm)))
                p['fov_deg'] = computed_fov
                p['fov_w_deg'] = computed_fov

                print(f"[引擎] 基于物理焦距 ({f_mm}mm) 重算像素焦距: {f_y:.2f}, "
                      f"反推 FOV: {computed_fov:.2f}°")
                if p.get('sensor_width_assumed'):
                    print(f"[引擎] 注意：视场角缺失，传感器宽度按缺省假设值 "
                          f"{W_sensor}mm 反推，测高结果与该假设同比例相关")
            except Exception as e:
                print(f"焦距解析失败: {e}")

        # 更新内参矩阵 K（交底书步骤 D）
        if p.get('f_y'):
            p['K'] = np.array([[p.get('f_x', p['f_y']), 0, c_x],
                               [0, p['f_y'], c_y],
                               [0, 0, 1]])

    # ==================================================================
    # 步骤 E：高度计算
    # ==================================================================
    def calculate_ship_height(self, ship: ShipDetectionResult, params: Dict = None):
        """
        根据给定的参数重新计算单艘船舶的高度（不改动检测框）

        :param ship: 船舶检测结果对象
        :param params: 可选的新参数字典，None 则使用引擎内部当前参数
        """
        if params:
            self.update_params(params)

        p = getattr(self, 'params', {})
        if not p.get('valid') or not p.get('f_y'):
            return

        try:
            model = PinholeHeightModel(p)
            if not model.is_valid:
                return

            ship_y_water = int(ship.y_water)
            ship_y_top = int(ship.y_top)

            self._debug_log(
                f"calc height: f_y={model.focal_px}, c_y={model.principal_y}, "
                f"tilt={math.degrees(model.tilt_rad):.3f}deg, d={model.distance}\n"
            )
            self._debug_log(
                f"calc height inputs: y_water={ship_y_water}, y_top={ship_y_top}\n"
            )

            # 与检测链路保持同一套基线约定：
            #   改正前 = 检测框测高，改正后 = 精化边缘 + 姿态改正
            bbox_tuple = (int(ship.bbox[0]), int(ship.bbox[1]),
                          int(ship.bbox[2]), int(ship.bbox[3]))
            measurement_bbox = model.height_between(bbox_tuple[1], bbox_tuple[3])
            refined_height = model.height_between(
                ship_y_top, ship_y_water).metric_height
            ship.raw_height = measurement_bbox.metric_height
            ship.used_distance = model.distance

            if self.use_error_correction and self.height_corrector:
                p = dict(p)
                p['height_before_edge_m'] = float(ship.raw_height)
                p['height_after_edge_m'] = float(refined_height)
                p['edge_correction_applied'] = True
                p.setdefault('edge_error_px',
                             float((ship_y_water - ship_y_top)
                                   - (bbox_tuple[3] - bbox_tuple[1])))
                correction = self.height_corrector.correct_height(
                    float(ship.raw_height), p, bbox_tuple)
                ship.height = correction['height']
                ship.error_analysis = correction['error_analysis']
            else:
                # 同 _process_detection：关闭误差改正不等于关闭边缘精化，
                # 高度仍取"分割顶点 → 分割底部 / 水线"的精化结果。
                ship.height = refined_height

            ship.height = round(ship.height, 2)
            ship.raw_height = round(ship.raw_height, 2)
            self._debug_log(
                f"SUCCESSfully generated new height! raw={ship.raw_height}, "
                f"corrected={ship.height}\n"
            )
        except Exception as e:
            self._debug_log(f"EXCEPTION in calc_height: {e}\n")
            print(f"重新计算高度失败: {e}")

    # ==================================================================
    # 模型与测距配置
    # ==================================================================
    @staticmethod
    def _ship_class(model, configured: int) -> int:
        # 单类别自训权重通常使用 0，通用 COCO 权重中的 0 却是 person。
        names = getattr(model, 'names', None)
        if not names:
            return configured
        labels = names if isinstance(names, dict) else dict(enumerate(names))
        ships = [int(i) for i, label in labels.items()
                 if str(label).strip().lower() in {'boat', 'ship', 'vessel', '船', '船舶'}]
        if configured in ships:
            return configured
        if ships:
            return ships[0]
        if configured in labels and (len(labels) == 1 or configured != 0):
            return configured
        raise ValueError('该模型未找到船舶类别，请选择船舶检测权重')

    def load_model(self, model_path: str):
        """先验证新权重，再在同一把锁内切换模型和类别。"""
        model = YOLO(model_path or self.default_model_path)
        class_id = self._ship_class(model, self._configured_class_id)
        with self._lock:
            self.model, self.class_id = model, class_id

    def get_laser_distance(self, img: np.ndarray, params: Dict) -> float:
        """
        获取激光测距数据

        数据源由 :meth:`set_laser_distance_source` 决定：

        - ``ocr``    ：用 OCR 从 OSD 读出的激光距离（Core/ocr 解析结果）
        - ``fixed``  ：固定默认值
        - ``serial`` / ``network`` / ``hardware``：走硬件接口
          （Core/hardware/hardware_interface.py）；``hardware`` 不区分传输方式，
          用于模拟模式 —— 它给的是**固定占位值**，不是实测。

        :param img: 输入图像
        :param params: 相机参数字典
        :return: 激光测距距离（米）
        """
        source = self.laser_distance_source

        if source == 'ocr':
            ocr_distance = params.get('laser_distance')
            if ocr_distance is not None:
                print(f"从OCR获取激光距离: {ocr_distance}m")
                return float(ocr_distance)
            print("OCR未检测到激光距离，使用固定值")
            return DEFAULT_LASER_DISTANCE

        if source in ('fixed', 'manual'):
            # 手动/固定距离：set_laser_distance() 设进来的那个值。
            # 原来这里直接返回常量 0.0，set_laser_distance 形同虚设。
            return self.laser_distance

        if source in ('serial', 'network', 'hardware'):
            # 硬件测距：由 UI 连接好的激光测距仪提供距离
            manager = None
            try:
                from ..hardware.hardware_interface import get_hardware_manager
                manager = get_hardware_manager()
                distance = manager.get_laser_distance()
            except Exception as e:
                print(f"硬件测距调用失败({e})，使用固定值")
                distance = None
            if distance:
                label = manager.laser_source_label() if manager else source
                print(f"从{label}获取激光距离: {distance}m")
                return float(distance)
            print(f"硬件({source})未返回有效距离，使用固定值")
            return DEFAULT_LASER_DISTANCE

        return DEFAULT_LASER_DISTANCE

    def set_laser_distance(self, distance: float):
        """设置激光测距距离（米）"""
        self.laser_distance = distance
        self.fixed_laser_distance = distance
        print(f"激光测距距离已设置为: {distance}米")

    def set_laser_distance_source(self, source: str):
        """设置激光测距数据源 ('fixed', 'ocr', 'serial', 'network', 'hardware')

        ``hardware`` 表示"走硬件接口但不区分传输方式"（例如模拟模式）；
        ``serial`` / ``network`` 则指明具体走哪条链路。
        """
        if source in ['fixed', 'ocr', 'serial', 'network', 'hardware']:
            self.laser_distance_source = source
            print(f"激光测距数据源已设置为: {source}")
        else:
            raise ValueError(f"无效的数据源类型: {source}")

    # ==================================================================
    # 步骤 A：图像预处理
    # ==================================================================
    def preprocess_image(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        图像预处理（双通道：AI检测通道 + 视觉显示通道）

        :param img: 输入图像
        :return: (原始图像, AI检测图像, 视觉显示图像, 尺寸信息字典)
        """
        # 三份全图拷贝（1920x1080x3 每份 ~6 MB）是纯浪费：
        #   · processed_detect 只被**读**（YOLO 推理 / 增强输入），增强函数
        #     内部自己会 copy，返回的是新数组；
        #   · processed_display 只被 draw_results 读，而 draw_results 拿到的是
        #     调用方给的**可写副本**（见 _detect_ships 里的 display_img.copy()）；
        #   · original 只被读（检测回退 / 姿态参考帧 / 上一帧缓存）。
        # 所以这里全部**不复制**，需要可写副本的地方各自复制一次即可。
        original = img
        processed_detect = img
        processed_display = img

        h_orig, w_orig = original.shape[:2]
        size_info = {
            'original_size': (h_orig, w_orig),
            'processed_size': None,
            'scale_x': 1.0,
            'scale_y': 1.0,
        }

        # 1. 图像增强（双路径）
        if self.use_image_enhancement:
            try:
                from ..enhancement.image_enhancement import build_enhancement_methods
                is_sr = getattr(self, 'use_super_resolution', False)
                # 与显示链路共用同一份映射（见 image_enhancement.build_enhancement_methods）
                methods = build_enhancement_methods(
                    getattr(self, 'enhancement_methods', None) or [],
                    force_sharpen=is_sr,
                )

                if methods:

                    detect_params = {
                        'sharpen_method': 'unsharp_mask',
                        'sharpen_sigma': 0.3,
                        'sharpen_amount': 0.1 if is_sr else 0.2,
                        'dehaze_omega': 0.2 if is_sr else 0.3,
                        'bilateral_d': 3,
                        'bilateral_sigma_color': 10.0,
                        'bilateral_sigma_space': 10.0,
                        'clahe_clip_limit': 1.1,
                    }
                    display_params = {
                        'sharpen_method': 'unsharp_mask',
                        'sharpen_sigma': 1.0,
                        'sharpen_amount': 0.8 if is_sr else 1.2,
                        'dehaze_omega': 0.5 if is_sr else 0.7,
                        'bilateral_d': 7 if is_sr else 13,
                        'bilateral_sigma_color': 100.0,
                        'bilateral_sigma_space': 100.0,
                        'clahe_clip_limit': 1.5,
                        'clahe_grid_size': 16,
                    }

                    res_detect = self.image_enhancer.enhance(processed_detect, methods, detect_params)
                    if res_detect and res_detect.enhanced_img is not None:
                        processed_detect = res_detect.enhanced_img

                    res_display = self.image_enhancer.enhance(processed_display, methods, display_params)
                    if res_display and res_display.enhanced_img is not None:
                        processed_display = res_display.enhanced_img
            except Exception as e:
                print(f"图像增强失败: {e}")

        # 2. 超分辨率重建（双路径应用，保持尺寸同步）
        if self.use_super_resolution:
            try:
                from ..superresolution.super_resolution import SuperResolutionEnhancer
                sr_method = 'bicubic'
                for m in (getattr(self, 'sr_methods', None) or []):
                    if m == 'lanczos':
                        sr_method = 'lanczos'
                    elif m == 'inter_area':
                        sr_method = 'inter_area'
                    elif m == 'bicubic':
                        sr_method = 'bicubic'

                sr_enhancer = SuperResolutionEnhancer(method=sr_method)
                scale = getattr(self, 'sr_scale', 2.0)

                res_det = sr_enhancer.enhance(processed_detect, scale=scale)
                if res_det and res_det.sr_image is not None:
                    processed_detect = res_det.sr_image

                res_disp = sr_enhancer.enhance(processed_display, scale=scale)
                if res_disp and res_disp.sr_image is not None:
                    processed_display = res_disp.sr_image

                    from ..enhancement.image_enhancement import EnhancementMethod
                    processed_display = self.image_enhancer.enhance(
                        processed_display,
                        methods=[EnhancementMethod.SHARPEN],
                        parameters={'sharpen_amount': 0.8, 'sharpen_sigma': 0.5}
                    ).enhanced_img
            except Exception as e:
                print(f"超分辨率重建失败: {e}")

        if processed_detect is None or not isinstance(processed_detect, np.ndarray) or processed_detect.size == 0:
            processed_detect = original
        if processed_display is None or not isinstance(processed_display, np.ndarray) or processed_display.size == 0:
            processed_display = original

        h_proc, w_proc = processed_detect.shape[:2]
        size_info['processed_size'] = (h_proc, w_proc)
        size_info['scale_x'] = w_proc / w_orig if w_orig > 0 else 1.0
        size_info['scale_y'] = h_proc / h_orig if h_orig > 0 else 1.0

        return original, processed_detect, processed_display, size_info

    # ==================================================================
    # 主流程
    # ==================================================================
    def detect_ships(self,
                     img: np.ndarray,
                     distance_m: Optional[float] = None,
                     environment: Optional[Dict] = None,
                     manual_params: Optional[Dict] = None,
                     distance_source: Optional[str] = None,
                     draw: bool = True) -> Tuple[np.ndarray, List[ShipDetectionResult], Dict]:
        """
        检测船舶并计算高度

        :param img: OpenCV图像（BGR）
        :param distance_m: 测距距离（可选）。AIS 同步得到的距离由调用方传入，
                           并用 ``distance_source='ais'`` 标明来源。
        :param environment: 环境参数字典（用于误差改正）
        :param manual_params: 手动设置的相机参数（可选）
        :param distance_source: 距离来源标识（'ais' / 'manual' / 'ocr' / 'fixed'）
        :param draw: 是否绘制标注结果。视频模式下界面自己画，
            这里画的那份没人要，传 False 跳过（省 10~40 ms + 一次整帧拷贝）。
        :return: (绘制后的图像, 检测结果列表, 相机参数)
        """
        with self._lock:
            return self._detect_ships(img, distance_m, environment, manual_params,
                                      distance_source, draw)

    # ------------------------------------------------------------------
    def _detect_ships(self, img, distance_m, environment, manual_params,
                      distance_source=None, draw=True):
        # ========== 步骤 D-1：OSD 参数识别（可选） ==========
        ocr_params = self._ocr_extract(img, manual_params)

        # ========== 步骤 D-2：解析相机参数 ==========
        params = parse_camera_params(
            img, correct_errors=True, verbose=True,
            focal_mm=ocr_params.get('f_mm'),
            fov_deg=ocr_params.get('fov_deg'),
            pan_deg=ocr_params.get('pan_deg'),
            tilt_deg=ocr_params.get('tilt_deg'),
            laser_distance=ocr_params.get('laser_distance'),
            timestamp=ocr_params.get('timestamp'),
            # OSD 上的视场角可能是水平/垂直/对角，必须把轴向传下去，
            # 由相机侧统一换算成水平视场角（像素焦距只认水平）
            fov_axis=ocr_params.get('fov_axis') or FOV_AXIS_HORIZONTAL,
        )

        # 合并 OCR 额外识别字段（时间戳、放大倍数、视场角原始轴向）
        for extra_key in ('timestamp', 'zoom_ratio', 'zoom_current', 'zoom_max',
                          'fov_axis_src'):
            if ocr_params.get(extra_key) is not None:
                params[extra_key] = ocr_params[extra_key]

        # 合并手动参数
        params = self._merge_manual_params(params, manual_params)

        # 打印解析结果
        identified = params.get('identified_params', {})
        if identified:
            print("参数解析结果（已识别）:")
            for key, value in identified.items():
                derived = "(推导)" if key == "f_mm_derived" else ""
                print(f"  {key}: {value} {derived}")
        else:
            print("参数解析结果: 未能识别到任何参数")

        if not params.get('valid', False):
            print("警告: 相机参数无效，将无法计算高度")

        # ========== 步骤 A：图像预处理 ==========
        original_img, detect_img, display_img, size_info = self.preprocess_image(img)
        params['size_info'] = size_info

        # ========== 步骤 D-3：确定测距距离（AIS → OCR → 手动 → 无）==========
        final_distance, dist_source = self._resolve_distance(
            img, params, distance_m, manual_params, distance_source)
        # 第三十轮（需求2）：距离**稳健平滑**。
        #
        # 高度 H = h · d / f 对距离是 **1:1 线性**的：
        # 距离抖 3%，高度就抖 3%（几米量级）——
        # 这与像素抖动是同一量级甚至更大的噪声来源，
        # 而 OCR 测距恰恰最容易抖（识别框差一像素，读数就变）。
        #
        # 平滑按**距离来源**分路（AIS / OCR / 手动各自独立），
        # 避免来源切换时把两个量级的距离混在一起；
        # 变化超过 20% 视为"设置变了"（用户改手动距离 / 换了目标），
        # 直接采信新值并清空窗口，不做平滑。
        distance_raw = final_distance
        if dist_source != 'manual' and self.source_context.get('source_type') != 'image':
            final_distance = self._smooth_distance(final_distance, dist_source)
        params['used_distance'] = final_distance
        params['laser_distance'] = final_distance  # UI 层取到的也是最终参与计算的值
        params['laser_distance_source'] = dist_source
        params['distance_source'] = dist_source
        params['has_distance'] = final_distance > 0
        params['distance_raw_m'] = float(distance_raw)
        params['distance_smoothed'] = abs(float(distance_raw)
                                          - float(final_distance)) > 1e-9

        # ========== 步骤 D-4：环境参数 ==========
        # environment 为 None 时不调用（保持改正器里的上一次取值）
        if environment and self.height_corrector:
            self._apply_environment_parameters(
                temperature=environment.get('temperature', 20.0),
                humidity=environment.get('humidity', 50.0),
                pressure=environment.get('pressure', 101325)
            )

        # ========== 步骤 B：YOLO 检测 ==========
        boxes = self._run_detection(detect_img, original_img, size_info)
        if boxes is None:
            params['size_info'] = size_info
            return display_img, [], params

        # ========== 步骤 F2：姿态改正的参考图管理 ==========
        #
        # 放在检测之后：参考帧一旦被锁定，这一帧的检测框就是参考图侧的
        # "船体区域" —— 角点检测只在该框附近进行（上下左右各扩展若干像素），
        # 参考图上的 OSD 文字不会被当成角点。
        self._update_pose_reference(
            original_img, final_distance,
            ship_boxes=[b.get('bbox') for b in boxes if isinstance(b, dict)])

        # ========== 跟踪：分配跨帧连续的航迹号 ==========
        track_ids = self._assign_track_ids(boxes)

        # ========== 步骤 C + E + F：逐船处理 ==========
        ships_info = []
        model = PinholeHeightModel(params)
        params_valid = bool(params.get('valid')) and float(params.get('f_y') or 0) > 0

        # 当前帧里**所有**船的检测框 → 姿态改正的角点检测范围。
        #
        # 以前这里不传，改正器只拿"当前这条船"的框做角点检测（±40 px），
        # 画面里同时有几条船时，可用的特征点少一半以上，
        # 匹配数掉到十几个（实测 11 个），姿态改正因此被判为不可信。
        # 参考图侧同样改成"覆盖全部船"（见 ShipAttitudeErrorCorrector）。
        params['roi_boxes'] = [tuple(int(v) for v in b['bbox'])
                               for b in boxes
                               if isinstance(b, dict) and b.get('bbox')]

        for idx, box in enumerate(boxes):
            ship = self._process_detection(
                box=box,
                track_id=track_ids[idx] if idx < len(track_ids) else -1,
                original_img=original_img,
                params=params,
                model=model,
                params_valid=params_valid,
                final_distance=final_distance,
            )
            if ship is not None:
                ships_info.append(ship)

        # ========== 去除范围：范围内的检测框彻底剔除 ==========
        #
        # 剔除发生在**超高检查与绘制之前** —— 画面上没有、结果面板里没有、
        # 状态栏不计数、也不会触发桥梁超高预警，等于这条船"不存在"。
        if self._erase_regions:
            kept = [s for s in ships_info
                    if not self._bbox_in_erase_region(s.bbox)]
            if len(kept) != len(ships_info):
                print(f"[去除范围] 已剔除 {len(ships_info) - len(kept)} 个检测框")
            ships_info = kept

        # 参数无效时，即使 valid 为 True 也改回 False，避免后续流程被骗
        if not params_valid:
            params['valid'] = False

        # ========== 更新跟踪器的高度（EMA 时序平滑） ==========
        self._sync_track_heights(ships_info)

        # ========== 保存前一帧（光流用） ==========
        #
        # 只有**光流判据**真的要用到上一帧时才留。
        # 关闭光流时这两行是纯浪费：一次全图 copy（~6 MB）+ 一次全图灰度化，
        # 在 1920x1080 上合计 ~2~3 ms/帧。
        if self.use_optical_flow:
            self.prev_img = original_img.copy()
        else:
            # 光流关闭时不要留**上一张不同的图**的引用 ——
            # 用户中途打开光流时，旧帧会让位移补偿算到完全无关的位移上。
            self.prev_img = None
        self._frame_index += 1

        # ========== 排序：最靠近图像水平中心（c_x）的船排第一个 ==========
        if len(ships_info) > 1 and params.get('c_x') is not None:
            c_x = params['c_x']
            ships_info.sort(key=lambda s: abs((s.bbox[0] + s.bbox[2]) / 2 - c_x))

        # ========== 桥梁超高检查（只回调，不在核心层落库） ==========
        try:
            self._check_over_height(ships_info, params)
        except Exception as exc:
            print(f"[预警] 超高检查失败: {exc}")

        # ========== 绘制结果 ==========
        #
        # 视频模式下这份图**没人要**：视频线程只取 ships_info/params，
        # 显示用的画面是界面自己按显示分辨率画的（另一块画布）。
        # 画它一次要 10~40 ms，外加一次整帧拷贝（1080p ≈ 6 MB）——
        # 所以调用方可以传 draw=False 直接跳过。
        if draw:
            img_draw = draw_results(display_img.copy(), ships_info, params, size_info,
                                    trails=self.get_track_trails(),
                                    options=self._draw_options_with_matches())
        else:
            img_draw = display_img

        params['size_info'] = size_info
        return img_draw, ships_info, params

    # ------------------------------------------------------------------
    def _ocr_extract(self, img: np.ndarray,
                     manual_params: Optional[Dict]) -> Dict:
        """
        OSD 参数识别（当开启 auto_extract 时调用）

        :param img: 输入图像
        :param manual_params: 手动参数字典（其中 ``auto_extract=False`` 可显式关闭 OCR）
        :return: 识别到的参数字典
        """
        ocr_params: Dict = {}
        # OCR 自动识别默认开启：单独调用检测器时也能拿到 OSD 参数；
        # 界面流程在 Phase-1 已经跑过一次 OCR，会显式传 auto_extract=False 避免重复计算。
        if manual_params is None:
            auto_extract = True
        else:
            auto_extract = bool(manual_params.get('auto_extract', True))
        if not auto_extract:
            return ocr_params

        # ---- 按时间节流：OSD 里的时间/焦距/距离不会每帧都变 ----
        #
        # 单次 OSD OCR 要 ~0.9 s（三个 ROI 并行 + 文字识别），
        # 逐帧重跑会让整条管线慢一个数量级 —— 实测：
        #   逐帧 OCR：3050 ms/帧   不 OCR：126 ms/帧
        # 所以这里按 ``ocr_refresh_interval``（秒）复用上一次结果。
        # 界面视频链路本来就传 auto_extract=False，不受这里影响；
        # 受影响的是"直接调 detect_ships() 不传 manual_params"的脚本用法。
        now = time.time()
        cached = getattr(self, '_ocr_param_cache', None)
        if (cached is not None
                and self.ocr_refresh_interval > 0
                and (now - self._ocr_param_cache_time) < self.ocr_refresh_interval):
            return dict(cached)

        # 计时**从这一次识别的开始**算（见 __init__ 里的说明）：
        # 单次 OCR 要 ~1 s，从结束算起的话间隔会被识别耗时吃掉，
        # 结果是"每次调用都重新识别"，等于没节流。
        self._ocr_param_cache_time = now

        print("================ 正在通过 OCR 自动抽取参数 ================")
        try:
            # 延迟初始化，保持 OCR 对象供复用
            if not hasattr(self, '_param_recognizer'):
                from ..ocr import ImageParamRecognizer, get_ocr_model_dirs
                m_root, _, _ = get_ocr_model_dirs()
                self._param_recognizer = ImageParamRecognizer(backend="rapid", model_root=m_root)

            ocr_result = self._param_recognizer.recognize_from_image(img)
            if ocr_result.success:
                ocr_params = ocr_result.params
                print("OCR抽取成功:", list(ocr_result.identified_keys))
            else:
                print("OCR未检测到有效参数:", ocr_result.message)

            if 'timestamp' not in ocr_params:
                print("调试：未能提取到时间戳，原始OCR文本为:")
                print(ocr_result.merged_text)
        except Exception as e:
            print(f"OCR模块调用失败: {e}")

        # 成功和失败**都**记账：
        # 画面里根本没有 OSD 时，OCR 每次都失败 —— 以前失败不记账，
        # 于是每一帧都重跑一次 OCR（~0.9 s/帧），整条管线被拖垮。
        # 现在失败也缓存（缓存内容为空 dict），
        # 调用方拿不到参数时会照常走"手动参数/默认值"那条路，
        # 只是不再每帧重试。
        self._ocr_param_cache = dict(ocr_params)
        return ocr_params

    # ------------------------------------------------------------------
    def set_ocr_refresh_interval(self, seconds: Optional[float]) -> None:
        """
        设置 OSD OCR 的复用间隔（秒）。

        * ``None`` —— 跟随检测频率（默认行为：1 Hz → 每秒识别一次）
        * ``0`` —— 每次调用都重新识别（最实时，也最慢，约 1 s/次）
        * ``>0`` —— 间隔内的调用直接复用上一次的结果

        OSD 上的时间、焦距、变倍不会逐帧变化，激光距离的变化频率
        也远低于帧率，所以按检测频率复用是安全的。
        """
        if seconds is None:
            self._ocr_interval_override = None
            self.ocr_refresh_interval = 1.0 / max(self.detect_hz, 0.1)
        else:
            self._ocr_interval_override = max(0.0, float(seconds))
            self.ocr_refresh_interval = self._ocr_interval_override
        self._ocr_param_cache = None

    # ------------------------------------------------------------------
    def set_detection_hz(self, detect_hz: float) -> None:
        """设置检测频率（Hz）—— OSD OCR 的识别节奏跟随它

        视频界面切换检测频率（1/2/5/10 Hz）时由界面调用。
        """
        self.detect_hz = max(0.1, float(detect_hz))
        if self._ocr_interval_override is None:
            self.ocr_refresh_interval = 1.0 / self.detect_hz
        self._ocr_param_cache = None


    # ------------------------------------------------------------------
    @staticmethod
    def _merge_manual_params(params: Dict, manual_params: Optional[Dict]) -> Dict:
        """把手动参数合并到解析结果里，并重算内参"""
        if not manual_params:
            return params

        print("应用手动设置的参数:")

        has_core_params = False
        for key, value in manual_params.items():
            if key == 'auto_extract':
                continue
            if value is not None:
                old_val = params.get(key)
                params[key] = value
                print(f"  {key}: {old_val} -> {value}")
                if key in ['f_mm', 'fov_w_deg', 'pan_deg', 'tilt_deg']:
                    has_core_params = True

        # 手动参数视为有效（仅当真的提供了核心参数时）
        if has_core_params and (params.get('f_mm') or params.get('fov_w_deg')):
            params["valid"] = True
            params["from_fallback"] = False
            params["params_identified"] = True

        # 重新计算内参矩阵（如果同时设置了焦距和视场角）
        if params.get('f_mm') and params.get('fov_w_deg'):
            try:
                f_mm = params["f_mm"]
                fov_w_rad = math.radians(params["fov_w_deg"])
                W_sensor = 2 * f_mm * math.tan(fov_w_rad / 2)
                params["W_sensor"] = W_sensor
                W_img = float(params.get("W_img") or 0)
                H_img = float(params.get("H_img") or 0)
                s = W_sensor / W_img if W_img > 0 else 0.001
                f_x = f_mm / s
                f_y = f_x
                c_x = float(params.get("c_x") or (W_img / 2.0))
                c_y = float(params.get("c_y") or (H_img / 2.0))
                params["c_x"] = c_x
                params["c_y"] = c_y
                params["f_x"] = f_x
                params["f_y"] = f_y
                params["K"] = np.array([[f_x, 0, c_x],
                                       [0, f_y, c_y],
                                       [0, 0, 1]])
                print(f"  内参矩阵已重新计算 (f_y={f_y:.2f})")
            except Exception as e:
                print(f"手动参数内参计算失败: {e}")
        elif params.get('fov_w_deg') and not params.get('f_mm'):
            # 只给了视场角：直接由 FOV 与像幅宽度反算焦距（与 params_parser 同一条路径）
            try:
                W_img = float(params.get('W_img') or 0)
                H_img = float(params.get('H_img') or 0)
                if W_img > 0:
                    fov_w_rad = math.radians(float(params['fov_w_deg']))
                    f_x = f_y = (W_img / 2.0) / math.tan(fov_w_rad / 2.0)
                    c_x = float(params.get("c_x") or (W_img / 2.0))
                    c_y = float(params.get("c_y") or (H_img / 2.0))
                    params["c_x"] = c_x
                    params["c_y"] = c_y
                    params["f_x"] = f_x
                    params["f_y"] = f_y
                    params["K"] = np.array([[f_x, 0, c_x],
                                           [0, f_y, c_y],
                                           [0, 0, 1]])
                    print(f"  由 FOV 反算内参 (f_y={f_y:.2f})")
            except Exception as e:
                print(f"手动参数内参计算失败: {e}")

        elif params.get('f_mm') and not params.get('fov_w_deg'):
            # 只给了物理焦距：借传感器宽度反推像素焦距。
            # 传感器宽度缺省值是**假设值**（不是标定结果），必须打标记。
            try:
                f_mm = float(params['f_mm'])
                W_sensor = float(params.get('W_sensor') or 0)
                if not W_sensor:
                    W_sensor = DEFAULT_SENSOR_WIDTH_MM
                    params['sensor_width_assumed'] = True
                W_img = float(params.get('W_img') or 0)
                H_img = float(params.get('H_img') or 0)
                if W_img > 0:
                    f_x = f_y = f_mm * W_img / W_sensor
                    c_x = float(params.get('c_x') or (W_img / 2.0))
                    c_y = float(params.get('c_y') or (H_img / 2.0))
                    params['W_sensor'] = W_sensor
                    params['c_x'] = c_x
                    params['c_y'] = c_y
                    params['f_x'] = f_x
                    params['f_y'] = f_y
                    params['K'] = np.array([[f_x, 0, c_x],
                                           [0, f_y, c_y],
                                           [0, 0, 1]])
                    computed_fov = math.degrees(2 * math.atan(W_sensor / (2 * f_mm)))
                    params['fov_w_deg'] = computed_fov
                    params['fov_deg'] = computed_fov
                    print(f"  由物理焦距反算内参 (f_y={f_y:.2f}, FOV={computed_fov:.2f}°)")
                    if params.get('sensor_width_assumed'):
                        print(f"  注意：传感器宽度按缺省假设值 {W_sensor}mm 反推，"
                              f"测高结果与该假设同比例相关")
            except Exception as e:
                print(f"手动参数内参计算失败: {e}")

        return params

    # ------------------------------------------------------------------
    def _smooth_distance(self, distance: float, source: str) -> float:
        """
        距离的稳健平滑（第三十轮需求2，第三十一轮修正）

        高度 ``H = h · d / f`` 对距离是 **1:1 线性**的：
        距离抖 3%，高度就抖 3%（几米量级），
        与像素抖动同量级甚至更大 —— OCR 测距读数差一个像素，
        高度就跟着变。

        规则
        ----
        * **单一窗口**（不分路）：距离来源（``_resolve_distance`` 的
          优先级链 AIS → 手动 → OCR → 固定值）会**逐帧翻转**，
          上一帧 OCR、这一帧手动的情况很常见。
          分路时每条路的窗口几乎都是冷的（每路只有 1~2 个样本），
          于是"平滑"退化成"照抄原值"，距离抖动 1:1 传进高度。
          第三十一轮改成**一条窗口**，窗口才有内容，平滑才成立；
        * 相对上一次原始读数变化超过 20% → 判定为"设置变了"
          （用户改了手动距离、换了目标、AIS 换船），
          **直接采信新值**并清空窗口，不做平滑 ——
          这一条同时兜住"单一窗口里混进两个量级的距离"；
        * 其余情况走"Hampel 去尖峰 + 滑动中位数"（窗口 3）。

        :param distance: 本次原始距离（米）
        :param source: 距离来源标识（仅用于日志与调试）
        :return: 平滑后的距离（米）
        """
        try:
            d = float(distance)
        except (TypeError, ValueError):
            return distance
        if d <= 0:
            return d
        key = self.DISTANCE_FILTER_KEY
        last = self._distance_last_raw.get(key)
        if last is not None and last > 0:
            if abs(d - last) > 0.2 * abs(last):
                # 大幅变化 → 当作"换设置"，直接采信
                self._distance_filter.reset(key)
                self._distance_last_raw[key] = d
                return d
        self._distance_last_raw[key] = d
        try:
            return float(self._distance_filter.update(d, key=key))
        except Exception:
            return d

    # ------------------------------------------------------------------
    def _resolve_distance(self, img, params: Dict,
                          distance_m: Optional[float],
                          manual_params: Optional[Dict],
                          distance_source: Optional[str] = None
                          ) -> Tuple[float, str]:
        """
        确定最终使用的测距距离，并给出**距离来源**

        优先级（与作业流程一致）：

        1. **AIS**（调用方以 ``distance_source='ais'`` 传入）—— AIS 同步的距离最实时；
        2. **手动/AIS 传入的显式距离**（``distance_m``）—— 调用方已明确给出；
        3. **OCR**（图像下方区域激光测距的数值）—— 没有 AIS 时从 OSD 读；
        4. 手动设置的固定距离 / 硬件测距；
        5. 都没有 → 距离为 0，来源标记为 ``none``，
           上层据此提示"没有距离，无法计算高度"。

        :return: (距离(米), 来源标识)
        """
        def _positive(value) -> Optional[float]:
            """只把**大于 0** 的数值当成有效距离（0 / None / 非法值都算没有）"""
            if value is None:
                return None
            try:
                num = float(value)
            except (TypeError, ValueError):
                return None
            return num if math.isfinite(num) and num > 0 else None

        source = 'none'
        final_distance: Optional[float] = None

        explicit = _positive(distance_m)
        manual_ocr = _positive(manual_params.get('laser_distance')) if manual_params else None
        ocr_dist = _positive(params.get('laser_distance'))
        fixed = _positive(manual_params.get('fixed_laser_distance')) if manual_params else None

        if explicit is not None:
            # 调用方明确给出的距离（AIS 同步距离走这里）
            final_distance = explicit
            source = distance_source or 'manual'
        elif manual_ocr is not None:
            # 界面 Phase-1 已经跑过一次 OCR，它的激光距离直接用
            final_distance = manual_ocr
            source = 'ocr'
        elif ocr_dist is not None:
            # 本次调用里从 OSD 读到的激光距离
            final_distance = ocr_dist
            source = 'ocr'
        elif fixed is not None:
            final_distance = fixed
            source = 'manual'
        else:
            # 硬件测距 / 固定值
            final_distance = _positive(self.get_laser_distance(img, params))
            source = self.laser_distance_source or 'fixed'
            if final_distance is None:
                source = 'none'

        if final_distance is None:
            final_distance = DEFAULT_LASER_DISTANCE
            source = 'none'

        if final_distance <= 0:
            # 没有有效距离：来源标记为 none，界面提示"没有距离，无法计算高度"
            source = 'none'
            print("⚠ 没有有效测距距离（AIS 未加载、图中也无激光距离），无法计算高度")
        else:
            print(f"使用测距距离: {final_distance:.1f} 米（来源: {source}）")

        return final_distance, source

    # ------------------------------------------------------------------
    def _run_detection(self, detect_img, original_img, size_info) -> Optional[List[Dict]]:
        """
        步骤 B：YOLO 检测

        :return: 检测框列表；检测彻底失败返回 None
        """
        if detect_img is None or not isinstance(detect_img, np.ndarray) or detect_img.size == 0:
            print("警告：检测图像无效，使用原始图像")
            detect_img = original_img

        try:
            results = self.model(detect_img, conf=self.min_confidence,
                                 classes=[self.class_id], verbose=False)[0]
        except Exception as e:
            print(f"YOLO检测失败: {e}")
            try:
                detect_img = original_img
                results = self.model(original_img, conf=self.min_confidence,
                                     classes=[self.class_id], verbose=False)[0]
            except Exception as e2:
                raise RuntimeError(f"YOLO 检测失败，原图重试也失败：{e2}") from e2

        h_proc, w_proc = detect_img.shape[:2]
        h_orig, w_orig = original_img.shape[:2]
        scale_x = w_proc / w_orig if w_orig > 0 else 1.0
        scale_y = h_proc / h_orig if h_orig > 0 else 1.0

        boxes: List[Dict] = []
        if len(results.boxes) == 0:
            return boxes

        # 一次性把张量搬到 CPU：原来在**循环体内**逐框 .cpu()，
        # 每个框都要跟设备同步一次（GPU 上每次 0.5~5 ms），
        # 而且同步发生在推理刚结束、队列最深的时候 —— N 个框就是 N 次停顿。
        xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()

        for idx in range(len(xyxy)):
            x1_raw, y1_raw, x2_raw, y2_raw = xyxy[idx].astype(int)
            conf = float(confs[idx])

            # 坐标映射回原始图像
            x1 = int(x1_raw / scale_x)
            y1 = int(y1_raw / scale_y)
            x2 = int(x2_raw / scale_x)
            y2 = int(y2_raw / scale_y)

            area = (x2 - x1) * (y2 - y1)
            if area < self.min_ship_area or conf < self.min_confidence:
                continue

            # 过滤异常高宽比（窄长竖框通常是增强产生的伪影）
            #
            # 只对**够大**的框生效：远处的船本来就只有几十像素高，
            # 桅杆一竖，框就变成"窄长竖框" —— 这时候用宽高比一刀切，
            # 多船画面里的第二条船就被滤掉了，用户只看到一条。
            # 小框保留，让跟踪与分割去判断它是真是假。
            if (y2 - y1) > 40 and (y2 - y1) > (x2 - x1) * 2:
                continue

            boxes.append({
                'bbox': (x1, y1, x2, y2),
                'confidence': conf,
            })

        return boxes

    # ------------------------------------------------------------------
    def _assign_track_ids(self, boxes: List[Dict]) -> List[int]:
        """
        目标跟踪：给每个检测框分配跨帧连续的航迹号

        内部流程（Core/tracking）：
        卡尔曼预测 → 匈牙利匹配 → 命中修正 / 未命中维持 → 超龄清除

        :param boxes: 检测框列表
        :return: 与 boxes 等长的航迹号列表
        """
        if not self.use_tracking or self.tracker is None:
            return [-1] * len(boxes)

        try:
            track_ids = self.tracker.update_with_ids(boxes, frame_index=self._frame_index)
            return track_ids
        except Exception as e:
            print(f"目标跟踪失败: {e}")
            return [-1] * len(boxes)

    # ------------------------------------------------------------------
    def _sync_track_heights(self, ships_info: List[ShipDetectionResult]):
        """把测得的高度回写到航迹，做 EMA 时序平滑"""
        if not self.use_tracking or self.tracker is None:
            return
        # 注意：**没有检出船时也要往下走** ——
        # 航迹落库（flush_to_store）在这里统一做，
        # 早前的"没船就 return"会让丢失的航迹永远写不进库
        # （检测器已把 tracker 的自动落库关掉，落库只在这里发生一次）。
        if not ships_info:
            try:
                self.tracker.flush_to_store()
            except Exception as exc:
                print(f"[跟踪] 航迹写库失败: {exc}")
            return
        try:
            heights = {}
            raw_heights = {}
            distances = {}
            for ship in ships_info:
                if ship.track_id is None or ship.track_id < 0:
                    continue
                heights[ship.track_id] = float(ship.height)
                raw_heights[ship.track_id] = float(ship.raw_height)
                # 距离也要回写：航迹落库时会写 avg_distance，
                # 不回写的话库里的距离恒为 0
                distances[ship.track_id] = float(getattr(ship, 'used_distance', 0.0) or 0.0)
            self.tracker.apply_heights(heights, raw_heights, distances)
            # 高度回写之后再落库：航迹在关联阶段还没有高度，
            # 提前写库会把 avg_height / distance 全部存成 0
            self.tracker.flush_to_store()

            # 把平滑后的高度写回检测结果
            for ship in ships_info:
                if ship.track_id is None or ship.track_id < 0:
                    continue
                tr = self.tracker.get_track(ship.track_id)
                if tr is not None:
                    ship.smoothed_height = round(float(tr.smoothed_height), 2)
                    ship.track_status = self.tracker.track_status(ship.track_id)
        except Exception as e:
            print(f"航迹高度同步失败: {e}")

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # 分割结果缓存（按航迹）
    # ------------------------------------------------------------------
    def _get_cached_segmentation(self, track_id: int,
                                 bbox_tuple,
                                 img_shape=None) -> Optional[object]:
        """
        取回该航迹上一次分割得到的边缘偏移（并按当前检测框重新定位）

        同一艘船在连续帧里，"精化上边缘相对框顶的偏移"与
        "精化下边缘相对框顶的偏移"几乎不变，
        因此不必每帧都跑一次昂贵的分割（GrabCut 单次约 2 s）。

        :param track_id: 航迹号（<0 表示没有航迹，不走缓存）
        :param bbox_tuple: 当前检测框 (x1, y1, x2, y2)
        :param img_shape: 当前图像尺寸 (h, w)，用于把缓存的掩膜还原成整幅尺寸
        :return: SegmentationResult（缓存命中）或 None
        """
        if track_id is None or track_id < 0:
            return None
        entry = self._seg_cache.get(track_id)
        if not entry:
            return None
        age = self._frame_index - entry['frame']
        if age > self.seg_cache_frames:
            return None

        x1, y1, x2, y2 = bbox_tuple
        bw, bh = entry['bw'], entry['bh']
        # 目标尺度变化过大时缓存失效（船可能转身或换了目标）
        if bw <= 0 or bh <= 0:
            return None
        if abs((x2 - x1) - bw) > 0.25 * bw or abs((y2 - y1) - bh) > 0.25 * bh:
            return None

        y_top = int(round(y1 + entry['top_off']))
        y_bottom = int(round(y1 + entry['bot_off']))
        # 注意：分割给出的上下边缘**允许落在检测框之外**
        # （真实船顶常比检测框顶高十几像素），融合阶段自己会做边界判断，
        # 这里只做"是否离谱"的兜底检查，容差与融合阶段保持一致。
        bh_cur = float(max(y2 - y1, 1))
        expand = self.seg_edge_expand_ratio * bh_cur
        if not (y1 - expand <= y_top < y_bottom <= y2 + expand):
            return None

        from ..segmentation.types import SegmentationResult
        return SegmentationResult(
            mask=self._restore_cached_mask(entry, img_shape),
            y_top=y_top,
            y_bottom=y_bottom,
            top_confidence=entry['top_conf'],
            bottom_confidence=entry['bot_conf'],
            pixel_height=y_bottom - y_top,
            delta_h_up=entry['d_up'],
            delta_h_down=entry['d_down'],
            method=entry['method'] + '_cached',
            bbox_used=tuple(int(v) for v in bbox_tuple),
            notes=f'缓存命中（{age} 帧前分割）',
        )

    @staticmethod
    def _restore_cached_mask(entry: Dict, img_shape=None) -> Optional[np.ndarray]:
        """
        把缓存里保存的掩膜碎片还原成整幅尺寸的掩膜

        缓存只保存掩膜在检测框附近的一小块（省内存），
        这里贴回整幅图，使缓存结果的 ``is_valid`` 依然为 True
        （SegmentationResult.is_valid 要求 mask 非空）。
        """
        crop = entry.get('mask_crop')
        if crop is None or getattr(crop, 'size', 0) == 0:
            return None
        if img_shape is None:
            return None

        img_h, img_w = int(img_shape[0]), int(img_shape[1])
        ox, oy = entry.get('mask_off', (0, 0))
        ch, cw = crop.shape[:2]

        # 图像尺寸变化时裁剪到有效范围
        sx1 = max(0, min(ox, img_w))
        sy1 = max(0, min(oy, img_h))
        sx2 = max(sx1, min(ox + cw, img_w))
        sy2 = max(sy1, min(oy + ch, img_h))
        if sx2 <= sx1 or sy2 <= sy1:
            return None

        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        mask[sy1:sy2, sx1:sx2] = crop[sy1 - oy:sy2 - oy, sx1 - ox:sx2 - ox]
        return mask

    def _store_segmentation_cache(self, track_id: int,
                                  bbox_tuple, seg_result) -> None:
        """把本次分割的边缘偏移存进航迹缓存"""
        if track_id is None or track_id < 0 or seg_result is None:
            return
        y_top, y_bottom, _, _ = self._seg_edge_values(seg_result)
        if y_top is None or y_bottom is None:
            return

        # 顺手清理过期条目，避免长时间视频下字典无限增长
        max_age = max(4 * self.seg_cache_frames, 1)
        for key in [k for k, v in self._seg_cache.items()
                    if self._frame_index - v.get('frame', 0) > max_age]:
            self._seg_cache.pop(key, None)

        x1, y1, x2, y2 = bbox_tuple
        mask_crop = None
        mask_off = (0, 0)
        mask = getattr(seg_result, 'mask', None)
        if mask is not None and getattr(mask, 'size', 0):
            pad = int(math.ceil(self.seg_edge_expand_ratio * max(y2 - y1, 1))) + 2
            mh, mw = mask.shape[:2]
            ox1 = max(0, x1 - pad)
            oy1 = max(0, y1 - pad)
            ox2 = min(mw, x2 + pad)
            oy2 = min(mh, y2 + pad)
            if ox2 > ox1 and oy2 > oy1:
                mask_crop = np.ascontiguousarray(mask[oy1:oy2, ox1:ox2])
                mask_off = (ox1, oy1)

        self._seg_cache[track_id] = {
            'frame': self._frame_index,
            'top_off': float(y_top) - float(y1),
            'bot_off': float(y_bottom) - float(y1),
            'top_conf': float(getattr(seg_result, 'top_confidence', 0.0) or 0.0),
            'bot_conf': float(getattr(seg_result, 'bottom_confidence', 0.0) or 0.0),
            'd_up': float(getattr(seg_result, 'delta_h_up', 0.0) or 0.0),
            'd_down': float(getattr(seg_result, 'delta_h_down', 0.0) or 0.0),
            'method': str(getattr(seg_result, 'method', 'seg')),
            'bw': int(x2 - x1),
            'bh': int(y2 - y1),
            'mask_crop': mask_crop,
            'mask_off': mask_off,
        }

    def clear_segmentation_cache(self) -> None:
        """清空分割缓存（切视频/重置跟踪时调用）"""
        self._seg_cache.clear()

    # ------------------------------------------------------------------
    def _process_detection(self,
                           box: Dict,
                           track_id: int,
                           original_img: np.ndarray,
                           params: Dict,
                           model: PinholeHeightModel,
                           params_valid: bool,
                           final_distance: float) -> Optional[ShipDetectionResult]:
        """
        步骤 C / E / F：单艘船的边缘定位、测高与改正
        """
        x1, y1, x2, y2 = box['bbox']
        conf = box['confidence']
        bbox_tuple = (int(x1), int(y1), int(x2), int(y2))

        edge_info = None

        bbox_y1, bbox_y2 = y1, y2        # 检测框的上下边缘（原始）
        # 两个像素口径：检测框原始像素高度（改正前）与精化后像素高度（改正后）。
        # 缺参数（没有距离/内参）时它们依然成立，界面照样能看到像素数值。
        pixel_height_bbox = int(bbox_y2 - bbox_y1)
        pixel_height_final = int(bbox_y2 - bbox_y1)

        # ========== 步骤 F1：分割精化上下边缘 ==========
        #
        # 顺序很关键：**先分割、再找水线**。
        # 水线搜索 ROI 要锚在"真实的船底"上，而船底只有分割掩膜知道；
        # 早先把水线搜索固定贴在检测框底边，检测框底边经常切在船体中部
        # （实测样例：框底 586、真实船底 591），于是水线整体偏高十几像素，
        # 测出的高度也跟着短了十几像素。
        seg_result = None
        if self.use_segmentation:
            # 懒加载：分割模块可能是在构造之后才被打开的
            self._ensure_segmenter()
            if self.segmenter is not None:
                cached = self._get_cached_segmentation(track_id, bbox_tuple,
                                                       original_img.shape[:2])
                if cached is not None:
                    # 缓存命中：不再调用 segmenter（分割是整条链路最耗时的一步）
                    seg_result = cached
                else:
                    try:
                        seg_result = self.segmenter.segment(
                            original_img, bbox_tuple,
                            edge_roi_expand_px=(
                                self.seg_edge_roi_expand_px
                                if self.seg_edge_roi_refine else 0),
                        )
                        self._store_segmentation_cache(track_id, bbox_tuple, seg_result)
                    except Exception as e:
                        print(f"分割精化失败: {e}")
                        seg_result = None

        seg_top, seg_bottom, _seg_top_conf, seg_bot_conf = self._seg_edge_values(seg_result)
        # 船底先验：分割下沿（置信度够）优先，否则退回检测框底边。
        # 第十一轮：先验**只**用于置信度与一致性校验；
        # 水线搜索 ROI（ROI-B）锚在**检测框底边**，区域更窄、更准。
        prior_bottom = None
        if (seg_bottom is not None
                and seg_bot_conf >= self.seg_edge_min_confidence):
            prior_bottom = int(seg_bottom)

        # ========== 步骤 C：水线定位（Canny 结构密度塌陷法 + 光流补偿） ==========
        waterline_from_flow = None
        # 第三十轮（需求2）：**保留亚像素行号**。
        # 卡尔曼输出的是浮点行号，以前只把 int(...) 交出去，
        # 像素高度于是被量化到整行（±0.5 px 的量化噪声）。
        waterline_float = None

        # 光流开关与水线开关是**两件独立的事**：
        #   use_waterline_detection —— 是否用"水线"作为下边缘（判据来源）
        #   use_optical_flow       —— 该判据是否用光流（帧间运动补偿）
        #
        # 第二十六轮修的 bug：以前这里写的是
        #     if self.use_waterline_detection or self.use_optical_flow:
        # 也就是"只要开了光流，水线就一定参与测高"，
        # 而"关掉光流法"这个开关对水线判据**完全无效** ——
        # 用户做 A/B/C 三组对照实验时，
        # "启用水线检测 + 不用光流法"那一组跑的还是光流水线，
        # 三组结论自然分不开。现在两个开关都真正生效。
        if self.use_waterline_detection:
            try:
                # 光流水线水线检测只用于**视频**链路。
                #
                # 图片模式下 self.prev_img 可能还是"上一张不同的图片"，
                # 拿它做光流毫无意义（甚至会给出完全错误的水线），
                # 所以图片一律走密度塌陷法。
                is_video = str(self.source_context.get('source_type', 'image')) == 'video'
                # 只有**开了光流法**才把上一帧交给光流水线；
                # 关掉光流法时水线一律走基础边缘提取（密度塌陷法）。
                prev_for_flow = (self.prev_img
                                 if (is_video and self.use_optical_flow) else None)
                edge_info = self.edge_extractor.extract_refined_edges(
                    original_img, bbox_tuple, prev_for_flow,
                    ship_id=track_id, distance=final_distance,
                    anchor_bottom=int(y2),
                    prior_bottom=prior_bottom,
                )
                if edge_info and 'water_edge' in edge_info:
                    refine_y, refine_conf = edge_info['water_edge']
                    # 第三十轮：亚像素行号（缺失时退回到整数行号）
                    refine_y_float = edge_info.get('water_edge_float')
                    try:
                        refine_y_float = float(refine_y_float)
                    except (TypeError, ValueError):
                        refine_y_float = float(refine_y)
                    # 水线结果必须"可信"才允许覆盖分割下边缘：
                    #   1) 置信度不低于 flow_min_confidence（置信度由检测
                    #      自身证据算出：结构密度塌陷对比度 + 边缘支撑 +
                    #      与船底先验的一致性）
                    #   2) 相对**精化后的船底**不能跳变过大
                    #      （超过 flow_max_jump_ratio·框高）
                    # 否则 waterline_from_flow 保持 None，融合阶段回退到分割下边缘
                    if float(refine_conf) >= self.flow_min_confidence:
                        ref_bottom = prior_bottom if prior_bottom is not None else int(y2)
                        ship_h = max(y2 - y1, 1)
                        if abs(int(refine_y) - ref_bottom) < ship_h * self.flow_max_jump_ratio:
                            waterline_from_flow = int(refine_y)
                            waterline_float = refine_y_float
                        else:
                            print(f"由于精化跳变过大 ({abs(int(refine_y) - ref_bottom)}px)，已忽略本次水线修正")
                    else:
                        print(f"水线检测置信度过低 ({float(refine_conf):.2f})，回退到分割下边缘")
            except Exception as e:
                print(f"边缘精化失败: {e}")
                edge_info = None

        waterline_roi = edge_info.get('waterline_roi') if edge_info else None

        # ========== 边缘融合：上边缘与下边缘各取"最优来源" ==========
        #
        # 上边缘：分割掩膜比检测框准（有置信度才采用）
        # 下边缘：光流水线比检测框准；光流不可信时退回分割掩膜底边
        #
        # 关键：**测高必须用同一对边缘**，否则会把不同来源的修正量叠加，
        #       出现"框顶-框底"与"掩膜顶-水线"混用的高度错误。
        y_top_final, y_water_final, edge_sources = self._fuse_edges(
            bbox_tuple=bbox_tuple,
            seg_result=seg_result,
            waterline_from_flow=waterline_from_flow,
            img_shape=original_img.shape[:2],
            track_id=track_id,
            waterline_float=waterline_float,
        )

        seg_valid = seg_top is not None and seg_bottom is not None

        # 边缘越界/交叉（异常情况）→ 退回检测框
        if y_water_final <= y_top_final:
            y_top_final, y_water_final = bbox_y1, bbox_y2
            edge_sources = {'top': 'bbox', 'bottom': 'bbox'}

        # ========== 时序稳定性闸门（第二十六轮新增）==================
        #
        # 融合之后还有一道闸：**像素高度**也必须与这条航迹的历史一致。
        #
        # 上边缘来自分割掩膜、下边缘来自水线，两者都会逐帧抖动；
        # 前面那道"下边缘闸门"只管住下边缘，
        # 这里再对最终的像素高度做一次中位数 + MAD 判定：
        # 判为离群时**保持上一次的像素高度**（用下边缘回推），
        # 于是"A 组毛刺密集 / C 组向下尖刺"这类逐帧极值跳变被压住，
        # 同时不会像"直接归零"那样把曲线打成单点崩溃。
        box_h = max(int(bbox_y2 - bbox_y1), 1)
        pixel_height_gated = y_water_final - y_top_final
        height_decision = self._edge_gate.filter_value(
            track_id, pixel_height_gated, box_height=box_h)
        if height_decision.held:
            held_h = int(round(height_decision.value))
            new_bottom = y_top_final + held_h
            if new_bottom > y_top_final and new_bottom < original_img.shape[0]:
                y_water_final = new_bottom
                edge_sources['bottom'] = edge_sources.get('bottom', 'bbox')
                edge_sources['bottom_held'] = True
                edge_sources['bottom_hold_reason'] = height_decision.reason
            else:
                edge_sources['height_hold_failed'] = True
        else:
            pixel_height_gated = int(round(height_decision.value))

        # 分割信息在融合之后整理，才能带上"上下边缘来源"
        seg_info = self._describe_segmentation(seg_result, bbox_tuple, edge_sources)

        # ========== 步骤 E：针孔模型测高 ==========
        raw_height = 0.0
        corrected_height = 0.0
        refined_height = 0.0
        # 透视交叉校验的产出（第二十八轮需求7）
        ray_model_height = 0.0
        perspective_deviation_pct = 0.0
        # 像素高度是**纯几何量**，与"有没有距离"无关。
        #
        # 第二十六轮修的 bug：以前像素高度是"有米制高度时才报"，
        # 于是某一帧距离/AIS 短暂丢失 → 米制高度归零 → 像素高度也归零 →
        # 时序曲线上出现一个"直接掉到 0"的单点崩溃（B 组症状）。
        # 现在像素高度始终按几何报出，缺距离只影响米制值。
        pixel_height_bbox = int(bbox_y2 - bbox_y1)
        pixel_height_final = y_water_final - y_top_final
        # 缺距离与缺内参是两种不同的失败，必须分开报，
        # 否则用户会以为是"相机参数没识别"，实际是"AIS 没加载、图里也没有激光距离"。
        if final_distance <= 0:
            error_analysis = {
                'error': '没有距离，无法计算高度',
                'reason': 'no_distance',
                'message': '没有距离，无法计算高度（AIS 未加载，图中也未识别到激光距离）',
                'params_identified': params.get('params_identified', False),
            }
        else:
            error_analysis = {
                'error': '相机参数未识别，无法计算高度',
                'reason': 'no_intrinsics',
                'message': '相机参数未识别，无法计算高度',
                'params_identified': params.get('params_identified', False),
            }

        if params_valid and model.is_valid:
            # ---- 改正前：用**检测框**上下边缘直接测高（未做任何改正）----
            #
            # 这一项是"改正前"的唯一基准。以前直接用**精化后**的边缘，
            # 于是 raw_height 里已经含了 e1，改正器又不再重复累加，
            # 数据库里"改正前 / 改正后"两列永远相等 —— 看上去像改正没起作用，
            # 实际是基线取错了。改成"检测框测高 = 改正前"之后：
            #     改正前 = 检测框测高；改正后 = 边缘精化 + 姿态改正
            #
            # 口径（第二十二轮要求）：**直接用检测框所占的像素数值**换算，
            # 即平行投影 H = h · d / f —— 射线模型会额外引入"上下边缘到光轴
            # 的视角差"，"改正前"那一列就不再是纯粹的检测框口径。
            raw_height = model.metric_height(pixel_height_bbox)

            # ---- 边缘精化后的高度（改正后的起点）----
            # 同样是"像素数值 × d / f"：精化后的上下边缘之差就是像素高度。
            refined_height = model.metric_height(pixel_height_final)
            error_analysis = None

            # ---- 透视交叉校验（第二十八轮需求7）------------------------
            #
            # 交底书 E2 的 H = h·d/f 是**平行投影近似**：它把"上下边缘
            # 到光轴的视角差"整体忽略了。船不在光轴上（或相机有俯仰角）
            # 时，这个偏差是**系统性**的，误差改正器也纠正不了。
            #
            # 这里**不改变交付口径**（仍然是 h·d/f，验收脚本依赖这一点），
            # 只是额外算一遍**逐点射线模型** h(y) = d·tan(tilt+atan((y−c_y)/f))，
            # 把两者的相对偏差作为**诊断量**报出来（偏差 > 3% → 界面提示
            # "该目标离光轴较远/相机有俯仰"），让"高度到底准不准"有可核对口径。
            ray_model_height = 0.0
            perspective_deviation_pct = 0.0
            try:
                _ray = model.height_between(y_top_final, y_water_final,
                                            use_ray_model=True)
                ray_model_height = float(getattr(_ray, 'metric_height', 0.0))
                if refined_height > 0 and ray_model_height > 0:
                    perspective_deviation_pct = (
                        (ray_model_height - refined_height)
                        / refined_height * 100.0)
            except Exception:
                ray_model_height = 0.0
                perspective_deviation_pct = 0.0

            # ========== 步骤 F：误差改正 ==========
            ship_params = dict(params)
            ship_params['used_distance'] = final_distance
            # 航迹号：只在**视频**链路下发。
            #
            # 有了它，改正器才会启用"分航迹的稳健中位数滤波"，
            # 抑制单点粗差与毛刺；图片模式是单帧，没有时序可滤，
            # 而且不同图片若共用航迹号会互相污染，因此不下发。
            _is_video_ctx = (str(self.source_context.get('source_type', 'image'))
                             == 'video')
            ship_params['track_id'] = (int(track_id)
                                       if (_is_video_ctx and track_id is not None
                                           and int(track_id) >= 0) else None)
            # 当前帧图像用于姿态估计（ORB 特征匹配）
            ship_params['current_frame'] = original_img
            # 参考帧 —— 少了它，姿态改正就走不到专利的"本质矩阵"主流程，
            # 只会退回"只做估计、不改正高度"的兜底路径。
            ref_frame = self._attitude_reference_frame()
            if ref_frame is not None:
                ship_params['reference_frame'] = ref_frame

            # e1：边缘精化量（像素）—— 精化后的像素高度相对检测框高度的变化。
            # 测高用的是精化后的边缘，因此 e1 不再以像素量重复累加；
            # 它的**米制**真实变化由 height_after − height_before 给出。
            # 键名必须与改正器一致（'edge_error_px'），否则改正器会退回
            # 分割模块自己的 Δh_edge，上报的精化量与实际用的边缘对不上
            ship_params['edge_error_px'] = float(pixel_height_final - pixel_height_bbox)
            ship_params['edge_correction_applied'] = True
            ship_params['edge_sources'] = edge_sources
            ship_params['pixel_height_bbox'] = float(pixel_height_bbox)
            ship_params['pixel_height_final'] = float(pixel_height_final)
            # 改正前后的两个基线（米）：检测框测高 vs 精化后测高
            ship_params['height_before_edge_m'] = float(raw_height)
            ship_params['height_after_edge_m'] = float(refined_height)
            # 第二十八轮（需求7）：透视交叉校验的两个诊断量
            ship_params['ray_model_height_m'] = float(ray_model_height)
            ship_params['perspective_deviation_pct'] = float(perspective_deviation_pct)

            if seg_valid:
                ship_params['segmentation_result'] = seg_result

            if self.use_error_correction and self.height_corrector:
                try:
                    correction_result = self.height_corrector.correct_height(
                        float(raw_height), ship_params, bbox_tuple)
                    corrected_height = correction_result['height']
                    error_analysis = correction_result['error_analysis']
                except Exception as e:
                    print(f"误差改正失败: {e}")
                    corrected_height = refined_height
            else:
                # 未启用误差改正：给**边缘精化后**的测高结果。
                #
                # 这里曾经直接返回 raw_height（= 检测框测高），于是"关闭
                # 误差改正"会连带把**分割/水线精化**的结果一起丢掉 ——
                # 用户看到的仍然是检测框的高度，而不是"改正后的高度"。
                # 交付要求是：高度取"分割顶点 → 分割底部"（用了水线检测
                # 则是"分割顶点 → 水线"），这条链路属于精化，不属于误差
                # 改正，不该被开关一起关掉。
                corrected_height = refined_height

        result = ShipDetectionResult(
            bbox=bbox_tuple,
            confidence=round(float(conf), 3),
            height=round(corrected_height, 2),
            y_water=int(y_water_final),
            y_top=int(y_top_final),
            used_distance=final_distance,
            raw_height=round(raw_height, 2) if raw_height > 0 else 0.0,
            # 像素高度是纯几何量，**不因缺距离而归零**（第二十六轮修），
            # 否则时序曲线上会出现"掉到 0"的单点崩溃。
            raw_pixel_height=float(pixel_height_bbox),
            pixel_height=float(pixel_height_final),
            # 透视交叉校验（第二十八轮需求7）：射线模型高度与平行投影
            # 口径的相对偏差（%）。交付高度仍是 h·d/f，这个字段只做诊断。
            ray_model_height=round(float(ray_model_height), 2),
            perspective_deviation_pct=round(float(perspective_deviation_pct), 2),
            edge_info=edge_info,
            error_analysis=error_analysis,
            waterline_roi=waterline_roi,
            track_id=int(track_id) if track_id is not None else -1,
            segmentation_info=seg_info,
            mmsi=self.target_mmsi,
            # 掩膜只用于显示叠加，不参与任何计算；不复制，直接引用
            segmentation_mask=(getattr(seg_result, 'mask', None)
                               if seg_result is not None else None),
        )

        # 更新统计信息（只在拿到有效高度时计数）
        if corrected_height > 0:
            self.detection_count += 1
            self.total_height += corrected_height
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _seg_edge_values(seg_result) -> Tuple[Optional[int], Optional[int],
                                              float, float]:
        """
        从分割结果里取出上下边缘与置信度

        刻意**不使用** ``SegmentationResult.is_valid``：该属性要求 mask 非空，
        而缓存重建的结果需要自己拼掩膜，容易被判成无效，
        导致缓存命中的边缘被白白丢弃。这里统一按数值字段判定有效性。

        :return: (y_top, y_bottom, top_confidence, bottom_confidence)
        """
        if seg_result is None:
            return None, None, 0.0, 0.0
        y_top = getattr(seg_result, 'y_top', None)
        y_bottom = getattr(seg_result, 'y_bottom', None)
        if y_top is None or y_bottom is None:
            return None, None, 0.0, 0.0
        try:
            y_top = int(y_top)
            y_bottom = int(y_bottom)
        except Exception:
            return None, None, 0.0, 0.0
        top_conf = float(getattr(seg_result, 'top_confidence', 0.0) or 0.0)
        bot_conf = float(getattr(seg_result, 'bottom_confidence', 0.0) or 0.0)
        return y_top, y_bottom, top_conf, bot_conf

    # ------------------------------------------------------------------
    def _fuse_edges(self,
                    bbox_tuple: Tuple[int, int, int, int],
                    seg_result,
                    waterline_from_flow: Optional[int],
                    img_shape=None,
                    track_id: Optional[int] = None,
                    waterline_float: Optional[float] = None
                    ) -> Tuple[int, float, Dict[str, str]]:
        """
        边缘融合：把检测框、分割精化边缘、光流水线合成最终的上下边缘

        容差规则（类属性可调）::

            bh     = y2 - y1                      # 检测框高度
            expand = seg_edge_expand_ratio · bh   # 允许超出框的幅度
            y_top    ∈ [ y1 - expand , y2 )       # 上边缘允许上移 expand
            y_bottom ∈ ( y1 , y2 + expand ]       # 下边缘允许下移 expand

        也就是：**分割精化可以把检测框往外扩**（真实船顶常常比 YOLO 框顶更高，
        若只在框内取值就永远扩不上去），但最多扩 ``seg_edge_expand_ratio``
        倍框高；再往外说明分割证据不可信，放弃精化、退回检测框。
        取值同时裁剪到图像边界 [0, H-1]。

        置信度门槛：上下边缘各自要求 ≥ ``seg_edge_min_confidence``。

        来源优先级（第二十二轮要求的**成对**级联）：
            1) 分割上边缘 + 水线下边缘   → 两者都有置信度时
            2) 分割上边缘 + 分割下边缘   → 没有水线检测（或水线不可信）时
            3) 检测框上边缘 + 检测框下边缘 → 没用图像分割时
            三档**整对回退**，绝不允许"框顶 + 水线底"这种混搭：
            混搭出来的像素高度既不是检测框的，也不是任何一条边的。

        :return: (y_top_final, y_water_final, edge_sources)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox_tuple]
        img_h = int(img_shape[0]) if img_shape else (y2 + 1)

        bh = float(max(y2 - y1, 1))
        expand = float(self.seg_edge_expand_ratio) * bh

        y_top_final = y1
        y_water_final = y2
        edge_sources = {'top': 'bbox', 'bottom': 'bbox'}

        seg_top, seg_bottom, top_conf, bot_conf = self._seg_edge_values(seg_result)

        # ---- 上边缘：分割掩膜顶 ----
        seg_top_ok = False
        if seg_top is not None and top_conf >= self.seg_edge_min_confidence:
            lo = max(int(math.floor(y1 - expand)), 0)
            hi = min(int(y2 - 1), img_h - 1)
            if lo <= seg_top <= hi:
                y_top_final = seg_top
                seg_top_ok = True
                # 越出检测框时额外标记，方便 UI 区分"精化"与"扩框"
                edge_sources['top'] = ('segmentation' if seg_top >= y1
                                       else 'segmentation_out')
                # 第二十八轮（需求3）：上边缘也要过**时序闸门**。
                #
                # 分割掩膜的顶行逐帧会抖（桅杆、栏杆、集装箱边界都在
                # 那附近），抖动直接进到像素高度里。以前只有下边缘与
                # 像素高度两道闸门，上边缘是"裸取"的，是被忽略的
                # 毛刺来源之一。现在上边缘走一道**独立**闸门：
                # 抖动被压住、离群时短暂沿用上一次的稳定值，
                # 连续离群会强制重新同步（不会冻死）。
                filtered_top, top_reason, top_held = self._filter_top_edge(
                    track_id, seg_top, bh)
                if filtered_top != int(seg_top):
                    y_top_final = int(filtered_top)
                    edge_sources['top'] = 'segmentation'
                if top_reason:
                    edge_sources['top_gate'] = top_reason
                if top_held:
                    edge_sources['top_held'] = True
            else:
                print(f"分割上边缘 {seg_top} 超出允许范围 [{lo}, {hi}]，放弃上边缘精化")

        # ---- 下边缘：水线检测优先，其次分割掩膜底 ----
        seg_bottom_ok = False
        if seg_bottom is not None and bot_conf >= self.seg_edge_min_confidence:
            lo = max(int(y1 + 1), 0)
            hi = min(int(math.ceil(y2 + expand)), img_h - 1)
            if lo <= seg_bottom <= hi:
                seg_bottom_ok = True
                edge_sources['bottom'] = ('segmentation' if seg_bottom <= y2
                                          else 'segmentation_out')
            else:
                print(f"分割下边缘 {seg_bottom} 超出允许范围 [{lo}, {hi}]，放弃下边缘精化")

        # ---- 成对级联 ----
        #
        # 上边缘没有拿到可信的分割结果时，整对退回检测框：
        # 此时既不能用分割顶，也不能再用水线底（那是"框顶 + 水线底"的混搭）。
        if not seg_top_ok:
            if waterline_from_flow is not None:
                print("没有可用的分割上边缘，整对退回检测框（水线结果一并作废）")
            y_top_final, y_water_final = y1, y2
            edge_sources = {'top': 'bbox', 'bottom': 'bbox'}
            return int(y_top_final), int(y_water_final), edge_sources

        # 有分割上边缘：下边缘优先用水线，其次用分割底
        if waterline_from_flow is not None:
            y_water_final = int(waterline_from_flow)
            edge_sources['bottom'] = 'waterline'
            # 第三十轮（需求2）：**保留亚像素**。
            #
            # 卡尔曼输出的水线行号本来就是浮点（例如 512.37），
            # 以前只交出整数行 → 像素高度被量化到整行，
            # 等于在曲线上叠加了 ±0.5 px 的量化噪声
            # （1 px 对应几厘米，量化噪声就是几厘米）。
            # 现在把浮点行号一并带下去，
            # 让像素高度保留亚像素精度（测高层按整像素的量级使用）。
            if waterline_float is not None:
                try:
                    w_float = float(waterline_float)
                except (TypeError, ValueError):
                    w_float = None
                if (w_float is not None
                        and abs(round(w_float) - int(waterline_from_flow)) <= 1):
                    y_water_final = w_float
                    edge_sources['bottom_subpixel'] = True
        elif seg_bottom_ok:
            y_water_final = int(seg_bottom)
        else:
            # 既没有水线也没有可信的分割下边缘 → 整对退回检测框
            print("既没有水线也没有可用的分割下边缘，整对退回检测框")
            y_top_final, y_water_final = y1, y2
            edge_sources = {'top': 'bbox', 'bottom': 'bbox'}
            return int(y_top_final), int(y_water_final), edge_sources

        # ---- 下边缘时序稳定性闸门（第二十六轮新增）------------------
        #
        # 逐帧独立挑"当帧最优下边缘"，等于在时序曲线上叠加高频噪声源：
        # 水面反光、浪花遮挡时帧间下边缘能差十几像素。
        # 闸门按航迹维护"最近若干帧采信过的下边缘"，用中位数 + MAD 判离群：
        #   水线离群 → 换分割底；分割底离群 → 换检测框底；
        #   全都离群 → 保持上次采信的下边缘。
        # 只有在**上边缘确实是分割上边缘**时才做替换 —— 整对回退到检测框
        # 的分支已经提前 return。
        gate = getattr(self, '_edge_gate', None)
        if gate is not None and track_id is not None:
            candidates = [(int(y_water_final), edge_sources.get('bottom', 'bbox'))]
            if (waterline_from_flow is not None
                    and edge_sources.get('bottom') != 'waterline'):
                candidates.append((int(waterline_from_flow), 'waterline'))
            if seg_bottom_ok:
                candidates.append((int(seg_bottom), 'segmentation'))
            candidates.append((int(y2), 'bbox'))
            decision = gate.filter_bottom(track_id, candidates,
                                          box_height=bh)
            if decision.value != int(y_water_final):
                edge_sources['bottom'] = decision.source
                edge_sources['bottom_gate'] = decision.reason
                if decision.held:
                    edge_sources['bottom_held'] = True
                # 闸门换掉了下边缘 → 亚像素信息作废（那一行没有亚像素）
                y_water_final = int(decision.value)
                edge_sources.pop('bottom_subpixel', None)
            elif decision.reason:
                edge_sources['bottom_gate'] = decision.reason

        # 第三十轮：下边缘可能是**浮点行号**（亚像素），
        # 上边缘仍是整数行（分割掩膜的顶行本就是整数）。
        return int(y_top_final), y_water_final, edge_sources

    # ------------------------------------------------------------------
    def _filter_top_edge(self, track_id, y_top, box_height=1.0):
        """
        上边缘的逐航迹时序滤波（第二十八轮需求3）

        分割掩膜的顶行逐帧会抖（桅杆、栏杆、集装箱边界都在那附近），
        抖动直接进到像素高度里。以前**上边缘是裸取的** ——
        只有下边缘与像素高度两道闸门管着它，是被忽略的毛刺来源之一。

        这里用一道**独立**的 :class:`EdgeStabilityGate`（独立实例 =
        独立历史，不会与下边缘 / 像素高度互相污染）：

        * 逐帧抖动 → 判为离群 → 短暂沿用上一次的稳定上边缘；
        * 连续离群 → 闸门自身的 ``FORCE_RESYNC_HOLDS`` 强制重新同步，
          **不会把输出冻死**（第二十七轮已修过同类问题）。

        :param track_id: 航迹号（<= 0 / None 表示不跟踪，直接原样返回）
        :param y_top: 本次测得的上边缘行号
        :param box_height: 检测框高度（像素），用于按比例缩放容差
        :return: ``(滤波后的行号, 说明, 是否沿用了上次值)``
        """
        try:
            raw = int(y_top)
        except (TypeError, ValueError):
            return int(y_top), '', False
        gate = getattr(self, '_top_gate', None)
        if gate is None or track_id is None or int(track_id) <= 0:
            return raw, '', False
        decision = gate.filter_value(int(track_id), float(raw),
                                     box_height=box_height)
        return int(round(decision.value)), decision.reason, bool(decision.held)

    # ------------------------------------------------------------------
    @staticmethod
    def _describe_segmentation(seg_result,
                               bbox_tuple=None,
                               edge_sources=None) -> Optional[Dict]:
        """
        把分割结果整理成可序列化的字典（供 UI 展示）

        字段清单::

            valid              是否有可用的分割上下边缘
            method             分割算法路径（maskrcnn_sft / grabcut_edge / ..._cached）
            y_top              精化后的上边缘（像素行号）
            y_bottom           精化后的下边缘（像素行号）
            pixel_height       精化后的像素高度 = y_bottom - y_top
            bbox_height        检测框像素高度 = bbox_y2 - bbox_y1
            bbox_top/bbox_bottom 检测框的上下边缘行号
            top_source         上边缘来源：bbox / segmentation / segmentation_out
            bottom_source      下边缘来源：bbox / segmentation / segmentation_out / optical_flow
            top_confidence     上边缘置信度
            bottom_confidence  下边缘置信度
            delta_h_up         Δh_up（像素，= y_top − bbox_top；
                                负值表示真实上边缘比检测框上边缘更高）
            delta_h_down       Δh_down（像素，= bbox_bottom − y_bottom；
                                正值表示真实下边缘比检测框下边缘更高）
            delta_h_edge       Δh_up + Δh_down
            notes              备注
        """
        if seg_result is None:
            return None
        try:
            y_top, y_bottom, top_conf, bot_conf = ShipDetector._seg_edge_values(seg_result)
            bbox_height = None
            bbox_top = bbox_bottom = None
            if bbox_tuple is not None:
                _bx1, by1, _bx2, by2 = [int(v) for v in bbox_tuple]
                bbox_top, bbox_bottom = by1, by2
                bbox_height = by2 - by1

            sources = edge_sources or {}
            return {
                'valid': bool(y_top is not None and y_bottom is not None
                              and y_bottom > y_top),
                'method': getattr(seg_result, 'method', ''),
                'y_top': y_top,
                'y_bottom': y_bottom,
                'pixel_height': (y_bottom - y_top) if (y_top is not None
                                                       and y_bottom is not None) else 0,
                'bbox_height': bbox_height,
                'bbox_top': bbox_top,
                'bbox_bottom': bbox_bottom,
                'top_source': sources.get('top', 'bbox'),
                'bottom_source': sources.get('bottom', 'bbox'),
                'top_confidence': top_conf,
                'bottom_confidence': bot_conf,
                'delta_h_up': float(getattr(seg_result, 'delta_h_up', 0.0) or 0.0),
                'delta_h_down': float(getattr(seg_result, 'delta_h_down', 0.0) or 0.0),
                'delta_h_edge': float(getattr(seg_result, 'delta_h_edge', 0.0) or 0.0),
                'notes': getattr(seg_result, 'notes', ''),
            }
        except Exception:
            return None

    # ==================================================================
    # 姿态改正的参考图（图片模式的双图流程）
    # ==================================================================
    def _attitude_corrector(self):
        """取船舶姿态改正器（未启用误差改正时返回 None）"""
        if self.height_corrector is None:
            return None
        return getattr(self.height_corrector, 'ship_attitude_corrector', None)

    def _attitude_reference_frame(self) -> Optional[np.ndarray]:
        """当前参与姿态改正的参考帧（灰度图）"""
        corrector = self._attitude_corrector()
        if corrector is None:
            return None
        return getattr(corrector, 'reference_frame', None)

    # ------------------------------------------------------------------
    def _detect_ship_boxes_in_image(self, image: np.ndarray
                                    ) -> List[Tuple[int, int, int, int]]:
        """
        在任意一张图上检出船的检测框（返回原图坐标系的框）

        用途：姿态改正的**参考图**也是一张独立的画面，它同样叠着 OSD
        文字。参考图侧的角点检测必须限定在"参考图里的船"附近，
        否则文字笔画会被当成角点，匹配点全落在文字上
        （交付需求：检测角点的范围在检测框周围，上下左右各扩展一些像素）。

        :param image: 输入图（BGR）
        :return: 检测框列表 ``[(x1, y1, x2, y2), ...]``；检不到返回空列表
        """
        out: List[Tuple[int, int, int, int]] = []
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return out
        try:
            original, detect_img, _display, size_info = self.preprocess_image(image)
            boxes = self._run_detection(detect_img, original, size_info)
        except Exception as exc:
            print(f"[姿态] 参考图船体检测失败: {exc}")
            return out
        for item in (boxes or []):
            bbox = item.get('bbox') if isinstance(item, dict) else item
            try:
                x1, y1, x2, y2 = [int(round(float(v))) for v in tuple(bbox)[:4]]
            except (TypeError, ValueError, IndexError):
                continue
            if x2 > x1 and y2 > y1:
                out.append((x1, y1, x2, y2))
        return out

    # ------------------------------------------------------------------
    def set_attitude_reference_image(self, image: np.ndarray,
                                     distance: Optional[float] = None) -> Dict:
        """
        指定姿态改正的参考图（图片模式：一张参考图 + 一张待测图）

        参考图里同样叠着 OSD 文字，所以这里**先在参考图上检一次船**，
        把船的检测框交给姿态改正器 —— 参考图侧的角点检测就限定在这个
        框附近（上下左右各扩展若干像素），不会再把文字笔画当成角点。

        :param image: 参考图（BGR）
        :param distance: 参考图对应的距离（米，可为 None）
        :return: 参考帧状态字典
        """
        corrector = self._attitude_corrector()
        if corrector is None:
            raise RuntimeError('误差改正未启用，无法指定姿态参考图')
        ship_boxes = self._detect_ship_boxes_in_image(image)
        # 多船时取画面中间的那一艘（与主检测流程的排序一致）
        ship_box = None
        if ship_boxes:
            if len(ship_boxes) == 1:
                ship_box = ship_boxes[0]
            else:
                cx = image.shape[1] / 2.0
                ship_box = min(ship_boxes,
                               key=lambda b: abs((b[0] + b[2]) / 2.0 - cx))
        return corrector.set_reference_image(image, distance,
                                             ship_box=ship_box)

    # ------------------------------------------------------------------
    def clear_attitude_reference_image(self) -> Dict:
        """清除手动指定的姿态参考图（回到"无参考图片，不进行姿态改正"）"""
        corrector = self._attitude_corrector()
        if corrector is None:
            return {}
        return corrector.clear_reference_image()

    # ------------------------------------------------------------------
    def set_attitude_auto_reference(self, enabled: bool) -> None:
        """
        开关"自动从视频流缓存首个远景帧作为姿态参考"

        视频模式：True —— 缓存第一个距离 > 门限（默认 3 km）的帧；
        图片模式：False —— 没有视频流，改由用户手动提供参考图。
        """
        corrector = self._attitude_corrector()
        if corrector is not None:
            corrector.set_auto_reference(bool(enabled))

    # ------------------------------------------------------------------
    def get_attitude_reference_image(self) -> Optional[np.ndarray]:
        """取当前参考图的彩色原帧（界面分屏显示用）"""
        corrector = self._attitude_corrector()
        if corrector is None:
            return None
        return getattr(corrector, 'reference_color_frame', None)

    # ------------------------------------------------------------------
    def get_last_attitude_match_points(self) -> Dict:
        """
        取最近一次姿态改正真正用到的匹配点（绘图层画角点用）

        :return: ``{'num_matches': int,
                     'reference_points': [(x, y), ...],
                     'current_points': [(x, y), ...]}``
        """
        empty = {'num_matches': 0, 'reference_points': [], 'current_points': []}
        corrector = self._attitude_corrector()
        if corrector is None:
            return empty
        data = getattr(corrector, 'last_match_points', None) or {}
        try:
            num = int(data.get('num_matches') or 0)
        except (TypeError, ValueError):
            num = 0
        return {
            'num_matches': num,
            'reference_points': list(data.get('reference') or []),
            'current_points': list(data.get('current') or []),
        }

    def _draw_options_with_matches(self) -> Dict:
        """绘图选项 + 最近一次的姿态匹配点（当前侧，画在主画面上）"""
        options = dict(self.draw_options)
        try:
            options['match_points'] = (
                self.get_last_attitude_match_points().get('current_points') or [])
        except Exception as exc:
            print(f"[姿态] 读取匹配点失败: {exc}")
            options['match_points'] = []
        return options

    def get_attitude_match_points(self, current_image=None, roi_boxes=None) -> Dict:
        """
        取参考图与当前帧的匹配特征点（界面可视化"是否真的匹配上"用）

        :param current_image: 待测图（BGR）。不传则用最近一次参与姿态改正的帧。
        :param roi_boxes: 当前帧里的检测框 ``[(x1, y1, x2, y2), ...]``。
            给了之后角点检测**只在检测框附近**进行 —— 画面上的 OSD
            文字笔画也是角点，全图检测会把它们当成匹配点。
        :return: 见 :meth:`Core.correction.attitude.ShipAttitudeErrorCorrector.match_keypoints`
        """
        empty = {'ok': False, 'reason': '', 'num_matches': 0,
                 'reference_points': [], 'current_points': [], 'matched_pairs': []}
        corrector = self._attitude_corrector()
        if corrector is None:
            empty['reason'] = '误差改正未启用'
            return empty
        ref = getattr(corrector, 'reference_frame', None)
        cur = current_image
        if cur is None:
            cur = getattr(corrector, 'last_current_frame', None)
        if ref is None or cur is None:
            empty['reason'] = '缺少参考图或当前帧'
            return empty
        return corrector.match_keypoints(ref, cur, roi_boxes=roi_boxes)

    # ------------------------------------------------------------------
    def _warmup_pose_backend(self) -> None:
        """
        后台预热姿态改正用的 ORB 特征检测器（第二十六轮性能优化）

        OpenCV 的 ORB 在**进程内第一次**调用 detectAndCompute 时要 ~1.2 s
        （一次性初始化，与图像大小无关：64×64 的小图同样要 1.2 s）。
        这 1.2 s 如果落在视频的第一帧上，用户看到的就是"开头卡一下"。

        这里在检测器构造时用**守护线程**提前热身：
          * 不阻塞界面启动（预热在后台线程里跑）；
          * 检测线程与预热线程共用同一个 ORB 对象 + 同一把锁，不会并发调用。
        """
        if not self.use_error_correction or self.height_corrector is None:
            return
        corrector = getattr(self.height_corrector, 'ship_attitude_corrector', None)
        if corrector is None:
            return
        try:
            def _worker():
                try:
                    corrector.warmup_orb()
                except Exception:
                    pass
            t = threading.Thread(target=_worker, name='orb-warmup', daemon=True)
            t.start()
        except Exception:
            pass

    def _update_pose_reference(self, frame: np.ndarray, distance: float,
                               ship_boxes=None):
        """
        步骤 F2：维护姿态改正的远景参考图

        交底书规定：> 3km 的远景图为参考图，近景为待校正图。
        这里按间隔采样，避免每帧都做 ORB 带来的性能开销。

        :param ship_boxes: 本帧检出的船的检测框 —— 参考帧一旦被锁定，
            这个框就是参考图侧的"船体区域"，参考图侧的角点检测只在
            它附近进行（交付需求：角点范围限定在检测框上下左右扩展区域）。
        """
        if not self.use_error_correction or self.height_corrector is None:
            return
        corrector = getattr(self.height_corrector, 'ship_attitude_corrector', None)
        if corrector is None:
            return

        try:
            distance_changed = (self._last_pose_distance is None or
                                abs(distance - self._last_pose_distance) > 1.0)
            if self._frame_index % self._pose_frame_interval == 0 or distance_changed:
                ship_box = None
                if ship_boxes:
                    if len(ship_boxes) == 1:
                        ship_box = ship_boxes[0]
                    else:
                        cx = frame.shape[1] / 2.0
                        ship_box = min(ship_boxes,
                                       key=lambda b: abs((b[0] + b[2]) / 2.0 - cx))
                # 第二十轮：把**全部**船框一并给过去 ——
                # 参考图侧的角点检测范围覆盖画面里的每一条船，
                # 匹配点数从十几个升到几十个。
                corrector.add_candidate_frame(frame, distance,
                                             ship_box=ship_box,
                                             ship_boxes=ship_boxes)
                self._last_pose_distance = distance
        except Exception as e:
            print(f"姿态参考帧更新失败: {e}")

    # ==================================================================
    # 统计与开关
    # ==================================================================
    def _draw_results(self, img: np.ndarray, ships_info: List[ShipDetectionResult],
                      params: Dict, size_info: Dict) -> np.ndarray:
        """在图像上绘制检测结果（供 UI 视频线程调用）

        与内部 ``detect_ships`` 使用同一套绘制逻辑，保证图片模式与视频模式
        的标注样式一致（检测框、水线、上下边缘、航迹号、航迹尾迹等）。
        """
        if img is None:
            return img
        return draw_results(img, ships_info, params or {}, size_info or {},
                            trails=self.get_track_trails(),
                            options=self._draw_options_with_matches())

    # ------------------------------------------------------------------
    def get_track_trails(self,
                         max_trails: Optional[int] = None,
                         max_points: Optional[int] = None
                         ) -> Dict[int, List[Tuple[int, int, int, int]]]:
        """
        取当前所有航迹的历史位置（用于绘制尾迹）

        只返回**确认过**的航迹（tentative 的还没稳定，画出来是噪声），
        并按需截断点数，避免长视频把内存吃满。

        :param max_trails: 最多返回多少条航迹（None 用配置值）
        :param max_points: 每条最多返回多少个历史点（None 用配置值）
        :return: ``{track_id: [(x1,y1,x2,y2), ...]}``，按时间先后
        """
        if self.tracker is None:
            return {}
        limit_trails = int(self.draw_options.get('max_trails', 5)) \
            if max_trails is None else int(max_trails)
        limit_points = int(self.draw_options.get('max_trail_points', 30)) \
            if max_points is None else int(max_points)
        if limit_trails <= 0 or limit_points <= 0:
            return {}

        out: Dict[int, List[Tuple[int, int, int, int]]] = {}
        try:
            # 注意：``active_tracks`` 是**属性**（@property），不是方法。
            # 写成 ``active_tracks()`` 会抛 TypeError，而下面那个 except
            # 会把它吞掉 → 尾迹永远是空的，且没有任何报错线索。
            tracks = self.tracker.active_tracks
        except Exception as exc:
            print(f"[尾迹] 读取航迹失败: {type(exc).__name__}: {exc}")
            return {}

        # "确定是同一条船"的判据：至少命中这么多次**真实检测**。
        # 跟踪器本身要 3 次才置为 CONFIRMED（那是为了稳高度），
        # 但画航迹没必要等那么久 —— 两次一致的关联已经能说明是同一条船。
        min_hits = max(2, int(self.draw_options.get('trail_min_hits', 2)))

        for track in tracks:
            try:
                # 只用**真实检测**过的位置画轨迹：
                # 预测位置（is_predicted=True）是卡尔曼外推出来的，
                # 画出来会让人误以为船真的经过了那里。
                history = [obs for obs in track.history if not obs.is_predicted]
                if len(history) < min_hits:
                    continue
                # 去除范围：该船当前落在要去掉的区域内 → 尾迹也不画
                if self._bbox_in_erase_region(history[-1].bbox):
                    continue
                history = history[-limit_points:]
                out[int(track.track_id)] = [tuple(obs.bbox) for obs in history]
            except Exception:
                continue

        # 优先画航迹号大的（最新的）
        if len(out) > limit_trails:
            keep = sorted(out.keys(), reverse=True)[:limit_trails]
            out = {k: out[k] for k in keep}
        return out

    def set_draw_options(self, **options) -> None:
        """
        更新绘制选项（尾迹开关、尾迹数量等）

        :param options: 见 :func:`Core.measurement.drawing.default_draw_options`
        """
        if options:
            self.draw_options.update(options)

    def reset_tracking(self, new_session: bool = True):
        """
        清空跟踪状态（切换视频 / 图片序列时必须调用）

        不清的话，上一段视频的航迹会带着旧编号和旧高度继续存在，
        新视频里的船会继承上一个视频的航迹号与平滑高度。

        :param new_session: 是否同时在 TrackStore 里开启新会话
        """
        if self.tracker is not None:
            self.tracker.reset()
        self._frame_index = 0
        # 分割缓存是按航迹存的，换航迹/换视频后必须一起清掉，
        # 否则新目标会继承上一段的边缘偏移
        self.clear_segmentation_cache()
        # 第三十一轮：距离平滑改成单一窗口后，换视频必须把窗口清空 ——
        # 否则上一段视频的距离会残留在窗口里，给新段的高度带来滞后的偏差。
        try:
            self._distance_filter.reset()
            self._distance_last_raw.clear()
        except Exception:
            pass
        if new_session and self.track_store is not None:
            try:
                self.track_store.begin_session()
                print(f"[跟踪] 已开启新航迹会话: {self.track_store.session_id}")
            except Exception as exc:
                print(f"[跟踪] 开启新会话失败: {exc}")

    def enable_error_correction(self, enable: bool = True):
        """启用/禁用误差改正"""
        self.use_error_correction = enable
        if enable and self.height_corrector is None:
            self.height_corrector = HeightErrorCorrector()

    # ==================================================================
    # 目标船身份（MMSI）与桥梁超高预警
    # ==================================================================
    def set_target_mmsi(self, mmsi: Optional[str]) -> str:
        """
        设置当前追踪目标的 MMSI

        设置后：
          - 每条检测结果都带上这个 MMSI（界面显示、数据库记录都用它）
          - 航迹的唯一标识改成 "mmsi:<MMSI>"，跨会话不再变化

        :param mmsi: MMSI 字符串；空 / '0' 视为未设置
        :return: 规范化后的 MMSI
        """
        value = str(mmsi or '').strip()
        if value in ('', '0', 'None', 'null'):
            value = ''
        self.target_mmsi = value
        if self.track_store is not None:
            try:
                self.track_store.set_target_mmsi(value)
            except Exception as exc:
                print(f"[跟踪] 同步目标船号失败: {exc}")
        return value

    @property
    def mmsi(self) -> str:
        """当前目标船的 MMSI"""
        return self.target_mmsi

    def set_bridge_threshold(self, threshold_m: float, enabled: bool = True,
                             levels: Optional[Dict[str, float]] = None) -> None:
        """
        设置桥梁净空阈值（米）与各等级的触发高度

        :param threshold_m: 桥梁净空；<= 0 表示不判定
        :param enabled: 是否启用超高预警
        :param levels: ``{等级名: 绝对触发高度(米)}``；None 表示按净空取默认值
        """
        try:
            self.bridge_threshold_m = float(threshold_m or 0.0)
        except (TypeError, ValueError):
            self.bridge_threshold_m = 0.0
        self.alert_enabled = bool(enabled)
        if levels:
            clean: Dict[str, float] = {}
            for name, value in levels.items():
                try:
                    val = float(value)
                except (TypeError, ValueError):
                    continue
                if val > 0:
                    clean[str(name)] = val
            if clean:
                self.bridge_levels = clean

    def set_alert_callback(self, callback) -> None:
        """
        设置超高回调

        :param callback: ``Callable[[dict], None]``，收到的是事件字典；
                         传 None 表示取消回调
        """
        self.alert_callback = callback

    def set_source_context(self, source_type: str = 'image',
                           source_path: str = '') -> None:
        """
        设置当前数据来源（超高事件要记录来源）

        :param source_type: 'image' / 'video'
        :param source_path: 来源文件路径（只是字符串，不存图片）
        """
        previous = (self.source_context.get('source_type'),
                    self.source_context.get('source_path'))
        self.source_context['source_type'] = str(source_type or 'image')
        self.source_context['source_path'] = str(source_path or '')
        # 数据源变了 → 时序闸门的历史必须清空。
        #
        # 第二十六轮：闸门按航迹号记历史，而航迹号在不同数据源之间会重复
        # （新视频的第一条船又叫 track 1），不清理的话上一段视频的
        # "有效下边缘"会把新视频的头几帧判成离群。
        #
        # 判定条件用"类型 + 路径"：视频逐帧调用时路径不变（不重置），
        # 图片每张路径都不同（每张图独立测量，互不污染）。
        if previous != (self.source_context['source_type'],
                        self.source_context['source_path']):
            self._reset_temporal_state()

    # ------------------------------------------------------------------
    def _reset_temporal_state(self) -> None:
        """
        清空所有**跨帧**的时序状态（第二十六轮新增）

        时序闸门、EMA 历史、稳健中位数滤波、倾角平滑历史
        都是"跨帧"的；换了数据源（另一张图 / 另一段视频）之后
        这些历史必须清空，否则新数据源的头几帧会被旧历史判成离群。
        """
        try:
            self._edge_gate.reset()
        except Exception:
            pass
        try:
            # 第二十八轮：上边缘的时序闸门同样要清
            self._top_gate.reset()
        except Exception:
            pass
        try:
            # 第二十七轮：卡尔曼滤波状态也要一起清（否则重新开始一段检测时，
            # 上一段的状态会继续影响新一段的前几帧）
            self.edge_extractor.reset_filters()
        except Exception:
            pass
        try:
            if self.height_corrector is not None:
                # 第三十一轮：视频链路的高度滤波链换成 RobustHeightFilter，
                # 统计参照改名为 track_height_stats。
                self.height_corrector.track_height_stats.reset()
                self.height_corrector.track_height_filter.reset()
                self.height_corrector.random_corrector.reset()
                self.height_corrector._height_buffers.clear()
                self.height_corrector.height_buffer = []
        except Exception:
            pass
        try:
            if self.height_corrector is not None:
                self.height_corrector.ship_attitude_corrector._theta_histories.clear()
        except Exception:
            pass
        try:
            if self.height_corrector is not None:
                # 换数据源 → 解开"首个远景帧"的锁，
                # 否则新视频会永远沿用上一段视频的参考图。
                self.height_corrector.ship_attitude_corrector \
                    .reset_auto_candidate_state()
        except Exception:
            pass

    def _check_over_height(self, ships_info: List[ShipDetectionResult],
                           params: Optional[Dict] = None) -> List[Dict]:
        """
        检查本帧是否有船超过桥梁净空阈值

        **只回调、不在这里落库**：落库交给 UI 层（有数据库管理器的一侧），
        这样核心层不依赖数据库，方便单独测试。

        :param ships_info: 本帧的检测结果
        :param params: 参数（取距离等）
        :return: 触发的事件字典列表
        """
        events: List[Dict] = []
        if not self.alert_enabled or self.bridge_threshold_m <= 0 or not ships_info:
            return events

        try:
            from ..alerting.evaluator import evaluate
            from ..alerting.config import BridgeAlertConfig
        except Exception as exc:
            print(f"[预警] 预警模块不可用: {exc}")
            return events

        config = BridgeAlertConfig(enabled=True, threshold_m=self.bridge_threshold_m)
        # 等级阈值要跟界面配置一致（用户在「超限预警」页可以逐档改）
        levels = getattr(self, 'bridge_levels', None)
        if levels:
            config.levels = dict(levels)
            config.level_mode = 'absolute'
        store = getattr(self, 'track_store', None)
        session_id = getattr(store, 'session_id', '') or ''
        ctx = self.source_context or {}

        for ship in ships_info:
            height = float(getattr(ship, 'height', 0.0) or 0.0)
            if height <= 0:
                continue
            event = evaluate(
                height,
                config,
                mmsi=self.target_mmsi or getattr(ship, 'mmsi', ''),
                session_id=session_id,
                track_uid=(store.track_uid(ship.track_id)
                           if store is not None and ship.track_id >= 0 else ''),
                source_type=str((params or {}).get('source_type')
                                or ctx.get('source_type', 'image')),
                source_path=str((params or {}).get('source_path')
                                or ctx.get('source_path', '')),
                frame_index=int(getattr(self, '_frame_index', 0) or 0),
                distance_m=float(getattr(ship, 'used_distance', 0.0) or 0.0),
                confidence=float(getattr(ship, 'confidence', 0.0) or 0.0),
                timestamp=str((params or {}).get('timestamp', '') or '') or None,
            )
            if event is None:
                continue
            events.append(event.to_row())
            try:
                if self.alert_callback is not None:
                    self.alert_callback(events[-1])
            except Exception as exc:
                print(f"[预警] 回调失败: {exc}")
        return events

    # ------------------------------------------------------------------
    # 分割模块开关（供 UI 调用）
    # ------------------------------------------------------------------
    def _ensure_segmenter(self, force: bool = False) -> Optional[ShipSegmenter]:
        """
        懒加载分割器

        分割器可能在构造之后才被打开（UI 开关），因此这里按需创建；
        创建失败时记下失败标记，避免每帧都重试。

        :param force: True 时忽略失败标记强制重建（切换模型时用）
        :return: ShipSegmenter 或 None
        """
        if self.segmenter is not None:
            return self.segmenter
        if self._segmenter_init_failed and not force:
            # 失败不是永久的：等冷却时间到了再试一次。
            # 以前这里一失败就整个会话都放弃分割，于是"第一次打开某个
            # 视频时分割没生效，换一个视频也一直不生效"。
            # 真正的原因是那次加载可能是瞬时故障（文件被占用、内存紧张）。
            if (time.time() - self._segmenter_failed_at) < self.SEGMENTER_RETRY_COOLDOWN:
                return None
        try:
            self.segmenter = ShipSegmenter(mask_model=self.segmentation_model_path)
            self._segmenter_init_failed = False
            self._segmenter_failed_at = 0.0
        except Exception as e:
            print(f"分割模块初始化失败，改用检测框边缘: {e}")
            self.segmenter = None
            self._segmenter_init_failed = True
            self._segmenter_failed_at = time.time()
        return self.segmenter

    def set_segmentation_enabled(self, enable: bool) -> None:
        """
        启用 / 禁用图像分割精化（供 UI 开关使用）

        - 关闭时**完全跳过分割**（不调用 segmenter），并清空分割缓存
        - 打开时确保分割器可用（必要时懒加载）

        :param enable: True 启用，False 禁用
        """
        self.use_segmentation = bool(enable)
        if self.use_segmentation:
            self._ensure_segmenter()
        else:
            self.clear_segmentation_cache()

    def set_edge_roi_refine(self, enable: bool,
                            expand_px: Optional[int] = None) -> None:
        """
        设置上下边缘 ROI 精细分割

        需求："在检测框的上下边缘各扩展一定像素，然后在这两个 ROI 区域内
        做更精细化的分割，以提升检测精度" —— 扩展出来的窄带罩住桅杆顶与水线。

        第二十七轮（需求4）：同一个数值现在也用来决定**水线搜索区域** ——
        "就按照我设置的边缘 ROI 扩展中的数值进行优化下边缘的提取；
        而且只在检测框的底边上下扩展该数值，然后在这个区域内进行"。
        因此这里的扩展量会同步给水线检测器（检测框底边上下各扩展同样的值）。

        :param enable: 是否启用
        :param expand_px: 扩展像素数；None 表示保持当前值
        """
        self.seg_edge_roi_refine = bool(enable)
        if expand_px is not None:
            try:
                self.seg_edge_roi_expand_px = max(0, int(expand_px))
            except (TypeError, ValueError):
                pass
            # 同步给水线搜索 ROI（第二十七轮需求4）
            self.edge_extractor.set_waterline_roi_expand(
                self.seg_edge_roi_expand_px)
        # 边缘来源变了，缓存里的偏移量不再适用
        self.clear_segmentation_cache()

    # ------------------------------------------------------------------
    def set_corner_roi_expand_px(self, expand_px: int) -> None:
        """
        设置角点（姿态特征）检测范围 —— 船舶检测框上下左右各扩展多少像素

        第二十二轮交付："角点检测的范围…就在船舶检测框范围之内
        （上下左右各扩展 N 个像素，N 可设置）"。

        :param expand_px: 扩展像素数；负数按 0 处理
        """
        try:
            value = max(0, int(expand_px))
        except (TypeError, ValueError):
            return
        corrector = self._attitude_corrector()
        if corrector is None:
            return
        setter = getattr(corrector, 'set_roi_expand_px', None)
        if setter is not None:
            setter(value)

    # ------------------------------------------------------------------
    # 手动框选 ROI（需求 18）
    # ------------------------------------------------------------------

    #: 手动 ROI 的航迹号基址（与全局航迹号错开，两个体系互不干扰）
    ROI_TRACK_ID_BASE = 100000

    def set_manual_rois(self, rois) -> List[Tuple[int, int, int, int]]:
        """
        设置用户手动框选的 ROI（图像像素坐标）

        需求："可以在图片或者视频中手动绘制矩形框，然后在这个框内进行
        船舶检测、目标跟踪等操作，支持手动绘制多个矩形框，
        同时不影响自动检测的结果" —— ROI 用来补模型漏检的船。

        :param rois: [(x1, y1, x2, y2), ...]
        :return: 规范化之后的 ROI 列表
        """
        cleaned: List[Tuple[int, int, int, int]] = []
        for r in (rois or []):
            try:
                x1, y1, x2, y2 = [int(v) for v in r]
            except (TypeError, ValueError):
                continue
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                cleaned.append((x1, y1, x2, y2))
        self._manual_rois = cleaned
        # ROI 数量变少时，多余的跟踪器要丢掉（否则航迹会一直悬着）
        for idx in list(self._roi_trackers.keys()):
            if idx >= len(cleaned):
                self._roi_trackers.pop(idx, None)
        return list(self._manual_rois)

    def get_manual_rois(self) -> List[Tuple[int, int, int, int]]:
        """当前的手动 ROI 列表"""
        return list(self._manual_rois)

    def clear_manual_rois(self) -> None:
        """清空手动 ROI 及其跟踪器"""
        self._manual_rois = []
        self._roi_trackers.clear()

    # ------------------------------------------------------------------
    # 去除范围（画一个区域 → 去掉区域内的检测框）
    # ------------------------------------------------------------------
    #
    # 交付需求："清除检测框的机制和绘制检测框的机制一样，需要我绘制区域，
    # 然后去除这个区域内的检测框，包括自动检测的框也可以通过这种方式去除"。
    #
    # 与"手动检测框"正好相反：手动框是**加**检测范围，去除范围是**减**。
    # 判定规则：检测框的**中心**落在范围内，或框与范围的重叠面积
    # 超过框面积的一半 → 判定为"范围内的框"，予以剔除。

    def set_erase_regions(self, regions) -> List[Tuple[int, int, int, int]]:
        """
        设置"要去掉"的区域（图像像素坐标）

        :param regions: [(x1, y1, x2, y2), ...]
        :return: 规范化之后的区域列表
        """
        cleaned: List[Tuple[int, int, int, int]] = []
        for r in (regions or []):
            try:
                x1, y1, x2, y2 = [int(v) for v in r]
            except (TypeError, ValueError):
                continue
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                cleaned.append((x1, y1, x2, y2))
        self._erase_regions = cleaned
        return list(self._erase_regions)

    def get_erase_regions(self) -> List[Tuple[int, int, int, int]]:
        """当前的去除范围列表"""
        return list(self._erase_regions)

    def clear_erase_regions(self) -> None:
        """清空去除范围"""
        self._erase_regions = []

    def _bbox_in_erase_region(self, bbox) -> bool:
        """检测框是否落在某个去除范围内"""
        if not self._erase_regions:
            return False
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox]
        except (TypeError, ValueError):
            return False
        bw = max(1e-6, x2 - x1)
        bh = max(1e-6, y2 - y1)
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        for rx1, ry1, rx2, ry2 in self._erase_regions:
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                return True
            ix = max(0.0, min(x2, rx2) - max(x1, rx1))
            iy = max(0.0, min(y2, ry2) - max(y1, ry1))
            if ix * iy >= 0.5 * bw * bh:
                return True
        return False

    def _roi_tracker(self, roi_index: int):
        """取（必要时创建）某个 ROI 专属的跟踪器"""
        tracker = self._roi_trackers.get(roi_index)
        if tracker is None:
            # 不挂 track_store：手动 ROI 的航迹**不落库**，
            # 它只是补检，不应该污染正式的测量记录
            tracker = ShipTracker(track_store=None)
            self._roi_trackers[roi_index] = tracker
        return tracker

    def _roi_track_history(self, tracker, local_tid: int
                           ) -> List[Tuple[int, int, int, int]]:
        """
        取某个 ROI 内一条航迹的历史位置（用于绘制动态跟踪轨迹）

        与 :meth:`get_track_trails` 一样，只用**真实检测**过的位置 ——
        卡尔曼外推出来的预测位置画上去会让人误以为船真的经过了那里。
        """
        try:
            track = tracker.get_track(int(local_tid))
        except Exception:
            return []
        if track is None:
            return []
        try:
            history = [obs for obs in track.history if not obs.is_predicted]
        except Exception:
            return []
        # 滑动窗口：只保留最近 N 个轨迹点，超出阈值的最早点位自动丢弃
        limit = int(self.draw_options.get('max_trail_points', 10))
        if limit > 0:
            history = history[-limit:]
        return [tuple(obs.bbox) for obs in history]

    def detect_in_rois(self, img, rois=None, params=None,
                       distance_m=None, manual_params=None) -> List[Dict]:
        """
        在用户手动框选的 ROI 内做检测 + 目标跟踪

        与自动检测**完全独立**：

        · 每个 ROI 有自己的跟踪器，航迹号与全局航迹不冲突；
        · 不写航迹库、不触发超高预警、不改动自动检测的结果；
        · 返回值单独交给界面另行绘制（不同颜色、不同标签）。

        :param img: 全幅图像（BGR）
        :param rois: ROI 列表；None 表示用 ``set_manual_rois`` 设过的
        :param params: 相机参数（一般是自动检测那一遍的结果）
        :param distance_m: 测距距离（米）
        :param manual_params: 手动参数（备用）
        :return: [{'roi_index', 'roi_bbox', 'ships': [...], 'trails': {...}}, ...]
        """
        with self._lock:
            return self._detect_in_rois(img, rois, params, distance_m,
                                        manual_params)

    def _detect_in_rois(self, img, rois, params, distance_m, manual_params):
        roi_list = list(rois) if rois is not None else list(self._manual_rois)
        if img is None or getattr(img, 'size', 0) == 0 or not roi_list:
            return []

        h, w = img.shape[:2]
        params = dict(params or {})
        params_valid = bool(params.get('valid')) and float(params.get('f_y') or 0) > 0
        model = PinholeHeightModel(params)
        final_distance = float(distance_m or params.get('used_distance') or 0.0)

        results: List[Dict] = []
        for idx, roi in enumerate(roi_list):
            try:
                rx1, ry1, rx2, ry2 = [int(v) for v in roi]
            except (TypeError, ValueError):
                continue
            rx1 = max(0, min(rx1, w - 1))
            ry1 = max(0, min(ry1, h - 1))
            rx2 = max(rx1 + 1, min(rx2, w))
            ry2 = max(ry1 + 1, min(ry2, h))
            if (rx2 - rx1) < 8 or (ry2 - ry1) < 8:
                continue

            # 只在框内跑一次检测（裁剪后送进模型，天然就是"框内检测"）
            crop = np.ascontiguousarray(img[ry1:ry2, rx1:rx2])
            dets = self._detect_in_crop(crop)
            full_boxes: List[Dict] = []
            for d in dets:
                x1, y1, x2, y2 = d['bbox']
                full_boxes.append({
                    'bbox': (x1 + rx1, y1 + ry1, x2 + rx1, y2 + ry1),
                    'confidence': d['confidence'],
                })

            # ROI 专属跟踪器：航迹只在 ROI 内连续，不与全局航迹混用
            tracker = self._roi_tracker(idx)
            local_ids = tracker.update_with_ids(full_boxes,
                                                 frame_index=self._frame_index)

            ships = []
            roi_trails: Dict[int, List[Tuple[int, int, int, int]]] = {}
            for i, box in enumerate(full_boxes):
                local_tid = int(local_ids[i]) if i < len(local_ids) else -1
                # 送进分割缓存的航迹号要全局唯一，否则会和自动检测撞缓存
                global_tid = (self.ROI_TRACK_ID_BASE + idx * 10000 + local_tid
                              if local_tid >= 0 else -1)
                ship = self._process_detection(
                    box=box,
                    track_id=global_tid,
                    original_img=img,
                    params=params,
                    model=model,
                    params_valid=params_valid,
                    final_distance=final_distance,
                )
                if ship is None:
                    continue
                # 去除范围：范围内的框**彻底剔除**（画面 / 面板 / 计数都没有）
                if self._bbox_in_erase_region(ship.bbox):
                    continue
                # 航迹号保持全局唯一（不与自动检测撞号），
                # ROI 内的局部航迹号单独记一个字段，供界面显示
                ship.roi_index = idx
                ship.roi_track_id = local_tid
                ships.append(ship)
                # 动态跟踪轨迹：视频模式下，范围内的船同样要拖出尾迹。
                # 键用**全局**航迹号，绘制时才能和检测框对上是同一套配色。
                if local_tid >= 0:
                    history = self._roi_track_history(tracker, local_tid)
                    if len(history) >= 2:
                        roi_trails[global_tid] = history

            results.append({
                'roi_index': idx,
                'roi_bbox': (rx1, ry1, rx2, ry2),
                'ships': ships,
                'trails': roi_trails,
            })


        return results

    def _detect_in_crop(self, crop) -> List[Dict]:
        """在一小块图像（ROI 裁剪结果）上跑一次检测"""
        try:
            results = self.model(crop, conf=self.min_confidence,
                                 classes=[self.class_id], verbose=False)[0]
        except Exception as exc:
            print(f"[ROI] 区域内检测失败: {exc}")
            return []

        boxes: List[Dict] = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            area = int(x2 - x1) * int(y2 - y1)
            if area < self.min_ship_area or conf < self.min_confidence:
                continue
            boxes.append({
                'bbox': (int(x1), int(y1), int(x2), int(y2)),
                'confidence': conf,
            })
        return boxes

    def set_segmentation_model(self, model_path: Optional[str]) -> None:
        """
        切换分割模型权重（供 UI 选择权重文件后调用）

        :param model_path: 权重路径；None 表示恢复默认（自动搜索）
                          路径不存在或加载失败时打印警告并**保持原模型不变**
        """
        if model_path is not None:
            model_path = str(model_path)
            if not os.path.isfile(model_path):
                print(f"分割模型文件不存在，保留原模型: {model_path}")
                return

        # 构造对象只记录候选文件。必须加载并校验任务类型后才能替换在用模型。
        candidate = ShipSegmenter(mask_model=model_path)
        if not candidate.is_available:
            print(f"分割模型加载失败，保留原模型: {candidate.last_error}")
            return

        with self._lock:
            self.segmentation_model_path = model_path
            self.segmenter = candidate
            self._segmenter_init_failed = False
            self._segmenter_failed_at = 0.0
            self.clear_segmentation_cache()
        print(f"分割模型已切换为: {model_path or '默认(自动搜索)'}")

    def set_environment(self, temperature: float = 20.0,
                        humidity: float = 50.0,
                        pressure: float = 101325):
        """设置环境参数（供 UI 调用，位置参数传给了改正器）"""
        if self.height_corrector:
            self._apply_environment_parameters(temperature, humidity, pressure,
                                               use_keywords=False)

    # ------------------------------------------------------------------
    def _apply_environment_parameters(self, temperature: float = 20.0,
                                      humidity: float = 50.0,
                                      pressure: float = 101325,
                                      use_keywords: bool = True):
        """
        把环境参数交给误差改正器

        优先使用改正器提供的 ``set_environment_parameters(temperature, humidity,
        pressure)``（位置或关键字都能接受）；若改正器尚未提供该方法，
        则退而直接写环境改正器的三个属性，保证不抛 AttributeError。

        :param use_keywords: True 用关键字传参，False 用位置传参
        """
        corrector = self.height_corrector
        if corrector is None:
            return

        setter = getattr(corrector, 'set_environment_parameters', None)
        if callable(setter):
            try:
                if use_keywords:
                    setter(temperature=temperature, humidity=humidity,
                           pressure=pressure)
                else:
                    setter(temperature, humidity, pressure)
                return
            except Exception as e:
                print(f"设置环境参数失败: {e}")

        # 兼容旧版改正器：直接写环境改正器的属性
        env = getattr(corrector, 'environmental_corrector', None)
        if env is not None:
            try:
                env.temperature = float(temperature)
                env.humidity = float(humidity)
                env.pressure = float(pressure)
            except Exception as e:
                print(f"设置环境参数失败: {e}")

    def get_error_correction_details(self) -> Dict:
        """获取误差修正详情（用于UI显示）"""
        details = {}

        if not self.use_error_correction or self.height_corrector is None:
            return details

        sa = getattr(self.height_corrector, 'ship_attitude_corrector', None)
        if sa:
            details['ship_attitude'] = {
                'pitch_error': sa.pitch_error_model.magnitude if hasattr(sa, 'pitch_error_model') else 0.0,
                'roll_error': sa.roll_error_model.magnitude if hasattr(sa, 'roll_error_model') else 0.0,
                'yaw_error': sa.yaw_error_model.magnitude if hasattr(sa, 'yaw_error_model') else 0.0,
                'enabled': bool(getattr(self.height_corrector, 'enable_ship_attitude', True)),
            }
            # 远景参考帧状态：等待远景 → 界面提示；已有远景 → 提示"姿态改正进行中"
            try:
                details['attitude_reference'] = sa.reference_status()
            except Exception:
                pass

        env = getattr(self.height_corrector, 'environmental_corrector', None)
        if env:
            details['environmental'] = {
                'temperature': env.temperature if hasattr(env, 'temperature') else 20.0,
                'humidity': env.humidity if hasattr(env, 'humidity') else 50.0,
                'pressure': env.pressure if hasattr(env, 'pressure') else 101325,
                'refraction_correction': env.calculate_atmospheric_refraction() if hasattr(env, 'calculate_atmospheric_refraction') else 0.0,
                'temperature_effect': env.calculate_temperature_effect() if hasattr(env, 'calculate_temperature_effect') else 0.0,
                'humidity_effect': env.calculate_humidity_effect() if hasattr(env, 'calculate_humidity_effect') else 0.0,
                'enabled': True
            }

        sys_err = getattr(self.height_corrector, 'systematic_corrector', None)
        if sys_err:
            details['systematic'] = {
                'focal_error': sys_err.focal_error if hasattr(sys_err, 'focal_error') else 0.0,
                'center_error': sys_err.center_error if hasattr(sys_err, 'center_error') else 0.0,
                'angle_error': sys_err.angle_error if hasattr(sys_err, 'angle_error') else 0.0,
                'enabled': True
            }

        rand = getattr(self.height_corrector, 'random_corrector', None)
        if rand:
            details['random'] = {
                'smoothing_window': rand.window_size if hasattr(rand, 'window_size') else 1,
                'current_deviation': rand.current_deviation if hasattr(rand, 'current_deviation') else 0.0,
                'enabled': True
            }

        details['overall_enabled'] = self.use_error_correction
        details['correction_types'] = list(details.keys())
        return details


# ============================================================================
# 便捷函数
# ============================================================================

def detect_ships_simple(img: np.ndarray,
                        model_path: str,
                        class_id: int = 0,
                        distance: float = None,
                        use_error_correction: bool = True) -> Tuple[np.ndarray, List[ShipDetectionResult]]:
    """
    简化的船舶检测函数

    :param img: 输入图像
    :param model_path: 模型路径
    :param class_id: 船舶类别ID
    :param distance: 激光测距距离（None时使用固定值）
    :param use_error_correction: 是否使用误差改正
    :return: (绘制后的图像, 检测结果列表)
    """
    detector = ShipDetector(
        model_path=model_path,
        class_id=class_id,
        use_error_correction=use_error_correction
    )

    img_draw, ships_info, params = detector.detect_ships(img, distance_m=distance)
    return img_draw, ships_info


if __name__ == "__main__":
    print("船舶检测模块测试")
    print(f"当前激光测距配置: {DEFAULT_LASER_DISTANCE}米")
    print(f"激光测距数据源: {LASER_DISTANCE_SOURCE}")
