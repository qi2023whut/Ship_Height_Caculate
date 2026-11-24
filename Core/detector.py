# core/detector.py
"""
船舶检测与高度测量模块
功能：
1. YOLO11船舶检测
2. 基于单目视觉和激光测距的高度计算
3. 误差改正
4. 光流法边缘检测
5. 图像增强预处理

重要说明：
- 激光测距接口已预留，目前使用固定值1KM
- 所有相机参数从图像OCR提取
- 误差改正模块可根据需要启用或禁用
"""
import cv2
import math
import numpy as np
from ultralytics import YOLO
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass

from .params_parser import parse_camera_params
from .error_correction import HeightErrorCorrector, correct_height_measurement
from .optical_flow import ShipEdgeExtractor, refine_ship_edges_optical_flow
from .image_enhancement import ImageEnhancer, EnhancementMethod, enhance_image
from .app_paths import get_debug_log_path


# ============================================================================
# 激光测距配置（重要：后续修改位置）
# ============================================================================

# 以下为激光测距的配置参数
# 注意：默认值为0，表示未设置，需要手动输入或从硬件获取

# 固定激光距离（单位：米）
# 0表示未设置，用户必须在手动参数中输入或从硬件获取
DEFAULT_LASER_DISTANCE = 0.0

# 激光测距数据来源配置
# 'manual': 手动输入（默认）
# 'hardware': 从硬件获取
LASER_DISTANCE_SOURCE = 'manual'

# 激光测距误差参数
# 这些参数用于激光测距误差改正
LASER_ERROR_MODEL = {
    'systematic_error': 0.01,     # 系统误差（1%）
    'random_error': 0.005,         # 随机误差（0.5%）
    'range_dependent': True,       # 是否考虑距离相关性
}

# ============================================================================
# 数据类定义
# ============================================================================

@dataclass
class ShipDetectionResult:
    """船舶检测结果数据类"""
    bbox: Tuple[int, int, int, int]  # 检测框 (x1, y1, x2, y2)
    confidence: float                 # 置信度
    height: float                    # 改正后水上高度（米）
    y_water: int                      # 水面线y坐标
    y_top: int                        # 船顶y坐标
    used_distance: float             # 使用的距离（米）
    raw_height: float = 0.0          # 原始水上高度（米，改正前）
    edge_info: Optional[Dict] = None  # 边缘信息
    error_analysis: Optional[Dict] = None  # 误差分析
    class_name: str = "ship"          # 类别名称
    waterline_roi: Optional[Tuple[int, int, int, int]] = None # 水线搜索区域 (x1, y1, x2, y2)
    track_id: int = -1                # 目标追踪ID，用于时序滤波


class ShipDetector:
    """船舶检测器（改进版）"""

    def __init__(self,
                 model_path: str = None,
                 class_id: int = 0,
                 min_confidence: float = 0.3,
                 min_ship_area: int = 100,
                 use_error_correction: bool = True,
                 use_optical_flow: bool = False,
                 use_image_enhancement: bool = False,
                 use_super_resolution: bool = False,
                 load_progress_callback=None):
        """
        初始化船舶检测器

        :param model_path: YOLO模型路径
        :param class_id: 船舶类别ID（根据数据集调整）
        :param min_confidence: 最小置信度阈值（0-1）
        :param min_ship_area: 最小船舶面积（像素）
        :param use_error_correction: 是否使用误差改正
        :param use_optical_flow: 是否使用光流法边缘检测
        :param use_image_enhancement: 是否使用图像增强
        :param use_super_resolution: 是否使用超分辨率重建
        """
        # 加载YOLO模型
        if model_path is None:
            raise ValueError("必须指定模型路径")
        
        if load_progress_callback:
            load_progress_callback(30, "正在加载 YOLO11 模型并检测 GPU 环境...")
        self.model = YOLO(model_path)

        # 检测参数
        self.min_confidence = min_confidence
        self.min_ship_area = min_ship_area
        self.class_id = class_id

        # 激光测距参数
        self.laser_distance = DEFAULT_LASER_DISTANCE  # 使用配置的固定值
        self.laser_distance_source = LASER_DISTANCE_SOURCE  # 数据源配置

        # 添加 fixed_laser_distance 属性（UI兼容）
        self.fixed_laser_distance = DEFAULT_LASER_DISTANCE  # ========== UI使用的固定距离属性 ==========

        # 功能开关
        self.use_error_correction = use_error_correction
        self.use_optical_flow = use_optical_flow
        self.use_image_enhancement = use_image_enhancement
        self.use_super_resolution = use_super_resolution

        # 新增：记录具体的增强和超分选项
        self.sr_methods = []      # e.g., ['bicubic']
        self.sr_scale = 2.0
        self.enhancement_methods = [] # e.g., ['dehaze', 'sharpen']
        self.optical_methods = []     # e.g., ['lk', 'fb']

        # 子模块初始化
        self.height_corrector = HeightErrorCorrector() if use_error_correction else None
        self.edge_extractor = ShipEdgeExtractor(use_optical_flow=use_optical_flow)
        self.edge_extractor.set_shared_model(self.model)  # 共享YOLO模型以避免重复加载
        self.image_enhancer = ImageEnhancer()

        # 前一帧（用于光流法）
        self.prev_img = None
        self.prev_gray = None

        # 目标跟踪（本地简易版，比内置 track 更稳定且无依赖限制）
        self._last_bboxes = [] # 存储上一帧的 (ship_id, x1, y1, x2, y2)
        self._next_ship_id = 1

        # 统计信息
        self.detection_count = 0
        self.total_height = 0.0

        # 保存默认模型路径
        self.default_model_path = model_path

        # 强制预初始化并暖机 OCR 模型（在启动时加载，尽管会让打开软件变慢几秒，但保证主界面出来后 100% 极速响应）
        # 强制预初始化并暖机 OCR 模型
        if load_progress_callback:
            load_progress_callback(70, "正在加载极速 OCR 引擎并预热...")
        try:
            from .image_param_recognizer import ImageParamRecognizer, get_ocr_model_dirs
            # 获取模型根目录
            m_root, _, _ = get_ocr_model_dirs()
            self._param_recognizer = ImageParamRecognizer(backend="rapid", model_root=m_root)
            
            # 使用真实尺寸进行“深度热身”
            # 创建 1280x1024 的模拟图（对应你的主流图片比例）
            dummy = np.zeros((1024, 1280, 3), dtype=np.uint8)
            # 填充简单的噪点模拟纹理，触发完整的预处理逻辑
            cv2.putText(dummy, "WARMUP TEST", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
            
            self._param_recognizer.recognize_from_image(dummy)
            print("OCR 深度热身完成！")
            if load_progress_callback:
                load_progress_callback(100, "系统就绪")
        except Exception as e:
            print(f"OCR初始化遇到问题: {e}")

    def _debug_log(self, message: str):
        try:
            with open(get_debug_log_path(), 'a', encoding='utf-8') as f:
                f.write(message)
        except Exception:
            pass

    def update_params(self, new_params: Dict):
        """
        更新计算引擎的全局参数，并强制重算内参
        :param new_params: 包含焦距、角度等的新参数字典
        """
        if not hasattr(self, 'params'):
            self.params = {}
        
        # 合并参数
        for k, v in new_params.items():
            if v is not None:
                self.params[k] = v
        
        # 强制同步核心属性
        if 'laser_distance' in self.params:
            self.set_laser_distance(self.params['laser_distance'])
            
        # 核心逻辑：根据现有信息重算内参 (关键修复：只需有其中之一即可重算)
        p = self.params
        W_img = float(p.get('W_img')) if p.get('W_img') is not None else 1280.0
        H_img = float(p.get('H_img')) if p.get('H_img') is not None else 1024.0
        
        c_x = float(p.get('c_x')) if p.get('c_x') is not None else W_img / 2.0
        c_y = float(p.get('c_y')) if p.get('c_y') is not None else H_img / 2.0
        
        # 确保基础回写，防止误差改正模块索引报错 (KeyError)
        p['W_img'], p['H_img'] = W_img, H_img
        p['c_x'], p['c_y'] = c_x, c_y
        
        # 优先级1：如果用户手动提供了视场角 FOV，它最直接地决定了像素焦距
        if p.get('fov_w_deg') is not None and str(p.get('fov_w_deg')).strip():
            try:
                self._debug_log(f"Evaluating FOV: {p['fov_w_deg']}\n")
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
            
        # 优先级2：如果只有焦距 f_mm 
        elif p.get('f_mm') is not None and str(p.get('f_mm')).strip():
            try:
                f_mm = float(p.get('f_mm'))
                W_sensor = p.get('W_sensor')
                
                # 如果没提供传感器宽度，尝试从旧的 FOV 推导，或者给个 1/1.8英寸靶面的默认值 (约7.18mm宽)
                if W_sensor is None:
                    old_fov = p.get('fov_deg')
                    if old_fov:
                        W_sensor = 2 * f_mm * math.tan(math.radians(float(old_fov)) / 2)
                    else:
                        W_sensor = 7.18 
                        
                s = W_sensor / W_img
                f_y = f_mm / s
                p['f_y'] = f_y
                p['f_x'] = f_y
                p['valid'] = True
                p['W_sensor'] = W_sensor
                
                # Update FOV to match fallback calculation so UI displays the correctly deduced value
                computed_fov = math.degrees(2 * math.atan(W_sensor / (2 * f_mm)))
                p['fov_deg'] = computed_fov
                p['fov_w_deg'] = computed_fov
                
                print(f"[引擎] 基于物理焦距 ({f_mm}mm) 重算像素焦距: {f_y:.2f}, 反推 FOV: {computed_fov:.2f}°")
            except Exception as e: 
                print(f"焦距解析失败: {e}")
            
        # 更新内参矩阵 K
        if p.get('f_y'):
            p['K'] = np.array([[p.get('f_x', p['f_y']), 0, c_x],
                              [0, p['f_y'], c_y],
                              [0, 0, 1]])

    def calculate_ship_height(self, ship: ShipDetectionResult, params: Dict = None):
        """
        根据给定的参数重新计算单艘船舶的高度 (不改动检测框)
        :param ship: 船舶检测结果对象
        :param params: 可选的新参数字典，若为None则使用引擎内部当前参数
        """
        if params:
            self.update_params(params)
        
        p = getattr(self, 'params', {})
        if not p.get('valid') or not p.get('f_y'):
            return
            
        try:
            # 基础测高公式
            final_dist = p.get('used_distance')
            if final_dist is None: final_dist = p.get('laser_distance', 1000.0)
            if final_dist is None: final_dist = 1000.0
            
            f_y = float(p['f_y'])
            
            c_y = p.get('c_y')
            if c_y is None:
                h_img = p.get('H_img')
                c_y = float(h_img) / 2.0 if h_img is not None else 512.0
            else:
                c_y = float(c_y)
                
            tilt_deg = p.get('tilt_deg')
            tilt_deg = float(tilt_deg) if tilt_deg is not None else 0.0
            tilt_rad = math.radians(tilt_deg)
            
            # 像素差值转弧度
            d_theta_water = math.atan((ship.y_water - c_y) / f_y)
            d_theta_top = math.atan((ship.y_top - c_y) / f_y)
            
            self._debug_log(
                f"calc height: f_y={f_y}, c_y={c_y}, tilt_deg={tilt_deg}, final_dist={final_dist}\n"
            )
            self._debug_log(
                f"calc height inputs: ship.y_water={ship.y_water}, ship.y_top={ship.y_top}\n"
            )
            
            # 三角测高
            h_water = final_dist * math.tan(tilt_rad + d_theta_water)
            h_top = final_dist * math.tan(tilt_rad + d_theta_top)
            
            # 计算原始高度
            ship.raw_height = abs(h_top - h_water)
            ship.used_distance = final_dist
            
            # 应用误差改正 (如果启用)
            if self.use_error_correction and self.height_corrector:
                bbox_tuple = (int(ship.bbox[0]), int(ship.bbox[1]), int(ship.bbox[2]), int(ship.bbox[3]))
                correction = self.height_corrector.correct_height(float(ship.raw_height), p, bbox_tuple)
                ship.height = correction['height']
                ship.error_analysis = correction['error_analysis']
            else:
                ship.height = ship.raw_height
                
            ship.height = round(ship.height, 2)
            ship.raw_height = round(ship.raw_height, 2)
            self._debug_log(
                f"SUCCESSfully generated new height! raw={ship.raw_height}, corrected={ship.height}\n"
            )
            
        except Exception as e:
            self._debug_log(f"EXCEPTION in calc_height: {e}\n")
            print(f"重新计算高度失败: {e}")

    def load_model(self, model_path: str):
        """
        加载新的YOLO模型

        :param model_path: 新的模型路径
        """
        if model_path:
            self.model = YOLO(model_path)
        else:
            # 恢复默认模型
            self.model = YOLO(self.default_model_path)

    def get_laser_distance(self, img: np.ndarray, params: Dict) -> float:
        """
        获取激光测距数据

        重要说明：
        - 当前实现：返回固定值（DEFAULT_LASER_DISTANCE）
        - 后续实现：根据LASER_DISTANCE_SOURCE从不同来源获取数据
        - OCR数据：从params['laser_distance']获取（如果存在）
        - 串口数据：从激光测距仪串口读取
        - 网络数据：通过网络接口获取

        :param img: 输入图像
        :param params: 相机参数字典
        :return: 激光测距距离（米）
        """
        # ========== 激光测距数据获取逻辑 ==========

        # 方案1：从OCR提取（预留接口）
        if self.laser_distance_source == 'ocr':
            ocr_distance = params.get('laser_distance')
            if ocr_distance is not None:
                print(f"从OCR获取激光距离: {ocr_distance}m")
                return ocr_distance
            else:
                print("OCR未检测到激光距离，使用固定值")
                return DEFAULT_LASER_DISTANCE

        # 方案2：从固定值获取（当前模式）
        elif self.laser_distance_source == 'fixed':
            # ========== 当前使用固定值1KM ==========
            # TODO: 后续改为真实测距数据
            return DEFAULT_LASER_DISTANCE

        # 方案3：从串口获取（预留接口）
        elif self.laser_distance_source == 'serial':
            # TODO: 实现串口通信逻辑
            print("串口测距接口暂未实现，使用固定值")
            return DEFAULT_LASER_DISTANCE

        # 方案4：从网络接口获取（预留接口）
        elif self.laser_distance_source == 'network':
            # TODO: 实现网络接口逻辑
            print("网络测距接口暂未实现，使用固定值")
            return DEFAULT_LASER_DISTANCE

        # 默认返回固定值
        return DEFAULT_LASER_DISTANCE

    def set_laser_distance(self, distance: float):
        """
        设置激光测距距离（动态设置）

        :param distance: 激光测距距离（米）
        """
        self.laser_distance = distance
        self.fixed_laser_distance = distance  # 同步更新固定距离属性
        print(f"激光测距距离已设置为: {distance}米")

    def set_laser_distance_source(self, source: str):
        """
        设置激光测距数据源

        :param source: 数据源类型 ('fixed', 'ocr', 'serial', 'network')
        """
        if source in ['fixed', 'ocr', 'serial', 'network']:
            self.laser_distance_source = source
            print(f"激光测距数据源已设置为: {source}")
        else:
            raise ValueError(f"无效的数据源类型: {source}")

    #3 24 13 11 修改图像增强功能
    """def preprocess_image(self, img: np.ndarray) -> np.ndarray:
        
        # 图像预处理
        # 
        # :param img: 输入图像
        # :return: 预处理后的图像
        
        processed = img.copy()

        # 图像增强（预留接口）
        if self.use_image_enhancement:
            # ========== 图像增强代码位置 ==========
            try:
                # 当前实现：为检测优化的CLAHE增强
                methods = [EnhancementMethod.CLAHE, EnhancementMethod.SHARPEN]
                parameters = {
                    'sharpen_method': 'unsharp_mask',
                    'sharpen_sigma': 0.5,
                    'sharpen_amount': 0.5
                }
                result = self.image_enhancer.enhance(processed, methods, parameters)
                if result and result.enhanced_img is not None:
                    processed = result.enhanced_img
            except Exception as e:
                print(f"图像增强失败: {e}")
                # 增强失败时使用原始图像
            # ========== 图像增强代码结束 ==========

        # 超分辨率重建（预留接口）
        if self.use_super_resolution:
            # ========== 超分辨率重建代码位置 ==========
            try:
                # 当前实现：使用双三次插值进行2倍超分
                from .super_resolution import SuperResolutionEnhancer
                sr_enhancer = SuperResolutionEnhancer(method='bicubic')
                result = sr_enhancer.enhance(processed, scale=2)
                if result and result.sr_image is not None:
                    processed = result.sr_image
            except Exception as e:
                print(f"超分辨率重建失败: {e}")
            # ========== 超分辨率重建代码结束 ==========

        # 确保返回有效的图像
        if processed is None or not isinstance(processed, np.ndarray) or processed.size == 0:
            return img.copy()
        return processed"""

    #3 24 13 12新添加
    def preprocess_image(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        图像预处理 (双通道：AI检测通道 + 视觉显示通道)

        :param img: 输入图像
        :return: (原始图像, AI检测图像, 视觉显示图像, 尺寸信息字典)
        """
        original = img.copy()
        processed_detect = img.copy()
        processed_display = img.copy()

        # 记录原始图像尺寸
        h_orig, w_orig = original.shape[:2]

        # 尺寸信息字典
        size_info = {
            'original_size': (h_orig, w_orig),
            'processed_size': None,
            'scale_x': 1.0,
            'scale_y': 1.0
        }

        # 1. 图像增强 (双路径)
        if self.use_image_enhancement:
            try:
                from .image_enhancement import EnhancementMethod
                methods = []
                if hasattr(self, 'enhancement_methods') and self.enhancement_methods:
                    for m in self.enhancement_methods:
                        if m == 'dehaze': methods.append(EnhancementMethod.DEHAZE)
                        elif m == 'denoise': methods.append(EnhancementMethod.DENOISE_BILATERAL)
                        elif m == 'sharpen': methods.append(EnhancementMethod.SHARPEN)
                        elif m == 'clahe': methods.append(EnhancementMethod.CLAHE)
                
                if methods:
                    # AI 专用参数 (保持极其保守，确保核心测量精度不跳变)
                    # 🔴 优化：如果启用了超分，降低增强的复杂度以减少总延迟
                    is_sr = getattr(self, 'use_super_resolution', False)
                    
                    detect_params = {
                        'sharpen_method': 'unsharp_mask',
                        'sharpen_sigma': 0.3,
                        'sharpen_amount': 0.1 if is_sr else 0.2, # SR 自带锐化感，这里降低点
                        'dehaze_omega': 0.2 if is_sr else 0.3,   # 减少去雾深度，加快速度
                        'bilateral_d': 3,
                        'bilateral_sigma_color': 10.0,
                        'bilateral_sigma_space': 10.0,
                        'clahe_clip_limit': 1.1
                    }
                    
                    # 视觉专用参数 (进一步追求纯净度：抹平背景噪声，保留船只主体)
                    display_params = {
                        'sharpen_method': 'unsharp_mask',
                        'sharpen_sigma': 1.0,
                        'sharpen_amount': 0.8 if is_sr else 1.2, # 配合 SR 降低锐化
                        'dehaze_omega': 0.5 if is_sr else 0.7,   # 适当减弱，换取速度
                        'bilateral_d': 7 if is_sr else 13,       # 减小直径加速
                        'bilateral_sigma_color': 100.0,
                        'bilateral_sigma_space': 100.0,
                        'clahe_clip_limit': 1.5,
                        'clahe_grid_size': 16
                    }
                    
                    res_detect = self.image_enhancer.enhance(processed_detect, methods, detect_params)
                    if res_detect and res_detect.enhanced_img is not None:
                        processed_detect = res_detect.enhanced_img
                        
                    res_display = self.image_enhancer.enhance(processed_display, methods, display_params)
                    if res_display and res_display.enhanced_img is not None:
                        processed_display = res_display.enhanced_img

            except Exception as e:
                print(f"图像增强失败: {e}")

        # 2. 超分辨率重建 (双路径应用，保持尺寸同步)
        if self.use_super_resolution:
            try:
                from .super_resolution import SuperResolutionEnhancer
                sr_method = 'bicubic'
                if hasattr(self, 'sr_methods') and self.sr_methods:
                    if 'lanczos' in self.sr_methods: sr_method = 'lanczos'
                    elif 'inter_area' in self.sr_methods: sr_method = 'inter_area'
                    elif 'bicubic' in self.sr_methods: sr_method = 'bicubic'
                
                sr_enhancer = SuperResolutionEnhancer(method=sr_method)
                scale = getattr(self, 'sr_scale', 2.0)
                
                # 应用到检测图像
                res_det = sr_enhancer.enhance(processed_detect, scale=scale)
                if res_det and res_det.sr_image is not None:
                    processed_detect = res_det.sr_image
                    
                # 应用到显示图像
                res_disp = sr_enhancer.enhance(processed_display, scale=scale)
                if res_disp and res_disp.sr_image is not None:
                    processed_display = res_disp.sr_image
                    
                    # 显示专用：超分后增加锐化，视觉冲击更强
                    from .image_enhancement import EnhancementMethod
                    processed_display = self.image_enhancer.enhance(
                        processed_display, 
                        methods=[EnhancementMethod.SHARPEN],
                        parameters={'sharpen_amount': 0.8, 'sharpen_sigma': 0.5}
                    ).enhanced_img
            except Exception as e:
                print(f"超分辨率重建失败: {e}")

        # 确保返回有效的图像
        if processed_detect is None or not isinstance(processed_detect, np.ndarray) or processed_detect.size == 0:
            processed_detect = original
        if processed_display is None or not isinstance(processed_display, np.ndarray) or processed_display.size == 0:
            processed_display = original

        # 记录处理后图像尺寸 (以 detect 通道为准)
        h_proc, w_proc = processed_detect.shape[:2]
        size_info['processed_size'] = (h_proc, w_proc)

        # 计算缩放比例
        size_info['scale_x'] = w_proc / w_orig if w_orig > 0 else 1.0
        size_info['scale_y'] = h_proc / h_orig if h_orig > 0 else 1.0

        return original, processed_detect, processed_display, size_info

    #3 24 13 15 注释掉原detect_ships
    # def detect_ships(self,
    #                 img: np.ndarray,
    #                 distance_m: Optional[float] = None,
    #                 environment: Optional[Dict] = None,
    #                 manual_params: Optional[Dict] = None) -> Tuple[np.ndarray, List[ShipDetectionResult], Dict]:
    #     """
    #     检测船舶并计算高度
    #
    #     :param img: OpenCV图像（BGR）
    #     :param distance_m: 手动指定的激光测距距离（可选，优先级最高）
    #     :param environment: 环境参数字典（用于误差改正）
    #     :param manual_params: 手动设置的相机参数（可选）
    #     :return: (绘制后的图像, 检测结果列表, 相机参数)
    #     """
    #     # 重要：先解析相机参数（使用原始图像）
    #     # 注意：OCR已移除，参数通过手动输入或硬件获取
    #
    #     # 1. 解析相机参数（使用默认参数）
    #     params = parse_camera_params(img, correct_errors=True, verbose=True)
    #
    #     # 如果有手动设置的参数，合并/覆盖OCR识别结果
    #     if manual_params:
    #         print(f"应用手动设置的参数:")
    #
    #         for key, value in manual_params.items():
    #             if value is not None:
    #                 old_val = params.get(key)
    #                 params[key] = value
    #                 print(f"  {key}: {old_val} -> {value}")
    #         # 手动参数视为有效
    #         params["valid"] = True
    #         params["from_fallback"] = False
    #         params["params_identified"] = True
    #
    #         # 重新计算内参矩阵（如果同时设置了焦距和视场角）
    #         if params.get('f_mm') and params.get('fov_w_deg'):
    #             try:
    #                 f_mm = params["f_mm"]
    #                 fov_w_deg = params.get('fov_w_deg')
    #                 fov_w_rad = math.radians(fov_w_deg)
    #                 W_sensor = 2 * f_mm * math.tan(fov_w_rad / 2)
    #                 params["W_sensor"] = W_sensor
    #                 s = W_sensor / params["W_img"] if params["W_img"] > 0 else 0.001
    #                 f_x = f_mm / s
    #                 f_y = f_x
    #                 params["f_x"] = f_x
    #                 params["f_y"] = f_y
    #                 params["K"] = np.array([[f_x, 0, params["c_x"]],
    #                                        [0, f_y, params["c_y"]],
    #                                        [0, 0, 1]])
    #                 print(f"  内参矩阵已重新计算 (f_y={f_y:.2f})")
    #             except Exception as e:
    #                 print(f"手动参数内参计算失败: {e}")
    #
    #     # 打印解析结果
    #     identified = params.get('identified_params', {})
    #     if identified:
    #         print(f"参数解析结果（已识别）:")
    #         for key, value in identified.items():
    #             derived = "(推导)" if key == "f_mm_derived" else ""
    #             print(f"  {key}: {value} {derived}")
    #     else:
    #         print(f"参数解析结果: 未能识别到任何参数")
    #
    #     # 检查参数是否有效
    #     if not params.get('valid', False):
    #         print(f"警告: 相机参数无效，将无法计算高度")
    #
    #     # 2. 图像预处理（包括增强和超分辨率）
    #     processed_img = self.preprocess_image(img)
    #
    #     # 3. 确定使用的激光测距距离
    #     # 优先级：手动指定 > 手动参数 > OCR提取 > 固定值
    #     if distance_m is not None:
    #         # 手动指定（优先级最高）
    #         final_distance = distance_m
    #         print(f"使用手动指定的距离: {final_distance}米")
    #     elif manual_params and manual_params.get('laser_distance') is not None:
    #         # 从手动参数获取
    #         final_distance = manual_params['laser_distance']
    #         print(f"从手动参数获取距离: {final_distance}米")
    #     elif params.get("laser_distance") is not None:
    #         # 从OCR提取
    #         final_distance = params["laser_distance"]
    #         print(f"从OCR获取的距离: {final_distance}米")
    #     elif manual_params and manual_params.get('fixed_laser_distance') is not None:
    #         # 使用手动设置的固定距离
    #         final_distance = manual_params['fixed_laser_distance']
    #         print(f"使用手动设置的固定距离: {final_distance}米")
    #     else:
    #         # 使用固定值
    #         final_distance = self.get_laser_distance(img, params)
    #         print(f"使用固定距离: {final_distance}米")
    #
    #     # 记录到参数中
    #     params["used_distance"] = final_distance
    #
    #     # 4. 设置环境参数（如果提供）
    #     if environment and self.height_corrector:
    #         self.height_corrector.set_environment_parameters(
    #             temperature=environment.get('temperature', 20.0),
    #             humidity=environment.get('humidity', 50.0),
    #             pressure=environment.get('pressure', 101325)
    #         )
    #
    #     # 5. YOLO检测
    #     # 确保图像有效
    #     if processed_img is None or not isinstance(processed_img, np.ndarray) or processed_img.size == 0:
    #         print("警告：预处理后的图像无效，使用原始图像")
    #         processed_img = img
    #     #3 24 11 57新添加
    #     # 计算缩放比例（用于将检测框坐标映射回原始图像）
    #     # 如果尺寸相同，比例为1.0
    #     h_proc, w_proc = processed_img.shape[:2]
    #     h_orig, w_orig = img.shape[:2]
    #     scale_x = w_proc / w_orig if w_orig > 0 else 1.0
    #     scale_y = h_proc / h_orig if h_orig > 0 else 1.0
    #
    #     try:
    #         results = self.model(processed_img, conf=self.min_confidence, classes=[self.class_id])[0]
    #     except Exception as e:
    #         print(f"YOLO检测失败: {e}")
    #         # 如果检测失败，使用原始图像重试
    #         try:
    #             results = self.model(img, conf=self.min_confidence, classes=[self.class_id])[0]
    #         except Exception as e2:
    #             print(f"重试YOLO检测也失败: {e2}")
    #             # 返回空结果
    #             return img.copy(), [], params
    #     ships_info = []
    #
    #     if len(results.boxes) > 0:
    #         for box in results.boxes:
    #             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
    #             conf = box.conf[0].cpu().numpy()
    #
    #             #3 24 12 06 更改
    #             # 将坐标映射回原始图像尺寸 (img)
    #             # 注意：先转浮点数计算，最后再取整
    #             x1_orig = x1 / scale_x
    #             y1_orig = y1 / scale_y
    #             x2_orig = x2 / scale_x
    #             y2_orig = y2 / scale_y
    #
    #             # 转换为整数用于后续计算
    #             x1, y1, x2, y2 = int(x1_orig), int(y1_orig), int(x2_orig), int(y2_orig)
    #
    #             area = (x2 - x1) * (y2 - y1)
    #
    #             # 过滤小目标和低置信度
    #             if area < self.min_ship_area or conf < self.min_confidence:
    #                 continue
    #
    #             # 6. 边缘精化（如果启用光流法）
    #             edge_info = None
    #             if self.use_optical_flow and self.prev_img is not None:
    #                 try:
    #                     edge_info = self.edge_extractor.extract_refined_edges(
    #                         processed_img, (x1, y1, x2, y2), self.prev_img
    #                     )
    #
    #                     # 使用精化的边缘
    #                     if edge_info['top_edge'][1] > 0.5:  # 置信度足够高
    #                         y1 = edge_info['top_edge'][0]
    #                     if edge_info['water_edge'][1] > 0.5:
    #                         y2 = edge_info['water_edge'][0]
    #                 except Exception as e:
    #                     print(f"边缘精化失败: {e}")
    #
    #             # 7. 计算高度（原始）
    #             # 先初始化默认值
    #             raw_height = 0.0
    #             corrected_height = 0.0
    #             error_analysis = {
    #                 'error': '相机参数未识别，无法计算高度',
    #                 'params_identified': params.get('params_identified', False)
    #             }
    #             ship_y_water = int(y2)
    #             ship_y_top = int(y1)
    #
    #             # 确保bbox是Python原生类型
    #             bbox_tuple = (int(x1), int(y1), int(x2), int(y2))
    #
    #             # 检查参数是否有效
    #             if params.get("valid", False):
    #                 # 参数有效，正常计算高度
    #                 c_y = params["c_y"]
    #                 f_y = params["f_y"]
    #                 tilt_deg = params.get("tilt_deg", 0.0)
    #                 tilt_rad = math.radians(tilt_deg) if tilt_deg is not None else 0.0
    #
    #                 delta_theta_water = math.atan((ship_y_water - c_y) / f_y)
    #                 delta_theta_top = math.atan((ship_y_top - c_y) / f_y)
    #
    #                 h_water = final_distance * math.tan(tilt_rad + delta_theta_water)
    #                 h_top = final_distance * math.tan(tilt_rad + delta_theta_top)
    #                 raw_height = abs(h_top - h_water)
    #
    #                 # 8. 误差改正
    #                 corrected_height = raw_height
    #                 error_analysis = None
    #
    #                 if self.use_error_correction and self.height_corrector:
    #                     try:
    #                         correction_result = self.height_corrector.correct_height(
    #                             float(raw_height), params, bbox_tuple
    #                         )
    #                         corrected_height = correction_result['height']
    #                         error_analysis = correction_result['error_analysis']
    #                     except Exception as e:
    #                         print(f"误差改正失败: {e}")
    #
    #             # 9. 创建检测结果
    #             result = ShipDetectionResult(
    #                 bbox=(x1, y1, x2, y2),
    #                 confidence=round(float(conf), 3),
    #                 height=round(corrected_height, 2),
    #                 y_water=ship_y_water,
    #                 y_top=ship_y_top,
    #                 used_distance=final_distance,
    #                 raw_height=round(raw_height, 2) if raw_height > 0 else 0.0,
    #                 edge_info=edge_info,
    #                 error_analysis=error_analysis
    #             )
    #
    #             ships_info.append(result)
    #
    #             # 更新统计信息
    #             self.detection_count += 1
    #             self.total_height += corrected_height
    #
    #     # 10. 更新前一帧
    #     self.prev_img = img.copy()
    #     self.prev_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #
    #     # 11. 绘制结果
    #     img_draw = self._draw_results(img.copy(), ships_info, params)
    #
    #     return img_draw, ships_info, params

    #3 24 13 16 新增detect_ships
    def detect_ships(self,
                     img: np.ndarray,
                     distance_m: Optional[float] = None,
                     environment: Optional[Dict] = None,
                     manual_params: Optional[Dict] = None) -> Tuple[np.ndarray, List[ShipDetectionResult], Dict]:
        """
        检测船舶并计算高度

        :param img: OpenCV图像（BGR）
        :param distance_m: 手动指定的激光测距距离（可选，优先级最高）
        :param environment: 环境参数字典（用于误差改正）
        :param manual_params: 手动设置的相机参数（可选）
        :return: (绘制后的图像, 检测结果列表, 相机参数)
        """
        # 重要：先解析相机参数（使用原始图像）
        # 注意：OCR已移除，参数通过手动输入或硬件获取

        # OSD 参数识别 (当开启了自动读取时调用)
        ocr_params = {}
        auto_extract = manual_params and manual_params.get('auto_extract', False)
        if auto_extract:
            print("================ 正在通过 OCR 自动抽取参数 ================")
            try:
                # 延迟初始化保持OCR对象供复用，避免每次加载模型极慢的问题
                if not hasattr(self, '_param_recognizer'):
                    from .image_param_recognizer import ImageParamRecognizer, get_ocr_model_dirs
                    m_root, _, _ = get_ocr_model_dirs()
                    self._param_recognizer = ImageParamRecognizer(backend="rapid", model_root=m_root)
                
                ocr_result = self._param_recognizer.recognize_from_image(img)
                if ocr_result.success:
                    ocr_params = ocr_result.params
                    print("OCR抽取成功:", list(ocr_result.identified_keys))
                else:
                    print("OCR未检测到有效参数:", ocr_result.message)
                
                # 打印供调试时间戳用
                if 'timestamp' not in ocr_params:
                    print("调试：未能提取到时间戳，原始OCR文本为:")
                    print(ocr_result.merged_text)
                    
            except Exception as e:
                print(f"OCR模块调用失败: {e}")

        # 1. 解析相机参数（使用默认参数和OCR参数初始化）
        params = parse_camera_params(
            img, correct_errors=True, verbose=True,
            focal_mm=ocr_params.get('f_mm'),
            fov_deg=ocr_params.get('fov_deg'),
            pan_deg=ocr_params.get('pan_deg'),
            tilt_deg=ocr_params.get('tilt_deg'),
            laser_distance=ocr_params.get('laser_distance'),
            timestamp=ocr_params.get('timestamp')
        )

        # 将 OCR 额外识别字段（时间戳、放大倍数）合并到最终 params
        for extra_key in ('timestamp', 'zoom_ratio', 'zoom_current', 'zoom_max'):
            if ocr_params.get(extra_key) is not None:
                params[extra_key] = ocr_params[extra_key]

        # 如果有手动设置的参数，合并/覆盖OCR识别结果
        if manual_params:
            print(f"应用手动设置的参数:")
            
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
                        
            # 手动参数视为有效 (仅当真的提供了核心参数时)
            if has_core_params:
                params["valid"] = True
                params["from_fallback"] = False
                params["params_identified"] = True

            # 重新计算内参矩阵（如果同时设置了焦距和视场角）
            if params.get('f_mm') and params.get('fov_w_deg'):
                try:
                    f_mm = params["f_mm"]
                    fov_w_deg = params.get('fov_w_deg')
                    fov_w_rad = math.radians(fov_w_deg)
                    W_sensor = 2 * f_mm * math.tan(fov_w_rad / 2)
                    params["W_sensor"] = W_sensor
                    s = W_sensor / params["W_img"] if params["W_img"] > 0 else 0.001
                    f_x = f_mm / s
                    f_y = f_x
                    params["f_x"] = f_x
                    params["f_y"] = f_y
                    params["K"] = np.array([[f_x, 0, params["c_x"]],
                                            [0, f_y, params["c_y"]],
                                            [0, 0, 1]])
                    print(f"  内参矩阵已重新计算 (f_y={f_y:.2f})")
                except Exception as e:
                    print(f"手动参数内参计算失败: {e}")

        # 打印解析结果
        identified = params.get('identified_params', {})
        if identified:
            print(f"参数解析结果（已识别）:")
            for key, value in identified.items():
                derived = "(推导)" if key == "f_mm_derived" else ""
                print(f"  {key}: {value} {derived}")
        else:
            print(f"参数解析结果: 未能识别到任何参数")

        # 检查参数是否有效
        if not params.get('valid', False):
            print(f"警告: 相机参数无效，将无法计算高度")

        # 2. 图像预处理（双通道：AI检测 + 视觉显示）
        original_img, detect_img, display_img, size_info = self.preprocess_image(img)

        # 将尺寸信息添加到参数字典中
        params['size_info'] = size_info

        # 3. 确定使用的激光测距距离
        # 优先级：手动指定 > 手动参数 > OCR提取 > 固定值
        if distance_m is not None:
            # 手动指定（优先级最高）
            final_distance = distance_m
            print(f"使用手动指定的距离: {final_distance}米")
        elif manual_params and manual_params.get('laser_distance') is not None:
            # 从手动参数获取
            final_distance = manual_params['laser_distance']
            print(f"从手动参数获取距离: {final_distance}米")
        elif params.get("laser_distance") is not None:
            # 从OCR提取
            final_distance = params["laser_distance"]
            print(f"从OCR获取的距离: {final_distance}米")
        elif manual_params and manual_params.get('fixed_laser_distance') is not None:
            # 使用手动设置的固定距离
            final_distance = manual_params['fixed_laser_distance']
            print(f"使用手动设置的固定距离: {final_distance}米")
        else:
            # 使用固定值
            final_distance = self.get_laser_distance(img, params)
            print(f"使用固定距离: {final_distance}米")

        # 记录到参数中
        params["used_distance"] = final_distance
        params["laser_distance"] = final_distance # 确保 UI 层取到的也是最终参与计算的值

        # 4. 设置环境参数（如果提供）
        if environment and self.height_corrector:
            self.height_corrector.set_environment_parameters(
                temperature=environment.get('temperature', 20.0),
                humidity=environment.get('humidity', 50.0),
                pressure=environment.get('pressure', 101325)
            )

        # 5. YOLO检测 (重要：检测通道使用 AI-Friendly 图像)
        use_enhanced = self.use_image_enhancement or self.use_super_resolution
        # detect_img 已经是双通道预处理生成的 AI 专用图

        # 确保检测图像有效
        if detect_img is None or not isinstance(detect_img, np.ndarray) or detect_img.size == 0:
            print("警告：检测图像无效，使用原始图像")
            detect_img = original_img
            use_enhanced = False

        try:
            # 恢复到极其稳定的标准检测模式
            results = self.model(detect_img, conf=self.min_confidence, classes=[self.class_id], verbose=False)[0]
        except Exception as e:
            print(f"YOLO检测失败: {e}")
            if use_enhanced:
                print("尝试使用原始图像重试...")
                try:
                    results = self.model(original_img, conf=self.min_confidence, classes=[self.class_id], verbose=False)[0]
                    use_enhanced = False # 后续坐标计算不再进行缩放
                except Exception as e2:
                    print(f"重试YOLO检测也失败: {e2}")
                    return display_img, [], params
            else:
                return display_img, [], params

        ships_info = []
        
        # ── 关键修复：在进入循环前分配本地 ID，解决变量未定义导致的崩溃 ──
        current_frame_bboxes = []
        if len(results.boxes) > 0:
            for box in results.boxes:
                coords = box.xyxy[0].cpu().numpy().astype(int)
                current_frame_bboxes.append(coords)
        
        # 获取本地追踪分配的 ID
        assigned_ids = self._assign_local_ids(current_frame_bboxes)

        if len(results.boxes) > 0:
            # 缩放比例（用于将检测框坐标从 detect_img 映射回 original_img）
            # scale = enhanced / original -> original = enhanced / scale
            scale_x = size_info.get('scale_x', 1.0) if use_enhanced else 1.0
            scale_y = size_info.get('scale_y', 1.0) if use_enhanced else 1.0

            for idx, box in enumerate(results.boxes):
                # 获取在 detect_img 上的原始坐标与跟踪 ID
                x1_raw, y1_raw, x2_raw, y2_raw = box.xyxy[0].cpu().numpy().astype(int)
                conf = box.conf[0].cpu().numpy()
                ship_id = assigned_ids[idx] if idx < len(assigned_ids) else -1

                # 将坐标映射回原始图像尺寸 (img)
                x1 = int(x1_raw / scale_x)
                y1 = int(y1_raw / scale_y)
                x2 = int(x2_raw / scale_x)
                y2 = int(y2_raw / scale_y)

                area = (x2 - x1) * (y2 - y1)

                # 过滤小目标和低置信度
                if area < self.min_ship_area or conf < self.min_confidence:
                    continue

                # 过滤异常高宽比 (防止极其窄长的垂直框误检，通常是图像增强产生的伪影)
                # 船舶通常是横向的或接近方形的，(y2-y1) > (x2-x1)*2 极大概率是误检
                if (y2 - y1) > (x2 - x1) * 2:
                    continue

                # 6. 边缘精化（如果启用光流法）
                # 重要：即使prev_img为None，也尝试进行边缘检测（用于单张图像）
                edge_info = None
                if self.use_optical_flow:
                    try:
                        # 调用光流法检测水线 (传递 ID 和距离以启用智能平滑)
                        edge_info = self.edge_extractor.extract_refined_edges(
                            original_img, (x1, y1, x2, y2), self.prev_img,
                            ship_id=ship_id, distance=final_distance
                        )

                        # 使用精化的边缘 (增加合理性约束)
                        if edge_info and 'water_edge' in edge_info:
                            refine_y, refine_conf = edge_info['water_edge']
                            if refine_conf > 0.5:
                                # 约束：精化后的水线位置不应偏离原始框底太远 (例如不超过原框高度的30%)
                                ship_h = y2 - y1
                                if abs(refine_y - y2) < ship_h * 0.3:
                                    y2 = refine_y
                                else:
                                    print(f"由于精化跳变过大 ({abs(refine_y - y2)}px)，已忽略本次水线修正")
                    except Exception as e:
                        print(f"边缘精化失败: {e}")
                        edge_info = None

                # 7. 计算高度（原始）
                # 先初始化默认值
                raw_height = 0.0
                corrected_height = 0.0
                error_analysis = {
                    'error': '相机参数未识别，无法计算高度',
                    'params_identified': params.get('params_identified', False)
                }
                ship_y_water = int(y2)
                ship_y_top = int(y1)

                # 确保bbox是Python原生类型
                bbox_tuple = (int(x1), int(y1), int(x2), int(y2))

                # 检查参数是否有效并且 f_y 有效 (避免除以零错误)
                if params.get("valid", False) and params.get("f_y", 0.0) > 0:
                    # 参数有效，正常计算高度
                    c_y = params["c_y"]
                    f_y = params["f_y"]
                    tilt_deg = params.get("tilt_deg", 0.0)
                    tilt_rad = math.radians(tilt_deg) if tilt_deg is not None else 0.0

                    delta_theta_water = math.atan((ship_y_water - c_y) / f_y)
                    delta_theta_top = math.atan((ship_y_top - c_y) / f_y)

                    h_water = final_distance * math.tan(tilt_rad + delta_theta_water)
                    h_top = final_distance * math.tan(tilt_rad + delta_theta_top)
                    raw_height = abs(h_top - h_water)

                    # 8. 误差改正
                    corrected_height = raw_height
                    error_analysis = None

                    if self.use_error_correction and self.height_corrector:
                        try:
                            # 传递当前帧图像用于姿态估计（通过ORB特征匹配）
                            params_with_frame = params.copy()
                            params_with_frame['current_frame'] = original_img

                            correction_result = self.height_corrector.correct_height(
                                float(raw_height), params_with_frame, bbox_tuple
                            )
                            corrected_height = correction_result['height']
                            error_analysis = correction_result['error_analysis']
                        except Exception as e:
                            print(f"误差改正失败: {e}")
                else:
                    # 如果参数无效，即使 valid 为 True，把 valid 改回 False 避免后续流程被骗
                    if params.get("valid"):
                        params["valid"] = False

                # 9. 创建检测结果
                result = ShipDetectionResult(
                    bbox=(x1, y1, x2, y2),
                    confidence=round(float(conf), 3),
                    height=round(corrected_height, 2),
                    y_water=ship_y_water,
                    y_top=ship_y_top,
                    used_distance=final_distance,
                    raw_height=round(raw_height, 2) if raw_height > 0 else 0.0,
                    edge_info=edge_info,
                    error_analysis=error_analysis,
                    waterline_roi=edge_info.get('waterline_roi') if edge_info else None,
                    track_id=ship_id
                )

                ships_info.append(result)

                # 更新统计信息
                if corrected_height > 0:
                    self.detection_count += 1
                    self.total_height += corrected_height

        # 10. 更新前一帧（使用原始图像）
        self.prev_img = original_img.copy()
        self.prev_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)

        # 10.5 排序：让最靠近图像水平中心（c_x）的船排在第一个
        if len(ships_info) > 1 and params.get('c_x') is not None:
            c_x = params['c_x']
            # 根据 bbox 中心点与 c_x 的距离排序
            ships_info.sort(key=lambda s: abs((s.bbox[0] + s.bbox[2]) / 2 - c_x))

        # 11. 绘制结果（在视觉显示图像上绘制，坐标转换基于 detect 尺寸）
        # 如果禁用了增强，display_img 即为 original
        img_draw = self._draw_results(display_img.copy(), ships_info, params, size_info)

        params['size_info'] = size_info
        return img_draw, ships_info, params

    #3 24 13 19更新draw_results
    # def _draw_results(self,
    #                  img: np.ndarray,
    #                  ships_info: List[ShipDetectionResult],
    #                  params: Dict) -> np.ndarray:
    #     """
    #     绘制检测结果
    #
    #     :param img: 输入图像
    #     :param ships_info: 船舶信息列表
    #     :param params: 相机参数
    #     :return: 绘制后的图像
    #     """
    #     colors = [
    #         (46, 204, 113),    # 绿色
    #         (52, 152, 219),    # 蓝色
    #         (155, 89, 182),    # 紫色
    #         (231, 76, 60),     # 红色
    #         (241, 196, 15)     # 黄色
    #     ]
    #
    #     for i, ship in enumerate(ships_info):
    #         x1, y1, x2, y2 = ship.bbox
    #         color = colors[i % len(colors)]
    #
    #         # 绘制圆角矩形检测框
    #         self._draw_rounded_rectangle(img, (x1, y1), (x2, y2), color, 2, 10)
    #
    #         # 绘制顶部和水面线（如果是边缘精化结果）
    #         if ship.edge_info:
    #             top_y, top_conf = ship.edge_info['top_edge']
    #             water_y, water_conf = ship.edge_info['water_edge']
    #
    #             # 顶部线（红色）
    #             if top_conf > 0.3:
    #                 cv2.line(img, (x1, top_y), (x2, top_y), (0, 0, 255), 2)
    #                 cv2.putText(img, f"T:{top_conf:.2f}", (x1 + 5, top_y - 5),
    #                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    #
    #             # 水面线（蓝色）
    #             if water_conf > 0.3:
    #                 cv2.line(img, (x1, water_y), (x2, water_y), (255, 0, 0), 2)
    #                 cv2.putText(img, f"W:{water_conf:.2f}", (x1 + 5, water_y + 15),
    #                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    #
    #         # 准备显示文本
    #         if ship.height <= 0:
    #             # 参数未识别，无法计算高度
    #             text_lines = [
    #                 f"Ship {i + 1}",
    #                 f"H: 参数未识别",
    #                 f"D: {ship.used_distance}m",
    #                 f"C: {ship.confidence}"
    #             ]
    #         else:
    #             text_lines = [
    #                 f"Ship {i + 1}",
    #                 f"H: {ship.height}m",
    #                 f"D: {ship.used_distance}m",  # 显示使用的激光距离
    #                 f"C: {ship.confidence}"
    #             ]
    #
    #         # 如果有误差分析，显示误差信息
    #         if ship.error_analysis:
    #             if 'correction_ratio' in ship.error_analysis:
    #                 corr_ratio = ship.error_analysis['correction_ratio']
    #                 if abs(corr_ratio) > 0.1:  # 只显示显著的改正
    #                     text_lines.append(f"Err: {corr_ratio:+.1f}%")
    #
    #         # 绘制信息框
    #         text_height = 20
    #         max_text_width = 0
    #         for line in text_lines:
    #             text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
    #             max_text_width = max(max_text_width, text_size[0])
    #
    #         info_x = x1
    #         info_y = max(y1 - 10, 0)
    #         info_h = len(text_lines) * text_height + 10
    #
    #         # 绘制背景
    #         cv2.rectangle(img, (info_x, info_y - info_h),
    #                      (info_x + max_text_width + 10, info_y + 5),
    #                      color, -1)
    #
    #         # 绘制文本
    #         for j, line in enumerate(text_lines):
    #             text_y = info_y - info_h + 10 + j * text_height
    #             cv2.putText(img, line, (info_x + 5, text_y),
    #                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    #
    #     return img

    def _draw_results(self,
                      img: np.ndarray,
                      ships_info: List[ShipDetectionResult],
                      params: Dict,
                      size_info: Dict) -> np.ndarray:
        """
        绘制检测结果 - 根据参考图（Image 2）重塑视觉风格
        """
        # 获取缩放比例与绘图片尺寸
        h_img, w_img = img.shape[:2]
        # 🔴 关键修复：动态计算相对于原始图像尺寸的缩放比例
        # 确保在视频线程（通常是 1.0x 原始尺寸）绘图时，坐标能正确缩小回位
        h_orig, w_orig = size_info.get('original_size', (h_img, w_img))
        scale_x = w_img / w_orig if w_orig > 0 else 1.0
        scale_y = h_img / h_orig if h_orig > 0 else 1.0
        
        # ── 关键：动态计算自适应字号和粗细 ──
        base_f_scale = max(0.5, w_img / 1600.0)
        base_f_thick = max(1, int(w_img / 1000.0))

        for i, ship in enumerate(ships_info):
            # 转换坐标
            x1, y1, x2, y2 = ship.bbox
            x1_s, y1_s = int(x1 * scale_x), int(y1 * scale_y)
            x2_s, y2_s = int(x2 * scale_x), int(y2 * scale_y)

            # 为每艘船生成唯一颜色（基于track_id或索引）
            ship_color_idx = ship.track_id if ship.track_id >= 0 else idx
            # 使用HSV色彩空间生成不同的颜色（不同船只用不同色调）
            hue = int((ship_color_idx * 40) % 180)
            hsv_color = np.array([[[hue, 255, 200]]], dtype=np.uint8)
            bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            main_color = (int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2]))

            # 1. 绘制 YOLO 检测框 (使用船只专属颜色)
            cv2.rectangle(img, (x1_s, y1_s), (x2_s, y2_s), main_color, 2)

            # 2. 绘制信息标签（第一行：SHIP+置信度；第二行：高度+距离+误差）
            # 构建标签文本
            tag_lines = []
            tag_lines.append(f"SHIP {ship.confidence:.2f}")  # 第一行：SHIP + 置信度
            if ship.height > 0:  # 第二行：高度、距离、误差
                err_str = ""
                if ship.error_analysis and 'correction_ratio' in ship.error_analysis:
                    err_str = f" Err:{ship.error_analysis['correction_ratio']:+.1f}%"
                tag_lines.append(f"H:{ship.height:.2f}m D:{ship.used_distance:.1f}m{err_str}")

            # 计算标签尺寸
            max_tag_width = 0
            line_h = int(22 * base_f_scale)
            for line in tag_lines:
                t_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, base_f_scale * 0.8, base_f_thick)[0]
                max_tag_width = max(max_tag_width, t_size[0])

            tag_w = max_tag_width + 16
            tag_h = len(tag_lines) * line_h + 8

            # 标签背景位于检测框上方左侧（使用船只专属颜色填充）
            tag_x1 = x1_s
            tag_y1 = y1_s - tag_h - 8  # 检测框上方，间距8像素

            # 如果上方空间不足，放在检测框下方
            if tag_y1 < 0:
                tag_y1 = y2_s + 8

            tag_x2 = tag_x1 + tag_w
            tag_y2 = tag_y1 + tag_h

            # 绘制彩色背景
            cv2.rectangle(img, (tag_x1, tag_y1), (tag_x2, tag_y2), main_color, -1)
            # 绘制边框（稍深颜色）
            border_color = (max(0, main_color[0]-50), max(0, main_color[1]-50), max(0, main_color[2]-50))
            cv2.rectangle(img, (tag_x1, tag_y1), (tag_x2, tag_y2), border_color, 2)

            # 绘制标签文字（白色）
            for i, line in enumerate(tag_lines):
                text_y = tag_y1 + line_h * (i + 1) - 4
                cv2.putText(img, line, (tag_x1 + 8, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, base_f_scale * 0.8, (255, 255, 255), base_f_thick, cv2.LINE_AA)

            # 3. 绘制水线搜索 ROI (红色虚线框 - 参考图中代码使用的是红色虚线)
            # 注意：参考图中代码 draw_dashed_rectangle 用的颜色是 (255, 0, 0) 其实是蓝色，但我根据图片显示是蓝色虚线
            # 重新确认：Image 2 中的 ROI 是蓝色的。
            if ship.waterline_roi:
                rx1, ry1, rx2, ry2 = ship.waterline_roi
                rx1_s, ry1_s = int(rx1 * scale_x), int(ry1 * scale_y)
                rx2_s, ry2_s = int(rx2 * scale_x), int(ry2 * scale_y)
                
                # 蓝色虚线框 (BGR: 255, 0, 0)
                self._draw_dotted_rect(img, (rx1_s, ry1_s), (rx2_s, ry2_s), (255, 0, 0), 2, gap=15)
                # ROI 标签
                cv2.putText(img, "Waterline ROI", (rx1_s + 5, ry1_s - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, base_f_scale * 0.8, (255, 0, 0), 1, cv2.LINE_AA)

            # 4. 绘制精化后的水线 (红色实线 + 侧边 Callout)
            if ship.edge_info and 'water_edge' in ship.edge_info:
                wy, w_conf = ship.edge_info['water_edge']
                if w_conf > 0.3:
                    wy_s = int(wy * scale_y)
                    
                    # 红色水平水面线 (BGR: 0, 0, 255)
                    cv2.line(img, (x1_s - 20, wy_s), (x2_s + 20, wy_s), (0, 0, 255), 2)
                    
                    # 绘制右侧 Callout 标签: [ WATERLINE Y: 578 ]
                    callout_text = f"WATERLINE Y:{wy_s}"
                    c_size = cv2.getTextSize(callout_text, cv2.FONT_HERSHEY_SIMPLEX, base_f_scale, base_f_thick)[0]
                    
                    # 确定标签位置 (在水线右端延伸出一段)
                    label_x = x2_s + 50
                    label_y = wy_s
                    
                    # 黑色背景框
                    cv2.rectangle(img, (label_x, label_y - 12), (label_x + c_size[0] + 10, label_y + 12), (0, 0, 0), -1)
                    # 黄色文字 (BGR: 0, 255, 255)
                    cv2.putText(img, callout_text, (label_x + 5, label_y + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, base_f_scale, (0, 255, 255), base_f_thick, cv2.LINE_AA)
                    
                    # 绘制引出的红色箭头
                    self._draw_arrow(img, (x2_s + 20, wy_s), (label_x - 5, label_y), (0, 0, 255), 2)

        return img

    @staticmethod
    @staticmethod
    def _draw_arrow(img, start_point, end_point, color, thickness=2):
        """绘制带箭头的线区"""
        cv2.arrowedLine(img, start_point, end_point, color, thickness, tipLength=0.3)

    def _assign_local_ids(self, current_bboxes):
        """本地简易 IOU 追踪器，不依赖 YOLO 内部追踪状态"""
        new_assignments = []
        for curr_box in current_bboxes:
            cx1, cy1, cx2, cy2 = curr_box
            best_id = -1
            max_iou = 0.3 
            
            for last_id, lx1, ly1, lx2, ly2 in self._last_bboxes:
                # 计算 IOU
                inter_x1 = max(cx1, lx1)
                inter_y1 = max(cy1, ly1)
                inter_x2 = min(cx2, lx2)
                inter_y2 = min(cy2, ly2)
                
                if inter_x2 > inter_x1 and inter_y2 > inter_y1:
                    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
                    union_area = float((cx2-cx1)*(cy2-cy1) + (lx2-lx1)*(ly2-ly1) - inter_area)
                    iou = inter_area / union_area if union_area > 0 else 0
                    if iou > max_iou:
                        max_iou = iou
                        best_id = last_id
            
            if best_id == -1:
                best_id = self._next_ship_id
                self._next_ship_id += 1
            
            new_assignments.append((best_id, cx1, cy1, cx2, cy2))
            
        # 更新状态供下一帧使用
        self._last_bboxes = new_assignments
        # 重置逻辑：如果长时间没检测到东西，可能需要重置 ID 计数器，但这里暂不处理
        return [item[0] for item in new_assignments]

    @staticmethod
    def _draw_rounded_rectangle(img: np.ndarray,
                               pt1: Tuple[int, int],
                               pt2: Tuple[int, int],
                               color: Tuple[int, int, int],
                               thickness: int,
                               r: int):
        """绘制圆角矩形"""
        x1, y1 = pt1
        x2, y2 = pt2

        # 绘制四条边
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)

        # 绘制四个圆角
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness)

    @staticmethod
    def _draw_dotted_line(img, pt1, pt2, color, thickness=1, gap=10):
        """绘制虚线/点线"""
        dist = np.sqrt((pt1[0] - pt2[0])**2 + (pt1[1] - pt2[1])**2)
        pts = []
        for i in np.arange(0, dist, gap):
            r = i / dist
            x = int((1 - r) * pt1[0] + r * pt2[0])
            y = int((1 - r) * pt1[1] + r * pt2[1])
            pts.append((x, y))
        
        for i in range(len(pts) - 1):
            if i % 2 == 0:
                cv2.line(img, pts[i], pts[i+1], color, thickness)

    def _draw_dotted_rect(self, img, pt1, pt2, color, thickness=1, gap=10):
        """绘制虚线矩形"""
        x1, y1 = pt1
        x2, y2 = pt2
        self._draw_dotted_line(img, (x1, y1), (x2, y1), color, thickness, gap)
        self._draw_dotted_line(img, (x2, y1), (x2, y2), color, thickness, gap)
        self._draw_dotted_line(img, (x2, y2), (x1, y2), color, thickness, gap)
        self._draw_dotted_line(img, (x1, y2), (x1, y1), color, thickness, gap)

    def get_average_height(self) -> Optional[float]:
        """
        获取平均高度

        :return: 平均高度（米）
        """
        if self.detection_count == 0:
            return None
        return round(self.total_height / self.detection_count, 2)

    def reset_statistics(self):
        """重置统计信息"""
        self.detection_count = 0
        self.total_height = 0.0

    def enable_error_correction(self, enable: bool = True):
        """启用/禁用误差改正"""
        self.use_error_correction = enable
        if enable and self.height_corrector is None:
            self.height_corrector = HeightErrorCorrector()

    def enable_optical_flow(self, enable: bool = True):
        """启用/禁用光流法边缘检测"""
        self.use_optical_flow = enable
        self.edge_extractor = ShipEdgeExtractor(use_optical_flow=enable)

    def enable_image_enhancement(self, enable: bool = True):
        """启用/禁用图像增强"""
        self.use_image_enhancement = enable

    def enable_super_resolution(self, enable: bool = True):
        """启用/禁用超分辨率重建"""
        self.use_super_resolution = enable

    def set_environment(self, temperature: float = 20.0,
                       humidity: float = 50.0,
                       pressure: float = 101325):
        """
        设置环境参数

        :param temperature: 温度（摄氏度）
        :param humidity: 湿度（百分比）
        :param pressure: 气压（帕斯卡）
        """
        if self.height_corrector:
            self.height_corrector.set_environment_parameters(
                temperature, humidity, pressure
            )

    def get_error_correction_details(self) -> Dict:
        """
        获取误差修正详情（用于UI显示）

        :return: 误差修正详情字典
        """
        details = {}

        if not self.use_error_correction or self.height_corrector is None:
            return details

        # 获取船舶姿态误差信息
        if hasattr(self.height_corrector, 'ship_attitude_corrector') and self.height_corrector.ship_attitude_corrector:
            sa = self.height_corrector.ship_attitude_corrector
            details['ship_attitude'] = {
                'pitch_error': sa.pitch_error_model.magnitude if hasattr(sa, 'pitch_error_model') else 0.0,
                'roll_error': sa.roll_error_model.magnitude if hasattr(sa, 'roll_error_model') else 0.0,
                'yaw_error': sa.yaw_error_model.magnitude if hasattr(sa, 'yaw_error_model') else 0.0,
                'enabled': True
            }

        # 获取相机倾斜误差信息
        if hasattr(self.height_corrector, 'camera_tilt_corrector') and self.height_corrector.camera_tilt_corrector:
            ct = self.height_corrector.camera_tilt_corrector
            details['camera_tilt'] = {
                'tilt_x': ct.tilt_x if hasattr(ct, 'tilt_x') else 0.0,
                'tilt_y': ct.tilt_y if hasattr(ct, 'tilt_y') else 0.0,
                'tilt_z': ct.tilt_z if hasattr(ct, 'tilt_z') else 0.0,
                'enabled': True
            }

        # 获取镜头畸变误差信息
        if hasattr(self.height_corrector, 'lens_distortion_corrector') and self.height_corrector.lens_distortion_corrector:
            ld = self.height_corrector.lens_distortion_corrector
            details['lens_distortion'] = {
                'radial_k': ld.k if hasattr(ld, 'k') else [0.0, 0.0, 0.0],
                'tangential_p': ld.p if hasattr(ld, 'p') else [0.0, 0.0],
                'enabled': True
            }

        # 获取环境误差信息
        if hasattr(self.height_corrector, 'environmental_corrector') and self.height_corrector.environmental_corrector:
            env = self.height_corrector.environmental_corrector
            details['environmental'] = {
                'temperature': env.temperature if hasattr(env, 'temperature') else 20.0,
                'humidity': env.humidity if hasattr(env, 'humidity') else 50.0,
                'pressure': env.pressure if hasattr(env, 'pressure') else 101325,
                'refraction_correction': env.calculate_atmospheric_refraction() if hasattr(env, 'calculate_atmospheric_refraction') else 0.0,
                'temperature_effect': env.calculate_temperature_effect() if hasattr(env, 'calculate_temperature_effect') else 0.0,
                'humidity_effect': env.calculate_humidity_effect() if hasattr(env, 'calculate_humidity_effect') else 0.0,
                'enabled': True
            }

        # 获取系统误差信息
        if hasattr(self.height_corrector, 'systematic_corrector') and self.height_corrector.systematic_corrector:
            sys_err = self.height_corrector.systematic_corrector
            details['systematic'] = {
                'focal_error': sys_err.focal_error if hasattr(sys_err, 'focal_error') else 0.0,
                'center_error': sys_err.center_error if hasattr(sys_err, 'center_error') else 0.0,
                'angle_error': sys_err.angle_error if hasattr(sys_err, 'angle_error') else 0.0,
                'enabled': True
            }

        # 获取随机误差信息
        if hasattr(self.height_corrector, 'random_corrector') and self.height_corrector.random_corrector:
            rand = self.height_corrector.random_corrector
            details['random'] = {
                'smoothing_window': rand.window_size if hasattr(rand, 'window_size') else 1,
                'current_deviation': rand.current_deviation if hasattr(rand, 'current_deviation') else 0.0,
                'enabled': True
            }

        # 总体状态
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


def get_laser_distance_from_config() -> float:
    """
    从配置获取激光测距距离的便捷函数

    :return: 激光测距距离（米）
    """
    return DEFAULT_LASER_DISTANCE


def set_laser_distance_in_config(distance: float):
    """
    在配置中设置激光测距距离的便捷函数

    :param distance: 激光测距距离（米）
    """
    global DEFAULT_LASER_DISTANCE
    DEFAULT_LASER_DISTANCE = distance
    print(f"激光测距配置已更新为: {distance}米")


if __name__ == "__main__":
    # 测试代码
    print("船舶检测模块测试")
    print(f"当前激光测距配置: {DEFAULT_LASER_DISTANCE}米")
    print(f"激光测距数据源: {LASER_DISTANCE_SOURCE}")

    # 创建测试图像
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    try:
        # 注意：这里需要实际的模型路径才能运行
        detector = ShipDetector(
            model_path="yolo11n.pt",
            use_error_correction=True,
            use_optical_flow=False,
            use_image_enhancement=False,
            use_super_resolution=False
        )

        print("\n检测器初始化成功")
        print(f"误差改正: {detector.use_error_correction}")
        print(f"光流法: {detector.use_optical_flow}")
        print(f"图像增强: {detector.use_image_enhancement}")
        print(f"超分辨率: {detector.use_super_resolution}")
        print(f"激光距离: {detector.laser_distance}米")

    except Exception as e:
        print(f"检测器初始化失败（需要模型文件）: {e}")
