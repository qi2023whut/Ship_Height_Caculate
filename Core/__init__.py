# Core/__init__.py
"""
核心算法模块初始化

按交底书《基于视觉感知的船舶水上高度测量方法》的步骤划分子包：

    Core/measurement/      步骤 A~F 主流程：预处理 → 检测 → 水线 → 参数 → 测高 → 改正
    Core/segmentation/     步骤 F1：HED 边缘先验 + Mask R-CNN/SFT + 精确轮廓
    Core/correction/       步骤 F：误差改正（边缘 / 船舶姿态 / 随机）
    Core/tracking/         多目标跟踪：卡尔曼 + 匈牙利匹配 + 航迹管理
    Core/database/         数据库：测量记录与航迹持久化

支撑模块同样按职责归入子包：

    Core/camera/           相机参数解析与标定（params_parser）
    Core/waterline/        水线定位与光流边缘提取（optical_flow）
    Core/enhancement/      图像增强：去雾/降噪/锐化/CLAHE（image_enhancement）
    Core/superresolution/  超分辨率重建（super_resolution）
    Core/distance/         AIS 距离解算（integrated_distance_calculator）
    Core/ocr/              图像参数 OCR 识别（types / paths / backend / parser / recognizer）
    Core/hardware/         硬件接口：激光测距/云台/相机（hardware_interface）

通用工具与程序入口：

    Core/utils/            通用工具：路径解析（app_paths）
    Core/main/             程序入口：main.py（启动画面 → 预热 → 主窗口）

所有实现都只存在于上述子包中，Core 根目录只保留本文件（包入口 + 门面导出）；
请直接 `from Core.measurement.detector import ShipDetector` 这样从子包导入。
"""
from .measurement import (
    ShipDetector,
    ShipDetectionResult,
    detect_ships_simple,
    PinholeHeightModel,
    HeightMeasurement,
)
from .camera.params_parser import (
    parse_camera_params,
    get_camera_rotation_matrix,
    project_point_to_image,
    backproject_to_3d,
    CameraParameterValidator,
    CameraCalibrationChecker
)
from .correction import (
    HeightErrorCorrector,
    correct_height_measurement,
    RandomErrorCorrector,
    ShipAttitudeErrorCorrector,
)
from .waterline.optical_flow import (
    ShipEdgeExtractor,
    refine_ship_edges_optical_flow
)
from .enhancement.image_enhancement import (
    ImageEnhancer,
    EnhancementMethod,
    enhance_image
)
from .superresolution.super_resolution import (
    SuperResolutionEnhancer,
    SRMethod
)
from .segmentation import ShipSegmenter, SegmentationResult
from .tracking import ShipTracker, TrackState, TrackStatus
from .database import DatabaseManager, DistanceSource, TrackStore
from .utils import (
    get_bundle_root,
    get_data_dir,
    get_database_path,
    get_logs_dir,
    get_models_dir,
    get_resource_root,
    get_user_data_root,
    get_legacy_user_data_root,
    migrate_legacy_user_data,
    is_segmentation_weight,
    list_model_files,
    list_segmentation_model_files,
)

__all__ = [
    # Detector / Measurement
    'ShipDetector',
    'ShipDetectionResult',
    'detect_ships_simple',
    'PinholeHeightModel',
    'HeightMeasurement',

    # Params Parser
    'parse_camera_params',
    'get_camera_rotation_matrix',
    'project_point_to_image',
    'backproject_to_3d',
    'CameraParameterValidator',
    'CameraCalibrationChecker',

    # Error Correction
    'HeightErrorCorrector',
    'correct_height_measurement',
    'RandomErrorCorrector',
    'ShipAttitudeErrorCorrector',

    # Optical Flow
    'ShipEdgeExtractor',
    'refine_ship_edges_optical_flow',

    # Image Enhancement
    'ImageEnhancer',
    'enhance_image',
    'EnhancementMethod',

    # Super Resolution
    'SuperResolutionEnhancer',
    'SRMethod',

    # Segmentation
    'ShipSegmenter',
    'SegmentationResult',

    # Tracking
    'ShipTracker',
    'TrackState',
    'TrackStatus',

    # Database
    'DatabaseManager',
    'DistanceSource',
    'TrackStore',

    # 路径工具
    'get_bundle_root',
    'get_resource_root',
    'get_user_data_root',
    'get_legacy_user_data_root',
    'migrate_legacy_user_data',
    'get_data_dir',
    'get_database_path',
    'get_logs_dir',
    'get_models_dir',
    'is_segmentation_weight',
    'list_model_files',
    'list_segmentation_model_files',
]

__version__ = '2.0.0'
__author__ = "XQQ, Navigation Engineering Department, School of Navigation, Wuhan University of Technology"
