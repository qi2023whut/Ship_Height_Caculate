# Core/__init__.py
"""
核心算法模块初始化

按交底书《基于视觉感知的船舶水上高度测量方法》的步骤划分子包：

    Core/measurement/      步骤 A~F 主流程：预处理 → 检测 → 水线 → 参数 → 测高 → 改正
    Core/segmentation/     步骤 F1：HED 边缘先验 + Mask R-CNN/SFT + 精确轮廓
    Core/correction/       步骤 F：误差改正（边缘 / 船舶姿态 / 随机）
    Core/tracking/         多目标跟踪：卡尔曼 + 匈牙利匹配 + 航迹管理
    Core/database/         数据库：测量记录与航迹持久化
    Core/camera/           相机参数解析与标定（params_parser）
    Core/waterline/        水线定位与光流边缘提取（optical_flow）
    Core/enhancement/      图像增强：去雾/降噪/锐化/CLAHE
    Core/superresolution/  超分辨率重建 / Core/distance/ AIS 距离解算
    Core/ocr/              图像参数 OCR 识别（types / backend / parser / recognizer）
    Core/hardware/         硬件接口：激光测距/云台/相机 / Core/utils/ 通用工具
    Core/main/             程序入口：main.py（启动画面 → 预热 → 主窗口）

Core 根目录只保留本文件（包入口 + 门面导出）；
请直接 `from Core.measurement.detector import ShipDetector` 这样从子包导入。
"""
# Public compatibility exports are loaded only when requested.
_EXPORT_MODULES = {
    '.measurement': (
        'ShipDetector',
        'ShipDetectionResult',
        'detect_ships_simple',
        'PinholeHeightModel',
        'HeightMeasurement',
    ),
    '.camera.params_parser': (
        'parse_camera_params',
        'get_camera_rotation_matrix',
        'project_point_to_image',
        'backproject_to_3d',
        'CameraParameterValidator',
    ),
    '.correction': (
        'HeightErrorCorrector',
        'correct_height_measurement',
        'RandomErrorCorrector',
        'ShipAttitudeErrorCorrector',
    ),
    '.waterline.optical_flow': (
        'ShipEdgeExtractor',
        'refine_ship_edges_optical_flow',
    ),
    '.enhancement.image_enhancement': (
        'ImageEnhancer',
        'EnhancementMethod',
        'enhance_image',
    ),
    '.superresolution.super_resolution': (
        'SuperResolutionEnhancer',
        'SRMethod',
    ),
    '.segmentation': (
        'ShipSegmenter',
        'SegmentationResult',
    ),
    '.tracking': (
        'ShipTracker',
        'TrackState',
        'TrackStatus',
    ),
    '.database': (
        'DatabaseManager',
        'DistanceSource',
        'TrackStore',
    ),
    '.utils': (
        'get_bundle_root',
        'get_data_dir',
        'get_database_path',
        'get_logs_dir',
        'get_models_dir',
        'get_resource_root',
        'get_user_data_root',
        'is_segmentation_weight',
        'list_model_files',
        'list_segmentation_model_files',
    ),
}
_EXPORTS = {name: module for module, names in _EXPORT_MODULES.items() for name in names}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))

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
    'get_data_dir',
    'get_database_path',
    'get_logs_dir',
    'get_models_dir',
    'is_segmentation_weight',
    'list_model_files',
    'list_segmentation_model_files',
]

#: 软件版本号 —— 与窗口标题（UI/main_window.py）和 README 保持一致：**V1.0**
__version__ = '1.0'
__author__ = "XQQ, Navigation Engineering Department, School of Navigation, Wuhan University of Technology"
