# Core/__init__.py
"""
核心算法模块初始化
"""
from .detector import ShipDetector, ShipDetectionResult, detect_ships_simple
from .params_parser import (
    parse_camera_params,
    get_camera_rotation_matrix,
    project_point_to_image,
    backproject_to_3d,
    CameraParameterValidator,
    CameraCalibrationChecker
)
from .error_correction import (
    HeightErrorCorrector,
    correct_height_measurement,
    RandomErrorCorrector,
    ShipAttitudeErrorCorrector,
    CameraTiltErrorCorrector,
    LensDistortionCorrector
)
from .optical_flow import (
    ShipEdgeExtractor,
    refine_ship_edges_optical_flow
)
from .image_enhancement import (
    ImageEnhancer,
    EnhancementMethod,
    enhance_image
)
from .super_resolution import (
    SuperResolutionEnhancer,
    SRMethod
)

__all__ = [
    # Detector
    'ShipDetector',
    'ShipDetectionResult',
    'detect_ships_simple',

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
    'CameraTiltErrorCorrector',
    'LensDistortionCorrector',

    # Optical Flow
    'ShipEdgeExtractor',
    'refine_ship_edges_optical_flow',

    # Image Enhancement
    'ImageEnhancer',
    'enhance_image',
    'EnhancementMethod',

    # Super Resolution
    'SuperResolutionEnhancer',
    'SRMethod'
]

__version__ = '1.0.0'
__author__ = "XQQ, Navigation Engineering Department, School of Navigation, Wuhan University of Technology"
