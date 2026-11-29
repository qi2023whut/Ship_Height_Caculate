# Core/camera/__init__.py
"""
相机参数解析与标定

子包内模块：
    camera/params_parser.py
"""
from .params_parser import (  # noqa: F401
    CameraCalibrationChecker,
    CameraParameterValidator,
    DEFAULT_SENSOR_WIDTH_MM,
    FOV_AXIS_DIAGONAL,
    FOV_AXIS_HORIZONTAL,
    FOV_AXIS_VERTICAL,
    convert_fov_to_horizontal,
    create_default_params,
    implied_sensor_width_mm,
    parse_camera_params,
    get_camera_rotation_matrix,
    extract_params_from_image,
    project_point_to_image,
    backproject_to_3d,
)

__all__ = [
    "CameraCalibrationChecker",
    "CameraParameterValidator",
    "DEFAULT_SENSOR_WIDTH_MM",
    "FOV_AXIS_DIAGONAL",
    "FOV_AXIS_HORIZONTAL",
    "FOV_AXIS_VERTICAL",
    "convert_fov_to_horizontal",
    "create_default_params",
    "implied_sensor_width_mm",
    "parse_camera_params",
    "get_camera_rotation_matrix",
    "extract_params_from_image",
    "project_point_to_image",
    "backproject_to_3d",
]
