# Core/utils/__init__.py
"""
通用工具子包

    Core/utils/app_paths.py   资源与用户数据目录解析（源码态 / 打包态双形态）

路径相关的解析集中在这里，其它子包统一从这里取目录，避免各自拼路径。
"""

from .image_io import imread_unicode, imread_unicode_gray, imwrite_unicode
from .fov import (
    DEFAULT_SENSOR_WIDTH_MM,
    FOV_AXIS_DIAGONAL,
    FOV_AXIS_HORIZONTAL,
    FOV_AXIS_VERTICAL,
    SENSOR_WIDTH_MAX_MM,
    SENSOR_WIDTH_MIN_MM,
    convert_fov_to_horizontal,
    implied_sensor_width_mm,
)
from .app_paths import (
    APP_NAME,
    MODEL_SUFFIXES,
    ensure_dir,
    find_model_file,
    get_bundle_root,
    get_data_dir,
    get_database_path,
    get_debug_log_path,
    get_logs_dir,
    get_model_search_dirs,
    get_models_dir,
    get_resource_root,
    get_user_data_root,
    get_legacy_user_data_root,
    migrate_legacy_user_data,
    is_segmentation_weight,
    list_model_files,
    list_segmentation_model_files,
    resolve_resource_path,
)

__all__ = [
    "APP_NAME",
    "DEFAULT_SENSOR_WIDTH_MM",
    "FOV_AXIS_DIAGONAL",
    "FOV_AXIS_HORIZONTAL",
    "FOV_AXIS_VERTICAL",
    "MODEL_SUFFIXES",
    "SENSOR_WIDTH_MAX_MM",
    "SENSOR_WIDTH_MIN_MM",
    "convert_fov_to_horizontal",
    "ensure_dir",
    "implied_sensor_width_mm",
    "find_model_file",
    "get_bundle_root",
    "get_data_dir",
    "get_database_path",
    "get_debug_log_path",
    "get_logs_dir",
    "get_model_search_dirs",
    "get_models_dir",
    "get_resource_root",
    "get_user_data_root",
    "get_legacy_user_data_root",
    "migrate_legacy_user_data",
    "imread_unicode",
    "imread_unicode_gray",
    "imwrite_unicode",
    "is_segmentation_weight",
    "list_model_files",
    "list_segmentation_model_files",
    "resolve_resource_path",
]
