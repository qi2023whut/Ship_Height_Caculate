# Core/measurement/__init__.py
"""
测量核心包（交底书步骤 A~F）

模块划分：
    geometry.py  步骤 D/E：坐标系转换与针孔模型测高公式
    types.py     检测结果数据类型
    drawing.py   结果绘制（标注样式、航迹尾迹）
    metrics.py   测量精度指标引擎（准确度 / 精密度）
    detector.py  A~F 主流程编排
"""
from .detector import (
    DEFAULT_LASER_DISTANCE,
    LASER_DISTANCE_SOURCE,
    LASER_ERROR_MODEL,
    ShipDetector,
    detect_ships_simple,
)
from .drawing import (
    SEG_OVERLAY_COLOR,
    TRACK_PALETTE,
    default_draw_options,
    draw_arrow,
    draw_dotted_line,
    draw_dotted_rect,
    draw_results,
    draw_rounded_rectangle,
    draw_segmentation_overlay,
    draw_track_trails,
)
from .geometry import (
    HeightMeasurement,
    PinholeHeightModel,
    ccs_to_ics,
    ics_to_pcs,
    pcs_to_ics,
    wcs_to_ccs,
)
from .metrics import (
    JITTER_PASS,
    REL_ERROR_PASS,
    AccuracySummary,
    MetricSample,
    MetricsCollector,
    build_sample,
    group_by_track,
    rel_error_pass_rate,
    summarize,
)
from .types import ShipDetectionResult

__all__ = [
    # 检测器
    'ShipDetector',
    'detect_ships_simple',
    'DEFAULT_LASER_DISTANCE',
    'LASER_DISTANCE_SOURCE',
    'LASER_ERROR_MODEL',
    # 类型
    'ShipDetectionResult',
    # 几何
    'PinholeHeightModel',
    'HeightMeasurement',
    'wcs_to_ccs',
    'ccs_to_ics',
    'ics_to_pcs',
    'pcs_to_ics',
    # 绘制
    'draw_results',
    'draw_arrow',
    'draw_dotted_line',
    'draw_dotted_rect',
    'draw_rounded_rectangle',
    'draw_track_trails',
    'draw_segmentation_overlay',
    'default_draw_options',
    'TRACK_PALETTE',
    'SEG_OVERLAY_COLOR',
    # 精度指标
    'MetricSample',
    'MetricsCollector',
    'AccuracySummary',
    'build_sample',
    'summarize',
    'group_by_track',
    'rel_error_pass_rate',
    'REL_ERROR_PASS',
    'JITTER_PASS',
]
