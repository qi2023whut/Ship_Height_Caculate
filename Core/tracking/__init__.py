# Core/tracking/__init__.py
"""
目标跟踪模块

功能：
1. 卡尔曼滤波（检测框常速度模型）
2. 数据关联（IoU + 中心距代价矩阵 + 匈牙利匹配 + 门控）
3. 多目标跟踪器（航迹生命周期管理 + 高度时序平滑）
4. 一维常速卡尔曼滤波（水线行号 / 像素高度的时序滤波，第二十七轮新增）
5. 主流信号处理滤波器（Hampel / 局部线性趋势 / 滑动中位数，第三十轮新增）
"""
from .types import TrackObservation, TrackState, TrackStatus
from .kalman import BBoxKalmanFilter
from .scalar_kalman import ScalarKalmanFilter
from .association import (
    associate,
    bbox_iou,
    build_cost_matrix,
    center_distance_matrix,
    iou_matrix,
)
from .tracker import ShipTracker
from .signal_filters import (
    HampelFilter,
    LocalLinearTrend,
    RobustTrendFilter,
    MedianWindowFilter,
    RobustLocalLinearTrend,
    AdaptiveSlewLimiter,
    RobustHeightFilter,
)

__all__ = [
    'TrackObservation',
    'TrackState',
    'TrackStatus',
    'BBoxKalmanFilter',
    'ScalarKalmanFilter',
    'associate',
    'bbox_iou',
    'build_cost_matrix',
    'center_distance_matrix',
    'iou_matrix',
    'ShipTracker',
    'HampelFilter',
    'LocalLinearTrend',
    'RobustTrendFilter',
    'MedianWindowFilter',
    'RobustLocalLinearTrend',
    'AdaptiveSlewLimiter',
    'RobustHeightFilter',
]
