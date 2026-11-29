# Core/tracking/__init__.py
"""
目标跟踪模块

功能：
1. 卡尔曼滤波（检测框常速度模型）
2. 数据关联（IoU + 中心距代价矩阵 + 匈牙利匹配 + 门控）
3. 多目标跟踪器（航迹生命周期管理 + 高度时序平滑）
"""
from .types import TrackObservation, TrackState, TrackStatus
from .kalman import BBoxKalmanFilter
from .association import (
    associate,
    bbox_iou,
    build_cost_matrix,
    center_distance_matrix,
    iou_matrix,
)
from .tracker import ShipTracker

__all__ = [
    'TrackObservation',
    'TrackState',
    'TrackStatus',
    'BBoxKalmanFilter',
    'associate',
    'bbox_iou',
    'build_cost_matrix',
    'center_distance_matrix',
    'iou_matrix',
    'ShipTracker',
]
