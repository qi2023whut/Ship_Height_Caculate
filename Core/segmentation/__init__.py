# Core/segmentation/__init__.py
"""
图像分割模块

功能：
1. HED 边缘先验（有网络权重走网络，没有则用 Canny/Scharr 等价替代）
2. YOLO11-seg 实例分割（**主路径**）+ 可选 SFT（空间特征变换）精化
3. 经典 GrabCut 兜底路径（YOLO 不可用时的最后兜底）
4. 轮廓提取与上下边缘精化 → Δh_up / Δh_down / Δh_edge
"""
from .types import EdgePriorResult, SegmentationResult
from .hed import HEDEdgeDetector
from .sft import SpatialFeatureTransform, apply_sft_to_mask_probability
from .mask_rcnn import MaskRCNNSegmenter, YoloSegBackend
from .contour import (
    edge_error_correction,
    largest_contour,
    refine_edges_from_mask,
    trim_mask_to_edges,
)
from .segmenter import ShipSegmenter

__all__ = [
    'EdgePriorResult',
    'SegmentationResult',
    'HEDEdgeDetector',
    'SpatialFeatureTransform',
    'apply_sft_to_mask_probability',
    'MaskRCNNSegmenter',
    'YoloSegBackend',
    'ShipSegmenter',
    'largest_contour',
    'refine_edges_from_mask',
    'trim_mask_to_edges',
    'edge_error_correction',
]
