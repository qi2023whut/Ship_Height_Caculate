# Core/segmentation/types.py
"""
图像分割相关的数据类型

对应交底书步骤 F1（边缘误差改正）：
用 HED 边缘先验 + Mask R-CNN(SFT) 得到精确的船舶轮廓，
再由轮廓重新定位上边缘（up）和下边缘（down），
得到 Δh_up 和 Δh_down，合起来就是边缘误差 Δh_edge。
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass
class EdgePriorResult:
    """边缘先验结果"""
    edges: np.ndarray                 # uint8 HxW，0 或 255
    source: str = 'canny'             # 'hed_network' / 'canny' / 'scharr'
    confidence: float = 0.0           # 0~1，边缘图的稀疏程度作为置信度代理


@dataclass
class SegmentationResult:
    """
    分割结果

    符号约定（重要，避免改正时符号搞反）：
    - delta_h_up   = y_top      - bbox_top    ，负值表示真实上边缘比检测框上边缘更高（框把顶多包进去了）
    - delta_h_down = bbox_bottom - y_bottom   ，正值表示真实下边缘比检测框下边缘更高（水线在框内）
    - Δh_edge = delta_h_up + delta_h_down （像素单位的净修正量）
    - 改正后像素高度：h_true = h_bbox - Δh_edge
    """
    mask: Optional[np.ndarray] = None                  # uint8 HxW，0/255
    contour: Optional[np.ndarray] = None               # Nx2 int32 轮廓像素坐标
    y_top: Optional[int] = None                        # 精化后的上边缘行号
    y_bottom: Optional[int] = None                     # 精化后的下边缘行号
    top_confidence: float = 0.0                       # 上边缘置信度
    bottom_confidence: float = 0.0                    # 下边缘置信度
    pixel_height: Optional[int] = None                 # y_bottom - y_top
    delta_h_up: float = 0.0                            # Δh_up（像素）
    delta_h_down: float = 0.0                          # Δh_down（像素）
    method: str = 'fallback'                           # 产生本结果的算法路径
    bbox_used: Tuple[int, int, int, int] = (0, 0, 0, 0)
    notes: str = ''

    @property
    def delta_h_edge(self) -> float:
        """Δh_edge = Δh_up + Δh_down（像素）"""
        return self.delta_h_up + self.delta_h_down

    @property
    def is_valid(self) -> bool:
        """是否得到可用的精化结果"""
        return (self.mask is not None and self.y_top is not None
                and self.y_bottom is not None and self.pixel_height is not None
                and self.pixel_height > 0)
