# Core/measurement/types.py
"""
测量相关的数据类型
"""
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass
class ShipDetectionResult:
    """
    船舶检测结果数据类

    字段对应交底书各步骤的产出：
    - bbox / confidence   步骤 B：目标检测
    - y_water / y_top     步骤 C：水线与船顶定位（分割/光流精化后）
    - raw_height          步骤 E：针孔模型算出的未改正高度
    - height              步骤 F：误差改正后的高度
    - error_analysis      步骤 F 的分析明细（含 e1 / e2 / e3）
    - track_id            目标跟踪的航迹编号（跨帧连续）
    - mmsi                目标船的 MMSI（统一身份标识，优先于航迹号）
    - segmentation_info   步骤 F1 的分割精化信息
    - segmentation_mask   步骤 F1 的实例分割掩膜（仅用于可视化叠加）
    """
    bbox: Tuple[int, int, int, int]  # 检测框 (x1, y1, x2, y2)
    confidence: float                 # 置信度
    height: float                    # 改正后水上高度（米）
    y_water: int                      # 水面线y坐标
    y_top: int                        # 船顶y坐标
    used_distance: float             # 使用的距离（米）
    raw_height: float = 0.0          # 原始水上高度（米，改正前）
    raw_pixel_height: float = 0.0    # 原始检测框所占像素高度（改正前的像素口径）
    pixel_height: float = 0.0        # 精化后（上下边缘之差）的像素高度
    # 透视交叉校验（第二十八轮需求7）：
    #   ray_model_height           —— 逐点射线模型算出的高度（米，诊断用）
    #   perspective_deviation_pct  —— 射线模型与交付口径（h·d/f）的相对偏差（%）
    # 交付高度仍然是 h·d/f（交底书 E2），这两个字段只用于核对。
    ray_model_height: float = 0.0
    perspective_deviation_pct: float = 0.0
    edge_info: Optional[Dict] = None  # 边缘信息
    error_analysis: Optional[Dict] = None  # 误差分析
    class_name: str = "ship"          # 类别名称
    waterline_roi: Optional[Tuple[int, int, int, int]] = None # 水线搜索区域 (x1, y1, x2, y2)
    track_id: int = -1                # 目标追踪ID，用于时序滤波
    track_status: str = ''            # 航迹状态（tentative/confirmed/lost）
    smoothed_height: float = 0.0      # 时序平滑后的高度（米）
    segmentation_info: Optional[Dict] = None  # 分割精化信息（步骤 F1）
    mmsi: str = ''                    # 目标船 MMSI（统一标识）
    segmentation_mask: Optional[Any] = None  # 分割掩膜（np.ndarray，仅显示用）
    roi_index: int = -1               # 手动 ROI 的序号（-1 表示来自自动检测）
    roi_track_id: int = -1            # 该船在 ROI 内的局部航迹号（仅 ROI 检测有值）

