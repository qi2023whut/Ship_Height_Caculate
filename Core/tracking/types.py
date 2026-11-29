# Core/tracking/types.py
"""
目标跟踪相关的数据类型

对应交底书步骤 B（目标检测）与 C（时序一致性）之间的衔接环节：
把逐帧独立的检测框关联成"同一条船"的连续航迹，
并对高度做时序滤波，降低单帧抖动带来的测高误差。
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class TrackStatus(str, Enum):
    """航迹状态枚举"""
    TENTATIVE = "tentative"   # 刚创建，确认次数不足，暂不作为稳定结果输出
    CONFIRMED = "confirmed"   # 已连续命中多次，视为可靠航迹
    LOST = "lost"             # 本帧漏检，靠卡尔曼预测维持
    REMOVED = "removed"       # 超出存活期限，等待清除


@dataclass
class TrackObservation:
    """
    单次观测记录（航迹与检测框的一次关联结果）

    持久化到数据库的 track_observations 表。
    """
    frame_index: int                       # 帧序号
    timestamp: str = ""                    # ISO-8601 时间戳
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # 检测框 (x1, y1, x2, y2)
    confidence: float = 0.0                # 检测置信度
    height: float = 0.0                    # 改正后高度（米）
    raw_height: float = 0.0                # 改正前高度（米）
    distance: float = 0.0                  # 使用的激光距离（米）
    is_predicted: bool = False             # True 表示这一帧没有真实检测，是卡尔曼预测


@dataclass
class TrackState:
    """
    航迹状态（一条船在时间轴上的完整状态）

    跟踪器为每条船维护一个 TrackState，
    track_id 在一个会话（视频/图片序列）内唯一且永不复用。
    """
    track_id: int                                   # 会话内唯一的航迹编号
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # 当前检测框
    confidence: float = 0.0                          # 当前置信度
    height: float = 0.0                              # 当前高度（米，改正后）
    raw_height: float = 0.0                          # 当前原始高度（米）
    distance: float = 0.0                            # 当前距离（米）
    frame_index: int = 0                             # 最近一次更新的帧序号
    status: TrackStatus = TrackStatus.TENTATIVE      # 当前状态
    hits: int = 1                                    # 累计命中检测的次数
    age: int = 1                                     # 创建以来的帧数
    time_since_update: int = 0                       # 距上次命中检测经过的帧数
    history: List[TrackObservation] = field(default_factory=list)  # 最近若干次观测
    smoothed_height: float = 0.0                     # 高度 EMA 平滑值（λ=0.6~0.8）

    # 帧序号 -> 历史长度上限，避免长视频内存无限增长
    MAX_HISTORY = 50

    def append_observation(self, observation: TrackObservation) -> None:
        """追加一条观测记录，并保持历史长度受限"""
        self.history.append(observation)
        if len(self.history) > self.MAX_HISTORY:
            del self.history[:len(self.history) - self.MAX_HISTORY]

    def to_dict(self) -> Dict:
        """转成普通字典，便于写库或传 UI"""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox,
            'confidence': self.confidence,
            'height': self.height,
            'raw_height': self.raw_height,
            'distance': self.distance,
            'frame_index': self.frame_index,
            'status': self.status.value,
            'hits': self.hits,
            'age': self.age,
            'time_since_update': self.time_since_update,
            'smoothed_height': self.smoothed_height,
            'history_len': len(self.history),
        }
