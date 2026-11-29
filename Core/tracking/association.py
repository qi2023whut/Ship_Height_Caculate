# Core/tracking/association.py
"""
数据关联（Data Association）

把当前帧的检测框与已有航迹一一对应起来。
核心是**匈牙利匹配**（Hungarian Algorithm / Kuhn-Munkres），
它求解的是"指派问题"：在所有可能的配对方案中，找出总代价最小的那一个，
而不是像贪心算法那样逐个挑最近的（贪心在密集目标下容易互相抢目标）。

代价矩阵综合两种度量：
- IoU（交并比）：衡量框的重叠程度，对尺度变化不敏感
- 中心距：衡量位置接近程度

再用 IoU 阈值和卡方门限做门控，把明显不可能的配对排除掉。
"""
import math
import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .types import TrackState

# 匈牙利算法求解器。scipy 是项目既有依赖；若万一缺失则退化为贪心匹配。
_warned = False        # scipy 告警只发一次（无论 scipy 是否可用都要有定义）

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover - 依赖缺失时的兜底
    _HAS_SCIPY = False

# 非法配对的代价（必须远大于任何正常代价，才能保证不被匈牙利算法选中）
INVALID_COST = 1e6

# 运动模型兜底匹配的惩罚：让"IoU 不达标但运动一致"的配对排在所有
# IoU 达标配对之后，同时仍小于 INVALID_COST
MOTION_FALLBACK_PENALTY = 0.5


def _warn_scipy_once() -> None:
    """scipy 缺失时只警告一次，避免每帧刷屏"""
    global _warned
    if not _warned:
        warnings.warn(
            "scipy 不可用，目标跟踪退化为贪心匹配（精度下降但不影响运行）",
            RuntimeWarning,
            stacklevel=2,
        )
        _warned = True


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """
    计算两个框的交并比（IoU）

    这是全项目**唯一**的 IoU 实现：
    ``iou_matrix`` 与跟踪器里的单框比较都调用它，避免两处公式不一致。

    :param box_a: 框 A (x1, y1, x2, y2)
    :param box_b: 框 B (x1, y1, x2, y2)
    :return: IoU ∈ [0, 1]；两框不相交时为 0.0
    """
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def iou_matrix(tracks: Sequence[Tuple[int, int, int, int]],
               dets: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
    """
    计算航迹框与检测框之间的 IoU 矩阵

    :param tracks: 航迹框列表 (x1, y1, x2, y2)
    :param dets: 检测框列表 (x1, y1, x2, y2)
    :return: 形状 (len(tracks), len(dets)) 的 IoU 矩阵
    """
    n, m = len(tracks), len(dets)
    matrix = np.zeros((n, m), dtype=np.float64)
    if n == 0 or m == 0:
        return matrix

    for i, t in enumerate(tracks):
        for j, d in enumerate(dets):
            matrix[i, j] = bbox_iou(t, d)
    return matrix


def center_distance_matrix(tracks: Sequence[Tuple[int, int, int, int]],
                           dets: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
    """
    计算航迹框与检测框之间的中心距矩阵（像素）

    :param tracks: 航迹框列表
    :param dets: 检测框列表
    :return: 形状 (len(tracks), len(dets)) 的距离矩阵
    """
    n, m = len(tracks), len(dets)
    matrix = np.zeros((n, m), dtype=np.float64)
    for i, t in enumerate(tracks):
        tcx = (t[0] + t[2]) / 2.0
        tcy = (t[1] + t[3]) / 2.0
        for j, d in enumerate(dets):
            dcx = (d[0] + d[2]) / 2.0
            dcy = (d[1] + d[3]) / 2.0
            matrix[i, j] = math.hypot(tcx - dcx, tcy - dcy)
    return matrix


def build_cost_matrix(tracks: Sequence[TrackState],
                       dets: Sequence[Tuple[int, int, int, int]],
                       iou_threshold: float = 0.3,
                       mahalanobis_threshold: Optional[float] = 9.4877,
                       use_mahalanobis: bool = True,
                       center_weight: float = 0.5,
                       kalman_map: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造关联代价矩阵

    代价 = (1 - IoU) * (1 - center_weight) + 归一化中心距 * center_weight

    门控规则（不满足的配对代价置为 INVALID_COST，仍保留在矩阵里，
    这样矩阵保持矩形，匈牙利算法才有唯一确定的解）：
    - 马氏距离超过卡方门限（观测量 4 维，χ²₄ 的 95% 分位 ≈ 9.4877）
    - IoU 低于 iou_threshold；
      但若卡尔曼运动模型认为该检测与航迹一致（马氏距离在门限内），
      仍允许匹配并加惩罚项 —— IoU 对**快速运动**和**尺度变化**过于敏感，
      只用 IoU 会在船速较大时断轨

    :param kalman_map: {track_id: BBoxKalmanFilter}，用于马氏距离门控
    :return: (代价矩阵, IoU 矩阵)
    """
    track_boxes = [t.bbox for t in tracks]
    ious = iou_matrix(track_boxes, dets)
    dists = center_distance_matrix(track_boxes, dets)

    n, m = ious.shape
    cost = np.full((n, m), INVALID_COST, dtype=np.float64)
    if n == 0 or m == 0:
        return cost, ious

    # 中心距归一化：用对角线尺度做基准，避免远近目标尺度差异影响
    scale = 1.0
    if len(tracks) and len(dets):
        diag = [math.hypot(t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1]) for t in tracks]
        scale = max(float(np.mean(diag)), 1.0)

    for i in range(n):
        for j in range(m):
            d2 = None
            if use_mahalanobis and mahalanobis_threshold is not None and kalman_map:
                kf = kalman_map.get(tracks[i].track_id)
                if kf is not None:
                    d2 = kf.mahalanobis_distance(dets[j])
                    if not math.isfinite(d2) or d2 > mahalanobis_threshold:
                        continue
            norm_dist = min(dists[i, j] / scale, 1.0)
            if ious[i, j] < iou_threshold:
                # IoU 不达标：仅当运动模型认可（马氏距离在门限内）时才匹配，
                # 并加惩罚项，保证优先级低于所有 IoU 达标的配对
                if d2 is None:
                    continue
                cost[i, j] = ((1.0 - ious[i, j]) * (1.0 - center_weight)
                              + norm_dist * center_weight + MOTION_FALLBACK_PENALTY)
                continue
            cost[i, j] = (1.0 - ious[i, j]) * (1.0 - center_weight) + norm_dist * center_weight

    return cost, ious


def _greedy_assign(cost: np.ndarray) -> List[Tuple[int, int]]:
    """贪心匹配兜底（scipy 不可用时）"""
    matches: List[Tuple[int, int]] = []
    work = cost.copy()
    n, m = work.shape
    used_rows, used_cols = set(), set()
    while True:
        best = None
        best_val = INVALID_COST
        for i in range(n):
            if i in used_rows:
                continue
            for j in range(m):
                if j in used_cols:
                    continue
                if work[i, j] < best_val:
                    best_val = work[i, j]
                    best = (i, j)
        if best is None or best_val >= INVALID_COST:
            break
        matches.append(best)
        used_rows.add(best[0])
        used_cols.add(best[1])
    return matches


def associate(tracks: Sequence[TrackState],
              dets: Sequence[Tuple[int, int, int, int]],
              iou_threshold: float = 0.3,
              mahalanobis_threshold: Optional[float] = 9.4877,
              use_mahalanobis: bool = True,
              center_weight: float = 0.5,
              kalman_map: Optional[dict] = None
              ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    数据关联：把检测框指派给航迹

    :param tracks: 已有航迹列表
    :param dets: 当前帧检测框列表
    :param iou_threshold: IoU 门限
    :param mahalanobis_threshold: 马氏距离卡方门限（None 表示不启用该门控）
    :param use_mahalanobis: 是否启用马氏距离门控
    :param center_weight: 中心距在代价中的权重（0~1，越大越看重位置）
    :return: (匹配对列表 [(track_idx, det_idx)], 未匹配航迹下标, 未匹配检测下标)
    """
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    cost, _ = build_cost_matrix(
        tracks, dets,
        iou_threshold=iou_threshold,
        mahalanobis_threshold=mahalanobis_threshold,
        use_mahalanobis=use_mahalanobis,
        center_weight=center_weight,
        kalman_map=kalman_map,
    )

    if _HAS_SCIPY:
        try:
            row_idx, col_idx = linear_sum_assignment(cost)
            matches = [(int(r), int(c)) for r, c in zip(row_idx, col_idx)
                       if cost[r, c] < INVALID_COST]
        except Exception:
            _warn_scipy_once()
            matches = _greedy_assign(cost)
    else:
        _warn_scipy_once()
        matches = _greedy_assign(cost)

    matched_tracks = {t for t, _ in matches}
    matched_dets = {d for _, d in matches}
    unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
    unmatched_dets = [j for j in range(len(dets)) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets
