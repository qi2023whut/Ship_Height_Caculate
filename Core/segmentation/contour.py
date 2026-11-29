# Core/segmentation/contour.py
"""
由分割掩膜提取轮廓并精化上下边缘

交底书步骤 F1 的收尾：有了精确掩膜，就能重新定位
- 上边缘（up）：掩膜在检测框水平范围内的最高点
- 下边缘（down）：掩膜与水线相交的位置（掩膜最低的若干行）
并由此得到 Δh_up / Δh_down。

边缘定位采用**真实轮廓范围（silhouette extent）**策略：
1. 逐行统计掩膜在检测框水平跨度内的像素数，得到"行宽剖面"；
2. 把行宽剖面切成若干**连续段**（run），一段就是一个结构（桅杆、船体…）；
3. 上边缘 = 第一个"可信段"的起始行，下边缘 = 最后一个"可信段"的结束行；
4. 结合边缘图（HED / Canny）做**行级证据加权**：
   候选行附近有强水平边缘 → 置信度高；没有边缘支持但掩膜连续 → 中等置信度。

为什么不再用"宽度分位数"：
旧实现在"宽度 ≥ 最大宽度 25%"的行里按宽度排序取 2%/98% 分位，
这样**细长的桅杆/上层建筑会被当成噪声整段丢掉**。
实测掩膜顶部在 y=407 处只有 12 px 宽（最大宽 675 px），
按旧逻辑得到的 y_top 是 482 —— 真实顶部丢了 75 px，测高直接偏大。
现在的做法是"轮廓范围"：只要一段连续的行有可信的宽度就认，
细桅杆因此能被保留。
"""
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# 行宽可信阈值（相对于最大行宽的比例）与绝对上下限
#
# 绝对下限取 8 px：既排掉 1~2 px 的噪点行，又排掉 6 px 宽的细桅杆；
# 绝对上限取 12 px：保证大船上"顶行只有 12 px 宽"的真实结构不会被误杀
# （实测某样例掩膜顶行 12 px、最大宽 675 px，若按 2% 阈值会被整段丢掉，
#   真实顶部少 75 px，测高直接偏大）。
_MIN_WIDTH_RATIO = 0.01      # 最大行宽的 1%
_MIN_WIDTH_ABS = 8           # 绝对下限（像素）
_MAX_WIDTH_ABS = 12          # 绝对上限（像素）
_RUN_MIN_LEN = 2            # 连续多少行才算一个"可信段"（排除单像素噪点）
_RUN_MIN_PEAK_RATIO = 0.005  # 可信段的最大宽度至少要达到最大行宽的 0.5%


def largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    """
    取掩膜中面积最大的连通块的外轮廓

    :param mask: uint8 掩膜（0/255）
    :return: Nx2 int32 轮廓点，未找到返回 None
    """
    if mask is None or mask.size == 0:
        return None

    binary = (mask > 0).astype(np.uint8)
    if not np.any(binary):
        return None

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 4.0:
        return None
    return largest.reshape(-1, 2).astype(np.int32)


def _row_profile(mask: np.ndarray, cx1: int, cx2: int) -> np.ndarray:
    """掩膜在检测框水平跨度内，每一行的前景像素数"""
    binary = (mask > 0).astype(np.uint8)
    roi = binary[:, cx1:cx2 + 1]
    return roi.sum(axis=1)


def _edge_row_counts(edge_map: np.ndarray, cx1: int, cx2: int) -> np.ndarray:
    """
    边缘图在检测框水平跨度内，每一行的边缘像素数

    注意：HED / 概率型边缘图的取值在 0~1 之间，
    直接 ``sum()`` 得到的是"概率之和"而不是"边缘像素个数"，
    后面拿它和"占船体宽度的比例"比较，量纲就错了。
    因此统一按阈值二值化后再计数。
    """
    if edge_map is None or edge_map.size == 0:
        return np.zeros(0, dtype=np.int64)
    e = edge_map[:, cx1:cx2 + 1]
    if e.dtype != np.uint8 or e.max() <= 1:
        # 浮点概率图：按 0.5 阈值二值化
        e = (e.astype(np.float32) > 0.5).astype(np.uint8)
    else:
        e = (e > 0).astype(np.uint8)
    return e.sum(axis=1)


def _row_runs(valid: np.ndarray) -> List[Tuple[int, int]]:
    """
    把布尔序列切成若干个"连续 True 段"

    :param valid: 布尔数组
    :return: [(start, end), ...]，闭区间
    """
    runs: List[Tuple[int, int]] = []
    idx = np.nonzero(valid)[0]
    if idx.size == 0:
        return runs
    start = int(idx[0])
    prev = start
    for cur in idx[1:]:
        cur = int(cur)
        if cur == prev + 1:
            prev = cur
            continue
        runs.append((start, prev))
        start = cur
        prev = cur
    runs.append((start, prev))
    return runs


def _silhouette_rows(widths: np.ndarray) -> Tuple[List[Tuple[int, int]], int]:
    """
    由行宽剖面找出"可信的轮廓段"

    判据（全部与内容相关，不用固定比例）：
    - 段的最小宽度：clamp(最大宽度×1%, 8, 12) px
      —— 8 px 下限排掉 1~2 px 的噪点行与 6 px 宽的细桅杆，
        12 px 上限保证大船上"顶行 12 px"的真实结构不被误杀；
    - 段长 ≥ 2 行：单像素噪声不算结构；
    - 段内最大宽度 ≥ max(最小宽度, 最大宽度×0.5%)：避免把一条细长的天线/水线当船体。

    :param widths: 每行的掩膜像素数
    :return: (可信段列表, 最小宽度阈值)
    """
    if widths.size == 0:
        return [], _MIN_WIDTH_ABS

    max_width = float(widths.max())
    if max_width <= 0:
        return [], _MIN_WIDTH_ABS

    min_width = min(max(_MIN_WIDTH_ABS, max_width * _MIN_WIDTH_RATIO),
                    _MAX_WIDTH_ABS)
    peak_min = max(min_width, max_width * _RUN_MIN_PEAK_RATIO)

    valid = widths >= min_width
    trusted: List[Tuple[int, int]] = []
    for start, end in _row_runs(valid):
        if end - start + 1 < _RUN_MIN_LEN:
            continue
        if float(widths[start:end + 1].max()) < peak_min:
            continue
        trusted.append((start, end))

    if not trusted:
        # 放宽：只要有连续 ≥2 行的掩膜就算
        for start, end in _row_runs(widths > 0):
            if end - start + 1 >= _RUN_MIN_LEN:
                trusted.append((start, end))
    if not trusted:
        rows = np.nonzero(widths > 0)[0]
        if rows.size:
            trusted.append((int(rows.min()), int(rows.max())))

    return trusted, int(round(min_width))


def _edge_evidence(edge_counts: Optional[np.ndarray],
                   row: int,
                   baseline: float,
                   window: int = 3) -> float:
    """
    某一行附近的"强水平边缘"证据强度（0~1）

    取候选行 ±window 行内边缘像素数的最大值，
    与该区域的噪声基线比较：明显高于基线才算有边缘支持。

    :param edge_counts: 每行边缘像素数
    :param row: 候选行
    :param baseline: 噪声基线（掩膜覆盖区域内边缘数的中位数）
    :param window: 上下搜索窗口（行）
    :return: 0~1 的证据强度
    """
    if edge_counts is None or edge_counts.size == 0:
        return 0.0
    h = edge_counts.size
    lo = max(0, row - window)
    hi = min(h - 1, row + window)
    if hi < lo:
        return 0.0
    peak = float(edge_counts[lo:hi + 1].max())
    if peak <= baseline:
        return 0.0
    return float(np.clip((peak - baseline) / max(baseline, 1.0), 0.0, 1.0))


def refine_edges_from_mask(mask: np.ndarray,
                           bbox: Tuple[int, int, int, int],
                           top_percentile: float = 2.0,
                           bottom_percentile: float = 98.0,
                           edge_map: Optional[np.ndarray] = None,
                           edge_tolerance: int = 12) -> Tuple[Optional[int], Optional[int], float, float]:
    """
    由掩膜精化上下边缘（基于真实轮廓范围）

    - 上边缘：轮廓范围里**最靠上的可信段**的起始行
    - 下边缘：轮廓范围里**最靠下的可信段**的结束行

    置信度由两部分组成：
    - 掩膜连续性（可信段）—— 基础置信度 0.5
    - 边缘证据（候选行附近是否有强水平边缘）—— 最多再加 0.5

    :param mask: uint8 掩膜
    :param bbox: 原检测框 (x1, y1, x2, y2)
    :param top_percentile: 保留参数（兼容旧调用方，新算法不再用分位数）
    :param bottom_percentile: 保留参数（兼容旧调用方，新算法不再用分位数）
    :param edge_map: HED / Canny 边缘先验，None 表示只用掩膜
    :param edge_tolerance: 边缘证据的搜索窗口（行）
    :return: (y_top, y_bottom, top_confidence, bottom_confidence)
    """
    if mask is None or mask.size == 0:
        return None, None, 0.0, 0.0

    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = mask.shape[:2]

    # 水平范围：限制在检测框内，但留一点容差
    # （检测框可能比掩膜略窄，差几个像素就会把桅杆切掉）
    tol = max(4, int(round(0.02 * max(x2 - x1, 1))))
    cx1 = max(0, x1 - tol)
    cx2 = min(w - 1, x2 + tol)
    if cx2 <= cx1:
        cx1, cx2 = 0, w - 1

    widths = _row_profile(mask, cx1, cx2)

    # 竖直方向只允许在检测框附近搜索（上下各留一段余量）。
    # 掩膜可能渗出到船体之外（GrabCut 尾流、邻船），
    # 不限制竖直范围时 y_top / y_bottom 会跑到框外，把高度算大。
    band = max(24, int(round(0.15 * max(y2 - y1, 1))))
    ry1 = max(0, y1 - band)
    ry2 = min(h - 1, y2 + band)
    if ry2 > ry1:
        widths = widths.copy()
        widths[:ry1] = 0
        widths[ry2 + 1:] = 0

    if not np.any(widths > 0):
        return None, None, 0.0, 0.0

    trusted, _min_width = _silhouette_rows(widths)
    if not trusted:
        return None, None, 0.0, 0.0

    y_top = int(trusted[0][0])
    y_bottom = int(trusted[-1][1])

    # ---- 边缘证据加权 ----
    top_conf = 0.5
    bot_conf = 0.5
    if edge_map is not None and edge_map.size:
        counts = _edge_row_counts(edge_map, cx1, cx2)
        if counts.size == mask.shape[0]:
            covered = counts[widths > 0]
            baseline = float(np.median(covered)) if covered.size >= 3 else \
                float(np.median(counts)) if counts.size else 0.0
            window = max(1, int(edge_tolerance) // 4)
            top_ev = _edge_evidence(counts, y_top, baseline, window)
            bot_ev = _edge_evidence(counts, y_bottom, baseline, window)
            top_conf = float(np.clip(0.5 + 0.5 * top_ev, 0.0, 1.0))
            bot_conf = float(np.clip(0.5 + 0.5 * bot_ev, 0.0, 1.0))

    if y_bottom <= y_top:
        return None, None, 0.0, 0.0

    return y_top, y_bottom, top_conf, bot_conf


def trim_mask_to_edges(mask: np.ndarray,
                       y_top: Optional[int],
                       y_bottom: Optional[int]) -> np.ndarray:
    """
    把掩膜裁剪到精化后的上下边缘之间

    去掉掩膜在船体上下的渗出部分，让掩膜与精化边缘保持一致。
    """
    if mask is None or mask.size == 0 or y_top is None or y_bottom is None:
        return mask

    out = mask.copy()
    h = out.shape[0]
    if y_top > 0:
        out[:y_top, :] = 0
    if y_bottom + 1 < h:
        out[y_bottom + 1:, :] = 0
    return out


def edge_error_correction(mask: np.ndarray,
                          bbox: Tuple[int, int, int, int],
                          top_percentile: float = 2.0,
                          bottom_percentile: float = 98.0,
                          edge_map: Optional[np.ndarray] = None,
                          y_top: Optional[int] = None,
                          y_bottom: Optional[int] = None) -> Dict[str, float]:
    """
    计算边缘误差改正量

    符号约定（与 SegmentationResult 一致）：
    - delta_h_up   = y_top      - bbox_top    （负 = 真实顶比框顶高）
    - delta_h_down = bbox_bottom - y_bottom   （正 = 真实底比框底高）
    - 改正后像素高度：h_true = h_bbox - (delta_h_up + delta_h_down)

    :return: 含 delta_h_up / delta_h_down / delta_h_edge / pixel_height 的字典
    """
    result: Dict[str, float] = {
        'delta_h_up': 0.0,
        'delta_h_down': 0.0,
        'delta_h_edge': 0.0,
        'pixel_height': 0.0,
        'top_confidence': 0.0,
        'bottom_confidence': 0.0,
        'y_top': 0.0,
        'y_bottom': 0.0,
    }

    # 调用方若已给出精化后的上下边缘，直接采用。
    #
    # 关键：掩膜在调用本函数之前可能已经被 ``trim_mask_to_edges`` 裁到边缘处，
    # 此时再对裁剪后的掩膜重新做一次边缘提取，得到的是**另一组**边缘，
    # 于是 delta_h_up / delta_h_down 与上报的 y_top / y_bottom 对不上，
    # 改正量也就对不上。传入已知的边缘可以杜绝这种不一致。
    if y_top is None or y_bottom is None:
        y_top, y_bottom, top_conf, bot_conf = refine_edges_from_mask(
            mask, bbox, top_percentile, bottom_percentile, edge_map=edge_map)
        if y_top is None or y_bottom is None:
            return result
    else:
        top_conf = 1.0
        bot_conf = 1.0

    bbox_top = int(bbox[1])
    bbox_bottom = int(bbox[3])

    delta_up = float(y_top - bbox_top)
    delta_down = float(bbox_bottom - y_bottom)

    result['delta_h_up'] = delta_up
    result['delta_h_down'] = delta_down
    result['delta_h_edge'] = delta_up + delta_down
    result['pixel_height'] = float(y_bottom - y_top)
    result['top_confidence'] = float(top_conf)
    result['bottom_confidence'] = float(bot_conf)
    result['y_top'] = float(y_top)
    result['y_bottom'] = float(y_bottom)
    return result
