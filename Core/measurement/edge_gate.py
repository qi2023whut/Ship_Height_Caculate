# Core/measurement/edge_gate.py
"""
逐航迹的边缘/像素高度时序稳定性闸门（第二十六轮新增）

背景
----
第二十六轮的三组对照实验暴露出同一个结构性问题：

    A 组（水线检测 + 光流法）  → 改正后曲线毛刺密集、上下剧烈震荡
    B 组（不启用水线检测）    → 曲线平滑，但偶发"高度直接归零、像素值突变"
    C 组（水线检测 + 基础边缘）→ 仍有明显向下尖刺跳变

根因不在"某个算法的精度"，而在于**逐帧独立的下边缘取值**：
每一帧都从"光流水线 / 密度塌陷 / 分割掩膜"里挑一个当帧最优值，
而这些判据在水面反光、浪花遮挡时**帧与帧之间可以差出十几像素**。
这种逐帧独立的极值选择，等价于在时序曲线上叠加了一个高频噪声源，
再叠加 1/cosθ 的姿态抖动，最终就是"A 组最毛刺"。

闸门的做法
----------
对**每条航迹**维护一条"最近若干帧被采信过的值"的历史，
用"中位数 + MAD"给出稳健容差：

    容差 = max(绝对容差, k · 1.4826 · MAD)

- 候选值与历史中位数的偏差在容差内 → **采信**，写进历史；
- 超出容差 → **判为离群**，换下一个候选（下边缘：分割底 → 检测框底）；
- 所有候选都离群 → **保持上一次采信的值**（而不是让曲线跳过去）。

这样"单帧失效"（B 组症状）与"逐帧抖动"（A/C 组症状）都被压在同一个机制里：
**宁可短暂沿用上一次的稳定值，也不让高度序列出现毛刺**。
"""
from collections import deque
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ['EdgeStabilityGate', 'GateDecision']


class GateDecision:
    """一次闸门判定的结果"""

    __slots__ = ('value', 'source', 'held', 'reason', 'deviation', 'tolerance',
                 'accepted_source')

    def __init__(self, value: float, source: str, held: bool = False,
                 reason: str = '', deviation: float = 0.0,
                 tolerance: float = 0.0, accepted_source: str = ''):
        self.value = value
        self.source = source
        self.held = held
        self.reason = reason
        self.deviation = deviation
        self.tolerance = tolerance
        self.accepted_source = accepted_source or source

    def as_dict(self) -> Dict:
        return {
            'value': self.value,
            'source': self.source,
            'held': self.held,
            'reason': self.reason,
            'deviation': self.deviation,
            'tolerance': self.tolerance,
            'accepted_source': self.accepted_source,
        }

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f'GateDecision(value={self.value:.1f}, source={self.source!r}, '
                f'held={self.held}, reason={self.reason!r})')


class EdgeStabilityGate:
    """逐航迹的时序稳定性闸门（离群拒绝 + 保持上次有效值）"""

    #: 历史窗口长度（帧）
    #:
    #: 第二十八轮（需求3）：8 → 12。用户反馈"滑动窗口滤波的窗口是不是
    #: 设得太小了"—— 窗口越长，"中位数 + MAD"估出的稳健基线越稳，
    #: 逐帧抖动被判为离群的概率越高，曲线上的毛刺也就越少。
    #: 代价是**跟随真实变化**变慢一点点，但闸门本身有
    #: ``FORCE_RESYNC_HOLDS`` 兜底（连续离群会强制重新同步），
    #: 不会把输出冻死。
    DEFAULT_HISTORY_SIZE = 12
    #: 绝对容差下限（像素）
    DEFAULT_ABS_TOLERANCE = 6.0
    #: 容差的绝对上限（像素）—— 框很大时也不能无限放宽
    DEFAULT_MAX_TOLERANCE = 30.0
    #: 容差相对框高的比例
    TOLERANCE_BOX_RATIO = 0.06
    #: 稳健 z 分数的倍数（1.4826·MAD）
    DEFAULT_MAD_K = 4.0
    #: 少于该样本数时不做离群判定（样本不足，MAD 不可靠）
    MIN_SAMPLES = 3
    #: 连续"保持上次有效值"达到该次数后，**强制重新同步**（第二十七轮）
    #:
    #: 原来"所有候选都离群 → 保持上次有效值"是**无限期**的：
    #: 一旦连续几帧被判离群，输出就永久冻结在旧值上 ——
    #: 用户反馈的"只有前几个样本高度数值在变，后面就数值不变了"就是它。
    #: 现在连续保持达到该次数后改为**采信当前值**（重新同步），
    #: 既压住了单帧毛刺，又不会永久冻结。
    FORCE_RESYNC_HOLDS = 3

    def __init__(self,
                 history_size: int = DEFAULT_HISTORY_SIZE,
                 abs_tolerance: float = DEFAULT_ABS_TOLERANCE,
                 max_tolerance: float = DEFAULT_MAX_TOLERANCE,
                 mad_k: float = DEFAULT_MAD_K,
                 min_samples: int = MIN_SAMPLES):
        self.history_size = max(2, int(history_size))
        self.abs_tolerance = float(abs_tolerance)
        self.max_tolerance = float(max_tolerance)
        self.mad_k = float(mad_k)
        self.min_samples = max(2, int(min_samples))

        # 航迹号 → (最近若干帧的采信值, 最近一次采信值, 最近一次采信来源)
        #
        # **下边缘**与**像素高度**各有一路历史：两者量纲不同、
        # 波动特性也不同（下边缘是行号，像素高度是高度差），
        # 混在一起会让判定互相污染。
        self._history: Dict[int, Deque[float]] = {}
        self._last_value: Dict[int, float] = {}
        self._last_source: Dict[int, str] = {}
        self._value_history: Dict[int, Deque[float]] = {}
        self._last_measure: Dict[int, float] = {}
        # 第二十七轮：连续"保持上次有效值"的计数（用于强制重新同步）
        self._consec_holds: Dict[int, int] = {}
        # 诊断计数
        self.rejected_count = 0
        self.held_count = 0

    # ------------------------------------------------------------------
    def reset(self, track_id: Optional[int] = None) -> None:
        """清空闸门状态（不传 track_id 则全清）"""
        if track_id is None:
            self._history.clear()
            self._last_value.clear()
            self._last_source.clear()
            self._value_history.clear()
            self._last_measure.clear()
            self._consec_holds.clear()
        else:
            self._history.pop(track_id, None)
            self._last_value.pop(track_id, None)
            self._last_source.pop(track_id, None)
            self._value_history.pop(track_id, None)
            self._last_measure.pop(track_id, None)
            self._consec_holds.pop(track_id, None)

    # ------------------------------------------------------------------
    def _tolerance(self, box_height: Optional[float]) -> float:
        """按框高缩放的容差（绝对容差与框高比例取大者，再封顶）"""
        tol = self.abs_tolerance
        if box_height:
            tol = max(tol, self.TOLERANCE_BOX_RATIO * float(box_height))
        return min(tol, self.max_tolerance)

    def _robust_tolerance(self, values: Sequence[float],
                          box_height: Optional[float]) -> Tuple[float, float]:
        """稳健容差 = max(基础容差, k·1.4826·MAD)；同时返回历史中位数"""
        arr = np.asarray(list(values), dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        base = self._tolerance(box_height)
        robust = max(base, self.mad_k * 1.4826 * mad)
        return min(robust, self.max_tolerance * 2.0), med

    # ------------------------------------------------------------------
    def filter_bottom(self,
                      track_id: int,
                      candidates: Sequence[Tuple[Optional[int], str]],
                      box_height: Optional[float] = None,
                      ) -> GateDecision:
        """
        下边缘闸门：按优先级挑一个**稳定**的下边缘

        :param track_id: 航迹号（<=0 表示不跟踪，直接取第一个候选）
        :param candidates: ``[(y, 来源名), ...]``，按优先级排列；
            ``y`` 为 None 的候选会被跳过
        :param box_height: 检测框高度（像素），用于按比例缩放容差
        :return: :class:`GateDecision`
        """
        cands = [(y, s) for (y, s) in candidates if y is not None]
        if not cands:
            return GateDecision(0.0, 'none', reason='没有候选下边缘')
        if not track_id or track_id <= 0:
            y, src = cands[0]
            return GateDecision(float(y), src, reason='未跟踪航迹，直接采用首个候选')

        hist = self._history.get(track_id)
        if hist is None:
            hist = deque(maxlen=self.history_size)
            self._history[track_id] = hist

        if len(hist) < self.min_samples:
            # 样本不足：先按第一个候选采信，等历史攒够再开始判定
            y, src = cands[0]
            self._commit(track_id, y, src, hist)
            return GateDecision(float(y), src, reason='历史样本不足，直接采信')

        tol, med = self._robust_tolerance(hist, box_height)
        for y, src in cands:
            deviation = abs(float(y) - med)
            if deviation <= tol:
                self._commit(track_id, y, src, hist)
                return GateDecision(float(y), src, deviation=deviation,
                                    tolerance=tol, reason='通过时序稳定性检查')
            self.rejected_count += 1

        # 所有候选都离群 → 保持上一次采信的值
        last = self._last_value.get(track_id)
        if last is None:
            y, src = cands[-1]
            self._commit(track_id, y, src, hist)
            return GateDecision(float(y), src, reason='历史为空，保守采用末位候选')
        holds = self._consec_holds.get(track_id, 0) + 1
        self._consec_holds[track_id] = holds
        if holds >= self.FORCE_RESYNC_HOLDS:
            # 第二十七轮：连续保持达到上限 → **强制重新同步**，
            # 避免"所有候选都离群"时输出被永久冻结。
            y, src = cands[0]
            self._commit(track_id, y, src, hist)
            self._consec_holds[track_id] = 0
            self.held_count += 1
            return GateDecision(float(y), src,
                                reason=f'连续 {holds} 次保持未采信，强制重新同步',
                                deviation=abs(float(y) - med), tolerance=tol,
                                accepted_source=src)
        self.held_count += 1
        return GateDecision(float(last), self._last_source.get(track_id, 'held'),
                            held=True, reason='所有候选均判为离群，保持上次有效值',
                            deviation=abs(float(cands[0][0]) - med), tolerance=tol,
                            accepted_source=self._last_source.get(track_id, ''))

    # ------------------------------------------------------------------
    def filter_value(self,
                     track_id: int,
                     value: float,
                     box_height: Optional[float] = None,
                     ) -> GateDecision:
        """
        标量闸门（用于像素高度）

        :param track_id: 航迹号
        :param value: 本次测得的像素高度
        :param box_height: 检测框高度（像素）
        :return: :class:`GateDecision`（``held=True`` 表示沿用上次有效值）
        """
        if not track_id or track_id <= 0:
            return GateDecision(float(value), 'raw', reason='未跟踪航迹，直接采用')

        hist = self._value_history.get(track_id)
        if hist is None:
            hist = deque(maxlen=self.history_size)
            self._value_history[track_id] = hist

        if len(hist) < self.min_samples:
            self._commit_value(track_id, value, hist)
            return GateDecision(float(value), 'raw', reason='历史样本不足，直接采信')

        tol, med = self._robust_tolerance(hist, box_height)
        deviation = abs(float(value) - med)
        if deviation <= tol:
            self._commit_value(track_id, value, hist)
            return GateDecision(float(value), 'raw', deviation=deviation,
                                tolerance=tol, reason='通过时序稳定性检查')
        self.rejected_count += 1
        last = self._last_measure.get(track_id)
        if last is None:
            self._commit_value(track_id, value, hist)
            return GateDecision(float(value), 'raw', reason='历史为空，直接采信')
        holds = self._consec_holds.get(track_id, 0) + 1
        self._consec_holds[track_id] = holds
        if holds >= self.FORCE_RESYNC_HOLDS:
            # 第二十七轮：连续保持达到上限 → 强制重新同步（防永久冻结）
            self._commit_value(track_id, value, hist)
            self._consec_holds[track_id] = 0
            self.held_count += 1
            return GateDecision(float(value), 'raw',
                                reason=f'连续 {holds} 次保持未采信，强制重新同步',
                                deviation=deviation, tolerance=tol,
                                accepted_source='raw')
        self.held_count += 1
        return GateDecision(float(last), 'held', held=True,
                            reason='像素高度判为离群，保持上次有效值',
                            deviation=deviation, tolerance=tol,
                            accepted_source='raw')

    # ------------------------------------------------------------------
    def _commit(self, track_id: int, value, source: str,
                hist: Deque[float]) -> None:
        """把采信值写入历史"""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        hist.append(v)
        self._last_value[track_id] = v
        self._last_source[track_id] = source
        self._consec_holds[track_id] = 0

    def _commit_value(self, track_id: int, value, hist: Deque[float]) -> None:
        """把采信的标量（像素高度）写入历史"""
        try:
            v = float(value)
        except (TypeError, ValueError):
            return
        hist.append(v)
        self._last_measure[track_id] = v
        self._consec_holds[track_id] = 0

    # ------------------------------------------------------------------
    def get_state(self, track_id: int) -> Dict:
        """取某条航迹的闸门状态（调试 / 界面展示用）"""
        hist = self._history.get(track_id)
        vhist = self._value_history.get(track_id)
        return {
            'track_id': int(track_id),
            'samples': len(hist) if hist else 0,
            'last_value': self._last_value.get(track_id),
            'last_source': self._last_source.get(track_id),
            'value_samples': len(vhist) if vhist else 0,
            'last_measure': self._last_measure.get(track_id),
        }

    @property
    def stats(self) -> Dict:
        """全局诊断计数"""
        return {
            'rejected': int(self.rejected_count),
            'held': int(self.held_count),
            'tracks': len(self._history),
        }
