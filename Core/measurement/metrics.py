# Core/measurement/metrics.py
"""
测量精度指标引擎

这一层只做**纯计算**，不碰界面、不碰数据库，方便单测。

"精度"这件事在没有真值的时候是说不清楚的，所以这里**同时**给两类指标，
它们的适用范围和可信度完全不同，界面上也分开显示：

┌────────────────────┬──────────────────────────────────────────────┐
│ 指标               │ 含义与前提                                  │
├────────────────────┼──────────────────────────────────────────────┤
│ **时序抖动 jitter** │ 同一条船在连续帧上的高度波动（重复性）。      │
│                    │ **不需要真值**，任何一次测量都能算。          │
│                    │ 反映的是"同一艘船，量出来稳不稳"。           │
├────────────────────┼──────────────────────────────────────────────┤
│ **相对误差 rel_err**│ 与人工标注的**参考真值**比较。              │
│                    │ 需要有人给一个参考高度（现场尺量 / 证书值）。  │
│                    │ 反映的是"量得准不准"。                      │
└────────────────────┴──────────────────────────────────────────────┘

两者的**核心对比**是本模块的重点：改正前（raw）和改正后（corrected）分别算一遍，
用来回答"误差改正到底有没有用" —— 这正是开启改正后用户最关心的问题。

术语对照（计量学惯用）：
    准确度 accuracy  = 真值 - 测量的偏差（需要真值）
    精密度 precision = 重复测量的离散程度（不需要真值，即 jitter）
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

#: 时序抖动窗口长度（帧）。取 10 帧：既能压住单帧噪声，
#: 又不会把船真正在移动/变焦导致的缓慢变化算成"抖动"。
JITTER_WINDOW = 10

#: 相对误差的合格线（|相对误差| ≤ 该值判为合格）
REL_ERROR_PASS = 0.05          # 5%

#: "高一致度"阈值（第二十八轮需求2）
#:
#: 用户要求统计"相对误差在 1% 内的样本占**总检测数**的百分比"，
#: 改正前 / 改正后各算一套，并显示出来。
REL_ERROR_WITHIN = 0.01        # 1%

#: 抖动合格线（米）
JITTER_PASS = 0.30             # 0.3 m


# ----------------------------------------------------------------------
# 样本
# ----------------------------------------------------------------------
@dataclass
class MetricSample:
    """单次测量的指标样本

    字段与数据库 ``metric_samples`` 表一一对应。
    """
    session_id: str = ""
    detected_at: str = ""                # 本次**检测**发生的时刻（非船舶画面时间）
    source_type: str = "image"          # image / video
    source_path: str = ""
    track_uid: str = ""
    track_id: int = -1
    timestamp: str = ""
    frame_index: int = 0

    # 量测值
    raw_height: float = 0.0             # 改正前高度 (m)
    corrected_height: float = 0.0       # 改正后高度 (m)
    reference_height: float = 0.0       # 改正后口径的参考值 (m)，0 表示没有
    raw_reference_height: float = 0.0   # 改正前口径的参考值 (m)，0 表示没有
    distance: float = 0.0
    confidence: float = 0.0

    # 相对参考真值的误差（没有真值时为 None）
    abs_error: Optional[float] = None
    rel_error: Optional[float] = None
    raw_abs_error: Optional[float] = None
    raw_rel_error: Optional[float] = None

    # 时序抖动（不需要真值）
    jitter: Optional[float] = None
    raw_jitter: Optional[float] = None

    # 误差改正明细
    e1_edge: Optional[float] = None
    e2_attitude: Optional[float] = None
    e_total: Optional[float] = None
    correction_ratio: Optional[float] = None
    meters_per_pixel: Optional[float] = None

    # ---- 像素口径（第二十二轮新增）----
    #
    # 高度是"像素数 × d/f"换算出来的，误差既可能来自**换算**（米制），
    # 也可能来自**像素本身**（船框框歪了、分割把船顶切掉了）。
    # 只看米制误差会把"像素量本身就不稳定"这件事盖掉，
    # 因此这里把像素口径单独记一套：改正前 = 检测框像素高度，
    # 改正后 = 精化后上下边缘之差的像素高度。
    pixel_height: Optional[float] = None          # 改正后（精化后）像素高度
    raw_pixel_height: Optional[float] = None       # 改正前（检测框）像素高度
    pixel_reference_height: Optional[float] = None      # 改正后口径的参考像素值
    raw_pixel_reference_height: Optional[float] = None   # 改正前口径的参考像素值
    pixel_abs_error: Optional[float] = None
    pixel_rel_error: Optional[float] = None
    raw_pixel_abs_error: Optional[float] = None
    raw_pixel_rel_error: Optional[float] = None

    error_correction: int = 0           # 该样本是否开启了误差改正
    image_path: str = ""
    video_path: str = ""
    notes: str = ""

    def to_row(self) -> Dict[str, Any]:
        """转成数据库一行（字段名与 metric_samples 表一致）"""
        return {
            'session_id': self.session_id,
            'detected_at': self.detected_at,
            'source_type': self.source_type,
            'source_path': self.source_path,
            'track_uid': self.track_uid,
            'track_id': self.track_id,
            'timestamp': self.timestamp,
            'frame_index': self.frame_index,
            'raw_height': self.raw_height,
            'corrected_height': self.corrected_height,
            'reference_height': self.reference_height or None,
            'raw_reference_height': self.raw_reference_height or None,
            'distance': self.distance,
            'confidence': self.confidence,
            'abs_error': self.abs_error,
            'rel_error': self.rel_error,
            'raw_abs_error': self.raw_abs_error,
            'raw_rel_error': self.raw_rel_error,
            'jitter': self.jitter,
            'raw_jitter': self.raw_jitter,
            'e1_edge': self.e1_edge,
            'e2_attitude': self.e2_attitude,
            'e_total': self.e_total,
            'correction_ratio': self.correction_ratio,
            'meters_per_pixel': self.meters_per_pixel,
            'pixel_height': self.pixel_height,
            'raw_pixel_height': self.raw_pixel_height,
            'pixel_reference_height': self.pixel_reference_height,
            'raw_pixel_reference_height': self.raw_pixel_reference_height,
            'pixel_abs_error': self.pixel_abs_error,
            'pixel_rel_error': self.pixel_rel_error,
            'raw_pixel_abs_error': self.raw_pixel_abs_error,
            'raw_pixel_rel_error': self.raw_pixel_rel_error,
            'error_correction': int(self.error_correction),
            'image_path': self.image_path,
            'video_path': self.video_path,
            'notes': self.notes,
        }


def build_sample(ship: Any,
                 session_id: str = "",
                 detected_at: str = "",
                 source_type: str = "image",
                 source_path: str = "",
                 timestamp: str = "",
                 frame_index: int = 0,
                 track_uid: str = "",
                 reference_height: float = 0.0,
                 raw_reference_height: float = 0.0,
                 pixel_reference_height: float = 0.0,
                 raw_pixel_reference_height: float = 0.0,
                 error_correction: bool = False,
                 jitter: Optional[float] = None,
                 raw_jitter: Optional[float] = None) -> MetricSample:
    """
    由一条检测结果构造指标样本

    :param ship: :class:`Core.measurement.types.ShipDetectionResult`
    :param detected_at: 本次检测发生的时刻（与画面 OSD 时间无关）
    :param reference_height: **改正后口径**的参考值（0 / None 表示没有）
    :param raw_reference_height: **改正前口径**的参考值；
        0 表示与 ``reference_height`` 相同（手工填一个真值的情形）
    :param pixel_reference_height: **改正后口径**的参考像素值
    :param raw_pixel_reference_height: **改正前口径**的参考像素值
    :param error_correction: 本次测量是否开启了误差改正
    :param jitter: 时序抖动（由 :class:`MetricsCollector` 给出）
    """
    err = getattr(ship, 'error_analysis', None) or {}

    def _f(key, default=None):
        value = err.get(key, None)
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    raw = float(getattr(ship, 'raw_height', 0.0) or 0.0)
    corrected = float(getattr(ship, 'height', 0.0) or 0.0)

    # 像素口径：改正前 = 检测框像素高度，改正后 = 精化后像素高度。
    # 优先取检测结果上的专有字段；老数据（字段为 0）回落到
    # 误差分析 / 分割信息里的对应量。
    raw_pixel = getattr(ship, 'raw_pixel_height', None)
    if not raw_pixel:
        raw_pixel = _f('pixel_height_bbox')
        if not raw_pixel:
            seg_info = getattr(ship, 'segmentation_info', None) or {}
            raw_pixel = seg_info.get('bbox_height')
    final_pixel = getattr(ship, 'pixel_height', None)
    if not final_pixel:
        final_pixel = _f('pixel_height')
        if not final_pixel:
            seg_info = getattr(ship, 'segmentation_info', None) or {}
            final_pixel = seg_info.get('pixel_height')
    # 姿态改正是米制量，折算回像素后并进"改正后像素高度"，
    # 这样像素口径与米制口径对应的是**同一个**改正后结果。
    e2_px = _f('e2_attitude_px')
    if final_pixel is not None and e2_px:
        try:
            final_pixel = float(final_pixel) + e2_px
        except (TypeError, ValueError):
            pass

    def _px(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    sample = MetricSample(
        session_id=session_id or '',
        detected_at=detected_at or '',
        source_type=source_type or 'image',
        source_path=source_path or '',
        track_uid=track_uid or '',
        track_id=int(getattr(ship, 'track_id', -1) or -1),
        timestamp=timestamp or '',
        frame_index=int(frame_index or 0),
        raw_height=raw,
        corrected_height=corrected,
        reference_height=float(reference_height or 0.0),
        raw_reference_height=float(raw_reference_height or 0.0),
        distance=float(getattr(ship, 'used_distance', 0.0) or 0.0),
        confidence=float(getattr(ship, 'confidence', 0.0) or 0.0),
        jitter=jitter,
        raw_jitter=raw_jitter,
        e1_edge=_f('e1_edge'),
        e2_attitude=_f('e2_attitude'),
        e_total=_f('e_total'),
        correction_ratio=_f('correction_ratio'),
        meters_per_pixel=_f('meters_per_pixel'),
        pixel_height=_px(final_pixel),
        raw_pixel_height=_px(raw_pixel),
        pixel_reference_height=_px(pixel_reference_height) or None,
        raw_pixel_reference_height=_px(raw_pixel_reference_height) or None,
        error_correction=1 if error_correction else 0,
    )

    # 参考值存在时才算误差
    #
    # 改正前与改正后**各用各的参考值**：
    #   改正前的指标以"改正前 N 点平均值"为参考；
    #   改正后的指标以"改正后 N 点平均值"为参考。
    # 只给了一个参考值（手工填真值）时，两边都用它。
    ref = sample.reference_height
    raw_ref = sample.raw_reference_height or ref
    if ref and ref > 0 and corrected > 0:
        sample.abs_error = corrected - ref
        sample.rel_error = (corrected - ref) / ref
    if raw_ref and raw_ref > 0 and raw > 0:
        sample.raw_abs_error = raw - raw_ref
        sample.raw_rel_error = (raw - raw_ref) / raw_ref

    # 像素口径同理：改正前后各用各的参考像素值
    px_ref = sample.pixel_reference_height
    raw_px_ref = sample.raw_pixel_reference_height or px_ref
    if px_ref and px_ref > 0 and sample.pixel_height:
        sample.pixel_abs_error = sample.pixel_height - px_ref
        sample.pixel_rel_error = (sample.pixel_height - px_ref) / px_ref
    if raw_px_ref and raw_px_ref > 0 and sample.raw_pixel_height:
        sample.raw_pixel_abs_error = sample.raw_pixel_height - raw_px_ref
        sample.raw_pixel_rel_error = ((sample.raw_pixel_height - raw_px_ref)
                                      / raw_px_ref)

    return sample


# ----------------------------------------------------------------------
# 时序抖动收集
# ----------------------------------------------------------------------
class MetricsCollector:
    """
    按航迹维护滑动窗口，计算时序抖动

    抖动定义：当前高度相对**此前若干帧均值**的偏差。
    用"此前均值"而不是"含自身的均值"，否则偏差会被自身稀释一半。

    :param window: 窗口长度（帧）
    """

    def __init__(self, window: int = JITTER_WINDOW):
        self.window = max(2, int(window))
        self._corrected: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window))
        self._raw: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=self.window))

    def reset(self) -> None:
        """清空所有窗口（切换视频 / 换数据源时调用）"""
        self._corrected.clear()
        self._raw.clear()

    @staticmethod
    def _deviation(window: Deque[float], value: float) -> Optional[float]:
        """
        当前值相对窗口内**历史值**均值的偏差

        历史样本少于 3 个时返回 None（样本太少，统计意义不足）。
        """
        if len(window) < 3:
            return None
        mean = sum(window) / len(window)
        return value - mean

    def observe(self, key: str,
                corrected_height: float,
                raw_height: float = 0.0) -> Tuple[Optional[float], Optional[float]]:
        """
        登记一次测量并返回 (抖动, 原始抖动)

        :param key: 航迹标识（航迹号或航迹 uid）
        :param corrected_height: 改正后高度
        :param raw_height: 改正前高度
        """
        key = str(key or '_')
        jit = raw_jit = None

        if corrected_height and corrected_height > 0:
            hist = self._corrected[key]
            jit = self._deviation(hist, corrected_height)
            hist.append(corrected_height)

        if raw_height and raw_height > 0:
            hist_raw = self._raw[key]
            raw_jit = self._deviation(hist_raw, raw_height)
            hist_raw.append(raw_height)

        return jit, raw_jit


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
@dataclass
class AccuracySummary:
    """精度汇总"""
    sample_count: int = 0
    with_reference_count: int = 0

    # 准确度（需要参考真值）
    mean_abs_error: Optional[float] = None      # 平均绝对误差 (m)
    mean_rel_error: Optional[float] = None      # 平均相对误差
    rmse_abs_error: Optional[float] = None      # 均方根误差 (m)
    max_abs_error: Optional[float] = None       # 最大绝对误差 (m)
    max_rel_error: Optional[float] = None       # 最大相对误差
    p95_abs_error: Optional[float] = None       # 95% 分位绝对误差 (m)
    bias: Optional[float] = None                # 系统偏差 (m)

    # 改正前（用于对比）
    raw_mean_abs_error: Optional[float] = None
    raw_mean_rel_error: Optional[float] = None
    raw_rmse_abs_error: Optional[float] = None
    raw_max_abs_error: Optional[float] = None

    # 精密度（不需要真值）
    mean_jitter: Optional[float] = None         # 改正后抖动 (m)
    mean_raw_jitter: Optional[float] = None     # 改正前抖动 (m)

    # ---- 高一致度占比（第二十八轮需求2）--------------------------
    #
    # "相对误差在 1% 内的样本数 ÷ **总检测数**"。
    # 分母是样本总数（总检测数），不是"有参考值的样本数" ——
    # 用户问的就是"这些测量里有多少测得准"，用总检测数作分母才说得通。
    within_count: int = 0               # 改正后：|相对误差| ≤ 1% 的样本数
    within_rate: Optional[float] = None  # 改正后：占**总检测数**的百分比
    raw_within_count: int = 0           # 改正前：|相对误差| ≤ 1% 的样本数
    raw_within_rate: Optional[float] = None  # 改正前：占总检测数的百分比

    # 其它
    mean_raw_height: Optional[float] = None
    mean_corrected_height: Optional[float] = None
    mean_confidence: Optional[float] = None
    corrected_sample_count: int = 0             # 开启了误差改正的样本数

    @property
    def jitter_reduction(self) -> Optional[float]:
        """
        抖动改善比例（%）

        正值表示**改正后更稳**（抖动变小），这是误差改正有效性的直接证据。
        """
        if self.mean_jitter is None or self.mean_raw_jitter is None:
            return None
        if self.mean_raw_jitter <= 1e-9:
            return None
        return (self.mean_raw_jitter - self.mean_jitter) / self.mean_raw_jitter * 100.0

    @property
    def error_reduction(self) -> Optional[float]:
        """相对误差改善比例（%），正值表示改正后更准"""
        if self.mean_rel_error is None or self.raw_mean_rel_error is None:
            return None
        if abs(self.raw_mean_rel_error) <= 1e-9:
            return None
        return (abs(self.raw_mean_rel_error) - abs(self.mean_rel_error)) \
            / abs(self.raw_mean_rel_error) * 100.0

    @property
    def pass_rate(self) -> Optional[float]:
        """
        相对误差合格率（%）

        合格率 = |相对误差| ≤ 合格线（``REL_ERROR_PASS``）的样本占比。
        没有参考真值时返回 None（无法判定）。
        """
        if not self.with_reference_count:
            return None
        # 由 summarize() 填充（需要逐样本的误差，汇总里不保留原始列表）
        return getattr(self, '_pass_rate', None)

    def grade(self) -> Tuple[str, str]:
        """
        综合评级

        :return: (等级文字, 等级角色)  角色取 success / warning / danger
        """
        if self.sample_count <= 0:
            return "无数据", "secondary"
        # 有真值就按准确度评，没有真值就按精密度评
        if self.with_reference_count > 0 and self.mean_rel_error is not None:
            rate = abs(self.mean_rel_error)
            if rate <= REL_ERROR_PASS / 2:
                return "优", "success"
            if rate <= REL_ERROR_PASS:
                return "良", "success"
            if rate <= REL_ERROR_PASS * 2:
                return "合格", "warning"
            return "不合格", "danger"
        if self.mean_jitter is not None:
            if self.mean_jitter <= JITTER_PASS / 3:
                return "优", "success"
            if self.mean_jitter <= JITTER_PASS:
                return "良", "success"
            if self.mean_jitter <= JITTER_PASS * 2:
                return "合格", "warning"
            return "不合格", "danger"
        return "无有效指标", "secondary"


def _values(samples: Sequence[Any], key: str) -> List[float]:
    """从样本（dataclass 或 dict）里取某个字段的数值列表，跳过 None"""
    out: List[float] = []
    for s in samples:
        if isinstance(s, dict):
            v = s.get(key)
        else:
            v = getattr(s, key, None)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv):
            out.append(fv)
    return out


def _mean(values: Sequence[float]) -> Optional[float]:
    return (sum(values) / len(values)) if values else None


def _percentile(values: Sequence[float], q: float) -> Optional[float]:
    """线性插值分位数（q ∈ [0,1]）"""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1 - frac) + ordered[hi] * frac)


def summarize(samples: Sequence[Any]) -> AccuracySummary:
    """
    汇总一批样本的精度指标

    :param samples: :class:`MetricSample` 或数据库行（dict）
    :return: :class:`AccuracySummary`
    """
    summary = AccuracySummary(sample_count=len(samples))
    if not samples:
        return summary

    abs_err = [abs(v) for v in _values(samples, 'abs_error')]
    rel_err = _values(samples, 'rel_error')
    raw_abs_err = [abs(v) for v in _values(samples, 'raw_abs_error')]
    raw_rel_err = _values(samples, 'raw_rel_error')

    summary.with_reference_count = len(abs_err)
    summary.mean_abs_error = _mean(abs_err)
    summary.mean_rel_error = _mean(rel_err)
    summary.rmse_abs_error = (
        math.sqrt(sum(v * v for v in abs_err) / len(abs_err)) if abs_err else None)
    summary.max_abs_error = max(abs_err) if abs_err else None
    summary.max_rel_error = max((abs(v) for v in rel_err), default=None)
    summary.p95_abs_error = _percentile(abs_err, 0.95)
    summary.bias = _mean(_values(samples, 'abs_error'))

    summary.raw_mean_abs_error = _mean(raw_abs_err)
    summary.raw_mean_rel_error = _mean(raw_rel_err)
    summary.raw_rmse_abs_error = (
        math.sqrt(sum(v * v for v in raw_abs_err) / len(raw_abs_err))
        if raw_abs_err else None)
    summary.raw_max_abs_error = max(raw_abs_err) if raw_abs_err else None

    summary.mean_jitter = _mean([abs(v) for v in _values(samples, 'jitter')])
    summary.mean_raw_jitter = _mean([abs(v) for v in _values(samples, 'raw_jitter')])

    summary.mean_raw_height = _mean(_values(samples, 'raw_height'))
    summary.mean_corrected_height = _mean(_values(samples, 'corrected_height'))
    summary.mean_confidence = _mean(_values(samples, 'confidence'))

    corrected_flags = []
    for s in samples:
        v = s.get('error_correction') if isinstance(s, dict) \
            else getattr(s, 'error_correction', 0)
        try:
            corrected_flags.append(int(v or 0))
        except (TypeError, ValueError):
            corrected_flags.append(0)
    summary.corrected_sample_count = sum(corrected_flags)

    # 合格率：|相对误差| ≤ 合格线的样本占比
    if rel_err:
        ok = sum(1 for v in rel_err if abs(v) <= REL_ERROR_PASS)
        summary._pass_rate = ok / len(rel_err) * 100.0
    else:
        summary._pass_rate = None

    # ---- 高一致度占比（|相对误差| ≤ 1% 占**总检测数**的百分比）----
    share = within_tolerance_share(samples)
    summary.within_count = int(share['corrected_count'])
    summary.within_rate = share['corrected_rate']
    summary.raw_within_count = int(share['raw_count'])
    summary.raw_within_rate = share['raw_rate']

    return summary


def within_tolerance_share(samples: Sequence[Any],
                            threshold: float = REL_ERROR_WITHIN,
                            total: Optional[int] = None) -> Dict[str, Any]:
    """
    统计"相对误差在阈值内"的样本数与占比（第二十八轮需求2）

    口径（与用户要求一致）：

    * 分子 = |相对误差| ≤ ``threshold`` 的样本数（改正前 / 改正后各一套）；
    * 分母 = **总检测数**（样本总数），不是"有参考值的样本数"。

    没有参考值（因而没有任何相对误差）时，占比返回 ``None`` ——
    界面据此显示"--（需要参考真值）"，而不是报一个误导性的 0%。

    :param samples: 样本（dataclass 或 dict）
    :param threshold: 阈值（默认 1%）
    :param total: 分母（默认用样本总数）
    :return: ``{'total', 'corrected_count', 'corrected_rate',
                'raw_count', 'raw_rate', 'has_reference'}``
    """
    n = int(total) if total is not None else len(samples)
    rel = _values(samples, 'rel_error')
    raw_rel = _values(samples, 'raw_rel_error')
    corrected_count = sum(1 for v in rel if abs(v) <= threshold)
    raw_count = sum(1 for v in raw_rel if abs(v) <= threshold)
    return {
        'total': n,
        'corrected_count': corrected_count,
        'corrected_rate': (corrected_count / n * 100.0) if (n > 0 and rel) else None,
        'raw_count': raw_count,
        'raw_rate': (raw_count / n * 100.0) if (n > 0 and raw_rel) else None,
        'has_reference': bool(rel or raw_rel),
    }


def preview_within_tolerance_share(samples: Sequence[Any],
                                   count: int = 10,
                                   threshold: float = REL_ERROR_WITHIN
                                   ) -> Dict[str, Any]:
    """
    **只读预览**：样本还没有参考值时，用"前 N 次测量的平均值"当临时参考值，
    算出高一致度占比（|相对误差| ≤ ``threshold`` 占总检测数的百分比）。

    与 :meth:`RandomErrorCorrector` 无关、也**不写数据库** ——
    只是让"1% 内占比"在用户还没点「统计」之前也能看到，
    点「统计」之后界面改用真正写回样本的参考值（口径一致、结果相同）。

    改正前 / 改正后**各用各的参考值**（与「统计」按钮的口径相同）：
    改正前用"改正前 N 点平均值"，改正后用"改正后 N 点平均值"。

    :param samples: 样本
    :param count: 取前 N 次（默认 10，与界面默认值一致）
    :param threshold: 阈值（默认 1%）
    :return: 与 :func:`within_tolerance_share` 同构的字典
    """
    pool = list(samples)[:max(1, int(count))]
    corrected = [float(v) for v in _values(pool, 'corrected_height') if v > 0]
    raw = [float(v) for v in _values(pool, 'raw_height') if v > 0]
    if not corrected and not raw:
        return within_tolerance_share(samples, threshold)

    ref = (sum(corrected) / len(corrected)) if corrected else 0.0
    raw_ref = (sum(raw) / len(raw)) if raw else ref

    n = len(samples)
    corrected_ok = 0
    raw_ok = 0
    has_corrected = False
    has_raw = False
    for s in samples:
        c = _values([s], 'corrected_height')
        r = _values([s], 'raw_height')
        if c and ref > 0:
            has_corrected = True
            if abs((c[0] - ref) / ref) <= threshold:
                corrected_ok += 1
        if r and raw_ref > 0:
            has_raw = True
            if abs((r[0] - raw_ref) / raw_ref) <= threshold:
                raw_ok += 1

    return {
        'total': n,
        'corrected_count': corrected_ok,
        'corrected_rate': (corrected_ok / n * 100.0) if (n > 0 and has_corrected) else None,
        'raw_count': raw_ok,
        'raw_rate': (raw_ok / n * 100.0) if (n > 0 and has_raw) else None,
        'has_reference': bool(has_corrected or has_raw),
        'temporary': True,
        'reference': ref,
        'raw_reference': raw_ref,
    }


def group_by_track(samples: Sequence[Any]) -> List[Dict[str, Any]]:
    """
    按航迹分组汇总

    :return: 每条航迹一个 dict，含样本数、平均高度、平均相对误差、平均抖动等
    """
    buckets: Dict[str, List[Any]] = defaultdict(list)
    for s in samples:
        key = (s.get('track_uid') if isinstance(s, dict) else getattr(s, 'track_uid', '')) or ''
        buckets[str(key)].append(s)

    out: List[Dict[str, Any]] = []
    for key, group in buckets.items():
        sub = summarize(group)
        first = group[0]
        out.append({
            'track_uid': key,
            'track_id': (first.get('track_id') if isinstance(first, dict)
                         else getattr(first, 'track_id', -1)),
            'sample_count': len(group),
            'mean_height': sub.mean_corrected_height,
            'mean_raw_height': sub.mean_raw_height,
            'mean_rel_error': sub.mean_rel_error,
            'mean_abs_error': sub.mean_abs_error,
            'max_abs_error': sub.max_abs_error,
            'mean_jitter': sub.mean_jitter,
            'mean_raw_jitter': sub.mean_raw_jitter,
            'mean_confidence': sub.mean_confidence,
        })
    out.sort(key=lambda d: -int(d.get('sample_count') or 0))
    return out


def rel_error_pass_rate(samples: Sequence[Any],
                        threshold: float = REL_ERROR_PASS) -> Optional[float]:
    """
    相对误差合格率（%）

    :param threshold: 合格线（默认 5%）
    """
    rel = [abs(v) for v in _values(samples, 'rel_error')]
    if not rel:
        return None
    passed = sum(1 for v in rel if v <= threshold)
    return passed / len(rel) * 100.0
