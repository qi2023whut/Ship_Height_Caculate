# Core/tracking/signal_filters.py
"""
主流信号处理滤波器（第三十轮新增：需求2「高度计算稳定性」）

背景
----
第三十轮用户反馈：

    "高度计算还是不太稳定；请再改善；这个一定要实现，
     可以看看主流的方法有哪些优化方法，给用上"

这一轮把学界与工程界在**时序测高**上真正在用的方法补进链路。
每个方法对应一类明确的病因，不是"再加一层平均"：

======================  ==========================  ======================
方法                    解决的病因                 所在阶段
======================  ==========================  ======================
Hampel 滤波器           单帧尖刺（离群点）        随机误差改正
局部线性趋势 (WLS)      阶梯状曲线 + 滤波滞后      随机误差改正
稳健中位数窗            逐帧极值抖动（原有）      随机误差改正
判据迟滞（施密特触发）  两套水线判据来回抢         水线融合
亚像素保留              整行量化噪声              水线 → 像素高度
距离稳健平滑            距离抖动 1:1 放大到高度    测距 → 测高
======================  ==========================  ======================

第三十一轮（需求2「高度稳定性更差了」）追加
--------------------------------------------
第三十轮把链路改成"稳健中位数窗 → Hampel → 局部线性"，实测**更不稳定**，
病因已定位（见 ``RobustHeightFilter`` 的类 docstring）：

* **Hampel 吃的是"已经平滑过的阶梯序列"** —— 阶梯序列的 MAD ≈ 0，
  容差退化到下限，于是**任何真实的台阶变化都被判成离群**，
  先被"顶"住 ``sustain_frames`` 帧，再被直接采信 → 曲线上出现
  "先冻住、再跳一下"，这正是用户看到的"更差了"；
* **稳健中位数窗的滞后**与后面的局部线性叠加，总滞后接近半个窗口；
* 任何**硬性限幅**都会在真实台阶处制造可见的"追赶"痕迹。

于是本轮把链路换成（见 :class:`RobustHeightFilter`）::

    原始高度 → Hampel(看**原始**信号) → 稳健局部线性(两遍 Theil–Sen)
             → 滑动中位数(3) → 自适应限速

并新增两个滤波器：

======================  ==========================  ======================
方法                    解决的病因                 所在阶段
======================  ==========================  ======================
稳健局部线性趋势        阶梯 + 离群混合的窗口      随机误差改正
自适应限速              残余单帧跳变              随机误差改正
======================  ==========================  ======================

关于"为什么不用卡尔曼"
----------------------
链路里已经有一维常速卡尔曼（``Core/tracking/scalar_kalman.py``）。
它常速模型把**持续偏差**当成速度，历史上造成过"高度一路爬升"
（第二十九轮已修：推算值不再喂回卡尔曼）。
本模块刻意采用**无状态模型**（只依赖最近窗口）：

* 没有速度状态 → 不存在"把偏差积分成速度"的正反馈；
* 斜率只用于把中位数窗的阶梯连成直线，并且被限幅；
* 窗口一滑就忘 → 判据真的变了能较快跟上。

两个模块的分工
--------------
``HampelFilter``
    **替换**语义：离群点被局部中位数顶替，序列连续。
    与 ``RandomErrorCorrector`` 的"拒绝"语义互补 ——
    拒绝会让连续离群把输出冻住，随后强制重同步时**跳变**；
    替换不会冻结也不会跳。
``LocalLinearTrend``
    把中位数窗输出的**阶梯**连成直线，并比中位数窗**滞后更小**。
"""
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    'HampelFilter',
    'LocalLinearTrend',
    'RobustTrendFilter',
    'MedianWindowFilter',
    'RobustLocalLinearTrend',
    'AdaptiveSlewLimiter',
    'RobustHeightFilter',
]


# ============================================================================
# 1. Hampel 滤波器
# ============================================================================
class HampelFilter:
    """
    Hampel 滤波器：运行中位数 + MAD 的离群点**替换**

    经典定义（Hampel et al., 1974）：对样本 ``x[i]`` 取其邻域窗口的
    中位数 ``med`` 与 MAD，若::

        |x[i] − med| > n_sigma · 1.4826 · MAD

    则判为离群，用 ``med`` 顶替之。

    两个工程要点
    ------------
    1. **窗口保存原始值**，不保存替换值。
       若窗口保存替换值，真实台阶变化（船真的变高了）会被
       "顶回"旧中位数，永远跟不上 —— 那是比毛刺更糟的失真。
    2. **MAD 为 0 时必须有下限**（``scale_floor``）。
       窗口内取值完全相同时 MAD = 0，纯数学上的容差是 0，
       于是任何一个微小变化都被判成离群 → 序列被顶死在旧值上。
       这里给容差一个物理下限（由调用方按"一个像素对应多少米"给出）。

    持续偏离的处理（``sustain_frames``）
    ------------------------------------
    离群点分两类，处理方式相反：

    * **孤立毛刺**（只持续 1~2 帧）→ 用局部中位数**顶替**，
      序列保持连续，既不冻结也不跳变；
    * **持续偏离**（连续 ``sustain_frames`` 帧都在同一侧）→ 这是
      **真实的台阶变化**（船真的变高了），必须**直接采信**，
      否则真实变化会被旧中位数顶住，等窗口慢慢"换血"才跟上，
      滞后接近半个窗口 —— 那正是"高度跟不上真实变化"的成因。
    """

    def __init__(self,
                 window: int = 7,
                 n_sigma: float = 3.0,
                 scale_floor: float = 0.0,
                 min_samples: int = 3,
                 min_relative: float = 1e-3,
                 sustain_frames: int = 3):
        self.window = max(3, int(window))
        self.n_sigma = float(n_sigma)
        self.scale_floor = float(scale_floor)
        self.min_samples = max(2, int(min_samples))
        #: 相对下限：容差至少是量值的 ``min_relative`` 倍。
        #: 没有它，窗口取值完全相同时（MAD = 0）容差退化成 0，
        #: 任何偏离都被判成离群 → 序列被"顶死"在旧值上。
        self.min_relative = float(min_relative)
        #: **连续**离群多少次后改判为"真实台阶变化"（而不是毛刺）。
        #: 单帧毛刺 → 用局部中位数顶替（序列连续）；
        #: 连续多帧都在同一侧 → 是真的变了，直接采信（否则真实变化
        #: 会被"顶"在旧值上，等窗口慢慢换血才跟上，滞后半个窗口）。
        self.sustain_frames = max(1, int(sustain_frames))
        self._buffers: Dict[Any, Deque[float]] = {}
        self._last: Dict[Any, float] = {}
        #: key → 连续离群计数
        self._streaks: Dict[Any, int] = {}
        self.outlier_count = 0
        self.sustained_count = 0

    # ------------------------------------------------------------------
    def _buffer(self, key: Any) -> Deque[float]:
        buf = self._buffers.get(key)
        if buf is None:
            buf = deque(maxlen=self.window)
            self._buffers[key] = buf
        return buf

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None,
               scale_floor: Optional[float] = None) -> Tuple[float, bool]:
        """
        送入一个样本，返回 ``(滤波后的值, 是否被判定为离群)``

        :param value: 原始样本
        :param key: 序列键（航迹号）。不同键各有一路窗口，互不污染
        :param scale_floor: 本次使用的容差下限（覆盖构造时的取值）
        :return: ``(滤波值, is_outlier)``
        """
        try:
            v = float(value)
        except (TypeError, ValueError):
            return (float(value) if isinstance(value, (int, float)) else 0.0), False

        buf = self._buffer(key)
        floor = self.scale_floor if scale_floor is None else float(scale_floor)

        if len(buf) < self.min_samples:
            buf.append(v)
            self._last[key] = v
            return v, False

        arr = np.asarray(list(buf), dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        tol = max(self.n_sigma * 1.4826 * mad, floor,
                  self.min_relative * abs(med), 1e-9)

        is_outlier = abs(v - med) > tol
        if is_outlier:
            self.outlier_count += 1
            streak = int(self._streaks.get(key, 0)) + 1
            self._streaks[key] = streak
            if streak >= self.sustain_frames:
                # 连续多帧都偏离 → 判为**真实台阶变化**，直接采信，
                # 不再用旧中位数把它"顶"回去。
                self.sustained_count += 1
                out = v
            else:
                out = med                  # 用局部中位数**替换**
        else:
            self._streaks[key] = 0
            out = v
        # 窗口保存**原始值**（见类 docstring 的要点 1）
        buf.append(v)
        self._last[key] = out
        return out, bool(is_outlier)

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        """清空状态（不传 key 则全清）"""
        if key is None:
            self._buffers.clear()
            self._last.clear()
            self._streaks.clear()
            self.outlier_count = 0
            self.sustained_count = 0
        else:
            self._buffers.pop(key, None)
            self._last.pop(key, None)
            self._streaks.pop(key, None)

    @property
    def stats(self) -> Dict:
        return {
            'outliers': int(self.outlier_count),
            'sustained': int(self.sustained_count),
            'series': len(self._buffers),
        }


# ============================================================================
# 2. 因果局部线性趋势估计
# ============================================================================
class LocalLinearTrend:
    """
    因果局部线性趋势估计（**Theil–Sen 稳健回归**）

    LOESS / 局部多项式回归的**因果窗口**版本：
    只取最近 ``window`` 个样本做一次一阶多项式拟合::

        v(t) = a + b · t        （t 以**最新样本**为 0，向前为负）

    拟合值 ``a`` 就是"当前时刻的趋势水平"，``b`` 是斜率。

    为什么用 Theil–Sen 而不是最小二乘
    --------------------------------
    最小二乘（OLS）**不抗离群点**：窗口里混进一个尖刺，
    整条拟合线被拽过去，端点估计跟着跳 ——
    这正是"毛刺"最典型的来源。

    **Theil–Sen 估计量**（Sen, 1968；Theil, 1958）改用
    "所有点对斜率的中位数"::

        b = median( (y_j − y_i) / (t_j − t_i) )   （i < j）
        a = median( y_i − b · t_i )

    它的**崩溃点（breakdown point）是 50%** ——
    窗口里哪怕有一半是尖刺，拟合结果依然站得住。
    代价是效率略低于 OLS（对干净数据两者结果一致），
    这条链路正需要"抗尖刺"而不是"极致精度"。

    相比滑动中位数窗
    ----------------
    * 中位数窗的输出是**阶梯状**（窗口里"多数值"相同时输出不动），
      局部线性用斜率把阶梯连成直线，曲线不再一格一格地跳；
    * 中位数窗的滞后约 ``(N-1)/2`` 个样本，局部线性在端点外推，
      滞后更小，且能跟上真实的高度变化；
    * 中位数窗**分不清"尖刺"与"台阶"**：两者都偏离中位数，
      区别只在持续性；局部线性靠斜率外推，
      台阶能在一两帧内跟上，而孤立的尖刺被稳健斜率直接忽略。

    限幅
    ----
    * 斜率被 ``max_slope`` 限幅（默认不限），避免噪声被积分放大；
    * 拟合值 ``a`` 被**夹在窗口实际取值的 [min, max] 区间内**，
      防止"台阶变化"时端点外推出比观测值还离谱的过冲。
    """

    def __init__(self,
                 window: int = 5,
                 min_samples: int = 4,
                 max_slope: Optional[float] = None,
                 estimator: str = 'theilsen'):
        self.window = max(3, int(window))
        self.min_samples = max(2, int(min_samples))
        self.max_slope = (None if max_slope is None else float(max_slope))
        self.estimator = str(estimator or 'theilsen').lower()
        self._buffers: Dict[Any, Deque[float]] = {}

    # ------------------------------------------------------------------
    def _buffer(self, key: Any) -> Deque[float]:
        buf = self._buffers.get(key)
        if buf is None:
            buf = deque(maxlen=self.window)
            self._buffers[key] = buf
        return buf

    # ------------------------------------------------------------------
    @staticmethod
    def _fit_theilsen(ts: Sequence[float], ys: Sequence[float]
                      ) -> Tuple[float, float]:
        """Theil–Sen 稳健直线拟合，返回 ``(截距 a, 斜率 b)``"""
        n = len(ys)
        slopes: List[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                dt = ts[j] - ts[i]
                if abs(dt) > 1e-9:
                    slopes.append((ys[j] - ys[i]) / dt)
        if not slopes:
            return float(ys[-1]), 0.0
        slope = float(np.median(np.asarray(slopes, dtype=np.float64)))
        intercepts = [ys[i] - slope * ts[i] for i in range(n)]
        intercept = float(np.median(np.asarray(intercepts, dtype=np.float64)))
        return intercept, slope

    @staticmethod
    def _fit_ls(ts: Sequence[float], ys: Sequence[float]
                ) -> Tuple[float, float]:
        """普通最小二乘直线拟合，返回 ``(截距 a, 斜率 b)``"""
        n = len(ys)
        sx = float(sum(ts))
        sy = float(sum(ys))
        sxx = float(sum(t * t for t in ts))
        sxy = float(sum(t * y for t, y in zip(ts, ys)))
        den = n * sxx - sx * sx
        if abs(den) < 1e-9:
            return float(ys[-1]), 0.0
        slope = (n * sxy - sx * sy) / den
        intercept = (sy - slope * sx) / n
        return float(intercept), float(slope)

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None) -> Tuple[float, float]:
        """
        送入一个样本，返回 ``(趋势水平, 斜率)``

        样本不足 ``min_samples`` 时不做拟合，直接返回原值（斜率 0），
        保证链路刚起步时不引入额外偏差。
        """
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0, 0.0

        buf = self._buffer(key)
        buf.append(v)

        n = len(buf)
        if n < self.min_samples:
            return v, 0.0

        ys = list(buf)
        # t：最新样本为 0，越旧越负
        ts = [float(i - (n - 1)) for i in range(n)]

        if self.estimator == 'ls':
            intercept, slope = self._fit_ls(ts, ys)
        else:
            intercept, slope = self._fit_theilsen(ts, ys)

        if self.max_slope is not None:
            slope = max(-self.max_slope, min(self.max_slope, slope))

        lo = min(ys)
        hi = max(ys)
        # 夹在观测区间内 —— 端点外推不得超出窗口里真实出现过的取值
        intercept = max(lo, min(hi, intercept))

        return float(intercept), float(slope)

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        if key is None:
            self._buffers.clear()
        else:
            self._buffers.pop(key, None)


# ============================================================================
# 3. 去尖峰 + 趋势（组合滤波器）
# ============================================================================
class RobustTrendFilter:
    """
    **Hampel 去尖峰 → 局部线性趋势** 的组合滤波器

    两个阶段各司其职：

    * Hampel：把单帧尖刺换成局部中位数（**替换**，不冻结、不跳变）；
    * 局部线性：把剩下的阶梯状曲线连成直线，并减小滞后。

    上游应当已经做过"稳健中位数窗"（``RandomErrorCorrector``），
    本类接在它**之后**，作用于中位数窗的输出。

    典型用法::

        ft = RobustTrendFilter(window=7, trend_window=5)
        out = ft.update(height, key=track_id, scale_floor=0.5 * m_per_px)
        out['value']    # 最终平滑值
        out['outlier']  # 本次是否被判为尖刺
        out['slope']    # 趋势斜率（每帧变化量）
    """

    def __init__(self,
                 window: int = 7,
                 trend_window: int = 5,
                 n_sigma: float = 3.0,
                 scale_floor: float = 0.0,
                 min_samples: int = 4,
                 max_slope: Optional[float] = None,
                 min_relative: float = 1e-3,
                 sustain_frames: int = 3):
        self.hampel = HampelFilter(window=window, n_sigma=n_sigma,
                                   scale_floor=scale_floor,
                                   min_relative=min_relative,
                                   sustain_frames=sustain_frames)
        self.trend = LocalLinearTrend(window=trend_window,
                                      min_samples=min_samples,
                                      max_slope=max_slope)
        self._counts: Dict[Any, int] = {}

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None,
               scale_floor: Optional[float] = None) -> Dict:
        """
        :return: ``{'value', 'hampel_value', 'outlier', 'slope', 'samples'}``
        """
        hampel_value, outlier = self.hampel.update(value, key=key,
                                                    scale_floor=scale_floor)
        level, slope = self.trend.update(hampel_value, key=key)
        n = self._counts.get(key, 0) + 1
        self._counts[key] = n
        return {
            'value': float(level),
            'hampel_value': float(hampel_value),
            'outlier': bool(outlier),
            'slope': float(slope),
            'samples': int(n),
        }

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        self.hampel.reset(key)
        self.trend.reset(key)
        if key is None:
            self._counts.clear()
        else:
            self._counts.pop(key, None)

    @property
    def stats(self) -> Dict:
        return self.hampel.stats


# ============================================================================
# 4. 滑动中位数（用于距离等标量）
# ============================================================================
class MedianWindowFilter:
    """
    滑动中位数滤波器（逐序列）

    用于**距离**：高度 ``H = h · d / f`` 对距离是 **1:1 线性**的 ——
    距离抖 3%，高度就抖 3%（几米的量级），
    这是与像素抖动同量级甚至更大的噪声源。

    与 Hampel 组合使用：先替换尖峰，再取中位数，
    两者都逐序列独立，多条船互不污染。
    """

    def __init__(self, window: int = 5, hampel: bool = True,
                 n_sigma: float = 3.0, scale_floor: float = 0.0):
        self.window = max(1, int(window))
        self._buffers: Dict[Any, Deque[float]] = {}
        self._hampel = (HampelFilter(window=window, n_sigma=n_sigma,
                                     scale_floor=scale_floor)
                        if hampel else None)

    # ------------------------------------------------------------------
    def _buffer(self, key: Any) -> Deque[float]:
        buf = self._buffers.get(key)
        if buf is None:
            buf = deque(maxlen=self.window)
            self._buffers[key] = buf
        return buf

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None,
               scale_floor: Optional[float] = None) -> float:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0
        if self._hampel is not None:
            v, _ = self._hampel.update(v, key=key, scale_floor=scale_floor)
        buf = self._buffer(key)
        buf.append(v)
        if len(buf) == 1:
            return v
        return float(np.median(np.asarray(list(buf), dtype=np.float64)))

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        if key is None:
            self._buffers.clear()
            if self._hampel is not None:
                self._hampel.reset()
        else:
            self._buffers.pop(key, None)
            if self._hampel is not None:
                self._hampel.reset(key)


# ============================================================================
# 5. 稳健局部线性趋势（两遍 Theil–Sen + 残差内点判定）
# ============================================================================
def _theilsen_fit(ts: Sequence[float], ys: Sequence[float]
                  ) -> Tuple[float, float]:
    """Theil–Sen 稳健直线拟合，返回 ``(截距, 斜率)``

    与 :meth:`LocalLinearTrend._fit_theilsen` 同一口径，
    单独抽成模块级函数以便复用。
    """
    n = len(ys)
    slopes: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dt = ts[j] - ts[i]
            if abs(dt) > 1e-9:
                slopes.append((ys[j] - ys[i]) / dt)
    if not slopes:
        return float(ys[-1]), 0.0
    slope = float(np.median(np.asarray(slopes, dtype=np.float64)))
    intercepts = [ys[i] - slope * ts[i] for i in range(n)]
    intercept = float(np.median(np.asarray(intercepts, dtype=np.float64)))
    return intercept, slope


class RobustLocalLinearTrend:
    """
    **稳健**局部线性趋势估计（两遍 Theil–Sen，第三十一轮新增）

    单遍 Theil–Sen（:class:`LocalLinearTrend`）已经能抗 50% 的离群点，
    但它有两个工程上的软肋：

    1. **端点外推过冲** —— 截距取自"最新样本"处的拟合值，
       窗口里若有真实台阶，端点外推会给出比观测值还离谱的过冲；
    2. **容差没有下限** —— MAD ≈ 0 时容差退化成 0，
       任何偏离都被判成离群。

    本类用**两遍**估计解决这两点（Cleveland 的稳健迭代思路）：

    * **第一遍**：对窗口做 Theil–Sen 拟合，得到残差；
      以残差的**中位数**为中心、``k·1.4826·MAD``（并受 ``floor``
      下限约束）为容差，剔除离群样本；
    * **第二遍**：只用**内点**重新做 Theil–Sen 拟合；
    * **取值时刻**：不用窗口端点，而是取**内点时间的中位数**
      （``t_center``），再向前 ``lead`` 帧 ——
      这样拟合值对应的是"窗口内多数样本所在的时刻"，
      既不会被单个离群点带偏，也不会因为外推而过冲。

    输出还被夹在窗口实际取值的 ``[min, max]`` 区间内，
    保证不会给出"窗口里从没出现过"的高度值。

    :param window: 窗口长度（样本数）
    :param k: 离群判定系数（容差 = ``k·1.4826·MAD``）
    :param min_samples: 少于该样本数时不做拟合，直接返回原值
    :param floor: 容差**绝对下限**（米），由调用方按测量分辨率给出
    :param lead: 取值时刻相对内点时间中位数的**领先帧数**
    :param max_slope: 斜率限幅（None 表示不限）
    """

    def __init__(self,
                 window: int = 7,
                 k: float = 3.0,
                 min_samples: int = 4,
                 floor: float = 0.0,
                 lead: float = 0.0,
                 max_slope: Optional[float] = None):
        self.window = max(3, int(window))
        self.k = float(k)
        self.min_samples = max(2, int(min_samples))
        self.floor = float(floor)
        self.lead = float(lead)
        self.max_slope = (None if max_slope is None else float(max_slope))
        self._buffers: Dict[Any, Deque[float]] = {}
        self.inlier_count = 0
        self.rejected_count = 0

    # ------------------------------------------------------------------
    def _buffer(self, key: Any) -> Deque[float]:
        buf = self._buffers.get(key)
        if buf is None:
            buf = deque(maxlen=self.window)
            self._buffers[key] = buf
        return buf

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None,
               floor: Optional[float] = None) -> Tuple[float, float]:
        """
        :param floor: 本次使用的容差下限（覆盖构造时的取值）
        :return: ``(趋势水平, 斜率)``；样本不足时返回 ``(原值, 0.0)``
        """
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0, 0.0

        buf = self._buffer(key)
        buf.append(v)
        ys = list(buf)
        n = len(ys)
        if n < self.min_samples:
            return v, 0.0

        tol_floor = self.floor if floor is None else float(floor)

        # t：最新样本为 0，越旧越负
        ts = [float(i - (n - 1)) for i in range(n)]
        intercept, slope = _theilsen_fit(ts, ys)

        # ---- 第一遍残差 → 内点判定 ----------------------------------
        resid = [ys[i] - (intercept + slope * ts[i]) for i in range(n)]
        med = float(np.median(resid))
        mad = float(np.median([abs(r - med) for r in resid]))
        tol = max(self.k * 1.4826 * mad, tol_floor, 1e-9)
        keep = [i for i in range(n) if abs(resid[i] - med) <= tol]
        self.rejected_count += (n - len(keep))
        if len(keep) >= 3:
            # ---- 第二遍：只用内点重新拟合 --------------------------
            intercept, slope = _theilsen_fit([ts[i] for i in keep],
                                             [ys[i] for i in keep])
            t_center = float(np.median([ts[i] for i in keep]))
        else:
            t_center = 0.0
        self.inlier_count = len(keep)

        if self.max_slope is not None:
            slope = max(-self.max_slope, min(self.max_slope, slope))

        val = intercept + slope * (t_center + self.lead)
        lo, hi = min(ys), max(ys)
        val = max(lo, min(hi, val))
        return float(val), float(slope)

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        if key is None:
            self._buffers.clear()
        else:
            self._buffers.pop(key, None)
        self.inlier_count = 0
        self.rejected_count = 0


# ============================================================================
# 6. 自适应限速（slew-rate limiting）
# ============================================================================
class AdaptiveSlewLimiter:
    """
    自适应限速器（第三十一轮新增）

    硬性限幅（"每帧最多变 X 米"）有个众所周知的问题：
    **真实台阶变化会被削平**，随后限速器不得不"追赶"，
    曲线上留下一段可辨认的追赶痕迹 —— 与它想解决的抖动一样难看。

    自适应限速的做法：限幅值随**序列自身的活动幅度**变化::

        rate = max(k · median(|Δ输出| 窗口), min_step)

    * 序列平稳时（median |Δ| 小）→ 限幅收紧到 ``min_step``，
      残余的逐帧微抖被压掉；
    * 序列剧烈变化时（median |Δ| 大）→ 限幅自动放宽，
      真实台阶可以一步跟上，不会被削平。

    ``min_step`` 是**绝对下限**（由调用方按"一个像素对应多少米"给出），
    保证在完全平稳的序列上仍有一点点活动余量，
    否则输出会被永久锁死在一个值上。

    量级突变：直接采信（第三十一轮实测修正）
    --------------------------------------
    只按上式限速有一个致命副作用：**限速器看不到"真实台阶"**。

    原因：限幅值 ``rate`` 是从**输出自身**的 |Δ| 估出来的，
    而台阶一旦被限幅，输出就被拖住，输出 |Δ| 也就一直很小 ——
    ``rate`` 只能靠"输出每帧顶到限幅值"这个自反馈慢慢长大。
    实测（真实台阶 20 m → 26 m）：输出用了 **15 帧**才爬到新平台，
    曲线上是一段漫长的"慢慢磨"，比原来的"先冻住、再跳一下"更难看。

    修法：引入**量级突变**判据 —— 若本次观测离当前输出超过
    ``resync_factor × rate``（默认 4 倍，即"明显跑出了当前速率包络"），
    说明这不是抖动，而是**真的变了一个量级**（船真的变高 / 换了目标），
    此时**直接采信**观测值，不制造追赶痕迹::

        if |v − last| > resync_factor · rate:
            out = v                       # 量级突变 → 一步跟上
        else:
            out = clamp(v, last ± rate)   # 常规限速

    这样两类场景各得其所：

    * **残余抖动**：幅度在速率包络内 → 被限幅压住；
    * **真实台阶**：明显超出包络 → 一步跟上，不再"冻住再磨"。

    :param window: 统计 |Δ输出| 的窗口长度
    :param k: 限幅系数（相对窗口中位活动幅度）
    :param min_step: 限幅绝对下限（米）
    :param resync_factor: 量级突变判据（相对限幅速率的倍数）
    """

    def __init__(self, window: int = 8, k: float = 4.0, min_step: float = 0.0,
                 resync_factor: float = 4.0):
        self.window = max(1, int(window))
        self.k = float(k)
        self.min_step = float(min_step)
        self.resync_factor = max(1.0, float(resync_factor))
        self._deltas: Dict[Any, Deque[float]] = {}
        self._last: Dict[Any, float] = {}
        self.limited_count = 0
        self.resync_count = 0

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None,
               min_step: Optional[float] = None) -> Tuple[float, bool]:
        """
        :param min_step: 本次使用的限幅下限（覆盖构造时的取值）
        :return: ``(限速后的值, 本次是否被限速)``
        """
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0, False

        step = self.min_step if min_step is None else float(min_step)
        deltas = self._deltas.get(key)
        if deltas is None:
            deltas = deque(maxlen=self.window)
            self._deltas[key] = deltas
        last = self._last.get(key)

        if last is None:
            out = v
            limited = False
        else:
            base = (float(np.median(np.asarray(list(deltas), dtype=np.float64)))
                    if deltas else 0.0)
            rate = max(self.k * base, step)
            if abs(v - last) > rate * self.resync_factor:
                # 量级突变：真实台阶 / 换了目标 → 直接采信，不制造追赶
                out = v
                limited = False
                self.resync_count += 1
            else:
                out = max(last - rate, min(last + rate, v))
                limited = abs(out - v) > 1e-12
                if limited:
                    self.limited_count += 1
            deltas.append(abs(out - last))
        self._last[key] = out
        return out, limited

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        if key is None:
            self._deltas.clear()
            self._last.clear()
        else:
            self._deltas.pop(key, None)
            self._last.pop(key, None)
        self.limited_count = 0
        self.resync_count = 0


# ============================================================================
# 7. 稳健测高序列滤波器（视频链路的高度时序滤波，第三十一轮新增）
# ============================================================================
class RobustHeightFilter:
    """
    视频链路的**高度时序**滤波器（第三十一轮需求2）

    链路（自上而下）::

        原始高度
          → Hampel(7)          —— 看的是**原始**信号，替换孤立毛刺
          → 稳健局部线性(7)    —— 两遍 Theil–Sen，出趋势水平
          → 滑动中位数(3)      —— 压掉趋势线上残留的单帧微跳
          → 自适应限速         —— 兜底：不让输出出现单帧大跳

    为什么不再用"稳健中位数窗 → Hampel → 局部线性"（第三十轮）
    ------------------------------------------------------------
    第三十轮的顺序有个隐蔽的致命伤：**Hampel 看到的是中位数窗的输出**，
    而中位数窗的输出是**阶梯状**的 —— 窗口里"多数值"相同时输出不动。
    阶梯序列的 MAD ≈ 0 → Hampel 的容差退化到下限 →
    **每一条真实的台阶变化都被判成离群点**：

    * 孤立出现 → 被"顶"回旧中位数（曲线上是"冻住"）；
    * 连续 ``sustain_frames`` 帧 → 直接采信（曲线上是"跳一下"）。

    于是"先冻住、再跳一下"的台阶感 —— 也就是用户说的"更差了"。
    本链路让 Hampel 直接看**原始**信号（原始信号的 MAD 是真实的噪声尺度，
    容差不会退化），台阶由"取内点时间中位数 + 领先 1 帧"的稳健局部线性来跟随。

    为什么保留"滑动中位数(3)"
    ----------------------
    稳健局部线性给出的是**连续**的趋势水平，本身不会跳；
    但它的取值依赖窗口内容的微小变化，偶尔会有半帧级别的台阶。
    3 点中位数把这种"半级台阶"抹平，且只引入 1 帧滞后。

    为什么最后还有"自适应限速"
    ----------------------
    前面三级都是**统计**滤波器，遇到"窗口里刚好换了一半样本"的极端情形
    仍可能出现单帧跳变。自适应限速按序列自身的活动幅度设限：
    平稳时收紧（压掉微跳），剧烈变化时放宽（不削平真实台阶）。

    第三十一轮实测补充：限速器自己也会"看不见台阶" ——
    限幅值是从**输出自身**的 |Δ| 估出来的，台阶被限住后输出 |Δ| 一直很小，
    限幅只能靠自反馈慢慢长大，实测真实台阶（20 m → 26 m）用了 **15 帧**
    才爬到新平台（"慢慢磨"，比"先冻住再跳一下"更难看）。
    因此加了**量级突变**判据：观测明显超出当前速率包络
    （``slew_resync_factor`` 倍，默认 4）时**直接采信**，一步跟上。

    典型用法::

        f = RobustHeightFilter(floor=0.5 * m_per_px, slew_min_step=0.5 * m_per_px)
        res = f.update(height, key=track_id, scale_floor=0.5 * m_per_px)
        res['value']     # 最终高度（米）
    """

    def __init__(self,
                 hampel_window: int = 7,
                 n_sigma: float = 3.0,
                 sustain_frames: int = 3,
                 trend_window: int = 7,
                 k: float = 3.0,
                 min_samples: int = 4,
                 floor: float = 0.0,
                 lead: float = 1.0,
                 median_window: int = 3,
                 slew_window: int = 8,
                 slew_k: float = 4.0,
                 slew_min_step: float = 0.0,
                 slew_resync_factor: float = 4.0):
        self.hampel = HampelFilter(window=hampel_window, n_sigma=n_sigma,
                                   scale_floor=floor,
                                   sustain_frames=sustain_frames)
        self.trend = RobustLocalLinearTrend(window=trend_window, k=k,
                                             min_samples=min_samples,
                                             floor=floor, lead=lead)
        self.median = MedianWindowFilter(window=median_window, hampel=False)
        self.slew = AdaptiveSlewLimiter(window=slew_window, k=slew_k,
                                        min_step=slew_min_step,
                                        resync_factor=slew_resync_factor)
        self.floor = float(floor)
        self.slew_min_step = float(slew_min_step)
        self._counts: Dict[Any, int] = {}

    # ------------------------------------------------------------------
    def update(self, value: float, key: Any = None,
               scale_floor: Optional[float] = None) -> Dict:
        """
        :param scale_floor: 本次使用的**测量分辨率下限**（米）。
            调用方按"一个像素对应多少米"给出：
            它同时充当 Hampel 的离群容差下限、稳健局部线性内点判定的
            容差下限、以及自适应限速的限幅下限 ——
            三者的容差都不得小于测量分辨率，否则会把真实的量级变化
            当成噪声处理（或把输出永久锁死）。
        :return: ``{'value', 'hampel_value', 'outlier', 'slope',
        'median_value', 'slew_limited', 'slew_resync', 'samples'}``
        """
        floor = self.floor if scale_floor is None else float(scale_floor)
        hampel_value, outlier = self.hampel.update(value, key=key,
                                                    scale_floor=floor)
        level, slope = self.trend.update(hampel_value, key=key, floor=floor)
        median_value = self.median.update(level, key=key)
        slew_min = self.slew_min_step if self.slew_min_step > 0 else floor
        resync_before = self.slew.resync_count
        final, limited = self.slew.update(median_value, key=key,
                                           min_step=slew_min)
        resynced = self.slew.resync_count > resync_before
        n = self._counts.get(key, 0) + 1
        self._counts[key] = n
        return {
            'value': float(final),
            'hampel_value': float(hampel_value),
            'outlier': bool(outlier),
            'slope': float(slope),
            'trend_value': float(level),
            'median_value': float(median_value),
            'slew_limited': bool(limited),
            'slew_resync': bool(resynced),
            'samples': int(n),
        }

    # ------------------------------------------------------------------
    def reset(self, key: Any = None) -> None:
        self.hampel.reset(key)
        self.trend.reset(key)
        self.median.reset(key)
        self.slew.reset(key)
        if key is None:
            self._counts.clear()
        else:
            self._counts.pop(key, None)

    # ------------------------------------------------------------------
    @property
    def stats(self) -> Dict:
        return {
            'hampel': self.hampel.stats,
            'inliers': int(self.trend.inlier_count),
            'trend_rejected': int(self.trend.rejected_count),
            'slew_limited': int(self.slew.limited_count),
            'slew_resync': int(self.slew.resync_count),
        }
