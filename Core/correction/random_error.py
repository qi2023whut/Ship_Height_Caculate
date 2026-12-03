# Core/correction/random_error.py
"""
随机误差改正（稳健滤波）

本模块提供对**逐帧测高结果**的随机误差抑制：

- ``moving_average()``：窗口滤波值，用于给出滤波后的估计值；
- ``current_deviation``：当前测量值相对**滤波值**的偏差（米），
  即随机误差的瞬时大小，供不确定度评估与界面展示使用。

语义说明（与滤波器的因果性一致）::

    偏差 = 本次测量值 − 加入本次测量之前的窗口滤波值

也就是"滤波器对本次测量的预测残差"：滤波器用窗口内历史样本预测本次测量
（窗口滤波值即为预测值），实际测量与预测之差即本次测量所含的随机误差。
窗口为空（尚无历史样本）时偏差取 0.0。

第二十六轮的改动（针对 A/B/C 三组对照实验暴露的"毛刺 / 单点崩溃"）
--------------------------------------------------------------------------
1. **分目标（分航迹）缓冲**：以前只有**一条全局**缓冲，多条船的高度
   互相污染 —— 甲船的高帧会把乙船的滤波值拉偏。
   现在按 key（航迹号）各有一路缓冲。
2. **稳健中位数滤波**（``robust=True``）：中位数对单点粗差免疫，
   移动平均不免疫 —— 单帧失效的测高值会把后几帧的平均值全部拖偏。
   第二十六轮 B 组症状"单点极端粗差"正是移动平均的固有弱点。
3. **离群拒绝**：新样本偏离窗口中位数超过阈值时**直接拒绝**
   （不进缓冲），滤波值保持不变。
"""
import statistics
from typing import Any, Dict, List, Optional


class RandomErrorCorrector:
    """随机误差改正器（默认移动平均，可切稳健中位数）"""

    #: 连续拒绝粗差多少次后强制采信（第二十七轮，防"输出永久停在旧值"）
    FORCE_RESYNC_REJECTS = 3

    def __init__(self, window_size: int = 1, robust: bool = False,
                 outlier_tolerance: Optional[float] = None,
                 min_tolerance: float = 0.0):
        """
        :param window_size: 滤波窗口大小（至少为 1）。
            窗口=1 时为恒等变换（历史行为，保留兼容）。
        :param robust: True 时用**中位数**代替算术平均，并对单点粗差做拒绝。
        :param outlier_tolerance: 离群判定容差（米）。None 表示按窗口的
            稳健离散度自适应（1.4826·MAD 的 4 倍）。
        :param min_tolerance: 离群容差的**绝对下限**（米），第三十轮新增。

            以前容差是 ``max(4·1.4826·MAD, 1e-6)``：
            窗口内取值完全相同时 MAD = 0，容差退化成 ``1e-6``，
            于是**任何**偏离都被判成粗差 → 连续拒绝 → 输出被冻住 →
            攒够 ``FORCE_RESYNC_REJECTS`` 次后**强制重新同步**，
            曲线于是"先冻住、再跳一下"。这正是"高度不稳定"的
            典型表现之一（第二十九/三十轮用户反复反馈）。
            给了下限（由调用方按"一个像素对应多少米"给出）之后，
            小于测量分辨率的波动不再被当成粗差。
        """
        self.window_size = max(1, int(window_size))
        self.robust = bool(robust)
        self.outlier_tolerance = outlier_tolerance
        self.min_tolerance = float(min_tolerance)
        # 当前 key 的缓冲（兼容旧接口：外部直接读 measurement_buffer）
        self.measurement_buffer: List[float] = []
        # 分 key 的缓冲：key → list
        self._buffers: Dict[Any, List[float]] = {}
        self._current_key: Any = None
        # 最近一次加入的测量值相对滤波值的偏差（米）
        self._current_deviation: float = 0.0
        # 最近一次滤波输出
        self._last_filtered: float = 0.0
        # 累计统计（诊断用）
        self.rejected_count = 0
        # 第二十七轮：连续拒绝粗差的次数（用于"强制重新同步"）
        self._consec_rejects = 0

    # ==================================================================
    def set_key(self, key: Any) -> None:
        """
        切换当前滤波序列（通常是航迹号）

        不同目标各有一路缓冲，避免互相污染。
        """
        if key == self._current_key:
            return
        self._current_key = key
        buf = self._buffers.get(key)
        if buf is None:
            buf = []
            self._buffers[key] = buf
        self.measurement_buffer = buf
        # 换目标时，偏差统计重新起算
        self._current_deviation = 0.0
        # 连续拒绝计数是**逐序列**的语义：换目标就重新起算，
        # 否则甲船的粗差会把乙船的"强制重同步"提前触发。
        self._consec_rejects = 0

    # ==================================================================
    def add_measurement(self, value: float, key: Any = None) -> float:
        """
        添加测量值并返回滤波后的结果

        同时维护 ``current_deviation``：
        偏差 = 本次测量值 − 加入本次之前的窗口滤波值（滤波预测残差）。

        :param value: 测量值
        :param key: 滤波序列的 key（航迹号）；不传则沿用当前序列
        :return: 滤波后的值
        """
        value = float(value)
        if key is not None:
            self.set_key(key)

        # 加入之前的窗口滤波值即"对本次测量的预测值"
        predicted = self.moving_average()
        self._current_deviation = value - predicted if self.measurement_buffer else 0.0

        # ---- 离群拒绝（稳健模式）------------------------------------
        if self.robust and self.measurement_buffer:
            tol = self._outlier_tolerance()
            if tol is not None and abs(value - predicted) > tol:
                # 单点粗差：直接拒绝，不进缓冲，滤波值保持不变
                self.rejected_count += 1
                self._consec_rejects += 1
                if self._consec_rejects < self.FORCE_RESYNC_REJECTS:
                    self._last_filtered = self.moving_average()
                    return self._last_filtered
                # 第二十七轮：连续拒绝达到上限 → **强制采信**，
                # 避免真实值已经变化时输出被永久冻结在旧值上。
                # 第三十轮再进一步：直接**重设基准**（清空窗口）——
                # 只"采信"一个样本的话，稳健中位数仍要等窗口里"多数"
                # 换血才动，滞后接近半个窗口；真实高度已经变了却迟迟
                # 跟不上，正是"高度曲线反应迟钝"的成因之一。
                self._consec_rejects = 0
                self.measurement_buffer.clear()
            else:
                self._consec_rejects = 0

        self.measurement_buffer.append(value)
        if len(self.measurement_buffer) > self.window_size:
            self.measurement_buffer.pop(0)

        self._last_filtered = self.moving_average()
        return self._last_filtered

    # ==================================================================
    def _outlier_tolerance(self) -> Optional[float]:
        """离群容差：固定值优先，否则按窗口的 1.4826·MAD 自适应

        第三十轮：自适应容差**必须有下限** ``min_tolerance``。
        MAD = 0（窗口取值完全相同）时，纯数学容差是 0，
        任何偏离都会被当成粗差 → 冻结 → 强制重同步时跳变。
        """
        if self.outlier_tolerance is not None:
            return float(self.outlier_tolerance)
        if len(self.measurement_buffer) < 3:
            return None
        values = sorted(self.measurement_buffer)
        med = statistics.median(values)
        mad = statistics.median([abs(v - med) for v in values])
        return max(4.0 * 1.4826 * mad, float(self.min_tolerance), 1e-6)

    # ==================================================================
    def moving_average(self) -> float:
        """
        计算窗口滤波值（滤波器输出）

        稳健模式下为**中位数**，否则为算术平均。

        :return: 窗口滤波值；窗口为空时返回 0.0
        """
        if not self.measurement_buffer:
            return 0.0
        if self.robust:
            return float(statistics.median(self.measurement_buffer))
        return sum(self.measurement_buffer) / len(self.measurement_buffer)

    # ==================================================================
    @property
    def current_deviation(self) -> float:
        """
        当前测量值相对滤波值的偏差（米）

        语义：``value − moving_average()``（取加入本次测量之前的窗口滤波值，
        即滤波器的预测值），反映本次测量所含的随机误差大小。
        尚无历史样本时为 0.0。

        :return: 偏差（米），带符号
        """
        return self._current_deviation

    # ==================================================================
    def reset(self, key: Any = None) -> None:
        """
        清空缓冲区与统计量

        :param key: 只清空指定序列；不传则全清
        """
        if key is None:
            self.measurement_buffer.clear()
            self._buffers.clear()
            self._current_key = None
        else:
            buf = self._buffers.pop(key, None)
            if buf is not None:
                buf.clear()
            if key == self._current_key:
                self.measurement_buffer = buf if buf is not None else []
        self._current_deviation = 0.0
        self._last_filtered = 0.0
