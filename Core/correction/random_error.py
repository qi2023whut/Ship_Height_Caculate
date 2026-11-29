# Core/correction/random_error.py
"""
随机误差改正（移动平均滤波）

本模块提供对**逐帧测高结果**的随机误差抑制：

- ``moving_average()``：窗口移动平均，用于给出滤波后的估计值；
- ``current_deviation``：当前测量值相对**滤波后均值**的偏差（米），
  即随机误差的瞬时大小，供不确定度评估与界面展示使用。

语义说明（与滤波器的因果性一致）::

    偏差 = 本次测量值 − 加入本次测量之前的窗口移动平均值

也就是"滤波器对本次测量的预测残差"：滤波器用窗口内历史样本预测本次测量
（窗口均值即为预测值），实际测量与预测之差即本次测量所含的随机误差。
窗口为空（尚无历史样本）时偏差取 0.0。
"""
from typing import List


class RandomErrorCorrector:
    """随机误差改正器（移动平均滤波）"""

    def __init__(self, window_size: int = 1):
        """
        :param window_size: 移动平均窗口大小（至少为 1）
        """
        self.window_size = max(1, int(window_size))
        self.measurement_buffer: List[float] = []
        # 最近一次加入的原始测量值
        self._last_value: float = 0.0
        # 最近一次加入的测量值相对滤波均值的偏差（米）
        self._current_deviation: float = 0.0
        # 最近一次滤波输出
        self._last_filtered: float = 0.0

    # ==================================================================
    def add_measurement(self, value: float) -> float:
        """
        添加测量值并返回滤波后的结果

        同时维护 ``current_deviation``：
        偏差 = 本次测量值 − 加入本次之前的窗口移动平均值（滤波预测残差）。

        :param value: 测量值
        :return: 滤波后的值
        """
        value = float(value)

        # 加入之前的窗口均值即"对本次测量的预测值"
        predicted = self.moving_average()
        self._current_deviation = value - predicted if self.measurement_buffer else 0.0

        self.measurement_buffer.append(value)
        if len(self.measurement_buffer) > self.window_size:
            self.measurement_buffer.pop(0)

        self._last_value = value
        self._last_filtered = self.moving_average()
        return self._last_filtered

    # ==================================================================
    def moving_average(self) -> float:
        """
        计算窗口移动平均值（滤波器输出）

        :return: 窗口内样本的算术平均；窗口为空时返回 0.0
        """
        if not self.measurement_buffer:
            return 0.0
        return sum(self.measurement_buffer) / len(self.measurement_buffer)

    # ==================================================================
    @property
    def current_deviation(self) -> float:
        """
        当前测量值相对滤波后均值的偏差（米）

        语义：``value − moving_average()``（取加入本次测量之前的窗口均值，
        即滤波器的预测值），反映本次测量所含的随机误差大小。
        尚无历史样本时为 0.0。

        :return: 偏差（米），带符号
        """
        return self._current_deviation

    # ==================================================================
    @property
    def last_value(self) -> float:
        """最近一次加入的原始测量值"""
        return self._last_value

    @property
    def last_filtered(self) -> float:
        """最近一次滤波输出"""
        return self._last_filtered

    def reset(self) -> None:
        """清空缓冲区与统计量"""
        self.measurement_buffer.clear()
        self._last_value = 0.0
        self._current_deviation = 0.0
        self._last_filtered = 0.0
