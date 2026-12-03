# Core/tracking/scalar_kalman.py
"""
一维常速卡尔曼滤波器（第二十七轮新增）

为什么需要它
------------
第二十七轮用户反馈了三件事，根因都在"时序滤波"这一层：

* "使用 Farneback 方法时，只有前几个样本高度数值在变，后面就数值不变了"；
* "Lucas-Kanade 方法中会有跳变点"；
* "再着重优化一下滤波方法"。

原来这一层的做法是 **EMA + 中位数/MAD 硬剔除**：

* EMA 只有一个状态量（位置），**没有速度状态** ——
  船体随波浪缓慢起伏时，EMA 只能"慢慢爬"，爬得比真实起伏慢，
  于是真实起伏被当成噪声削掉，偶然的补偿性跳动却留了下来（跳变点）。
* 硬剔除在判为离群时**既不改历史、也不改滤波值** ——
  一旦连续几帧被判为离群，输出就**永久冻结**在旧值上：
  后面无论测得多准，数值都不再变（"后面数值不变"）。

所以本模块实现一个**一维常速（Constant-Velocity）卡尔曼滤波器**，
并采用**稳健新息裁剪（robust / Huber 式）**的更新方式：

    状态 x = [位置 p, 速度 v]
    观测 z = p + 噪声

* **速度状态**让滤波器能跟上"船体随波起伏"这种慢漂移，
  不再把合法漂移当成噪声（跳变点的主要来源）。
* **新息裁剪**：新息（测量值与预测值之差）被限制在 ±门限（像素）之内。
  于是**单帧离群值最多造成几像素的偏移**，既不会被原样放大成跳变，
  也不会像原来的"硬剔除"那样把输出**永久冻结**在旧值上。
* **自适应门限**：连续多帧都超出限，说明这**不是离群而是真变了**，
  门限逐帧放宽（默认每帧 +50%），滤波器因此能自动重新同步 ——
  **不会出现"后面数值再也不变"的永久冻结**。
* **测量噪声按置信度自适应**：置信度低 → R 大 → 更不信任这一帧；
  置信度高 → R 小 → 更快跟上。

本模块不依赖任何第三方库（只用 numpy），可独立单测。
"""
from typing import Dict, Optional

import numpy as np

__all__ = ['ScalarKalmanFilter']


class ScalarKalmanFilter:
    """
    一维常速卡尔曼滤波器（位置 + 速度两个状态）

    用法::

        kf = ScalarKalmanFilter(position=100.0)
        y = kf.update(102.0, meas_var=9.0)      # 正常跟随
        y = kf.update(140.0, meas_var=9.0)      # 单帧离群 → 只偏移几像素，不跳变
        y = kf.update(103.0, meas_var=9.0)      # 立刻回到正常值，不会被冻结

    :param position: 初始位置（None 表示未初始化）
    :param velocity: 初始速度（像素/帧）
    :param process_var: 过程噪声强度（越小越平滑，越大越跟得快）
    :param meas_var: 基准测量噪声方差（像素²）
    :param gate_px: 新息门限（像素）—— 单帧离群最多把输出推移这么多
    :param gate_growth: 连续超限时门限的放宽比例（每帧 +gate_growth）
    :param max_gate_px: 门限放宽的上限（像素）
    """

    #: 过程噪声的默认强度
    DEFAULT_PROCESS_VAR = 2.0
    #: 基准测量噪声方差（像素²）
    DEFAULT_MEAS_VAR = 9.0
    #: 新息门限（像素）
    DEFAULT_GATE_PX = 6.0
    #: 连续超限时门限的放宽比例
    DEFAULT_GATE_GROWTH = 0.5
    #: 门限放宽的上限（像素）
    DEFAULT_MAX_GATE_PX = 60.0
    #: 初始协方差（位置 / 速度）
    INITIAL_POSITION_VAR = 16.0
    INITIAL_VELOCITY_VAR = 16.0
    #: 协方差上限（防止数值发散）
    MAX_COVARIANCE = 1.0e6

    def __init__(self,
                 position: Optional[float] = None,
                 velocity: float = 0.0,
                 process_var: float = DEFAULT_PROCESS_VAR,
                 meas_var: float = DEFAULT_MEAS_VAR,
                 gate_px: float = DEFAULT_GATE_PX,
                 gate_growth: float = DEFAULT_GATE_GROWTH,
                 max_gate_px: float = DEFAULT_MAX_GATE_PX):
        self.process_var = float(process_var)
        self.base_meas_var = float(meas_var)
        self.gate_px = float(gate_px)
        self.gate_growth = float(gate_growth)
        self.max_gate_px = float(max_gate_px)

        self._x = np.array([0.0, 0.0], dtype=np.float64)
        self._p = np.diag([self.INITIAL_POSITION_VAR,
                           self.INITIAL_VELOCITY_VAR]).astype(np.float64)
        self._initialized = position is not None
        self._dev_count = 0        # 连续"超出门限"的帧数
        self._clipped_count = 0    # 新息被裁剪的次数（诊断用）
        self._update_count = 0
        if position is not None:
            self.reset(position, velocity)

    # ------------------------------------------------------------------
    def reset(self, position: Optional[float] = None,
              velocity: float = 0.0) -> None:
        """重置滤波器状态（``position`` 为 None 表示回到未初始化状态）"""
        self._x = np.array([float(position or 0.0), float(velocity)],
                           dtype=np.float64)
        self._p = np.diag([self.INITIAL_POSITION_VAR,
                           self.INITIAL_VELOCITY_VAR]).astype(np.float64)
        self._initialized = position is not None
        self._dev_count = 0

    # ------------------------------------------------------------------
    @property
    def initialized(self) -> bool:
        """是否已经拿到过初始位置"""
        return bool(self._initialized)

    @property
    def position(self) -> float:
        """当前位置估计"""
        return float(self._x[0])

    @property
    def velocity(self) -> float:
        """当前速度估计（像素/帧）"""
        return float(self._x[1])

    @property
    def covariance(self) -> np.ndarray:
        """协方差矩阵（只读副本）"""
        return self._p.copy()

    @property
    def stats(self) -> Dict[str, int]:
        """诊断计数"""
        return {
            'updates': int(self._update_count),
            'clipped': int(self._clipped_count),
            'consecutive_deviations': int(self._dev_count),
        }

    # ------------------------------------------------------------------
    def set_gate_px(self, gate_px: float) -> float:
        """
        动态调整新息门限（像素）

        第二十八轮（需求3）：门限不再是固定值，而是按**这条航迹实测的
        新息离散度**自适应 —— 抖得越厉害门限越宽（少剔一点），
        稳的时候门限收紧（多剔一点）。

        :param gate_px: 新的门限（像素）；非法值忽略
        :return: 实际生效的门限
        """
        try:
            value = float(gate_px)
        except (TypeError, ValueError):
            return self.gate_px
        if not (value > 0):
            return self.gate_px
        self.gate_px = float(min(value, self.max_gate_px))
        return self.gate_px

    # ------------------------------------------------------------------
    def _predict(self, dt: float = 1.0) -> None:
        """状态预测（常速模型）"""
        f = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        q = self.process_var * dt
        q_mat = np.array([[q, q * dt], [q * dt, q * dt * dt]],
                         dtype=np.float64)
        self._x = f @ self._x
        self._p = f @ self._p @ f.T + q_mat
        np.fill_diagonal(self._p, np.minimum(np.diag(self._p), self.MAX_COVARIANCE))

    # ------------------------------------------------------------------
    def update(self, measurement: float,
               meas_var: Optional[float] = None) -> Dict[str, float]:
        """
        用一次测量更新状态（稳健新息裁剪）

        :param measurement: 本次测得的位置（行号 / 像素）
        :param meas_var: 本次的测量噪声方差；None 表示用基准值
        :return: ``{'value': 滤波后的位置, 'accepted': 是否采信,
                   'clipped': 新息是否被裁剪, 'innovation': 新息,
                   'sigma': 新息的标准差, 'velocity': 速度估计}``
        """
        z = float(measurement)
        if not self._initialized:
            self.reset(z, 0.0)
            self._update_count += 1
            return {
                'value': z, 'accepted': True, 'clipped': False,
                'innovation': 0.0, 'sigma': 0.0, 'velocity': 0.0,
            }

        self._predict()

        r = float(meas_var) if meas_var else self.base_meas_var
        r = max(float(r), 1e-3)

        # 新息与新息协方差（S = H·P·Hᵀ + R，H = [1, 0]）
        innovation = z - float(self._x[0])
        s = float(self._p[0, 0]) + r
        sigma = float(np.sqrt(max(s, 1e-9)))

        # ---- 门限：连续超限说明"是真的变了"，门限逐帧放宽 ----------
        #
        # 门限用**绝对像素**而不是 σ 倍数：
        # σ 会随协方差（尤其是速度状态的不确定度）大幅波动，
        # 用 σ 做门限会在滤波刚开始时形同虚设（离群值被原样采信 → 跳变）。
        # 绝对像素门限的行为是**可预期**的：
        # 单帧离群最多把输出推移 gate_px 乘以增益（几像素）。
        base_limit = self.gate_px
        if abs(innovation) > base_limit:
            self._dev_count += 1
        else:
            self._dev_count = 0
        limit = min(self.max_gate_px,
                    base_limit * (1.0 + self.gate_growth
                                  * max(0, self._dev_count - 1)))

        # ---- 新息裁剪（稳健更新）------------------------------------
        #
        # 单帧离群值最多把输出推移 limit 像素（几像素），
        # 不会被原样放大成一次跳变；
        # 同时输出**始终在动**（不会像"硬剔除"那样永久冻结）。
        clipped = False
        if abs(innovation) > limit:
            applied = float(np.sign(innovation)) * limit
            clipped = True
            self._clipped_count += 1
        else:
            applied = innovation

        # ---- 采信：标准卡尔曼更新 ----------------------------------
        k = self._p[:, 0] / s
        self._x = self._x + k * applied
        # Joseph 形式（数值稳定）
        ident = np.eye(2, dtype=np.float64)
        factor = ident - np.outer(k, np.array([1.0, 0.0]))
        self._p = factor @ self._p @ factor.T + np.outer(k, k) * r
        np.fill_diagonal(self._p, np.minimum(np.diag(self._p), self.MAX_COVARIANCE))

        self._update_count += 1
        return {
            'value': float(self._x[0]), 'accepted': True,
            'clipped': clipped, 'innovation': innovation,
            'sigma': sigma, 'velocity': float(self._x[1]),
        }

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def advance(self, delta: float) -> float:
        """航位推算：按给定位移**推进位置估计**（不更新速度状态）

        用于"水线判据失效、改用航位推算"的那些帧：

        * 位置按给定位移向前推
          （调用方通常传**当前速度状态**，也就是实测出来的运动速度，
            船体随波起伏不会因为判据失效就"停住"）；
        * **速度状态保持不变** —— 速度只由真实测量决定；
        * 不写入实测历史，也不产生新息。

        因此这条推算**不会**变成"新的测量"，
        也就不会重新引入第二十九轮去掉的那个正反馈
        （推算值被当成观测喂回滤波器 → 常速模型把偏差当成速度 → 位置爬升）。

        推算出来的不确定性会累加到位置方差上：
        判据恢复后滤波器更容易被实测拉回真实位置。

        :param delta: 推进量（像素，正数表示水线下移）
        :return: 推进后的位置估计
        """
        if not self._initialized:
            return 0.0
        try:
            d = float(delta)
        except (TypeError, ValueError):
            return self.position
        self._x[0] += d
        # 推算的不确定性累加（位置方差变大 → 恢复后更信实测）
        self._p[0, 0] += d * d
        np.fill_diagonal(self._p, np.minimum(np.diag(self._p), self.MAX_COVARIANCE))
        return float(self._x[0])

    # ------------------------------------------------------------------
    def predict_value(self) -> float:
        """只做预测（不更新），返回下一时刻的位置估计"""
        if not self._initialized:
            return 0.0
        self._predict()
        return float(self._x[0])
