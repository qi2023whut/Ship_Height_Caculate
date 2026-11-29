# Core/tracking/kalman.py
"""
检测框卡尔曼滤波器

采用 SORT（Simple Online and Realtime Tracking）中的常速度模型：
状态向量为 (cx, cy, w, h, vcx, vcy, vw, vh)，其中 (cx, cy) 是检测框中心，
(w, h) 是宽高，后四项是各自的速度。

作用：
1. 帧间预测：漏检时按上一帧的速度外推航迹位置，避免目标"闪烁"
2. 状态平滑：把检测抖动吸收掉，输出的框比原始检测框稳定
"""
import numpy as np
from typing import Tuple


class BBoxKalmanFilter:
    """
    检测框卡尔曼滤波器（常速度模型，8 维状态）

    使用方式：
        kf = BBoxKalmanFilter((x1, y1, x2, y2))
        kf.predict()          # 预测下一帧
        kf.update(new_bbox)   # 用真实检测框修正
        kf.bbox               # 取当前估计框
    """

    # 过程噪声协方差对角（越小越信任匀速模型，越大越信任检测框）
    Q_CX = 1.0
    Q_CY = 1.0
    Q_W = 1.0
    Q_H = 1.0
    Q_VX = 10.0
    Q_VY = 10.0
    Q_VW = 10.0
    Q_VH = 10.0

    # 观测噪声协方差（**按目标尺寸自适应**，见 :meth:`_make_observation_noise`）
    #
    # 检测框抖动的绝对幅度与目标尺寸成正比（船越大框抖得越厉害），
    # 固定 R 会让大目标被门限卡死（关联失败 → 航迹号乱跳），小目标则过度信任检测。
    R_RATIO = 0.05      # 抖动 ≈ 框尺寸的 5%
    R_MIN = 4.0         # 方差下限（σ=2px）
    R_MAX = 400.0       # 方差上限（σ=20px）

    def __init__(self, bbox: Tuple[int, int, int, int], dt: float = 1.0):
        """
        :param bbox: 初始检测框 (x1, y1, x2, y2)
        :param dt: 帧间隔（默认 1 帧）
        """
        self.dt = float(dt)
        self._x = np.zeros((8, 1), dtype=np.float64)
        # 协方差初始化（SORT 做法）：位置初值不确定（1），速度**高度**不确定（1000）。
        # 若速度的初始不确定度为 0，则位置-速度协方差恒为 0，卡尔曼增益的速度行永远为 0，
        # 速度永远学不出来 —— 滤波器会退化成恒位模型（预测不外推 → 目标一动就丢航迹）。
        self._P = np.eye(8, dtype=np.float64)
        self._P[4:, 4:] *= 1000.0

        x1, y1, x2, y2 = [float(v) for v in bbox]
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        w = max(x2 - x1, 1.0)
        h = max(y2 - y1, 1.0)

        self._x[:4, 0] = [cx, cy, w, h]

        # 状态转移矩阵 F：位置 += 速度 * dt
        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = self.dt

        # 过程噪声 Q
        self._Q = np.diag([
            self.Q_CX, self.Q_CY, self.Q_W, self.Q_H,
            self.Q_VX, self.Q_VY, self.Q_VW, self.Q_VH,
        ]).astype(np.float64)

        # 观测噪声 R（按初始尺寸生成，之后随估计尺寸自适应更新）
        self._R = self._make_observation_noise(w, h)

        # 观测矩阵 H：只观测 (cx, cy, w, h)
        self._H = np.zeros((4, 8), dtype=np.float64)
        self._H[0, 0] = self._H[1, 1] = self._H[2, 2] = self._H[3, 3] = 1.0

    # ------------------------------------------------------------------
    @property
    def state(self) -> np.ndarray:
        """当前状态向量 (8, 1)"""
        return self._x.copy()

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """当前估计框 (x1, y1, x2, y2)"""
        return self._bbox_from_state(self._x)

    def _make_observation_noise(self, w: float, h: float) -> np.ndarray:
        """
        按目标尺寸生成观测噪声协方差 R

        :param w: 当前估计宽度（像素）
        :param h: 当前估计高度（像素）
        :return: 4x4 对角协方差矩阵
        """
        w = max(float(w), 1.0)
        h = max(float(h), 1.0)
        var_x = min(max((self.R_RATIO * w) ** 2, self.R_MIN), self.R_MAX)
        var_y = min(max((self.R_RATIO * h) ** 2, self.R_MIN), self.R_MAX)
        var_w = min(max((self.R_RATIO * w) ** 2, self.R_MIN), self.R_MAX)
        var_h = min(max((self.R_RATIO * h) ** 2, self.R_MIN), self.R_MAX)
        return np.diag([var_x, var_y, var_w, var_h]).astype(np.float64)

    @staticmethod
    def _bbox_from_state(x: np.ndarray) -> Tuple[int, int, int, int]:
        """由状态向量换算成像素框"""
        cx, cy, w, h = x[0, 0], x[1, 0], x[2, 0], x[3, 0]
        w = max(float(w), 1.0)
        h = max(float(h), 1.0)
        x1 = int(round(cx - w / 2.0))
        y1 = int(round(cy - h / 2.0))
        x2 = int(round(cx + w / 2.0))
        y2 = int(round(cy + h / 2.0))
        return x1, y1, x2, y2

    # ------------------------------------------------------------------
    def predict(self) -> Tuple[int, int, int, int]:
        """
        预测下一时刻的状态

        :return: 预测框 (x1, y1, x2, y2)
        """
        try:
            self._x = self._F @ self._x
            self._P = self._F @ self._P @ self._F.T + self._Q
        except np.linalg.LinAlgError:
            # 数值异常时保持原状态，不能因为一次预测失败丢掉整条航迹
            pass

        # 协方差保持对称（数值误差会让它慢慢失去对称性）
        self._P = 0.5 * (self._P + self._P.T)

        # 宽高不允许为负（速度为负时预测会把尺寸推成负数）
        self._x[2, 0] = max(float(self._x[2, 0]), 1.0)
        self._x[3, 0] = max(float(self._x[3, 0]), 1.0)
        return self.bbox

    def update(self, bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """
        用真实检测框修正状态

        :param bbox: 检测框 (x1, y1, x2, y2)
        :return: 修正后的框
        """
        x1, y1, x2, y2 = [float(v) for v in bbox]
        z = np.array([
            [(x1 + x2) / 2.0],
            [(y1 + y2) / 2.0],
            [max(x2 - x1, 1.0)],
            [max(y2 - y1, 1.0)],
        ], dtype=np.float64)

        try:
            # 观测噪声随目标尺寸自适应
            self._R = self._make_observation_noise(float(z[2, 0]), float(z[3, 0]))

            y = z - self._H @ self._x                       # 新息
            S = self._H @ self._P @ self._H.T + self._R      # 新息协方差
            # 用 solve 代替 inv：数值更稳，S 接近奇异时也不会溢出
            K = self._P @ self._H.T @ np.linalg.solve(S, np.eye(S.shape[0]))
            self._x = self._x + K @ y

            # Joseph 形式更新：保证 P 始终对称正定
            # （用 (I-KH)P 会让 P 逐渐失去对称性，新息协方差随之失真，
            #   马氏距离甚至可能出现负值，门控会直接失效）
            I_KH = np.eye(8, dtype=np.float64) - K @ self._H
            self._P = I_KH @ self._P @ I_KH.T + K @ self._R @ K.T
            self._P = 0.5 * (self._P + self._P.T)
        except np.linalg.LinAlgError:
            # 奇异矩阵：退化成"直接采纳检测框"，保证航迹不中断
            self._x[:4, 0] = z[:, 0]
            # 同时把协方差重新放大，否则后续每次更新都会继续失败
            self._P = np.eye(8, dtype=np.float64)
            self._P[4:, 4:] *= 1000.0

        # 宽高不允许为负
        self._x[2, 0] = max(float(self._x[2, 0]), 1.0)
        self._x[3, 0] = max(float(self._x[3, 0]), 1.0)
        return self.bbox

    def mahalanobis_distance(self, bbox: Tuple[int, int, int, int]) -> float:
        """
        计算检测框与当前预测状态的马氏距离

        用于数据关联的门控：距离过大说明这个检测框多半不是同一条船。

        :param bbox: 检测框 (x1, y1, x2, y2)
        :return: 马氏距离平方（卡方分布意义下）
        """
        x1, y1, x2, y2 = [float(v) for v in bbox]
        z = np.array([
            [(x1 + x2) / 2.0],
            [(y1 + y2) / 2.0],
            [max(x2 - x1, 1.0)],
            [max(y2 - y1, 1.0)],
        ], dtype=np.float64)

        try:
            S = self._H @ self._P @ self._H.T + self._R
            S = 0.5 * (S + S.T)      # 对称化，抵消累积误差
            y = z - self._H @ self._x
            d2 = y.T @ np.linalg.solve(S, y)
            value = float(np.asarray(d2).reshape(-1)[0])
            if not np.isfinite(value):
                return float('inf')
            # 理论上 d2 ≥ 0；出现负值说明协方差已失真，这里夹到 0
            return max(value, 0.0)
        except np.linalg.LinAlgError:
            return float('inf')
