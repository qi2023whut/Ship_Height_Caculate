# Core/correction/systematic.py
"""
系统性误差估计（标定类误差）

系统性误差来自**设备标定**本身的不确定度，与环境量一样：
只做**不确定度评估与界面展示**，不参与 H = (h + e1 + e2 + e3) · d / f 的改正求和。

三项误差及其传播：

1. 焦距相对误差 focal_error（量纲 1/1，无量纲）
       测高公式 H = h·d/f 对焦距成反比，故焦距的相对误差直接等量传递到高度：
           ΔH_focal = H · focal_error

2. 主点偏移 center_error（单位：像素）
       主点偏移使像点位置系统性偏移，其对应的物方偏移量为
           ΔH_center = center_error · d / f_px
       （d/f_px 即距离 d 处的米/像素比例）

3. 角度误差 angle_error（单位：度）
       角度误差引起的高度误差按切线关系传播：
           ΔH_angle = d · tan(θ_err)
       其中 θ_err 为角度误差（弧度）。

三项默认全为 0（未标定即无系统误差），但计算路径**真实存在**：
一旦通过 set_calibration 写入标定残差，estimate_height_error 立即返回非零结果。
"""
import math
from typing import Dict, Optional


class SystematicErrorCorrector:
    """
    系统性误差估计器

    缺省值全部为 0，表示"尚未标定"；标定后由 set_calibration 写入残差。
    """

    def __init__(self,
                 focal_error: float = 0.0,
                 center_error: float = 0.0,
                 angle_error: float = 0.0):
        """
        :param focal_error: 焦距相对误差（无量纲，如 0.002 表示 0.2%）
        :param center_error: 主点偏移（像素）
        :param angle_error: 角度误差（度）
        """
        self.focal_error = float(focal_error)
        self.center_error = float(center_error)
        self.angle_error = float(angle_error)

    # ==================================================================
    def set_calibration(self,
                        focal_error: Optional[float] = None,
                        center_error: Optional[float] = None,
                        angle_error: Optional[float] = None) -> None:
        """
        写入标定残差（None 表示保持原值）

        :param focal_error: 焦距相对误差（无量纲）
        :param center_error: 主点偏移（像素）
        :param angle_error: 角度误差（度）
        """
        if focal_error is not None:
            self.focal_error = float(focal_error)
        if center_error is not None:
            self.center_error = float(center_error)
        if angle_error is not None:
            self.angle_error = float(angle_error)

    def reset(self) -> None:
        """清零全部标定残差（回到"未标定"状态）"""
        self.focal_error = 0.0
        self.center_error = 0.0
        self.angle_error = 0.0

    # ==================================================================
    def estimate_height_error(self,
                               height_m: float,
                               distance_m: float,
                               focal_px: float) -> float:
        """
        由三项系统性误差传播出的测高不确定度（米）

        三项误差相互独立，按平方和开根（RSS）合成。

        :param height_m: 测得高度（米）
        :param distance_m: 测距距离（米）
        :param focal_px: 焦距（像素）
        :return: 合成测高不确定度（米）
        """
        parts = self.estimate_height_error_parts(height_m, distance_m, focal_px)
        return math.sqrt(sum(v * v for v in parts.values()))

    def estimate_height_error_parts(self,
                                     height_m: float,
                                     distance_m: float,
                                     focal_px: float) -> Dict[str, float]:
        """
        分别给出三项系统性误差的贡献（米）

        :param height_m: 测得高度（米）
        :param distance_m: 测距距离（米）
        :param focal_px: 焦距（像素）
        :return: {'focal':…, 'center':…, 'angle':…}（米）
        """
        height = float(height_m)
        distance = float(distance_m)
        focal = float(focal_px)

        # 1) 焦距相对误差 → 高度相对误差（H ∝ 1/f）
        focal_err = height * self.focal_error

        # 2) 主点偏移（像素）→ 米制高度误差
        if focal > 0.0:
            meters_per_pixel = distance / focal
        else:
            meters_per_pixel = 0.0
        center_err = self.center_error * meters_per_pixel

        # 3) 角度误差（度）→ d·tan(θ)
        angle_rad = math.radians(self.angle_error)
        angle_err = distance * math.tan(angle_rad)

        return {
            'focal': focal_err,
            'center': center_err,
            'angle': angle_err,
        }

    # ==================================================================
    def summary(self) -> Dict[str, float]:
        """
        汇总当前标定状态

        :return: 含三项标定残差与是否已标定的字典
        """
        return {
            'focal_error': self.focal_error,
            'center_error': self.center_error,
            'angle_error': self.angle_error,
            'calibrated': bool(self.focal_error or self.center_error or self.angle_error),
        }
