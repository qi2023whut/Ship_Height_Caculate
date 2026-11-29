# Core/measurement/geometry.py
"""
单目视觉测高几何（交底书步骤 D / E）

交底书步骤 E 的内容：

E1. 四个坐标系的定义与相互转换
    - WCS（世界坐标系）：以观测点为原点的三维笛卡尔系
    - CCS（相机坐标系）：以光心为原点、光轴为 Z 轴
    - ICS（图像坐标系）：以像平面主点为原点、XY 与像面平行的**归一化像平面坐标**
    - PCS（像素坐标系）：以图像左上角为原点，单位为像素

    外参约定（全项目统一）：R 表示 **camera→world** 旋转，
    P_ccs = R^T · (P_wcs - t)，P_wcs = R · P_ccs + t。

E2. 针孔模型测高公式
        H = h · d / f
    其中 h 为船舶水上部分在像面上的像素高度，d 为测距距离，f 为像素焦距。

E3. 终式（含误差改正）
        H = (h + e1 + e2 + e3) · d / f

本模块把这三个公式实现成**可单测**的纯函数，
检测器只负责取参数、调用函数、组织流程。
"""
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


# ============================================================================
# E1. 坐标系转换
# ============================================================================
#
# 全模块统一约定（与 ``Core/camera/params_parser.py`` **完全一致**）：
#
#   * 外参旋转矩阵 R 的语义统一为 **camera→world**（相机坐标系 → 世界坐标系）：
#       - 由云台角生成：R_c2w = Rz(pan) @ Ry(tilt)（先方位、后俯仰）
#       - 世界 → 相机：P_ccs = R_c2w^T · (P_wcs - t)
#       - 相机 → 世界：P_wcs = R_c2w · P_ccs + t
#     其中 t 是**光心在世界坐标系中的位置**。
#
#   * 四个坐标系：
#       WCS 世界坐标系：以观测点为原点的三维笛卡尔系
#       CCS 相机坐标系：以光心为原点、光轴为 Z 轴
#       ICS 图像坐标系：**归一化像平面坐标**，以光轴（主点方向）为原点、无量纲
#            ICS = (X/Z, Y/Z)
#       PCS 像素坐标系：以图像左上角为原点、单位为像素
#            PCS = (f_x · ICS_x + c_x, f_y · ICS_y + c_y)
#
#   * 主点一律按 **(c_x, c_y)** 顺序：c_x 对应图像列 u，c_y 对应图像行 v。
#     归一化像平面坐标 ↔ 像素坐标的转换一律围绕主点做加减（再乘/除焦距）。
# ============================================================================


def wcs_to_ccs(point_wcs: np.ndarray,
               rotation: Optional[np.ndarray] = None,
               translation: Optional[np.ndarray] = None) -> np.ndarray:
    """
    世界坐标系 → 相机坐标系

    P_ccs = R^T · (P_wcs - t)   （R 为 camera→world）

    :param point_wcs: (3,) 或 (N,3) 世界坐标
    :param rotation: 3x3 旋转矩阵 R（**camera→world**，None 表示单位阵）
    :param translation: (3,) 平移 t（光心在世界系中的位置，None 表示零向量）
    :return: 相机坐标
    """
    p = np.asarray(point_wcs, dtype=np.float64)
    single = p.ndim == 1
    if single:
        p = p.reshape(1, 3)

    R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    t = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64).reshape(3)

    # 行向量写法 (p - t) @ R 等价于 R^T (p - t)
    out = (p - t) @ R
    return out[0] if single else out


def ccs_to_wcs(point_ccs: np.ndarray,
               rotation: Optional[np.ndarray] = None,
               translation: Optional[np.ndarray] = None) -> np.ndarray:
    """
    相机坐标系 → 世界坐标系（:func:`wcs_to_ccs` 的逆变换）

    P_wcs = R · P_ccs + t   （R 为 camera→world）

    :param point_ccs: (3,) 或 (N,3) 相机坐标
    :param rotation: 3x3 旋转矩阵 R（camera→world，None 表示单位阵）
    :param translation: (3,) 平移 t（光心在世界系中的位置，None 表示零向量）
    :return: 世界坐标
    """
    p = np.asarray(point_ccs, dtype=np.float64)
    single = p.ndim == 1
    if single:
        p = p.reshape(1, 3)

    R = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    t = np.zeros(3) if translation is None else np.asarray(translation, dtype=np.float64).reshape(3)

    out = p @ R.T + t
    return out[0] if single else out


def ccs_to_ics(point_ccs: np.ndarray,
               focal_px: float,
               principal_point: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    相机坐标系 → 图像坐标系（**归一化像平面坐标**，无量纲）

    标准针孔流程：先投影到像素坐标，再相对主点归一化、除去焦距：

        u = f · X/Z + c_x,   v = f · Y/Z + c_y
        ICS = ((u - c_x)/f, (v - c_y)/f) = (X/Z, Y/Z)

    :param point_ccs: (3,) 或 (N,3) 相机坐标
    :param focal_px: 像素焦距 f
    :param principal_point: 主点 (c_x, c_y)（None 表示 (0,0)）
    :return: 图像坐标（归一化像平面坐标）
    """
    p = np.asarray(point_ccs, dtype=np.float64)
    single = p.ndim == 1
    if single:
        p = p.reshape(1, 3)

    c_x, c_y = (0.0, 0.0) if principal_point is None else principal_point
    f = float(focal_px)

    z = p[:, 2]
    z = np.where(np.abs(z) < 1e-9, 1e-9, z)

    if f <= 0:
        # 无焦距时退化为纯归一化像平面坐标
        x = p[:, 0] / z
        y = p[:, 1] / z
    else:
        u = f * p[:, 0] / z + c_x
        v = f * p[:, 1] / z + c_y
        x = (u - c_x) / f
        y = (v - c_y) / f

    out = np.stack([x, y], axis=-1)
    return out[0] if single else out


def ics_to_pcs(point_ics: np.ndarray,
               focal_px: float,
               principal_point: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    图像坐标系（归一化像平面坐标） → 像素坐标系

    u = f_x · x + c_x,  v = f_y · y + c_y

    :param point_ics: (2,) 或 (N,2) 图像坐标
    :param focal_px: 像素焦距 f
    :param principal_point: 主点 (c_x, c_y)（None 表示 (0,0)）
    :return: 像素坐标
    """
    p = np.asarray(point_ics, dtype=np.float64)
    single = p.ndim == 1
    if single:
        p = p.reshape(1, 2)

    c_x, c_y = (0.0, 0.0) if principal_point is None else principal_point
    f = float(focal_px)
    out = np.stack([f * p[:, 0] + c_x, f * p[:, 1] + c_y], axis=-1)
    return out[0] if single else out


def pcs_to_ics(point_pcs: np.ndarray,
               focal_px: float,
               principal_point: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    像素坐标系 → 图像坐标系（归一化像平面坐标）

    x = (u - c_x) / f_x,  y = (v - c_y) / f_y

    :param point_pcs: (2,) 或 (N,2) 像素坐标
    :param focal_px: 像素焦距 f
    :param principal_point: 主点 (c_x, c_y)（None 表示 (0,0)）
    :return: 图像坐标（归一化像平面坐标）
    """
    p = np.asarray(point_pcs, dtype=np.float64)
    single = p.ndim == 1
    if single:
        p = p.reshape(1, 2)

    c_x, c_y = (0.0, 0.0) if principal_point is None else principal_point
    f = float(focal_px)
    if f <= 0:
        raise ValueError("像素焦距必须为正，无法由像素坐标反算归一化像平面坐标")
    out = np.stack([(p[:, 0] - c_x) / f, (p[:, 1] - c_y) / f], axis=-1)
    return out[0] if single else out


def ccs_to_pcs(point_ccs: np.ndarray,
               focal_px: float,
               principal_point: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """
    相机坐标系 → 像素坐标系（一步到位）

    等价于 ``ics_to_pcs(ccs_to_ics(...))``。

    :param point_ccs: (3,) 或 (N,3) 相机坐标
    :param focal_px: 像素焦距 f
    :param principal_point: 主点 (c_x, c_y)
    :return: 像素坐标
    """
    ics = ccs_to_ics(point_ccs, focal_px, principal_point)
    return ics_to_pcs(ics, focal_px, principal_point)


# ============================================================================
# E2 / E3. 测高公式
# ============================================================================

@dataclass
class HeightMeasurement:
    """一次测高的结果"""
    pixel_height: float = 0.0      # 像素高度
    metric_height: float = 0.0     # 未改正的米制高度
    distance: float = 0.0          # 测距距离（米）
    focal_px: float = 0.0          # 像素焦距
    valid: bool = False            # 参数是否有效
    note: str = ''                 # 说明

    def to_dict(self) -> Dict:
        return {
            'pixel_height': self.pixel_height,
            'metric_height': self.metric_height,
            'distance': self.distance,
            'focal_px': self.focal_px,
            'valid': self.valid,
            'note': self.note,
        }


class PinholeHeightModel:
    """
    针孔模型测高器

    提供两种等价可用的测高方式：

    1. **平行投影近似**（交底书 E2 的公式）
           H = h · d / f
       适用于船体垂直于光轴、且船离光轴较远的情况。

    2. **逐点射线模型**（本工程原有做法，精度更高）
           h(y) = d · tan(tilt + atan((y - c_y) / f))
       上下边缘各算一次再相减。
       当相机有俯仰角时，这个模型能正确反映"上下边缘到光轴的视角差"，
       比平行投影近似更贴近真实几何。

    两种模型在 tilt=0 且小视场时结果一致。
    """

    def __init__(self, params: Optional[Dict] = None):
        """
        :param params: 相机参数字典，需含 f_y / c_y / tilt_deg / used_distance
        """
        p = params or {}
        self.focal_px = float(p.get('f_y') or p.get('f_x') or 0.0)
        self.principal_y = float(p.get('c_y') or 0.0)
        tilt_deg = p.get('tilt_deg')
        self.tilt_rad = math.radians(float(tilt_deg)) if tilt_deg is not None else 0.0

        # 测距距离必须来自真实测距（激光 / AIS）。
        # 早先这里在缺失时**编造** 1000m，于是参数不全时依然会算出一个
        # 看起来正常的"高度"——那是没有依据的数字。现在缺失即失效
        # （is_valid 为 False），由调用方明确提示"缺少测距距离"。
        distance = p.get('used_distance')
        if distance is None:
            distance = p.get('laser_distance')
        try:
            self.distance = float(distance) if distance is not None else 0.0
        except (TypeError, ValueError):
            self.distance = 0.0

    # ------------------------------------------------------------------
    @property
    def is_valid(self) -> bool:
        """参数是否足以测高"""
        return self.focal_px > 0 and self.distance > 0

    # ------------------------------------------------------------------
    def metric_height(self, pixel_height: float) -> float:
        """
        平行投影近似测高：H = h · d / f

        :param pixel_height: 像素高度
        :return: 米制高度；参数无效时返回 0
        """
        if not self.is_valid:
            return 0.0
        return abs(float(pixel_height)) * self.distance / self.focal_px

    # ------------------------------------------------------------------
    def ray_height(self, y_row: float) -> float:
        """
        逐点射线模型：求某一行像素对应的米制高度

        h(y) = d · tan(tilt + atan((y - c_y) / f))

        :param y_row: 像素行号
        :return: 米制高度（相对光轴的高度）
        """
        if not self.is_valid:
            return 0.0
        delta_theta = math.atan((float(y_row) - self.principal_y) / self.focal_px)
        return self.distance * math.tan(self.tilt_rad + delta_theta)

    # ------------------------------------------------------------------
    def height_between(self, y_top: float, y_water: float,
                       use_ray_model: bool = True) -> HeightMeasurement:
        """
        由上下边缘的像素位置求水上高度

        :param y_top: 船顶行号
        :param y_water: 水线行号
        :param use_ray_model: True 用逐点射线模型，False 用平行投影近似
        :return: HeightMeasurement
        """
        pixel_height = abs(float(y_water) - float(y_top))
        result = HeightMeasurement(
            pixel_height=pixel_height,
            distance=self.distance,
            focal_px=self.focal_px,
            valid=self.is_valid,
        )

        if not self.is_valid:
            result.note = '焦距或距离无效'
            return result

        if use_ray_model:
            h_top = self.ray_height(y_top)
            h_water = self.ray_height(y_water)
            result.metric_height = abs(h_top - h_water)
            result.note = '逐点射线模型'
        else:
            result.metric_height = self.metric_height(pixel_height)
            result.note = '平行投影近似 H=h*d/f'

        return result

    # ------------------------------------------------------------------
    @staticmethod
    def final_height(pixel_height: float,
                     e1: float = 0.0,
                     e2: float = 0.0,
                     distance: float = 0.0,
                     focal_px: float = 0.0) -> float:
        """
        终式：H = (h + e1 + e2) · d / f

        只有**两路**误差改正参与：边缘误差 e1 与姿态误差 e2。
        相机倾角（透视）与镜头畸变已整体移除，不再有 e3。

        :param pixel_height: 像素高度 h
        :param e1: 边缘误差（像素）
        :param e2: 姿态误差（像素）
        :param distance: 距离 d（米）
        :param focal_px: 像素焦距 f
        :return: 改正后的高度（米）
        """
        if focal_px <= 0:
            return 0.0
        corrected_pixel_height = float(pixel_height) + float(e1) + float(e2)
        return corrected_pixel_height * float(distance) / float(focal_px)

    # ------------------------------------------------------------------
    @staticmethod
    def attitude_angle(height: float, distance: float,
                       is_pixel: bool = False, focal_px: float = 0.0) -> float:
        """
        交底书 F2 用到的姿态角：θ = arcsin(H / d)

        注意：公式里的 H 必须是**米**。直接拿像素高度代入 arcsin(h/d)
        量纲不成立（像素除以米），算出的角度没有物理意义。

        :param height: 目标高度。默认按**米**解释；
                       ``is_pixel=True`` 时视为像素高度，
                       先按 H = h·d/f 换算成米再代入公式。
        :param distance: 距离（米）
        :param is_pixel: 输入是否为像素高度（默认 False，即米）
        :param focal_px: 像素焦距（is_pixel=True 时必填，否则返回 0）
        :return: 姿态角（弧度）
        """
        if distance <= 0:
            return 0.0
        height_m = float(height)
        if is_pixel:
            focal = float(focal_px or 0.0)
            if focal <= 0:
                return 0.0
            height_m = abs(height_m) * float(distance) / focal
        ratio = height_m / float(distance)
        ratio = max(-1.0, min(1.0, ratio))
        return math.asin(ratio)
