# Core/camera/params_parser.py
"""
相机参数解析模块

职责：把"焦距 / 视场角 / 云台角度 / 激光距离"组装成相机内参 K 与外参 R|t，
并提供手动输入、合法性校验、投影与反投影接口。

参数来源有两条，二者在本模块内是等价的：
  1. OCR：从画面 OSD 上读到的参数（由 ``Core/ocr`` 解析后传进来）
  2. 手动：用户在界面上手动填写的参数（UI 勾选"手动修正"后覆盖 OCR 结果）

即：本项目**使用** OCR 识别 OSD 参数，OCR 结果最终会流到本模块参与测高；
本模块自身不负责识别，只负责参数解析与几何计算。

几何约定（全项目统一，``Core/measurement/geometry.py`` 同此约定）：

* 外参旋转矩阵 R 的语义统一为 **camera→world**（相机坐标系 → 世界坐标系）：
    - 云台姿态：R_c2w = Rz(pan) @ Ry(tilt)（先方位后俯仰）
    - 世界 → 相机：P_cam = R_c2w^T · (P_world - t)
    - 相机 → 世界：P_world = R_c2w · P_cam + t
* 内参 K = [[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]]，主点为 (c_x, c_y)，
  X 方向对应图像列 u，Y 方向对应图像行 v。
"""
import cv2
import math
import numpy as np
from scipy.spatial.transform import Rotation as R

from ..utils.image_io import imread_unicode
from ..utils.fov import (  # noqa: F401  (对外转出，保持既有 import 路径可用)
    DEFAULT_SENSOR_WIDTH_MM,
    FOV_AXIS_DIAGONAL,
    FOV_AXIS_HORIZONTAL,
    FOV_AXIS_VERTICAL,
    SENSOR_WIDTH_MAX_MM,
    SENSOR_WIDTH_MIN_MM,
    convert_fov_to_horizontal,
    implied_sensor_width_mm,
)
from typing import Dict, Tuple, Optional, List
import warnings


# ---------------------------------------------------------------------------
# 视场角与像幅的几何约定
#
# 像素焦距 f 的定义（全项目唯一口径）：
#
#       f = (W_img / 2) / tan(fov_h / 2)          fov_h = **水平**视场角
#
# OSD 上报的视场角可能是**水平 / 垂直 / 对角**三种，直接当成水平用会让
# 像素焦距差一个像幅比（16:9 → 1.78 倍），测高结果同样差这么多倍。
# 因此必须先识别轴向，再换算成水平视场角。
#
# 约定：像元为方形（f_x == f_y），于是
#       tan(fov_v / 2) = tan(fov_h / 2) / aspect
#       tan(fov_d / 2) = tan(fov_h / 2) · sqrt(1 + 1/aspect²)
# 其中 aspect = W_img / H_img。
# ---------------------------------------------------------------------------

#: 视场角轴向、传感器宽度缺省值、换算公式统一放在 ``Core/utils/fov.py``，
#: OCR 侧与相机侧共用同一份实现，避免两条链路口径跑偏。


class CameraCalibrationChecker:
    """相机标定检查器"""

    @staticmethod
    def check_focal_length_accuracy(params: Dict) -> float:
        """检查焦距计算的准确性"""
        f_from_fov = params.get('f_mm')
        f_y = params.get('f_y')
        W_sensor = params.get('W_sensor', 0)
        W_img = params.get('W_img', 1)

        if f_from_fov is None or f_y is None or f_y <= 0 or W_sensor <= 0:
            return 0.0

        f_from_ratio = (f_y * W_sensor) / W_img
        if f_from_fov <= 0:
            return 0.0

        relative_error = abs(f_from_fov - f_from_ratio) / f_from_fov
        confidence = max(0, 1 - relative_error * 5)
        return confidence

    @staticmethod
    def check_principal_point_accuracy(img: np.ndarray, params: Dict) -> float:
        """通过图像分析检查光心位置的准确性"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        M = cv2.moments(edges)
        if M['m00'] == 0:
            return 0.5

        centroid_x = M['m10'] / M['m00']
        centroid_y = M['m01'] / M['m00']

        distance = np.sqrt((centroid_x - params.get('c_x', 0))**2 +
                          (centroid_y - params.get('c_y', 0))**2)

        max_distance = min(img.shape[0], img.shape[1]) / 4
        confidence = max(0, 1 - distance / max_distance)

        return confidence

class CameraParameterValidator:
    """相机参数验证器"""

    @staticmethod
    def validate_intrinsic_params(params: Dict) -> Tuple[bool, List[str]]:
        errors = []
        W_img = params.get('W_img') or 0
        H_img = params.get('H_img') or 0
        if W_img <= 0 or H_img <= 0:
            errors.append("图像分辨率无效")

        f_mm = params.get('f_mm')
        fov_w_deg = params.get('fov_w_deg')

        # 焦距与视场角**二选一即可**：
        #   有水平视场角 → f = W_img / (2·tan(fov_h/2))，与物理焦距无关；
        #   有物理焦距   → f = f_mm · W_img / W_sensor，需要传感器宽度。
        # 两者都没有才无法定出像素焦距。
        has_focal = (f_mm is not None and float(f_mm) > 0)
        has_fov = (fov_w_deg is not None and 0 < float(fov_w_deg) <= 180)

        # 范围与 OCR 解析器保持一致（1-2000mm）：
        # 之前这里是 1-1000mm，而 OCR 能解析出 1200mm 的长焦焦距，
        # 结果"识别成功却被判为非法"，用户无从下手。
        if f_mm is not None:
            try:
                f_value = float(f_mm)
            except (TypeError, ValueError):
                f_value = 0.0
            if f_value <= 0 or f_value > 2000:
                errors.append(f"物理焦距{f_mm}mm超出合理范围(1-2000mm)")

        if fov_w_deg is not None:
            try:
                fov_value = float(fov_w_deg)
            except (TypeError, ValueError):
                fov_value = 0.0
            if fov_value <= 0 or fov_value > 180:
                errors.append(f"视场角{fov_w_deg}°超出合理范围")

        if not has_focal and not has_fov:
            errors.append("物理焦距与视场角均未设置，无法确定像素焦距")

        f_y = params.get('f_y')
        if f_y is None or f_y <= 0:
            errors.append("像素焦距无效")

        c_x = params.get('c_x', 0)
        c_y = params.get('c_y', 0)
        if W_img > 0 and (c_x <= 0 or c_x >= W_img):
            errors.append(f"光心X坐标{c_x}超出图像范围")
        if H_img > 0 and (c_y <= 0 or c_y >= H_img):
            errors.append(f"光心Y坐标{c_y}超出图像范围")

        zoom_ratio = params.get('zoom_ratio')
        # 与 OCR 解析器一致（0.1-200 倍）
        if zoom_ratio is not None and (zoom_ratio <= 0 or zoom_ratio > 200):
            errors.append("变焦倍率超出合理范围")

        K = params.get('K')
        if K is None:
            errors.append("内参矩阵缺失")
        else:
            K = np.asarray(K, dtype=float)
            if K.shape != (3, 3):
                errors.append("内参矩阵维度错误")
            elif np.linalg.det(K) < 1e-10:
                errors.append("内参矩阵接近奇异")

        return len(errors) == 0, errors

    @staticmethod
    def check_intrinsic_consistency(params: Dict) -> Tuple[bool, str]:
        """
        物理焦距与视场角的**一致性自检**

        由二者反推传感器宽度 W_sensor = 2·f_mm·tan(fov_h/2)。
        若结果明显超出物理可能范围（<2mm 或 >50mm），说明 OSD 上报的
        两个量互相矛盾（常见原因：OSD 报的是等效焦距、或视场角其实是
        垂直/对视角、或单位不是度）。此时**不能**同时采信。

        注意：这不是"参数非法"，而是一个**提示**：像元焦距只由视场角决定，
        高度只受视场角影响；焦距用于反推传感器宽度与自检。

        :param params: 参数字典
        :return: (是否自洽, 说明文字)
        """
        f_mm = params.get('f_mm')
        fov_h_deg = params.get('fov_w_deg')
        if f_mm is None or fov_h_deg is None:
            return True, '缺少焦距或视场角，跳过一致性自检'

        width = implied_sensor_width_mm(f_mm, fov_h_deg)
        if width is None:
            return True, '焦距或视场角取值无效，跳过一致性自检'

        if width < SENSOR_WIDTH_MIN_MM or width > SENSOR_WIDTH_MAX_MM:
            return False, (f"焦距{f_mm}mm与水平视场角{fov_h_deg}°互相矛盾："
                           f"反推传感器宽度 {width:.1f}mm 超出合理范围"
                           f"({SENSOR_WIDTH_MIN_MM}~{SENSOR_WIDTH_MAX_MM}mm)，"
                           f"像元焦距只由视场角决定，请核对 OSD 视场角是否被误读")
        return True, f'一致性正常（反推传感器宽度 {width:.2f}mm）'

    @staticmethod
    def validate_extrinsic_params(params: Dict) -> Tuple[bool, List[str]]:
        errors = []
        pan_deg = params.get('pan_deg')
        if pan_deg is not None:
            # 与 OCR 解析器一致（-360 ~ 360°，云台方位角可绕一圈）
            if pan_deg < -360 or pan_deg > 360:
                errors.append(f"云台水平角{pan_deg}°超出范围[-360, 360]")

        tilt_deg = params.get('tilt_deg')
        if tilt_deg is not None:
            if tilt_deg < -90 or tilt_deg > 90:
                errors.append(f"云台俯仰角{tilt_deg}°超出范围[-90, 90]")

        return len(errors) == 0, errors


def create_default_params(img: np.ndarray,
                          focal_mm: Optional[float] = None,
                          fov_deg: Optional[float] = None,
                          pan_deg: Optional[float] = None,
                          tilt_deg: Optional[float] = None,
                          laser_distance: float = 0.0,
                          timestamp: str = None,
                          fov_axis: str = FOV_AXIS_HORIZONTAL,
                          sensor_width_mm: Optional[float] = None) -> Dict:
    """
    根据手动输入的参数创建参数字典

    内参计算遵循"**焦距与视场角二选一即可**"：

    * 有水平视场角 → ``f = W_img / (2·tan(fov_h/2))``，不需要传感器尺寸；
    * 只有物理焦距 → ``f = f_mm · W_img / W_sensor``，
      传感器宽度缺省取 :data:`DEFAULT_SENSOR_WIDTH_MM`（**假设值**），
      并在返回值里置 ``sensor_width_assumed=True``；
    * 两者都有 → 以视场角为准（与 ``detector.update_params`` 的优先级一致），
      同时用焦距反推传感器宽度供一致性自检。

    :param img: OpenCV格式图像（BGR）
    :param focal_mm: 物理焦距（毫米）
    :param fov_deg: 视场角度（度）；轴向由 ``fov_axis`` 指定
    :param pan_deg: 云台水平角度（度）
    :param tilt_deg: 云台俯仰角度（度）
    :param laser_distance: 激光测距距离（米）
    :param timestamp: 拍摄时间（字符串，可选）
    :param fov_axis: 视场角轴向：'h' 水平 / 'v' 垂直 / 'd' 对角
    :param sensor_width_mm: 传感器宽度（毫米），已知时优先使用
    :return: 包含内参、外参的参数字典
    """
    if img is None or img.size == 0:
        raise ValueError("输入图像为空")

    H_img, W_img = img.shape[:2]

    # 默认光心位置
    c_x = W_img / 2
    c_y = H_img / 2

    # 视场角先换算到水平轴（像素焦距只认水平视场角）
    aspect = (W_img / H_img) if H_img > 0 else 1.0
    fov_h_deg = convert_fov_to_horizontal(fov_deg, fov_axis, aspect)

    params = {
        "W_img": W_img,
        "H_img": H_img,
        "zoom_current": None,
        "zoom_max": None,
        "zoom_ratio": None,
        "pan_deg": pan_deg,
        "tilt_deg": tilt_deg,
        "fov_w_deg": fov_h_deg,
        "fov_deg": fov_h_deg,
        # fov_deg / fov_w_deg 的轴向恒为**水平**（像元焦距只认水平视场角）；
        # fov_axis_src 记录 OSD 上原始读数的轴向，仅供显示与排查。
        "fov_axis": FOV_AXIS_HORIZONTAL,
        "fov_axis_src": fov_axis or FOV_AXIS_HORIZONTAL,
        "f_mm": focal_mm,
        "timestamp": timestamp,
        "direction": None,
        "direction_angle": None,
        "f_x": 0.0,
        "f_y": 0.0,
        "c_x": c_x,
        "c_y": c_y,
        "K": np.eye(3),
        "W_sensor": 0.0,
        "sensor_width_assumed": False,
        "laser_distance": laser_distance,
        "fixed_laser_distance": laser_distance,
        "valid": False,
        "validation_errors": [],
        "calibration_quality": 0.0,
        "params_identified": False,
        "from_fallback": True,
        "identified_params": {}
    }

    # ---------------- 内参矩阵 ----------------
    if fov_h_deg is not None:
        # 路径 A：有水平视场角 → 直接反算像素焦距（不需要传感器尺寸）
        try:
            fov_rad = math.radians(fov_h_deg)
            f_px = (W_img / 2.0) / math.tan(fov_rad / 2.0)
            params["f_x"] = f_px
            params["f_y"] = f_px
            params["K"] = np.array([[f_px, 0, c_x],
                                    [0, f_px, c_y],
                                    [0, 0, 1]])
            params["valid"] = True
            params["from_fallback"] = False
            # 传感器宽度由焦距与视场角反推（供一致性自检与界面显示）
            implied_w = implied_sensor_width_mm(focal_mm, fov_h_deg)
            if implied_w is not None:
                params["W_sensor"] = implied_w
        except Exception as e:
            warnings.warn(f"内参计算失败: {e}")
            params["validation_errors"].append(f"内参计算失败: {str(e)}")

    elif focal_mm is not None:
        # 路径 B：只有物理焦距 → 借传感器宽度反推像素焦距
        try:
            if sensor_width_mm is not None and float(sensor_width_mm) > 0:
                W_sensor = float(sensor_width_mm)
                params["sensor_width_assumed"] = False
            else:
                W_sensor = DEFAULT_SENSOR_WIDTH_MM
                params["sensor_width_assumed"] = True

            s = W_sensor / W_img if W_img > 0 else 0.001
            f_px = float(focal_mm) / s

            params["W_sensor"] = W_sensor
            params["f_x"] = f_px
            params["f_y"] = f_px
            params["K"] = np.array([[f_px, 0, c_x],
                                    [0, f_px, c_y],
                                    [0, 0, 1]])
            # 反推水平视场角，回写以便界面显示与自检
            fov_back = math.degrees(2.0 * math.atan(W_sensor / (2.0 * float(focal_mm))))
            params["fov_w_deg"] = fov_back
            params["fov_deg"] = fov_back
            params["valid"] = True
            params["from_fallback"] = False
        except Exception as e:
            warnings.warn(f"内参计算失败: {e}")
            params["validation_errors"].append(f"内参计算失败: {str(e)}")

    # 记录已设置的参数
    identified_params = {}
    if focal_mm is not None:
        identified_params["f_mm"] = focal_mm
    if fov_h_deg is not None:
        identified_params["fov_w_deg"] = fov_h_deg
    if pan_deg is not None:
        identified_params["pan_deg"] = pan_deg
    if tilt_deg is not None:
        identified_params["tilt_deg"] = tilt_deg
    if timestamp is not None:
        identified_params["timestamp"] = timestamp

    params["identified_params"] = identified_params
    params["params_identified"] = len(identified_params) > 0

    # 验证参数
    is_valid, errors = CameraParameterValidator.validate_intrinsic_params(params)
    params["valid"] = is_valid
    params["validation_errors"].extend(errors)

    # 焦距 × 视场角 一致性自检（只是提示，不改变 valid）
    try:
        consistent, note = CameraParameterValidator.check_intrinsic_consistency(params)
        params["intrinsic_consistent"] = consistent
        params["consistency_note"] = note
    except Exception:
        params["intrinsic_consistent"] = True
        params["consistency_note"] = ''

    return params


def parse_camera_params(img: np.ndarray,
                       correct_errors: bool = True,
                       focal_mm: Optional[float] = None,
                       fov_deg: Optional[float] = None,
                       pan_deg: Optional[float] = None,
                       tilt_deg: Optional[float] = None,
                       laser_distance: float = 0.0,
                       timestamp: Optional[str] = None,
                       verbose: bool = False,
                       fov_axis: str = FOV_AXIS_HORIZONTAL,
                       sensor_width_mm: Optional[float] = None) -> Dict:
    """
    解析相机/云台参数

    参数由调用方传入（来源可以是 OCR 识别结果，也可以是用户手动填写）；
    本函数只做解析与校验，不做图像识别。

    :param img: OpenCV格式图像（BGR）
    :param correct_errors: 是否进行误差改正
    :param focal_mm: 物理焦距（毫米）
    :param fov_deg: 视场角度（度）
    :param pan_deg: 云台水平角度（度）
    :param tilt_deg: 云台俯仰角度（度）
    :param laser_distance: 激光测距距离（米）
    :param verbose: 是否输出详细信息
    :param fov_axis: 视场角轴向：'h' 水平 / 'v' 垂直 / 'd' 对角
    :param sensor_width_mm: 传感器宽度（毫米），已知时优先于缺省假设值
    :return: 包含内参、外参的参数字典
    """
    if verbose:
        source = "OCR 识别" if focal_mm is not None or fov_deg is not None else "默认值"
        print(f"参数解析: 使用{source}参数")

    return create_default_params(
        img,
        focal_mm=focal_mm,
        fov_deg=fov_deg,
        pan_deg=pan_deg,
        tilt_deg=tilt_deg,
        laser_distance=laser_distance,
        timestamp=timestamp,
        fov_axis=fov_axis,
        sensor_width_mm=sensor_width_mm
    )


def get_camera_rotation_matrix(params: Dict) -> np.ndarray:
    """
    获取云台姿态对应的旋转矩阵 R（**camera→world**）

    物理顺序：云台先绕**世界竖直轴 Z** 转方位角 pan，再绕**已旋转后的水平轴 Y**
    转俯仰角 tilt，因此

        R_c2w = Rz(pan) @ Ry(tilt)

    scipy 的欧拉角约定中，**大写**序列（'ZYX'）表示内旋（intrinsic），等价于
    按字母顺序左乘，即 Rz@Ry；**小写**（'zyx'）是外旋，得到的是 Ry@Rz，顺序相反。
    这里必须用大写 'ZYX'。

    与 ``Core/measurement/geometry.py::wcs_to_ccs`` 约定一致：
    R 同样是 camera→world，``P_ccs = R^T (P_wcs - t)``。

    :param params: 参数字典，需含 pan_deg / tilt_deg（可为 None）
    :return: 3x3 正交旋转矩阵（camera→world）
    """
    pan_deg = params.get('pan_deg', 0)
    tilt_deg = params.get('tilt_deg', 0)

    pan_rad = math.radians(pan_deg) if pan_deg is not None else 0.0
    tilt_rad = math.radians(tilt_deg) if tilt_deg is not None else 0.0

    # 大写 'ZYX' = 内旋序列 = Rz(pan) @ Ry(tilt)（先方位后俯仰）
    rotation = R.from_euler('ZYX', [pan_rad, tilt_rad, 0], degrees=False)
    return rotation.as_matrix()


def _get_camera_translation(params: Dict) -> np.ndarray:
    """
    取相机光心在世界坐标系中的位置 t（外参平移）

    当前参数体系只有云台角、没有杆臂/安装偏移，故默认零向量；
    若参数字典里带了 't'（3 元素）则优先使用。
    """
    t = params.get('t')
    if t is None:
        return np.zeros(3, dtype=float)
    t = np.asarray(t, dtype=float).reshape(3)
    return t


def extract_params_from_image(image_path: str, verbose: bool = False) -> Dict:
    """从图像文件提取参数的便捷函数（使用默认参数）"""
    img = imread_unicode(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    if verbose:
        print(f"从图像提取默认参数: {image_path} ({img.shape[1]}x{img.shape[0]})")
    return create_default_params(img)


def project_point_to_image(params: Dict, point_3d: np.ndarray) -> np.ndarray:
    """
    将世界坐标系的 3D 点投影到像素平面

    约定（R 的语义统一为 **camera→world**，见 get_camera_rotation_matrix）：

        P_cam = R_c2w^T · (P_world - t)          # 世界 → 相机
        p_img ~ K · P_cam                       # 针孔投影
        (u, v) = (p_img_x / p_img_z, p_img_y / p_img_z)

    与 :func:`backproject_to_3d` 严格互逆（往返误差 < 1e-6）。

    :param params: 参数字典，需含 K（内参）与 pan_deg / tilt_deg（外参）
    :param point_3d: 世界坐标 (3,)
    :return: 像素坐标 (u, v)，浮点（亚像素）；点在相机后方（z<=0）时返回 None
    """
    R_c2w = get_camera_rotation_matrix(params)
    t = _get_camera_translation(params)

    point_3d = np.asarray(point_3d, dtype=float).reshape(3)

    # 世界 → 相机（R 是 camera→world，故用转置）
    point_cam = R_c2w.T @ (point_3d - t)

    if point_cam[2] <= 0:
        return None

    K = np.asarray(params['K'], dtype=float)
    point_img = K @ point_cam
    point_img = point_img[:2] / point_img[2]

    return point_img.astype(float)


def backproject_to_3d(params: Dict, point_2d: Tuple[float, float], depth: float) -> np.ndarray:
    """
    将像素点反投影到世界坐标系（depth 为**沿视线的欧氏距离 / range**）

    约定（R 的语义统一为 **camera→world**）：

        ray = K^-1 · [u, v, 1]                 # 相机坐标系下的视线方向
        ray = ray / |ray|                      # 归一化成单位方向
        P_cam = depth · ray                    # depth 沿视线方向量取
        P_world = R_c2w · P_cam + t            # 相机 → 世界

    与 :func:`project_point_to_image` 严格互逆：把该点投影回去，得到的像素
    坐标与输入一致（往返误差 < 1e-6）。

    :param params: 参数字典，需含 K / pan_deg / tilt_deg
    :param point_2d: 像素坐标 (u, v)
    :param depth: 沿视线方向的欧氏距离（与单位一致，相机系下为米）
    :return: 世界坐标 (3,)
    """
    u, v = point_2d
    K = np.asarray(params['K'], dtype=float)
    K_inv = np.linalg.inv(K)

    point_img_h = np.array([u, v, 1.0], dtype=float)
    ray = K_inv @ point_img_h                 # 相机系方向向量（z 分量为 1）
    norm = float(np.linalg.norm(ray))
    if norm < 1e-12:
        raise ValueError("反投影失败：视线方向退化")
    ray = ray / norm                          # 单位方向

    point_cam = float(depth) * ray            # depth 沿视线方向（欧氏距离）

    R_c2w = get_camera_rotation_matrix(params)
    t = _get_camera_translation(params)
    point_world = R_c2w @ point_cam + t

    return point_world


def backproject_to_3d_by_z(params: Dict, point_2d: Tuple[float, float], z_depth: float) -> np.ndarray:
    """
    按**相机坐标系 Z 轴深度**反投影（与 :func:`backproject_to_3d` 的欧氏距离语义不同）

        ray = K^-1 · [u, v, 1]                 # 第三分量为 1
        P_cam = z_depth · ray                  # 分量 z 恰为 z_depth
        P_world = R_c2w · P_cam + t

    需要轴向深度（例如"沿光轴方向的平面距离"）的调用者请用本函数；
    需要沿视线的距离时用 :func:`backproject_to_3d`。

    :param params: 参数字典，需含 K / pan_deg / tilt_deg
    :param point_2d: 像素坐标 (u, v)
    :param z_depth: 相机坐标系下的 Z 深度
    :return: 世界坐标 (3,)
    """
    u, v = point_2d
    K = np.asarray(params['K'], dtype=float)
    K_inv = np.linalg.inv(K)

    point_img_h = np.array([u, v, 1.0], dtype=float)
    ray = K_inv @ point_img_h                 # 第三分量为 1
    point_cam = float(z_depth) * ray          # 分量 z = z_depth

    R_c2w = get_camera_rotation_matrix(params)
    t = _get_camera_translation(params)
    point_world = R_c2w @ point_cam + t

    return point_world


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = "test_image.jpg"

    try:
        # 使用默认参数创建参数字典
        params = create_default_params(
            imread_unicode(image_path),
            focal_mm=12.0,
            fov_deg=36.57,
            pan_deg=329.28,
            tilt_deg=5.53,
            laser_distance=1000.0
        )
        print("\n===== 参数解析结果 =====")
        print(f"图像尺寸: {params['W_img']} x {params['H_img']}")
        print(f"云台: {params.get('pan_deg')}° / {params.get('tilt_deg')}°")
        print(f"视场角: {params.get('fov_w_deg')}°")
        print(f"焦距: {params.get('f_mm')}mm")
        print(f"激光距离: {params.get('laser_distance')}m")
        print(f"参数有效: {params.get('valid')}")
    except Exception as e:
        print(f"测试失败: {e}")
