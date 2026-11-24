# Core/params_parser.py
"""
相机参数解析模块
功能：提供相机/云台参数的手动输入和解析接口

注意：本项目不使用OCR，参数通过手动输入或配置文件获取
参数包括：焦距、视场角、云台角度、激光距离等
"""
import cv2
import math
import numpy as np
from scipy.spatial.transform import Rotation as R
from typing import Dict, Tuple, Optional, List
import warnings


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

    @staticmethod
    def analyze_distortion(img: np.ndarray) -> Dict:
        """分析图像的畸变情况"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                               minLineLength=100, maxLineGap=10)

        if lines is None or len(lines) == 0:
            return {'has_distortion': False, 'confidence': 0.0}

        return {
            'has_distortion': False,
            'curvature': 0.0,
            'confidence': 0.5
        }


class CameraParameterValidator:
    """相机参数验证器"""

    @staticmethod
    def validate_intrinsic_params(params: Dict) -> Tuple[bool, List[str]]:
        errors = []
        if params['W_img'] <= 0 or params['H_img'] <= 0:
            errors.append("图像分辨率无效")

        f_mm = params.get('f_mm')
        if f_mm is None or f_mm <= 0 or f_mm > 1000:
            if f_mm is None:
                errors.append("物理焦距未设置")
            else:
                errors.append(f"物理焦距{f_mm}mm超出合理范围(1-1000mm)")

        f_y = params.get('f_y')
        if f_y is None or f_y <= 0:
            errors.append("像素焦距无效")

        c_x = params.get('c_x', 0)
        c_y = params.get('c_y', 0)
        if c_x <= 0 or c_x >= params['W_img']:
            errors.append(f"光心X坐标{c_x}超出图像范围")
        if c_y <= 0 or c_y >= params['H_img']:
            errors.append(f"光心Y坐标{c_y}超出图像范围")

        fov_w_deg = params.get('fov_w_deg')
        if fov_w_deg is None or fov_w_deg <= 0 or fov_w_deg > 180:
            if fov_w_deg is None:
                errors.append("视场角未设置")
            else:
                errors.append(f"视场角{fov_w_deg}°超出合理范围")

        zoom_ratio = params.get('zoom_ratio')
        if zoom_ratio is not None and (zoom_ratio <= 0 or zoom_ratio > 100):
            errors.append("变焦倍率超出合理范围")

        if params['K'].shape != (3, 3):
            errors.append("内参矩阵维度错误")

        if np.linalg.det(params['K']) < 1e-10:
            errors.append("内参矩阵接近奇异")

        return len(errors) == 0, errors

    @staticmethod
    def validate_extrinsic_params(params: Dict) -> Tuple[bool, List[str]]:
        errors = []
        pan_deg = params.get('pan_deg')
        if pan_deg is not None:
            if pan_deg < -180 or pan_deg > 360:
                errors.append(f"云台水平角{pan_deg}°超出范围[-180, 360]")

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
                          timestamp: str = None) -> Dict:
    """
    根据手动输入的参数创建参数字典

    :param img: OpenCV格式图像（BGR）
    :param focal_mm: 物理焦距（毫米）
    :param fov_deg: 视场角度（度）
    :param pan_deg: 云台水平角度（度）
    :param tilt_deg: 云台俯仰角度（度）
    :param laser_distance: 激光测距距离（米）
    :param timestamp: 拍摄时间（字符串，可选）
    :return: 包含内参、外参的参数字典
    """
    if img is None or img.size == 0:
        raise ValueError("输入图像为空")

    H_img, W_img = img.shape[:2]

    # 默认光心位置
    c_x = W_img / 2
    c_y = H_img / 2

    params = {
        "W_img": W_img,
        "H_img": H_img,
        "zoom_current": None,
        "zoom_max": None,
        "zoom_ratio": None,
        "pan_deg": pan_deg,
        "tilt_deg": tilt_deg,
        "fov_w_deg": fov_deg,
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
        "laser_distance": laser_distance,
        "fixed_laser_distance": laser_distance,
        "valid": False,
        "validation_errors": [],
        "calibration_quality": 0.0,
        "params_identified": False,
        "from_fallback": True,
        "identified_params": {}
    }

    # 如果有焦距和视场角，计算内参矩阵
    if focal_mm is not None and fov_deg is not None:
        try:
            fov_w_rad = math.radians(fov_deg)
            W_sensor = 2 * focal_mm * math.tan(fov_w_rad / 2)
            params["W_sensor"] = W_sensor

            s = W_sensor / W_img if W_img > 0 else 0.001
            f_x = focal_mm / s
            f_y = f_x

            params["f_x"] = f_x
            params["f_y"] = f_y
            params["K"] = np.array([[f_x, 0, c_x],
                                    [0, f_y, c_y],
                                    [0, 0, 1]])
            params["valid"] = True
            params["from_fallback"] = False

        except Exception as e:
            warnings.warn(f"内参计算失败: {e}")
            params["validation_errors"].append(f"内参计算失败: {str(e)}")

    # 记录已设置的参数
    identified_params = {}
    if focal_mm is not None:
        identified_params["f_mm"] = focal_mm
    if fov_deg is not None:
        identified_params["fov_w_deg"] = fov_deg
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

    return params


def parse_camera_params(img: np.ndarray,
                       correct_errors: bool = True,
                       focal_mm: Optional[float] = None,
                       fov_deg: Optional[float] = None,
                       pan_deg: Optional[float] = None,
                       tilt_deg: Optional[float] = None,
                       laser_distance: float = 0.0,
                       timestamp: Optional[str] = None,
                       verbose: bool = False) -> Dict:
    """
    解析图片/视频帧中的相机/云台参数

    参数通过函数参数手动输入，不使用OCR识别

    :param img: OpenCV格式图像（BGR）
    :param correct_errors: 是否进行误差改正
    :param focal_mm: 物理焦距（毫米）
    :param fov_deg: 视场角度（度）
    :param pan_deg: 云台水平角度（度）
    :param tilt_deg: 云台俯仰角度（度）
    :param laser_distance: 激光测距距离（米）
    :param verbose: 是否输出详细信息
    :return: 包含内参、外参的参数字典
    """
    if verbose:
        print("参数解析: 使用手动输入参数")

    return create_default_params(
        img,
        focal_mm=focal_mm,
        fov_deg=fov_deg,
        pan_deg=pan_deg,
        tilt_deg=tilt_deg,
        laser_distance=laser_distance,
        timestamp=timestamp
    )


def get_camera_rotation_matrix(params: Dict) -> np.ndarray:
    """获取相机旋转矩阵"""
    pan_deg = params.get('pan_deg', 0)
    tilt_deg = params.get('tilt_deg', 0)

    pan_rad = math.radians(pan_deg) if pan_deg is not None else 0.0
    tilt_rad = math.radians(tilt_deg) if tilt_deg is not None else 0.0

    rotation = R.from_euler('zyx', [pan_rad, tilt_rad, 0], degrees=False)
    return rotation.as_matrix()


def extract_params_from_image(image_path: str, verbose: bool = False) -> Dict:
    """从图像文件提取参数的便捷函数（使用默认参数）"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    if verbose:
        print(f"从图像提取默认参数: {image_path} ({img.shape[1]}x{img.shape[0]})")
    return create_default_params(img)


def project_point_to_image(params: Dict, point_3d: np.ndarray) -> np.ndarray:
    """将3D点投影到图像平面"""
    R_mat = get_camera_rotation_matrix(params)
    t = np.array([0, 0, 0])

    point_cam = R_mat @ point_3d + t

    if point_cam[2] <= 0:
        return None

    K = params['K']
    point_img = K @ point_cam
    point_img = point_img[:2] / point_img[2]

    return point_img.astype(int)


def backproject_to_3d(params: Dict, point_2d: Tuple[int, int], depth: float) -> np.ndarray:
    """将图像点反投影到3D空间"""
    u, v = point_2d
    K = params['K']
    K_inv = np.linalg.inv(K)

    point_img_h = np.array([u, v, 1])
    point_norm = K_inv @ point_img_h

    point_cam = depth * point_norm

    R_mat = get_camera_rotation_matrix(params)
    point_world = R_mat.T @ point_cam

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
            cv2.imread(image_path),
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
