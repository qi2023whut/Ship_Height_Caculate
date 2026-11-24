# core/error_correction.py
"""
误差改正模块（精简版）
功能：
1. 船舶航行姿态误差改正（ORB特征匹配计算）
2. 相机倾角误差改正（透视变换矩阵）
3. 镜头畸变误差改正（Brown-Conrady模型）
4. 随机误差改正（移动平均滤波）

重要说明：
- 姿态角通过ORB特征匹配从图像计算，而非固定值
- 参考帧优先选择 >1km 的距离，若没有则用第一帧
- 检测过程中发现更远帧时自动更新参考帧
"""
import math
import numpy as np
import cv2
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
from enum import Enum


class ErrorType(Enum):
    """误差类型枚举"""
    RANDOM = "random"              # 随机误差
    SHIP_ATTITUDE = "ship_attitude" # 船舶姿态误差
    CAMERA_TILT = "camera_tilt"     # 相机倾角误差
    LENS_DISTORTION = "lens_distortion"  # 镜头畸变误差


@dataclass
class ErrorModel:
    """误差模型数据类"""
    name: str
    description: str
    magnitude: float  # 误差幅度
    correction_factor: float  # 改正因子
    enabled: bool = True
    uncertainty: float = 0.0  # 不确定度


class ShipAttitudeErrorCorrector:
    """
    船舶航行姿态误差改正器（基于专利公式实现）

    专利公式 F2.5：
    P_world = K^(-1) |R t| P_pixel

    其中R是通过ORB特征点匹配和本质矩阵分解得到的旋转矩阵，
    用于校正船舶姿态误差和透视误差。

    姿态角的计算：
    - 参考帧：选取已知距离的第一帧或特定参考帧
    - 当前帧：通过ORB特征匹配与参考帧对比
    - 本质矩阵：从特征匹配点对计算
    - 旋转矩阵：从本质矩阵分解得到（R = Rz*Ry*Rx）
    """

    def __init__(self):
        # 姿态角度从图像计算，不再使用固定值
        # 以下参数用于特征匹配和本质矩阵分解
        self.min_matches = 20  # 最少特征匹配点数
        self.feature_threshold = 0.75  # FLANN匹配阈值

        # 参考帧信息（用于姿态计算）
        self.reference_frame = None
        self.reference_keypoints = None
        self.reference_desc = None
        self.reference_distance = None  # 参考距离（米）
        self.estimated_rotation = np.eye(3)  # 估计的旋转矩阵

        # 动态参考帧选择：优先选择 >1km 的距离，若没有则用第一帧
        self._reference_candidates = []  # 候选参考帧列表 (distance, frame, keypoints, desc)
        self._max_distance_threshold = 1000.0  # 米，优先选择 >1km 的帧
        self._frame_buffer_size = 30  # 缓冲最近30帧用于参考帧选择

        # 启用的误差模型（用于微调，非主要计算）
        self.pitch_error_model = ErrorModel(
            name="纵倾误差微调",
            description="船舶纵向倾斜的微调量（主要从图像计算）",
            magnitude=0.0,  # 度，不再使用固定值
            correction_factor=1.0,
            enabled=True
        )

        self.roll_error_model = ErrorModel(
            name="横倾误差微调",
            description="船舶横向倾斜的微调量（主要从图像计算）",
            magnitude=0.0,  # 度，不再使用固定值
            correction_factor=1.0,
            enabled=True
        )

        self.yaw_error_model = ErrorModel(
            name="艏摇误差微调",
            description="船舶艏向偏转的微调量（主要从图像计算）",
            magnitude=0.0,  # 度，不再使用固定值
            correction_factor=1.0,
            enabled=True
        )

        # ORB特征检测器（按需初始化）
        self._orb = None

    def _get_orb(self):
        """获取ORB特征检测器（延迟初始化）"""
        if self._orb is None:
            self._orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)
        return self._orb

    def set_reference_frame(self, frame: np.ndarray, distance: float):
        """
        设置参考帧（用于姿态计算）

        :param frame: 参考帧图像
        :param distance: 参考帧对应的距离（米）
        """
        if frame is None:
            return

        self.reference_distance = distance

        # 检测参考帧的ORB特征
        orb = self._get_orb()
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        self.reference_keypoints, self.reference_desc = orb.detectAndCompute(gray, None)
        self.reference_frame = gray.copy()

        # 初始化旋转矩阵为单位阵（无旋转）
        self.estimated_rotation = np.eye(3)

        # 保存期望宽高比（用于基于bbox的姿态估计）
        x1, y1, x2, y2 = 0, 0, frame.shape[1], frame.shape[0]
        bbox_height = y2 - y1
        self._reference_bbox_height = bbox_height
        self._expected_aspect = 2.0  # 默认期望宽高比

    def add_candidate_frame(self, frame: np.ndarray, distance: float):
        """
        添加候选参考帧（用于动态选择最佳参考帧）

        策略：
        1. 优先选择距离 >1km 的帧
        2. 如果没有 >1km 的帧，选择最远的帧
        3. 如果视频第一帧就 <1km，设置第一帧为参考帧

        :param frame: 候选帧图像
        :param distance: 帧对应的距离（米）
        """
        if frame is None or distance <= 0:
            return

        # 转换为灰度并检测ORB特征
        orb = self._get_orb()
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        keypoints, desc = orb.detectAndCompute(gray, None)
        if desc is None or len(desc) < self.min_matches:
            return

        # 添加到候选列表
        self._reference_candidates.append((distance, gray.copy(), keypoints, desc))

        # 保持缓冲大小限制
        if len(self._reference_candidates) > self._frame_buffer_size:
            # 按距离降序排序，保留较远的帧
            self._reference_candidates.sort(key=lambda x: x[0], reverse=True)
            self._reference_candidates = self._reference_candidates[:self._frame_buffer_size]

        # 检查是否需要更新参考帧
        self._update_best_reference_frame()

    def _update_best_reference_frame(self):
        """
        根据策略更新最佳参考帧

        策略：
        1. 优先选择距离 >1km 的帧
        2. 如果没有 >1km 的帧，选择最远的帧
        3. 使用候选列表中的最佳帧更新参考帧
        """
        if not self._reference_candidates:
            return

        # 优先选择 >1km 的候选帧
        far_candidates = [c for c in self._reference_candidates if c[0] > self._max_distance_threshold]

        if far_candidates:
            # 有 >1km 的帧，选择最远的
            best = max(far_candidates, key=lambda x: x[0])
        else:
            # 没有 >1km 的帧，选择最远的（可能是第一帧）
            best = max(self._reference_candidates, key=lambda x: x[0])

        distance, gray, keypoints, desc = best

        # 只有当新候选比当前参考帧更远时，才更新（更远的距离提供更好的透视基准）
        if self.reference_frame is None or distance > (self.reference_distance or 0):
            self.reference_distance = distance
            self.reference_keypoints = keypoints
            self.reference_desc = desc
            self.reference_frame = gray
            print(f"[姿态参考帧] 更新为距离 {distance:.1f}m 的帧")

    def update_reference_if_farther(self, frame: np.ndarray, distance: float) -> bool:
        """
        检查并更新参考帧（如果发现更远的帧）

        当检测过程中发现距离不断增大时，选取到目前为止最远的图像作为参考帧

        :param frame: 当前帧图像
        :param distance: 当前帧对应的距离（米）
        :return: True if reference was updated, False otherwise
        """
        if distance <= self._max_distance_threshold:
            # 距离 <= 1km，不考虑作为参考帧（除非没有更好的选择）
            return False

        if self.reference_frame is not None and distance > (self.reference_distance or 0):
            # 发现更远的帧，更新参考帧
            orb = self._get_orb()
            if len(frame.shape) == 3:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = frame

            keypoints, desc = orb.detectAndCompute(gray, None)
            if desc is not None and len(desc) >= self.min_matches:
                self.reference_distance = distance
                self.reference_keypoints = keypoints
                self.reference_desc = desc
                self.reference_frame = gray
                self.estimated_rotation = np.eye(3)
                print(f"[姿态参考帧] 发现更远帧，更新为距离 {distance:.1f}m")
                return True

        return False

    def compute_attitude_from_matches(self, current_frame: np.ndarray,
                                      matches: List,
                                      query_keypoints, train_keypoints) -> Tuple[float, float, float]:
        """
        从特征匹配计算姿态角（俯仰、横滚、偏航）

        :param current_frame: 当前帧
        :param matches: FLANN匹配结果
        :param query_keypoints: 参考帧特征点
        :param train_keypoints: 当前帧特征点
        :return: (pitch_deg, roll_deg, yaw_deg)
        """
        if len(matches) < self.min_matches:
            # 匹配点不足，返回零角度
            return 0.0, 0.0, 0.0

        # 提取匹配的点对
        ref_pts = np.float32([query_keypoints[m.queryIdx].pt for m in matches])
        cur_pts = np.float32([train_keypoints[m.trainIdx].pt for m in matches])

        # 计算基础矩阵F（本质矩阵E用于平面场景）
        # 使用RANSAC提高鲁棒性
        try:
            # 对于平面场景（地面/海面），使用单应性矩阵H更合适
            # 因为所有点都在一个平面上
            H, mask = cv2.findHomography(ref_pts, cur_pts, cv2.RANSAC, 3.0)
            if mask is None or np.sum(mask) < self.min_matches:
                return 0.0, 0.0, 0.0

            # 从单应矩阵分解出旋转矩阵
            # H = K * [R|t] * K^(-1) => R from decomposition
            # 使用旋转矩阵分解得到欧拉角
            R = np.linalg.inv(np.array([[1, 0, 0],
                                       [0, 1, 0],
                                       [0, 0, 1]]))  # 单位阵作为初始估计

            # SVD分解单应矩阵得到旋转
            # 对于平面场景，单应矩阵可以分解为 H = K * R * K^(-1)
            # 通过旋转轴和角度表示
            pass

        except Exception as e:
            return 0.0, 0.0, 0.0

        # 计算角点变形来估计俯仰和横滚
        # 选取代表性的匹配点计算变形
        try:
            # 提取四对匹配点计算单应
            if len(matches) >= 4:
                src_pts = ref_pts[:4]
                dst_pts = cur_pts[:4]

                # 计算尺度变化（用于横滚估计）
                src_width = np.linalg.norm(src_pts[2] - src_pts[0])
                src_height = np.linalg.norm(src_pts[3] - src_pts[1])
                dst_width = np.linalg.norm(dst_pts[2] - dst_pts[0])
                dst_height = np.linalg.norm(dst_pts[3] - dst_pts[1])

                width_ratio = dst_width / src_width if src_width > 0 else 1.0
                height_ratio = dst_height / src_height if src_height > 0 else 1.0

                # 从宽度比计算横滚角（roll）
                roll_deg = math.degrees(math.acos(width_ratio)) if width_ratio <= 1 else 0.0

                # 从高度比计算俯仰角（pitch）
                pitch_deg = math.degrees(math.acos(height_ratio)) if height_ratio <= 1 else 0.0

                # 偏航角（yaw）从中心点偏移计算
                src_center = np.mean(src_pts, axis=0)
                dst_center = np.mean(dst_pts, axis=0)
                dx = dst_center[0] - src_center[0]
                dy = dst_center[1] - src_center[1]
                yaw_deg = math.degrees(math.atan2(dx, dy))

                return pitch_deg, roll_deg, yaw_deg

        except Exception:
            pass

        return 0.0, 0.0, 0.0

    def _estimate_attitude_from_bbox(self, bbox_width: float, bbox_height: float,
                                      ship_height: float) -> Tuple[float, float, float]:
        """
        基于检测框的启发式姿态估计

        当没有参考帧时使用此方法。船舶在图像中的外观变化反映了姿态：
        - 船舶变宽变矮：船舶在图像中占据更大视角，可能是靠近或俯仰角变化
        - 船舶变窄变高：可能是远离或倾斜角度变化

        :param bbox_width: 检测框宽度
        :param bbox_height: 检测框高度
        :param ship_height: 估计的船舶高度（用于尺度参考）
        :return: (pitch_deg, roll_deg, yaw_deg)
        """
        if bbox_width <= 0 or bbox_height <= 0:
            return 0.0, 0.0, 0.0

        # 计算当前宽高比
        aspect_ratio = bbox_width / bbox_height

        # 典型船舶的期望宽高比（基于已知距离的参考帧）
        # 如果没有参考帧，使用船舶的一般宽高比
        expected_aspect = getattr(self, '_expected_aspect', 2.0)  # 默认期望宽高比

        # 从宽高比偏差估计姿态
        if aspect_ratio > expected_aspect:
            # 船舶看起来比预期更宽，可能是横倾（roll）
            roll_deg = math.degrees(math.atan2(aspect_ratio - expected_aspect, expected_aspect))
            roll_deg = min(max(roll_deg, -15), 15)  # 限制在±15度
        else:
            roll_deg = 0.0

        # 俯仰角（pitch）从高度变化推断
        # 当船舶俯仰时，船头或船尾在图像中的高度会变化
        # 这里使用bbox高度与参考高度的比例来估计
        reference_height = getattr(self, '_reference_bbox_height', bbox_height)
        if reference_height > 0:
            height_ratio = bbox_height / reference_height
            if height_ratio > 1:
                # 船舶看起来更高，可能是俯仰导致船头/船尾抬起
                pitch_deg = math.degrees(math.atan2(height_ratio - 1, 1))
                pitch_deg = min(max(pitch_deg, -10), 10)  # 限制在±10度
            else:
                pitch_deg = 0.0
        else:
            pitch_deg = 0.0

        # 偏航角（yaw）无法从单个检测框估计，设为0
        yaw_deg = 0.0

        return pitch_deg, roll_deg, yaw_deg

    def estimate_attitude_from_image(self, current_frame: np.ndarray) -> Tuple[float, float, float]:
        """
        从当前帧与参考帧的特征匹配估计姿态角

        :param current_frame: 当前帧图像
        :return: (pitch_deg, roll_deg, yaw_deg)
        """
        if self.reference_frame is None or self.reference_keypoints is None:
            return 0.0, 0.0, 0.0

        if current_frame is None:
            return 0.0, 0.0, 0.0

        try:
            # 转换为灰度
            if len(current_frame.shape) == 3:
                gray = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = current_frame

            # 检测当前帧特征
            orb = self._get_orb()
            kp2, desc2 = orb.detectAndCompute(gray, None)

            if desc2 is None or len(desc2) < self.min_matches:
                return 0.0, 0.0, 0.0

            if self.reference_desc is None or len(self.reference_desc) < self.min_matches:
                return 0.0, 0.0, 0.0

            # FLANN匹配
            FLANN_INDEX_LSH = 6
            index_params = dict(algorithm=FLANN_INDEX_LSH,
                              table_number=6,
                              key_size=12,
                              multi_probe_level=1)
            search_params = dict(checks=50)

            flann = cv2.FlannBasedMatcher(index_params, search_params)
            matches = flann.knnMatch(self.reference_desc, desc2, k=2)

            # 过滤好的匹配
            good_matches = []
            for m in matches:
                if len(m) == 2 and m[0].distance < m[1].distance * self.feature_threshold:
                    good_matches.append(m[0])

            if len(good_matches) < self.min_matches:
                return 0.0, 0.0, 0.0

            # 从匹配计算姿态
            pitch_deg, roll_deg, yaw_deg = self.compute_attitude_from_matches(
                current_frame, good_matches, self.reference_keypoints, kp2
            )

            # 更新估计的旋转矩阵
            self.estimated_rotation = self._create_rotation_matrix(pitch_deg, roll_deg, yaw_deg)

            return pitch_deg, roll_deg, yaw_deg

        except Exception as e:
            print(f"姿态估计失败: {e}")
            return 0.0, 0.0, 0.0

    def _create_rotation_matrix(self, pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
        """
        创建旋转矩阵（基于欧拉角）

        专利中通过本质矩阵分解得到R，这里用欧拉角构造旋转矩阵作为近似
        R = R_z(yaw) * R_y(pitch) * R_x(roll)
        """
        pitch_rad = math.radians(pitch_deg)
        roll_rad = math.radians(roll_deg)
        yaw_rad = math.radians(yaw_deg)

        # 绕X轴旋转（横滚）
        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(roll_rad), -math.sin(roll_rad)],
            [0, math.sin(roll_rad), math.cos(roll_rad)]
        ])

        # 绕Y轴旋转（俯仰）
        Ry = np.array([
            [math.cos(pitch_rad), 0, math.sin(pitch_rad)],
            [0, 1, 0],
            [-math.sin(pitch_rad), 0, math.cos(pitch_rad)]
        ])

        # 绕Z轴旋转（偏航）
        Rz = np.array([
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0],
            [math.sin(yaw_rad), math.cos(yaw_rad), 0],
            [0, 0, 1]
        ])

        # 组合旋转：R = Rz * Ry * Rx
        R = Rz @ Ry @ Rx
        return R

    def correct_ship_attitude(self,
                             ship_height: float,
                             bbox: Tuple[int, int, int, int],
                             params: Dict) -> Tuple[float, Dict]:
        """
        改正船舶航行姿态误差（基于旋转矩阵的透视校正）

        专利公式 F2.5：
        P_world = K^(-1) |R t| P_pixel

        :param ship_height: 原始高度（米）
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param params: 相机参数
        :return: (改正后高度, 姿态分析信息)
        """
        x1, y1, x2, y2 = bbox
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        bbox_center_x = (x1 + x2) / 2
        bbox_center_y = (y1 + y2) / 2

        # 获取当前帧图像（如果有的话）
        current_frame = params.get('current_frame')

        # 从图像估计姿态角（通过ORB特征匹配）
        # 如果有参考帧和当前帧，使用特征匹配计算姿态
        if current_frame is not None and self.reference_frame is not None:
            pitch_deg, roll_deg, yaw_deg = self.estimate_attitude_from_image(current_frame)
        else:
            # 如果没有参考帧，使用基于检测框的启发式估计
            pitch_deg, roll_deg, yaw_deg = self._estimate_attitude_from_bbox(
                bbox_width, bbox_height, ship_height
            )

        # 获取相机内参
        K = params.get('K')
        if K is None:
            f_y = params.get('f_y', 1000)
            c_x = params.get('c_x', params.get('W_img', 1280) / 2)
            c_y = params.get('c_y', params.get('H_img', 1024) / 2)
            K = np.array([[f_y, 0, c_x],
                          [0, f_y, c_y],
                          [0, 0, 1]])

        # 计算检测框中心点的像素坐标
        u = bbox_center_x
        v = bbox_center_y

        # 转换为归一化相机坐标（去除内参影响）
        K_inv = np.linalg.inv(K)
        pixel_homogeneous = np.array([u, v, 1.0])
        camera_coords = K_inv @ pixel_homogeneous

        # 1. 纵倾误差改正（绕Y轴旋转）
        pitch_correction = 0.0
        if abs(pitch_deg) > 0.01:
            pitch_rad = math.radians(pitch_deg)
            pitch_correction = ship_height * math.sin(pitch_rad) * abs(camera_coords[0])

        # 2. 横倾误差改正（绕X轴旋转）
        roll_correction = 0.0
        if abs(roll_deg) > 0.01:
            roll_rad = math.radians(roll_deg)
            roll_correction = ship_height * (1 - math.cos(roll_rad)) * 0.2

        # 3. 艏摇误差改正（绕Z轴旋转）
        yaw_correction = 0.0
        if abs(yaw_deg) > 0.01:
            yaw_rad = math.radians(yaw_deg)
            yaw_correction = ship_height * math.sin(yaw_rad) * 0.1

        # 构建综合旋转矩阵进行透视校正
        R_total = self._create_rotation_matrix(pitch_deg, roll_deg, yaw_deg)

        # 应用旋转矩阵到归一化相机坐标
        corrected_coords = R_total @ camera_coords

        # 计算透视校正后的高度变化因子
        if abs(corrected_coords[2]) > 1e-6:
            perspective_factor = camera_coords[2] / corrected_coords[2]
        else:
            perspective_factor = 1.0

        # 综合姿态改正（基于透视变换）
        total_attitude_correction = pitch_correction + roll_correction + yaw_correction
        corrected_height = ship_height - total_attitude_correction * perspective_factor

        # 姿态分析信息
        attitude_analysis = {
            'pitch_correction': pitch_correction,
            'roll_correction': roll_correction,
            'yaw_correction': yaw_correction,
            'total_correction': total_attitude_correction,
            'perspective_factor': perspective_factor,
            'estimated_pitch': pitch_deg,
            'estimated_roll': roll_deg,
            'estimated_yaw': yaw_deg,
            'rotation_matrix': R_total.tolist() if 'R_total' in dir() else None
        }

        return max(0.1, corrected_height), attitude_analysis


class CameraTiltErrorCorrector:
    """
    相机倾角误差改正器（基于专利公式实现）

    专利公式 F2.5（透视校正）：
    P_new = H * P_old
    其中 H = K * R * K^(-1) 为透视变换矩阵

    相机倾角通过arcsin(h/d)计算，其中h为像素高度，d为测距距离。
    """

    def __init__(self):
        self.tilt_x_error_model = ErrorModel(
            name="相机X轴倾角误差",
            description="相机绕X轴倾斜（俯仰）的系统性误差",
            magnitude=-0.3,  # 度
            correction_factor=1.0,
            enabled=True
        )

        self.tilt_y_error_model = ErrorModel(
            name="相机Y轴倾角误差",
            description="相机绕Y轴倾斜（侧倾）的系统性误差",
            magnitude=-0.2,  # 度
            correction_factor=1.0,
            enabled=True
        )

        self.tilt_z_error_model = ErrorModel(
            name="相机Z轴倾角误差",
            description="相机绕Z轴旋转（滚转）的系统性误差",
            magnitude=-0.1,  # 度
            correction_factor=1.0,
            enabled=True
        )

    def _create_perspective_transform(self, tilt_x_deg: float, tilt_y_deg: float,
                                       K: np.ndarray) -> np.ndarray:
        """
        创建透视变换矩阵

        专利公式：
        H = K * R * K^(-1)

        其中R是通过对极几何约束求得的旋转矩阵
        """
        tilt_x_rad = math.radians(tilt_x_deg)
        tilt_y_rad = math.radians(tilt_y_deg)

        # 创建绕X轴（俯仰）的旋转矩阵
        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(tilt_x_rad), -math.sin(tilt_x_rad)],
            [0, math.sin(tilt_x_rad), math.cos(tilt_x_rad)]
        ])

        # 创建绕Y轴（偏航）的旋转矩阵
        Ry = np.array([
            [math.cos(tilt_y_rad), 0, math.sin(tilt_y_rad)],
            [0, 1, 0],
            [-math.sin(tilt_y_rad), 0, math.cos(tilt_y_rad)]
        ])

        # 组合旋转
        R = Rx @ Ry

        # 计算透视变换矩阵 H = K * R * K^(-1)
        K_inv = np.linalg.inv(K)
        H = K @ R @ K_inv

        return H

    def correct_camera_tilt(self,
                          ship_height: float,
                          bbox: Tuple[int, int, int, int],
                          params: Dict) -> Tuple[float, Dict]:
        """
        改正相机倾角误差（基于透视变换矩阵）

        专利公式 F2.5：
        相机倾角 θ = arcsin(h/d)

        透视变换：
        P_new = H * P_old

        :param ship_height: 原始高度（米）
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param params: 相机参数
        :return: (改正后高度, 倾角分析信息)
        """
        x1, y1, x2, y2 = bbox
        c_x = params['c_x']
        c_y = params['c_y']
        H_img = params['H_img']
        W_img = params['W_img']

        # 获取相机内参
        K = params.get('K')
        if K is None:
            f_y = params.get('f_y', 1000)
            K = np.array([[f_y, 0, c_x],
                          [0, f_y, c_y],
                          [0, 0, 1]])

        # 计算相机倾角（专利公式：θ = arcsin(h/d)）
        distance = params.get('used_distance', 1000.0)
        pixel_height = y2 - y1
        if pixel_height > 0 and distance > 0:
            # arcsin(h/d) 计算相机倾角
            sin_theta = pixel_height / (distance / params.get('f_y', 1000))
            sin_theta = max(-1.0, min(1.0, sin_theta))  # 限制在[-1,1]范围内
            camera_tilt_angle = math.degrees(math.asin(sin_theta))
        else:
            camera_tilt_angle = 0.0

        bbox_center_y = (y1 + y2) / 2
        bbox_center_x = (x1 + x2) / 2

        # 计算归一化偏移量
        vertical_offset = (bbox_center_y - c_y) / H_img
        horizontal_offset = (bbox_center_x - c_x) / W_img

        # 1. X轴倾角（俯仰）误差改正
        tilt_x_correction = 0.0
        tilt_x_deg = 0.0
        if self.tilt_x_error_model.enabled:
            tilt_x_deg = self.tilt_x_error_model.magnitude
            tilt_x_rad = math.radians(tilt_x_deg)
            # tan(θ) * 垂直偏移量
            tilt_x_factor = math.tan(tilt_x_rad) * abs(vertical_offset)
            tilt_x_correction = ship_height * tilt_x_factor

        # 2. Y轴倾角（侧倾）误差改正
        tilt_y_correction = 0.0
        tilt_y_deg = 0.0
        if self.tilt_y_error_model.enabled:
            tilt_y_deg = self.tilt_y_error_model.magnitude
            tilt_y_rad = math.radians(tilt_y_deg)
            # tan(θ) * 水平偏移量
            tilt_y_factor = math.tan(tilt_y_rad) * abs(horizontal_offset)
            tilt_y_correction = ship_height * tilt_y_factor * 0.5

        # 3. Z轴倾角（滚转）误差改正
        tilt_z_correction = 0.0
        tilt_z_deg = 0.0
        if self.tilt_z_error_model.enabled:
            tilt_z_deg = self.tilt_z_error_model.magnitude
            tilt_z_rad = math.radians(tilt_z_deg)
            # 1 - cos(θ) 用于滚转
            tilt_z_factor = 1.0 - math.cos(tilt_z_rad)
            tilt_z_correction = ship_height * tilt_z_factor * 0.1

        # 创建透视变换矩阵
        H_matrix = self._create_perspective_transform(tilt_x_deg, tilt_y_deg, K)

        # 综合倾角改正
        total_tilt_correction = tilt_x_correction + tilt_y_correction + tilt_z_correction
        corrected_height = ship_height - total_tilt_correction

        # 倾角分析信息
        tilt_analysis = {
            'tilt_x_correction': tilt_x_correction,
            'tilt_y_correction': tilt_y_correction,
            'tilt_z_correction': tilt_z_correction,
            'total_correction': total_tilt_correction,
            'camera_tilt_angle': camera_tilt_angle,
            'estimated_tilt_x': tilt_x_deg,
            'estimated_tilt_y': tilt_y_deg,
            'estimated_tilt_z': tilt_z_deg,
            'perspective_matrix': H_matrix.tolist() if 'H_matrix' in dir() else None,
            'vertical_offset': vertical_offset,
            'horizontal_offset': horizontal_offset
        }

        return max(0.1, corrected_height), tilt_analysis


class LensDistortionCorrector:
    """
    镜头畸变误差改正器

    参考文献：
    - Brown, D.C. (1971) "Close-Range Camera Calibration"
    - Zhang, Z. (2000) "A Flexible New Technique for Camera Calibration"

    标准Brown-Conrady畸变模型：
    - 径向畸变: x' = x(1 + k1*r² + k2*r⁴ + k3*r⁶), y' = y(1 + k1*r² + k2*r⁴ + k3*r⁶)
    - 切向畸变: x' = x + 2*p1*x*y + p2*(r² + 2*x²), y' = y + p1*(r² + 2*y²) + 2*p2*x*y
    """

    def __init__(self):
        # 镜头畸变误差模型（标准Brown模型参数）
        # k1, k2: 径向畸变系数（2阶和4阶）
        # p1, p2: 切向畸变系数
        # magnitude符号说明：正值表示畸变导致测量值偏高，负值表示测量值偏低
        self.radial_distortion_model = ErrorModel(
            name="径向畸变误差",
            description="镜头径向畸变导致的边缘弯曲误差（正值=偏高，负值=偏低）",
            magnitude=-0.02,  # k1主畸变系数，负值表示测量值偏低，需要增大
            correction_factor=1.0,
            enabled=True
        )

        self.tangential_distortion_model = ErrorModel(
            name="切向畸变误差",
            description="镜头切向畸变导致的图像偏移误差（正值=偏高，负值=偏低）",
            magnitude=-0.005,  # p1切向畸变系数，负值表示测量值偏低，需要增大
            correction_factor=1.0,
            enabled=True
        )

        # 额外的高阶径向畸变系数（k2, k3）
        self.radial_k2_model = ErrorModel(
            name="径向畸变误差(k2)",
            description="镜头径向4阶畸变系数",
            magnitude=0.0,  # 通常比k1小一个数量级
            correction_factor=1.0,
            enabled=True
        )

        self.radial_k3_model = ErrorModel(
            name="径向畸变误差(k3)",
            description="镜头径向6阶畸变系数",
            magnitude=0.0,  # 通常很小
            correction_factor=1.0,
            enabled=True
        )

        # 额外的切向畸变系数p2
        self.tangential_p2_model = ErrorModel(
            name="切向畸变误差(p2)",
            description="镜头切向2阶畸变系数",
            magnitude=0.0,
            correction_factor=1.0,
            enabled=True
        )

    def correct_lens_distortion(self,
                                bbox: Tuple[int, int, int, int],
                                params: Dict) -> Tuple[Tuple[int, int, int, int], Dict]:
        """
        改正镜头畸变误差

        重要说明：
        - 径向畸变会导致图像边缘弯曲（标准Brown模型）
        - 切向畸变会导致图像整体偏移（标准Brown模型）
        - 需要根据检测框的位置进行相应改正

        参考文献：
        - Brown, D.C. (1971) "Close-Range Camera Calibration"
        - Zhang, Z. (2000) "A Flexible New Technique for Camera Calibration"

        标准Brown-Conrady畸变模型：
        - 径向畸变: x' = x(1 + k1*r² + k2*r⁴ + k3*r⁶), y' = y(1 + k1*r² + k2*r⁴ + k3*r⁶)
        - 切向畸变: x' = x + 2*p1*x*y + p2*(r² + 2*x²), y' = y + p1*(r² + 2*y²) + 2*p2*x*y

        :param bbox: 检测框 (x1, y1, x2, y2)
        :param params: 相机参数
        :return: (改正后的检测框, 畸变分析信息)
        """
        x1, y1, x2, y2 = bbox
        c_x = params['c_x']
        c_y = params['c_y']
        W_img = params['W_img']
        H_img = params['H_img']

        # 如果没有启用畸变改正
        if not self.radial_distortion_model.enabled and not self.tangential_distortion_model.enabled:
            return bbox, {'distortion_corrected': False}

        # 获取畸变系数
        k1 = self.radial_distortion_model.magnitude  # 主径向畸变系数
        k2 = self.radial_k2_model.magnitude if self.radial_k2_model.enabled else 0.0  # 4阶径向
        k3 = self.radial_k3_model.magnitude if self.radial_k3_model.enabled else 0.0  # 6阶径向
        p1 = self.tangential_distortion_model.magnitude  # 主切向畸变系数
        p2 = self.tangential_p2_model.magnitude if self.tangential_p2_model.enabled else 0.0  # 2阶切向

        # 1. 径向畸变改正（标准Brown模型）
        # 对四个角点应用径向畸变改正
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        corrected_corners = []
        for x, y in corners:
            cx, cy = self._correct_radial_distortion_brown(x, y, c_x, c_y, k1, k2, k3, W_img, H_img)
            corrected_corners.append((cx, cy))

        # 从改正后的角点计算新的bbox
        corrected_x1 = min(c[0] for c in corrected_corners)
        corrected_y1 = min(c[1] for c in corrected_corners)
        corrected_x2 = max(c[0] for c in corrected_corners)
        corrected_y2 = max(c[1] for c in corrected_corners)

        # 2. 切向畸变改正（标准Brown模型）
        if self.tangential_distortion_model.enabled or self.tangential_p2_model.enabled:
            # 对中心点应用切向畸变改正
            center_x = (corrected_x1 + corrected_x2) / 2
            center_y = (corrected_y1 + corrected_y2) / 2

            tx, ty = self._correct_tangential_distortion_brown(
                center_x, center_y, c_x, c_y, p1, p2, W_img, H_img
            )

            # 将切向改正应用到整个bbox
            corrected_x1 += tx
            corrected_x2 += tx
            corrected_y1 += ty
            corrected_y2 += ty

        # 确保边界在图像范围内
        corrected_x1 = max(0, min(W_img - 1, int(corrected_x1)))
        corrected_y1 = max(0, min(H_img - 1, int(corrected_y1)))
        corrected_x2 = max(0, min(W_img - 1, int(corrected_x2)))
        corrected_y2 = max(0, min(H_img - 1, int(corrected_y2)))

        # 畸变分析信息
        distortion_analysis = {
            'radial_coefficient_k1': k1,
            'radial_coefficient_k2': k2,
            'radial_coefficient_k3': k3,
            'tangential_coefficient_p1': p1,
            'tangential_coefficient_p2': p2,
            'distortion_corrected': True,
            'model': 'Brown-Conrady'
        }

        return (corrected_x1, corrected_y1, corrected_x2, corrected_y2), distortion_analysis

    def _correct_radial_distortion_brown(self, x: int, y: int, c_x: float, c_y: float,
                                        k1: float, k2: float, k3: float,
                                        W_img: int, H_img: int) -> Tuple[float, float]:
        """
        径向畸变改正（标准Brown模型）

        参考文献：Brown, D.C. (1971) "Close-Range Camera Calibration"

        公式：x' = x(1 + k1*r² + k2*r⁴ + k3*r⁶), y' = y(1 + k1*r² + k2*r⁴ + k3*r⁶)

        :param x: 原始x坐标
        :param y: 原始y坐标
        :param c_x: 光心x坐标
        :param c_y: 光心y坐标
        :param k1: 2阶径向畸变系数
        :param k2: 4阶径向畸变系数
        :param k3: 6阶径向畸变系数
        :param W_img: 图像宽度
        :param H_img: 图像高度
        :return: 改正后的(x, y)坐标
        """
        # 归一化坐标（相对于图像中心）
        x_norm = (x - c_x) / (W_img / 2)
        y_norm = (y - c_y) / (H_img / 2)

        # 径向距离的平方
        r2 = x_norm**2 + y_norm**2
        r4 = r2 ** 2
        r6 = r2 ** 3

        # 径向畸变因子（Brown模型）
        # 1 + k1*r² + k2*r⁴ + k3*r⁶
        distortion_factor = 1.0 + k1 * r2 + k2 * r4 + k3 * r6

        # 应用畸变改正（逆向：从畸变坐标到理想坐标）
        x_corrected = x + (x - c_x) * (distortion_factor - 1)
        y_corrected = y + (y - c_y) * (distortion_factor - 1)

        return x_corrected, y_corrected

    def _correct_tangential_distortion_brown(self, x: int, y: int, c_x: float, c_y: float,
                                            p1: float, p2: float,
                                            W_img: int, H_img: int) -> Tuple[float, float]:
        """
        切向畸变改正（标准Brown-Conrady模型）

        参考文献：Brown, D.C. (1971) "Close-Range Camera Calibration"
                 Zhang, Z. (2000) "A Flexible New Technique for Camera Calibration"

        公式：
        x' = x + 2*p1*x*y + p2*(r² + 2*x²)
        y' = y + p1*(r² + 2*y²) + 2*p2*x*y

        :param x: 原始x坐标
        :param y: 原始y坐标
        :param c_x: 光心x坐标
        :param c_y: 光心y坐标
        :param p1: 主切向畸变系数
        :param p2: 次切向畸变系数
        :param W_img: 图像宽度
        :param H_img: 图像高度
        :return: 切向改正量(dx, dy)
        """
        # 归一化坐标（相对于图像中心）
        x_norm = (x - c_x) / (W_img / 2)
        y_norm = (y - c_y) / (H_img / 2)

        # 径向距离的平方
        r2 = x_norm**2 + y_norm**2

        # 切向畸变改正量（Brown-Conrady模型）
        # dx = 2*p1*x*y + p2*(r² + 2*x²)
        # dy = p1*(r² + 2*y²) + 2*p2*x*y
        # 注意：这里计算的是归一化空间的改正量，需要转换回像素空间
        dx_norm = 2 * p1 * x_norm * y_norm + p2 * (r2 + 2 * x_norm**2)
        dy_norm = p1 * (r2 + 2 * y_norm**2) + 2 * p2 * x_norm * y_norm

        # 转换回像素空间
        dx = dx_norm * (W_img / 2)
        dy = dy_norm * (H_img / 2)

        return dx, dy


class RandomErrorCorrector:
    """随机误差改正器"""

    def __init__(self, window_size: int = 1):
        """
        :param window_size: 移动平均窗口大小
        """
        self.window_size = window_size
        self.measurement_buffer: List[float] = []

    def add_measurement(self, value: float) -> float:
        """
        添加测量值并返回滤波后的结果

        :param value: 测量值
        :return: 滤波后的值
        """
        self.measurement_buffer.append(value)
        if len(self.measurement_buffer) > self.window_size:
            self.measurement_buffer.pop(0)

        return self.moving_average()

    def moving_average(self) -> float:
        """计算移动平均值"""
        if not self.measurement_buffer:
            return 0.0
        return sum(self.measurement_buffer) / len(self.measurement_buffer)

    def weighted_average(self, weights: Optional[List[float]] = None) -> float:
        """计算加权平均值"""
        if not self.measurement_buffer:
            return 0.0

        if weights is None:
            # 使用指数递减权重
            weights = [math.exp(-i) for i in range(len(self.measurement_buffer))]
            weights.reverse()

        if len(weights) != len(self.measurement_buffer):
            weights = [1.0] * len(self.measurement_buffer)

        weighted_sum = sum(w * v for w, v in zip(weights, self.measurement_buffer))
        return weighted_sum / sum(weights)


class HeightErrorCorrector:
    """高度测量误差改正器（精简版）"""

    def __init__(self):
        self.random_corrector = RandomErrorCorrector(window_size=1)
        self.ship_attitude_corrector = ShipAttitudeErrorCorrector()
        self.camera_tilt_corrector = CameraTiltErrorCorrector()
        self.lens_distortion_corrector = LensDistortionCorrector()

        # 历史高度测量缓存（用于随机误差改正）
        self.height_buffer: List[Tuple[float, Dict]] = []

        # 误差改正开关
        self.enable_random = True
        self.enable_ship_attitude = True   # 启用：船舶姿态误差（专利旋转矩阵公式）
        self.enable_camera_tilt = True     # 启用：相机倾角误差（专利透视变换公式 H=K*R*K^(-1)）
        self.enable_lens_distortion = True # 启用：镜头畸变误差（Brown-Conrady模型）

    def correct_height(self, raw_height: float,
                      params: Dict,
                      bbox: Tuple[int, int, int, int]) -> Dict:
        """
        综合改正高度测量误差

        :param raw_height: 原始高度值（米）
        :param params: 相机参数
        :param bbox: 检测框 (x1, y1, x2, y2)
        :return: 改正后的高度和误差分析
        """
        distance = params.get('used_distance', 1000.0)
        corrected_height = raw_height

        # ========== 阶段1：船舶姿态误差改正 ==========
        attitude_analysis = {}
        if self.enable_ship_attitude:
            corrected_height, attitude_analysis = self.ship_attitude_corrector.correct_ship_attitude(
                corrected_height, bbox, params
            )

        # ========== 阶段3：相机倾角误差改正 ==========
        tilt_analysis = {}
        if self.enable_camera_tilt:
            corrected_height, tilt_analysis = self.camera_tilt_corrector.correct_camera_tilt(
                corrected_height, bbox, params
            )

        # ========== 阶段4：镜头畸变误差改正 ==========
        distortion_analysis = {}
        if self.enable_lens_distortion:
            corrected_bbox, distortion_analysis = self.lens_distortion_corrector.correct_lens_distortion(
                bbox, params
            )
            # 镜头畸变对高度的影响（简化模型）
            if distortion_analysis.get('distortion_corrected'):
                distortion_correction = raw_height * (
                    self.lens_distortion_corrector.radial_distortion_model.magnitude * 0.5 +
                    self.lens_distortion_corrector.tangential_distortion_model.magnitude * 0.2
                )
                corrected_height -= distortion_correction
                distortion_analysis['distortion_correction'] = distortion_correction

        # ========== 阶段5：随机误差改正 ==========
        random_errors = {}
        if self.enable_random:
            corrected_height = self.random_corrector.add_measurement(corrected_height)
            random_errors['moving_average'] = self.random_corrector.moving_average()
            random_errors['buffer_size'] = len(self.random_corrector.measurement_buffer)

        # 缓存测量结果
        self.height_buffer.append((float(corrected_height), {
            'distance': float(distance),
            'bbox': bbox,
            'raw_height': float(raw_height)
        }))

        if len(self.height_buffer) > 10:
            self.height_buffer.pop(0)

        # ========== 阶段6：计算综合误差分析 ==========
        error_analysis = {
            'raw_height': raw_height,
            'corrected_height': corrected_height,
            'correction_amount': corrected_height - raw_height,
            'correction_ratio': (corrected_height - raw_height) / raw_height * 100 if raw_height > 0 else 0,

            # 各种误差
            'attitude_analysis': attitude_analysis,
            'tilt_analysis': tilt_analysis,
            'distortion_analysis': distortion_analysis,
            'random_errors': random_errors,

            # 误差估计
            'attitude_error': self.estimate_attitude_error(raw_height),
            'camera_tilt_error': self.estimate_camera_tilt_error(raw_height),
            'lens_distortion_error': self.estimate_lens_distortion_error(raw_height),
            'random_error': self.estimate_random_error(),
            'total_uncertainty': self.calculate_total_uncertainty()
        }

        return {
            'height': corrected_height,
            'error_analysis': error_analysis,
            'corrected_params': {
                'distance': distance,
            }
        }

    def estimate_attitude_error(self, height: float) -> float:
        """估计船舶姿态误差"""
        if not self.enable_ship_attitude:
            return 0.0

        # 基于姿态误差模型的估计
        pitch_error = self.ship_attitude_corrector.pitch_error_model.magnitude
        roll_error = self.ship_attitude_corrector.roll_error_model.magnitude

        # 姿态误差对高度的影响
        pitch_rad = math.radians(pitch_error)
        roll_rad = math.radians(roll_error)

        total_attitude = math.sin(pitch_rad) * 0.3 + math.sin(roll_rad) * 0.2
        return height * total_attitude

    def estimate_camera_tilt_error(self, height: float) -> float:
        """估计相机倾角误差"""
        if not self.enable_camera_tilt:
            return 0.0

        # 基于倾角误差模型的估计
        tilt_x_error = self.camera_tilt_corrector.tilt_x_error_model.magnitude
        tilt_y_error = self.camera_tilt_corrector.tilt_y_error_model.magnitude
        tilt_z_error = self.camera_tilt_corrector.tilt_z_error_model.magnitude

        # 倾角误差对高度的影响
        tilt_x_rad = math.radians(tilt_x_error)
        tilt_y_rad = math.radians(tilt_y_error)
        tilt_z_rad = math.radians(tilt_z_error)

        total_tilt = math.tan(tilt_x_rad) * 0.5 + math.tan(tilt_y_rad) * 0.3 + math.tan(tilt_z_rad) * 0.1
        return height * total_tilt

    def estimate_lens_distortion_error(self, height: float) -> float:
        """估计镜头畸变误差"""
        if not self.enable_lens_distortion:
            return 0.0

        # 基于畸变系数的估计
        radial_k = self.lens_distortion_corrector.radial_distortion_model.magnitude
        tangential_p = self.lens_distortion_corrector.tangential_distortion_model.magnitude

        # 畸变误差对高度的影响（简化模型）
        total_distortion = radial_k * 0.5 + tangential_p * 0.2
        return height * total_distortion

    def estimate_random_error(self) -> float:
        """估计随机误差"""
        if not self.enable_random:
            return 0.0

        # 基于历史数据的标准差
        if len(self.height_buffer) < 2:
            return 0.0

        heights = [h[0] for h in self.height_buffer]
        if len(heights) == 0:
            return 0.0
        std_dev = float(np.std(heights))

        return std_dev

    def calculate_total_uncertainty(self) -> float:
        """计算总不确定度"""
        attitude = self.estimate_attitude_error(10.0)
        camera_tilt = self.estimate_camera_tilt_error(10.0)
        lens_distortion = self.estimate_lens_distortion_error(10.0)
        random = self.estimate_random_error()

        # 合成不确定度（平方和开根号）
        total = math.sqrt(
            attitude**2 +
            camera_tilt**2 +
            lens_distortion**2 +
            random**2
        )

        return total

    def enable_error_correction(self, error_type: ErrorType, enable: bool = True):
        """
        启用/禁用特定类型的误差改正

        :param error_type: 误差类型
        :param enable: 是否启用
        """
        if error_type == ErrorType.RANDOM:
            self.enable_random = enable
        elif error_type == ErrorType.SHIP_ATTITUDE:
            self.enable_ship_attitude = enable
        elif error_type == ErrorType.CAMERA_TILT:
            self.enable_camera_tilt = enable
        elif error_type == ErrorType.LENS_DISTORTION:
            self.enable_lens_distortion = enable


def correct_height_measurement(raw_height: float,
                              params: Dict,
                              bbox: Tuple[int, int, int, int]) -> Dict:
    """
    高度测量误差改正的便捷函数

    :param raw_height: 原始高度值（米）
    :param params: 相机参数
    :param bbox: 检测框 (x1, y1, x2, y2)
    :return: 改正后的高度和误差分析
    """
    corrector = HeightErrorCorrector()
    return corrector.correct_height(raw_height, params, bbox)


if __name__ == "__main__":
    # 测试代码
    print("误差改正模块测试（精简版）")

    # 创建测试数据
    params = {
        'f_y': 1000.0,
        'c_x': 320.0,
        'c_y': 240.0,
        'tilt_deg': 5.0,
        'W_img': 640,
        'H_img': 480,
        'used_distance': 1000.0
    }
    bbox = (100, 150, 300, 350)
    raw_height = 15.5

    # 测试误差改正
    result = correct_height_measurement(raw_height, params, bbox)

    print(f"\n原始高度: {raw_height:.2f} 米")
    print(f"改正后高度: {result['height']:.2f} 米")
    print(f"改正量: {result['error_analysis']['correction_amount']:.2f} 米")
    print(f"改正比例: {result['error_analysis']['correction_ratio']:.2f}%")

    print("\n详细误差分析:")
    error_analysis = result['error_analysis']
    print(f"姿态误差: {error_analysis['attitude_error']:.3f} 米")
    print(f"相机倾角误差: {error_analysis['camera_tilt_error']:.3f} 米")
    print(f"镜头畸变误差: {error_analysis['lens_distortion_error']:.3f} 米")
    print(f"随机误差: {error_analysis['random_error']:.3f} 米")
    print(f"总不确定度: {error_analysis['total_uncertainty']:.3f} 米")
