# Core/correction/attitude.py
"""
船舶航行姿态误差改正（交底书步骤 F2）

专利方法要点：
    θ = arcsin(h / d)                      姿态角由像素高度与测距距离确定
    远景图（>3km）作参考图，近景图作待校正图
    ORB 特征 → 暴力汉明匹配 → KNN 比率测试 → 八点法本质矩阵
    → SVD 求 R、t → 欧拉角分解 → 单应矩阵做透视校正

    P_world = K^(-1) |R t| P_pixel
    H = K · (R − t·nᵀ) · K^(-1)          （Hartley & Zisserman, 3.3.2）

两条建立参考帧的路径
--------------------
* **视频模式**：船舶开向桥体、距离由远及近 → 自动缓存**第一个距离 > 3 km 的帧**
  并锁定，之后不再被更近的帧替换（见 :meth:`add_candidate_frame`）。
* **图片模式**：没有视频流，等不到远景帧 → 由用户手动指定参考图
  （见 :meth:`set_reference_image`），参考图与待测图并排显示并标出匹配点。

没有参考图时**不做姿态改正**（改正量恒为 0），界面显示"⊘ 未进行（无参考图片）"。

本模块是对原有实现的**重写**：原实现的 compute_attitude_from_matches
计算了单应矩阵却没有使用它，并且用 acos(宽高比) 估计姿态角——
宽高比不是余弦值，该式在比值>1 时还会直接抛 ValueError。
现在改为按专利流程真正求出旋转矩阵 R 与平移 t。
"""
import math
import statistics
import threading
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .base import ErrorModel


class ShipAttitudeErrorCorrector:
    """
    船舶姿态误差改正器

    参考帧策略
    ----------
    * **视频模式**（``auto_reference_enabled=True``）：
      船舶开向桥体、距离由远及近 → 缓存**第一个距离 > 3 km 的帧**并锁定，
      之后不再被更近的帧替换；锁定之前界面提示"等待远距离参考图像"。
    * **图片模式**（``auto_reference_enabled=False``）：
      没有视频流，等不到远景帧 → 由用户手动指定参考图
      （:meth:`set_reference_image`）；不指定就没有参考图。
    * **没有参考图**：姿态改正**不进行**（改正量恒为 0），
      界面显示"⊘ 未进行（无参考图片）"，画面自动恢复单幅。
    """

    def __init__(self,
                 ratio_threshold: float = 0.75,
                 min_matches: int = 20,
                 ransac_threshold: float = 1.0,
                 far_reference_threshold: float = 3000.0,
                 min_inlier_ratio: float = 0.25,
                 min_inliers: int = 15,
                 max_attitude_deg: float = 15.0,
                 require_far_reference: bool = True):
        """
        :param ratio_threshold: KNN 比率测试阈值（越小越严格）
        :param min_matches: 参与计算所需的最少匹配点数
        :param ransac_threshold: 本质矩阵 RANSAC 的重投影阈值（像素）
        :param far_reference_threshold: 远景参考帧的距离门限（米），对应专利的 3km
        :param require_far_reference: True 时必须等到远景帧才做姿态改正；
                                      False 则退化为"用当前最远的帧当参考"
        """
        # 姿态角从图像计算，不使用固定值
        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.ransac_threshold = ransac_threshold
        self.max_distance_threshold = far_reference_threshold
        # True 时必须等到"远景帧"才允许做姿态改正（用户可看到等待提示）
        self.require_far_reference = bool(require_far_reference)
        # ---- 位姿可信度闸门（见 _check_pose_credibility）----
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.min_inliers = int(min_inliers)
        self.max_attitude_deg = float(max_attitude_deg)

        # 最近一次姿态改正的结果（供不确定度估计使用）：
        #   last_pose_trusted — 位姿是否通过可信度闸门
        #   last_theta_deg     — 本次改正使用的倾角 θ（度）
        self.last_pose_trusted: bool = False
        self.last_theta_deg: float = 0.0

        # ---- 倾角时序平滑（第二十六轮新增）--------------------------
        #
        # 1/cosθ 会放大 θ 的抖动，因此 θ 必须先平滑再进改正式。
        # 每条航迹维护最近若干帧的 θ 历史，取中位数（抗单帧离群）。
        self._theta_histories: Dict[Any, deque] = {}
        self.theta_history_size = 5
        self.theta_smoothing_enabled = True
        self._theta_held_count = 0

        # 参考帧信息
        self.reference_frame: Optional[np.ndarray] = None
        self.reference_keypoints: Optional[List] = None
        self.reference_desc: Optional[np.ndarray] = None
        self.reference_distance: Optional[float] = None
        self.estimated_rotation: np.ndarray = np.eye(3)
        # 参考帧的**彩色**原帧（界面分屏显示参考图时用）
        self.reference_color_frame: Optional[np.ndarray] = None
        # 最近一次参与姿态改正的当前帧（界面可视化匹配点时用）
        self.last_current_frame: Optional[np.ndarray] = None
        # 最近一次匹配上的点（参考侧 + 当前侧）——
        # 视频链路以前只在参考图画中画上标参考侧的点，主画面上一个点都没有，
        # 用户以为"视频里检测不出角点"。这里把两边都存下来，
        # 绘图层直接拿当前侧的点画到主画面上。
        self.last_match_points: Dict = {}
        # 参考帧来源：'auto'（视频流里自动缓存的首个远景帧）/ 'manual'（用户手动指定）
        self.reference_source: str = 'auto'
        # 用户是否手动指定过参考图（图片模式的双图流程）
        self.manual_reference: bool = False
        # 自动选帧是否启用：
        #   视频模式 True —— 从视频流里缓存首个远景帧；
        #   图片模式 False —— 没有视频流，等不到远景帧，改由用户手动提供参考图。
        self.auto_reference_enabled: bool = True

        # 启发式姿态估计用的参考量（无参考框高时按当前框高等价处理）：
        #   _expected_aspect     — 船体的期望宽高比
        #   _reference_bbox_height — 参考框像素高度（<=0 表示未标定）
        self._expected_aspect: float = 2.0
        self._reference_bbox_height: float = 0.0

        # 退化参考帧 (distance, gray, keypoints, desc)
        # 只保留"最远的那一帧"，供 require_far_reference=False 的退化路径使用
        self._fallback_candidate: Optional[Tuple] = None
        # 见过的最远候选帧距离（即使还没达到远景门限也记下来，用于界面提示）
        self._best_candidate_distance: Optional[float] = None
        # 见过的**最远且特征点足够**的候选帧距离。
        # 节流判定用它（而不是 _best_candidate_distance）：
        # 只有"曾经真的算出过可用特征的最远距离"才算数，
        # 否则第一帧若特征不足，后续帧会被误判成"不够新"而被跳过。
        self._best_feature_distance: Optional[float] = None
        # ---- 候选参考帧取特征的节流（第二十六轮性能优化）--------------
        #
        # ORB 的 detectAndCompute 是整条测高链路里最贵的一步（实测 ~0.6 s/帧），
        # 而本函数算出来的特征只有一个用途 —— 决定"哪一帧当参考帧"。
        # 远景门限（默认 3 km）之前，只有"明显比已有候选更远"的帧才可能改变结果，
        # 其余帧的特征算完必然被丢弃 —— 直接跳过即可。
        #   candidate_distance_margin: 比已有最远候选远多少米才值得重算
        #   candidate_min_interval:    两次取特征之间的最小调用间隔（次）
        self.candidate_distance_margin: float = 20.0
        self.candidate_min_interval: int = 3
        # 节流总开关（默认开）。关掉即回到"每帧都取特征"的旧行为，
        # 仅供性能对照实验使用。
        self.candidate_throttle_enabled: bool = True
        self._candidate_calls: int = 0
        self._candidate_orb_calls: int = 0
        self._candidate_skipped: int = 0
        # 已建立的参考帧是不是"远景帧"（距离 > 门限）
        self.reference_is_far: bool = False
        # 首个远景帧是否已锁定（锁定后不再被后续更近的帧替换）
        self._reference_locked: bool = False
        # 参考图上的"船体区域"（参考图坐标系）
        #
        # 交付需求："参考图的角点检测不能再是全图整图检测"——
        # 参考图上同样叠着 OSD 文字（时间、距离、倍率…），全图检测会把
        # 文字笔画一起当成角点，匹配点就落在文字上，姿态改正必然不稳。
        #
        # 这个区域是在**第一次匹配之后**由匹配上的参考点反推出来的
        # （见 :meth:`_derive_reference_roi`），之后参考图侧的检测就只
        # 在这个区域里做。换参考图时会被清空。
        self._reference_roi: Optional[Tuple[int, int, int, int]] = None

        # 参考图里**船本身的检测框**（参考图坐标系）
        #
        # 第十一轮："检测角点的范围是在检测框周围，可以上下左右各扩展
        # 一些像素用于角点检测和姿态改正"。参考图也是一张独立的画面，
        # 它同样有自己的检测框 —— 参考图侧的角点检测就该以这个框为准，
        # 而不是等匹配完了再反推（反推出来的区域会被文字误匹配污染：
        # 实测反推出的区域落在 OSD 文字带上，匹配点全部是文字角点）。
        #
        # 参考图侧的检测框由检测器给出：
        #   * 图片模式 —— 用户载入参考图时，用 YOLO 在参考图上检一次船；
        #   * 视频模式 —— 缓存远景帧那一帧的检测结果就是它的检测框。
        # 没有检测框时（拿不到船的位置）退回到反推的 :attr:`_reference_roi`。
        self._reference_ship_box: Optional[Tuple[int, int, int, int]] = None
        # 参考图里**所有**船的检测框（第二十轮起）：
        # 参考图侧的角点检测范围不再只看"最靠中间的那一条船"，
        # 而是覆盖参考帧里检出的全部船 ——
        # 画面里同时有几条船时，只框一条会让参考图侧的特征点少一半以上，
        # 匹配数直接掉到十几个（实测 11 个），姿态改正因此被判为不可信。
        self._reference_ship_boxes: List[Tuple[int, int, int, int]] = []

        # 参考图上的**文字/标注区域**掩码（255=是文字，需要排除）
        #
        # 交付需求："参考图的角点检测…画面内的文字、标注信息被误识别为角点，
        # 引入无效特征点"。文字笔画全是角点，全图检测必然把它们吃进来。
        # 这里把画面里的文字块找出来，参考图侧的 ORB 检测直接跳过这些区域。
        self._ref_text_mask: Optional[np.ndarray] = None
        # 缓存掩码对应的参考图指纹（换参考图时必须重新算）
        self._ref_text_mask_key = None

        # ---- 角点检测范围（第十一轮 / 第二十二轮）------------------
        #
        # "检测角点的范围是在检测框周围，可以上下左右各扩展一些像素"
        # —— 扩展量用**像素**表示（不再按框尺寸比例放大：小目标会被
        # 比例放大撑成一大片，等于又回到全局检测）。
        #
        # 第二十二轮收口：角点检测范围**必须**等于
        # 「船舶检测框 上下左右各扩展 N 像素」，N 可设置，
        # 默认与「边缘 ROI 扩展」（分割精化用）同一个数值（12 px）。
        # 为此把原来的"最小边长 96 px 自动补足"**去掉** ——
        # 那条规则会把范围撑到远超 N 像素，OSD 文字又被吃进来了。
        self.roi_expand_px: float = 12.0
        self.roi_min_side_px: float = 0.0

        # 当前帧（待测画面）的文字/标注区域掩码（255=是文字，需要排除）
        # 参考图侧有 _ref_text_mask，当前帧侧同样要有一份：
        # 待测画面上一般也叠着 OSD 文字，不排除掉照样会被当成角点。
        self._cur_text_mask: Optional[np.ndarray] = None
        # 缓存掩码对应的当前帧指纹（画面变了必须重算）
        self._cur_text_mask_key = None

        # 参考图侧的 ORB 特征缓存（姿态改正每帧都要匹配，算一次就够）
        self._ref_feat_key = None
        self._ref_kp = None
        self._ref_desc = None

        # 启用的误差模型（用于微调，非主要计算）
        self.pitch_error_model = ErrorModel(
            name="纵倾误差微调",
            description="船舶纵向倾斜的微调量（主要从图像计算）",
            magnitude=0.0,
            correction_factor=1.0,
            enabled=True,
        )
        self.roll_error_model = ErrorModel(
            name="横倾误差微调",
            description="船舶横向倾斜的微调量（主要从图像计算）",
            magnitude=0.0,
            correction_factor=1.0,
            enabled=True,
        )
        self.yaw_error_model = ErrorModel(
            name="艏摇误差微调",
            description="船舶艏向偏转的微调量（主要从图像计算）",
            magnitude=0.0,
            correction_factor=1.0,
            enabled=True,
        )

        self._orb = None
        # ORB 的互斥锁：预热线程与检测线程共用同一个 ORB 对象
        self._orb_lock = threading.Lock()
        self._orb_warm = False
        # 裁剪检测时，掩码外接矩形向外扩展的余量（像素）。
        # OpenCV 的 ORB 会丢弃距离图像边缘 31 px 以内的特征点
        # （borderSize），余量必须大于它，否则裁剪图边缘的特征会被整片丢掉。
        self.orb_crop_padding_px: int = 40

    # ==================================================================
    # ORB 特征
    # ==================================================================
    def _get_orb(self):
        """获取 ORB 特征检测器（延迟初始化）"""
        if self._orb is None:
            # nfeatures 是**整幅图**的特征点上限。
            # 第二十轮起从 1000 提到 3000：特征检测被掩码限制在船体附近，
            # 上限太低时"画面里有好几条船 + 船很大"的场景特征点不够，
            # 匹配数只有十几个（实测 11 个），姿态改正的可信度闸门
            # （匹配数 ≥ min_matches）直接把它判死。
            self._orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8)
        return self._orb

    def warmup_orb(self) -> None:
        """
        预热 ORB（第二十六轮性能优化）

        实测：进程内**第一次**调用 ``cv2.ORB.detectAndCompute`` 要 ~1.2 s
        （与图像大小无关 —— 64×64 的小图也是 1.2 s，是 OpenCV 内部
        一次性初始化）；之后的调用只要 5~40 ms。

        这 1.2 s 若落在视频的第一帧上，用户看到的就是"第一帧卡住 2 秒"。
        因此在检测器构造时用**后台线程**提前热身，视频线程接手时
        OpenCV 已经初始化完毕，首帧不再有一次性开销。
        """
        try:
            with self._orb_lock:
                if self._orb_warm:
                    return
                probe = np.zeros((64, 64), dtype=np.uint8)
                probe[16:48, 16:48] = 255
                self._get_orb().detectAndCompute(probe, None)
                self._orb_warm = True
        except Exception:
            # 预热失败不影响功能，只是首帧会慢一点
            pass

    def _detect_orb_features(self, gray: np.ndarray,
                             mask: Optional[np.ndarray]) -> Tuple:
        """
        在掩码限制下检测 ORB 特征（**按掩码区域裁剪**，第二十六轮性能优化）

        关键事实一：OpenCV 的 ORB 即便给了掩码，也依然会在**整幅图**上
        建金字塔、跑 FAST，掩码只是在最后过滤特征点 ——
        也就是说"把角点限定在检测框范围内"这件事**一点都不省时间**。

        关键事实二：进程内**第一次**调用 detectAndCompute 要 ~1.2 s
        （与图像大小无关，是 OpenCV 的一次性初始化），
        之后的调用才是真实耗时。

        实测（1080p 帧，掩码只留船体所在的 692×200 区域，第二次起算）：
            整图 + 掩码 → 38 ms
            裁剪 + 掩码 →  9 ms      （约 4 倍）

        因此这里改成：先把掩码允许区域的**外接矩形**（外扩一圈余量）裁出来，
        只在小图上检测，再把特征点坐标平移回整图坐标系（下游的匹配 / RANSAC
        全部用整图坐标，语义不变）。

        **外扩余量是必须的**：OpenCV 的 ORB 在建金字塔时会把距离图像边缘
        ``borderSize = 31`` 像素以内的特征点全部丢弃。如果裁剪区域正好等于
        掩码的外接矩形，那么掩码允许的像素几乎全都贴着裁剪图的边缘，
        结果是**一个特征点都检不出来**（实测：船框区域 145×85，
        整图检测 175 个点，裁剪检测 0 个点）。

        :param gray: 灰度图
        :param mask: uint8 掩码（255=允许检测）；None 表示整图检测
        :return: ``(keypoints, desc)``
        """
        if gray is None:
            return None, None
        with self._orb_lock:
            orb = self._get_orb()
            if mask is None:
                return orb.detectAndCompute(gray, None)

            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                return None, None
            h, w = gray.shape[:2]
            # 外扩余量：至少要盖住 ORB 的 borderSize（31），再多留一点
            pad = self.orb_crop_padding_px
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(w - 1, int(xs.max()) + pad)
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(h - 1, int(ys.max()) + pad)
            crop_area = (x1 - x0 + 1) * (y1 - y0 + 1)
            # 裁剪后没小多少 → 不裁（省掉坐标平移的开销）
            if crop_area > 0.85 * h * w:
                return orb.detectAndCompute(gray, mask)

            crop = np.ascontiguousarray(gray[y0:y1 + 1, x0:x1 + 1])
            crop_mask = np.ascontiguousarray(mask[y0:y1 + 1, x0:x1 + 1])
            kp, desc = orb.detectAndCompute(crop, crop_mask)
        if kp is None or len(kp) == 0:
            return kp, desc
        # 坐标平移回整图坐标系
        shifted = [
            cv2.KeyPoint(float(p.pt[0]) + x0, float(p.pt[1]) + y0,
                         p.size, p.angle, p.response, p.octave, p.class_id)
            for p in kp
        ]
        return shifted, desc

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        """统一转灰度"""
        if frame is None:
            raise ValueError('帧为空')
        if len(frame.shape) == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    @staticmethod
    def _build_roi_mask(shape, roi_boxes, expand_px: float = 40.0,
                        min_side_px: float = 96.0):
        """
        生成"只在检测框附近做特征检测"的掩码

        交付要求："角点检测的范围只需要在检测框附近即可，不然因为图片
        或者视频可能会存在有文字在图中，导致也被检测为角点"。
        第十一轮进一步明确："可以上下左右各扩展一些像素用于角点检测
        和姿态改正" —— 扩展量用**像素**表示（不再按框尺寸的比例放大，
        否则小目标会被扩成一大片，又变成全局检测）。

        船载相机的画面上通常叠了 OSD 文字（时间、距离、倍率…），
        文字的笔画全是角点，全图检测会把它们一起吃进来，
        姿态改正的匹配点就会落在文字上 —— 那是完全错误的特征。

        :param shape: 图像尺寸 (h, w)
        :param roi_boxes: ``[(x1, y1, x2, y2), ...]``，**当前帧**坐标系的检测框
        :param expand_px: 检测框**上下左右各**向外扩展的像素数
        :param min_side_px: 扩展后的区域最小边长（太小则特征点不够，
            再向四周补足到该尺寸）
        :return: uint8 掩码（255=允许检测）；没有可用 ROI 时返回 ``None``（全图检测）
        """
        if not roi_boxes:
            return None
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        drawn = 0
        exp = float(max(0.0, expand_px))
        min_side = float(max(0.0, min_side_px))
        for box in roi_boxes:
            try:
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
            except (TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            # 上下左右各扩展 exp 像素
            ex1, ex2 = x1 - exp, x2 + exp
            ey1, ey2 = y1 - exp, y2 + exp
            # 区域太小 → 以中心为准补足到最小边长（保证还有足够特征点）
            if min_side > 0 and (ex2 - ex1) < min_side:
                cx = (ex1 + ex2) * 0.5
                ex1, ex2 = cx - min_side * 0.5, cx + min_side * 0.5
            if min_side > 0 and (ey2 - ey1) < min_side:
                cy = (ey1 + ey2) * 0.5
                ey1, ey2 = cy - min_side * 0.5, cy + min_side * 0.5
            ex1 = int(max(0, min(w - 1, round(ex1))))
            ey1 = int(max(0, min(h - 1, round(ey1))))
            ex2 = int(max(ex1 + 1, min(w - 1, round(ex2))))
            ey2 = int(max(ey1 + 1, min(h - 1, round(ey2))))
            mask[ey1:ey2 + 1, ex1:ex2 + 1] = 255
            drawn += 1
        return mask if drawn else None

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_box(box) -> Optional[Tuple[int, int, int, int]]:
        """把检测框规整成 ``(x1, y1, x2, y2)`` 整数元组；不合法时返回 None"""
        if box is None:
            return None
        try:
            x1, y1, x2, y2 = [float(v) for v in tuple(box)[:4]]
        except (TypeError, ValueError, IndexError):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))

    # ------------------------------------------------------------------
    def set_roi_expand_px(self, expand_px: float) -> None:
        """
        设置角点检测范围（检测框上下左右各向外扩展多少像素）

        第二十二轮交付："角点检测的范围…就在船舶检测框范围之内
        （上下左右各扩展 N 个像素，N 可设置）"。

        :param expand_px: 扩展像素数；负数按 0 处理
        """
        self.roi_expand_px = max(0.0, float(expand_px))
        # 范围变了 → 当前帧的文字掩码缓存也一并作废
        self._cur_text_mask = None
        self._cur_text_mask_key = None

    # ------------------------------------------------------------------
    def _reference_boxes(self) -> List[Tuple[int, int, int, int]]:
        """参考图侧参与角点检测的船框（优先用全部船，其次退回单框）"""
        if self._reference_ship_boxes:
            return list(self._reference_ship_boxes)
        if self._reference_ship_box:
            return [self._reference_ship_box]
        return []

    # ------------------------------------------------------------------
    def _reference_detection_mask(self, shape) -> Optional[np.ndarray]:
        """
        参考图侧"只在船体附近"的角点检测掩码

        = 参考图里船的检测框 + 上下左右各扩展 ``roi_expand_px`` 像素。
        画面里检出了多条船时，**每一条船都算**（第二十轮起）。

        :return: uint8 掩码（255=允许检测）；没有检测框时返回 None
        """
        boxes = self._reference_boxes()
        if not boxes:
            return None
        return self._build_roi_mask(shape, boxes,
                                    self.roi_expand_px,
                                    self.roi_min_side_px)

    # ------------------------------------------------------------------
    @staticmethod
    def _detect_text_mask(gray: np.ndarray,
                          max_char_h_ratio: float = 0.16,
                          min_char_h: int = 4,
                          dilate_ratio: float = 0.35,
                          min_group: int = 3) -> Optional[np.ndarray]:
        """
        找出画面里的**文字/标注区域**（返回掩码，255 = 属于文字区域）

        为什么需要：船载相机画面上叠着 OSD 文字（时间、距离、倍率、船名…），
        文字的每一笔都是角点，全图 ORB 检测必然把它们当成有效特征点，
        匹配出来的"特征点"其实落在文字上 —— 这是无效特征点，
        会直接影响姿态改正的稳定性。

        做法（不依赖 OCR，纯图像学）：
        1. 求梯度图（对明暗极性不敏感，深色字/浅色字都能抓到）；
        2. Otsu 二值化 + 连通域分析，挑出"字符形状"的小连通块
           （高度在合理字符尺度内、长宽比像字符、填充率像笔画）；
        3. 把彼此相邻、基线一致的字符块并成"文本行"
           —— 只有成组出现的才可能是文字，海浪、栏杆不会成排；
        4. 把这些行整块涂成掩码，并按字符高度适当膨胀，
           把笔画边缘一起覆盖掉。

        :param gray: 灰度图
        :return: uint8 掩码（255=文字区域）；没找到文字时返回 None
        """
        if gray is None or gray.size == 0:
            return None
        h, w = gray.shape[:2]
        if h < 8 or w < 8:
            return None

        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT,
                                 np.ones((3, 3), np.uint8))
        _, bw = cv2.threshold(grad, 0, 255,
                              cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        num, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
        max_char_h = max(min_char_h, int(round(h * max_char_h_ratio)))

        cands: List[List[int]] = []
        for i in range(1, num):
            x, y, cw, ch, area = (int(v) for v in stats[i][:5])
            if ch < min_char_h or ch > max_char_h:
                continue
            if cw < 2 or cw > max_char_h * 2:
                continue
            fill = area / float(max(cw * ch, 1))
            if fill < 0.10 or fill > 0.95:
                continue
            aspect = cw / float(ch)
            if aspect < 0.08 or aspect > 2.5:
                continue
            cands.append([x, y, cw, ch])

        if len(cands) < min_group:
            return None

        # ---- 并查集：把基线一致、横向相邻的字符块并成文本行 ----
        parent = list(range(len(cands)))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(len(cands)):
            xi, yi, wi, hi = cands[i]
            ci = yi + hi / 2.0
            for j in range(i + 1, len(cands)):
                xj, yj, wj, hj = cands[j]
                cj = yj + hj / 2.0
                scale = float(max(hi, hj))
                if abs(ci - cj) > 0.6 * scale:
                    continue
                gap = max(xi, xj) - min(xi + wi, xj + wj)
                if gap > 2.5 * scale:
                    continue
                union(i, j)

        groups: Dict[int, List[int]] = {}
        for i in range(len(cands)):
            groups.setdefault(find(i), []).append(i)

        mask = np.zeros((h, w), dtype=np.uint8)
        hit = False
        for idxs in groups.values():
            if len(idxs) < min_group:
                continue
            hit = True
            for i in idxs:
                x, y, cw, ch = cands[i]
                pad = max(2, int(round(ch * dilate_ratio)))
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(w, x + cw + pad)
                y1 = min(h, y + ch + pad)
                mask[y0:y1, x0:x1] = 255

        if not hit:
            return None
        return mask

    # ------------------------------------------------------------------
    def _get_reference_text_mask(self, gray_ref: np.ndarray) -> Optional[np.ndarray]:
        """取（并缓存）参考图上的文字区域掩码"""
        key = (gray_ref.shape[:2],
               int(gray_ref[::16, ::16].sum()),
               int(gray_ref[::32, ::32].sum()))
        if self._ref_text_mask is not None and self._ref_text_mask_key == key:
            return self._ref_text_mask
        mask = self._detect_text_mask(gray_ref)
        self._ref_text_mask = mask
        self._ref_text_mask_key = key
        return mask

    def _build_reference_mask(self, shape) -> Optional[np.ndarray]:
        """
        参考图侧的特征检测掩码 = 船体区域 ∩ (非文字区域)

        船体区域的来源（按可靠程度排序）：
        1. **参考图里船的检测框**（:attr:`_reference_ship_box`）——
           最可靠：那是检测器实实在在检出来的船；
        2. 匹配后反推出来的区域（:attr:`_reference_roi`）——
           兜底：没有检测框时用，但可能被文字误匹配污染。

        :return: uint8 掩码（255=允许检测）；None 表示全图检测
        """
        roi_mask = None
        if self._reference_boxes():
            roi_mask = self._reference_detection_mask(shape)
        elif self._reference_roi:
            roi_mask = self._build_roi_mask(shape, [self._reference_roi],
                                            self.roi_expand_px,
                                            self.roi_min_side_px)

        text_mask = self._ref_text_mask
        if text_mask is None:
            return roi_mask

        allowed = cv2.bitwise_not(text_mask)
        if roi_mask is not None:
            allowed = cv2.bitwise_and(allowed, roi_mask)

        h, w = shape[:2]
        # 排除文字之后可用区域太小 → 放弃掩码，避免把匹配直接搞失效
        if int((allowed > 0).sum()) < 0.05 * h * w:
            return roi_mask
        return allowed

    # ------------------------------------------------------------------
    def _get_current_text_mask(self, gray_cur: np.ndarray) -> Optional[np.ndarray]:
        """取（并缓存）当前帧上的文字区域掩码"""
        key = (gray_cur.shape[:2],
               int(gray_cur[::16, ::16].sum()),
               int(gray_cur[::32, ::32].sum()))
        if self._cur_text_mask is not None and self._cur_text_mask_key == key:
            return self._cur_text_mask
        mask = self._detect_text_mask(gray_cur)
        self._cur_text_mask = mask
        self._cur_text_mask_key = key
        return mask

    def _current_detection_mask(self, shape, roi_boxes,
                                gray_cur: Optional[np.ndarray] = None
                                ) -> Optional[np.ndarray]:
        """
        当前帧（待测画面）侧的特征检测掩码

        交付要求（第二十二轮）："角点检测的范围…就在船舶检测框范围之内
        （上下左右各扩展 N 个像素，N 可设置）…不得再检测到文字"。

        因此这里的掩码 = （检测框上下左右各扩展 N 像素）∩（非文字区域）。
        拿不到检测框时退化为"整幅图去掉文字" —— 宁可少几个特征点，
        也不能把 OSD 文字当成角点。

        :param shape: 图像尺寸 (h, w)
        :param roi_boxes: 当前帧的检测框列表
        :param gray_cur: 当前帧灰度图（用于算文字掩码，可为 None）
        :return: uint8 掩码（255=允许检测）；None 表示不限（整图检测）
        """
        h, w = shape[:2]
        roi_mask = self._build_roi_mask(shape, roi_boxes,
                                        self.roi_expand_px,
                                        self.roi_min_side_px)
        text_mask = None
        if gray_cur is not None:
            text_mask = self._get_current_text_mask(gray_cur)
        if text_mask is None:
            return roi_mask

        allowed = cv2.bitwise_not(text_mask)
        if roi_mask is not None:
            allowed = cv2.bitwise_and(allowed, roi_mask)
        # 排除文字之后可用区域太小 → 保留区域掩码（宁可特征点少）
        if int((allowed > 0).sum()) < 0.02 * h * w:
            return roi_mask
        return allowed

    # ==================================================================
    # 参考帧管理
    # ==================================================================
    @staticmethod
    def _derive_reference_roi(shape, kp_ref, good,
                              min_points: int = 4,
                              min_area_ratio: float = 0.004,
                              max_area_ratio: float = 0.55
                              ) -> Optional[Tuple[int, int, int, int]]:
        """
        由匹配上的**参考点**反推"船体在参考图里的区域"

        为什么要这一步：参考图上同样叠着 OSD 文字，全图检测会把文字笔画
        当成角点。第一次匹配时还不知道船体在参考图里的位置，只能先做
        全图匹配；匹配成功之后，用落在船上的那些参考点框出船体区域，
        之后的检测与匹配就只在这个区域里进行。

        用**分位数**（而不是 min/max）算包围盒：个别离群点（匹配到文字
        角点上的）不会把区域撑成整幅图。

        :param shape: 参考图尺寸 (h, w)
        :param kp_ref: 参考图的特征点
        :param good: 匹配上的点（**已通过几何校验**的内点）
        :return: 区域 ``(x1, y1, x2, y2)``；不可靠时返回 None
        """
        try:
            pts = [kp_ref[m.queryIdx].pt for m in good]
        except Exception:
            return None
        if len(pts) < min_points:
            return None

        xs = sorted(float(p[0]) for p in pts)
        ys = sorted(float(p[1]) for p in pts)
        n = len(xs)
        lo = max(0, int(n * 0.05))
        hi = min(n - 1, int(n * 0.95))
        x1, x2 = xs[lo], xs[hi]
        y1, y2 = ys[lo], ys[hi]
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None

        h, w = shape[:2]
        area = (x2 - x1) * (y2 - y1)
        total = float(max(h, 1) * max(w, 1))
        # 区域太小 → 只是几个零散的点，不足以代表船体
        if area < min_area_ratio * total:
            return None
        # 区域几乎铺满全图 → 限制没有意义（多半是匹配本身不可靠）
        if area > max_area_ratio * total:
            return None
        return (int(x1), int(y1), int(x2), int(y2))

    # ------------------------------------------------------------------
    @staticmethod
    def _verify_matches_geometry(cur_pts: np.ndarray,
                                 ref_pts: np.ndarray,
                                 ransac_px: float = 4.0
                                 ) -> Optional[np.ndarray]:
        """
        用**几何一致性**筛掉错误匹配（第十一轮）

        为什么需要：参考图上叠着 OSD 文字，文字笔画也是角点，
        ORB 描述子会把"长得像"的文字角点匹配到船体角点上。
        这类匹配在描述子层面无法区分，但它们**不服从同一个几何变换** ——
        船体在两帧之间是刚体的，位置只差一个缩放+旋转+平移。

        做法：用 RANSAC 估计一个**相似变换**（缩放+旋转+平移），
        落在模型内点的匹配才是真的；离群点（文字）被丢掉。

        :param cur_pts: 当前帧匹配点 (N, 2)
        :param ref_pts: 参考图匹配点 (N, 2)
        :param ransac_px: 内点重投影误差门限（像素）
        :return: 布尔掩码（N,）；无法校验时返回 None（表示"全部保留"）
        """
        try:
            if cur_pts is None or ref_pts is None:
                return None
            n = int(len(cur_pts))
            if n < 4 or len(ref_pts) != n:
                return None
            src = np.asarray(cur_pts, dtype=np.float32).reshape(-1, 1, 2)
            dst = np.asarray(ref_pts, dtype=np.float32).reshape(-1, 1, 2)
            # 相似变换：船是刚体，两帧之间只差缩放/旋转/平移
            M, inliers = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC,
                ransacReprojThreshold=float(ransac_px), maxIters=2000)
            if inliers is None:
                return None
            mask = np.asarray(inliers).reshape(-1).astype(bool)
            if int(mask.sum()) < 4:
                return None
            return mask
        except Exception:
            return None

    # ------------------------------------------------------------------
    def _reference_features(self, gray_ref: np.ndarray,
                             ref_mask: Optional[np.ndarray]
                             ) -> Tuple:
        """
        取参考图的 ORB 特征（**带缓存**）

        姿态改正在视频里是**每帧**都要做的，而 ORB 检测是整条链路里
        最耗时的一步。参考图在整段时间里是同一张，特征点完全不变，
        没必要每帧重算 —— 这里按"参考图指纹 + 船体区域"缓存。

        :return: ``(kp, desc)``
        """
        key = (gray_ref.shape[:2],
               int(gray_ref[::16, ::16].sum()),
               int(gray_ref[::32, ::32].sum()),
               self._reference_roi,
               self._reference_ship_box,
               tuple(self._reference_ship_boxes))
        if self._ref_feat_key == key and self._ref_kp is not None:
            return self._ref_kp, self._ref_desc
        kp, desc = self._detect_orb_features(gray_ref, ref_mask)

        # 第二十二轮交付：**不再**降级为"整帧 − 文字掩码"。
        # 角点检测范围必须是「检测框 上下左右各扩展 N 像素」，
        # 整帧重检虽然排除了文字，角点仍然落在船框之外 ——
        # 姿态改正会把框外的海浪/栏杆当成船体特征，改正量随之跑偏。
        # 特征不够就如实报"特征点不足"。

        self._ref_feat_key = key
        self._ref_kp = kp
        self._ref_desc = desc
        return kp, desc

    def _text_free_mask(self, gray_ref: np.ndarray) -> Optional[np.ndarray]:
        """整幅图去掉文字区域后的掩膜（当前帧没有检测框时的兜底）"""
        text_mask = self._get_reference_text_mask(gray_ref)
        if text_mask is None:
            return None
        return cv2.bitwise_not(text_mask)

    def _invalidate_reference_cache(self) -> None:
        """参考图换了 → 文字掩码与特征缓存全部作废"""
        self._ref_text_mask = None
        self._ref_text_mask_key = None
        self._ref_feat_key = None
        self._ref_kp = None
        self._ref_desc = None

    # ------------------------------------------------------------------
    def _match_with_ref_roi(self, gray_ref: np.ndarray, gray_cur: np.ndarray,
                             cur_mask: Optional[np.ndarray] = None):
        """
        ORB 匹配（**参考图侧同样限定在船体区域内、且排除文字区域**）

        第一次匹配时还不知道船体在参考图里的位置，先做"排除文字"的全图匹配；
        匹配成功之后用**几何校验后的内点**反推出船体区域
        （:meth:`_derive_reference_roi`），立刻用这个区域重做一次匹配，
        之后的每一次匹配都直接带掩码（特征点还有缓存，不用重复算）。

        限定之后如果匹配反而变差（船体区域太小、特征点不够），
        自动退回第一次的结果 —— 限定只是"锦上添花"，
        不能因为它把姿态改正搞失效。

        :return: (kp_ref, kp_cur, good_matches, reason)
        """
        # 先算参考图上的文字区域（结果缓存，换参考图时失效）
        self._get_reference_text_mask(gray_ref)

        ref_mask = self._build_reference_mask(gray_ref.shape)
        cached = None
        if ref_mask is not None:
            # 船体区域已知 → 参考图特征直接用缓存（省掉一次 ORB 检测）
            cached = self._reference_features(gray_ref, ref_mask)
        kp_ref, kp_cur, good, reason = self._match_orb_features(
            gray_ref, gray_cur, cur_mask=cur_mask, ref_mask=ref_mask,
            ref_features=cached)

        if reason:
            # 掩码把特征点挡没了
            if ref_mask is None:
                return kp_ref, kp_cur, good, reason
            if self._reference_boxes():
                # 参考图里船的位置是已知的：退到全图匹配只会把 OSD 文字
                # 的角点吃回来（正是"角点不正确"的根因），宁可如实报失败
                return kp_ref, kp_cur, good, reason
            # 没有检测框（船体区域是反推出来的）→ 退回全图匹配，
            # 至少还能给出结果
            kp_ref, kp_cur, good, reason = self._match_orb_features(
                gray_ref, gray_cur, cur_mask=cur_mask, ref_mask=None)
            return kp_ref, kp_cur, good, reason

        if self._reference_boxes():
            # 参考图里船的位置已知（检测框给的）→ 这一轮就是限定后的匹配，
            # 不再走"匹配完再反推区域"那一圈（反推会被文字误匹配带偏）
            return kp_ref, kp_cur, good, reason

        if self._reference_roi:
            # 已经有船体区域了：这一轮就是限定后的匹配
            return kp_ref, kp_cur, good, reason

        # 首帧：反推参考图上的船体区域，再用这个区域重做一次匹配
        roi = self._derive_reference_roi(gray_ref.shape, kp_ref, good)
        if not roi:
            return kp_ref, kp_cur, good, reason
        self._reference_roi = roi
        mask2 = self._build_reference_mask(gray_ref.shape)
        kp2, cur2, good2, reason2 = self._match_orb_features(
            gray_ref, gray_cur, cur_mask=cur_mask, ref_mask=mask2,
            ref_features=self._reference_features(gray_ref, mask2))
        if reason2 or len(good2) < max(8, self.min_matches // 2):
            # 限定之后匹配反而更差 → 放弃这个区域，保留第一次的结果
            self._reference_roi = None
            self._ref_feat_key = None
            return kp_ref, kp_cur, good, reason
        return kp2, cur2, good2, reason2

    # ==================================================================
    #
    # 两条建立参考帧的路径：
    #   1. 视频模式：add_candidate_frame() 自动缓存**首个距离 > 门限的帧**并锁定；
    #   2. 图片模式：set_reference_image() 由用户手动指定参考图（双图流程）。
    # 两条路径互斥：手动指定之后，自动选帧不再介入。

    def add_candidate_frame(self, frame: np.ndarray, distance: float,
                            ship_box=None, ship_boxes=None):
        """
        添加候选参考帧（视频流路径）

        选取策略（按实测作业方式定）：船舶开向桥体，距离**由远及近**，
        因此把**第一个距离 > 远景门限（默认 3 km）的帧**保留下来作为姿态参考图，
        并**锁定**不再被后续更近的帧替换 —— 这正是"船舶还远、姿态畸变最小"的时刻。

        :param frame: 当前帧（BGR）
        :param distance: 当前帧对应的测距距离（米）
        :param ship_box: 当前帧里**船的检测框** ``(x1, y1, x2, y2)``。
            参考帧一旦被锁定，这个框就是参考图侧的"船体区域"，
            之后的角点检测只在它附近进行（上下左右各扩展若干像素）。
        :param ship_boxes: 当前帧里**所有**船的检测框（第二十轮起）。
            参考图侧的角点检测范围覆盖全部船 —— 只框一条会让
            匹配点少一半以上，姿态改正直接被判为不可信。
        """
        if frame is None or distance <= 0:
            return
        # 用户已手动指定参考图，或已经锁定过首个远景帧 → 不再自动选取
        if self.manual_reference or self._reference_locked:
            return
        # 图片模式没有视频流，自动选帧没有意义
        if not self.auto_reference_enabled:
            return

        try:
            distance = float(distance)
        except (TypeError, ValueError):
            return

        if self._best_candidate_distance is None or \
                distance > self._best_candidate_distance:
            self._best_candidate_distance = distance

        # ---- 取特征节流（第二十六轮性能优化）--------------------------
        #
        # ORB 特征检测是整条链路最贵的一步，而这里算出来的特征
        # 只用于决定"哪一帧当参考帧"：
        #   * 已到远景门限的帧 → 一定要算（可能当场锁定参考帧）；
        #   * 未到门限的帧     → 只有"明显比已有可用候选更远"才值得算。
        # 船是**由远及近**过来的，距离只会变小，因此绝大多数帧
        # 在这里被直接跳过（实测 6 帧里只算 1 帧 ORB）。
        self._candidate_calls += 1
        far_enough = distance > self.max_distance_threshold
        prev_best_feat = self._best_feature_distance
        new_best_feat = (prev_best_feat is None or
                         distance > prev_best_feat + self.candidate_distance_margin)
        if self.candidate_throttle_enabled:
            need_features = far_enough or (
                new_best_feat and (prev_best_feat is None or
                                   self._candidate_calls % max(1, self.candidate_min_interval) == 1))
        else:
            # 关掉节流 = 回到第二十六轮之前的"每帧都算"行为
            # （仅用于性能对照实验，正常运行不使用）
            need_features = True
        if not need_features:
            self._candidate_skipped += 1
            return

        gray = self._to_gray(frame)
        box = self._normalize_box(ship_box)
        boxes = []
        for raw in (ship_boxes or []):
            nb = self._normalize_box(raw)
            if nb is not None:
                boxes.append(nb)
        if box is not None and box not in boxes:
            boxes.insert(0, box)
        det_mask = None
        if boxes:
            # 只在船体附近检测特征点：更快，而且不会把 OSD 文字吃进来
            det_mask = self._current_detection_mask(gray.shape, boxes,
                                                    gray_cur=gray)
        self._candidate_orb_calls += 1
        keypoints, desc = self._detect_orb_features(gray, det_mask)
        if desc is None or len(desc) < self.min_matches:
            # 特征点不足 —— 如实放弃这一帧。
            # 第二十二轮交付：角点检测范围**必须**限定在
            # 「检测框 上下左右各扩展 N 像素」之内，绝不允许退回整图检测
            # （整图检测必然把 OSD 文字当成角点）。
            return

        # 远景门限之前：只留"最远的那一帧"作退化参考（不缓存整段视频）
        if self._fallback_candidate is None or \
                distance > self._fallback_candidate[0]:
            self._fallback_candidate = (distance, gray.copy(), keypoints, desc,
                                        box, boxes)
        # 记录"算出了可用特征的最远距离" —— 供下一次节流判定使用
        if self._best_feature_distance is None or \
                distance > self._best_feature_distance:
            self._best_feature_distance = distance

        if distance > self.max_distance_threshold:
            # 首个远景帧 —— 缓存并锁定
            self._apply_reference(distance, gray, keypoints, desc,
                                  color=frame, is_far=True, locked=True,
                                  ship_box=box, ship_boxes=boxes)
            print(f"[姿态参考帧] 已缓存首个远景帧（距离 {distance:.1f} m > "
                  f"{self.max_distance_threshold:.0f} m），姿态改正开始")
            return

        # 没到远景门限：默认继续等待
        if not self.require_far_reference and self._fallback_candidate is not None:
            d, g, kp, ds, fb_box, fb_boxes = self._fallback_candidate
            self._apply_reference(d, g, kp, ds, color=None, is_far=False,
                                  locked=False, ship_box=fb_box,
                                  ship_boxes=fb_boxes)

    # ------------------------------------------------------------------
    def _apply_reference(self, distance: float, gray: np.ndarray,
                         keypoints, desc, color: Optional[np.ndarray],
                         is_far: bool, locked: bool,
                         ship_box=None, ship_boxes=None) -> None:
        """把选中的候选帧登记为当前参考帧"""
        self.reference_distance = float(distance)
        self.reference_keypoints = keypoints
        self.reference_desc = desc
        self.reference_frame = gray
        self.reference_is_far = bool(is_far)
        self._reference_locked = bool(locked)
        self.reference_source = 'auto'
        # 换参考图 → 之前反推出来的"船体区域"与特征缓存全部作废
        self._reference_roi = None
        self._reference_ship_box = self._normalize_box(ship_box)
        self._reference_ship_boxes = [
            nb for nb in (self._normalize_box(b) for b in (ship_boxes or []))
            if nb is not None
        ]
        self._invalidate_reference_cache()
        if color is not None:
            self.reference_color_frame = color.copy()

    # ------------------------------------------------------------------
    def set_reference_image(self, frame: np.ndarray,
                            distance: Optional[float] = None,
                            ship_box=None) -> Dict:
        """
        用户手动指定姿态改正的参考图（图片模式的双图流程）

        典型用法：一张远景参考图 + 一张近景待测图。
        参考图由用户指定后，**不再受 3 km 远景门限约束** —— 门限是给
        视频自动选帧用的，人工指定意味着用户自己已经判断过参考性。

        :param frame: 参考图（BGR）
        :param distance: 参考图对应的距离（米，可为 None）
        :param ship_box: 参考图里**船的检测框** ``(x1, y1, x2, y2)``。
            给了之后参考图侧的角点检测就只在这个框（上下左右各扩展
            ``roi_expand_px`` 像素）里进行 —— 参考图上同样叠着 OSD 文字，
            不限定的话文字笔画会被当成角点，匹配点全落在文字上。
        :return: 参考帧状态字典（见 :meth:`reference_status`）
        """
        if frame is None:
            raise ValueError('参考图为空')
        gray = self._to_gray(frame)
        box = self._normalize_box(ship_box)
        # 限定在船体附近做特征检测（"检测框 上下左右各扩展 N 像素"）。
        # 第二十二轮交付：**不再**退回整图检测 —— 整图检测必然把 OSD 文字
        # 当成角点，参考图侧的匹配点因此全部落在文字上。
        det_mask = None
        if box is not None:
            det_mask = self._current_detection_mask(gray.shape, [box],
                                                    gray_cur=gray)
        keypoints, desc = self._detect_orb_features(gray, det_mask)
        num_kp = 0 if keypoints is None else len(keypoints)
        if desc is None or num_kp < self.min_matches:
            # 关键：**不要清空已有的参考图**。
            # 早先这里把参考帧、特征点、距离全部置空，结果是：
            # 用户挑了一张特征点不够的图 → 报错 → 之前那张好的参考图
            # 也被连带清掉，界面却还显示着旧参考图（检测器与界面不同步），
            # 用户只能重头再来。现在保留原参考图，只把失败原因抛出去。
            kept = '（已保留上一张参考图）' if self.reference_frame is not None else ''
            raise ValueError(
                f'参考图可用特征点不足（{num_kp} < {self.min_matches}），'
                f'无法用于姿态改正{kept}')

        self.reference_frame = gray
        self.reference_keypoints = keypoints
        self.reference_desc = desc
        self.reference_color_frame = frame.copy()
        self.manual_reference = True
        self.reference_source = 'manual'
        self._reference_locked = True
        self.reference_is_far = True
        # 换参考图 → 之前反推出来的"船体区域"与特征缓存全部作废
        self._reference_roi = None
        self._reference_ship_box = box
        self._reference_ship_boxes = [box] if box else []
        self._invalidate_reference_cache()
        self.reference_distance = float(distance) if distance else None
        print(f"[姿态参考帧] 用户指定参考图（特征点 {num_kp} 个"
              f"{'，船体框 ' + str(box) if box else ''}）")
        return self.reference_status()

    # ------------------------------------------------------------------
    def clear_reference_image(self) -> Dict:
        """
        清除手动指定的参考图

        清除后：
        - 视频模式回到"自动缓存首个远景帧"的策略；
        - 图片模式没有任何参考图 → 姿态改正**不进行**，界面提示"无参考图片"。
        """
        self.manual_reference = False
        self.reference_source = 'auto'
        self.reference_frame = None
        self.reference_keypoints = None
        self.reference_desc = None
        self.reference_color_frame = None
        self.reference_distance = None
        self.reference_is_far = False
        self._reference_locked = False
        self._reference_roi = None
        self._reference_ship_box = None
        self._reference_ship_boxes = []
        self._fallback_candidate = None
        self._best_candidate_distance = None
        self._best_feature_distance = None
        return self.reference_status()

    # ------------------------------------------------------------------
    def reset_auto_candidate_state(self) -> None:
        """
        清空"自动选参考帧"的候选状态（换数据源时调用）

        视频链路里参考帧一旦锁定就不再更换（这是"首个远景帧"策略）。
        换一段视频后必须把锁解开，否则**新视频永远拿不到自己的参考帧**
        —— 姿态改正会一直沿用上一段视频的参考图。
        手动指定的参考图不受影响。
        """
        self._reference_locked = False
        self._fallback_candidate = None
        self._best_candidate_distance = None
        self._best_feature_distance = None
        self._candidate_calls = 0
        self._candidate_orb_calls = 0
        self._candidate_skipped = 0
        if not self.manual_reference:
            self.reference_frame = None
            self.reference_keypoints = None
            self.reference_desc = None
            self.reference_color_frame = None
            self.reference_distance = None
            self.reference_is_far = False
            self._reference_roi = None
            self._reference_ship_box = None
            self._reference_ship_boxes = []

    # ------------------------------------------------------------------
    @property
    def candidate_stats(self) -> Dict:
        """候选参考帧取特征的统计（供性能观测与验收脚本使用）"""
        return {
            'calls': int(self._candidate_calls),
            'orb_calls': int(self._candidate_orb_calls),
            'skipped': int(self._candidate_skipped),
        }

    # ------------------------------------------------------------------
    def set_auto_reference(self, enabled: bool) -> None:
        """
        开关"自动选参考帧"

        :param enabled: True=视频模式（从视频流缓存首个远景帧）；
                        False=图片模式（没有视频流，只能用手动指定的参考图）
        """
        self.auto_reference_enabled = bool(enabled)
        if not enabled:
            self._fallback_candidate = None
            self._best_feature_distance = None

    # ------------------------------------------------------------------
    def reference_status(self) -> Dict:
        """
        参考帧状态（供界面提示与统计使用）

        :return: 含 status / has_reference / reference_distance / best_distance /
                 threshold_m / far_available / source / message 的字典
        """
        threshold = float(self.max_distance_threshold)
        best = self._best_candidate_distance
        has_ref = self.reference_frame is not None
        far_available = has_ref and bool(self.reference_is_far)
        source = self.reference_source

        if has_ref and source == 'manual':
            status = 'ready'
            message = ('姿态改正进行中（用户指定参考图）'
                       if not self.reference_distance else
                       f'姿态改正进行中（用户指定参考图，{self.reference_distance:.0f} m）')
        elif far_available:
            status = 'ready'
            message = (f'姿态改正进行中（已缓存首个远景参考帧 '
                       f'{self.reference_distance:.0f} m）')
        elif has_ref:
            status = 'ready_near'
            message = (f'姿态改正进行中（参考帧 {self.reference_distance:.0f} m，'
                       f'未达远景门限 {threshold:.0f} m）')
        elif not self.auto_reference_enabled:
            # 图片模式：没有视频流，永远等不到远景帧 → 明确提示"无参考图片"
            status = 'no_reference'
            message = '无参考图片，不进行姿态改正'
        elif best is not None and best > 0:
            status = 'waiting_far'
            message = (f'等待远距离参考图像：当前最远 {best:.0f} m，'
                       f'需 ≥ {threshold:.0f} m 后开始姿态改正')
        else:
            status = 'no_candidate'
            message = f'等待远距离参考图像（需 ≥ {threshold:.0f} m）'
        return {
            'status': status,
            'has_reference': has_ref,
            'reference_distance': self.reference_distance,
            'best_distance': best,
            'threshold_m': threshold,
            'far_available': far_available,
            'require_far_reference': self.require_far_reference,
            'source': source,
            'manual': bool(self.manual_reference),
            'auto_enabled': bool(self.auto_reference_enabled),
            'message': message,
        }

    # ==================================================================
    # F2 核心：相对位姿估计
    # ==================================================================
    def _match_orb_features(self, gray_ref: np.ndarray, gray_cur: np.ndarray,
                            cur_mask: Optional[np.ndarray] = None,
                            ref_mask: Optional[np.ndarray] = None,
                            ref_features: Optional[Tuple] = None):
        """
        ORB 特征检测 + 匹配（相对位姿估计与匹配可视化共用的唯一实现）

        第十一轮："角点间的匹配可以用 KNN、或者暴力匹配等方式，总之要
        确保功能正确，同时要性能好"。

        现在的做法（三种手段叠加，缺一不可）：

        1. **暴力汉明匹配（crossCheck）**：互为最近邻的一对才保留；
        2. **KNN + 比率测试**（Lowe）：正向与**反向**各做一次，
           两个方向都通过比率测试的匹配才叫"互检通过"；
        3. **几何一致性校验**（RANSAC 相似变换）：船是刚体，
           真匹配必然服从同一个缩放+旋转+平移，文字误匹配不服从。

        早先的实现把交叉检验的结果**无条件**收下（比率测试只对 KNN
        结果生效），于是大量"匹配到 OSD 文字"的错配被放行 ——
        这正是"载入参考图后角点不正确"的根因。

        :param cur_mask: 当前图的特征检测掩码（255=允许）；None 表示全图检测
        :param ref_mask: 参考图的特征检测掩码（255=允许）；None 表示全图检测
        :param ref_features: 已算好的参考图特征 ``(kp, desc)``（缓存命中时
            传入，省掉一次 ORB 检测 —— 姿态改正每帧都要匹配，这一步最耗时）
        :return: (kp_ref, kp_cur, good_matches, reason)
                 reason 为空字符串表示匹配成功
        """
        if ref_features is not None:
            kp_ref, desc_ref = ref_features
        else:
            kp_ref, desc_ref = self._detect_orb_features(gray_ref, ref_mask)
        kp_cur, desc_cur = self._detect_orb_features(gray_cur, cur_mask)

        if desc_ref is None or desc_cur is None:
            return kp_ref, kp_cur, [], 'ORB 描述子为空'
        if len(desc_ref) < self.min_matches or len(desc_cur) < self.min_matches:
            return kp_ref, kp_cur, [], '特征点不足'

        # ---- 1) 暴力汉明匹配（互为最近邻）----
        #
        # 注意：``BFMatcher(crossCheck=True)`` **不支持 knnMatch**
        # （OpenCV 会把它降级成 k=1 并直接抛异常）。早先这里用同一个
        # matcher 调 knnMatch，异常被 except 吞掉 → **比率测试从来没
        # 真正执行过**，只剩交叉检验，错配大量放行。两个 matcher 分开用。
        bf_cross = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        bf_knn = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        try:
            cross_matches = bf_cross.match(desc_ref, desc_cur)
        except Exception:
            cross_matches = []

        # ---- 2) KNN + 比率测试（正向 + 反向互检）----
        ratio_pairs = set()
        try:
            for pair in bf_knn.knnMatch(desc_ref, desc_cur, k=2):
                if len(pair) < 2:
                    continue
                m, n = pair[0], pair[1]
                if m.distance < self.ratio_threshold * n.distance:
                    ratio_pairs.add((int(m.queryIdx), int(m.trainIdx)))
        except Exception:
            ratio_pairs = set()
        try:
            for pair in bf_knn.knnMatch(desc_cur, desc_ref, k=2):
                if len(pair) < 2:
                    continue
                m, n = pair[0], pair[1]
                if m.distance < self.ratio_threshold * n.distance:
                    # 反向匹配：query = 当前帧，train = 参考图
                    # → (参考图索引, 当前帧索引)
                    ratio_pairs.add((int(n.trainIdx), int(m.queryIdx)))
        except Exception:
            pass

        # ---- 3) 几何一致性校验（RANSAC 相似变换）----
        cand = [(int(m.queryIdx), int(m.trainIdx)) for m in cross_matches]
        for pair in ratio_pairs:
            if pair not in cand:
                cand.append(pair)
        good: List = []
        if cand:
            cur_pts = np.array([kp_cur[q].pt for (_q, q) in cand],
                               dtype=np.float32)
            ref_pts = np.array([kp_ref[q].pt for (q, _t) in cand],
                               dtype=np.float32)
            inliers = self._verify_matches_geometry(cur_pts, ref_pts)
            if inliers is not None:
                cand = [c for c, keep in zip(cand, inliers) if keep]
        for (qi, ti) in cand:
            good.append(cv2.DMatch(qi, ti, 0))

        return kp_ref, kp_cur, good, ''

    # ------------------------------------------------------------------
    def _current_roi_boxes(self, roi_boxes: Optional[List]
                           ) -> Optional[List]:
        """当前帧里角点检测实际使用的区域（检测框 + 上下左右各扩展的像素）"""
        if not roi_boxes:
            return None
        out = []
        for box in roi_boxes:
            try:
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
            except (TypeError, ValueError):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            e = float(self.roi_expand_px)
            out.append((x1 - e, y1 - e, x2 + e, y2 + e))
        return out or None

    # ------------------------------------------------------------------
    def match_keypoints(self,
                        reference_frame: np.ndarray,
                        current_frame: np.ndarray,
                        roi_boxes: Optional[List] = None) -> Dict:
        """
        只做特征匹配，不求位姿 —— 用于界面上把"匹配上了哪些点"画出来

        图片模式下用户要直观确认"参考图与待测图是不是真的匹配上了"，
        所以把两边的特征点坐标和匹配关系返回给界面层去渲染。

        :param reference_frame: 参考图（BGR 或灰度）
        :param roi_boxes: 当前帧里的检测框 ``[(x1, y1, x2, y2), ...]``；
            给了之后**只在检测框附近**检测角点，避免把画面上的
            OSD 文字笔画当成角点（见 :meth:`_build_roi_mask`）
        :param current_frame: 待测图（BGR 或灰度）
        :return: ``{ok, reason, num_matches,
                     reference_points: [(x, y), ...],
                     current_points: [(x, y), ...],
                     matched_pairs: [(ref_idx, cur_idx), ...],
                     reference_roi, reference_ship_box, current_roi}``
        """
        out: Dict = {
            'ok': False,
            'reason': '',
            'num_matches': 0,
            'reference_points': [],
            'current_points': [],
            'matched_pairs': [],
            'reference_roi': None,
            'current_roi': None,
        }
        if reference_frame is None or current_frame is None:
            out['reason'] = '缺少参考图或待测图'
            return out
        try:
            gray_ref = self._to_gray(reference_frame)
            gray_cur = self._to_gray(current_frame)
            cur_mask = self._current_detection_mask(
                gray_cur.shape, roi_boxes, gray_cur=gray_cur)
            kp_ref, kp_cur, good, reason = self._match_with_ref_roi(
                gray_ref, gray_cur, cur_mask=cur_mask)
            if reason:
                out['reason'] = reason
                return out
            if len(good) < max(8, self.min_matches // 2):
                out['reason'] = '匹配点不足'
                out['num_matches'] = len(good)
                return out

            ref_pts = [(float(kp_ref[m.queryIdx].pt[0]),
                        float(kp_ref[m.queryIdx].pt[1])) for m in good]
            cur_pts = [(float(kp_cur[m.trainIdx].pt[0]),
                        float(kp_cur[m.trainIdx].pt[1])) for m in good]
            self.last_match_points = {
                'reference': ref_pts,
                'current': cur_pts,
                'num_matches': len(good),
            }
            out.update({
                'ok': True,
                'reason': 'ok',
                'num_matches': len(good),
                'reference_points': ref_pts,
                'current_points': cur_pts,
                'matched_pairs': [(m.queryIdx, m.trainIdx) for m in good],
                # 参考图侧最终限定的"船体区域"（角点就是在这个范围里找的）
                'reference_roi': (tuple(self._reference_roi)
                                  if self._reference_roi else None),
                # 参考图里船的检测框（角点检测范围的来源）
                'reference_ship_box': (tuple(self._reference_ship_box)
                                       if self._reference_ship_box else None),
                'current_roi': self._current_roi_boxes(roi_boxes),
            })
        except Exception as exc:
            out['reason'] = f'异常: {exc}'
        return out

    # ------------------------------------------------------------------
    def compute_relative_pose(self,
                              reference_frame: np.ndarray,
                              current_frame: np.ndarray,
                              camera_matrix: Optional[np.ndarray] = None,
                              roi_boxes: Optional[List] = None
                              ) -> Dict:
        """
        计算参考图与当前图之间的相对位姿（专利 F2 主流程）

        步骤：
        1. 两图各自做 ORB 检测与描述
        2. 暴力汉明距离匹配（crossCheck）
        3. KNN 比率测试（Lowe ratio test）过滤
        4. 八点法求本质矩阵 E（RANSAC）
        5. recoverPose 求出旋转 R 与平移 t
        6. R 经 SVD 分解为欧拉角（俯仰/横滚/偏航）
        7. 由 R、t 构造单应矩阵 H = K·(R − t·nᵀ)·K⁻¹ 做透视校正

        :param reference_frame: 参考图（远景）
        :param current_frame: 当前图（近景，待校正）
        :param camera_matrix: 相机内参 K（None 表示使用单位焦距）
        :param roi_boxes: 当前帧里的检测框 ``[(x1, y1, x2, y2), ...]``；
            给了之后**只在检测框附近**检测角点，与
            :meth:`match_keypoints`（可视化路径）保持一致 ——
            否则界面画出来的匹配点与实际用于改正的点不是同一批，
            "看见匹配上了"却得到另一个位姿。
        :return: 含 success / num_matches / R / t / pitch_deg / roll_deg /
                 yaw_deg / H / inlier_ratio / reason 的字典
        """
        result: Dict = {
            'success': False,
            'num_matches': 0,
            'num_inliers': 0,
            'R': None,
            't': None,
            'pitch_deg': 0.0,
            'roll_deg': 0.0,
            'yaw_deg': 0.0,
            'H': None,
            'inlier_ratio': 0.0,
            'reason': '',
        }

        try:
            if reference_frame is None or current_frame is None:
                result['reason'] = '缺少参考帧或当前帧'
                return result

            gray_ref = self._to_gray(reference_frame)
            gray_cur = self._to_gray(current_frame)

            # ---- 步骤2~3：ORB 特征 + 匹配（与可视化共用同一实现）----
            # 掩码与可视化路径保持一致：只在检测框附近找角点，
            # 避免 OSD 文字笔画被当成特征点。
            #
            # 参考图一侧同样限定在船体区域里（见 :meth:`_match_with_ref_roi`），
            # 参考图上的 OSD 文字也不会被当成角点。
            cur_mask = self._current_detection_mask(
                gray_cur.shape, roi_boxes, gray_cur=gray_cur)
            kp_ref, kp_cur, good, reason = self._match_with_ref_roi(
                gray_ref, gray_cur, cur_mask=cur_mask)
            if reason:
                result['reason'] = reason
                return result

            if len(good) < max(8, self.min_matches // 2):
                result['num_matches'] = len(good)
                result['reason'] = 'KNN 比率测试后匹配点不足'
                return result

            result['num_matches'] = len(good)

            ref_pts = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            cur_pts = np.float32([kp_cur[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            # 记下这一批点：绘图层要拿它们把角点画到当前帧上
            # （视频链路以前只在参考图画中画上标点，主画面上没有）。
            self.last_match_points = {
                'reference': [(float(p[0][0]), float(p[0][1])) for p in ref_pts],
                'current': [(float(p[0][0]), float(p[0][1])) for p in cur_pts],
                'num_matches': len(good),
            }

            # ---- 步骤4：八点法求本质矩阵 ----
            K = camera_matrix
            if K is None:
                h, w = gray_ref.shape[:2]
                focal = max(w, h)
                K = np.array([[focal, 0, w / 2.0],
                              [0, focal, h / 2.0],
                              [0, 0, 1]], dtype=np.float64)

            E, mask = cv2.findEssentialMat(
                ref_pts, cur_pts, K,
                method=cv2.USAC_MAGSAC if hasattr(cv2, 'USAC_MAGSAC') else cv2.RANSAC,
                prob=0.999, threshold=self.ransac_threshold)

            if E is None or E.size < 3:
                result['reason'] = '本质矩阵求解失败'
                return result

            # ---- 步骤5：分解 E 得到 R、t ----
            try:
                n_good, R, t, _pose_mask = cv2.recoverPose(E, ref_pts, cur_pts, K, mask=mask)
            except Exception:
                try:
                    n_good, R, t, _pose_mask = cv2.recoverPose(E, ref_pts, cur_pts, K)
                except Exception:
                    result['reason'] = 'recoverPose 失败'
                    return result

            if R is None:
                result['reason'] = '旋转矩阵为空'
                return result

            result['R'] = R
            result['t'] = t
            result['num_inliers'] = int(n_good)
            result['inlier_ratio'] = float(n_good) / float(max(len(good), 1))

            # ---- 步骤6：SVD 分解求欧拉角 ----
            pitch, roll, yaw = self._rotation_to_euler(R)
            result['pitch_deg'] = pitch
            result['roll_deg'] = roll
            result['yaw_deg'] = yaw

            # ---- 步骤7：透视校正单应矩阵 ----
            H = self._build_homography(K, R, t)
            result['H'] = H

            result['success'] = True
            result['reason'] = 'ok'
            return result

        except Exception as exc:
            result['reason'] = f'异常: {exc}'
            return result

    # ------------------------------------------------------------------
    @staticmethod
    def _rotation_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
        """
        旋转矩阵 → 欧拉角（度）

        采用 R = Rz(yaw)·Ry(pitch)·Rx(roll) 的分解约定，
        用 SVD 把 R 正交化后再提取三个角。
        """
        try:
            R = np.asarray(R, dtype=np.float64)
            # SVD 正交化，抵消数值误差
            U, _, Vt = np.linalg.svd(R)
            R_orth = U @ Vt
            if np.linalg.det(R_orth) < 0:
                U[:, -1] *= -1
                R_orth = U @ Vt

            sy = math.sqrt(R_orth[0, 0] ** 2 + R_orth[1, 0] ** 2)

            if sy > 1e-6:
                pitch = math.degrees(math.atan2(R_orth[2, 1], R_orth[2, 2]))
                roll = math.degrees(math.atan2(-R_orth[2, 0], sy))
                yaw = math.degrees(math.atan2(R_orth[1, 0], R_orth[0, 0]))
            else:
                # 万向锁退化
                pitch = math.degrees(math.atan2(-R_orth[1, 2], R_orth[1, 1]))
                roll = 0.0
                yaw = math.degrees(math.atan2(-R_orth[0, 1], R_orth[0, 0]))

            # 数值保护：姿态角限定在合理范围
            pitch = max(-45.0, min(45.0, pitch))
            roll = max(-45.0, min(45.0, roll))
            yaw = ((yaw + 180.0) % 360.0) - 180.0
            return pitch, roll, yaw
        except Exception:
            return 0.0, 0.0, 0.0

    # ------------------------------------------------------------------
    @staticmethod
    def _build_homography(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> Optional[np.ndarray]:
        """
        由本质矩阵分解出的 R、t 构造单应矩阵

        标准公式（Hartley & Zisserman, 3.3.2）：

            H = K · (R − t·nᵀ) · K⁻¹

        其中 n 是像平面法向，单目退化情形取 n = t 的单位方向。

        说明：原实现写成 ``K · R · t · K⁻¹``，但 R·t 是 3×1 **向量**，
        与 3×3 的 K 相乘维度不匹配，运算必然抛异常 → 单应矩阵恒为 None，
        "透视校正"实际上一直在走 RANSAC 兜底路径。

        :return: 3x3 单应矩阵，失败返回 None
        """
        try:
            K = np.asarray(K, dtype=np.float64)
            R = np.asarray(R, dtype=np.float64)
            t = np.asarray(t, dtype=np.float64).reshape(3, 1)

            # 法向 n：单目场景下取 t 的方向（退化情形）
            norm_t = float(np.linalg.norm(t))
            if norm_t < 1e-12:
                return None
            n = t / norm_t

            # R − t·nᵀ
            M = R - t @ n.reshape(1, 3)

            H = K @ M @ np.linalg.inv(K)
            if not np.all(np.isfinite(H)):
                return None
            return H
        except Exception:
            return None

    # ==================================================================
    # 姿态估计入口
    # ==================================================================
    # ==================================================================
    # 透视校正
    # ==================================================================
    def correct_perspective(self,
                            image: np.ndarray,
                            reference_frame: np.ndarray,
                            camera_matrix: Optional[np.ndarray] = None
                            ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        把待校正图（近景）透视变换到参考图（远景）的视角

        优先用本质矩阵分解得到的 R、t 构造 H = K·(R − t·nᵀ)·K⁻¹；
        若该路径失败，退回 RANSAC 单应矩阵估计。

        :param image: 待校正图
        :param reference_frame: 参考图
        :param camera_matrix: 相机内参
        :return: (校正后的图像, 单应矩阵)；失败返回 (None, None)
        """
        if image is None or reference_frame is None:
            return None, None

        try:
            K = camera_matrix
            if K is None:
                h, w = reference_frame.shape[:2]
                focal = max(w, h)
                K = np.array([[focal, 0, w / 2.0],
                              [0, focal, h / 2.0],
                              [0, 0, 1]], dtype=np.float64)

            pose = self.compute_relative_pose(reference_frame, image, K)
            H = pose.get('H')

            if H is None:
                # 兜底：直接用 RANSAC 求单应矩阵
                H = self._homography_by_ransac(reference_frame, image)

            if H is None:
                return None, None

            h, w = image.shape[:2]
            warped = cv2.warpPerspective(image, H, (w, h))
            return warped, H

        except Exception:
            return None, None

    def _homography_by_ransac(self, reference_frame: np.ndarray,
                              current_frame: np.ndarray) -> Optional[np.ndarray]:
        """用 ORB 匹配 + RANSAC 直接求单应矩阵（本质矩阵路径失败时的兜底）"""
        try:
            gray_ref = self._to_gray(reference_frame)
            gray_cur = self._to_gray(current_frame)
            orb = self._get_orb()
            kp_ref, desc_ref = orb.detectAndCompute(gray_ref, None)
            kp_cur, desc_cur = orb.detectAndCompute(gray_cur, None)
            if desc_ref is None or desc_cur is None:
                return None

            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            good = bf.match(desc_ref, desc_cur)
            if len(good) < 8:
                return None

            ref_pts = np.float32([kp_ref[m.queryIdx].pt for m in good])
            cur_pts = np.float32([kp_cur[m.trainIdx].pt for m in good])

            H, mask = cv2.findHomography(ref_pts, cur_pts, cv2.RANSAC, 3.0)
            if H is None:
                return None
            return H
        except Exception:
            return None

    # ==================================================================
    # 启发式与旋转矩阵构造
    # ==================================================================
    def _estimate_attitude_from_bbox(self, bbox_width: float, bbox_height: float,
                                      ship_height: float) -> Tuple[float, float, float]:
        """
        基于检测框的启发式姿态估计

        没有参考帧时使用。船舶变宽变矮说明视角变大（靠近或俯仰），
        变窄变高说明远离或倾斜。

        :return: (pitch_deg, roll_deg, yaw_deg)
        """
        if bbox_width <= 0 or bbox_height <= 0:
            return 0.0, 0.0, 0.0

        aspect_ratio = bbox_width / bbox_height
        expected_aspect = self._expected_aspect if self._expected_aspect > 0 else 2.0

        if aspect_ratio > expected_aspect:
            roll_deg = math.degrees(math.atan2(aspect_ratio - expected_aspect, expected_aspect))
            roll_deg = min(max(roll_deg, -15), 15)
        else:
            roll_deg = 0.0

        # 参考框高未标定（<=0）时退化为"与当前框高相同"，即高宽比无变化 → 纵倾为 0
        reference_height = self._reference_bbox_height if self._reference_bbox_height > 0 else bbox_height
        if reference_height > 0:
            height_ratio = bbox_height / reference_height
            if height_ratio > 1:
                pitch_deg = math.degrees(math.atan2(height_ratio - 1, 1))
                pitch_deg = min(max(pitch_deg, -10), 10)
            else:
                pitch_deg = 0.0
        else:
            pitch_deg = 0.0

        return pitch_deg, roll_deg, 0.0

    def _create_rotation_matrix(self, pitch_deg: float, roll_deg: float,
                                yaw_deg: float) -> np.ndarray:
        """
        由欧拉角构造旋转矩阵

        R = R_z(yaw) · R_y(pitch) · R_x(roll)
        """
        pitch_rad = math.radians(pitch_deg)
        roll_rad = math.radians(roll_deg)
        yaw_rad = math.radians(yaw_deg)

        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(roll_rad), -math.sin(roll_rad)],
            [0, math.sin(roll_rad), math.cos(roll_rad)]
        ])
        Ry = np.array([
            [math.cos(pitch_rad), 0, math.sin(pitch_rad)],
            [0, 1, 0],
            [-math.sin(pitch_rad), 0, math.cos(pitch_rad)]
        ])
        Rz = np.array([
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0],
            [math.sin(yaw_rad), math.cos(yaw_rad), 0],
            [0, 0, 1]
        ])
        return Rz @ Ry @ Rx

    # ==================================================================
    # 高度改正
    # ==================================================================
    @staticmethod
    def _cos_theta_of(rotation) -> Tuple[float, float]:
        """
        由旋转矩阵求"船竖轴与像面竖直方向的夹角" θ

        旋转方向约定
        ------------
        ``cv2.recoverPose`` 的语义是 ``X_cur = R · X_ref + t``，
        即 **R 把参考帧坐标变换到当前帧坐标（ref → cur）**。
        船的竖轴在参考帧中取世界竖直方向 a_ref = [0, 1, 0]，
        同一物理方向在当前帧中的坐标为

            a_cur = R · a_ref

        像面竖直方向就是当前帧的 y 轴 e_y = [0, 1, 0]，故

            cos θ = |a_cur · e_y| = |a_cur[1]|

        （R 为正交阵，a_cur 已是单位向量）。
        注意：对 a_ref = e_y 这种基向量，R 与 Rᵀ 的第 [1][1] 元相同，
        因此历史实现里的 ``rot.T @ axis_ref`` 与本实现数值完全一致，
        这里统一按 recoverPose 语义写成 ``rot @ axis_ref``。

        :param rotation: 3×3 旋转矩阵（参考帧 → 当前帧），None 表示无姿态变化
        :return: (cosθ, θ 的度数)
        """
        cos_theta = 1.0
        theta_deg = 0.0
        if rotation is not None:
            rot = np.asarray(rotation, dtype=np.float64)
            try:
                axis_ref = np.array([0.0, 1.0, 0.0])
                axis_cur = rot @ axis_ref
                norm = float(np.linalg.norm(axis_cur))
                if norm > 1e-9:
                    cos_theta = float(abs(axis_cur[1]) / norm)
                    cos_theta = max(min(cos_theta, 1.0), 0.05)
                    theta_deg = math.degrees(math.acos(cos_theta))
            except Exception:
                cos_theta = 1.0
                theta_deg = 0.0
        return cos_theta, theta_deg

    @staticmethod
    def apply_attitude_correction(ship_height: float,
                                  rotation: Optional[np.ndarray],
                                  theta_deg: Optional[float] = None
                                  ) -> Tuple[float, float, float]:
        """
        姿态改正的核心几何：H_true = H_meas / cos(θ)

        θ 是船的竖轴与像面竖直方向的夹角。
        参考系里船的竖轴为世界竖直方向 a_ref = [0, 1, 0]；
        ``cv2.recoverPose`` 给出的是 **ref → cur** 的旋转 R
        （X_cur = R·X_ref + t），因此同一物理竖轴在当前帧中的方向是

            a_cur = R · a_ref        （不是 Rᵀ · a_ref）

        像面竖直方向为当前帧的 y 轴 e_y = [0, 1, 0]，故

            cos θ = |a_cur · e_y| = |a_cur[1]|

        测得高度是真实高度在像面竖直方向上的投影，故需除回 cos θ：

            H_true = H_meas / cos θ

        当 R = I（无姿态变化）时 cos θ = 1，改正量为 0 —— 恒等，不引入偏差。

        单独抽成静态方法，便于单元测试直接验证几何正确性。

        :param ship_height: 测得高度（米）
        :param rotation: 旋转矩阵（参考帧 → 当前帧）；None 表示无姿态信息 → 不改正
        :param theta_deg: 直接给定倾角（度）。第二十六轮新增：
            时序平滑后的 θ 直接从这里进入，避免逐帧抖动被 1/cosθ 放大。
            给定时以它为准（旋转矩阵仍用于分析信息）。
        :return: (改正后高度, cosθ, θ 的度数)
        """
        cos_theta = 1.0
        theta_out = 0.0
        if theta_deg is not None:
            try:
                cos_theta = math.cos(math.radians(float(theta_deg)))
                cos_theta = max(min(cos_theta, 1.0), 0.05)   # 防止除零放大
                theta_out = float(theta_deg)
            except Exception:
                cos_theta = 1.0
                theta_out = 0.0
        elif rotation is not None:
            rot = np.asarray(rotation, dtype=np.float64)
            try:
                axis_ref = np.array([0.0, 1.0, 0.0])
                axis_cur = rot @ axis_ref
                norm = float(np.linalg.norm(axis_cur))
                if norm > 1e-9:
                    cos_theta = float(abs(axis_cur[1]) / norm)
                    cos_theta = max(min(cos_theta, 1.0), 0.05)   # 防止除零放大
                    theta_out = math.degrees(math.acos(cos_theta))
            except Exception:
                cos_theta = 1.0
        return float(ship_height) / cos_theta, cos_theta, theta_out

    # ------------------------------------------------------------------
    def _resolve_theta(self, track_key, theta_deg: float,
                       pose_trusted: bool) -> Tuple[float, str]:
        """
        时序平滑后的倾角（第二十六轮新增）

        为什么必须平滑：1/cosθ 对 θ 的**微小**抖动是放大的 ——
        θ 抖动 0.5°，改正量就跟着抖动 1% 量级，
        叠加在本来就毛刺的测高上，时序曲线上全是"高频震荡"（A 组症状）。

        做法：每条航迹维护最近若干帧的 θ 历史，取**中位数**（抗单帧离群）；
        位姿不可信时**沿用上一次采信的 θ**，
        而不是"这一帧不改正" —— 后者会让"改正帧 / 不改正帧"交替出现，
        高度曲线在两种口径之间来回跳，比抖动本身更糟。

        :param track_key: 航迹号（None 表示不区分目标）
        :param theta_deg: 本帧估出的倾角（度）
        :param pose_trusted: 本帧位姿是否通过可信度闸门
        :return: (用于改正的 θ, 来源说明)
        """
        key = '__global__' if track_key is None else int(track_key)
        hist = self._theta_histories.get(key)
        if hist is None:
            hist = deque(maxlen=self.theta_history_size)
            self._theta_histories[key] = hist

        if pose_trusted:
            hist.append(float(theta_deg))
            source = 'smoothed'
        elif hist:
            # 位姿不可信 → 沿用历史中位数（保持连续）
            self._theta_held_count += 1
            return float(statistics.median(list(hist))), 'held'

        if not self.theta_smoothing_enabled or len(hist) < 2:
            return float(theta_deg), 'raw'
        return float(statistics.median(list(hist))), 'smoothed'

    def _check_pose_credibility(self, pose_result: Dict,
                                rotation: Optional[np.ndarray]) -> Tuple[bool, str]:
        """
        判断相对位姿估计是否可信

        为什么必须有这道闸门：
        海面视频里 ORB 匹配到的往往只是海浪/反光的伪特征，
        八点法在这种退化场景下**总能**解出一个 R，
        但这个 R 是纯噪声 —— 实测同一段视频里，
        改正量在 0 m 与 500 m 之间乱跳（高度被放大 16 倍）。
        因此只有同时满足下面三条才允许改正：

        1. 匹配点数量足够；
        2. RANSAC 内点数足够（绝对数量，min_inliers）且内点率足够高
           （内点率说明存在真实的刚体对应关系）；
        3. 估计出的倾角在物理上说得通
           （观测平台姿态变化只有几度，超过 max_attitude_deg 必定是噪声）。

        :param pose_result: compute_relative_pose 的结果
        :param rotation: 旋转矩阵
        :return: (是否可信, 原因)
        """
        if rotation is None:
            return False, '无旋转矩阵'
        diag = pose_result or {}
        if not diag:
            # 没有诊断信息就不采信（宁可放弃改正，也不凭噪声改正高度）
            return False, '缺少位姿诊断信息'
        num_matches = int(diag.get('num_matches', 0) or 0)
        inlier_ratio = float(diag.get('inlier_ratio', 0.0) or 0.0)
        if num_matches < self.min_matches:
            return False, f'匹配点过少({num_matches}<{self.min_matches})'
        # 内点绝对数量：诊断信息里没有该字段时跳过（不凭空判定）
        num_inliers = diag.get('num_inliers')
        if num_inliers is not None and int(num_inliers) < self.min_inliers:
            return False, f'内点数过少({int(num_inliers)}<{self.min_inliers})'
        if inlier_ratio < self.min_inlier_ratio:
            return False, f'内点率过低({inlier_ratio:.2f}<{self.min_inlier_ratio:.2f})'
        _, theta_deg = self._cos_theta_of(rotation)
        if theta_deg > self.max_attitude_deg:
            return False, f'估计倾角过大({theta_deg:.1f}°>{self.max_attitude_deg}°)，判为噪声'
        return True, 'ok'

    def correct_ship_attitude(self,
                               ship_height: float,
                               bbox: Tuple[int, int, int, int],
                               params: Dict) -> Tuple[float, Dict]:
        """
        改正观测姿态（相机/云台姿态变化）对测高的影响

        几何依据
        --------
        针孔模型下，测得的是船在**像面竖直方向**上的投影长度：

            h_px = d · Δv / f        （平行投影近似）

        设参考帧里船的竖轴为世界竖直方向 a_ref = [0, 1, 0]；
        ``cv2.recoverPose`` 给出的是 ref → cur 的旋转 R（X_cur = R·X_ref + t），
        则当前帧里船的竖轴方向为 a_cur = R · a_ref，
        它与像面竖直方向（当前帧 y 轴）的夹角记为 θ，有

            cos θ = a_cur[1]

        测得的是真实高度在像面竖直方向上的投影，因此

            H_true = h_meas / cos θ

        当 R = I（无姿态变化）时 cos θ = 1，改正量为 0 —— 恒等，不引入偏差。

        没有参考帧 / 匹配失败时**不做改正**（返回原值），
        并在分析里写明"姿态改正未生效"的原因，
        而不是套用一个来源不明的经验系数去硬改高度。

        :param ship_height: 原始高度（米）
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param params: 相机参数（current_frame / reference_frame / K 等）；
            可带 ``roi_boxes``（当前帧的检测框列表），用于把角点检测限制在
            检测框附近；缺省时用本船的检测框。
        :return: (改正后高度, 姿态分析信息)
        """
        x1, y1, x2, y2 = bbox
        bbox_width = x2 - x1
        bbox_height = y2 - y1

        current_frame = params.get('current_frame')
        reference_frame = params.get('reference_frame')
        K = params.get('K')

        if current_frame is not None:
            self.last_current_frame = current_frame

        pose_result: Dict = {}
        pitch_deg = roll_deg = yaw_deg = 0.0
        used_pose = False
        rotation: Optional[np.ndarray] = None

        # 参考帧：优先用调用方给的，否则用本类缓存的参考图
        # （视频模式由 add_candidate_frame 缓存首个远景帧；
        #   图片模式由 set_reference_image 由用户指定）
        if reference_frame is None:
            reference_frame = self.reference_frame

        # 有参考帧与当前帧时，走专利的相对位姿估计
        # （ORB → 匹配 → 本质矩阵 → recoverPose → 欧拉角 → H = K(R − t·nᵀ)K⁻¹）
        if current_frame is not None and reference_frame is not None:
            # 角点检测范围限定在检测框附近（与特征匹配可视化同一实现）：
            # 调用方给了整帧的检测框就用它，否则退回本船的检测框。
            pose_rois = params.get('roi_boxes') or [tuple(int(v) for v in bbox)]
            pose_result = self.compute_relative_pose(
                reference_frame, current_frame, K, roi_boxes=pose_rois)
            if pose_result.get('success'):
                pitch_deg = float(pose_result.get('pitch_deg', 0.0))
                roll_deg = float(pose_result.get('roll_deg', 0.0))
                yaw_deg = float(pose_result.get('yaw_deg', 0.0))
                used_pose = True
                rotation = pose_result.get('R')
                if rotation is not None:
                    self.estimated_rotation = np.asarray(rotation, dtype=np.float64)

        # ---- 位姿可信度闸门 ----
        # 不可信的位姿（海面伪特征导致）必须**放弃改正**，
        # 否则高度会被放大十几倍（实测同一段视频里高度在 33 m 与 531 m 之间乱跳）。
        pose_trusted = False
        pose_gate_reason = ''
        if used_pose:
            pose_trusted, pose_gate_reason = self._check_pose_credibility(
                pose_result, rotation)
            if not pose_trusted:
                print(f"[姿态] 位姿不可信（{pose_gate_reason}），本次不做姿态改正")
                used_pose = False
                rotation = None
                pitch_deg = roll_deg = yaw_deg = 0.0

        # 没有参考帧时，只做**估计**（不改高度）
        heuristic = None
        if not used_pose:
            heuristic = self._estimate_attitude_from_bbox(
                bbox_width, bbox_height, ship_height)

        # ── 核心改正：H_true = H_meas / cos(θ) ──
        #
        # 第二十六轮：θ **先做时序平滑**再进 1/cosθ。
        #
        # 1/cosθ 对 θ 的微小抖动是**放大**的：θ 抖 0.5°，改正量就跟着抖 1%，
        #    叠加在本来就毛刺的测高上 → 时序曲线高频震荡（A 组症状）。
        # 2) 位姿不可信时**沿用上一次采信的 θ**，
        #    而不是"这一帧干脆不改正" ——
        #    后者会让"改正帧 / 不改正帧"交替出现，
        #    高度在两种口径之间来回跳，比抖动本身更糟。
        theta_raw = 0.0
        if rotation is not None:
            _, theta_raw = self._cos_theta_of(rotation)
        track_key = params.get('track_id')
        theta_used, theta_source = self._resolve_theta(
            track_key, theta_raw, bool(pose_trusted))
        corrected_height, cos_theta, theta_deg = self.apply_attitude_correction(
            ship_height, rotation, theta_deg=theta_used)
        total_attitude_correction = corrected_height - ship_height

        # 记录本次位姿的采信状态与所用倾角（供不确定度估计使用）：
        # 位姿不可信时 θ 记为 0，不确定度估计会改用"最大可信倾角"作上界。
        self.last_pose_trusted = bool(pose_trusted)
        self.last_theta_deg = float(theta_deg)

        R_total = self._create_rotation_matrix(pitch_deg, roll_deg, yaw_deg)

        # 参考帧状态：远景帧尚未出现时，姿态改正处于"等待"状态
        ref_status = self.reference_status()
        deferred = not used_pose and ref_status.get('status') in ('waiting_far',
                                                                  'no_candidate')
        # 有没有参考图 —— 没有参考图时姿态改正**不进行**，
        # 改正量恒为 0，界面据此显示"未进行"符号
        reference_present = bool(ref_status.get('has_reference'))
        no_reference = (not reference_present) and (not used_pose)

        # 姿态改正的说明文字（第二十六轮：新增"沿用上次可信倾角"一档）
        if used_pose and cos_theta < 0.999999:
            _attitude_note = '姿态改正已生效（1/cosθ，θ 已时序平滑）'
        elif theta_source == 'held' and cos_theta < 0.999999:
            _attitude_note = '姿态改正沿用上次可信倾角（本次位姿不可信）'
        elif pose_gate_reason:
            _attitude_note = f'姿态改正未生效：{pose_gate_reason}'
        elif no_reference:
            _attitude_note = '无参考图片，不进行姿态改正'
        else:
            _attitude_note = (ref_status.get('message')
                              or '姿态改正未生效：缺少参考帧或无姿态变化')

        attitude_analysis = {
            # 改正量（米，正值表示原测值偏小、改正后变大）
            'pitch_correction': 0.0,
            'roll_correction': 0.0,
            'yaw_correction': 0.0,
            'total_correction': total_attitude_correction,
            'cos_theta': cos_theta,
            'tilt_angle_deg': theta_deg,
            # 本帧**原始**估出的倾角与平滑来源（第二十六轮）
            'tilt_angle_deg_raw': float(theta_raw),
            'tilt_angle_source': theta_source,
            'perspective_factor': 1.0 / cos_theta if cos_theta else 1.0,
            'estimated_pitch': pitch_deg,
            'estimated_roll': roll_deg,
            'estimated_yaw': yaw_deg,
            'rotation_matrix': (R_total.tolist() if rotation is None
                                else np.asarray(rotation).tolist()),
            # ---- 位姿估计细节 ----
            'pose_method': 'essential_matrix' if used_pose else 'none',
            'pose_success': bool(pose_result.get('success', False)),
            'num_matches': int(pose_result.get('num_matches', 0)),
            'inlier_ratio': float(pose_result.get('inlier_ratio', 0.0)),
            'pose_reason': pose_result.get('reason', ''),
            'pose_trusted': bool(pose_trusted),
            'pose_gate_reason': pose_gate_reason,
            'reference_distance': self.reference_distance,
            'homography': (pose_result['H'].tolist()
                           if pose_result.get('H') is not None else None),
            # 没有参考帧时的启发式估计（仅供显示，不参与高度计算）
            'heuristic_pitch': heuristic[0] if heuristic else 0.0,
            'heuristic_roll': heuristic[1] if heuristic else 0.0,
            'applied': bool((used_pose or theta_source == 'held')
                            and cos_theta < 0.999999),
            # 参考帧状态（等待远景 / 改正进行中）
            'reference_status': ref_status,
            'reference_is_far': bool(ref_status.get('far_available')),
            'reference_present': reference_present,
            # 没有参考图 → 姿态改正不进行（改正量恒为 0）
            'no_reference': bool(no_reference),
            'deferred': bool(deferred),
            'note': _attitude_note,
        }

        return max(0.1, corrected_height), attitude_analysis
