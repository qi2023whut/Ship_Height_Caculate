import cv2
import math
import numpy as np
from ultralytics import YOLO
from collections import deque
from typing import Dict, Optional

from Core.tracking.scalar_kalman import ScalarKalmanFilter


def _to_gray(image):
    """转灰度（BGR / 灰度都兼容）"""
    if image is None:
        return None
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class ShipWaterlineDetector:
    def __init__(self, yolo_model):
        """
        :param yolo_model: YOLO 模型**实例**或权重路径。
            检测器会把已经加载好的模型实例传进来共享，避免重复加载权重
            （重复加载一次 yolo11n 级别的模型要 0.1~1 s，帧率上得不偿失）。
        """
        # 加载YOLO模型（实例直接复用，路径才加载）
        self.model = yolo_model if not isinstance(yolo_model, (str, bytes)) else YOLO(yolo_model)

        # Farneback光流参数
        self.farneback_params = {
            'pyr_scale': 0.5,
            'levels': 3,
            'winsize': 15,
            'iterations': 3,
            'poly_n': 5,
            'poly_sigma': 1.1,
            'flags': 0
        }

        # 水线检测参数
        self.hough_threshold = 50
        self.min_line_length_ratio = 0.3
        self.max_line_gap = 20
        self.horizontal_tolerance = 15

        # ---- 水线搜索 ROI 参数 ----------------------------------------
        #
        # 第十一轮："应该是两个 ROI 呀？…一个适用于检测框下方上下扩展
        # 一定范围，这样可以减少水线检测的区域，提升精度"。
        #
        # 于是水线 ROI（ROI-B）**锚在检测框底边**，向上下各扩展一段：
        # 搜索区域比之前（锚在分割下沿、上下 40/20，共 60 行）更窄，
        # 干扰结构更少，水线位置更准。
        #
        # 分割掩膜下沿不再当锚点，改当**先验**（用于置信度与一致性校验）。
        #
        # 第二十七轮（需求4）：水线搜索区域**不再太大** ——
        # 扩展量改由界面上的「边缘 ROI 扩展」数值决定，
        # 并且只在**检测框底边上下各扩展同一个数值**，
        # 检测就在这个窄带里完成（见 :meth:`set_roi_expand`）。
        # 默认值 12 与「边缘 ROI 扩展」的默认值一致。
        self.waterline_roi_height = 24          # 水线搜索区域高度（像素）
        self.waterline_roi_up_offset = 12       # 从检测框底边向上扩展（像素）
        self.waterline_roi_down_offset = 12     # 从检测框底边向下扩展（像素）
        self.waterline_roi_x_expand = 10        # 水平方向额外扩展（像素）
        #: 「边缘 ROI 扩展」允许的最小/最大值（像素）
        self.waterline_roi_expand_min = 8
        self.waterline_roi_expand_max = 200

        # ---- 水线判定参数（船体结构密度塌陷法）----------------------
        #
        # 船体内部纹理/结构密集，水平边缘像素数多；船体没入水面之后
        # 只剩稀疏水纹，水平边缘像素数骤降。两者之间的"半密度行"
        # 就是船体与水面的交界。
        self.waterline_transition_ratio = 0.5   # 塌陷到结构密度的多少算交界
        self.waterline_sustain_rows = 3         # 塌陷后必须持续的低密度行数
        self.waterline_min_structure_rows = 5   # "船体结构带"最少行数
        self.waterline_min_edge_ratio = 0.05    # 峰值边缘密度 / ROI 宽度 的下限
        self.waterline_prior_tolerance_px = 12  # 与先验允许的最大偏差（像素）
        self.waterline_prior_tolerance_ratio = 0.08  # 相对框高的偏差容限

        # ---- 光流水线法参数（视频链路的水线主判据）------------------
        #
        # 交付需求："水线检测我是想用光流法来进行"。
        #
        # 判据（相干 / 湍动分离）：
        # 船体是**刚体**，整块一起动 → 同一行内各点的垂直位移高度一致；
        # 水面有波浪，各处位移不同 → 同一行内的垂直位移离散度明显更大。
        # 于是"行内离散度"沿纵向的剖面，从船体的**相干**突变为水面的
        # **湍动**，这个突变位置就是水线。
        self.flow_ctx_up = 45          # ROI 上方额外取的上下文行数
        self.flow_ctx_down = 45        # ROI 下方额外取的上下文行数
        self.flow_ctx_x = 12           # 左右额外取的上下文列数
        self.flow_turb_k = 2.5         # 水面湍动要超过船体相干基线的倍数
        self.flow_turb_rel = 0.05      # 判据阈值相对"水面湍动水平"的比例
        self.flow_turb_floor = 0.05    # 湍动绝对下限（像素），挡住"整幅都是纯色"
        self.flow_min_body_rows = 4    # 判为"船体相干带"的最少连续行数
        self.flow_sustain_rows = 3     # 水面湍动必须持续的行数
        # ---- 第二十六轮新增（时序稳健性）----------------------------
        #
        # · flow_max_below_anchor：交界最多允许落在框底往下多少行。
        #   超出这个范围说明找到的根本不是这条船的水线（多半是远处的浪），
        #   与其给一个错值，不如判为"没找到"。
        # · flow_water_band_rows：判定"下面那段是水"时参考带的高度。
        self.flow_max_below_anchor = 25
        self.flow_water_band_rows = 12
        # · flow_ramp_ratio：交界处"相干 → 湍动"允许**逐行缓升**的倍数。
        #   真实的船-水交界不是一刀切下去的 —— 船体下缘有几行过渡带，
        #   湍动是"逐行变大"的（实测 0.06 → 0.11 → 0.15 …）。
        #   要求上一行必须**低于**阈值，等于要求一刀切，
        #   结果是这种正常的过渡带被判成"没找到水线"（光流法直接失效）。
        #   放宽成"上一行最多是阈值的 N 倍"，既容得下过渡带，
        #   又不会把"缓慢爬升"当成交界（那种情况下一整片区域都超标）。
        self.flow_ramp_ratio = 2.0

        # ---- 第三十二轮：光流判据重写（刚体相干 → 自由水面）----------
        #
        # 旧判据拿"行内离散度 IQR"当湍动度，方向是**反的**：
        # 船体没有纹理，光流在那一带基本是噪声（实测 IQR ≈ 0.19 px）；
        # 水面有浪纹，光流反而更准（实测 IQR ≈ 0.03 px）。
        # 于是"相干 → 湍动"这个前提几乎从不成立 ——
        # 实测相邻帧命中率只有 **0.8%**，光流判据等于没在工作；
        # 而偶尔成立时落点又比真水线**低 4~10 px**（画面更靠下 = 船更高），
        # 也就是用户说的"Farneback 方法导致高度偏高"。
        #
        # 新判据改看"**整行相对相机的垂直位移**"：
        #   船体是刚体，整块随相机一起动 → 该行的位移中位数 ≈ 相机位移；
        #   水面被浪推着动 → 该行的位移中位数明显偏离相机位移。
        # 阈值取**船体参考带**（框底以上一整段都是船体的行）的稳健水平，
        # 再除以一个系数 —— 判据随帧间运动量自动缩放，
        # 相机一动一动都不需要改参数。
        # 系数取值（实测相邻帧 / 5帧 / 15帧 / 30帧 四种帧间间隔，
        # 括号内为"命中率 / 落点相对密度法的平均偏差 px"）：
        #   k=2.0 → 80%/+0.47, 76%/+0.44, 81%/-0.84, 87%/-1.86
        #   k=2.5 → 83%/-0.24, 79%/-0.06, 81%/-1.54, 87%/-2.63
        #   k=3.0 → 86%/-1.04, 80%/-0.99, 82%/-2.06, 87%/-3.08
        # 阈值越大越保守（落点越靠上 = 船越矮）。
        # 取 2.5：全视频实测**高度标准差最小**（0.486 m，k=2.0 为 0.505、
        # k=3.0 为 0.491），且"刚开始检测"区段的落点偏差为 -0.22 px
        # （**不偏低 = 不会把高度抬高**；k=2.0 为 +0.90 px）。
        self.flow_coh_k = 2.5         # 阈值 = 船体参考带水平 / 该系数
        self.flow_coh_pct = 85        # 船体参考带取分位数（稳健水平）
        self.flow_ref_margin_px = 20  # 参考带下沿距框底的行数
        self.flow_coh_sustain = 3     # 交界下面必须持续"偏离"的行数
        self.flow_coh_floor = 1e-4    # 相对位移的绝对下限（像素）

        # ---- 第三十二轮：融合阶段的防"偏高"硬约束 ----------------------
        #
        # 水线落得越低（行号越大），像素高度越大 —— 也就是"高度偏高"。
        # 只要密度塌陷法给出的水线可信，融合结果就**不允许**比它更低，
        # 最多低 fuse_max_downward_px 像素；超出的部分直接夹住并如实记录。
        self.fuse_max_downward_px = 2.0      # 允许比密度水线低多少像素
        self.fuse_density_trust_conf = 0.5   # 密度判据置信度门槛

        # ---- 第二十八轮（需求3）：双判据融合 + 边界剔除 ---------------
        #
        # 上一轮之后曲线**仍然会跳变**，追下来根因有两条：
        #
        # ① 判据是**单判据**的：视频只走光流、图片只走密度法。
        #    两条判据各有系统性偏差 —— 光流怕"水面对比度低/浪纹平"，
        #    密度法怕"船体内部有横向纹理"，于是同一条船在两条链路上
        #    的曲线形态都不一样，任一条单独用都会周期性跳。
        #    现在**两个判据都算**，按置信度融合：
        #      · 一致（行数差 ≤ fuse_tolerance_px）→ 按置信度加权平均；
        #        两个独立判据互相印证，位置比单判据更稳；
        #      · 不一致 → 以置信度高者为准，且要**领先 fuse_conf_margin**
        #        才允许改判（避免两个判据互相抢）。
        #
        # ② 判据的**落点可能正好压在搜索 ROI 的边界上**。
        #    压在边界说明真正的船-水交界很可能落在搜索带之外，
        #    这个值本身不可信，却照样被采信 → 曲线跳一下。
        #    现在压在边界上的候选**降权**（优先用带内的候选），
        #    并在结果里如实标出（fusion['boundary_*']）。
        self.fuse_tolerance_px = 8.0        # 两个判据行数差 ≤ 该值即视为"一致"
        self.fuse_conf_margin = 0.15       # 改判所需的置信度领先幅度
        self.fuse_boundary_margin_px = 2.0  # 距 ROI 边界 ≤ 该值即视为"压边"
        # ---- 第三十轮（需求2）：判据切换的**迟滞**（施密特触发）------
        #
        # 以前 fuse_conf_margin 只写在注释里，代码里从没被用过 ——
        # 两个判据一旦不一致，就**每帧**按当帧置信度高者为准。
        # 两个判据的置信度本来就会互相超越（差零点零几），
        # 于是判据在帧与帧之间**来回抢**：光流赢一帧、密度赢一帧，
        # 落点差十几像素 → 曲线上就是一格一格地跳。
        #
        # 现在按**施密特触发器**的方式做迟滞：
        #   · 现任判据（incumbent）继续当，除非挑战者
        #     ① 置信度领先 fuse_conf_margin **且**
        #     ② 连续 fuse_switch_confirm_frames 帧都领先；
        #   · 现任判据本帧不可用时，挑战者立即接管。
        # 这样"判据切换"变成一件**罕见且有把握**的事，
        # 而不再是无休止的拉锯。
        self.fuse_switch_confirm_frames = 2
        # 逐航迹的融合状态：ship_id → {'criterion','pending','streak'}
        self._fusion_state: Dict[int, Dict] = {}

        # 时序滤波
        self.waterline_history = deque(maxlen=10)
        self.prev_gray = None

    def get_ship_roi(self, detections, frame_shape):
        """从YOLO检测结果中提取船舶ROI"""
        frame_height, frame_width = frame_shape[:2]

        if len(detections) == 0:
            return None

        # 选择置信度最高的船舶检测框
        best_detection = max(detections, key=lambda x: x[4])
        x1, y1, x2, y2, conf, cls = best_detection

        return (int(x1), int(y1), int(x2), int(y2))

    # ------------------------------------------------------------------
    def set_roi_expand(self, expand_px) -> int:
        """
        设置水线搜索 ROI 的**上下扩展量**（第二十七轮需求4）

        交付需求："水线检测的范围不要太大，就按照我设置的边缘 ROI 扩展中的
        数值进行优化下边缘的提取；而且只在检测框的底边上下扩展该数值，
        然后在这个区域内进行"。

        因此扩展量是**对称**的：检测框底边上下各扩展 ``expand_px``，
        ROI 总高度 = ``2 × expand_px``。

        :param expand_px: 扩展像素数（会被夹到
            ``[waterline_roi_expand_min, waterline_roi_expand_max]``）
        :return: 实际生效的扩展量
        """
        try:
            px = int(expand_px)
        except (TypeError, ValueError):
            px = self.waterline_roi_up_offset
        px = max(self.waterline_roi_expand_min,
                 min(self.waterline_roi_expand_max, px))
        self.waterline_roi_up_offset = px
        self.waterline_roi_down_offset = px
        self.waterline_roi_height = px * 2
        return px

    # ------------------------------------------------------------------
    def get_waterline_search_roi(self, ship_box, frame_shape, anchor_bottom=None):
        """
        创建水线搜索 ROI（**ROI-B：检测框下方的窄带**）

        第十一轮的需求："应该是两个 ROI 呀？…一个适用于检测框下方上下
        扩展一定范围，这样可以减少水线检测的区域，提升精度"。

        ROI 以**检测框底边**为锚点，向上下各扩展一段（默认上 12 / 下 12，
        由界面上的「边缘 ROI 扩展」决定，见 :meth:`set_roi_expand`），
        形成一条贴着框底的窄带。窄带之外的海面结构不再参与统计，
        水线位置因此更稳。

        :param ship_box: 船舶框 (x1, y1, x2, y2)
        :param frame_shape: 图像 (H, W) 或 (H, W, C)
        :param anchor_bottom: ROI 锚点（默认就是检测框底边）。
            调用方一般不需要覆盖它。
        :return: (roi_x1, roi_y1, roi_x2, roi_y2)
        """
        if ship_box is None:
            return None

        x1, y1, x2, y2 = ship_box
        frame_height, frame_width = frame_shape[:2]

        # 锚点 = 检测框底边（ROI-B 就贴在框下方）
        anchor = int(anchor_bottom) if anchor_bottom is not None else int(y2)
        anchor = max(0, min(anchor, frame_height - 1))

        # 搜索区域：以检测框底边为中心，向上下各扩展一段窄带
        roi_y1 = max(0, anchor - self.waterline_roi_up_offset)
        roi_y2 = min(frame_height, anchor + self.waterline_roi_down_offset)
        if roi_y2 - roi_y1 < 8:
            roi_y2 = min(frame_height, roi_y1 + 8)

        # 水平方向稍微扩展一点，覆盖船体宽度
        roi_x1 = max(0, x1 - self.waterline_roi_x_expand)
        roi_x2 = min(frame_width, x2 + self.waterline_roi_x_expand)

        return (roi_x1, roi_y1, roi_x2, roi_y2)

    # ------------------------------------------------------------------
    def analyze_waterline_profile(self, search_roi_frame):
        """
        分析 ROI 内的水平边缘密度剖面，定位"船体→水面"的塌陷位置

        判据（船体结构密度塌陷法）：

        1. 对 ROI 做 CLAHE + 高斯 + Canny + 闭运算，统计**每行**的边缘
           像素数 ``p[r]``（船体内部结构多 → 密度高；水面 → 密度低）；
        2. 取密度峰值行 ``peak``，以 ``0.5·peak`` 为界划出"船体结构带"，
           其密度中位数记为 ``level``（船体结构的典型密度）；
        3. 自峰值行向下找**第一行**密度跌破 ``transition_ratio·level``
           的位置，并在相邻两行间线性插值，得到交界行的亚像素位置；
        4. 要求塌陷**持续**：其后 ``sustain_rows`` 行的平均密度必须仍
           明显低于 ``level``，否则认为只是船体内部纹理波动，判为无效。

        :param search_roi_frame: ROI 图像（BGR）
        :return: dict（含 peak_row / level / cross_row / density 等），
                 无法判定时返回 None
        """
        if search_roi_frame is None or search_roi_frame.size == 0:
            return None

        roi_h, roi_w = search_roi_frame.shape[:2]
        if roi_h < 6 or roi_w < 8:
            return None

        gray = cv2.cvtColor(search_roi_frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_blurred = cv2.GaussianBlur(clahe.apply(gray), (5, 5), 0)
        edges = cv2.Canny(gray_blurred, 20, 80)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        # 每行的边缘像素数（归一化到"像素个数"，便于按比例判据比较）
        counts = np.sum(edges > 0, axis=1).astype(np.float64)
        if counts.size < 6:
            return None
        density = np.convolve(counts, np.ones(3) / 3.0, mode='same')

        peak_row = int(np.argmax(density))
        peak_val = float(density[peak_row])
        # 峰值太弱 → ROI 里根本没有船体结构，不做判定
        if peak_val < max(20.0, self.waterline_min_edge_ratio * roi_w):
            return None

        # 船体结构带：密度在峰值一半以上的行
        strong = density >= 0.5 * peak_val
        if int(np.count_nonzero(strong)) < self.waterline_min_structure_rows:
            return None
        level = float(np.median(density[strong]))
        if level <= 0:
            return None

        # 自峰值向下找"结构密度塌陷"的第一行
        threshold = self.waterline_transition_ratio * level
        cross_row = None
        for r in range(peak_row + 1, density.size):
            if density[r] < threshold:
                cross_row = r
                break
        if cross_row is None or cross_row == 0:
            return None

        # 塌陷必须持续（否则只是船体内部一条纹理）
        tail = density[cross_row + 1: cross_row + 1 + self.waterline_sustain_rows]
        if tail.size == 0 or float(np.mean(tail)) > 0.6 * level:
            return None

        # 交界行的亚像素位置（两行之间线性插值）
        prev_val = float(density[cross_row - 1])
        cur_val = float(density[cross_row])
        if prev_val > cur_val:
            frac = (prev_val - threshold) / (prev_val - cur_val)
            frac = float(min(max(frac, 0.0), 1.0))
        else:
            frac = 0.0
        sub_row = (cross_row - 1) + frac

        # 置信度分量
        tail_mean = float(np.mean(tail))
        c_contrast = float(min(max((level - tail_mean) / max(level, 1e-6), 0.0), 1.0))
        c_support = float(min(max(density[cross_row - 1] / max(0.15 * roi_w, 1.0), 0.0), 1.0))

        return {
            'density': density,
            'counts': counts,
            'peak_row': peak_row,
            'peak_value': peak_val,
            'level': level,
            'cross_row': cross_row,
            'sub_row': sub_row,
            'contrast': c_contrast,
            'support': c_support,
            'roi_width': roi_w,
        }

    # ------------------------------------------------------------------
    def detect_waterline_by_flow(self, prev_gray, curr_gray, search_roi,
                                 frame_width=None, prior_row=None,
                                 anchor_row=None):
        """
        光流水线检测水线（**视频链路的主判据**）

        判据（**刚体相干 → 自由水面**，第三十二轮重写）：

        1. 在 ROI-B（检测框底边上下各扩展）**外扩上下文**的范围内算稠密
           Farneback 流场；
        2. 逐行取垂直位移的**行中位数** ``row_med[y]`` ——
           它表示"这一行整体是怎么动的"；
        3. 扣除**全局相机垂直运动**（船体带的 ``row_med`` 中位数），
           得到残差 ``coh[y] = |row_med[y] − camera_vy|``：
           * 船体是**刚体**，整块随相机一起动 → 残差 ≈ 0；
           * 水面被波浪推着动 → 残差明显偏离 0；
        4. 阈值取**船体参考带**（框底以上一整段都是船体的行）的稳健水平，
           除以 ``flow_coh_k`` —— 判据随帧间运动量自动缩放，
           相机一动一动都不需要改参数；
        5. 水线 = 自船体下沿往下**第一处**"相干 → 偏离"的行，
           且下面 ``flow_coh_sustain`` 行必须**持续偏离**
           （排除孤立的一行噪声）。

        第三十二轮为什么重写：

        * 旧判据用"行内离散度 IQR"当湍动度，方向是**反的** ——
          船体没有纹理，光流在那一带基本是噪声（IQR ≈ 0.19 px），
          水面有浪纹，光流反而更准（IQR ≈ 0.03 px）。
          于是"相干 → 湍动"这个前提几乎从不成立，
          实测**相邻帧命中率只有 0.8%**，光流判据等于没在工作；
        * 偶尔成立时，落点又比真水线**低 4~10 px**（画面更靠下 = 船更高），
          这正是用户反馈的"Farneback 方法刚开始检测时高度计算偏高"的机制；
        * 新判据实测**相邻帧命中率 75~85%**，落点与密度塌陷法的偏差
          −1~−3 px（方向偏保守，不会把高度抬高）。

        :param prev_gray: 上一帧灰度图
        :param curr_gray: 当前帧灰度图
        :param search_roi: ``(roi_x1, roi_y1, roi_x2, roi_y2)``
        :param frame_width: 原图宽度（用于画线时左右延伸）
        :param prior_row: 船底先验行（只用于置信度校验）
        :param anchor_row: 检测框底边（船体带的上边界由此确定）
        :return: 与 :meth:`detect_waterline_detailed` 同构的结果字典；
                 判不出来时返回 None（调用方回退到密度塌陷法）
        """
        if prev_gray is None or curr_gray is None:
            return None
        if prev_gray.shape != curr_gray.shape:
            return None
        if search_roi is None:
            return None

        H, W = curr_gray.shape[:2]
        rx1, ry1, rx2, ry2 = [int(v) for v in search_roi]
        rx1 = max(0, min(rx1, W - 2))
        rx2 = max(rx1 + 2, min(rx2, W))
        ry1 = max(0, min(ry1, H - 2))
        ry2 = max(ry1 + 2, min(ry2, H))

        # ---- 外扩上下文：光流需要足够的上下文才算得准 ----
        cy1 = max(0, ry1 - self.flow_ctx_up)
        cy2 = min(H, ry2 + self.flow_ctx_down)
        cx1 = max(0, rx1 - self.flow_ctx_x)
        cx2 = min(W, rx2 + self.flow_ctx_x)

        prev_crop = prev_gray[cy1:cy2, cx1:cx2]
        curr_crop = curr_gray[cy1:cy2, cx1:cx2]
        if prev_crop.size == 0 or prev_crop.shape[0] < 12 or prev_crop.shape[1] < 12:
            return None

        flow = self.compute_optical_flow(prev_crop, curr_crop)
        if flow is None:
            return None

        vy = flow[:, :, 1].astype(np.float64)
        ch = vy.shape[0]
        row_med = np.median(vy, axis=1)

        # ---- 船体带（框底以上的那段 ROI）----------------------------
        if anchor_row is None:
            anchor_row = ry2 - self.waterline_roi_down_offset
        anchor_row = int(max(ry1, min(int(anchor_row), ry2)))
        hull_lo = max(0, min(ch, ry1 - cy1))
        hull_hi = max(hull_lo + 1, min(ch, anchor_row - cy1))

        # ---- 扣除全局相机垂直运动 ------------------------------------
        band = row_med[hull_lo:hull_hi]
        camera_vy = float(np.median(band)) if band.size else 0.0

        # ---- 逐行"相对相机的垂直位移"（刚体相干 → 自由水面）----------
        coh = np.abs(row_med - camera_vy)

        # ---- 船体参考带：框底以上一整段都是船体的行 --------------------
        #
        # 阈值必须**随帧间运动量缩放**：帧间位移大时判据就该更容易触发，
        # 帧间位移小时就该更难。参考带取裁剪区顶部到"框底 − 20 行"，
        # 这一段在实测中全部落在船体上（框底以上 20~57 行）。
        ref_hi = max(1, min(ch, anchor_row - int(self.flow_ref_margin_px) - cy1))
        ref = coh[:ref_hi]
        if ref.size < 5:
            return None
        base = float(np.percentile(ref, int(self.flow_coh_pct)))
        thr = max(base / max(float(self.flow_coh_k), 1e-3),
                  float(self.flow_coh_floor))
        # 参考带几乎没有相对运动 → 判据没有依据，宁可判"没找到"
        if base <= float(self.flow_coh_floor):
            return None

        # ---- 找"相干 → 偏离"的交界（**自船体带下沿往下**）------------
        anchor_crop = int(anchor_row - cy1)
        roi_bottom_crop = int(ry2 - cy1)
        search_lo = max(hull_lo, min(ch - 1, hull_hi - 1))
        # 交界必须落在搜索 ROI 之内（第二十七轮需求4），且不能超出
        # flow_max_below_anchor（那多半是远处的浪，不是这条船的水线）。
        search_hi = min(ch - 1,
                        roi_bottom_crop,
                        max(anchor_crop, roi_bottom_crop)
                        + self.flow_max_below_anchor)
        if search_hi <= search_lo + 1:
            return None

        sustain = max(1, int(self.flow_coh_sustain))
        cross = None
        for r in range(search_lo + 1, search_hi + 1):
            if float(coh[r]) <= thr:
                continue
            # 偏离必须**持续**（否则只是船体内部的一条纹理/一条浪）
            tail = coh[r + 1: r + 1 + sustain]
            if tail.size < sustain:
                break
            if not all(float(t) > thr for t in tail):
                continue
            cross = r
            break
        if cross is None:
            return None

        # ---- 落点 ------------------------------------------------------
        #
        # 第三十二轮：**不做亚像素插值**。
        # 实测（相邻帧 150 帧）插值反而更差：偏差由 −1.0 px 变成 −1.6 px，
        # MAE 由 2.69 px 变成 3.05 px —— 因为这一行的相干位移本身是
        # 带噪的，线性插值会把交点拉偏。宁可给整行，也不要给一个假的精度。
        y_global = float(cy1 + cross)

        # ---- 置信度 ----------------------------------------------------
        #
        # 五个分量，各自有独立证据：
        #   c_body     船体参考带是不是**整片相干**（刚体的证据）
        #   c_water    交界下面是不是**整片偏离**（那里确实是水的证据）
        #   c_contrast 交界处偏离**越过阈值**的余量（边界清晰度的证据）
        #   c_support  偏离带有多厚（不是孤立的一行）
        #   c_prior    与船底先验是否一致（外部校验）
        c_body = float(np.mean(ref <= thr)) if ref.size else 0.0
        water_rows = coh[cross: cross + sustain + 1]
        c_water = float(np.mean(water_rows > thr)) if water_rows.size else 0.0
        c_contrast = float(min(max((float(coh[cross]) - thr)
                                    / max(float(coh[cross]), 1e-6), 0.0), 1.0))
        c_support = float(min(max(float(np.mean(water_rows))
                                  / max(thr * 2.0, 1e-6), 0.0), 1.0))
        if prior_row is not None:
            tol = max(float(self.waterline_prior_tolerance_px), 1.0)
            c_prior = float(np.exp(-(((y_global - float(prior_row)) / tol) ** 2)))
        else:
            c_prior = 0.7
        confidence = float(min(max(
            0.30 * c_body + 0.25 * c_water + 0.15 * c_contrast
            + 0.10 * c_support + 0.20 * c_prior, 0.0), 1.0))

        # ---- 拟合水平线 ----------------------------------------------
        extension = 50
        limit = int(frame_width) if frame_width else W
        x1_line = max(0, int(rx1 - extension))
        x2_line = min(limit, int(rx2 + extension))
        line = (x1_line, int(round(y_global)), x2_line, int(round(y_global)))

        return {
            'y': int(round(y_global)),
            'y_float': float(y_global),
            'confidence': confidence,
            'line': line,
            'method': 'optical_flow',
            # 全局相机垂直运动（船体带的残差基准）。
            # 调用方直接复用它做"帧间运动补偿"，省掉一次整幅图的稠密光流。
            'camera_vy': camera_vy,
            'profile': {
                'method': 'optical_flow',
                'coherence': coh,
                'base': base,
                'threshold': thr,
                'water_level': float(np.mean(water_rows)) if water_rows.size else 0.0,
                'cross_row': cross,
                'reference_rows': int(ref_hi),
                'camera_vy': camera_vy,
                'contrast': c_contrast,
                'support': c_support,
                'c_body': c_body,
                'c_water': c_water,
                'roi_width': rx2 - rx1,
            },
            'roi': (rx1, ry1, rx2, ry2),
            'roi_width': rx2 - rx1,
        }

    def _is_boundary_landing(self, y, search_roi) -> bool:
        """
        判断一个候选水线是否"压在搜索 ROI 的边界上"

        搜索 ROI 是贴着检测框底边的窄带。候选落在窄带的**上下边缘**
        （各 1 像素带宽内），说明真正的船-水交界很可能在搜索带之外，
        这个值本身不可信 —— 只作降权使用，不作为首选。

        :param y: 候选水线行号
        :param search_roi: ``(x1, y1, x2, y2)``
        :return: True 表示压在边界上
        """
        if y is None or search_roi is None:
            return False
        try:
            ry1 = float(search_roi[1])
            ry2 = float(search_roi[3])
            val = float(y)
        except (TypeError, ValueError, IndexError):
            return False
        m = float(self.fuse_boundary_margin_px)
        return (val <= ry1 + m) or (val >= ry2 - m)

    # ------------------------------------------------------------------
    # 第三十轮（需求2）：判据切换的迟滞（施密特触发）
    # ------------------------------------------------------------------
    def _state_key(self, ship_id) -> Optional[int]:
        """航迹号 → 状态键；不跟踪（None / ≤0）时返回 None"""
        if ship_id is None:
            return None
        try:
            sid = int(ship_id)
        except (TypeError, ValueError):
            return None
        return sid if sid > 0 else None

    def _set_incumbent(self, ship_id, criterion: str) -> None:
        """把某判据登记为该航迹的「现任判据」"""
        sid = self._state_key(ship_id)
        if sid is None:
            return
        state = self._fusion_state.get(sid)
        if state is None:
            self._fusion_state[sid] = {'criterion': criterion,
                                       'pending': None, 'streak': 0}
            return
        state['criterion'] = criterion
        state['pending'] = None
        state['streak'] = 0

    def _reset_pending(self, ship_id) -> None:
        """两判据一致（或本帧无冲突）时清掉"待确认"计数"""
        sid = self._state_key(ship_id)
        if sid is None:
            return
        state = self._fusion_state.get(sid)
        if state is not None:
            state['pending'] = None
            state['streak'] = 0

    def _select_with_hysteresis(self, usable, ship_id=None, fusion=None):
        """
        判据切换的迟滞（施密特触发器）

        规则
        ----
        * **现任判据**（incumbent）继续生效，除非挑战者
          ① 置信度领先 ``fuse_conf_margin`` **且**
          ② **连续** ``fuse_switch_confirm_frames`` 帧都领先；
        * 现任判据本帧**不可用**（判据没算出结果）→ 本帧由可用者顶上，
          但**不**改写现任 —— 否则"偶尔只算出一套判据"的帧会把迟滞
          状态冲掉，两套判据又从下一帧开始来回抢；
        * 两判据**一致**时不存在之争，清掉待确认计数。

        :param usable: 候选池 ``[(名称, 结果, 置信度, 是否压边), ...]``
                        （可以只有一个候选：表示本帧只有一套判据可用）
        :param ship_id: 航迹号（None → 不做迟滞）
        :param fusion: 融合明细字典（就地写入迟滞诊断）
        :return: ``(名称, 结果, y, 置信度)``；
                 返回 None 表示"不做迟滞"（无航迹号或候选池为空）
        """
        sid = self._state_key(ship_id)
        if sid is None or not usable:
            return None

        def _y_of(item):
            """候选项对应的水线行号"""
            if fusion is not None:
                y = (fusion.get('y_flow') if item[0] == 'optical_flow'
                     else fusion.get('y_density'))
                if y is not None:
                    return float(y)
            info = item[1] or {}
            try:
                return float(info.get('y_float', 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0

        def _best(cands):
            """置信度最高者（并列时优先光流：视频链路的主判据）"""
            best = max(cands, key=lambda p: float(p[2]))
            top = [p for p in cands if float(p[2]) == float(best[2])]
            flow = [p for p in top if p[0] == 'optical_flow']
            return flow[0] if flow else best

        state = self._fusion_state.get(sid)
        if not state:
            # 首次判定：登记置信度高者为现任判据（信任锚点），
            # 本帧也用它的结果 —— 与"首次按置信度高者出结果"的老口径一致，
            # 只是从此以后不再每帧重新投票。
            best = _best(usable)
            self._fusion_state[sid] = {'criterion': best[0],
                                       'pending': None, 'streak': 0}
            if fusion is not None:
                fusion['hysteresis'] = 'init'
            return (best[0], best[1], float(_y_of(best)),
                    float(best[2]) * 0.8)

        incumbent = next((p for p in usable if p[0] == state.get('criterion')),
                         None)
        if incumbent is None:
            # 现任判据本帧不可用 → 由可用者顶上，但**不改写现任**
            best = _best(usable)
            if fusion is not None:
                fusion['hysteresis'] = 'incumbent_unavailable'
            return (best[0], best[1], float(_y_of(best)),
                    float(best[2]) * 0.8)

        challengers = [p for p in usable if p is not incumbent]
        if not challengers:
            # 本帧只有现任可用 → 没有之争
            if fusion is not None:
                fusion['hysteresis'] = 'incumbent_only'
            return (incumbent[0], incumbent[1], float(_y_of(incumbent)),
                    float(incumbent[2]) * 0.8)
        chal = max(challengers, key=lambda p: float(p[2]))
        inc_conf = float(incumbent[2])
        chal_conf = float(chal[2])

        if chal_conf >= inc_conf + float(self.fuse_conf_margin):
            if state.get('pending') == chal[0]:
                state['streak'] = int(state.get('streak', 0)) + 1
            else:
                state['pending'] = chal[0]
                state['streak'] = 1
            if state['streak'] >= int(self.fuse_switch_confirm_frames):
                self._set_incumbent(sid, chal[0])
                if fusion is not None:
                    fusion['hysteresis'] = 'switched'
                return (chal[0], chal[1], float(_y_of(chal)), chal_conf * 0.8)
            if fusion is not None:
                fusion['hysteresis'] = ('confirming:%d/%d'
                                        % (state['streak'],
                                           int(self.fuse_switch_confirm_frames)))
        else:
            state['pending'] = None
            state['streak'] = 0
            if fusion is not None:
                fusion['hysteresis'] = 'incumbent_kept'

        # 维持现任判据
        return (incumbent[0], incumbent[1], float(_y_of(incumbent)),
                inc_conf * 0.8)

    def reset_fusion_state(self, ship_id=None) -> None:
        """清空判据迟滞状态（不传 ship_id 则全清）"""
        if ship_id is None:
            self._fusion_state.clear()
        else:
            sid = self._state_key(ship_id)
            if sid is not None:
                self._fusion_state.pop(sid, None)

    # ------------------------------------------------------------------
    def detect_waterline_fused(self, frame, search_roi, prev_frame=None,
                                frame_width=None, prior_row=None,
                                anchor_bottom=None, ship_id=None):
        """
        **双判据融合**定位水线（第二十八轮需求3）

        两个互相独立的判据同时跑：

        1. **光流水线**（``detect_waterline_by_flow``）—— 需要上一帧，
           视频链路的主判据；
        2. **结构密度塌陷法**（``detect_waterline_detailed``）—— 只用
           当前帧的几何信息，图片链路的主判据，同时给光流做交叉校验。

        融合规则：

        * 两者的落点相差 ≤ ``fuse_tolerance_px`` → 判为**一致**，
          按置信度加权平均。两个独立判据互相印证，位置比单判据更稳，
          置信度相应提高；
        * 相差更大 → 判为**不一致**，以置信度高者为准；而且改判需要
          **领先 ``fuse_conf_margin``**，避免两个判据互相抢；
        * 压在搜索带边界上的候选**降权**（优先采用带内的候选），
          并在 ``fusion`` 里如实标出。

        :param frame: 当前帧（BGR）
        :param search_roi: ``(x1, y1, x2, y2)``
        :param prev_frame: 上一帧（给了才启用光流判据）
        :param frame_width: 原图宽度
        :param prior_row: 船底先验行（只用于置信度校验）
        :param anchor_bottom: 检测框底边（锚点）
        :param ship_id: 航迹号。第三十轮起，判据切换的**迟滞**按航迹
            分别维护（不同船的水线判据互不影响）
        :return: 与 :meth:`detect_waterline_detailed` 同构的结果字典，
                 额外带 ``fusion`` 明细；判不出来时返回 None
        """
        if frame is None or search_roi is None:
            return None

        rx1, ry1, rx2, ry2 = [int(v) for v in search_roi]
        roi_frame = frame[ry1:ry2, rx1:rx2]
        fw = int(frame_width) if frame_width else int(frame.shape[1])

        # ---- 判据一：光流水线 ------------------------------------------
        flow_info = None
        if prev_frame is not None:
            try:
                flow_info = self.detect_waterline_by_flow(
                    _to_gray(prev_frame), _to_gray(frame), search_roi,
                    fw, prior_row=prior_row, anchor_row=anchor_bottom)
            except Exception as exc:
                print(f"[光流水线] 异常，回退密度法: {exc}")
                flow_info = None

        # ---- 判据二：结构密度塌陷法 --------------------------------------
        density_info = None
        try:
            density_info = self.detect_waterline_detailed(
                roi_frame, search_roi, fw, prior_row=prior_row)
        except Exception as exc:
            print(f"[密度法] 异常: {exc}")
            density_info = None

        fusion = {
            'mode': 'none',
            'agree': False,
            'delta_px': None,
            'y_flow': None,
            'y_density': None,
            'conf_flow': 0.0,
            'conf_density': 0.0,
            'boundary_flow': False,
            'boundary_density': False,
            'flow_available': flow_info is not None,
            'density_available': density_info is not None,
            # 第三十二轮：融合结果被"防偏高"夹紧时如实标记
            'downward_clamped': False,
            'clamp_from': None,
            'clamp_to': None,
        }
        if flow_info is not None:
            fusion['y_flow'] = float(flow_info.get('y_float',
                                                  flow_info.get('y', 0.0)))
            fusion['conf_flow'] = float(flow_info.get('confidence', 0.0))
            fusion['boundary_flow'] = self._is_boundary_landing(
                fusion['y_flow'], search_roi)
        if density_info is not None:
            fusion['y_density'] = float(density_info.get('y_float',
                                                         density_info.get('y', 0.0)))
            fusion['conf_density'] = float(density_info.get('confidence', 0.0))
            fusion['boundary_density'] = self._is_boundary_landing(
                fusion['y_density'], search_roi)

        # ---- 候选池：压边的候选降级到次选 -------------------------------
        pool = []   # (判据名, 结果字典, 置信度, 是否压边)
        if flow_info is not None:
            pool.append(('optical_flow', flow_info, fusion['conf_flow'],
                         fusion['boundary_flow']))
        if density_info is not None:
            pool.append(('density_collapse', density_info, fusion['conf_density'],
                         fusion['boundary_density']))
        if not pool:
            return None

        clean = [p for p in pool if not p[3]]
        usable = clean if clean else pool

        chosen_y = 0.0
        chosen_conf = 0.0
        chosen_name = usable[0][0]
        chosen_info = usable[0][1]

        if len(usable) >= 2:
            (n1, i1, c1, _e1), (n2, i2, c2, _e2) = usable[0], usable[1]
            y1 = fusion['y_flow'] if n1 == 'optical_flow' else fusion['y_density']
            y2 = fusion['y_flow'] if n2 == 'optical_flow' else fusion['y_density']
            delta = abs(float(y1) - float(y2))
            fusion['delta_px'] = float(delta)
            if delta <= float(self.fuse_tolerance_px):
                # 一致 → 按置信度加权平均
                w1 = max(float(c1), 1e-3)
                w2 = max(float(c2), 1e-3)
                chosen_y = (float(y1) * w1 + float(y2) * w2) / (w1 + w2)
                chosen_conf = min(1.0, max(c1, c2) * 1.05 + 0.05)
                fusion['mode'] = 'averaged'
                fusion['agree'] = True
                chosen_name = 'optical_flow' if 'optical_flow' in (n1, n2) else n2
                chosen_info = i1 if chosen_name == 'optical_flow' else i2
                # 一致时不涉及判据之争 → 清掉"待确认"的计数
                self._reset_pending(ship_id)
            else:
                # 不一致 → 施密特触发（迟滞）：现任判据优先，
                # 挑战者要**领先 fuse_conf_margin** 且**连续几帧**领先才接管
                fusion['agree'] = False
                picked = self._select_with_hysteresis(
                    usable, ship_id=ship_id, fusion=fusion)
                if picked is not None:
                    chosen_name, chosen_info, chosen_y, chosen_conf = picked
                else:
                    # 没有历史状态（首次判定）→ 以置信度高者为准
                    if float(c1) >= float(c2):
                        chosen_y, chosen_conf = float(y1), float(c1) * 0.8
                        chosen_name, chosen_info = n1, i1
                    else:
                        chosen_y, chosen_conf = float(y2), float(c2) * 0.8
                        chosen_name, chosen_info = n2, i2
                fusion['mode'] = chosen_name
        else:
            name, info, conf, is_edge = usable[0]
            chosen_y = fusion['y_flow'] if name == 'optical_flow' \
                else fusion['y_density']
            chosen_conf = float(conf)
            if is_edge:
                # 唯一可用且它压在边界上 → 降权（值仍可用，但不能当准）
                chosen_conf *= 0.5
            chosen_name = name
            chosen_info = info
            fusion['mode'] = name
            # 只有一个判据可用 → 仍然走迟滞状态机：
            # 现任可用就维持现任；现任缺席就由它顶上，
            # 但**不改写现任**（否则偶尔的缺席帧会把迟滞状态冲掉）。
            picked = self._select_with_hysteresis(
                usable, ship_id=ship_id, fusion=fusion)
            if picked is not None:
                chosen_name, chosen_info, chosen_y, _conf = picked

        # ---- 第三十二轮：防"高度偏高"的硬约束 --------------------------
        #
        # 水线落得越**低**（行号越大），像素高度越大 —— 也就是"高度偏高"。
        #
        # 实测：旧光流判据的落点比密度判据低 4~10 px，
        # 而融合在这一段是**按置信度加权平均**的 ——
        # 于是光流的系统偏差被直接带进高度，
        # 这就是"Farneback 方法刚开始检测时高度计算偏高"的直接机制。
        #
        # 现在加一道**不可协商的夹紧**：只要密度判据给出的水线可信，
        # 融合结果就**不允许**比它更低，最多低 ``fuse_max_downward_px`` 像素；
        # 超出的部分直接夹住，并在 ``fusion`` 里如实标出
        # （downward_clamped / clamp_from / clamp_to），不假装两者等价。
        #
        # 反方向（把水线往上提）不受限制 —— 那是让高度**偏小**，
        # 与用户反馈的"偏高"方向相反，属于可以接受的保守偏差。
        if (density_info is not None
                and fusion['conf_density'] >= float(self.fuse_density_trust_conf)):
            y_dens = float(fusion['y_density'])
            limit_y = y_dens + float(self.fuse_max_downward_px)
            if float(chosen_y) > limit_y:
                fusion['downward_clamped'] = True
                fusion['clamp_from'] = float(chosen_y)
                fusion['clamp_to'] = float(limit_y)
                chosen_y = float(limit_y)
                chosen_conf = float(chosen_conf) * 0.9

        # ---- 方法名：视频链路（有上一帧）恒为光流口径 -------------------
        #
        # ``method`` 表示"这条链路用的是哪套判据"，融合的细节放在
        # ``fusion`` 里（mode = averaged / optical_flow / density_collapse）。
        if flow_info is not None and fusion['mode'] in ('averaged', 'optical_flow'):
            method = 'optical_flow'
        elif flow_info is not None and fusion['mode'] == 'density_collapse':
            method = 'density_collapse'
        else:
            method = 'density_collapse' if fusion['mode'] != 'none' else 'none'
        if method == 'none':
            method = chosen_name

        # ---- 组装结果 ----------------------------------------------------
        y_final = float(chosen_y)
        # 把**夹紧之后**的最终落点如实写进 fusion（诊断/验收用）：
        # 验收脚本据此核对"融合结果确实没比密度水线低太多"。
        fusion['y_final'] = y_final
        extension = 50
        limit = int(fw) if fw else int(frame.shape[1])
        x1_line = max(0, int(rx1) - extension)
        x2_line = min(limit, int(rx2) + extension)
        line = (x1_line, int(round(y_final)), x2_line, int(round(y_final)))

        profile = dict(chosen_info.get('profile') or {})
        profile['fusion'] = dict(fusion)

        result = {
            'y': int(round(y_final)),
            'y_float': y_final,
            'confidence': float(min(max(chosen_conf, 0.0), 1.0)),
            'line': line,
            'method': method,
            'fusion': dict(fusion),
            'profile': profile,
            'roi': (rx1, ry1, rx2, ry2),
            'roi_width': rx2 - rx1,
        }
        # 运动补偿要用的"全局相机垂直运动"来自光流判据，必须透传
        if flow_info is not None and 'camera_vy' in flow_info:
            result['camera_vy'] = flow_info.get('camera_vy')
        return result

    # ------------------------------------------------------------------
    def detect_waterline_in_search_roi(self, search_roi_frame, search_roi,
                                       frame_width, prior_row=None):
        """
        在搜索 ROI 内检测水线（兼容旧签名）

        :return: ``(x1, y, x2, y)`` 形式的水平线；未检出返回 None
        """
        info = self.detect_waterline_detailed(search_roi_frame, search_roi,
                                              frame_width, prior_row)
        if info is None:
            return None
        return info['line']

    def detect_waterline_detailed(self, search_roi_frame, search_roi,
                                  frame_width, prior_row=None):
        """
        在搜索 ROI 内检测水线，返回带置信度的完整结果

        :param search_roi_frame: ROI 图像（BGR）
        :param search_roi: (roi_x1, roi_y1, roi_x2, roi_y2)
        :param frame_width: 原图宽度
        :param prior_row: 船底先验行（用于计算与先验的一致性置信度）
        :return: dict（含 'y' / 'confidence' / 'line' / 'profile'），失败返回 None
        """
        if search_roi_frame is None or search_roi_frame.size == 0:
            return None
        if search_roi is None:
            return None

        roi_x1, roi_y1, roi_x2, roi_y2 = search_roi
        roi_w = search_roi_frame.shape[1]

        profile = self.analyze_waterline_profile(search_roi_frame)
        if profile is None:
            return None

        y_local = profile['sub_row']
        y_global = roi_y1 + y_local

        # ---- 置信度：塌陷对比度 + 边缘支撑 + 与先验的一致性 ----------
        c_contrast = profile['contrast']
        c_support = profile['support']
        c_prior = 1.0
        if prior_row is not None:
            diff = abs(float(y_global) - float(prior_row))
            tol = max(float(self.waterline_prior_tolerance_px), 1.0)
            c_prior = float(np.exp(-((diff / tol) ** 2)))
        else:
            # 没有先验时，只靠自身证据给分，并整体压低（无从校验）
            c_prior = 0.7

        confidence = float(min(max(
            0.45 * c_contrast + 0.20 * c_support + 0.35 * c_prior, 0.0), 1.0))

        # ---- 拟合水平线（用交界行附近的边缘点）--------------------
        gray = cv2.cvtColor(search_roi_frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_blurred = cv2.GaussianBlur(clahe.apply(gray), (5, 5), 0)
        edges = cv2.Canny(gray_blurred, 20, 80)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        roi_h = search_roi_frame.shape[0]
        row_lo = max(0, int(profile['cross_row']) - 2)
        row_hi = min(roi_h, int(profile['cross_row']) + 3)
        pts = []
        for r in range(row_lo, row_hi):
            xs = np.nonzero(edges[r] > 0)[0]
            for x in xs:
                pts.append([float(x), float(r)])
        if len(pts) >= 10:
            points = np.array(pts, dtype=np.float32)
            vx, vy, _x0, _y0 = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
            vx = float(vx[0]); vy = float(vy[0])
            if abs(vx) > 0.01:
                slope = vy / vx
                if abs(slope) > 0.3:
                    # 太斜就不是水线，改用密度交界行
                    y_local = float(profile['cross_row'])
                    y_global = roi_y1 + y_local

        extension = 50
        x1_line = max(0, int(roi_x1 - extension))
        x2_line = min(int(frame_width), int(roi_x2 + extension))
        line = (x1_line, int(round(y_global)), x2_line, int(round(y_global)))

        return {
            'y': int(round(y_global)),
            'y_float': float(y_global),
            'confidence': confidence,
            'line': line,
            'method': 'density_collapse',
            'profile': profile,
            'roi': (roi_x1, roi_y1, roi_x2, roi_y2),
            'roi_width': roi_w,
        }

    def compute_optical_flow(self, prev_gray, curr_gray):
        """
        计算稠密光流（Farneback）

        :param prev_gray: 上一帧灰度图
        :param curr_gray: 当前帧灰度图
        :return: ``flow``，形状 (H, W, 2)，通道 0 = 水平位移，通道 1 = 垂直位移；
                 输入非法时返回 None
        """
        if prev_gray is None or curr_gray is None:
            return None
        if prev_gray.shape != curr_gray.shape:
            return None
        return cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, **self.farneback_params)

    def compute_optical_flow_lk(self, prev_gray, curr_gray, points=None):
        """
        计算稀疏光流（Lucas-Kanade pyramidal）

        稀疏光流只在**特征点**上跟踪，收敛更快、对噪声更敏感，
        适合水面这种整体平移、局部纹理弱的场景。

        :param prev_gray: 上一帧灰度图
        :param curr_gray: 当前帧灰度图
        :param points: 跟踪点 ``(N, 2)``（x, y）；None 时自动用 goodFeaturesToTrack 选点
        :return: ``(status, err, flow_pts)``；
                 status 为逐点状态数组（1=跟踪成功），flow_pts 为当前帧坐标 (N, 2)
        """
        if prev_gray is None or curr_gray is None:
            return None, None, None
        if prev_gray.shape != curr_gray.shape:
            return None, None, None

        if points is None:
            points = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=200,
                qualityLevel=0.01,
                minDistance=15,
                blockSize=7,
            )
            if points is None or len(points) == 0:
                return None, None, None

        lk_params = dict(winSize=(21, 21), maxLevel=3,
                         criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        flow_pts, status, err = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, points, None, **lk_params
        )
        if flow_pts is None or status is None:
            return None, None, None
        return status.reshape(-1), err.reshape(-1), flow_pts.reshape(-1, 2)

    def flow_vertical_displacement(self, flow, x1, x2, y):
        """
        统计指定水平区间、指定行上的**垂直光流位移**中位数

        这是光流参与水线定位的关键量：
        若水面/船体整体在向下移动，垂直位移为正，水线在下一帧就会下移。

        :param flow: ``compute_optical_flow`` 的输出
        :param x1, x2: 水平区间（左闭右开）
        :param y: 行号
        :return: 垂直位移中位数（float）；无法统计时返回 0.0
        """
        if flow is None:
            return 0.0
        h, w = flow.shape[:2]
        if not (0 <= y < h):
            return 0.0
        x1 = max(0, min(int(x1), w - 1))
        x2 = max(x1 + 1, min(int(x2), w))
        if x1 >= x2:
            return 0.0
        v = flow[y, x1:x2, 1]
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 0.0
        return float(np.median(v))

    def draw_dashed_rectangle(self, img, x1, y1, x2, y2, color, thickness=2, dash_length=15):
        """绘制虚线矩形框"""
        # 上边
        for i in range(x1, x2, dash_length * 2):
            cv2.line(img, (i, y1), (min(i + dash_length, x2), y1), color, thickness)
        # 下边
        for i in range(x1, x2, dash_length * 2):
            cv2.line(img, (i, y2), (min(i + dash_length, x2), y2), color, thickness)
        # 左边
        for i in range(y1, y2, dash_length * 2):
            cv2.line(img, (x1, i), (x1, min(i + dash_length, y2)), color, thickness)
        # 右边
        for i in range(y1, y2, dash_length * 2):
            cv2.line(img, (x2, i), (x2, min(i + dash_length, y2)), color, thickness)

    def draw_arrow(self, img, start_point, end_point, color, thickness=2, tip_length=0.3):
        """绘制箭头"""
        cv2.arrowedLine(img, start_point, end_point, color, thickness, tipLength=tip_length)

    def temporal_filter(self, current_line):
        """时序一致性滤波"""
        if current_line is None:
            if len(self.waterline_history) > 0:
                valid_lines = [l for l in self.waterline_history if l is not None]
                if valid_lines:
                    y_coords = [l[1] for l in valid_lines]
                    median_y = int(np.median(y_coords))
                    last_line = self.waterline_history[-1]
                    if last_line is not None:
                        return (last_line[0], median_y, last_line[2], median_y)
            return None

        self.waterline_history.append(current_line)

        # 中位数滤波
        if len(self.waterline_history) >= 5:
            valid_lines = [l for l in self.waterline_history if l is not None]
            if valid_lines:
                y_coords = [l[1] for l in valid_lines]
                median_y = int(np.median(y_coords))
                current_y = current_line[1]
                # 如果偏离中位数太大，使用中位数
                if abs(current_y - median_y) > 15:
                    return (current_line[0], median_y, current_line[2], median_y)

        return current_line

    def process_frame(self, frame, results):
        """处理单帧图像"""
        frame_height, frame_width = frame.shape[:2]

        # 解析YOLO检测结果
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()

            for box, conf, cls in zip(boxes, confs, classes):
                detections.append([box[0], box[1], box[2], box[3], conf, cls])

        # 获取船舶检测框
        ship_box = self.get_ship_roi(detections, frame.shape)

        waterline = None
        waterline_search_roi = None

        if ship_box is not None:
            # 获取水线搜索ROI（在检测框下方）
            waterline_search_roi = self.get_waterline_search_roi(ship_box, frame.shape)

            if waterline_search_roi is not None:
                x1, y1, x2, y2 = waterline_search_roi
                search_roi_frame = frame[y1:y2, x1:x2]

                # 检测水线 —— 传递frame_width修复报错
                waterline = self.detect_waterline_in_search_roi(search_roi_frame, waterline_search_roi, frame_width)

                # 时序滤波
                waterline = self.temporal_filter(waterline)

        return waterline, waterline_search_roi, detections, ship_box

    def process_box(self, frame, ship_box, anchor_bottom=None, prior_bottom=None,
                    prev_frame=None, ship_id=None):
        """
        核心方法：针对指定的船舶框进行水线提取（不运行独立YOLO）

        :param frame: 当前帧
        :param ship_box: 船舶框 (x1, y1, x2, y2)
        :param anchor_bottom: 水线搜索 ROI 的锚点（默认检测框底边）
        :param prior_bottom: 船底先验（分割掩膜下沿）。只用于**置信度**
            与一致性校验，不参与决定搜索区域。
        :param prev_frame: 上一帧。给了就**先走光流水线**（视频链路的主判据），
            光流判不出来才回退到密度塌陷法（图片链路只能走密度法）。
        :param ship_id: 航迹号（第三十轮：判据迟滞按航迹分别维护）
        :return: ``(waterline, waterline_search_roi, info)``；
                 ``info`` 含置信度与剖面统计，失败时为 None
        """
        waterline = None
        waterline_search_roi = None
        info = None

        if ship_box is not None:
            # 获取水线搜索 ROI（ROI-B：贴着检测框底边的窄带）
            waterline_search_roi = self.get_waterline_search_roi(
                ship_box, frame.shape, anchor_bottom=anchor_bottom)

            if waterline_search_roi is not None:
                x1, y1, x2, y2 = waterline_search_roi
                search_roi_frame = frame[y1:y2, x1:x2]

                # 水线检测：**双判据融合**（第二十八轮需求3）
                #
                # 有上一帧 → 光流水线（视频主判据）+ 结构密度塌陷法
                #            （几何交叉校验）一起算，按置信度融合；
                # 没有上一帧（图片）→ 只有密度塌陷法可用。
                #
                # 融合细节（一致 / 不一致 / 是否压在搜索带边界上）
                # 如实放在 info['fusion'] 里，不假装两者等价。
                info = self.detect_waterline_fused(
                    frame, waterline_search_roi, prev_frame=prev_frame,
                    frame_width=frame.shape[1],
                    prior_row=prior_bottom,
                    anchor_bottom=anchor_bottom,
                    ship_id=ship_id)
                if info is not None:
                    waterline = info['line']

                # 注：这里刻意**不**调用内部全局滤波器 —— 多目标场景下
                # 不同船共用一个滤波器会被互相污染，时序平滑由跟踪层负责。

        return waterline, waterline_search_roi, info


# ============================================================================
# ShipEdgeExtractor 类（用于detector.py集成）
# ============================================================================
class ShipEdgeExtractor:
    """
    船舶边缘精化提取器 —— 在检测框底部搜索水线

    实现说明：
    * **水线定位**用 Canny 边缘 + 行投影 + 直线拟合（对静止水面最稳）；
    * **光流**（Farneback / Lucas-Kanade）用于**帧间运动补偿**：
      船体或水面在帧间发生整体位移时，先按光流把上一帧的水线位置
      推算到当前帧，再以此为基准在当前帧微调，使水线在运动场景下
      也能稳定锁住，而不是每帧重新跳一次。
    * 逐目标的时间平滑（EMA + 离群抑制）在这里完成。

    两种光流方法的区别：
    * ``fb``（Farneback，稠密）：整幅图都能算，抗噪好，速度较慢；
    * ``lk``（Lucas-Kanade，稀疏）：只在特征点上跟踪，速度快，
      适合水面这种整体平移、局部纹理弱的场景。
    """

    #: 支持的光流方法
    SUPPORTED_METHODS = ('fb', 'lk')
    def __init__(self, use_optical_flow=False):
        self.use_optical_flow = use_optical_flow
        self.waterline_detector = None
        self.shared_model = None
        # ── 关键：按目标 ID 维护独立历史，解决多目标干扰导致的抖动 ──
        self.ship_histories = {}
        self._last_seen: dict = {}     # 航迹号 → 最后出现的帧号
        self.max_history_age = 30  # 历史记录最大保留帧数
        # 光流方法：'fb'（Farneback）/ 'lk'（Lucas-Kanade）
        self.flow_method = 'fb'
        self._frame_counter = 0       # 单调递增的调用计数
        # 第二十六轮（性能）：稠密光流是否在**整幅图**上计算。
        # 默认 False —— 只在船框附近的裁剪区域上算（结果几乎一样，耗时降一个量级）。
        # 置 True 即回到第二十六轮之前的"整幅图算光流"行为，仅供性能对照实验。
        self.full_frame_flow = False
        # ── 第二十六轮：时序稳健性 ──────────────────────────────────
        #
        # 原来只有 EMA 一个状态量（ship_histories），没有"原始值历史"，
        # 于是无法判断某个新值是不是**离群值** ——
        # 离群值只是让 alpha 变小、缓慢地混进历史，毛刺照样被"记住"，
        # 后面几帧都被拖偏（A 组"改正后毛刺密集"的直接原因之一）。
        #
        # 现在额外维护每条航迹的**原始值历史**，
        # 用"中位数 + MAD"做稳健的离群判定：离群值**直接拒绝**，
        # 既不进历史，也不参与滤波。
        self.value_histories: dict = {}   # 航迹号 → deque(原始水线行号)
        # 第二十九轮（需求2）：航迹号 → deque(航位推算出来的水线行号)。
        # 推算值**单独存放**，不混进实测历史 ——
        # 实测历史是"下一帧推算"的基准，基准里混进推算值就等于自己喂自己。
        self.derived_histories: dict = {}
        self.value_history_size = 12      # 第二十八轮：8 → 12（窗口太短是毛刺来源之一）
        self.outlier_tolerance_px = 10.0   # 绝对容差（像素）
        self.outlier_mad_k = 4.0           # 稳健 z 分数（1.4826·MAD 倍数）
        self._last_rejected = 0            # 最近一次被拒绝的次数（诊断用）
        # ── 第二十七轮（需求5）：一维常速卡尔曼滤波取代 EMA + 硬剔除 ──
        #
        # 原来的 EMA + "中位数/MAD 硬剔除"有两个致命问题：
        # ① EMA 没有**速度状态**，船体随波起伏这种慢漂移被当成噪声削掉，
        #    真正的补偿性跳动反而留在曲线上（用户说的"跳变点"）；
        # ② 硬剔除在判为离群时**既不改历史也不改滤波值** ——
        #    连续几帧被判离群后，输出就**永久冻结**在旧值上，
        #    后面无论测得多准，数值都不再变（用户说的"后面数值不变"）。
        #
        # 卡尔曼滤波器自带速度状态，且离群时是**裁剪新息**而不是冻住输出，
        # 因此能跟上慢漂移、也能在 1~2 帧内重新锁定测量值。
        self.kalman_filters: dict = {}     # 航迹号 → ScalarKalmanFilter
        self.kalman_process_var = 2.0      # 过程噪声（越小越平滑）
        self.kalman_meas_var = 9.0         # 基准测量噪声（像素²）
        self.kalman_gate_px = 6.0          # 新息门限（像素）—— 单帧离群的最多影响
        # ── 第二十八轮（需求3）：自适应滤波参数 ────────────────────────
        #
        # 上一轮把 EMA 换成了常速卡尔曼，跳变少了一些，但**仍会跳**。
        # 剩下的根因是：卡尔曼的测量噪声 R 与门限是**固定值**
        # （R = 9/conf、门限 6 px），于是
        #   · 1~3 px 的抖动几乎**不受抑制**（σ_R ≈ 3 px ≳ 抖动幅度）；
        #   · 真跳了 8~15 px 时门限又**偏紧**，被放大成可见的台阶。
        #
        # 现在两者都按**这条航迹实测的新息离散度**自适应：
        #   σ̂ = 1.4826 · MAD(最近若干帧的新息)
        #   R  = 基准 R · (σ̂ / σ_ref)     （σ_ref = 3 px）
        #   门限 = max(6 px, 3·σ̂)
        # 抖得厉害 → R 大、门限宽 → 少剔一点，别把真变化也削掉；
        # 很稳     → R 小、门限紧 → 跟得紧，曲线不拖尾。
        self.residual_histories: dict = {}   # 航迹号 → deque(新息)
        self.residual_history_size = 12      # 新息历史长度（帧）
        self.kalman_ref_sigma = 3.0          # 参考测量噪声（像素）
        self.kalman_max_gate_px = 60.0       # 门限上限（像素）
        # ── 第三十二轮：起始段的**预热**（卡尔曼初始化）────────────────
        #
        # 以前这条航迹的**第一个**测量值直接成为卡尔曼的初始位置。
        # 而第一帧恰恰是最不稳的一帧（刚建轨、框还在收敛、判据刚起效），
        # 一旦这一帧的水线偏了 5~10 px，整段起始区的高度就建立在这个
        # 偏差上 —— 也就是用户说的"刚开始检测时高度偏高"。
        #
        # 现在先攒够 ``kalman_warmup_samples`` 个测量，
        # 用它们的**中位数**作为卡尔曼的初始位置；
        # 攒够之前不喂卡尔曼，输出用已攒样本的中位数顶上
        # （第 1 帧就是原值，第 2 帧是两者中位，第 3 帧起由卡尔曼接手）。
        self.kalman_warmup_samples = 3        # 预热采样数
        self.kalman_warmup: dict = {}        # 航迹号 → deque(预热测量)
        self.kalman_min_meas_var = 4.0       # 测量噪声下限（像素²）
        self.kalman_max_meas_var = 400.0     # 测量噪声上限（像素²）
        # 第二十九轮（需求2）：σ̂ 对测量噪声 R 的影响**封顶**（倍数）。
        #
        # 以前 ``R *= (σ̂ / σ_ref)`` 没有上限：抖动一段 → σ̂ 涨 → R 大幅变大 →
        # 卡尔曼"不信"测量 → 输出**落后于真实值**（曲线看着"走低了一段"）；
        # 抖动结束 → σ̂ 塌回 → R 缩回 → 输出又**追上来**（"然后回来"）。
        # 封顶之后抖动期间 R 只适度变大，不会把输出甩在后面。
        self.kalman_sigma_gain_cap = 2.0
        # 单帧尖刺钳位：偏离预测超过该值时，把测量值**拉回**合理带内
        # （不是丢弃 —— 丢弃会造成"数值永久冻结"，第二十七轮已修过）
        self.spike_clamp_px = 12.0
        self.spike_count = 0                 # 被钳位过的单帧尖刺次数（诊断用）
        # 水线搜索 ROI 的扩展量（= 界面「边缘 ROI 扩展」）
        self.waterline_roi_expand = 12
        # 灰度图缓存（第二十六轮性能优化）：key = (当前帧 id, 上一帧 id)
        # 缓存里同时持有两帧的强引用，避免对象被回收导致 id 复用。
        self._gray_cache = None
    
    def set_method(self, method):
        """
        设置光流方法

        :param method: ``'fb'``（Farneback，稠密）或 ``'lk'``（Lucas-Kanade，稀疏）
        :return: 实际生效的方法（非法输入回退到 ``'fb'``）
        """
        if method is None:
            self.flow_method = 'fb'
        else:
            key = str(method).strip().lower()
            if key in ('farneback', 'fb'):
                key = 'fb'
            elif key in ('lucas_kanade', 'lk', 'lucas-kanade'):
                key = 'lk'
            else:
                print(f"[光流] 不支持的光流方法 '{method}'，回退到 Farneback")
                key = 'fb'
            self.flow_method = key
        return self.flow_method
    
    def set_shared_model(self, model):
        """设置共享的YOLO模型（来自detector）"""
        self.shared_model = model
        # 初始化水线检测器（只初始化一次）
        if self.waterline_detector is None and model is not None:
            self.waterline_detector = ShipWaterlineDetector(model)
            # 把当前的 ROI 扩展量同步给刚建好的检测器
            self.set_waterline_roi_expand(self.waterline_roi_expand)

    # ------------------------------------------------------------------
    def set_waterline_roi_expand(self, expand_px) -> int:
        """
        设置水线搜索 ROI 的扩展量（第二十七轮需求4）

        界面上的「边缘 ROI 扩展」数值 → 水线搜索区域：
        **检测框底边上下各扩展同样的像素数**，检测只在这个窄带内进行。

        :param expand_px: 扩展像素数
        :return: 实际生效的扩展量
        """
        try:
            px = int(expand_px)
        except (TypeError, ValueError):
            px = self.waterline_roi_expand
        self.waterline_roi_expand = px
        if self.waterline_detector is not None:
            self.waterline_detector.set_roi_expand(px)
        return px

    # ------------------------------------------------------------------
    def reset_filters(self) -> None:
        """清空时序滤波状态（卡尔曼 + EMA 历史），用于重新开始一段检测"""
        self.kalman_filters.clear()
        self.ship_histories.clear()
        self.value_histories.clear()
        self.residual_histories.clear()
        self.derived_histories.clear()
        # 第三十二轮：预热缓冲同样要清（否则重新开始检测时
        # 还会拿上一段检测攒下的样本当初始位置）
        self.kalman_warmup.clear()
        self._last_seen.clear()
        self._last_rejected = 0
        self.spike_count = 0
    
    def _estimate_flow_shift(self, image, prev_image, ship_box,
                             anchor_bottom=None):
        """
        估计船体/水面在两帧之间的**垂直位移**（像素）

        第二十六轮（性能）：这里原来对**整幅图**算稠密光流
        （Farneback），而结果只是"船体中线上的垂直位移中位数" ——
        实测这一项就占了单帧总耗时的 **四成**（1920×1080 整幅 Farneback
        约 220 ms/次，每帧每条船各一次）。

        现在改成：**只在船框附近的一块裁剪区域上**算光流
        （上下左右各留 40 px 上下文），结果几乎一样，耗时降一个量级；
        另外整幅灰度转换结果也缓存起来（同一帧的多条船共用）。

        ────────────────────────────────────────────────────────────
        **第二十九轮（需求2）改写：测量带与光流判据的 ``camera_vy``
        严格对齐。**

        以前这里两条分支各量各的：

        * Lucas-Kanade 分支：在**整个船框**上取特征点、取位移中位数 ——
          框里既有船体也有水面，水面的运动和船体**不一样**，
          混在一起取中位数就带上了**恒定偏差**；
        * Farneback 分支：取"**船框正中那一行**"的位移 ——
          和 ``camera_vy``（量的是锚点上方那条船体带）**根本不是一回事**。

        后果是：判据成功时注入的是 ``camera_vy``，判据失败时注入的是
        回退值，两者带着**方向相反的固定差异** ——
        判据一失败就出现一段偏差，等判据恢复又跳回来，
        曲线上就是用户说的"**先走低、然后回来**"；
        而 LK 那条带偏差的回退值又被**逐帧累加**（见
        :meth:`extract_refined_edges` 的航位推算），
        于是变成"**持续走高**"。

        现在两条分支都在**同一条船体带**上测量
        （ROI 上沿 → 锚点行，横向取船框宽度，不含两侧背景），
        与 ``camera_vy`` 的行区间一致 → 两个口径不再打架；
        船体是刚体，带上的位移中位数**没有系统偏差** → 也不会再累加出斜坡。

        :param image: 当前帧
        :param prev_image: 上一帧
        :param ship_box: 船舶框 (x1, y1, x2, y2)
        :param anchor_bottom: 锚点（检测框底边）；None 时取框底
        :return: 垂直位移（float，正值表示整体向下移动）；无法估计时返回 0.0
        """
        if prev_image is None or image is None:
            return 0.0
        if prev_image.shape[:2] != image.shape[:2]:
            return 0.0

        prev_gray, curr_gray = self._gray_pair(image, prev_image)
        if prev_gray is None or curr_gray is None:
            return 0.0

        x1, y1, x2, y2 = ship_box
        img_h, img_w = prev_gray.shape[:2]

        # ---- 测量带：与 camera_vy 同一段船体带 ------------------------
        roi = self.waterline_detector.get_waterline_search_roi(
            ship_box, prev_gray.shape, anchor_bottom=anchor_bottom)
        if roi is None:
            return 0.0
        roi_x1, roi_y1, roi_x2, roi_y2 = roi
        anchor = int(anchor_bottom) if anchor_bottom is not None else int(y2)
        anchor = max(0, min(anchor, img_h - 1))
        # 行区间：ROI 上沿 → 锚点行（就是 camera_vy 量的那一段）
        band_y1 = max(0, min(int(roi_y1), anchor))
        band_y2 = max(band_y1 + 1, min(int(anchor), img_h))
        # 横向只取**船体本身**：两侧 40 px 上下文是背景，不是刚体，
        # 混进来同样会给位移带上偏差。
        band_x1 = max(0, min(int(x1), img_w - 1))
        band_x2 = max(band_x1 + 1, min(int(x2), img_w))

        if self.flow_method == 'lk':
            value = self._lk_shift_on_band(prev_gray, curr_gray,
                                           band_x1, band_x2,
                                           band_y1, band_y2)
            if value is not None:
                return value
            # LK 跟踪不上（船体纹理太弱）→ 退回 Farneback，
            # **仍然是同一条带**，口径不变。

        # Farneback 稠密光流：**只在船框附近的裁剪区域上**算
        # （整幅图算只是为了取一个中位数，代价却高一个量级）
        pad = 40
        cx1 = max(0, band_x1 - pad)
        cx2 = min(img_w, band_x2 + pad)
        cy1 = max(0, band_y1 - pad)
        cy2 = min(img_h, band_y2 + pad)
        if self.full_frame_flow:
            # 性能对照实验用：整幅图算光流（第二十六轮之前的做法）
            cx1, cy1, cx2, cy2 = 0, 0, img_w, img_h
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            return 0.0
        flow = self.waterline_detector.compute_optical_flow(
            prev_gray[cy1:cy2, cx1:cx2], curr_gray[cy1:cy2, cx1:cx2])
        if flow is None:
            return 0.0
        vy = flow[:, :, 1].astype(np.float64)
        sub = vy[band_y1 - cy1:band_y2 - cy1, band_x1 - cx1:band_x2 - cx1]
        sub = sub[np.isfinite(sub)]
        if sub.size == 0:
            return 0.0
        return float(np.median(sub))

    # ------------------------------------------------------------------
    def _lk_shift_on_band(self, prev_gray, curr_gray,
                          band_x1, band_x2, band_y1, band_y2):
        """
        在指定船体带上用 **Lucas-Kanade** 估计垂直位移（像素）

        第二十九轮（需求2）：与 :meth:`_estimate_flow_shift` 的
        Farneback 分支量的是**同一条带**，两个光流方法口径一致。

        :param prev_gray: 上一帧灰度图
        :param curr_gray: 当前帧灰度图
        :param band_x1, band_x2: 测量带的横向范围（左闭右开）
        :param band_y1, band_y2: 测量带的纵向范围（上闭下开）
        :return: 垂直位移中位数（float）；跟踪不上返回 None
        """
        if prev_gray is None or curr_gray is None:
            return None
        band = prev_gray[band_y1:band_y2, band_x1:band_x2]
        if band.size == 0 or band.shape[0] < 3:
            return None
        pts = cv2.goodFeaturesToTrack(band, maxCorners=120,
                                      qualityLevel=0.01, minDistance=8,
                                      blockSize=7)
        if pts is None or len(pts) == 0:
            return None
        pts = pts.copy().reshape(-1, 2).astype(np.float32)
        pts[:, 0] += band_x1
        pts[:, 1] += band_y1

        status, _err, flow_pts = self.waterline_detector.compute_optical_flow_lk(
            prev_gray, curr_gray, pts
        )
        if status is None or flow_pts is None:
            return None
        ok = status.astype(bool)
        if np.count_nonzero(ok) < 5:
            return None
        dy = flow_pts[ok, 1] - pts[ok, 1]
        dy = dy[np.isfinite(dy)]
        if dy.size == 0:
            return None
        return float(np.median(dy))

    # ------------------------------------------------------------------
    def _gray_pair(self, image, prev_image):
        """
        取（当前帧, 上一帧）的灰度图，**带缓存**

        同一帧里有多条船时，每条船都要算一次光流，
        灰度转换是完全重复的（1920×1080 约 3 ms/次）。
        这里按"帧对象身份"缓存一份 —— 缓存里同时持有两帧的**强引用**，
        因此对象不会被回收、id 也不会被复用，不会拿到过期的灰度图。
        """
        key = (id(image), id(prev_image))
        cache = self._gray_cache
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]
        prev_gray = _to_gray(prev_image)
        curr_gray = _to_gray(image)
        self._gray_cache = (key, prev_gray, curr_gray, image, prev_image)
        return prev_gray, curr_gray

    def extract_refined_edges(self, image, bbox, prev_image=None, ship_id=-1,
                              distance=1000.0, anchor_bottom=None,
                              prior_bottom=None):
        """
        提取精化的船舶边缘（水线）

        流程：

        1. 在**贴着检测框底边的窄带（ROI-B）**内，用"船体结构密度塌陷法"
           定位船-水交界（船体内部水平边缘密集，入了水之后骤降）；
        2. 若启用了光流且有上一帧，用光流估计帧间垂直位移，
           把上一帧的水线位置推算到当前帧，作为**运动补偿基准**；
           当前帧探测结果与推算值接近时说明两者一致（置信度更高），
           偏离过大时说明发生了真实位移，此时以当前帧探测为准并降低置信度；
        3. 按航迹号做 EMA 平滑 + 离群抑制，保证数值稳定。

        :param image: 当前帧（BGR）
        :param bbox: 船舶框 (x1, y1, x2, y2)
        :param prev_image: 上一帧（启用光流时用于运动补偿）
        :param ship_id: 航迹号（用于分目标时序滤波）
        :param distance: 目标距离（米），用于自适应滤波强度
        :param anchor_bottom: 水线搜索 ROI 的锚点（默认检测框底边）
        :param prior_bottom: 船底先验（分割掩膜下沿）。只用于置信度与
            一致性校验，不参与决定搜索区域。
        :return: ``{'top_edge': (y, conf), 'water_edge': (y, conf), 'waterline_roi': (...)}``
        """
        self._frame_counter += 1
        x1, y1, x2, y2 = [int(v) for v in bbox]

        if self.waterline_detector is None:
            return {'top_edge': (y1, 0.0), 'water_edge': (y2, 0.0), 'waterline_roi': None}

        try:
            # 1. 坐标取整
            ship_box = (x1, y1, x2, y2)

            # 2. 调用核心方法探测水线（ROI-B 贴着检测框底边）
            #
            # **只有开了光流法**才把上一帧交给核心方法走光流水线；
            # 关掉光流法时一律走密度塌陷法（基础边缘提取）。
            #
            # 第二十六轮修的 bug：这里以前**无条件**把上一帧传下去，
            # 于是"关掉光流法"这个开关对水线判据其实**完全无效** ——
            # 用户做 A/B/C 三组对照实验时，
            # "启用水线检测 + 不用光流法"那一组跑的还是光流水线，
            # 三组结论自然分不开。现在开关才真正生效。
            prev_for_detect = prev_image if self.use_optical_flow else None
            waterline, waterline_roi, wl_info = self.waterline_detector.process_box(
                image, ship_box, anchor_bottom=anchor_bottom,
                prior_bottom=prior_bottom, prev_frame=prev_for_detect,
                ship_id=ship_id)

            # 3. 光流运动补偿：把上一帧水线推算到当前帧
            flow_shift = 0.0
            flow_predicted_y = None
            if self.use_optical_flow and prev_image is not None:
                try:
                    # 第二十六轮（性能）：光流判据里已经算出了
                    # **全局相机垂直运动** camera_vy（船体带的残差基准），
                    # 它就是这里要的"帧间垂直位移"，直接复用，
                    # 省掉一次额外的稠密光流（整幅图 → 220 ms/次）。
                    camera_vy = (wl_info or {}).get('camera_vy')
                    if camera_vy is not None:
                        flow_shift = float(camera_vy)
                    else:
                        flow_shift = self._estimate_flow_shift(
                            image, prev_image, ship_box,
                            anchor_bottom=anchor_bottom)
                    # ────────────────────────────────────────────────
                    # **第二十九轮（需求2）：航位推算的基准改成
                    # "上一次真实测到的水线"（滤波后的实测位置），
                    # 并且推算值**不再喂回卡尔曼**。**
                    #
                    # 以前基准是 ``ship_histories``（= 卡尔曼的**滤波输出**），
                    # 于是推算值 = 滤波输出 + 位移，
                    # 再把这个推算值当成"测量"喂回卡尔曼 ——
                    # **滤波器的输出被当成观测喂回自己**，构成正反馈：
                    # 滤波值里的误差每一帧都被重新注入一次，
                    # 常速卡尔曼又会把这份持续偏差当成**速度**，
                    # 于是位置一路爬升 —— 这正是用户说的
                    # "Lucas-Kanade 方法下高度在某些时段后**持续走高**"。
                    #
                    # 现在：
                    # ① 基准 = **卡尔曼里只由实测值更新的位置**；
                    # ② 推算值**不进入卡尔曼**（见下面 else 分支），
                    #    因此滤波器只对**真实测量**负责，
                    #    速度状态不会被推算值污染。
                    # ────────────────────────────────────────────────
                    base_y = self._dead_reckoning_base(ship_id)
                    if base_y is not None and abs(flow_shift) < 200:
                        flow_predicted_y = float(base_y) + flow_shift
                except Exception as exc:
                    print(f"[光流] 位移估计失败: {exc}")
                    flow_shift = 0.0
                    flow_predicted_y = None

            # 4. 如果探测成功，应用 EMA 平滑滤波
            if waterline is not None:
                _, y_water_raw, _, _ = waterline

                # 置信度来自**检测自身证据**（塌陷对比度 / 边缘支撑 /
                # 与船底先验的一致性），不再是无条件写死的 0.8；
                # 光流推算一致时加权提高，偏离过大时降低。
                confidence = float(wl_info.get('confidence', 0.0)) if wl_info else 0.0
                if flow_predicted_y is not None:
                    deviation = abs(float(y_water_raw) - flow_predicted_y)
                    # 允许 2 px 的测量误差 + 位移估计本身的抖动
                    if deviation <= 3.0:
                        confidence = min(1.0, confidence * 1.05 + 0.05)
                    elif deviation <= 8.0:
                        confidence = confidence * 0.95
                    else:
                        # 偏离过大：说明光流估计不可靠或水线确实跳了
                        confidence = confidence * 0.6

                # 第二十七轮（需求5）：分目标平滑改用**一维常速卡尔曼滤波**。
                #
                # 原来这里是"EMA + 中位数/MAD 硬剔除"：
                # 既没有速度状态（船体随波起伏的慢漂移被削掉 → 跳变点），
                # 又会在连续离群时把输出**永久冻结**（→ 后面数值不再变化）。
                # 现在由卡尔曼滤波器承担：离群时裁剪新息而不是冻住输出，
                # 测量噪声按置信度与距离自适应。
                smoothed_y = self._apply_kalman_filter(
                    ship_id, y_water_raw, confidence=confidence,
                    distance=distance)
                # 第二十九轮（需求2）：实测重新成功 → 推算值的中位数窗口作废
                # （窗口里混着旧的推算值会让本次输出滞后）
                self.derived_histories.pop(ship_id, None)

                return {
                    'top_edge': (y1, 0.0),
                    'water_edge': (int(smoothed_y), float(confidence)),
                    # 第三十轮（需求2）：**保留亚像素**。
                    #
                    # 卡尔曼的输出本来就是浮点行号，但以前只把
                    # ``int(...)`` 交出去 —— 亚像素信息在这一步被丢掉，
                    # 像素高度于是被量化到"整行"，
                    # 相当于在曲线上叠加了一个 ±0.5 px 的量化噪声
                    # （1 px 对应几厘米，量化噪声就是几厘米）。
                    # 现在把浮点行号一并交出，由测高层决定用不用。
                    'water_edge_float': float(smoothed_y),
                    'waterline_roi': waterline_roi,
                    'flow_shift': flow_shift,
                    'flow_predicted_y': flow_predicted_y,
                    'waterline_confidence': float(confidence),
                    'waterline_profile': (wl_info or {}).get('profile'),
                    'waterline_method': (wl_info or {}).get('method',
                                                             'density_collapse'),
                    # 第二十八轮（需求3）：双判据融合的明细（一致/不一致、
                    # 行数差、是否压在搜索带边界上），供界面如实展示
                    'waterline_fusion': (wl_info or {}).get('fusion'),
                }
            else:
                # 当前帧没探测到水线：若光流能推算出位置，就用它（置信度更低）
                #
                # 第二十九轮（需求2）：**推算值不再喂回卡尔曼**。
                #
                # 以前这里把推算值当成一次"测量"喂进滤波器，
                # 于是滤波器输出 → 推算 → 再喂回滤波器，构成正反馈；
                # 常速卡尔曼把这份持续偏差当成**速度** → 位置一路爬升
                # （"高度持续走高"）。
                #
                # 现在推算值**只作为输出**，另存一份诊断记录，
                # 卡尔曼只接受**真实测量**。推算值的抖动用
                # "最近 3 个推算值取中位数"压掉。
                if flow_predicted_y is not None:
                    # ────────────────────────────────────────────────
                    # **第二十九轮（需求2）：航位推算链要"逐帧推进"。**
                    #
                    # 以前判据失效的那一段，基准恒等于**最后一次实测**
                    # （卡尔曼位置在无测量时不会自己走），
                    # 于是推算值 = 固定基准 + 同一份位移，
                    # 输出在那一段里**冻住不动** ——
                    # 船体明明随波在动，曲线却停在那里，
                    # 于是曲线**先凹下去一段**，判据恢复后再**跳回来**。
                    #
                    # 现在按**实测速度**把卡尔曼的位置逐帧推进
                    # （见 :meth:`_advance_kalman_position`）：
                    # 判据失效期间输出跟着船体一起走，
                    # 恢复时滤波器也已经跟上了，**不会有台阶**。
                    #
                    # 推进量取**实测速度**而不是光流位移 ——
                    # 光流位移量的是"相机升沉"，实测速度量的是
                    # "水线自己的运动"（含船体自身起伏）；
                    # 拿光流位移当水线位移，一旦位移估计带偏，
                    # 推算值就会**一路爬升**（用户说的"持续走高"）。
                    # ────────────────────────────────────────────────
                    propagated = self._advance_kalman_position(ship_id)
                    predicted_y = (propagated if propagated is not None
                                   else flow_predicted_y)
                    smoothed_y = self._record_derived(ship_id, predicted_y)
                    self.ship_histories[ship_id] = smoothed_y
                    self._last_seen[ship_id] = self._frame_counter
                    return {
                        'top_edge': (y1, 0.0),
                        'water_edge': (int(smoothed_y), 0.4),
                        'water_edge_float': float(smoothed_y),
                        'waterline_roi': waterline_roi,
                        'flow_shift': flow_shift,
                        'flow_predicted_y': flow_predicted_y,
                        'waterline_method': 'optical_flow',
                        'waterline_derived': True,
                    }
                # 探测失败、也没有光流推算：**沿用这条航迹上一次采信的水线**。
                #
                # 第二十六轮：以前这里直接退回检测框底边（置信度 0），
                # 检测器会转而采用分割下边缘 —— 于是在"探测成功 / 失败"之间
                # 来回切换，下边缘在两个口径间跳变，时序曲线全是毛刺。
                # 沿用上一次的有效水线，曲线才是连续的。
                last_y = self.ship_histories.get(ship_id) if ship_id > 0 else None
                if last_y is not None:
                    return {
                        'top_edge': (y1, 0.0),
                        'water_edge': (int(last_y), 0.55),
                        'water_edge_float': float(last_y),
                        'waterline_roi': waterline_roi,
                        'flow_shift': flow_shift,
                        'flow_predicted_y': None,
                        'waterline_method': 'held',
                        'waterline_hold': True,
                    }
                return {
                    'top_edge': (y1, 0.0),
                    'water_edge': (int(y2), 0.0),
                    'waterline_roi': waterline_roi,
                    'flow_shift': flow_shift,
                    'flow_predicted_y': None,
                    'waterline_method': None,
                }

        except Exception as e:
            print(f"[水线精化] 异常: {e}")
            return {'top_edge': (y1, 0.0), 'water_edge': (y2, 0.0), 'waterline_roi': None}


    def _prune_histories(self) -> None:
        """
        清理长时间未出现的航迹历史（避免长时间视频下字典无限增长）

        以调用计数 ``_frame_counter`` 为准：超过 ``max_history_age`` 次调用
        没有再出现的航迹，其 EMA 历史直接丢弃。

        第二十六轮：同时清理**原始值历史** ``value_histories`` ——
        以前只清 EMA，原始值历史会随航迹数无限增长（长视频下是内存泄漏）。
        """
        if not self.ship_histories and not self.value_histories \
                and not self.kalman_filters:
            return
        stale = [sid for sid, _last in self._last_seen.items()
                 if self._frame_counter - _last > self.max_history_age]
        for sid in stale:
            self.ship_histories.pop(sid, None)
            self._last_seen.pop(sid, None)
            self.value_histories.pop(sid, None)
            # 第二十七轮：卡尔曼滤波器同样要按航迹回收（否则长视频下累积）
            self.kalman_filters.pop(sid, None)
            # 第二十八轮：新息历史同样要按航迹回收
            self.residual_histories.pop(sid, None)
            # 第二十九轮：推算值历史同样要按航迹回收
            self.derived_histories.pop(sid, None)
            # 第三十二轮：预热缓冲同样要按航迹回收
            self.kalman_warmup.pop(sid, None)

    # ------------------------------------------------------------------
    def _dead_reckoning_base(self, ship_id):
        """
        取这条航迹做"航位推算"时用的**基准水线行号**（第二十九轮需求2）

        航位推算 = 基准 + 帧间垂直位移。

        基准必须是**由真实测量算出来的位置**，而且**不能包含推算值**：

        * 以前基准取 ``ship_histories``（滤波输出），而滤波输出又被
          推算值污染过 —— 推算值当"测量"喂回滤波器，
          滤波器的输出被当成观测喂回自己（**正反馈**），
          常速卡尔曼把这份持续偏差当成**速度**，
          位置一路爬升 —— 用户说的"高度在某些时段后**持续走高**"。
        * 现在基准取**卡尔曼滤波器的位置量**：由于第二十九轮把推算值
          从卡尔曼的输入里彻底摘掉，这个位置量**只由真实测量驱动**，
          因此是干净、平滑的实测位置。

        没有卡尔曼状态时（刚建轨、还没测到过）退回"上一次实测原值"。

        判据失效的那一段里，基准会**按实测速度逐帧推进**
        （见 :meth:`_advance_kalman_position`），
        因此推算值是**连续推进**的一条，
        不会冻在最后一次实测上 —— 这正是曲线
        "先凹一段、再跳回来"的成因。

        :param ship_id: 航迹号（<= 0 或没有实测记录时返回 None）
        :return: 基准水线行号（float）或 None
        """
        if ship_id is None or ship_id <= 0:
            return None
        kf = self.kalman_filters.get(ship_id)
        if kf is not None and getattr(kf, 'initialized', False):
            try:
                return float(kf.position)
            except (AttributeError, TypeError, ValueError):
                pass
        hist = self.value_histories.get(ship_id)
        if not hist:
            return None
        try:
            return float(hist[-1])
        except (IndexError, TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    def _record_derived(self, ship_id, value):
        """
        记录一个**航位推算值**并返回它的稳健输出（第二十九轮需求2）

        推算值**不进卡尔曼**（否则正反馈 → 位置爬升），
        但它会一帧一帧地抖（帧间位移估计本身有噪声），
        因此用"最近 3 个推算值取中位数"压抖。

        :param ship_id: 航迹号
        :param value: 本次推算出的水线行号
        :return: 稳健后的推算值（float）
        """
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0
        hist = self.derived_histories.get(ship_id)
        if hist is None:
            hist = deque(maxlen=self.value_history_size)
            self.derived_histories[ship_id] = hist
        hist.append(value)
        recent = list(hist)[-3:]
        return float(np.median(recent))

    # ------------------------------------------------------------------
    def _advance_kalman_position(self, ship_id):
        """航位推算：按**实测速度**把卡尔曼的位置向前推一帧（第二十九轮需求2）

        判据失效、改用光流推算的那些帧会调用它：

        * 推进量取**卡尔曼的速度状态** —— 也就是这条水线**实测出来的**
          运动速度（含相机升沉 + 船体自身起伏），
          **不是**光流估出来的位移。后者是"相机的运动"，
          两者不是一回事；早期版本拿光流位移当水线位移用，
          一旦位移估计带偏（系统偏差），推算值就会**一路爬升** ——
          正是用户说的"高度在某些时段后持续走高"。
        * **只推进位置**，速度状态保持不变（速度只由真实测量决定）；
        * 不产生新息、不写实测历史 ——
          所以这条推算**不会**变成"新的测量"，
          不会重新引入"推算值当观测喂回滤波器"的正反馈；
        * 推算的不确定性会累加（位置方差变大），
          判据恢复后滤波器更容易被实测拉回。

        :param ship_id: 航迹号
        :return: 推进后的位置（float）；没有卡尔曼状态时返回 None
        """
        if ship_id is None or ship_id <= 0:
            return None
        kf = self.kalman_filters.get(ship_id)
        if kf is None or not getattr(kf, 'initialized', False):
            return None
        try:
            return float(kf.advance(float(kf.velocity)))
        except Exception as exc:  # pragma: no cover - 防御性
            print(f"[光流] 航位推算推进位置失败: {exc}")
            return None

    def _residual_sigma(self, ship_id) -> float:
        """
        估计这条航迹的**测量噪声水平**（像素）

        用最近若干帧**新息**（测量值 − 预测值）的稳健离散度：
        σ̂ = 1.4826 · MAD。

        样本不足时返回参考值 ``kalman_ref_sigma``（3 px），
        即"先按常规噪声处理，攒够样本再自适应"。

        :param ship_id: 航迹号
        :return: 噪声标准差（像素）
        """
        hist = self.residual_histories.get(ship_id)
        if hist is None or len(hist) < 4:
            return float(self.kalman_ref_sigma)
        arr = np.asarray(list(hist), dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        return float(max(1.4826 * mad, 0.5))

    def _apply_kalman_filter(self, ship_id, current_y, confidence=1.0,
                             distance=None):
        """一维常速卡尔曼滤波（第二十七轮需求5，取代原来的 EMA + 硬剔除）

        与原实现的差别（都是冲着用户的两个症状去的）：

        * "只有前几个样本高度数值在变，后面就不变" ——
          原实现在判为离群时**既不改历史也不改滤波值**，
          连续几帧离群后输出就永久冻结。
          现在用卡尔曼：新息被**裁剪**在门限内（而不是冻住输出），
          连续超限时门限自动放宽，滤波器总能重新同步，
          **任何情况下都不会永久冻结**。
        * "Lucas-Kanade 方法中会有跳变点" ——
          原来只有位置的 EMA，没有**速度状态**，
          船体随波起伏的慢漂移被当成噪声削掉，补偿性跳动却留在曲线上。
          现在是常速模型，慢漂移由速度状态承担，曲线更平。

        第二十八轮（需求3）再加两层：

        * **测量噪声与门限按实测离散度自适应**（见 :meth:`_residual_sigma`）；
        * **单帧尖刺钳位**：偏离预测超过 ``spike_clamp_px`` 的单帧值
          被**拉回**合理带内（不是丢弃），因此既不会形成跳变，
          也不会像"丢弃"那样让输出冻住。

        第二十九轮（需求2）再加两层：

        * **航位推算值不再进入滤波器**：推算值（"基准 + 帧间位移"）
          现在**只作为输出**，不作为"测量"喂进来，
          所以本方法**只会收到真实测量**，
          实测历史（:attr:`value_histories`）里也只有真实测量。
          以前推算值被当成测量喂回滤波器，
          滤波器的输出又成了下一帧推算的基准 ——
          **正反馈**，常速卡尔曼把持续偏差当成速度 → 位置一路爬升
          （"高度持续走高"）。

        测量噪声 ``R`` 按**置信度**自适应：置信度低 → R 大 → 更不信任这一帧；
        再叠加距离因子（越远抖动越大 → R 越大 → 滤波更强）。

        :param ship_id: 航迹号（<= 0 表示不跟踪，直接返回原值）
        :param current_y: 本次测得的水线行号
        :param confidence: 本次检测的置信度（0~1）
        :param distance: 目标距离（米），用于按距离调整滤波强度
        :return: 滤波后的水线行号
        """
        if ship_id <= 0:
            return float(current_y)

        kf = self.kalman_filters.get(ship_id)
        if kf is None:
            kf = ScalarKalmanFilter(
                process_var=self.kalman_process_var,
                meas_var=self.kalman_meas_var,
                gate_px=self.kalman_gate_px,
            )
            self.kalman_filters[ship_id] = kf

        # ---- 第三十二轮：起始段的**预热** ------------------------------
        #
        # 卡尔曼的第一次测量会**原样**成为初始位置（不做平滑），
        # 而第一帧恰恰是最不稳的一帧（刚建轨、框还在收敛）。
        # 一旦这一帧的水线偏了几像素，整段起始区的高度都建立在这个偏差上。
        # 现在先攒够 kalman_warmup_samples 个测量，用**中位数**作为初始位置。
        #
        # 注意：预热期间**照常记账**（实测历史、航迹当前水线），
        # 只是**不把测量喂给卡尔曼** —— 否则这条航迹在预热期就没有
        # 任何实测记录，航位推算的基准也会跟着丢。
        warm = self.kalman_warmup.get(ship_id)
        if warm is None:
            warm = deque(maxlen=max(1, int(self.kalman_warmup_samples)))
            self.kalman_warmup[ship_id] = warm
        record_value = float(current_y)
        if not getattr(kf, 'initialized', False):
            warm.append(record_value)
            if len(warm) < warm.maxlen:
                # 还没攒够：先不喂卡尔曼（免得第一个原始值成为"真值"），
                # 输出用已攒样本的中位数顶上 —— 比单帧原值稳。
                hist = self.value_histories.get(ship_id)
                if hist is None:
                    hist = deque(maxlen=self.value_history_size)
                    self.value_histories[ship_id] = hist
                hist.append(record_value)
                median = float(np.median(list(warm)))
                self.ship_histories[ship_id] = median
                return median
            # 攒够了：用中位数作为卡尔曼的初始位置
            current_y = float(np.median(list(warm)))
            warm.clear()

        # 置信度越低越不信任；距离越远抖动越大 → R 越大
        conf = float(confidence)
        if conf <= 0.0:
            conf = 0.05

        # ---- 自适应：按实测新息离散度缩放测量噪声与门限 ---------------
        #
        # 第二十九轮（需求2）：离散度对 R 的影响**设上限**。
        #
        # 以前 ``meas_var *= (sigma / ref)`` 是**无上限**的：
        # 抖动一段之后 σ̂ 涨到 9 → R 涨到基准的 3 倍 →
        # 卡尔曼"不信"测量了 → 输出**落后于真实值**（曲线看上去"走低了一段"）；
        # 等抖动结束 σ̂ 塌回 0.5 → R 缩回去 → 输出又**追上来**（"然后回来"）。
        # 用户看到的正是这条"先走低、然后回来"的凹坑。
        #
        # 现在把 σ̂ 的影响封顶在 ``kalman_sigma_gain_cap`` 倍：
        # 抖动时 R 适度变大（少信一点），但**不至于把输出甩在后面**；
        # 同时新息统计改用**钳位前**的偏差（见下），
        # 免得钳位把真实噪声"藏起来"，σ̂ 越估越小 → R 越缩越小 → 越信噪声。
        sigma = self._residual_sigma(ship_id)
        meas_var = self.kalman_meas_var / max(conf, 0.05)
        sigma_gain = min(sigma / max(self.kalman_ref_sigma, 1e-6),
                         self.kalman_sigma_gain_cap)
        meas_var *= sigma_gain
        if distance:
            far = min(max((float(distance) - 1000.0) / 4000.0, 0.0), 1.0)
            meas_var *= (1.0 + far)
        meas_var = float(min(max(meas_var, self.kalman_min_meas_var),
                             self.kalman_max_meas_var))
        gate = float(min(max(self.kalman_gate_px, 3.0 * sigma),
                         self.kalman_max_gate_px))
        kf.set_gate_px(gate)

        # ---- 单帧尖刺钳位（拉回，而不是丢弃）---------------------------
        measured = float(current_y)
        raw_deviation = 0.0
        if kf.initialized:
            pred = float(kf.position)
            limit = max(float(self.spike_clamp_px), 3.0 * sigma)
            dev = measured - pred
            # 钳位**之前**的真实偏差：新息统计要用它，
            # 否则被钳掉的大偏差就"消失"了，噪声水平被低估。
            raw_deviation = float(dev)
            if abs(dev) > limit:
                measured = pred + math.copysign(limit, dev)
                self.spike_count += 1

        result = kf.update(measured, meas_var=meas_var)
        value = float(result['value'])

        # 新息历史（下一帧自适应估计用）
        resid = self.residual_histories.get(ship_id)
        if resid is None:
            resid = deque(maxlen=self.residual_history_size)
            self.residual_histories[ship_id] = resid
        # 用**钳位前**的偏差：新息本身是相对"预测值"的偏差，
        # 钳位后的偏差恒等于门限，反而把噪声水平抹平了。
        innovation = float(result.get('innovation', 0.0))
        if abs(raw_deviation) > abs(innovation):
            innovation = raw_deviation
        resid.append(innovation)

        # 原始值历史仍然保留（诊断 / 界面展示用）
        #
        # 第二十九轮（需求2）：这里**只写真实测量** ——
        # 航位推算值不再经过本方法（见 :meth:`_record_derived`），
        # 因此实测历史里不会混进推算值，
        # 推算基准（:meth:`_dead_reckoning_base`）也就保持干净。
        hist = self.value_histories.get(ship_id)
        if hist is None:
            hist = deque(maxlen=self.value_history_size)
            self.value_histories[ship_id] = hist
        # 预热期记的是**原始测量**，正常期记的是本次采用的测量值
        hist.append(record_value)

        # ``ship_histories`` 的语义不变：**该航迹当前采信的水线位置**
        # （运动补偿推算与"沿用上次有效水线"的回退路径都读它）
        self.ship_histories[ship_id] = value
        self._last_seen[ship_id] = self._frame_counter
        if result.get('clipped'):
            self._last_rejected += 1
        self._prune_histories()
        return value


def refine_ship_edges_optical_flow(image, prev_image, bbox, flow=None,
                                    model=None, ship_id=-1, distance=1000.0,
                                    method='fb'):
    """
    使用光流法优化船舶边缘（对外便捷接口）

    这是一个**一次性**调用：内部自建提取器，因此没有跨帧的 EMA 历史，
    只适合单次测量。连续视频测量请直接使用 :class:`ShipEdgeExtractor`，
    由 detector 持有同一个实例，才能用到逐目标的时序滤波。

    :param image: 当前帧（BGR）
    :param prev_image: 上一帧（用于光流运动补偿）
    :param bbox: 船舶框 (x1, y1, x2, y2)
    :param flow: 预计算的稠密光流（可选；None 时内部自行计算）
    :param model: YOLO 模型实例或权重路径（可选；不传则只能返回框底位置）
    :param ship_id: 航迹号
    :param distance: 目标距离（米）
    :param method: 光流方法 ``'fb'`` / ``'lk'``
    :return: ``{'top_edge': (y, conf), 'water_edge': (y, conf), 'waterline_roi': (...)}``
    """
    extractor = ShipEdgeExtractor(use_optical_flow=True)
    extractor.set_method(method)
    if model is not None:
        extractor.set_shared_model(model)
    result = extractor.extract_refined_edges(image, bbox, prev_image,
                                             ship_id=ship_id, distance=distance)
    if flow is not None:
        # 调用方自带了光流场：直接用它算帧间垂直位移，替换内部估计
        y1 = int(bbox[1])
        y2 = int(bbox[3])
        mid_y = (y1 + y2) // 2
        shift = 0.0
        if extractor.waterline_detector is not None:
            shift = extractor.waterline_detector.flow_vertical_displacement(
                flow, int(bbox[0]), int(bbox[2]), mid_y)
        result['flow_shift'] = shift
    return result


# ============================================================================
# main函数
# ============================================================================
def main(argv=None):
    """
    水线检测的命令行自测入口

    用法::

        python -m Core.waterline.optical_flow <视频路径> [--model 权重路径] [--no-show]

    会输出带水线标注的视频 ``ship_waterline_detection.mp4``，
    并打印水线位置统计（均值、波动、检出率）。
    """
    import argparse
    import os
    import sys

    parser = argparse.ArgumentParser(description="船舶水线检测自测")
    parser.add_argument("video", help="输入视频路径")
    parser.add_argument("--model", default=None,
                        help="YOLO 检测权重路径（默认自动在 models/ 下搜索）")
    parser.add_argument("--output", default="ship_waterline_detection.mp4",
                        help="输出视频路径")
    parser.add_argument("--no-show", action="store_true",
                        help="不弹出预览窗口（无 GUI 环境用）")
    args = parser.parse_args(argv)

    video_path = args.video
    if not os.path.exists(video_path):
        print(f"错误：视频文件不存在: {video_path}")
        return 1

    # 模型路径：命令行优先，其次 models/ 下的权重
    model_path = args.model
    if model_path is None:
        from ..utils.app_paths import list_model_files
        candidates = list_model_files()
        if candidates:
            model_path = candidates[0][1]
        else:
            print("错误：models/ 目录下没有可用的检测权重，请用 --model 指定")
            return 1
    if not os.path.exists(model_path):
        print(f"错误：模型文件不存在: {model_path}")
        return 1

    # 加载YOLO模型
    print("加载YOLO模型...")
    model = YOLO(model_path)

    # 初始化水线检测器（共享同一个模型实例，避免重复加载权重）
    detector = ShipWaterlineDetector(model)

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件: {video_path}")
        return 1

    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"视频信息：{total_frames} 帧，{fps} fps，{frame_width}x{frame_height}")

    # 创建输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))

    frame_count = 0
    waterline_positions = []
    frame_numbers = []

    print("开始处理视频，按 'q' 键退出...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # YOLO预测
        results = model.predict(frame, verbose=False)

        # 检测水线
        waterline, waterline_search_roi, detections, ship_box = detector.process_frame(frame, results)

        # 绘制结果
        result_frame = frame.copy()

        # 1. 绘制YOLO检测框（半透明填充）统一改为2像素
        #
        # 颜色用低饱和的工程色（原来的纯绿 (0,255,0) 在海面实景上非常刺眼）
        demo_ship_color = (95, 190, 95)     # BGR 低饱和绿
        demo_roi_color = (215, 120, 60)     # BGR 低饱和蓝
        demo_water_color = (70, 70, 205)    # BGR 低饱和红
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # 半透明填充
            overlay = result_frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), demo_ship_color, -1)
            cv2.addWeighted(overlay, 0.15, result_frame, 0.85, 0, result_frame)

            # 边框 2像素
            cv2.rectangle(result_frame, (x1, y1), (x2, y2), demo_ship_color, 2)

            # 标签背景
            label = f"SHIP {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_y = y1 - 10
            if label_y - 20 < 0:
                label_y = y2 + 25

            cv2.rectangle(result_frame, (x1, label_y - 20), (x1 + label_size[0] + 10, label_y), demo_ship_color, -1)
            cv2.putText(result_frame, label, (x1 + 5, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)

        # 2. 绘制水线搜索ROI区域（蓝色虚线框 2像素）
        if waterline_search_roi is not None:
            x1, y1, x2, y2 = waterline_search_roi
            detector.draw_dashed_rectangle(result_frame, x1, y1, x2, y2,
                                           demo_roi_color, 2, 15)
            cv2.putText(result_frame, "Waterline ROI", (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, demo_roi_color, 2)

        # 3. 绘制水线（红色 2像素）
        if waterline is not None:
            x1, y1, x2, y2 = waterline
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            waterline_positions.append(y1)
            frame_numbers.append(frame_count)

            # 绘制红色水线 2像素
            cv2.line(result_frame, (x1, y1), (x2, y2), demo_water_color, 2)

            # 水线标签
            label = f"WATERLINE Y:{y1}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            label_x = min(x2 + 30, frame_width - label_size[0] - 20)
            label_y = y1 - 15

            if label_y < 25:
                label_y = y1 + 25
            if label_x + label_size[0] > frame_width - 20:
                label_x = max(10, frame_width - label_size[0] - 20)

            # 标签背景
            cv2.rectangle(result_frame, (label_x, label_y - 20),
                          (label_x + label_size[0] + 10, label_y),
                          demo_water_color, -1)
            cv2.putText(result_frame, label, (label_x + 5, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2)

            # ✅ 只从水线最右端(x2, y2)引出红色箭头
            arrow_start = (x2, y2)
            if label_x > x2:
                arrow_end_x = label_x - 10
            else:
                arrow_end_x = label_x + label_size[0] + 10
            arrow_end = (arrow_end_x, label_y - 12)

            detector.draw_arrow(result_frame, arrow_start, arrow_end,
                                demo_water_color, 2, 0.3)

            # 水线端点
            cv2.circle(result_frame, (x1, y1), 4, (0, 0, 255), -1)
            cv2.circle(result_frame, (x2, y2), 4, (0, 0, 255), -1)

        out.write(result_frame)

        if not args.no_show:
            cv2.imshow('Ship Waterline Detection', result_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    # 绘制水线变化曲线（matplotlib 只在这里按需引入）
    if waterline_positions:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        plt.plot(frame_numbers, waterline_positions, 'b-', linewidth=1.5, alpha=0.7)
        if len(waterline_positions) > 10:
            from scipy import signal
            window = min(11, len(waterline_positions))
            if window % 2 == 0:
                window += 1
            if window >= 3:
                smoothed = signal.savgol_filter(waterline_positions, window, 3)
                plt.plot(frame_numbers, smoothed, 'r-', linewidth=2, label='Smoothed')
        plt.xlabel('Frame Number')
        plt.ylabel('Waterline Y Position (pixels)')
        plt.title('Waterline Position Over Time')
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.hist(waterline_positions, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Waterline Y Position (pixels)')
        plt.ylabel('Frequency')
        plt.title('Waterline Position Distribution')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('waterline_analysis.png', dpi=300)
        plt.close()

        print(f"\n统计结果：")
        print(f"平均水线位置：{np.mean(waterline_positions):.1f} 像素")
        print(f"水线波动：±{np.std(waterline_positions):.1f} 像素")
        print(
            f"检测成功率：{len(waterline_positions)}/{frame_count} = {len(waterline_positions) / frame_count * 100:.1f}%")

    print("\n处理完成！")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main() or 0)
