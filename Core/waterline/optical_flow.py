import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque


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
        self.waterline_roi_height = 45          # 水线搜索区域高度（像素）
        self.waterline_roi_up_offset = 30       # 从检测框底边向上扩展（像素）
        self.waterline_roi_down_offset = 15     # 从检测框底边向下扩展（像素）
        self.waterline_roi_x_expand = 10        # 水平方向额外扩展（像素）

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
        self.flow_sustain_rows = 3     # 水面湍动必须持续的��数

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

    def get_waterline_search_roi(self, ship_box, frame_shape, anchor_bottom=None):
        """
        创建水线搜索 ROI（**ROI-B：检测框下方的窄带**）

        第十一轮的需求："应该是两个 ROI 呀？…一个适用于检测框下方上下
        扩展一定范围，这样可以减少水线检测的区域，提升精度"。

        ROI 以**检测框底边**为锚点，向上下各扩展一段（上 30 / 下 15），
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

        判据（相干 / 湍动分离）：

        1. 在 ROI-B（检测框底边上下 30/15 px）**外扩上下文**的范围内算稠密
           Farneback 流场；
        2. 逐行统计垂直位移 ``vy`` 的**行内离散度** ``turb[y]``（IQR）：
           船体是刚体、整块一起动 → 行内一致 → ``turb`` 很小；
           水面有波浪 → 行内不一致 → ``turb`` 明显更大；
        3. 先扣除**全局相机垂直运动**（船体带内 ``vy`` 的整体中位数），
           得到残差流，隔离出"水面相对船体的运动"；
        4. 水线 = 自上而下**第一处**"相干带 → 湍动带"的交界，
           交界行做线性插值取亚像素；
        5. 置信度 = 湍动对比度 + 湍动带厚度 + 与船底先验的一致性。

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
        resid = vy - camera_vy

        # ---- 逐行湍动度（残差垂直位移的行内 IQR）--------------------
        q75 = np.percentile(resid, 75, axis=1)
        q25 = np.percentile(resid, 25, axis=1)
        turb = np.maximum(q75 - q25, 0.0)

        # ---- 相干基线：船体带的湍动水平 ------------------------------
        hull_turb = turb[hull_lo:hull_hi]
        if hull_turb.size == 0:
            return None
        base = float(np.percentile(hull_turb, 30))

        # ---- 水面湍动水平 ---------------------------------------------
        #
        # ROI 下方那一段是"纯水面"，它的湍动中位数就是判据的**参照尺度**。
        #
        # 阈值必须**相对**这个尺度，不能写死成绝对像素数：
        #   · 绝对阈值在平静水面（湍动 0.1 px）时会永远判不出来；
        #   · 绝对阈值在涌浪（湍动 5 px）时会早早就触发，定位到水面之上。
        # 相对阈值（默认水面的 5%）刚好落在"湍动刚开始出现"的位置，
        # 那就是船-水的交界。
        w_lo = max(0, min(ch, ry2 - cy1))
        w_hi = max(w_lo + 1, min(ch, w_lo + 30))
        water_rows = turb[w_lo:w_hi]
        if water_rows.size:
            water_level = float(np.median(water_rows))
        else:
            water_level = float(np.max(turb)) if turb.size else 0.0

        thr = max(self.flow_turb_k * base,
                  self.flow_turb_rel * water_level,
                  self.flow_turb_floor)

        # ---- 找"相干 → 湍动"的交界 ----------------------------------
        coherent = turb <= thr
        cross = None
        run = 0
        for r in range(ch):
            if coherent[r]:
                run += 1
                continue
            if run >= self.flow_min_body_rows:
                cross = r
                break
            run = 0
        if cross is None or cross <= 0:
            return None

        # 湍动必须持续（否则只是船体内部的一条纹理）
        tail = turb[cross + 1: cross + 1 + self.flow_sustain_rows]
        if tail.size < self.flow_sustain_rows or float(np.mean(tail)) <= thr:
            return None

        # ---- 亚像素位置（交界行线性插值）-----------------------------
        t_prev = float(turb[cross - 1])
        t_cur = float(turb[cross])
        if t_cur > t_prev:
            frac = float(min(max((thr - t_prev) / (t_cur - t_prev), 0.0), 1.0))
        else:
            frac = 0.0
        sub_row = (cross - 1) + frac
        y_global = cy1 + sub_row

        # ---- 置信度 ----------------------------------------------------
        #
        # 四个分量，各自有独立证据：
        #   c_body     框底以上的船体带是不是**整片相干**（是刚体的证据）
        #   c_water    框底以下是不是**整片湍动**（那里确实是水的证据）
        #   c_contrast 交界处湍动**跳变**有多陡（边界清晰度的证据）
        #   c_prior    与船底先验是否一致（外部校验）
        c_body = 1.0
        if hull_turb.size:
            c_body = float(np.mean(hull_turb <= thr))
        c_water = 1.0
        if water_rows.size:
            c_water = float(np.mean(water_rows > thr))
        c_contrast = float(min(max((t_cur - t_prev) / max(t_cur, 1e-6), 0.0), 1.0))
        c_support = float(min(max(float(np.mean(tail)) / max(thr * 2.0, 1e-6),
                                  0.0), 1.0))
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
            'profile': {
                'method': 'optical_flow',
                'turbulence': turb,
                'base': base,
                'water_level': water_level,
                'threshold': thr,
                'cross_row': cross,
                'sub_row': sub_row,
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
                    prev_frame=None):
        """
        核心方法：针对指定的船舶框进行水线提取（不运行独立YOLO）

        :param frame: 当前帧
        :param ship_box: 船舶框 (x1, y1, x2, y2)
        :param anchor_bottom: 水线搜索 ROI 的锚点（默认检测框底边）
        :param prior_bottom: 船底先验（分割掩膜下沿）。只用于**置信度**
            与一致性校验，不参与决定搜索区域。
        :param prev_frame: 上一帧。给了就**先走光流水线**（视频链路的主判据），
            光流判不出来才回退到密度塌陷法（图片链路只能走密度法）。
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

                # 水线检测：**光流优先，密度法回退**
                #
                # 交付需求"水线检测用光流法"：只要有真正的上一帧，
                # 就先走光流水线（相干/湍动分离）；光流判不出来
                # （纯色画面、镜头没动、水面太平）再回退到密度塌陷法，
                # 并在结果里**标明用的是哪一种**，不假装两者等价。
                info = None
                if prev_frame is not None:
                    try:
                        info = self.detect_waterline_by_flow(
                            _to_gray(prev_frame), _to_gray(frame),
                            waterline_search_roi, frame.shape[1],
                            prior_row=prior_bottom,
                            anchor_row=anchor_bottom)
                    except Exception as exc:
                        print(f"[光流水线] 异常，回退密度法: {exc}")
                        info = None
                if info is None:
                    info = self.detect_waterline_detailed(
                        search_roi_frame, waterline_search_roi, frame.shape[1],
                        prior_row=prior_bottom)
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
    
    def _estimate_flow_shift(self, image, prev_image, ship_box):
        """
        估计船体/水面在两帧之间的**垂直位移**（像素）

        :param image: 当前帧
        :param prev_image: 上一帧
        :param ship_box: 船舶框 (x1, y1, x2, y2)
        :return: 垂直位移（float，正值表示整体向下移动）；无法估计时返回 0.0
        """
        if prev_image is None or image is None:
            return 0.0
        if prev_image.shape[:2] != image.shape[:2]:
            return 0.0

        prev_gray = _to_gray(prev_image)
        curr_gray = _to_gray(image)
        if prev_gray is None or curr_gray is None:
            return 0.0

        x1, y1, x2, y2 = ship_box
        img_h, img_w = prev_gray.shape[:2]

        if self.flow_method == 'lk':
            # 稀疏光流：在船体范围内取特征点，跟踪它们的垂直位移
            band_y1 = max(0, min(int(y1), img_h - 1))
            band_y2 = max(band_y1 + 1, min(int(y2), img_h))
            band_x1 = max(0, min(int(x1), img_w - 1))
            band_x2 = max(band_x1 + 1, min(int(x2), img_w))
            band = prev_gray[band_y1:band_y2, band_x1:band_x2]
            if band.size == 0:
                return 0.0
            pts = cv2.goodFeaturesToTrack(band, maxCorners=120,
                                          qualityLevel=0.01, minDistance=10,
                                          blockSize=7)
            if pts is None or len(pts) == 0:
                return 0.0
            pts = pts.copy()
            pts[:, 0] += band_x1
            pts[:, 1] += band_y1

            status, _err, flow_pts = self.waterline_detector.compute_optical_flow_lk(
                prev_gray, curr_gray, pts
            )
            if status is None or flow_pts is None:
                return 0.0
            ok = status.astype(bool)
            if np.count_nonzero(ok) < 5:
                return 0.0
            dy = flow_pts[ok, 1] - pts[ok, 1]
            dy = dy[np.isfinite(dy)]
            if dy.size == 0:
                return 0.0
            return float(np.median(dy))

        # Farneback 稠密光流：取船体水平中线上的垂直位移中位数
        flow = self.waterline_detector.compute_optical_flow(prev_gray, curr_gray)
        if flow is None:
            return 0.0
        mid_y = (int(y1) + int(y2)) // 2
        return self.waterline_detector.flow_vertical_displacement(flow, x1, x2, mid_y)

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
            # 有上一帧 → 光流水线；没有 → 密度塌陷法（图片链路）。
            waterline, waterline_roi, wl_info = self.waterline_detector.process_box(
                image, ship_box, anchor_bottom=anchor_bottom,
                prior_bottom=prior_bottom, prev_frame=prev_image)

            # 3. 光流运动补偿：把上一帧水线推算到当前帧
            flow_shift = 0.0
            flow_predicted_y = None
            if self.use_optical_flow and prev_image is not None:
                try:
                    flow_shift = self._estimate_flow_shift(image, prev_image, ship_box)
                    last_y = self.ship_histories.get(ship_id) if ship_id > 0 else None
                    if last_y is not None and abs(flow_shift) < 200:
                        flow_predicted_y = float(last_y) + flow_shift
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

                # 计算动态平滑系数 alpha (距离越远，波动越敏感，滤波需越强)
                # 针对 1000m-5000m 范围进行智能调节
                base_alpha = 0.25
                if distance > 4000: base_alpha = 0.05
                elif distance > 3000: base_alpha = 0.08
                elif distance > 2000: base_alpha = 0.12
                elif distance > 1000: base_alpha = 0.18

                # 应用分目标平滑
                smoothed_y = self._apply_ema_filter(ship_id, y_water_raw, base_alpha)

                return {
                    'top_edge': (y1, 0.0),
                    'water_edge': (int(smoothed_y), float(confidence)),
                    'waterline_roi': waterline_roi,
                    'flow_shift': flow_shift,
                    'flow_predicted_y': flow_predicted_y,
                    'waterline_confidence': float(confidence),
                    'waterline_profile': (wl_info or {}).get('profile'),
                    'waterline_method': (wl_info or {}).get('method',
                                                             'density_collapse'),
                }
            else:
                # 当前帧没探测到水线：若光流能推算出位置，就用它（置信度更低）
                if flow_predicted_y is not None:
                    smoothed_y = self._apply_ema_filter(ship_id, flow_predicted_y, 0.15)
                    return {
                        'top_edge': (y1, 0.0),
                        'water_edge': (int(smoothed_y), 0.4),
                        'waterline_roi': waterline_roi,
                        'flow_shift': flow_shift,
                        'flow_predicted_y': flow_predicted_y,
                        'waterline_method': 'optical_flow',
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
        """
        if not self.ship_histories:
            return
        stale = [sid for sid, _last in self._last_seen.items()
                 if self._frame_counter - _last > self.max_history_age]
        for sid in stale:
            self.ship_histories.pop(sid, None)
            self._last_seen.pop(sid, None)

    def _apply_ema_filter(self, ship_id, current_y, alpha):
        """指数加权移动平均滤波器 + 离群值抑制"""
        if ship_id <= 0:
            return current_y
            
        if ship_id not in self.ship_histories:
            self.ship_histories[ship_id] = float(current_y)
            self._last_seen[ship_id] = self._frame_counter
            self._prune_histories()
            return current_y
            
        last_y = self.ship_histories[ship_id]
        
        # ── 关键：增加离群值过滤 ──
        # 如果单帧坐标跳变超过了 12 像素 (在 3km 外这通常是不合理的海浪或伪影)
        if abs(current_y - last_y) > 12:
            # 缓慢向新数值靠拢，而不是直接采纳
            alpha = alpha * 0.3
            
        smoothed_y = alpha * current_y + (1 - alpha) * last_y
        self.ship_histories[ship_id] = smoothed_y
        self._last_seen[ship_id] = self._frame_counter
        return smoothed_y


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
