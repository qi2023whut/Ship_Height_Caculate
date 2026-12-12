# Core/segmentation/sft.py
"""
空间特征变换（Spatial Feature Transform, SFT）

交底书步骤 F1 中，Mask R-CNN 的特征图要由 HED 边缘先验来调制，
这就是 SFT 干的事。原始论文（Song et al., Fast Image Segmentation, ICCV 2019）：
SFT 用一个"方向场"（direction field）作为条件，产生逐位置的调制系数 γ(x)、β(x)，
对特征图做 f'(x) = γ(x)·f(x) + β(x)。

工程说明：
仓库里没有训练好的 SFT 权重，所以这里实现**无权重版**：
- 保留 SFT 的核心语义（方向场 → 逐位置调制 → 联合双边滤波）
- 用可解释的解析式给出 γ/β（由方向场梯度强度导出）
- 数值全部用 numpy 实现，不引入 torch 依赖

这样在有/无权重两种情况下，接口与行为都是一致的：
有权重时把 γ/β 换成网络输出即可，其余流程不变。
"""
import cv2
import numpy as np
from typing import Optional, Tuple


class SpatialFeatureTransform:
    """
    空间特征变换模块（无权重解析版）

    :param num_features: 特征图通道数（用于生成方向场）
    :param gamma_sigma: 联合双边滤波的空间高斯半径（像素）
    :param beta_sigma:  方向场相似度的高斯宽度
    :param eps: 数值保护
    :param max_side: 参与计算的最大边长（像素）。
                     联合双边滤波的复杂度是 O(N·(2r+1)²)，
                     直接在 1920×1080 上做要 **50 秒以上**，
                     检测链路根本用不了。SFT 本身是平滑/调制运算，
                     在缩放后的图上做再放大回原尺寸，视觉效果几乎一致。
    """

    def __init__(self,
                 num_features: int = 1,
                 gamma_sigma: float = 5.0,
                 beta_sigma: float = 0.1,
                 eps: float = 1e-6,
                 max_side: int = 640,
                 use_direction: bool = True):
        self.num_features = num_features
        self.gamma_sigma = max(float(gamma_sigma), 0.5)
        self.beta_sigma = max(float(beta_sigma), 1e-3)
        self.eps = eps
        self.max_side = int(max_side) if max_side else 0
        # False = 不用方向场：联合双边滤波退化成普通高斯模糊（快 ~30 倍）
        self.use_direction = bool(use_direction)

    # ------------------------------------------------------------------
    def compute_direction_field(self, feature_map: np.ndarray) -> np.ndarray:
        """
        由特征图计算方向场

        方向场 = 归一化后的特征梯度（指向"特征变化最快"的方向），
        它编码了轮廓的走向，是 SFT 调制的条件量。

        :param feature_map: 特征图 (H, W) 或 (H, W, C)
        :return: 方向场 (H, W, 2)，每点 (dx, dy)，单位长度
        """
        if feature_map is None or feature_map.size == 0:
            return np.zeros((0, 0, 2), dtype=np.float32)

        f = feature_map
        if f.ndim == 3:
            f = f.mean(axis=2)
        f = f.astype(np.float32)

        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)

        mag = np.sqrt(gx * gx + gy * gy)
        norm = np.maximum(mag, self.eps)
        dx = gx / norm
        dy = gy / norm

        # 梯度幅值为 0 的位置（平坦区）方向无意义，置零
        flat = mag < 1e-6
        dx[flat] = 0.0
        dy[flat] = 0.0

        return np.stack([dx, dy], axis=-1).astype(np.float32)

    # ------------------------------------------------------------------
    def compute_modulation(self, direction_field: np.ndarray,
                           feature_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算调制系数 γ(x)、β(x)

        解析式（无权重版）：
            γ(x) = exp(-|∇f(x)| / (2σ))          —— 边缘处调制强，平坦处调制弱
            β(x) = γ(x)·(f̄(x) - f(x))             —— 使结果趋向邻域加权均值

        :return: (gamma, beta)，与 feature_map 同形
        """
        f = feature_map
        if f.ndim == 3:
            f = f.mean(axis=2)
        f = f.astype(np.float32)

        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)

        # 用相对梯度模长归一化，使 γ 与图像内容无关（只用相对强弱）
        m = float(np.max(mag))
        if m > self.eps:
            mag = mag / m

        gamma = np.exp(-mag / (2.0 * self.beta_sigma * 10.0)).astype(np.float32)

        smoothed = self._joint_bilateral(f, direction_field)
        # 注意符号：β = γ·(f̄ - f) 才是**平滑**（趋向邻域加权均值）。
        # 原实现写成 -γ·(f̄ - f) = γ·(f - f̄)，那是 unsharp（锐化），
        # 与 docstring 的描述相反，实测单位脉冲会被放大到 1.23。
        beta = gamma * (smoothed - f)

        return gamma, beta

    # ------------------------------------------------------------------
    def _joint_bilateral(self, feature_map: np.ndarray,
                         direction_field: np.ndarray) -> np.ndarray:
        """
        联合双边滤波

        空间权重（高斯）× 方向场相似度权重（高斯），
        得到"沿轮廓走向平滑、跨轮廓不混合"的效果——这正是 SFT 的核心。
        """
        h, w = feature_map.shape[:2]
        if h == 0 or w == 0:
            return feature_map.copy()

        sigma = self.gamma_sigma
        radius = int(max(1, round(3.0 * sigma)))
        ksize = 2 * radius + 1

        # 空间高斯核
        ax = np.arange(-radius, radius + 1, dtype=np.float32)
        space = np.exp(-(ax ** 2) / (2.0 * sigma * sigma))
        space_kernel = np.outer(space, space).astype(np.float32)

        out = np.zeros_like(feature_map, dtype=np.float32)
        wsum = np.zeros_like(feature_map, dtype=np.float32)

        if direction_field is None or direction_field.size == 0:
            # 无方向场，退化成普通高斯模糊
            out = cv2.GaussianBlur(feature_map, (ksize, ksize), sigma)
            return out

        # 方向场必须与特征图**同尺寸**：调用方给的 direction_field
        # 可能是全分辨率的，而特征图已经缩放过，
        # 直接相乘会抛 "operands could not be broadcast together"。
        # 这里做一次防御性缩放，保证后续张量尺寸永远一致。
        if direction_field.shape[:2] != (h, w):
            direction_field = self._resize_direction_field(
                direction_field, w, h)
        if direction_field.ndim == 2:
            direction_field = direction_field[:, :, None]

        dx = direction_field[..., 0]
        dy = direction_field[..., 1]

        # 方向相似度：点积越大越相似（方向一致）
        #
        # 性能：原实现对每个位移都做 3 次 np.roll（31×31=961 次），
        # 单次 1920×1080 要 **100 秒**，检测链路完全不可用；
        # 而且 np.roll 是**环绕**边界，会把对侧像素卷进来。
        #
        # 改成：先对三张图各做一次 reflect 填充，之后用切片取邻域，
        # 复杂度不变但常数因子小得多，且边界语义正确。
        pad = radius
        f_pad = cv2.copyMakeBorder(feature_map, pad, pad, pad, pad,
                                   cv2.BORDER_REFLECT_101)
        dx_pad = cv2.copyMakeBorder(dx, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        dy_pad = cv2.copyMakeBorder(dy, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)

        h, w = feature_map.shape[:2]
        for shift_y in range(-radius, radius + 1):
            for shift_x in range(-radius, radius + 1):
                w_sp = space_kernel[shift_y + radius, shift_x + radius]
                if w_sp < 1e-6:
                    continue
                ys = slice(pad + shift_y, pad + shift_y + h)
                xs = slice(pad + shift_x, pad + shift_x + w)
                shifted_f = f_pad[ys, xs]
                shifted_dx = dx_pad[ys, xs]
                shifted_dy = dy_pad[ys, xs]
                # 方向场点积（两向量均为单位向量）
                cos_sim = dx * shifted_dx + dy * shifted_dy
                w_dir = np.exp(-(1.0 - cos_sim) / (2.0 * self.beta_sigma * 10.0))
                weight = (w_sp * w_dir).astype(np.float32)
                out += weight * shifted_f.astype(np.float32)
                # 权重和必须**逐像素**累加：
                # 权重含方向项 w_dir（随位置变化），
                # 用固定的空间支撑去归一会把结果整体拉偏。
                wsum += weight

        # 归一化：除以逐像素的权重和
        #
        # 原实现写作 cv2.filter2D(ones, CV_32F, (ksize, ksize))，
        # 但 filter2D 的第 3 个参数是**卷积核**而不是窗口大小，
        # 传整数会被当成 1×1 核，实测分母只有 62（应为 961），
        # 于是"归一化加权平均"变成了 0.5·Σw/62，常量场被拉偏到 0.765。
        out = out / np.maximum(wsum, self.eps)
        return out

    # ------------------------------------------------------------------
    def _resize_direction_field(self, direction_field: np.ndarray,
                                width: int, height: int) -> np.ndarray:
        """
        把方向场缩放到指定尺寸，并重新归一化每个点的模长

        缩放会破坏单位长度（相邻点的方向做了线性插值），
        而后续的相似度计算假设两个向量都是单位向量，
        因此缩放后必须重新归一化。

        :param direction_field: 方向场 (H, W, 2)
        :param width: 目标宽
        :param height: 目标高
        :return: (height, width, 2) float32
        """
        df = direction_field
        if df.ndim == 2:
            df = df[:, :, None]
        df = df.astype(np.float32)
        if df.shape[0] != height or df.shape[1] != width:
            df = cv2.resize(df, (int(width), int(height)),
                            interpolation=cv2.INTER_LINEAR)
        if df.ndim == 2:
            df = df[:, :, None]

        mag = np.sqrt(df[..., 0] ** 2 + df[..., 1] ** 2)
        df = df / np.maximum(mag, self.eps)[:, :, None]
        return df.astype(np.float32)

    # ------------------------------------------------------------------
    def apply(self, feature_map: np.ndarray,
              direction_field: Optional[np.ndarray] = None) -> np.ndarray:
        """
        对特征图施加 SFT 调制

        :param feature_map: 特征图 (H, W) 或 (H, W, C)
        :param direction_field: 方向场，None 表示自动计算
        :return: 调制后的特征图，形状与输入一致
        """
        if feature_map is None or feature_map.size == 0:
            return feature_map

        single = feature_map.ndim == 2
        f = feature_map.astype(np.float32)
        if single:
            f = f[:, :, None]

        # 大图先缩到 max_side 再算（见 __init__ 说明）
        h0, w0 = f.shape[:2]
        scale = 1.0
        if self.max_side and max(h0, w0) > self.max_side:
            scale = self.max_side / float(max(h0, w0))
            f_small = cv2.resize(f, (max(1, int(round(w0 * scale))),
                                     max(1, int(round(h0 * scale)))),
                                 interpolation=cv2.INTER_AREA)
            # cv2.resize 会把 (H, W, 1) 当成单通道图，返回 (h, w)，
            # 通道维被丢掉 —— 必须显式补回来，否则后续广播会失败。
            if f_small.ndim == 2:
                f_small = f_small[:, :, None]
            if direction_field is None:
                # 不用方向场时传**空数组**：_joint_bilateral 会走高斯模糊快路径
                direction_field = (self.compute_direction_field(f_small)
                                   if self.use_direction
                                   else np.zeros((0, 0, 2), dtype=np.float32))
            else:
                # 调用方给的方向场是**全分辨率**的，特征图却缩到了 max_side，
                # 两者尺寸不一致会在 _joint_bilateral 里抛
                # "operands could not be broadcast together with shapes (360,640) (1080,1920)"。
                # 这里必须同步缩放方向场。
                direction_field = self._resize_direction_field(
                    direction_field, f_small.shape[1], f_small.shape[0])
            result = self._apply_core(f_small, direction_field)
            result = cv2.resize(result, (w0, h0), interpolation=cv2.INTER_LINEAR)
            if result.ndim == 2:
                result = result[:, :, None]
            return result[:, :, 0] if single else result

        if direction_field is None:
            direction_field = (self.compute_direction_field(f)
                               if self.use_direction
                               else np.zeros((0, 0, 2), dtype=np.float32))

        result = self._apply_core(f, direction_field)
        if single:
            return result[:, :, 0]
        return result

    # ------------------------------------------------------------------
    def _apply_core(self, f: np.ndarray,
                    direction_field: Optional[np.ndarray]) -> np.ndarray:
        """SFT 调制的核心（输入已是目标分辨率）"""
        gamma, beta = self.compute_modulation(direction_field, f)
        # gamma / beta 是 (H, W)，f 是 (H, W, C)：
        # 直接相乘会抛 "operands could not be broadcast together with
        # shapes (H,W) (H,W,C)"；若 f 恰好是 (H,W,1) 则不报错，
        # 但会把 1 路结果复制到 3 路 —— 静默算错。
        # 这里显式把 γ/β 扩成 (H, W, 1)，与通道维正确广播。
        if gamma.ndim == 2:
            gamma = gamma[:, :, None]
        if beta.ndim == 2:
            beta = beta[:, :, None]
        return gamma * f + beta


def apply_sft_to_mask_probability(mask_prob: np.ndarray,
                                   edge_map: Optional[np.ndarray] = None,
                                   gamma_sigma: float = 5.0,
                                   edge_weight: float = 0.5,
                                   max_side: int = 256,
                                   use_direction: bool = True) -> np.ndarray:
    """
    把 SFT 施加到掩膜概率图上（FCN 融合的一环）

    Mask R-CNN 给出的是逐像素概率，HED 给出的是边缘证据。
    这一步把边缘先验融进概率图：边缘附近的像素概率被拉高（更确信是前景），
    远离边缘的区域概率被平滑（抑制孤立误检）。

    :param mask_prob: 掩膜概率图 (H, W)，取值 0~1
    :param edge_map: 边缘图 (H, W) uint8，None 表示只用平滑
    :param gamma_sigma: 平滑半径
    :param edge_weight: 边缘融合权重（0~1）。0 表示只做 SFT 平滑、不做边缘融合
    :param max_side: 参与 SFT 计算的最大边长（像素）。
                     联合双边滤波是 O(N·(2r+1)²)，在全尺寸图上做要好几秒，
                     因此在缩放后的图上算，再放大回原尺寸。
    :param use_direction: 是否用方向场做**方向加权**的联合双边滤波。
                          False 时退化成普通高斯模糊 —— 快 ~30 倍，
                          但不再有"沿轮廓走向平滑、跨轮廓不混合"的方向性。
    :return: 融合后的概率图 (H, W)，float32，取值 0~1
    """
    if mask_prob is None or mask_prob.size == 0:
        return mask_prob

    prob = mask_prob.astype(np.float32)
    if prob.ndim == 3:
        prob = prob[..., 0]

    # 1. 沿轮廓方向的平滑（SFT 核心）
    sft = SpatialFeatureTransform(num_features=1, gamma_sigma=gamma_sigma,
                                   max_side=max_side, use_direction=use_direction)
    direction_field = None
    if use_direction and edge_map is not None and edge_map.size:
        e = edge_map.astype(np.float32)
        if e.max() > 0:
            e = e / 255.0
        # 以边缘图为"特征"，其梯度方向即轮廓走向
        direction_field = sft.compute_direction_field(e)
    smoothed = sft.apply(prob, direction_field)

    if edge_map is None or edge_map.size == 0:
        return np.clip(smoothed, 0.0, 1.0)

    # 2. 边缘证据融合：边缘处提高概率
    e = edge_map.astype(np.float32)
    if e.max() > 0:
        e = e / 255.0
    e = cv2.dilate(e, np.ones((3, 3), np.uint8))
    fused = (1.0 - edge_weight) * smoothed + edge_weight * np.maximum(smoothed, e)

    return np.clip(fused, 0.0, 1.0).astype(np.float32)
