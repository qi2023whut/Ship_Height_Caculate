# core/image_enhancement.py
"""
图像增强模块（接口完整版）
功能：
1. 基于暗通道先验的去雾
2. CLAHE对比度增强
3. 直方图均衡化
4. 多种去噪方法（高斯、双边、非局部均值）
5. 锐化增强

重要说明：
- 交底书 A 步涉及的增强方法（暗通道去雾 / CLAHE / 直方图均衡 / 去噪 / 锐化）均已实现
- 默认不启用（use_image_enhancement=False），可在界面「增强功能」页勾选后生效
- 启用后按 methods 列表依次作用于图像，失败的方法会跳过并在日志中提示
"""
import cv2
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class EnhancementMethod(Enum):
    """图像增强方法枚举"""
    DEHAZE = "dehaze"          # 去雾
    CLAHE = "clahe"            # CLAHE对比度增强
    HISTOGRAM = "histogram"    # 直方图均衡化
    AUTO_CONTRAST = "auto_contrast"  # 自动对比度
    DENOISE_GAUSSIAN = "denoise_gaussian"  # 高斯去噪
    DENOISE_BILATERAL = "denoise_bilateral"  # 双边去噪
    DENOISE_NLM = "denoise_nlm"  # 非局部均值去噪
    SHARPEN = "sharpen"        # 锐化


def calculate_quality_score(original: np.ndarray, enhanced: np.ndarray) -> float:
    """计算增强质量评分（0~1）

    模块级函数：结果对象要**懒算**这个分数，需要能脱离增强器调用。
    """
    orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) \
        if len(original.shape) == 3 else original
    enhanced_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY) \
        if len(enhanced.shape) == 3 else enhanced

    orig_grad_x = cv2.Sobel(orig_gray, cv2.CV_64F, 1, 0, ksize=3)
    orig_grad_y = cv2.Sobel(orig_gray, cv2.CV_64F, 0, 1, ksize=3)
    enhanced_grad_x = cv2.Sobel(enhanced_gray, cv2.CV_64F, 1, 0, ksize=3)
    enhanced_grad_y = cv2.Sobel(enhanced_gray, cv2.CV_64F, 0, 1, ksize=3)

    grad_improvement = (np.mean(enhanced_grad_x ** 2 + enhanced_grad_y ** 2) /
                        max(np.mean(orig_grad_x ** 2 + orig_grad_y ** 2), 1e-9))

    orig_std = np.std(orig_gray)
    enhanced_std = np.std(enhanced_gray)
    contrast_improvement = enhanced_std / orig_std if orig_std > 0 else 1.0

    mse = float(np.mean((enhanced_gray.astype(np.float64) -
                         orig_gray.astype(np.float64)) ** 2))
    fidelity = 0.0
    if mse > 1e-9:
        psnr = 20.0 * np.log10(255.0 / np.sqrt(mse))
        fidelity = float(np.clip((psnr - 20.0) / 20.0, 0.0, 1.0))

    detail = float(np.clip((grad_improvement - 0.5) / 1.0, 0.0, 1.0))
    contrast_score = float(np.clip((contrast_improvement - 0.5) / 1.0, 0.0, 1.0))
    score = 0.4 * fidelity + 0.4 * detail + 0.2 * contrast_score
    return float(min(1.0, max(0.0, score)))


@dataclass
class EnhancementResult:
    """增强结果数据类

    ``quality_score`` 改成**按需计算**：算它要在整幅图上跑 4 次 Sobel
    （1080p 约 40~80 ms），而这个分数全仓库唯一的消费者是一行 print ——
    以前每增强一帧就算一遍，纯属浪费。现在第一次读它时才真的算。
    """
    enhanced_img: np.ndarray   # 增强后的图像
    method: str                # 使用的方法
    parameters: Dict           # 使用的参数
    _quality_inputs: Optional[Tuple[np.ndarray, np.ndarray]] = None
    _quality_score: Optional[float] = None

    @property
    def quality_score(self) -> float:
        if self._quality_score is None:
            if self._quality_inputs is None:
                self._quality_score = 0.0
            else:
                original, enhanced = self._quality_inputs
                self._quality_score = calculate_quality_score(original, enhanced)
        return self._quality_score


class ImageDehazer:
    """图像去雾器（基于暗通道先验）"""

    def __init__(self, omega: float = 0.7, t0: float = 0.1, radius: int = 7):
        """
        :param omega: 去雾强度参数 (0-1)，默认 0.7 比较自然
        :param t0: 最小透射率阈值 (0-1)
        :param radius: 暗通道半径（窗口边长）
        """
        self.omega = omega
        self.t0 = t0
        self.radius = radius
        #: 是否做论文第 5 步的色彩恢复（恢复后的画面偏灰，用灰度图补偿饱和度）
        self.color_restore = True
        #: 色彩恢复的混合系数（0.1 = 论文/经典实现的取值）
        self.color_restore_alpha = 0.1
        # 大气光属于**单张图像**的量，不该跨图沿用：
        # 检测链路与显示链路共用同一个增强器实例时，
        # 检测路径会拿到上一张（甚至上一帧）的大气光值，
        # 造成整幅图偏色、亮度漂移。
        # 因此默认关闭跨帧 EMA；需要视频防闪烁时显式打开 temporal_smooth。
        self.temporal_smooth = False
        self._last_a = None  # 上一帧的大气光值（仅 temporal_smooth=True 时使用）

    def get_dark_channel(self, img: np.ndarray) -> np.ndarray:
        """
        计算暗通道

        :param img: 输入图像 (BGR)
        :return: 暗通道图像
        """
        # 取每个像素的最小值
        min_channel = np.min(img, axis=2)

        # 最小值滤波
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (self.radius, self.radius))
        dark_channel = cv2.erode(min_channel, kernel)

        return dark_channel

    def estimate_atmospheric_light(self, img: np.ndarray,
                                  dark_channel: np.ndarray,
                                  percent: float = 0.001,
                                  avoid_osd: bool = True) -> np.ndarray:
        """
        估计大气光值 A —— 严格按何凯明 CVPR'09 论文的选取规则：

        1. 在**暗通道**中挑出最亮的 0.1% 像素（这些像素几乎完全被雾覆盖）；
        2. 在这些候选像素中，选**原图里强度最高**的那一个（论文用 I 的通道最大值衡量强度）；
        3. 该像素的 BGR 值即为大气光 A。

        早期实现取的是"候选像素的平均值"，与论文不符：雾区里常混有水面高光，
        求平均会把 A 压低，导致整幅图去雾后发灰、对比度不足。

        :param img: 输入图像 (BGR)
        :param dark_channel: 暗通道图
        :param percent: 候选像素比例（论文取 0.1%）
        :param avoid_osd: 是否避开画面上下 15% 的区域（船载 OSD 常在角落叠加
            文字与水印，会污染大气光估计）。关闭即为论文的全图选取。
        :return: 大气光 A (BGR, float64)
        """
        h, w = dark_channel.shape
        if avoid_osd:
            top, bottom = int(h * 0.15), int(h * 0.85)
        else:
            top, bottom = 0, h

        crop_dark = dark_channel[top:bottom, :]
        crop_img = img[top:bottom, :, :]

        num_pixels = crop_dark.size
        num_brightest = max(1, int(num_pixels * percent))

        flat_dark = crop_dark.flatten()
        indices = np.argpartition(flat_dark, -num_brightest)[-num_brightest:]
        rows, cols = np.unravel_index(indices, crop_dark.shape)

        candidates = crop_img[rows, cols].astype(np.float64)   # (N, 3)
        if candidates.size == 0:
            return np.array([255.0, 255.0, 255.0])

        # 论文步骤 2：候选像素中取原图强度最高者（通道最大值）
        intensity = candidates.max(axis=1)
        curr_a = candidates[int(np.argmax(intensity))].copy()

        # 大气光不能为 0（后面要拿它做除法）
        curr_a = np.maximum(curr_a, 1e-3)

        if not self.temporal_smooth:
            # 每张图独立估计（默认，保证测高链路不受其它图影响）
            return curr_a

        # 跨帧 EMA 平滑（仅在明确要求视频防闪烁时启用）
        if self._last_a is None:
            self._last_a = curr_a
        else:
            self._last_a = 0.1 * curr_a + 0.9 * self._last_a
        return self._last_a

    def reset(self) -> None:
        """清除跨帧状态（切换视频/图片时应调用）"""
        self._last_a = None

    def _guided_filter(self, I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
        """
        引导滤波，用于精细化透射率图，消除暗通道造成的方块效应

        :param I: 引导图像
        :param p: 待滤波图像 (Transmission)
        :param r: 窗口半径（实际滤波窗口为 (2r+1)×(2r+1)，与论文中 r=60 的含义一致）
        :param eps: 规整化参数
        :return: 滤波后的图像
        """
        k = (2 * int(r) + 1, 2 * int(r) + 1)
        m_I = cv2.boxFilter(I, cv2.CV_64F, k)
        m_p = cv2.boxFilter(p, cv2.CV_64F, k)
        m_Ip = cv2.boxFilter(I * p, cv2.CV_64F, k)
        cov_Ip = m_Ip - m_I * m_p

        m_II = cv2.boxFilter(I * I, cv2.CV_64F, k)
        var_I = m_II - m_I * m_I

        a = cov_Ip / (var_I + eps)
        b = m_p - a * m_I

        m_a = cv2.boxFilter(a, cv2.CV_64F, k)
        m_b = cv2.boxFilter(b, cv2.CV_64F, k)

        return m_a * I + m_b

    def recover_scene_radiance(self, img: np.ndarray,
                               transmission: np.ndarray,
                               atmospheric_light: np.ndarray) -> np.ndarray:
        """
        恢复场景辐射

        :param img: 输入图像
        :param transmission: 透射率图
        :param atmospheric_light: 大气光值
        :return: 去雾后的图像
        """
        # 确保透射率不小于t0
        transmission = np.maximum(transmission, self.t0)

        # 恢复场景辐射
        img_float = img.astype(np.float64) / 255.0
        atmospheric_light = atmospheric_light.astype(np.float64) / 255.0

        transmission = transmission[..., np.newaxis]
        atmospheric_light = atmospheric_light[np.newaxis, np.newaxis, :]

        recovered = (img_float - atmospheric_light) / transmission + atmospheric_light

        # 限制范围到[0, 1]
        recovered = np.clip(recovered, 0, 1)

        return (recovered * 255).astype(np.uint8)

    def _guided_filter_radius(self, img_shape) -> int:
        """
        引导滤波窗口半径

        论文在 512×512 的图像块上取 r=60、eps=1e-3。这里按图像短边
        等比缩放，并封顶 60 —— 原实现用 ``self.radius * 8``（暗通道窗口边长
        15 → 半径 120），远大于论文值，会把透射率图抹成一片糊，反而丢掉
        远处的物体边界。
        """
        h, w = img_shape[:2]
        r = int(round(min(h, w) * 60.0 / 512.0))
        return int(min(60, max(7, r)))

    def restore_saturation(self, img: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """
        论文第 5 步：色彩恢复

        去雾恢复出来的图像饱和度偏低（发灰），论文的做法是把原图的灰度图
        与恢复结果按一定比例混合，补偿饱和度。

        :param img: 去雾后的图像 (BGR, uint8)
        :param reference: 原始（未去雾）图像 (BGR, uint8)
        :return: 色彩恢复后的图像 (BGR, uint8)
        """
        alpha = float(self.color_restore_alpha)
        out = img.astype(np.float64) / 255.0
        ref = reference.astype(np.float64) / 255.0

        # 用 numpy 算灰度（cv2.cvtColor 不接受 CV_64F 输入）
        gray = ref @ np.array([0.114, 0.587, 0.299], dtype=np.float64)
        lo, hi = float(gray.min()), float(gray.max())
        if hi - lo > 1e-6:
            gray = (gray - lo) / (hi - lo)

        merged = alpha * gray[..., np.newaxis] + (1.0 - alpha) * out
        return (np.clip(merged, 0, 1) * 255).astype(np.uint8)

    def dehaze(self, img: np.ndarray, fast: bool = False) -> np.ndarray:
        """
        执行去雾处理（何凯明 CVPR'09 暗通道先验）

        :param img: 输入图像 (BGR)
        :param fast: 是否使用快速模式（跳过耗时的引导滤波）
        :return: 去雾后的图像
        """
        # 1. 计算暗通道
        dark_channel = self.get_dark_channel(img)

        # 2. 估计大气光
        atmospheric_light = self.estimate_atmospheric_light(img, dark_channel)

        # 3. 估计初步透射率
        #    大气光为 0（或极小）时归一化会溢出成 inf/NaN，
        #    后面整幅图都会变成 NaN。这里做下限保护。
        atmospheric_light = np.maximum(np.asarray(atmospheric_light, dtype=np.float64), 1e-3)
        normalized_img = img.astype(np.float64) / atmospheric_light
        dark_channel_norm = self.get_dark_channel(normalized_img)
        dark_channel_norm = np.nan_to_num(dark_channel_norm, nan=0.0,
                                          posinf=1.0, neginf=0.0)
        transmission = 1 - self.omega * dark_channel_norm

        # 4. 透射率精细化（论文用 soft matting，这里用等效的引导滤波）
        if fast:
            # 快速模式：使用简单的中值滤波替代引导滤波
            refined_transmission = cv2.medianBlur(transmission.astype(np.float32), 5)
        else:
            # 高质量模式：引导滤波（r 按图像尺寸缩放，eps=1e-3）
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
            refined_transmission = self._guided_filter(
                gray, transmission, self._guided_filter_radius(img.shape), 0.001)

        # 5. 恢复场景辐射
        dehazed = self.recover_scene_radiance(img, refined_transmission, atmospheric_light)

        # 6. 色彩恢复（论文第 5 步）
        if self.color_restore:
            dehazed = self.restore_saturation(dehazed, img)

        return dehazed


class ContrastEnhancer:
    """对比度增强器"""

    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def apply_clahe(self, img: np.ndarray,
                    apply_to_color: bool = True,
                    clip_limit: float = 2.0,
                    grid_size: int = 8) -> np.ndarray:
        """
        应用CLAHE（限制对比度自适应直方图均衡化）

        :param img: 输入图像
        :param apply_to_color: 是否应用于彩色图像
        :param clip_limit: 对比度限制因子
        :param grid_size: 网格大小
        :return: 增强后的图像
        """
        # 动态创建/更新CLAHE对象以支持不同参数
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
        
        if apply_to_color and len(img.shape) == 3:
            # 转换到Lab色彩空间
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

            # 只对L通道应用CLAHE
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])

            # 转换回BGR
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        else:
            # 灰度图像
            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img

            enhanced = clahe.apply(gray)

            if len(img.shape) == 3:
                return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            return enhanced

    def apply_histogram_equalization(self, img: np.ndarray) -> np.ndarray:
        """
        应用直方图均衡化

        :param img: 输入图像
        :return: 均衡化后的图像
        """
        if len(img.shape) == 3:
            # YUV色彩空间
            yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        else:
            return cv2.equalizeHist(img)

    def apply_auto_contrast(self, img: np.ndarray,
                           clip_percent: float = 1.0) -> np.ndarray:
        """
        应用自动对比度调整

        :param img: 输入图像
        :param clip_percent: 裁剪百分比
        :return: 调整后的图像
        """
        # 说明：low_val / high_val 是**像素灰度值**（0~255），
        # 原实现却拿它们当**行下标**去切片 channel[low_val:high_val]，
        # 于是"自动对比度"变成了"裁掉上下 80% 的画面"；
        # 而且返回的图像尺寸已经变了，彩色路径再 cv2.merge 就直接抛异常
        # （被 enhance() 的 except: continue 吞掉，用户只看到"没效果"）。
        #
        # 正确做法：构造 256 项查找表做线性拉伸，**形状保持不变**。
        if len(img.shape) == 3:
            out = np.empty_like(img)
            for i in range(img.shape[2]):
                out[:, :, i] = cv2.LUT(
                    img[:, :, i],
                    self._build_contrast_lut(img[:, :, i], clip_percent))
            return out
        return cv2.LUT(img, self._build_contrast_lut(img, clip_percent))

    @staticmethod
    def _build_contrast_lut(channel: np.ndarray,
                            clip_percent: float) -> np.ndarray:
        """构造自动对比度的 256 项查找表（保持图像尺寸不变）"""
        lut = np.arange(256, dtype=np.uint8)
        h = cv2.calcHist([channel], [0], None, [256], [0, 256]).flatten()
        total = float(h.sum())
        if total <= 0:
            return lut
        cdf = np.cumsum(h) / total
        low_val = int(np.argmax(cdf > clip_percent / 100.0))
        high_val = int(np.argmax(cdf > (100.0 - clip_percent) / 100.0))
        if high_val <= low_val:
            return lut
        lut[:low_val] = 0
        lut[high_val + 1:] = 255
        for v in range(low_val, high_val + 1):
            lut[v] = int(round((v - low_val) * 255.0 / (high_val - low_val)))
        return lut


class ImageDenoiser:
    """图像去噪器"""

    def gaussian_denoise(self, img: np.ndarray,
                         kernel_size: int = 5,
                         sigma: float = 1.0) -> np.ndarray:
        """
        高斯滤波去噪

        :param img: 输入图像
        :param kernel_size: 核大小（奇数）
        :param sigma: 高斯核标准差
        :return: 去噪后的图像
        """
        if kernel_size % 2 == 0:
            kernel_size += 1

        if len(img.shape) == 3:
            return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
        else:
            return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

    def bilateral_denoise(self, img: np.ndarray,
                         d: int = 9,
                         sigma_color: float = 75.0,
                         sigma_space: float = 75.0) -> np.ndarray:
        """
        双边滤波去噪（保边去噪）

        :param img: 输入图像
        :param d: 滤波直径
        :param sigma_color: 颜色空间标准差
        :param sigma_space: 坐标空间标准差
        :return: 去噪后的图像
        """
        if len(img.shape) == 3:
            return cv2.bilateralFilter(img, d, sigma_color, sigma_space)
        else:
            return cv2.bilateralFilter(img, d, sigma_color, sigma_space)

    def nlm_denoise(self, img: np.ndarray,
                   h: float = 10.0,
                   template_window_size: int = 7,
                   search_window_size: int = 21) -> np.ndarray:
        """
        非局部均值去噪

        :param img: 输入图像
        :param h: 滤波强度
        :param template_window_size: 模板窗口大小
        :param search_window_size: 搜索窗口大小
        :return: 去噪后的图像
        """
        if len(img.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(
                img, None, h, h, template_window_size, search_window_size
            )
        else:
            return cv2.fastNlMeansDenoising(
                img, None, h, template_window_size, search_window_size
            )


class ImageSharpener:
    """图像锐化器"""

    def __init__(self):
        # Laplacian锐化核
        self.laplacian_kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])

        # 高提升锐化核
        self.high_boost_kernel = np.array([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ])

        # Sobel锐化核
        self.sobel_x = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ])
        self.sobel_y = np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ])

    def sharpen_laplacian(self, img: np.ndarray,
                         strength: float = 1.0) -> np.ndarray:
        """
        Laplacian锐化

        :param img: 输入图像
        :param strength: 锐化强度
        :return: 锐化后的图像
        """
        kernel = self.laplacian_kernel * strength
        kernel[1, 1] = 1 + 4 * strength

        return cv2.filter2D(img, -1, kernel)

    def sharpen_high_boost(self, img: np.ndarray,
                          strength: float = 1.0) -> np.ndarray:
        """
        高提升锐化

        :param img: 输入图像
        :param strength: 锐化强度
        :return: 锐化后的图像
        """
        kernel = self.high_boost_kernel.copy()
        kernel[1, 1] = 1 + 8 * strength
        kernel[kernel != 1 + 8 * strength] = -strength

        return cv2.filter2D(img, -1, kernel)

    def sharpen_unsharp_mask(self, img: np.ndarray,
                            sigma: float = 1.0,
                            amount: float = 0.5) -> np.ndarray:
        """
        反锐化掩模

        :param img: 输入图像
        :param sigma: 高斯模糊标准差
        :param amount: 锐化强度
        :return: 锐化后的图像
        """
        blurred = cv2.GaussianBlur(img, (0, 0), sigma)
        sharpened = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)

        return sharpened


class ImageEnhancer:
    """综合图像增强器"""

    def __init__(self):
        self.dehazer = ImageDehazer()
        self.contrast_enhancer = ContrastEnhancer()
        self.denoiser = ImageDenoiser()
        self.sharpener = ImageSharpener()

    def enhance(self, img: np.ndarray,
                methods: list = None,
                parameters: Dict = None) -> EnhancementResult:
        """
        综合图像增强

        重要说明：
        - 所有增强方法都已实现
        - 通过methods参数指定要使用的方法
        - 通过parameters参数传递各方法的参数

        :param img: 输入图像
        :param methods: 要使用的方法列表（EnhancementMethod枚举值）
        :param parameters: 参数字典
        :return: 增强结果

        示例：
            # 使用CLAHE和锐化
            methods = [EnhancementMethod.CLAHE, EnhancementMethod.SHARPEN]
            parameters = {
                'sharpen_method': 'unsharp_mask',
                'sharpen_sigma': 0.5,
                'sharpen_amount': 0.5
            }
        """
        if methods is None:
            # 默认方法（可根据需求调整）
            methods = [EnhancementMethod.CLAHE, EnhancementMethod.SHARPEN]

        if parameters is None:
            parameters = {}

        processed = img.copy()

        # 按指定顺序依次应用各增强方法（每种方法内部已做异常保护）
        for method in methods:
            try:
                if method == EnhancementMethod.DEHAZE:
                    omega = parameters.get('dehaze_omega', 0.95)
                    t0 = parameters.get('dehaze_t0', 0.1)
                    radius = parameters.get('dehaze_radius', 15)
                    fast = parameters.get('dehaze_fast', False)
                    self.dehazer.omega = omega
                    self.dehazer.t0 = t0
                    self.dehazer.radius = radius
                    processed = self.dehazer.dehaze(processed, fast=fast)

                elif method == EnhancementMethod.CLAHE:
                    apply_to_color = parameters.get('clahe_apply_to_color', True)
                    clip_limit = parameters.get('clahe_clip_limit', 2.5) # 默认稍微调高一点
                    grid_size = parameters.get('clahe_grid_size', 8)
                    processed = self.contrast_enhancer.apply_clahe(processed, apply_to_color, clip_limit, grid_size)

                elif method == EnhancementMethod.HISTOGRAM:
                    processed = self.contrast_enhancer.apply_histogram_equalization(processed)

                elif method == EnhancementMethod.AUTO_CONTRAST:
                    clip_percent = parameters.get('auto_contrast_clip', 1.0)
                    processed = self.contrast_enhancer.apply_auto_contrast(processed, clip_percent)

                elif method == EnhancementMethod.DENOISE_GAUSSIAN:
                    kernel_size = parameters.get('gaussian_kernel', 5)
                    sigma = parameters.get('gaussian_sigma', 1.0)
                    processed = self.denoiser.gaussian_denoise(processed, kernel_size, sigma)

                elif method == EnhancementMethod.DENOISE_BILATERAL:
                    d = parameters.get('bilateral_d', 9)
                    sigma_color = parameters.get('bilateral_sigma_color', 75.0)
                    sigma_space = parameters.get('bilateral_sigma_space', 75.0)
                    processed = self.denoiser.bilateral_denoise(processed, d, sigma_color, sigma_space)

                elif method == EnhancementMethod.DENOISE_NLM:
                    h = parameters.get('nlm_h', 10.0)
                    template_window = parameters.get('nlm_template_window', 7)
                    search_window = parameters.get('nlm_search_window', 21)
                    processed = self.denoiser.nlm_denoise(processed, h, template_window, search_window)

                elif method == EnhancementMethod.SHARPEN:
                    sharpen_method = parameters.get('sharpen_method', 'unsharp_mask')
                    if sharpen_method == 'laplacian':
                        strength = parameters.get('sharpen_strength', 1.0)
                        processed = self.sharpener.sharpen_laplacian(processed, strength)
                    elif sharpen_method == 'high_boost':
                        strength = parameters.get('sharpen_strength', 1.0)
                        processed = self.sharpener.sharpen_high_boost(processed, strength)
                    else:  # unsharp_mask
                        sigma = parameters.get('sharpen_sigma', 0.5)
                        amount = parameters.get('sharpen_amount', 0.5)
                        processed = self.sharpener.sharpen_unsharp_mask(processed, sigma, amount)

            except Exception as e:
                print(f"增强方法 {method.value} 失败: {e}")
                continue

        # ========== 图像增强代码结束 ==========

        # 质量评分**不在这里算**：算它要跑 4 次 Sobel（1080p 约 40~80 ms），
        # 而结果对象里只有一行 print 会用到它 —— 改成读的时候再算。
        return EnhancementResult(
            enhanced_img=processed,
            method=str([m.value for m in methods]),
            parameters=parameters,
            _quality_inputs=(img, processed),
        )

    def auto_enhance(self, img: np.ndarray) -> EnhancementResult:
        """
        自动增强（根据图像内容选择最佳方法）

        :param img: 输入图像
        :return: 增强结果
        """
        # 分析图像特征
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

        # 1. 检查是否需要去雾
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        low_ratio = np.sum(hist[:128]) / np.sum(hist)

        # 2. 检查是否需要对比度增强
        std_dev = np.std(gray)

        # 3. 检查是否需要去噪
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        methods = []

        # 根据特征选择方法
        if low_ratio > 0.6:  # 图像偏暗，可能是雾
            methods.append(EnhancementMethod.DEHAZE)

        if std_dev < 50:  # 对比度低
            methods.append(EnhancementMethod.CLAHE)

        if edge_density < 0.05:  # 细节少，可能需要锐化
            methods.append(EnhancementMethod.SHARPEN)

        # 如果没有选择任何方法，使用默认
        if not methods:
            methods = [EnhancementMethod.CLAHE]

        return self.enhance(img, methods)


# ============================================================================
# 统一的"界面选项 → 增强方法"映射
# ============================================================================
#
# 检测链路（Core/measurement/detector.py）与显示链路（UI/threads/video.py）
# 都要把界面上的增强选项翻译成 EnhancementMethod 列表。
# 之前两处各写一份，结果出现不一致：
#   · denoise 在检测链路是双边滤波、在显示链路是高斯滤波
#   · auto_contrast 只有显示链路认，检测链路直接忽略
# 现在统一到这里，两条链路行为一致。
ENHANCEMENT_OPTION_MAP = {
    'dehaze': EnhancementMethod.DEHAZE,
    'denoise': EnhancementMethod.DENOISE_BILATERAL,
    'sharpen': EnhancementMethod.SHARPEN,
    'clahe': EnhancementMethod.CLAHE,
    'auto_contrast': EnhancementMethod.AUTO_CONTRAST,
}


def build_enhancement_methods(options, force_sharpen: bool = False) -> list:
    """
    把界面选项列表翻译成 EnhancementMethod 列表

    :param options: 选项名列表（'dehaze' / 'denoise' / 'sharpen' / 'clahe' / 'auto_contrast'）
    :param force_sharpen: 是否强制加入锐化（超分辨率开启时用，增强视觉感知）
    :return: EnhancementMethod 列表（保持选项顺序、去重）
    """
    methods = []
    for opt in (options or []):
        method = ENHANCEMENT_OPTION_MAP.get(opt)
        if method is not None and method not in methods:
            methods.append(method)
    if force_sharpen and EnhancementMethod.SHARPEN not in methods:
        methods.append(EnhancementMethod.SHARPEN)
    return methods


def enhance_image(img: np.ndarray,
                  method: str = 'auto',
                  parameters: Dict = None) -> EnhancementResult:
    """
    图像增强的便捷函数

    :param img: 输入图像
    :param method: 增强方法
    :param parameters: 参数字典
    :return: 增强结果
    """
    enhancer = ImageEnhancer()

    if method == 'auto':
        return enhancer.auto_enhance(img)
    else:
        try:
            method_enum = EnhancementMethod(method)
            return enhancer.enhance(img, [method_enum], parameters)
        except ValueError:
            return enhancer.auto_enhance(img)


if __name__ == "__main__":
    # 测试代码
    print("图像增强模块测试（接口完整版）")

    # 创建测试图像
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # 测试自动增强
    result = enhance_image(test_img, method='auto')

    print(f"增强方法: {result.method}")
    print(f"质量评分: {result.quality_score:.2f}")
    print(f"输出尺寸: {result.enhanced_img.shape}")

    # 测试检测优化增强
    detection_methods = [EnhancementMethod.CLAHE, EnhancementMethod.SHARPEN]
    detection_params = {
        'sharpen_method': 'unsharp_mask',
        'sharpen_sigma': 0.5,
        'sharpen_amount': 0.5
    }
    detection_img = enhance_image(test_img, method='auto', parameters=detection_params)
    print(f"检测优化增强尺寸: {detection_img.enhanced_img.shape}")

    print("\n可用的增强方法:")
    for method in EnhancementMethod:
        print(f"  - {method.value}")
