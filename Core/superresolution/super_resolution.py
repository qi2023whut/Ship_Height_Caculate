# Core/superresolution/super_resolution.py
"""
超分辨率重建模块
功能：
1. 实现多种超分辨率重建方法
2. 提高图像质量以提升检测精度
3. 支持多种超分辨率算法

支持的超分辨率方法：
- 传统方法：双三次插值、Lanczos重采样、区域插值
- 深度学习方法：
  * ONNX 路径：标准 ESRGAN / RealESRGAN 的 x4 ONNX 权重（通过 ``cv2.dnn`` 推理）
  * PyTorch 路径：自行实现的 ESRGAN ``RRDBNet`` 架构 + Real-ESRGAN 官方格式的
    ``.pth`` / ``.pt`` 权重（``params_ema`` / ``params`` 前缀会自动剥离）

深度学习路径具备：
* **分块（tile）推理**：整帧 1920x1080 不会一次性送进网络，内存友好；
* **重叠加权融合**：相邻块在重叠区按余弦窗加权融合，消除拼接接缝；
* **诚实的降级**：找不到 / 加载不了权重时，``SRResult.method`` 如实写成
  ``'bicubic'``，并在 ``SRResult.fallback_reason`` 中说明退化原因，绝不假装成功。

注意：``torch`` 与 ``cv2.dnn`` 都是**可选依赖**，缺少时本模块仍可正常 import。
"""
import os
import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List, Any
from enum import Enum
from dataclasses import dataclass


class SRMethod(Enum):
    """超分辨率方法枚举"""
    BICUBIC = "bicubic"           # 双三次插值
    LANCZOS = "lanczos"           # Lanczos重采样
    INTER_AREA = "inter_area"      # 区域插值
    ESRGAN = "esrgan"             # ESRGAN（深度学习，ONNX / PyTorch 权重）
    SRGAN = "srgan"               # SRGAN（深度学习）
    EDSR = "edsr"                 # EDSR（深度学习）
    REAL_ESRGAN = "real_esrgan"   # Real-ESRGAN（深度学习）


@dataclass
class SRResult:
    """超分辨率结果数据类"""
    sr_image: np.ndarray            # 超分辨率图像
    scale: float                    # 放大倍数
    method: str                     # 使用的方法（必须如实反映实际算法）
    quality_score: float            # 质量评分
    processing_time: float           # 处理时间（秒）
    original_size: Tuple[int, int]  # 原始图像尺寸
    sr_size: Tuple[int, int]        # 超分辨率图像尺寸
    # ── 以下为向后兼容的可选字段（新增默认值，不影响既有调用方）──
    fallback_reason: str = ''       # 降级原因（未使用深度学习模型时说明原因，空串表示未降级）
    backend: str = ''               # 实际推理后端：'onnx' / 'torch' / 'interpolation'
    model_path: str = ''            # 实际使用的权重文件路径


class SuperResolutionEnhancer:
    """超分辨率增强器"""

    def __init__(self, method: str = "bicubic"):
        """
        初始化超分辨率增强器

        :param method: 超分辨率方法
        """
        self.method = method
        self.sr_models = {}  # 缓存超分辨率模型

    def enhance(self,
               img: np.ndarray,
               scale: float = 2.0,
               method: Optional[str] = None) -> SRResult:
        """
        执行超分辨率重建

        :param img: 输入图像
        :param scale: 放大倍数
        :param method: 超分辨率方法（None时使用初始化时指定的方法）
        :return: 超分辨率结果
        """
        import time
        start_time = time.time()

        # 确定使用的方法
        sr_method = method if method is not None else self.method
        requested_method = sr_method

        # 记录原始图像尺寸
        original_size = (img.shape[1], img.shape[0])

        # 实际推理后端与降级原因：必须如实反映最终用了什么算法，
        # 空串表示没有发生降级（见 SRResult 的字段约定）
        backend = 'interpolation'
        fallback_reason = ''

        # 根据方法选择增强算法
        if sr_method == SRMethod.BICUBIC.value:
            sr_img = self._bicubic_upscale(img, scale)
        elif sr_method == SRMethod.LANCZOS.value:
            sr_img = self._lanczos_upscale(img, scale)
        elif sr_method == SRMethod.INTER_AREA.value:
            sr_img, used_method = self._inter_area_upscale(img, scale)
            if used_method != sr_method:
                # 放大时 INTER_AREA 会退化成最近邻，实际改用了 INTER_CUBIC，
                # 方法名必须如实反映实际算法
                sr_method = used_method
                fallback_reason = (f'放大时区域插值会退化，'
                                   f'已改用 {used_method} 插值')
        elif sr_method in [SRMethod.ESRGAN.value, SRMethod.SRGAN.value,
                           SRMethod.EDSR.value, SRMethod.REAL_ESRGAN.value]:
            # ========== 深度学习超分辨率代码位置 ==========
            # 深度学习超分：本工程未内置对应权重，改用双三次插值兜底
            # 当前实现：回退到双三次插值
            print(f"提示：深度学习超分辨率 {sr_method} 未内置权重，已自动降级为双三次插值")
            sr_img = self._bicubic_upscale(img, scale)
            # 方法名必须如实反映**实际使用的算法**，
            # 否则界面上会显示"ESRGAN"，但其实只是插值
            sr_method = SRMethod.BICUBIC.value
            fallback_reason = f'未内置 {requested_method} 权重，自动降级为双三次插值'
            # ========== 深度学习超分辨率代码结束 ==========
        else:
            # 默认使用双三次插值
            print(f"警告：未知方法 {sr_method}，使用双三次插值")
            sr_img = self._bicubic_upscale(img, scale)
            sr_method = SRMethod.BICUBIC.value
            fallback_reason = f'未知方法 {requested_method}，使用双三次插值'

        # 记录超分辨率图像尺寸
        sr_size = (sr_img.shape[1], sr_img.shape[0])

        # 计算处理时间
        processing_time = time.time() - start_time

        # 计算质量评分
        quality_score = self._calculate_quality_score(img, sr_img)

        return SRResult(
            sr_image=sr_img,
            scale=scale,
            method=sr_method,
            quality_score=quality_score,
            processing_time=processing_time,
            original_size=original_size,
            sr_size=sr_size,
            fallback_reason=fallback_reason,
            backend=backend,
        )

    def _bicubic_upscale(self, img: np.ndarray, scale: float) -> np.ndarray:
        """
        双三次插值上采样

        :param img: 输入图像
        :param scale: 放大倍数
        :return: 上采样后的图像
        """
        new_width = int(img.shape[1] * scale)
        new_height = int(img.shape[0] * scale)

        # 使用双三次插值
        sr_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)

        return sr_img

    def _lanczos_upscale(self, img: np.ndarray, scale: float) -> np.ndarray:
        """
        Lanczos重采样

        :param img: 输入图像
        :param scale: 放大倍数
        :return: 上采样后的图像
        """
        new_width = int(img.shape[1] * scale)
        new_height = int(img.shape[0] * scale)

        # 使用Lanczos重采样
        sr_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4)

        return sr_img

    def _inter_area_upscale(self, img: np.ndarray, scale: float) -> Tuple[np.ndarray, str]:
        """
        区域插值上采样

        注意：``INTER_AREA`` 是**缩小**用的插值方式，
        放大时 OpenCV 会退化成最近邻（块状），
        实测 2× 放大后与最近邻结果完全一致，既慢又糙。
        因此：缩小用 INTER_AREA，放大用 INTER_CUBIC。

        :param img: 输入图像
        :param scale: 放大倍数
        :return: (上采样后的图像, 实际使用的算法名)
            算法名必须与真正跑的插值一致 —— 报告成 "inter_area"
            而实际跑的是 INTER_CUBIC，界面上的方法名就是假的。
        """
        new_width = max(1, int(img.shape[1] * scale))
        new_height = max(1, int(img.shape[0] * scale))

        if scale >= 1.0:
            interp = cv2.INTER_CUBIC
            used = SRMethod.BICUBIC.value
        else:
            interp = cv2.INTER_AREA
            used = SRMethod.INTER_AREA.value

        sr_img = cv2.resize(img, (new_width, new_height), interpolation=interp)

        return sr_img, used

    def _calculate_quality_score(self, original: np.ndarray, sr: np.ndarray) -> float:
        """
        计算超分辨率质量评分

        :param original: 原始图像
        :param sr: 超分辨率图像
        :return: 质量评分 (0-1)
        """
        # 1. 计算梯度信息
        orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if len(original.shape) == 3 else original
        sr_gray = cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY) if len(sr.shape) == 3 else sr

        # 需要将原始图像下采样到与超分辨率图像相同的尺寸进行比较
        # 这里我们使用梯度信息作为评价指标
        orig_grad_x = cv2.Sobel(orig_gray, cv2.CV_64F, 1, 0, ksize=3)
        orig_grad_y = cv2.Sobel(orig_gray, cv2.CV_64F, 0, 1, ksize=3)
        orig_gradient = np.sqrt(orig_grad_x**2 + orig_grad_y**2)

        sr_grad_x = cv2.Sobel(sr_gray, cv2.CV_64F, 1, 0, ksize=3)
        sr_grad_y = cv2.Sobel(sr_gray, cv2.CV_64F, 0, 1, ksize=3)
        sr_gradient = np.sqrt(sr_grad_x**2 + sr_grad_y**2)

        # 2. 计算梯度增强比
        gradient_improvement = np.mean(sr_gradient) / np.mean(orig_gradient) if np.mean(orig_gradient) > 0 else 1.0

        # 3. 计算对比度改进
        orig_std = np.std(orig_gray)
        sr_std = np.std(sr_gray)
        contrast_improvement = sr_std / orig_std if orig_std > 0 else 1.0

        # ── 重新定义评分 ──
        #
        # 原式用"梯度/对比度相对原图提高了多少"打分，
        # 可插值类超分本来就不会产生新细节，梯度比 ≈ 1，
        # 于是 (ratio - 1) * 2 ≈ 0 → **评分恒为 0**，毫无信息量。
        #
        # 改成两个有物理意义的分量：
        #   1) 重建保真度：把 SR 图缩回原尺寸与原图比 PSNR（20 dB→0，40 dB→1）
        #   2) 细节增益：与双线性放大基线相比的梯度能量比（1.0→0，1.25→1）
        # 这样 bicubic / lanczos / nearest 能被区分开。

        # (1) 重建保真度
        psnr_score = 0.0
        if original.shape[:2] != sr.shape[:2]:
            back = cv2.resize(sr, (original.shape[1], original.shape[0]),
                              interpolation=cv2.INTER_AREA)
        else:
            back = sr
        if len(original.shape) == 3:
            back_gray = cv2.cvtColor(back.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        else:
            back_gray = back.astype(np.uint8)
        mse = float(np.mean((back_gray.astype(np.float64) - orig_gray.astype(np.float64)) ** 2))
        if mse > 1e-9:
            psnr = 20.0 * np.log10(255.0 / np.sqrt(mse))
            psnr_score = float(np.clip((psnr - 20.0) / 20.0, 0.0, 1.0))

        # (2) 细节增益（相对双线性基线）
        baseline = cv2.resize(original, (sr.shape[1], sr.shape[0]),
                              interpolation=cv2.INTER_LINEAR)
        baseline_gray = cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY) \
            if len(original.shape) == 3 else baseline
        b_gx = cv2.Sobel(baseline_gray, cv2.CV_64F, 1, 0, ksize=3)
        b_gy = cv2.Sobel(baseline_gray, cv2.CV_64F, 0, 1, ksize=3)
        base_grad = float(np.mean(np.sqrt(b_gx ** 2 + b_gy ** 2)))
        detail_score = 0.0
        if base_grad > 1e-9:
            ratio = float(np.mean(sr_gradient)) / base_grad
            detail_score = float(np.clip((ratio - 1.0) / 0.25, 0.0, 1.0))

        quality_score = 0.7 * psnr_score + 0.3 * detail_score

        return float(quality_score)

    def enhance_batch(self,
                    images: List[np.ndarray],
                    scale: float = 2.0,
                    method: Optional[str] = None) -> List[SRResult]:
        """
        批量超分辨率增强

        :param images: 输入图像列表
        :param scale: 放大倍数
        :param method: 超分辨率方法
        :return: 超分辨率结果列表
        """
        results = []
        for i, img in enumerate(images):
            print(f"处理图像 {i+1}/{len(images)}...")
            result = self.enhance(img, scale, method)
            results.append(result)

        return results


# ============================================================================
# 深度学习超分辨率：架构与推理基础设施
# ============================================================================

#: RRDBNet 相关类的缓存（``_load_rrdb_classes()`` 首次调用时构建，避免 import 即加载 torch）
_RRDB_CLASSES: Optional[Dict[str, Any]] = None


def _load_rrdb_classes() -> Dict[str, Any]:
    """
    构建 ESRGAN 的 ``RRDBNet`` 架构类（懒加载，仅在真正需要 torch 时才 import）

    架构与 Real-ESRGAN 官方 ``RRDBNet`` 一致::

        conv_first → body(RRDB × num_block) → conv_body → conv_up1/conv_up2(×2 上采样)
        → conv_hr → conv_last

    其中：
    * ``ResidualDenseBlock``：5 个 3×3 卷积逐级拼接特征，最后 ``x5 * 0.2 + x``；
    * ``RRDB``：3 个 RDB 串联，整体再 ``out * 0.2 + x``；
    * 上采样使用 ``F.interpolate(scale_factor=2, mode='nearest')`` + 卷积；
    * ``scale=2`` 时内部做 ``pixel_unshuffle(2)``（输入通道 3→12），
      ``scale=1`` 时做 ``pixel_unshuffle(4)``（输入通道 3→48），
      与官方 checkpoint 的 ``conv_first`` 形状兼容。

    :return: ``{'ResidualDenseBlock':…, 'RRDB':…, 'RRDBNet':…}``
    :raises RuntimeError: 未安装 torch 时抛出
    """
    global _RRDB_CLASSES
    if _RRDB_CLASSES is not None:
        return _RRDB_CLASSES

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as exc:  # pragma: no cover - 取决于运行环境
        raise RuntimeError(f"未安装 PyTorch，无法使用深度学习超分辨率：{exc}") from exc

    class ResidualDenseBlock(nn.Module):
        """密集残差块（RDB）：逐级拼接特征后残差相加，残差系数 0.2"""

        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        """残差中的残差密集块（RRDB）：3 个 RDB 串联，整体残差系数 0.2"""

        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

        def forward(self, x):
            out = self.rdb3(self.rdb2(self.rdb1(x)))
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        """
        ESRGAN 主干网络（与 Real-ESRGAN 官方 RRDBNet 结构一致）

        :param num_in_ch: 输入通道数（默认 3）
        :param num_out_ch: 输出通道数（默认 3）
        :param num_feat: 主干特征通道数（默认 64）
        :param num_block: RRDB 数量（默认 23）
        :param num_grow_ch: 密集块每层增长通道数（默认 32）
        :param scale: 超分辨率倍率（4 / 2 / 1）
        :param trunk_scale: 主干残差系数。默认 0.2（原始 ESRGAN 设计）；
            若加载的是 BasicSR / Real-ESRGAN 官方权重（其主干残差系数为 1.0），
            构造时传入 ``trunk_scale=1.0``。
        """

        def __init__(self,
                     num_in_ch: int = 3,
                     num_out_ch: int = 3,
                     num_feat: int = 64,
                     num_block: int = 23,
                     num_grow_ch: int = 32,
                     scale: int = 4,
                     trunk_scale: float = 0.2):
            super().__init__()
            self.scale = scale
            self.trunk_scale = trunk_scale

            if scale == 2:
                # pixel_unshuffle(2)：3 → 3*2^2 = 12 通道
                in_ch = num_in_ch * 4
            elif scale == 1:
                # pixel_unshuffle(4)：3 → 3*4^2 = 48 通道
                in_ch = num_in_ch * 16
            else:
                in_ch = num_in_ch

            self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            if self.scale == 2:
                feat = F.pixel_unshuffle(x, 2)
            elif self.scale == 1:
                feat = F.pixel_unshuffle(x, 4)
            else:
                feat = x

            feat = self.conv_first(feat)
            body_feat = self.conv_body(self.body(feat))
            feat = feat + body_feat * self.trunk_scale
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
            out = self.conv_last(self.lrelu(self.conv_hr(feat)))
            return out

    _RRDB_CLASSES = {
        'ResidualDenseBlock': ResidualDenseBlock,
        'RRDB': RRDB,
        'RRDBNet': RRDBNet,
    }
    return _RRDB_CLASSES


def build_rrdbnet(num_in_ch: int = 3,
                  num_out_ch: int = 3,
                  num_feat: int = 64,
                  num_block: int = 23,
                  num_grow_ch: int = 32,
                  scale: int = 4,
                  trunk_scale: float = 0.2):
    """
    创建 ESRGAN ``RRDBNet`` 实例（懒加载 torch）

    :param num_in_ch: 输入通道数
    :param num_out_ch: 输出通道数
    :param num_feat: 主干特征通道数
    :param num_block: RRDB 数量
    :param num_grow_ch: 密集块增长通道数
    :param scale: 超分辨率倍率
    :param trunk_scale: 主干残差系数
    :return: ``RRDBNet`` 实例（未训练）
    """
    net_cls = _load_rrdb_classes()['RRDBNet']
    return net_cls(num_in_ch=num_in_ch,
                   num_out_ch=num_out_ch,
                   num_feat=num_feat,
                   num_block=num_block,
                   num_grow_ch=num_grow_ch,
                   scale=scale,
                   trunk_scale=trunk_scale)


def __getattr__(name):
    """模块级懒加载：``RRDBNet`` / ``RRDB`` / ``ResidualDenseBlock`` 按需构建"""
    if name in ('ResidualDenseBlock', 'RRDB', 'RRDBNet'):
        return _load_rrdb_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ---------------------------------------------------------------------------
# ONNX 文件解析（只解析必要的 graph 输入/输出形状，不依赖 onnx 包）
# ---------------------------------------------------------------------------

def _pb_varint(data: bytes, pos: int) -> Tuple[int, int]:
    """读取 protobuf varint，返回 (值, 新位置)"""
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError('protobuf 数据被截断')
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _pb_fields(data: bytes):
    """遍历 protobuf 字段，产出 (字段号, wire 类型, 值)"""
    pos = 0
    size = len(data)
    while pos < size:
        key, pos = _pb_varint(data, pos)
        field, wire = key >> 3, key & 0x07
        if wire == 0:
            value, pos = _pb_varint(data, pos)
            yield field, wire, value
        elif wire == 1:
            yield field, wire, data[pos:pos + 8]
            pos += 8
        elif wire == 2:
            length, pos = _pb_varint(data, pos)
            yield field, wire, data[pos:pos + length]
            pos += length
        elif wire == 5:
            yield field, wire, data[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f'不支持的 protobuf wire type: {wire}')


def _onnx_value_info_shape(data: bytes) -> Optional[List[Optional[int]]]:
    """从 ONNX ``ValueInfoProto`` 中提取张量形状（动态维为 None）"""
    for field, _wire, value in _pb_fields(data):
        if field != 2:      # ValueInfoProto.type
            continue
        for f2, _w2, v2 in _pb_fields(value):
            if f2 != 1:     # TypeProto.tensor_type
                continue
            dims: List[Optional[int]] = []
            for f3, _w3, v3 in _pb_fields(v2):
                if f3 != 2:  # TypeProto.Tensor.shape
                    continue
                for f4, _w4, v4 in _pb_fields(v3):
                    if f4 != 1:  # TensorShapeProto.dim
                        continue
                    size: Optional[int] = None
                    for f5, _w5, v5 in _pb_fields(v4):
                        if f5 == 1:  # Dimension.dim_value
                            size = int(v5)
                    dims.append(size)
            return dims
    return None


def read_onnx_io(path: str) -> Tuple[List[Tuple[Optional[str], Optional[List[Optional[int]]]]],
                                     List[Tuple[Optional[str], Optional[List[Optional[int]]]]]]:
    """
    读取 ONNX 文件的 graph 输入 / 输出

    :param path: ONNX 文件路径
    :return: ``(inputs, outputs)``，每项为 ``(名字, 形状)``，形状中动态维为 ``None``
    """
    with open(path, 'rb') as fp:
        data = fp.read()

    graph = None
    for field, _wire, value in _pb_fields(data):
        if field == 7:      # ModelProto.graph
            graph = value
            break
    if graph is None:
        raise ValueError('不是合法的 ONNX 文件（缺少 graph 字段）')

    inputs: List[bytes] = []
    outputs: List[bytes] = []
    for field, _wire, value in _pb_fields(graph):
        if field == 11:    # GraphProto.input
            inputs.append(value)
        elif field == 12:  # GraphProto.output
            outputs.append(value)

    def _collect(raw_list: List[bytes]) -> List[Tuple[Optional[str], Optional[List[Optional[int]]]]]:
        items = []
        for raw in raw_list:
            name: Optional[str] = None
            for field, _wire, value in _pb_fields(raw):
                if field == 1:  # ValueInfoProto.name
                    name = value.decode('utf-8', 'replace')
            items.append((name, _onnx_value_info_shape(raw)))
        return items

    return _collect(inputs), _collect(outputs)


def _ramp_window(length: int, overlap: int) -> np.ndarray:
    """
    生成一维融合窗：两端 ``overlap`` 个像素做余弦渐变，中间恒为 1

    渐变使用升余弦 ``0.5 * (1 - cos(pi * t))``，在块边缘处平滑过渡到 0，
    相邻两块在同一位置权重互补，从而避免拼接硬接缝。

    :param length: 窗长度（输入块边长）
    :param overlap: 渐变区长度（输入块边长单位）
    :return: float32 窗向量
    """
    window = np.ones(max(1, length), dtype=np.float32)
    ov = int(min(max(overlap, 0), max(0, length // 2)))
    if ov <= 0:
        return window
    idx = np.arange(ov, dtype=np.float64)
    ramp = (0.5 * (1.0 - np.cos(np.pi * (idx + 1.0) / (ov + 1.0)))).astype(np.float32)
    window[:ov] = ramp
    window[-ov:] = ramp[::-1]
    return window


def _tile_positions(total: int, tile: int, step: int) -> List[int]:
    """
    计算分块左上角坐标，保证覆盖整幅图像且相邻块重叠 ``tile - step`` 像素

    :param total: 图像边长
    :param tile: 块边长
    :param step: 步长（块边长 - 重叠）
    :return: 起始坐标列表（升序）
    """
    if total <= tile:
        return [0]
    positions = list(range(0, total - tile + 1, step))
    if positions[-1] != total - tile:
        positions.append(total - tile)
    return positions


class DeepLearningSREnhancer:
    """
    深度学习超分辨率增强器（真实可用实现）

    支持两条推理路径：

    1. **ONNX 路径**：``cv2.dnn.readNetFromONNX`` 加载标准 ESRGAN / RealESRGAN 的
       x4 ONNX 权重，输入 NCHW / float32 / 归一化到 [0,1]，输出 RGB。
    2. **PyTorch 路径**：用本文件实现的 ``RRDBNet`` 加载 Real-ESRGAN 官方格式的
       ``.pth`` / ``.pt`` 权重（自动剥离 ``params_ema`` / ``params`` / ``module.`` 前缀）。

    两条路径都采用**分块推理 + 重叠余弦窗加权融合**，整帧 1080p 也不会爆内存。

    找不到权重时**不会静默假装成功**：``self.available`` 为 ``False``，
    ``self.reason`` 给出原因，``enhance()`` 退化为双三次插值，
    ``SRResult.method`` 如实写成 ``'bicubic'``，``SRResult.fallback_reason`` 说明原因。
    """

    #: ONNX 权重的文件名关键字
    ONNX_KEYWORDS = ('esrgan', 'realesrgan', 'real_esrgan', 'srgan', 'edsr', 'fsrcnn')
    #: PyTorch 权重的文件名关键字
    TORCH_KEYWORDS = ('esrgan', 'realesrgan', 'real_esrgan', 'rrdb')

    def __init__(self,
                 model_path: str = None,
                 method: str = "esrgan",
                 tile_size: Optional[int] = None,
                 overlap: int = 16,
                 device: Optional[str] = None,
                 trunk_scale: Optional[float] = None):
        """
        初始化深度学习超分辨率增强器

        :param model_path: 权重文件路径（.onnx 或 .pth/.pt）。为 ``None`` 时自动搜索
        :param method: 超分辨率方法名（esrgan / realesrgan / srgan / edsr …）
        :param tile_size: PyTorch 路径的分块边长（ONNX 路径由模型输入尺寸决定）
        :param overlap: 相邻块的重叠像素数（16~32 为宜）
        :param device: 推理设备（'cpu' / 'cuda'），None 表示自动选择
        :param trunk_scale: RRDBNet 主干残差系数；None 表示按权重格式自动判断
            （含 ``params_ema``/``params`` 的官方 Real-ESRGAN 权重用 1.0，
            其余用 ESRGAN 原始设计的 0.2）
        """
        self.model_path = model_path
        self.method = method
        self.model = None            # 加载成功的模型（nn.Module 或 cv2.dnn.Net）
        self.net = None              # ONNX 路径的 cv2.dnn.Net
        self.backend = ''            # 'onnx' / 'torch' / ''
        self.available = False       # 是否具备可用的深度学习推理能力
        self.reason = ''             # 不可用时的原因
        self.model_scale = 4         # 模型的超分辨率倍率
        self.model_input_size = (0, 0)  # 模型输入块尺寸 (宽, 高)；ONNX 路径固定
        self.overlap = int(max(0, overlap))
        self.tile_size = int(tile_size) if tile_size else 128
        self.trunk_scale = trunk_scale
        self.detected_method = ''   # 依据权重文件名识别出的实际算法名

        # torch 是可选依赖：没有安装时不能直接 torch.cuda.is_available()
        # （否则构造函数就抛 NameError，整个类根本用不了）
        try:
            import torch  # noqa: F401  (可选依赖)
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        except Exception:
            self.device = device or "cpu"

        # 立即尝试加载权重（失败不会抛异常，只是标记为不可用）
        self.load_model()

    # ------------------------------------------------------------------
    # 权重搜索
    # ------------------------------------------------------------------
    def _search_dirs(self) -> List[str]:
        """返回权重搜索目录列表（models/ 与 models/superresolution/）"""
        dirs: List[str] = []
        root = None
        try:
            from ..utils.app_paths import get_bundle_root, get_resource_root
            root = get_bundle_root()
            extra = os.path.join(get_resource_root(), "models")
        except Exception:
            # 兜底：Core/superresolution/super_resolution.py → 仓库根
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            extra = None

        candidates = [os.path.join(root, "models"),
                      os.path.join(root, "models", "superresolution")]
        if extra:
            candidates.append(extra)
            candidates.append(os.path.join(extra, "superresolution"))

        for path in candidates:
            if path and path not in dirs:
                dirs.append(path)
        return [d for d in dirs if os.path.isdir(d)]

    def search_model_path(self) -> Optional[str]:
        """
        自动搜索超分辨率权重文件

        优先返回 ONNX 权重（部署更轻、不依赖 torch），其次是 PyTorch 权重。

        :return: 权重文件绝对路径；未找到时返回 ``None``
        """
        onnx_hits: List[str] = []
        torch_hits: List[str] = []
        for directory in self._search_dirs():
            try:
                names = sorted(os.listdir(directory))
            except OSError:
                continue
            for name in names:
                path = os.path.join(directory, name)
                if not os.path.isfile(path):
                    continue
                low = name.lower()
                if low.endswith(".onnx") and any(k in low for k in self.ONNX_KEYWORDS):
                    onnx_hits.append(path)
                elif low.endswith((".pth", ".pt")) and any(k in low for k in self.TORCH_KEYWORDS):
                    torch_hits.append(path)

        if onnx_hits:
            return onnx_hits[0]
        if torch_hits:
            return torch_hits[0]
        return None

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------
    def load_model(self) -> bool:
        """
        加载深度学习模型（ONNX 或 PyTorch）

        加载失败**不会抛异常**，而是把原因写入 ``self.reason`` 并把
        ``self.available`` 置为 ``False``。

        :return: 加载成功返回 ``True``
        """
        self.available = False
        self.reason = ''
        self.model = None
        self.net = None
        self.backend = ''

        path = self.model_path
        if path is None:
            path = self.search_model_path()
            if path is None:
                self.reason = (
                    "未找到超分辨率权重：请把 ESRGAN/Real-ESRGAN 的 .onnx 权重放到 "
                    "models/ 或 models/superresolution/ 下（文件名需包含 "
                    f"{'/'.join(self.ONNX_KEYWORDS)} 之一），"
                    "或把 .pth/.pt 权重放到同目录（文件名需包含 "
                    f"{'/'.join(self.TORCH_KEYWORDS)} 之一）"
                )
                return False
            self.model_path = path

        if not os.path.isfile(path):
            self.reason = f"权重文件不存在: {path}"
            return False

        try:
            if path.lower().endswith(".onnx"):
                ok = self._load_onnx(path)
            else:
                ok = self._load_torch(path)
        except Exception as exc:
            self.reason = f"加载权重失败({type(exc).__name__}): {exc}"
            return False

        self.available = bool(ok)
        if not self.available and not self.reason:
            self.reason = f"权重加载失败: {path}"
        if self.available:
            # 依据文件名如实标注实际使用的算法（SRResult.method 不能名不副实）
            self.detected_method = self._detect_method_from_path(path) or self.method
        return self.available

    def _load_onnx(self, path: str) -> bool:
        """加载 ONNX 权重（cv2.dnn），并解析输入尺寸与倍率"""
        self.net = cv2.dnn.readNetFromONNX(path)
        self.model = self.net
        self.backend = 'onnx'

        in_w, in_h, scale = self._detect_onnx_geometry(path, self.net)
        self.model_input_size = (in_w, in_h)
        self.model_scale = scale
        return True

    def _detect_onnx_geometry(self, path: str, net) -> Tuple[int, int, int]:
        """
        解析 ONNX 的输入尺寸与超分辨率倍率

        优先直接解析 ONNX protobuf（graph.input / graph.output 的静态维度），
        解析失败时退化为"按常见倍率试喂"的探测方式。

        :param path: ONNX 文件路径
        :param net: 已加载的 cv2.dnn.Net
        :return: (输入宽, 输入高, 超分倍率)
        """
        try:
            onnx_inputs, onnx_outputs = read_onnx_io(path)
        except Exception:
            onnx_inputs, onnx_outputs = [], []

        in_shape = None
        for _name, shape in onnx_inputs:
            if shape is None or len(shape) != 4:
                continue
            if shape[0] in (None, 1) and shape[1] in (None, 1, 3):
                in_shape = shape
                break
        out_shape = None
        for _name, shape in onnx_outputs:
            if shape is None or len(shape) != 4:
                continue
            out_shape = shape
            break

        if in_shape is not None and in_shape[2] and in_shape[3]:
            in_h, in_w = int(in_shape[2]), int(in_shape[3])
            if out_shape is not None and out_shape[2] and out_shape[3]:
                out_h, out_w = int(out_shape[2]), int(out_shape[3])
                scale = self._infer_scale_with_padding(in_h, in_w, out_h, out_w)
                if scale:
                    return in_w, in_h, scale
            return in_w, in_h, 4

        # ── 兜底：探测法 ──
        out_hw = self._probe_onnx_output_hw(net)
        if out_hw is None:
            raise ValueError('无法确定 ONNX 模型的输入尺寸（动态维度且探测失败）')
        out_h, out_w = out_hw
        for scale in (4, 3, 2):
            if out_h % scale == 0 and out_w % scale == 0:
                cand_h, cand_w = out_h // scale, out_w // scale
                if self._try_onnx_forward(net, cand_w, cand_h):
                    return cand_w, cand_h, scale
        raise ValueError('无法确定 ONNX 模型的输入尺寸')

    @staticmethod
    def _infer_scale_with_padding(in_h: int, in_w: int,
                                  out_h: int, out_w: int) -> Optional[int]:
        """
        推断 ONNX 模型的超分辨率倍率（兼容模型内部带 padding 的导出）

        两种常见形态：

        * ``输出 = 输入 * 倍率``（最常见）；
        * ``输出 = (输入 + 2 * pad) * 倍率``——部分 ESRGAN ONNX 导出会在网络
          内部先对输入做 16 像素填充（用来消除边界效应），输出因此多出一圈，
          推理时需要把多出来的部分居中裁掉。

        :param in_h: 输入高
        :param in_w: 输入宽
        :param out_h: 输出高
        :param out_w: 输出宽
        :return: 倍率；无法判定时返回 ``None``
        """
        for scale in (4, 3, 2):
            if out_h == in_h * scale and out_w == in_w * scale:
                return scale
        for scale in (4, 3, 2):
            if out_h % scale or out_w % scale:
                continue
            pad_h = (out_h // scale - in_h)
            pad_w = (out_w // scale - in_w)
            if pad_h >= 0 and pad_w >= 0 and pad_h % 2 == 0 and pad_w % 2 == 0:
                return scale
        return None

    @staticmethod
    def _probe_onnx_output_hw(net) -> Optional[Tuple[int, int]]:
        """用 cv2 的层形状信息探测 ONNX 输出的高宽"""
        try:
            names = net.getUnconnectedOutLayersNames()
            shapes = net.getLayerShapes(names)
        except Exception:
            return None
        for shape in shapes or []:
            shape = list(shape)
            if len(shape) == 4 and shape[2] > 0 and shape[3] > 0:
                return int(shape[2]), int(shape[3])
        return None

    @staticmethod
    def _try_onnx_forward(net, width: int, height: int) -> bool:
        """尝试以给定尺寸喂一次前向，确认尺寸是否匹配"""
        try:
            blob = np.zeros((1, 3, height, width), dtype=np.float32)
            net.setInput(blob)
            out = net.forward()
            return out is not None and out.size > 0
        except Exception:
            return False

    def _load_torch(self, path: str) -> bool:
        """加载 PyTorch 权重（Real-ESRGAN 官方 ckpt 或裸 state_dict）"""
        import torch

        ckpt = self._torch_load_any(path)

        module = None
        state = None
        official = False
        if isinstance(ckpt, torch.nn.Module):
            module = ckpt
        elif isinstance(ckpt, dict):
            for key in ('params_ema', 'params', 'state_dict', 'model', 'net', 'generator'):
                if key not in ckpt:
                    continue
                value = ckpt[key]
                if isinstance(value, torch.nn.Module):
                    module = value
                    break
                if isinstance(value, dict) and state is None:
                    state = value
                    # params_ema / params 是 Real-ESRGAN(BasicSR) 官方 ckpt 的固定格式，
                    # 其主干残差系数为 1.0（原始 ESRGAN 论文版本为 0.2）
                    official = key in ('params_ema', 'params')
            if module is None and state is None and ckpt:
                if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                    state = ckpt

        if module is not None:
            self.model = module.to(self.device)
            self.backend = 'torch'
            self.model_scale = int(getattr(module, 'scale', 4) or 4)
            self.model_input_size = (0, 0)
            return True

        if state is None:
            raise ValueError('权重文件中未找到 state_dict 或 nn.Module')

        state = self._strip_state_dict_prefix(state)
        self.model = self._build_model_from_state_dict(state, official=official)
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(self.device)
        self.model.eval()
        self.backend = 'torch'
        self.model_input_size = (0, 0)
        return True

    @staticmethod
    def _detect_method_from_path(path: str) -> str:
        """
        根据权重文件名推断实际使用的算法名（用于如实填写 ``SRResult.method``）

        :param path: 权重文件路径
        :return: 算法名；无法识别时返回空串
        """
        name = os.path.basename(path).lower()
        for keyword, method in (('realesrgan', SRMethod.REAL_ESRGAN.value),
                                ('real_esrgan', SRMethod.REAL_ESRGAN.value),
                                ('esrgan', SRMethod.ESRGAN.value),
                                ('srgan', SRMethod.SRGAN.value),
                                ('edsr', SRMethod.EDSR.value),
                                ('fsrcnn', 'fsrcnn'),
                                ('rrdb', SRMethod.ESRGAN.value)):
            if keyword in name:
                return method
        return ''

    @staticmethod
    def _torch_load_any(path: str):
        """兼容新旧两种 ``torch.load`` 安全策略"""
        import torch
        try:
            return torch.load(path, map_location='cpu', weights_only=True)
        except Exception:
            return torch.load(path, map_location='cpu', weights_only=False)

    @staticmethod
    def _strip_state_dict_prefix(state: Dict[str, Any]) -> Dict[str, Any]:
        """剥离 ``params_ema.`` / ``params.`` / ``module.`` 等前缀"""
        prefixes = ('module.', 'params_ema.', 'params.', 'model.', 'net.')
        cleaned: Dict[str, Any] = {}
        for key, value in state.items():
            new_key = key
            changed = True
            while changed:
                changed = False
                for prefix in prefixes:
                    if new_key.startswith(prefix):
                        new_key = new_key[len(prefix):]
                        changed = True
                        break
            cleaned[new_key] = value
        return cleaned

    def _build_model_from_state_dict(self, state: Dict[str, Any], official: bool = False):
        """
        根据 state_dict 的张量形状反推网络结构并构建模型

        :param state: 权重字典
        :param official: 是否为 Real-ESRGAN(BasicSR) 官方格式（主干残差系数 1.0）
        :return: ``RRDBNet`` 实例
        """
        import torch

        conv_first = state.get('conv_first.weight')
        if conv_first is None:
            raise ValueError('权重中缺少 conv_first.weight，不是 RRDBNet 权重')
        num_feat = int(conv_first.shape[0])
        in_ch = int(conv_first.shape[1])

        # scale: conv_first 输入通道 3 → x4，12 → x2，48 → x1
        if in_ch == 3:
            scale = 4
        elif in_ch == 12:
            scale = 2
        elif in_ch == 48:
            scale = 1
        else:
            raise ValueError(f'无法识别的 conv_first 输入通道数: {in_ch}')

        num_block = 0
        grow_ch = 32
        for key, tensor in state.items():
            if key.startswith('body.') and key.endswith('rdb1.conv1.weight'):
                try:
                    num_block = max(num_block, int(key.split('.')[1]) + 1)
                except (ValueError, IndexError):
                    continue
            if key == 'body.0.rdb1.conv2.weight':
                # conv2 的输出通道数即每层增长通道数
                grow_ch = int(tensor.shape[0])
        if num_block <= 0:
            num_block = 23

        trunk_scale = self.trunk_scale
        if trunk_scale is None:
            # 官方 Real-ESRGAN（BasicSR）主干残差系数为 1.0，原始 ESRGAN 论文版本为 0.2
            trunk_scale = 1.0 if official else 0.2

        model = build_rrdbnet(num_in_ch=3,
                              num_out_ch=3,
                              num_feat=num_feat,
                              num_block=num_block,
                              num_grow_ch=max(1, grow_ch),
                              scale=scale,
                              trunk_scale=trunk_scale)
        return model

    # ------------------------------------------------------------------
    # 显式加载入口
    # ------------------------------------------------------------------
    def load_state_dict(self, state_dict: Dict[str, Any]) -> bool:
        """
        直接用 ``state_dict`` 加载模型（``strict=True``）

        :param state_dict: 权重字典（可带 ``params_ema`` / ``params`` / ``module.`` 前缀）
        :return: 加载成功返回 ``True``
        """
        import torch
        state = self._strip_state_dict_prefix(state_dict)
        model = self._build_model_from_state_dict(state)
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device)
        self.model.eval()
        self.backend = 'torch'
        self.model_scale = int(getattr(model, 'scale', 4) or 4)
        self.model_input_size = (0, 0)
        self.available = True
        self.reason = ''
        return True

    def load_model_object(self, module) -> bool:
        """
        直接使用一个已实例化的 ``nn.Module``（整模型权重入口）

        :param module: ``torch.nn.Module`` 实例
        :return: 加载成功返回 ``True``
        """
        self.model = module.to(self.device)
        if hasattr(self.model, 'eval'):
            self.model.eval()
        self.backend = 'torch'
        self.model_scale = int(getattr(self.model, 'scale', 4) or 4)
        self.model_input_size = (0, 0)
        self.available = True
        self.reason = ''
        return True

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------
    def _tile_shape(self) -> Tuple[int, int]:
        """返回分块尺寸 (宽, 高)"""
        if self.backend == 'onnx' and self.model_input_size != (0, 0):
            return self.model_input_size
        size = max(16, self.tile_size)
        # 兼容 scale=1/2 模型的 pixel_unshuffle（需 4 的倍数）
        return size, size

    def _infer_tile(self, tile: np.ndarray) -> np.ndarray:
        """
        对单个块做前向推理

        :param tile: BGR uint8 块
        :return: BGR float32 块（取值 0~1），尺寸为 ``(块高*倍率, 块宽*倍率)``
        """
        if self.backend == 'onnx':
            return self._infer_tile_onnx(tile)
        if self.backend == 'torch':
            return self._infer_tile_torch(tile)
        raise RuntimeError('没有可用的深度学习模型')

    def _infer_tile_onnx(self, tile: np.ndarray) -> np.ndarray:
        """ONNX（cv2.dnn）单块推理"""
        rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        # blobFromImage(image, scalefactor, size, mean, swapRB, crop)
        blob = cv2.dnn.blobFromImage(rgb, 1.0 / 255.0, (width, height), (0.0, 0.0, 0.0),
                                     False, False)
        self.net.setInput(blob)
        out = self.net.forward()

        arr = np.asarray(out)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3:
            if arr.shape[0] in (1, 3):
                arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        arr = np.clip(arr[..., :3].astype(np.float32), 0.0, 1.0)
        bgr = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return bgr.astype(np.float32) / 255.0

    def _infer_tile_torch(self, tile: np.ndarray) -> np.ndarray:
        """PyTorch RRDBNet 单块推理"""
        import torch

        rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(tensor)

        arr = output.detach().float().cpu().numpy()[0]
        arr = np.transpose(arr, (1, 2, 0))
        arr = np.clip(arr[..., :3], 0.0, 1.0)
        bgr = cv2.cvtColor((arr * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return bgr.astype(np.float32) / 255.0

    @staticmethod
    def _crop_padding(tile_out: np.ndarray, expect_h: int, expect_w: int) -> np.ndarray:
        """
        裁掉模型输出自带的 padding

        很多 ESRGAN ONNX 导出在网络内部做了 16 像素填充，输出会比
        ``输入 * 倍率`` 大一圈；这里按居中裁剪把多余部分去掉。

        :param tile_out: 模型输出
        :param expect_h: 期望高度
        :param expect_w: 期望宽度
        :return: 裁剪后的输出
        """
        h, w = tile_out.shape[:2]
        if h > expect_h:
            top = (h - expect_h) // 2
            tile_out = tile_out[top:top + expect_h, ...]
        elif h < expect_h:
            tile_out = np.pad(tile_out, ((0, expect_h - h), (0, 0), (0, 0)), mode='edge')
        h, w = tile_out.shape[:2]
        if w > expect_w:
            left = (w - expect_w) // 2
            tile_out = tile_out[:, left:left + expect_w, ...]
        elif w < expect_w:
            tile_out = np.pad(tile_out, ((0, 0), (0, expect_w - w), (0, 0)), mode='edge')
        return tile_out

    def _run_tiled(self, img: np.ndarray, model_scale: int) -> np.ndarray:
        """
        分块推理 + 重叠加权融合

        算法：
        1. 按块尺寸（步长 = 块尺寸 - 重叠）把图像切成网格，边缘用反射填充补齐；
        2. 逐块推理，块的输出按余弦窗加权累加到输出画布上；
        3. 由于融合窗可分离（x 方向与 y 方向独立），先在 x 方向除以 x 权重和、
           再在 y 方向除以 y 权重和即可得到归一化结果；
        4. y 方向用**滚动缓冲**，只保留"未来还可能被后续块覆盖"的若干行，
           避免为整幅 4× 图分配 float32 画布（1080p×4 时可省下约 400MB）。

        :param img: BGR uint8 输入图像
        :param model_scale: 模型倍率
        :return: BGR uint8 超分辨率图像
        """
        tile_w, tile_h = self._tile_shape()
        overlap = int(min(max(self.overlap, 0), max(0, min(tile_w, tile_h) // 2 - 1)))

        height, width = img.shape[:2]
        step_y = max(1, tile_h - overlap)
        step_x = max(1, tile_w - overlap)
        ys = _tile_positions(height, tile_h, step_y)
        xs = _tile_positions(width, tile_w, step_x)

        padded_h = ys[-1] + tile_h
        padded_w = xs[-1] + tile_w
        padded = img
        if padded_h > height or padded_w > width:
            padded = cv2.copyMakeBorder(img,
                                        0, max(0, padded_h - height),
                                        0, max(0, padded_w - width),
                                        cv2.BORDER_REFLECT_101)

        scale = int(model_scale)
        out_h = padded_h * scale
        out_w = padded_w * scale

        # 融合窗（输出坐标：输入坐标的窗按倍率拉伸）
        win_y = np.repeat(_ramp_window(tile_h, overlap), scale)
        win_x = np.repeat(_ramp_window(tile_w, overlap), scale)

        # x 方向权重和（1D，逐列）
        sum_x = np.zeros(out_w, dtype=np.float32)
        for x0 in xs:
            sum_x[x0 * scale:(x0 + tile_w) * scale] += win_x
        sum_x = np.maximum(sum_x, 1e-6)

        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)

        # y 方向滚动累加缓冲
        acc = np.zeros((0, out_w, 3), dtype=np.float32)
        wacc = np.zeros((0, out_w), dtype=np.float32)
        row_lo = 0  # acc 第一行对应的输出行号

        for idx, y0 in enumerate(ys):
            # 1) 先在 x 方向把同一行的所有块融合成一条带
            strip = np.zeros((tile_h * scale, out_w, 3), dtype=np.float32)
            for x0 in xs:
                tile = padded[y0:y0 + tile_h, x0:x0 + tile_w]
                sr_tile = self._infer_tile(tile)
                sr_tile = self._crop_padding(sr_tile, tile_h * scale, tile_w * scale)
                strip[:, x0 * scale:(x0 + tile_w) * scale, :] += sr_tile * win_x[None, :, None]
            strip /= sum_x[None, :, None]

            # 2) 再在 y 方向累加进滚动缓冲
            need = (y0 + tile_h) * scale - row_lo
            if acc.shape[0] < need:
                extra = need - acc.shape[0]
                acc = np.concatenate(
                    [acc, np.zeros((extra, out_w, 3), dtype=np.float32)], axis=0)
                wacc = np.concatenate(
                    [wacc, np.zeros((extra, out_w), dtype=np.float32)], axis=0)

            start = y0 * scale - row_lo
            acc[start:start + tile_h * scale] += strip * win_y[:, None, None]
            wacc[start:start + tile_h * scale] += win_y[:, None]

            # 3) 结算"后续块不会再覆盖"的行
            next_start = ys[idx + 1] * scale if idx + 1 < len(ys) else out_h
            ready = next_start - row_lo
            if ready > 0:
                values = acc[:ready] / np.maximum(wacc[:ready], 1e-6)[:, :, None]
                canvas[row_lo:row_lo + ready] = np.clip(values * 255.0, 0, 255).astype(np.uint8)
                acc = acc[ready:]
                wacc = wacc[ready:]
                row_lo = next_start

        # 4) 裁掉反射填充出来的部分
        return canvas[:height * scale, :width * scale]

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def enhance(self,
                img: np.ndarray,
                scale: float = 4.0) -> SRResult:
        """
        使用深度学习模型进行超分辨率

        模型不可用时退化为双三次插值：``SRResult.method`` 如实写成 ``'bicubic'``，
        ``SRResult.fallback_reason`` 给出退化原因。

        :param img: 输入图像（BGR uint8）
        :param scale: 目标放大倍数
        :return: 超分辨率结果
        """
        import time
        start_time = time.time()

        if img is None or not isinstance(img, np.ndarray) or img.size == 0:
            raise ValueError('输入图像无效')
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        original_size = (img.shape[1], img.shape[0])

        if not self.available:
            # ── 诚实的降级路径 ──
            sr_img = self._bicubic_fallback(img, scale)
            quality = SuperResolutionEnhancer(method='bicubic')._calculate_quality_score(img, sr_img)
            return SRResult(
                sr_image=sr_img,
                scale=scale,
                method='bicubic',
                quality_score=quality,
                processing_time=time.time() - start_time,
                original_size=original_size,
                sr_size=(sr_img.shape[1], sr_img.shape[0]),
                fallback_reason=self.reason or '深度学习超分辨率不可用',
                backend='interpolation',
                model_path=''
            )

        # ── 真实深度学习推理 ──
        sr_img = self._run_tiled(img, self.model_scale)

        # 模型倍率与请求倍率不一致时，缩放到目标尺寸
        target_w = max(1, int(round(img.shape[1] * scale)))
        target_h = max(1, int(round(img.shape[0] * scale)))
        if (sr_img.shape[1], sr_img.shape[0]) != (target_w, target_h):
            interp = cv2.INTER_AREA if scale < self.model_scale else cv2.INTER_CUBIC
            sr_img = cv2.resize(sr_img, (target_w, target_h), interpolation=interp)

        quality = SuperResolutionEnhancer(method='bicubic')._calculate_quality_score(img, sr_img)

        return SRResult(
            sr_image=sr_img,
            scale=scale,
            method=self.detected_method or self.method,
            quality_score=quality,
            processing_time=time.time() - start_time,
            original_size=original_size,
            sr_size=(sr_img.shape[1], sr_img.shape[0]),
            fallback_reason='',
            backend=self.backend,
            model_path=self.model_path or ''
        )

    @staticmethod
    def _bicubic_fallback(img: np.ndarray, scale: float) -> np.ndarray:
        """双三次插值兜底（不改动 ``SuperResolutionEnhancer`` 的行为）"""
        new_width = max(1, int(img.shape[1] * scale))
        new_height = max(1, int(img.shape[0] * scale))
        return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)


# ============================================================================
# 便捷函数
# ============================================================================

def enhance_image_sr(img: np.ndarray,
                     method: str = "bicubic",
                     scale: float = 2.0) -> np.ndarray:
    """
    超分辨率增强的便捷函数

    :param img: 输入图像
    :param method: 超分辨率方法
    :param scale: 放大倍数
    :return: 超分辨率图像
    """
    enhancer = SuperResolutionEnhancer(method=method)
    result = enhancer.enhance(img, scale)
    return result.sr_image


def enhance_images_sr(images: List[np.ndarray],
                      method: str = "bicubic",
                      scale: float = 2.0) -> List[np.ndarray]:
    """
    批量超分辨率增强的便捷函数

    :param images: 输入图像列表
    :param method: 超分辨率方法
    :param scale: 放大倍数
    :return: 超分辨率图像列表
    """
    enhancer = SuperResolutionEnhancer(method=method)
    results = enhancer.enhance_batch(images, scale, method)
    return [result.sr_image for result in results]


def compare_sr_methods(img: np.ndarray,
                       scale: float = 2.0) -> Dict[str, SRResult]:
    """
    比较不同超分辨率方法的效果

    :param img: 输入图像
    :param scale: 放大倍数
    :return: 各方法的超分辨率结果字典
    """
    results = {}

    methods = [
        SRMethod.BICUBIC.value,
        SRMethod.LANCZOS.value,
        SRMethod.INTER_AREA.value
    ]

    for method in methods:
        enhancer = SuperResolutionEnhancer(method=method)
        result = enhancer.enhance(img, scale)
        results[method] = result

    return results


if __name__ == "__main__":
    # 测试代码
    print("超分辨率重建模块测试")

    # 创建测试图像
    test_img = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)

    print(f"\n原始图像尺寸: {test_img.shape}")

    # 测试不同超分辨率方法
    methods_to_test = [
        SRMethod.BICUBIC.value,
        SRMethod.LANCZOS.value,
        SRMethod.INTER_AREA.value
    ]

    for method in methods_to_test:
        print(f"\n测试方法: {method}")
        enhancer = SuperResolutionEnhancer(method=method)
        result = enhancer.enhance(test_img, scale=2.0)

        print(f"  超分辨率尺寸: {result.sr_image.shape}")
        print(f"  放大倍数: {result.scale}x")
        print(f"  质量评分: {result.quality_score:.2f}")
        print(f"  处理时间: {result.processing_time:.3f}秒")

    # 测试深度学习超分辨率
    print(f"\n测试深度学习超分辨率")
    try:
        dl_enhancer = DeepLearningSREnhancer(method="esrgan")
        result = dl_enhancer.enhance(test_img, scale=2.0)
        print(f"  超分辨率尺寸: {result.sr_image.shape}")
        print(f"  实际方法: {result.method}（后端: {result.backend}）")
        if result.fallback_reason:
            print(f"  降级原因: {result.fallback_reason}")
    except Exception as e:
        print(f"  深度学习超分辨率测试失败: {e}")
