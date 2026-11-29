# Core/segmentation/hed.py
"""
HED 边缘先验

交底书步骤 F1 的第一环：HED（Holistically-Nested Edge Detection）
先给出一张精细的边缘图，作为后续 Mask R-CNN(SFT) 的先验约束。

工程说明：
仓库里目前**没有** HED 权重（assets/ 只有 OCR 的 ONNX，models/ 只有 yolo11n.pt），
所以这里做两级设计：
1. 有权重 → 走 HED 网络（cv2.dnn）
2. 无权重 → 走经典边缘（Canny / Scharr 梯度）作为等价先验

两条路径输出的都是同一张 uint8 边缘图，上层代码不需要区分。
"""
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .types import EdgePriorResult

# 常见的 HED 权重命名
_HED_NAME_HINTS = ('hed', 'hed_', 'hed.', 'hed-')
# 权重搜索目录（相对项目根）
_SEARCH_DIRS = ('assets', 'models', 'models/segmentation', 'weights', 'models/hed')


def _to_gray(image: np.ndarray) -> np.ndarray:
    """转灰度（BGR / 灰度 / 浮点都兼容）"""
    if image is None:
        raise ValueError('输入图像为空')
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class HEDEdgeDetector:
    """
    HED 边缘检测器

    :param model_path: HED 权重路径（onnx / pb）。None 表示自动搜索
    :param device: 保留参数，预留 GPU 推理接口
    """

    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        self.device = device
        self._net = None
        self._net_failed = False
        self._model_path = model_path
        self._resolved_path = self._resolve_model_path(model_path)

    # ------------------------------------------------------------------
    @staticmethod
    def _project_root() -> str:
        """项目根目录（Core/utils/app_paths.py 的 get_bundle_root 在非打包态即为项目根）"""
        try:
            from ..utils.app_paths import get_bundle_root
            return get_bundle_root()
        except Exception:
            return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    @classmethod
    def _resolve_model_path(cls, model_path: Optional[str]) -> Optional[str]:
        """定位 HED 权重"""
        if model_path:
            return model_path if os.path.exists(model_path) else None

        root = cls._project_root()
        candidates: List[str] = []
        for sub in _SEARCH_DIRS:
            d = os.path.join(root, *sub.split('/'))
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                low = name.lower()
                if not low.endswith(('.onnx', '.pb', '.prototxt', '.caffemodel')):
                    continue
                if any(h in low for h in _HED_NAME_HINTS):
                    candidates.append(os.path.join(d, name))
        return candidates[0] if candidates else None

    @property
    def model_path(self) -> Optional[str]:
        """实际使用的权重路径（None 表示未找到）"""
        return self._resolved_path

    @property
    def is_network_available(self) -> bool:
        """HED 网络是否可用"""
        if self._net is not None:
            return True
        if self._net_failed or not self._resolved_path:
            return False
        return self._try_load_net()

    # ------------------------------------------------------------------
    def _try_load_net(self) -> bool:
        """尝试加载 HED 网络；失败则永久标记不可用"""
        if self._net_failed:
            return False
        if not self._resolved_path:
            return False
        try:
            path = self._resolved_path
            if path.lower().endswith('.onnx'):
                self._net = cv2.dnn.readNetFromONNX(path)
            elif path.lower().endswith('.pb'):
                # HED 的 Caffe 模型通常是 prototxt + caffemodel 两个文件
                base = os.path.splitext(path)[0]
                proto = base + '.prototxt'
                if not os.path.exists(proto):
                    raise FileNotFoundError(f'缺少 prototxt: {proto}')
                self._net = cv2.dnn.readNetFromCaffe(proto, path)
            else:
                raise ValueError(f'不支持的权重格式: {path}')
            return True
        except Exception:
            self._net = None
            self._net_failed = True
            return False

    # ------------------------------------------------------------------
    def detect(self, image: np.ndarray) -> EdgePriorResult:
        """
        计算边缘先验

        :param image: 输入图像（BGR 或灰度）
        :return: EdgePriorResult
        """
        try:
            if self.is_network_available:
                result = self._detect_network(image)
                if result is not None:
                    return result
        except Exception:
            pass
        return self._detect_classical(image)

    # ------------------------------------------------------------------
    def _detect_network(self, image: np.ndarray) -> Optional[EdgePriorResult]:
        """HED 网络推理"""
        if self._net is None:
            return None

        gray = _to_gray(image)
        h, w = gray.shape[:2]

        # HED 官方预处理：归一化到 [0,1]，减均值
        blob = cv2.dnn.blobFromImage(
            gray.astype(np.float32) / 255.0,
            scalefactor=1.0, size=(w, h),
            mean=(123.68, 116.78, 103.94), swapRB=True, crop=False,
        )
        self._net.setInput(blob)
        out = self._net.forward()

        # HED 输出是 (1, 1, 1, H, W) 的融合边缘概率
        edge_map = None
        for dim in range(out.ndim):
            if out.shape[dim] == 1 and out.ndim >= 3:
                edge_map = out.reshape(out.shape[-2], out.shape[-1])
                break
        if edge_map is None:
            edge_map = np.asarray(out).squeeze()

        if edge_map.ndim != 2:
            return None

        # 归一化到 0~1
        lo = float(np.min(edge_map))
        hi = float(np.max(edge_map))
        if hi - lo < 1e-6:
            return None
        prob = ((edge_map - lo) / (hi - lo)).astype(np.float32)

        # NMS 抑制 + 阈值，得到细边缘
        prob_8u = (prob * 255).astype(np.uint8)
        _, thin = cv2.threshold(prob_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edges = cv2.Canny(thin, 50, 150)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)

        return EdgePriorResult(
            edges=edges,
            source='hed_network',
            confidence=self._edge_confidence(edges, gray.shape),
        )

    # ------------------------------------------------------------------
    def _detect_classical(self, image: np.ndarray) -> EdgePriorResult:
        """
        经典边缘先验（Canny + Scharr 梯度融合）

        这是没有 HED 权重时的等价替代：同样是"结构化边缘先验"，
        用于给 GrabCut 播种和约束掩膜边界。
        """
        gray = _to_gray(image)

        # CLAHE 提升弱边缘对比度
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        canny = cv2.Canny(enhanced, 60, 160)

        # Scharr 梯度幅值，作为补充边缘（对船体斜边更敏感）
        gx = cv2.Scharr(enhanced, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(enhanced, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        if mag.max() > 0:
            mag = mag / mag.max()
        scharr = ((mag > 0.35) * 255).astype(np.uint8)

        edges = cv2.bitwise_or(canny, scharr)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

        return EdgePriorResult(
            edges=edges,
            source='canny',
            confidence=self._edge_confidence(edges, gray.shape),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _edge_confidence(edges: np.ndarray, shape: Tuple[int, ...]) -> float:
        """
        由边缘密度估计置信度

        边缘太稀疏（几乎没有轮廓）或太稠密（全是噪声）都不可信，
        取一个中间区间映射到 0~1。
        """
        if edges.size == 0:
            return 0.0
        density = float(np.count_nonzero(edges)) / float(edges.size)
        if density <= 0.0:
            return 0.0
        # 0.005 ~ 0.15 之间视为合理
        lo, hi = 0.005, 0.15
        if density < lo:
            return min(1.0, density / lo) * 0.5
        if density > hi:
            return max(0.0, 1.0 - (density - hi) / hi) * 0.5
        return 0.5 + 0.5 * min(1.0, (density - lo) / (hi - lo) * 2.0)
