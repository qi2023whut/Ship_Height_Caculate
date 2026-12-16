# Core/segmentation/mask_rcnn.py
"""
YOLO11-seg 实例分割封装（船舶分割的**主路径**）

设计要点：
1. 仓库里已有 `models/yolo11n-seg.pt`（COCO 预训练，类别 8 = 'boat'），
   它可以直接给出逐像素的实例掩膜，因此**不再需要 Mask R-CNN**：
   ONNX 版 Mask R-CNN 权重在仓库里并不存在，相关代码属于死代码，已删除。
2. 掩膜以 ``retina_masks=True`` 推理，保证掩膜是**原图分辨率**，
   否则掩膜只有 384×640，边缘像素精度不够（高度会差好几个像素）。
3. 类别不硬编码：从 ``model.names`` 里挑出所有"船"类名字
   （ship / boat / vessel / ...），取不到名字才退化为 {8} / {0}。
4. 一帧只推理一次：按图像内容哈希缓存推理结果，
   同一帧里有多艘船时不会重复推理。
5. 任何异常都不会向外抛，但会被记录到 ``last_error`` 并打印一行日志
   （不再用裸 ``except: return None`` 静默吞掉问题）。
"""
import hashlib
import logging
import os
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .sft import SpatialFeatureTransform, apply_sft_to_mask_probability
from .types import SegmentationResult

logger = logging.getLogger(__name__)

# 船舶类别的名字（小写匹配）。COCO 的 'boat' 与自训练模型的 'ship' 都在其中。
_SHIP_CLASS_NAMES = {
    'ship',
    'boat',
    'vessel',
    'ferry',
    'cargo ship',
    'tugboat',
    'cruise',
}

# 权自动搜索目录（相对项目根）
_SEARCH_DIRS = ('models', 'assets', 'models/segmentation', 'weights', 'assets/models')

# 推理缓存的默认容量（帧）
_DEFAULT_CACHE_SIZE = 4


def _model_rank(name: str) -> int:
    """
    自动发现时的优先级（数字越小越优先）

    1. yolo11n-seg.pt  —— 用户明确指定要用的主路径
    2. 其它 *seg*.pt   —— 其它分割权重
    3. *.bag.pt        —— ultralytics 导出的船舶模型
    4. 其它 .pt        —— 可能是纯检测模型（加载时会再校验 task == 'segment'）
    """
    low = name.lower()
    if low == 'yolo11n-seg.pt':
        return 0
    if 'seg' in low:
        return 1
    if low.endswith('.bag.pt'):
        return 2
    return 3


class YoloSegBackend:
    """
    YOLO 分割后端

    :param model_path: 权重路径（.pt）。None 表示自动搜索
    :param conf_threshold: 置信度阈值
    :param device: 推理设备（'cpu' / '0' 等）
    :param sft: 可选的 SFT 模块（None 表示不做 SFT 精化）
    :param cache_size: 推理结果缓存的帧数
    """

    def __init__(self,
                 model_path: Optional[str] = None,
                 conf_threshold: float = 0.5,
                 device: str = 'cpu',
                 sft: Optional[SpatialFeatureTransform] = None,
                 cache_size: int = _DEFAULT_CACHE_SIZE):
        self.conf_threshold = float(conf_threshold)
        self.device = device
        self.sft = sft
        self.cache_size = max(0, int(cache_size))

        # 最近一次错误（供上层排查，不再静默吞异常）
        self.last_error: str = ''
        # 最近一次推理耗时（秒）
        self.last_elapsed: float = 0.0

        self._model = None
        self._model_failed = False
        self._model_path: Optional[str] = None
        self._candidates: List[str] = self._resolve_candidates(model_path)
        self._cache: 'OrderedDict[str, List[Dict]]' = OrderedDict()

    # ------------------------------------------------------------------
    @staticmethod
    def _project_root() -> str:
        """项目根目录"""
        try:
            from ..utils.app_paths import get_bundle_root
            return get_bundle_root()
        except Exception:
            return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    @classmethod
    def _resolve_candidates(cls, model_path: Optional[str]) -> List[str]:
        """
        列出候选分割权重（按优先级排序）

        :param model_path: 用户显式指定的路径（存在则只用它）
        :return: 候选路径列表
        """
        if model_path:
            return [model_path] if os.path.exists(model_path) else []

        # 与下拉框使用相同的优先级，包括 PyInstaller 的 _internal/models。
        from ..utils.app_paths import list_segmentation_model_files
        selected = [path for _, path in list_segmentation_model_files()]
        root = cls._project_root()
        found: List[str] = []
        for sub in _SEARCH_DIRS:
            d = os.path.join(root, *sub.split('/'))
            if not os.path.isdir(d):
                continue
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for name in names:
                if not name.lower().endswith('.pt'):
                    continue
                found.append(os.path.join(d, name))
        found.sort(key=lambda p: (_model_rank(os.path.basename(p)), p))
        return selected + [path for path in found if path not in selected]

    # ------------------------------------------------------------------
    @property
    def model_path(self) -> Optional[str]:
        """实际使用的权重路径"""
        if self._model_path:
            return self._model_path
        return self._candidates[0] if self._candidates else None

    @property
    def model_name(self) -> str:
        """权重文件名（用于 method 标记）"""
        path = self.model_path
        if not path:
            return 'none'
        stem = os.path.basename(path)
        if stem.lower().endswith('.pt'):
            stem = stem[:-3]
        return stem.replace('-', '_').replace('.', '_').lower()

    @property
    def is_available(self) -> bool:
        """是否具备可用的分割模型（真正加载成功才算）"""
        return self._ensure_model()

    # ------------------------------------------------------------------
    def _ensure_model(self) -> bool:
        """延迟加载 ultralytics 模型（只加载分割任务且能成功加载的权重）"""
        if self._model is not None:
            return True
        if self._model_failed:
            return False

        reasons: List[str] = []
        for path in self._candidates:
            try:
                from ultralytics import YOLO  # 延迟导入，避免无权重时拖慢启动
                model = YOLO(path)
                task = str(getattr(model, 'task', '') or '')
                if task != 'segment':
                    # 纯检测模型（如 20260514best.bag.pt / best.pt）没有分割头，
                    # predict() 不返回 masks，无法用来做分割。
                    reasons.append(f'{os.path.basename(path)} 不是分割模型(task={task or "unknown"})')
                    logger.info('跳过非分割权重: %s (task=%s)', path, task or 'unknown')
                    continue
                self._model = model
                self._model_path = path
                logger.info('分割权重已加载: %s', path)
                return True
            except Exception as e:  # 加载失败不算致命，继续试下一个
                reasons.append(f'{os.path.basename(path)} 加载失败: {e}')
                self.last_error = f'加载分割权重失败 {path}: {e}'
                logger.warning('%s', self.last_error)

        self._model_failed = True
        if not self.last_error:
            if reasons:
                self.last_error = '没有可用的分割权重（' + '；'.join(reasons) + '）'
            else:
                self.last_error = '未找到任何 .pt 分割权重'
        logger.warning('%s', self.last_error)
        return False

    # ------------------------------------------------------------------
    def _ship_class_ids(self) -> set:
        """
        取出"船"类别的 id 集合

        优先按 ``model.names`` 里的**名字**判断（自定义模型 names={0:'ship'}、
        COCO names[8]='boat' 都能覆盖）；实在拿不到名字才退化为 {8} / {0}。
        """
        names = getattr(self._model, 'names', None) if self._model is not None else None
        if not names:
            return {8}

        if isinstance(names, dict):
            items = list(names.items())
        else:
            items = list(enumerate(list(names)))

        ship_ids = {int(i) for i, n in items
                    if str(n).strip().lower() in _SHIP_CLASS_NAMES}
        if ship_ids:
            return ship_ids

        all_ids = {int(i) for i, _ in items}
        if 8 in all_ids:
            return {8}
        return {0}

    # ------------------------------------------------------------------
    @staticmethod
    def _image_key(image: np.ndarray) -> str:
        """按图像内容算一个轻量 key（缩略图 + 尺寸）"""
        h, w = image.shape[:2]
        if image.ndim == 2:
            gray = image
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        digest = hashlib.md5(np.ascontiguousarray(small).tobytes()).hexdigest()
        return f'{h}x{w}:{digest}'

    def reset_cache(self) -> None:
        """清空推理缓存（切换视频 / 重置跟踪时调用）"""
        self._cache.clear()

    # ------------------------------------------------------------------
    def _infer(self, image: np.ndarray) -> List[Dict]:
        """
        推理一次并取出所有"船"实例

        同一帧的多次调用会命中缓存，不会重复推理。

        :return: 实例字典列表（cls / conf / box / mask）
        """
        key = self._image_key(image)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        t0 = time.perf_counter()
        results = self._model.predict(  # type: ignore[union-attr]
            image,
            conf=self.conf_threshold,
            retina_masks=True,
            verbose=False,
            device=self.device,
        )
        self.last_elapsed = time.perf_counter() - t0

        instances = self._extract_instances(results, image)
        self._cache[key] = instances
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return instances

    def _extract_instances(self, results, image: np.ndarray) -> List[Dict]:
        """从 ultralytics 结果里抽出船舶实例"""
        if not results:
            return []
        res = results[0]

        boxes = getattr(res, 'boxes', None)
        masks = getattr(res, 'masks', None)
        if boxes is None or masks is None:
            return []
        if masks.data is None or len(masks.data) == 0:
            return []
        if boxes.xyxy is None or len(boxes.xyxy) == 0:
            return []

        ship_ids = self._ship_class_ids()
        mask_data = masks.data.cpu().numpy()
        xyxy = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()

        ih, iw = image.shape[:2]
        out: List[Dict] = []
        for i in range(len(xyxy)):
            cid = int(cls_arr[i])
            if cid not in ship_ids:
                continue
            m = mask_data[i]
            if m.ndim != 2:
                continue
            if m.shape[:2] != (ih, iw):
                m = cv2.resize(m, (iw, ih), interpolation=cv2.INTER_LINEAR)
            binary = (m > 0.5).astype(np.uint8)
            if not np.any(binary):
                continue
            out.append({
                'cls': cid,
                'conf': float(conf_arr[i]),
                'box': tuple(float(v) for v in xyxy[i]),
                'mask': binary,
            })
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _select_instance(instances: List[Dict],
                         bbox: Tuple[int, int, int, int]) -> Optional[Dict]:
        """
        选出与检测框最匹配的实例

        打分 = IoU + 0.5 × "实例落在框内的比例"，
        两者结合比单看 IoU 稳（检测框可能比实例大一圈）。

        :return: 命中的实例（含 iou / contain 等附加信息），没有则 None
        """
        x1, y1, x2, y2 = [float(v) for v in bbox]
        area_b = max(0.0, (x2 - x1) * (y2 - y1))

        best: Optional[Dict] = None
        best_score = -1.0
        for inst in instances:
            bx1, by1, bx2, by2 = inst['box']
            iw = max(0.0, min(x2, bx2) - max(x1, bx1))
            ih = max(0.0, min(y2, by2) - max(y1, by1))
            inter = iw * ih
            area_i = max(0.0, (bx2 - bx1) * (by2 - by1))
            union = area_b + area_i - inter
            iou = inter / union if union > 0 else 0.0
            contain = inter / area_i if area_i > 0 else 0.0
            score = iou + 0.5 * contain
            if score > best_score:
                best_score = score
                best = dict(inst)
                best['iou'] = iou
                best['contain'] = contain

        if best is None:
            return None
        # 与框重叠过小 → 认为这张图上没有对应的船
        if best['iou'] < 0.1 and best['contain'] < 0.5:
            return None
        return best

    # ------------------------------------------------------------------
    @staticmethod
    def _fill_holes(binary: np.ndarray) -> np.ndarray:
        """
        填掉掩膜内部的孔洞（不改变前景像素本身的位置）

        用 floodFill 从边界把外部背景标出来，剩下被包住的 0 就是孔洞。
        （不用 drawContours 填多边形：那会把边缘推后 1 px，桅杆顶会被削掉。）
        """
        h, w = binary.shape[:2]
        padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1,
                                    cv2.BORDER_CONSTANT, value=0)
        ff = padded.copy()
        ffmask = np.zeros((h + 4, w + 4), np.uint8)
        cv2.floodFill(ff, ffmask, (0, 0), 2)
        # ff：2 = 外部背景，1 = 前景，0 = 被包住的孔洞
        out = np.where((ff == 1) | (ff == 0), 1, 0)[1:h + 1, 1:w + 1]
        return out.astype(np.uint8)

    def _clean_mask(self, binary: np.ndarray) -> np.ndarray:
        """掩膜清理：最大连通域 + 填洞"""
        if binary is None or binary.size == 0 or not np.any(binary):
            return binary
        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num > 1:
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            binary = (labels == keep).astype(np.uint8)
        return self._fill_holes(binary)

    # ------------------------------------------------------------------
    def _apply_sft(self, mask: np.ndarray,
                   edge_prior: Optional[np.ndarray]) -> Tuple[np.ndarray, bool]:
        """
        用 SFT + 边缘先验做**保守式**精化

        两条硬约束（都是为了保住测高精度）：
        1. **只做加法**：SFT 平滑结果只能补上原轮廓附近 ±1 px 的像素，
           绝不裁剪 YOLO 已经给出的掩膜。
           否则细长的桅杆会被平滑抹掉，高度会少几十像素。
        2. **不改变竖直范围**：精化后的像素只允许落在原掩膜的行范围之内，
           因此像素高度（y_bottom - y_top）不会被 SFT 改动。

        :return: (精化后的掩膜, 是否真的做了 SFT)
        """
        if self.sft is None or edge_prior is None or edge_prior.size == 0:
            return mask, False
        if mask is None or not np.any(mask):
            return mask, False

        try:
            # 只在目标附近做 SFT（整幅 1920×1080 做联合双边滤波太慢）
            h, w = mask.shape[:2]
            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                return mask, False
            raw_top, raw_bot = int(ys.min()), int(ys.max())
            pad = max(16, int(0.05 * max(raw_bot - raw_top, xs.max() - xs.min())))
            oy1 = max(0, raw_top - pad)
            oy2 = min(h, raw_bot + pad + 1)
            ox1 = max(0, int(xs.min()) - pad)
            ox2 = min(w, int(xs.max()) + pad + 1)

            roi_mask = mask[oy1:oy2, ox1:ox2]
            roi_edge = edge_prior[oy1:oy2, ox1:ox2]
            if roi_edge.shape[:2] != roi_mask.shape[:2]:
                roi_edge = cv2.resize(roi_edge, (roi_mask.shape[1], roi_mask.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)

            # edge_weight=0：只做 SFT 平滑。若把边缘图按概率直接融进来，
            # 整幅图上的**所有**边缘（海浪）都会变成前景 —— 那不是掩膜精化，
            # 而是往掩膜上贴噪点。
            # gamma_sigma 3.0 → 2.0：联合双边滤波半径是 3σ（19×19=361 次
            # 像素级加权，Python 循环），单船就要 100~300 ms；σ 收到 2.0
            # （169 次）耗时减半，精化结果只差几个像素。
            # use_direction=False：方向场只用于联合双边滤波的"沿轮廓平滑"，
            # 而结果只走 "prob >= 0.5" 二值化 + 原掩膜 ±1 px 加法约束，
            # 方向性不影响最终掩膜。改走高斯快路径后单次 28.0 → 1.8 ms，
            # 真实视频 6 帧的测量结果逐条完全一致。
            prob = apply_sft_to_mask_probability(
                roi_mask.astype(np.float32), roi_edge,
                gamma_sigma=2.0, edge_weight=0.0, max_side=256,
                use_direction=False)
            refined = (prob >= 0.5).astype(np.uint8)

            band = cv2.dilate(roi_mask, np.ones((3, 3), np.uint8), iterations=1)
            merged = ((refined & band) | roi_mask).astype(np.uint8)

            # 竖直方向不超出原始行范围（保住像素高度）
            merged[:max(0, raw_top - oy1), :] = 0
            merged[min(merged.shape[0], raw_bot - oy1 + 1):, :] = 0

            out = mask.copy()
            out[oy1:oy2, ox1:ox2] = merged
            return out, True
        except Exception as e:
            # SFT 只是可选精化，失败不影响主链路
            self.last_error = f'SFT 精化失败（已忽略）: {e}'
            logger.warning('%s', self.last_error)
            return mask, False

    # ------------------------------------------------------------------
    def segment(self,
                image: np.ndarray,
                bbox: Tuple[int, int, int, int],
                edge_prior: Optional[np.ndarray] = None) -> Optional[SegmentationResult]:
        """
        对给定检测框做分割

        :param image: 输入图像 BGR
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param edge_prior: 边缘先验图（HED / Canny），用于 SFT 精化
        :return: SegmentationResult，失败返回 None
        """
        if image is None or image.size == 0:
            return None
        if not self.is_available:
            return None

        try:
            instances = self._infer(image)
        except Exception as e:
            self.last_error = f'分割推理失败: {e}'
            logger.warning('%s', self.last_error)
            return None

        if not instances:
            return None

        picked = self._select_instance(instances, bbox)
        if picked is None:
            return None

        mask = self._clean_mask(picked['mask'])
        if not np.any(mask):
            return None

        mask, sft_done = self._apply_sft(mask, edge_prior)

        method = self.model_name + ('_sft' if sft_done else '')
        notes = (f"cls={picked['cls']} conf={picked['conf']:.3f} "
                 f"iou={picked.get('iou', 0.0):.3f} "
                 f"contain={picked.get('contain', 0.0):.3f}")
        if sft_done:
            notes += ' | sft=on'

        return SegmentationResult(
            mask=mask * 255,
            method=method,
            bbox_used=tuple(int(v) for v in bbox),  # type: ignore[arg-type]
            notes=notes,
        )


class MaskRCNNSegmenter:
    """
    分割器（对外兼容层）

    历史原因这个类叫 MaskRCNNSegmenter，但现在仓库里的分割权重是
    YOLO11-seg（``models/yolo11n-seg.pt``），因此内部统一走
    :class:`YoloSegBackend`。类名与 ``segment()`` 的签名保持不变，
    调用方（detector.py / UI）不需要改。

    :param model_path: 权重路径（.pt）。None 表示自动搜索
    :param conf_threshold: 置信度阈值
    :param device: 设备（'cpu' / '0' 等）
    :param sft: 可选的 SFT 模块。None 表示**不做** SFT 精化
                 （由调用方 ShipSegmenter 按 enable_sft 决定）
    """

    def __init__(self,
                 model_path: Optional[str] = None,
                 conf_threshold: float = 0.5,
                 device: str = 'cpu',
                 sft: Optional[SpatialFeatureTransform] = None):
        self._backend = YoloSegBackend(
            model_path=model_path,
            conf_threshold=conf_threshold,
            device=device,
            sft=sft,
        )

    # ------------------------------------------------------------------
    @property
    def model_path(self) -> Optional[str]:
        """实际使用的权重路径"""
        return self._backend.model_path

    @property
    def is_available(self) -> bool:
        """是否具备可用的分割模型"""
        return self._backend.is_available

    @property
    def last_error(self) -> str:
        """最近一次错误信息"""
        return self._backend.last_error

    def reset_cache(self) -> None:
        """清空推理缓存"""
        self._backend.reset_cache()

    # ------------------------------------------------------------------
    def segment(self,
                image: np.ndarray,
                bbox: Tuple[int, int, int, int],
                edge_prior: Optional[np.ndarray] = None) -> Optional[SegmentationResult]:
        """
        对给定检测框做分割

        :param image: 输入图像 BGR
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param edge_prior: 边缘图（用于 SFT 融合）
        :return: SegmentationResult，失败返回 None
        """
        return self._backend.segment(image, bbox, edge_prior=edge_prior)
