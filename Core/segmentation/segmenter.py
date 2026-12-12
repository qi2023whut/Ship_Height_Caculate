# Core/segmentation/segmenter.py
"""
船舶分割器（对外统一入口）

把交底书步骤 F1 的完整链路串起来：

    检测框 ─┬─► HED 边缘先验 ──────────────┐
            ├─► YOLO11-seg（主路径）────────┤  （无权重时跳过）
            │        └► 逐像素掩膜 ─► SFT 调制 ─► 边缘融合
            └─► GrabCut 经典路径 ──────────┘  （**最后兜底**）
                                    │
                                    ▼
                        轮廓提取 ──► 上/下边缘精化
                                    │
                                    ▼
                        Δh_up / Δh_down → Δh_edge

主路径：仓库里已有 ``models/yolo11n-seg.pt``（COCO 预训练，类别 8 = 'boat'），
逐像素掩膜精度远高于 GrabCut，因此**默认走 YOLO 分割**，
GrabCut 只在其它方法都失败时才启用（并记录耗时）。

本模块保证：任何输入都不会抛异常，最差情况返回空结果。
"""
import time
import weakref
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .contour import (
    edge_error_correction,
    largest_contour,
    refine_edges_from_mask,
    trim_mask_to_edges,
)
from .hed import HEDEdgeDetector
from .mask_rcnn import MaskRCNNSegmenter
from .sft import SpatialFeatureTransform
from .types import SegmentationResult


class ShipSegmenter:
    """
    船舶分割器

    :param hed_model: HED 权重路径（None 自动搜索）
    :param mask_model: 分割权重路径（None 自动搜索）
    :param device: 推理设备
    :param conf_threshold: 置信度阈值。
        默认 0.15：COCO 预训练的 'boat' 类置信度普遍偏低（实测 0.25~0.35），
        阈值取 0.5 会把大部分船直接滤掉、白跑一次神经网络。
        这里是安全的——实例的最终取舍靠**与检测框的 IoU / 包含率**，
        不是一个绝对阈值；低阈值只是让候选集大一点。
        自训练的高置信度分割权重可以按需调高。
    :param edge_prior_weight: 边缘先验在融合中的权重
    :param enable_sft: 是否启用 SFT 调制
    """

    #: 上边缘 ROI 精细分割：检测框**上边缘**向外扩展的像素数
    #:
    #: 需求（第十一轮）："应该是两个 ROI 呀？一个是在检测框上方上下扩展
    #: 一定范围，用于精细化图像分割"。上沿窄带罩住桅杆顶，是检测框最容易
    #: 偏的一处，只在这里做精细分割。
    #:
    #: 下沿不再由分割精化 —— 那一处交给**水线 ROI**（见
    #: :class:`Core.waterline.optical_flow.ShipWaterlineDetector`），
    #: 那里的搜索区域更窄，精度更高。
    EDGE_ROI_EXPAND_PX: int = 12

    #: 参与精细分割的边缘带：默认只做**上边缘**（下边缘归水线 ROI 管）
    EDGE_ROI_BANDS: Tuple[str, ...] = ('top',)

    #: 是否启用上下边缘 ROI 精细分割
    enable_edge_roi_refine: bool = True

    def __init__(self,
                 hed_model: Optional[str] = None,
                 mask_model: Optional[str] = None,
                 device: str = 'cpu',
                 conf_threshold: float = 0.15,
                 edge_prior_weight: float = 0.5,
                 enable_sft: bool = True):
        self.device = device
        self.conf_threshold = conf_threshold
        self.edge_prior_weight = edge_prior_weight
        self.enable_sft = enable_sft

        # 最近一次分割的耗时（秒），便于观察各路径的代价
        self.last_elapsed: float = 0.0

        # GrabCut 的像素预算：ROI 超过这个大小就先降采样再跑。
        # GrabCut 复杂度与像素数近似成正比，大船 ROI 可达 70 万像素（10 s/船），
        # 压到 16 万像素以内后单船约 2 s，轮廓精度不受影响。
        self.GRABCUT_MAX_PIXELS = 160_000

        self._hed = HEDEdgeDetector(model_path=hed_model, device=device)
        # 边缘先验按帧缓存（见 :meth:`_edge_prior`）
        self._edge_cache_key = None
        self._edge_cache = None
        self._edge_cache_ref = None
        self._sft = SpatialFeatureTransform()
        self._mask_rcnn = MaskRCNNSegmenter(
            model_path=mask_model,
            conf_threshold=conf_threshold,
            device=device,
            sft=self._sft if enable_sft else None,
        )

    # ------------------------------------------------------------------
    @property
    def is_available(self) -> bool:
        """是否有可用的神经网络分割模型（YOLO 权重真的能加载才算）"""
        return self._mask_rcnn.is_available

    @property
    def method_hint(self) -> str:
        """当前会走的路径（'yolo11n_seg' / 'yolo11n_seg_sft' / 'grabcut_edge'）"""
        if not self.is_available:
            return 'grabcut_edge'
        name = self._mask_rcnn.model_path or ''
        stem = name.replace('\\', '/').split('/')[-1]
        if stem.lower().endswith('.pt'):
            stem = stem[:-3]
        stem = stem.replace('-', '_').replace('.', '_').lower()
        if not stem:
            stem = 'yolo_seg'
        return stem + '_sft' if self.enable_sft else stem

    @property
    def mask_model_path(self) -> Optional[str]:
        return self._mask_rcnn.model_path

    @property
    def last_error(self) -> str:
        """最近一次分割相关的错误信息（空字符串表示没有错误）"""
        return getattr(self._mask_rcnn, 'last_error', '') or ''

    def reset_cache(self) -> None:
        """清空分割推理缓存（切换视频 / 重置跟踪时调用）"""
        self._mask_rcnn.reset_cache()

    # ------------------------------------------------------------------
    def segment(self, image: np.ndarray,
                bbox: Tuple[int, int, int, int],
                edge_roi_expand_px: Optional[int] = None,
                edge_roi_bands: Optional[Sequence[str]] = None
                ) -> SegmentationResult:
        """
        对一艘船做分割

        :param image: 输入图像 BGR
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param edge_roi_expand_px: 边缘 ROI 的扩展像素数；
            None 表示用默认值 ``EDGE_ROI_EXPAND_PX``，0 表示关闭 ROI 精细分割
        :param edge_roi_bands: 参与精细分割的边缘带，``'top'`` / ``'bottom'``；
            None 表示用默认的 ``('top',)``（第十一轮：下边缘归水线 ROI 管）
        :return: SegmentationResult（任何情况下都不抛异常）
        """
        t0 = time.perf_counter()
        try:
            result = self._segment_impl(image, bbox, edge_roi_expand_px,
                                        edge_roi_bands)
        except Exception as e:
            # 分割失败不能阻塞主流程，但必须留下痕迹
            print(f'[分割] 处理失败: {e}')
            result = SegmentationResult(method='fallback', bbox_used=tuple(bbox))
        self.last_elapsed = time.perf_counter() - t0
        return result

    # ------------------------------------------------------------------
    def _edge_prior(self, image: np.ndarray) -> np.ndarray:
        """
        取边缘先验图，**同一帧内只算一次**

        以前每条船都要跑一次全帧边缘检测（Canny + Scharr，无 HED 权重时
        就是这条路），一次 60~100 ms；一帧 3 条船就是 300 ms，
        而边缘图对整帧**是同一个东西**，重复算纯属浪费。

        缓存键 = (对象 id, 形状, 抽样指纹)：
        * 对象 id + 形状：换了图就一定重算；
        * 抽样指纹：同一个缓冲区被复用成下一帧时，内容变了也能重算
          （抽 1/32 网格的几 KB，代价 ~0.05 ms，可以忽略）。
        """
        try:
            sample = image[::32, ::32]
            fingerprint = hash((sample.shape, sample.tobytes()))
            key = (id(image), image.shape, fingerprint)
        except Exception:
            key = None

        # 再用弱引用确认"还是同一块内存"：只靠 id 的话，
        # 原图被回收后 id 会被下一张图复用，可能误命中缓存。
        same_obj = False
        try:
            same_obj = (self._edge_cache_ref is not None
                        and self._edge_cache_ref() is image)
        except Exception:
            same_obj = False

        if key is not None and same_obj and self._edge_cache_key == key:
            return self._edge_cache

        edges = self._hed.detect(image).edges
        if key is not None:
            self._edge_cache_key = key
            self._edge_cache = edges
            try:
                self._edge_cache_ref = weakref.ref(image)
            except TypeError:
                self._edge_cache_ref = None
        return edges

    # ------------------------------------------------------------------
    def _segment_impl(self, image, bbox,
                      edge_roi_expand_px: Optional[int] = None,
                      edge_roi_bands: Optional[Sequence[str]] = None
                      ) -> SegmentationResult:
        if image is None or image.size == 0:
            return SegmentationResult(method='fallback')

        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(x1 + 1, min(x2, w))
        y2 = max(y1 + 1, min(y2, h))
        clipped = (x1, y1, x2, y2)

        # 1. 边缘先验（HED 无权重时自动退化为 Canny）
        edges = self._edge_prior(image)

        # 2. 神经网络路径（YOLO11-seg，主路径）
        mask: Optional[np.ndarray] = None
        method = 'fallback'
        notes = ''

        if self.is_available:
            nn_result = self._mask_rcnn.segment(image, clipped, edge_prior=edges)
            if nn_result is not None and nn_result.mask is not None \
                    and np.any(nn_result.mask > 0):
                # **合理性校验**：分割出的掩膜必须和检测框是"同一艘船"。
                #
                # COCO 预训练的 'boat' 类会在画面里找出所有小艇，
                # 遇到自训练检测框给出的"大船"时，可能选到框内另一条小船
                # （实测 IoU 只有 0.058）。若直接采纳，
                # 测高用的像素高度会从 402 px 缩到 84 px —— 严重错误。
                #
                # 判据：精化后的掩膜高度与检测框高度之比必须落在合理区间内。
                # 检测框本身是 YOLO 给出的紧致框，真实船体高度与框高之比
                # 实测在 0.6~1.5 之间（掩膜可以略微超出框，但不会差一个量级）。
                plausible, reason = self._check_mask_plausibility(
                    nn_result.mask, clipped)
                if plausible:
                    mask = nn_result.mask
                    method = nn_result.method
                    notes = nn_result.notes
                else:
                    notes = (f'{nn_result.notes} | 掩膜与检测框不匹配（{reason}），'
                             f'已丢弃该实例')
            else:
                err = getattr(self._mask_rcnn, 'last_error', '')
                notes = err if err else 'nn segmentation returned nothing'
        else:
            err = getattr(self._mask_rcnn, 'last_error', '')
            notes = err if err else 'no segmentation model available'

        # 3. 经典路径兜底（**最后**才用，GrabCut 很慢）
        if mask is None or not np.any(mask > 0):
            t0 = time.perf_counter()
            mask = self._grabcut_segment(image, clipped, edges)
            elapsed = time.perf_counter() - t0
            method = 'grabcut_edge'
            if notes:
                notes += ' | '
            notes += f'fallback=grabcut ({elapsed:.2f}s)'

            # GrabCut 的掩膜同样要做合理性校验：
            # 它可以扩到检测框外（船顶/船底常在框外），但不能差一个量级。
            if mask is not None and np.any(mask > 0):
                ok, reason = self._check_mask_plausibility(mask, clipped,
                                                          check_area=False)
                if not ok:
                    notes += f' | 掩膜与检测框不匹配（{reason}），已丢弃'
                    mask = None

        if mask is None or not np.any(mask > 0):
            # 两条路径都失败 → **回退到检测框边缘**，而不是给出一组不可信的边缘。
            #
            # 理由：分割只是对检测框的"精化"，它不能凭空虚构一条上下边缘。
            # 宁可保持检测框本身的像素高度（YOLO 框也是个可用的高度估计），
            # 也不能把一个被污染的边缘写进测高结果。
            #
            # top/bottom_confidence 给 0 → 检测器的置信度门槛会拒绝这组分割边缘，
            # 于是测高继续用检测框，与"没分割"完全等价。
            notes += ' | 分割不可用，回退检测框边缘'
            empty = np.zeros((h, w), dtype=np.uint8)
            return SegmentationResult(
                mask=empty,
                y_top=int(y1),
                y_bottom=int(y2),
                top_confidence=0.0,
                bottom_confidence=0.0,
                pixel_height=int(y2 - y1),
                delta_h_up=0.0,
                delta_h_down=0.0,
                method='bbox_fallback',
                bbox_used=clipped,
                notes=notes)

        # 4. 只保留与检测框最匹配的连通块
        mask = self._select_component(mask, clipped)

        # 5. 轮廓 + 边缘精化（真实轮廓范围 + 边缘证据加权）
        contour = largest_contour(mask)
        y_top, y_bottom, top_conf, bot_conf = refine_edges_from_mask(
            mask, clipped, edge_map=edges)
        if y_top is None or y_bottom is None:
            return SegmentationResult(mask=mask, contour=contour, method=method,
                                      bbox_used=clipped, notes=notes + ' | refine failed')

        # 6. 上边缘 ROI 精细分割（桅杆顶）
        #
        # 主分割给的是"整艘船"的掩膜，它在检测框的上边缘附近最不可靠：
        # 桅杆/天线细而高，掩膜常常只保住桅杆下半截。
        # 因此在框顶上下扩展若干像素形成一条窄带，
        # 只在这条窄带里再做一次精细分割（GrabCut，代价很小），
        # 用窄带里的结果替换该处的边缘。
        #
        # 第十一轮：**下边缘不再由这里精化** —— 检测框下方的窄带改由
        # 水线 ROI 接管（搜索区域更窄、精度更高），这里只管上沿。
        if edge_roi_expand_px is None:
            expand_px = int(self.EDGE_ROI_EXPAND_PX)
        else:
            expand_px = int(edge_roi_expand_px)
        bands = (tuple(edge_roi_bands) if edge_roi_bands is not None
                 else tuple(self.EDGE_ROI_BANDS))
        if self.enable_edge_roi_refine and expand_px > 0:
            r_top, r_bot, r_top_conf, r_bot_conf, roi_note = \
                self._refine_edges_in_rois(image, clipped, mask, edges,
                                           expand_px, bands)
            if roi_note:
                notes += ' | ' + roi_note
            # 窄带只是"补差"，不是"推翻"：
            # 只有当**主分割**给出的边缘本身就落在窄带之内时，才接受窄带候选；
            # 主边缘已经在窄带之外，说明主分割找到了更远的结构（例如桅杆顶
            # 高于窄带上沿），此时保持主边缘不动，否则会把桅杆顶拉回框沿、
            # 系统性低估船高。
            img_h = int(image.shape[0]) if image is not None else 0
            _bx1, _by1, _bx2, _by2 = [int(v) for v in clipped]
            if r_top is not None:
                t_lo = max(0, _by1 - expand_px)
                t_hi = min(img_h, _by1 + expand_px)
                if t_lo <= y_top < t_hi:
                    y_top = int(r_top)
                    top_conf = float(r_top_conf)
                else:
                    notes += (f' | 上ROI候选{int(r_top)}不采用：'
                              f'主边缘{int(y_top)}在窄带[{t_lo},{t_hi})之外')
            if r_bot is not None:
                b_lo = max(0, _by2 - expand_px)
                b_hi = min(img_h, _by2 + expand_px)
                if b_lo <= y_bottom < b_hi:
                    y_bottom = int(r_bot)
                    bot_conf = float(r_bot_conf)
                else:
                    notes += (f' | 下ROI候选{int(r_bot)}不采用：'
                              f'主边缘{int(y_bottom)}在窄带[{b_lo},{b_hi})之外')

        # 掩膜按精化边缘裁剪，保持与边缘一致
        mask = trim_mask_to_edges(mask, y_top, y_bottom)
        contour = largest_contour(mask)

        # 传入已精化的边缘，保证 delta_h_up / delta_h_down 与 y_top / y_bottom 同源
        err = edge_error_correction(mask, clipped, edge_map=edges,
                                    y_top=y_top, y_bottom=y_bottom)

        return SegmentationResult(
            mask=mask,
            contour=contour,
            y_top=y_top,
            y_bottom=y_bottom,
            top_confidence=top_conf,
            bottom_confidence=bot_conf,
            pixel_height=int(y_bottom - y_top),
            delta_h_up=err['delta_h_up'],
            delta_h_down=err['delta_h_down'],
            method=method,
            bbox_used=clipped,
            notes=notes,
        )

    # ------------------------------------------------------------------
    def _refine_edges_in_rois(self,
                              image: np.ndarray,
                              bbox: Tuple[int, int, int, int],
                              mask: np.ndarray,
                              edges: Optional[np.ndarray],
                              expand_px: int,
                              bands: Sequence[str] = ('top',)
                              ) -> Tuple[Optional[int], Optional[int],
                                         float, float, str]:
        """
        边缘 ROI 精细分割（**上边缘窄带**）

        在检测框的上边缘上下扩展 ``expand_px`` 像素，形成一条窄带：

            上边缘 ROI：rows [y1 - expand, y1 + expand)

        窄带里单独跑一次 GrabCut（窄带面积很小，代价可以忽略），
        用窄带内的前景行范围给出该处边缘的候选值：

            上边缘候选 = 窄带内最靠上的前景行

        只有当主分割给出的边缘**落在窄带之内**时才用 ROI 结果替换它；
        若主边缘已经在窄带之外（说明主分割已经找到了更远的结构），
        则保持主分割结果不动 —— 窄带只是"补差"，不是"推翻"。

        :param image: 全幅图像
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param mask: 主分割掩膜（全幅尺寸）
        :param edges: 边缘先验（本实现未直接使用，保留给后续扩展）
        :param expand_px: 扩展像素数
        :param bands: 参与精化的边缘带（``'top'`` / ``'bottom'``）。
            第十一轮默认只做上沿 —— 下沿归水线 ROI 管。
        :return: (y_top, y_bottom, top_conf, bottom_conf, 备注)
            y_top / y_bottom 为 None 表示该处不采用 ROI 结果
        """
        if image is None or image.size == 0:
            return None, None, 0.0, 0.0, ''
        if mask is None or mask.size == 0:
            return None, None, 0.0, 0.0, ''

        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = image.shape[:2]
        exp = int(max(0, expand_px))
        if exp <= 0:
            return None, None, 0.0, 0.0, ''
        want = {str(b).lower() for b in (bands or ())}

        # 水平范围与轮廓提取保持一致（留一点容差，免得切掉桅杆）
        tol = max(4, int(round(0.02 * max(x2 - x1, 1))))
        cx1 = max(0, x1 - tol)
        cx2 = min(w, x2 + tol)
        if cx2 - cx1 < 12:
            return None, None, 0.0, 0.0, ''

        new_top: Optional[int] = None
        new_bot: Optional[int] = None
        top_conf = 0.0
        bot_conf = 0.0
        notes: List[str] = []

        # ---------- 上边缘 ROI（桅杆） ----------
        ty1 = max(0, y1 - exp)
        ty2 = min(h, y1 + exp)
        if 'top' in want and ty2 - ty1 >= 4:
            fg = self._fine_segment_band(image, (cx1, ty1, cx2, ty2),
                                         mask, 'top')
            cand = self._band_edge_candidate(fg, ty1, ty2, top=True)
            if cand is not None:
                cand_y, conf = cand
                if ty1 <= cand_y < ty2:
                    new_top = cand_y
                    top_conf = conf
                    notes.append(f'上ROI[{ty1},{ty2})→{cand_y}')

        # ---------- 下边缘 ROI（水线） ----------
        # 第十一轮默认不做：下沿的窄带由**水线 ROI**接管（见
        # Core/waterline/optical_flow.py），那里的搜索区域更窄、精度更高。
        by1 = max(0, y2 - exp)
        by2 = min(h, y2 + exp)
        if 'bottom' in want and by2 - by1 >= 4:
            fg = self._fine_segment_band(image, (cx1, by1, cx2, by2),
                                         mask, 'bottom')
            cand = self._band_edge_candidate(fg, by1, by2, top=False)
            if cand is not None:
                cand_y, conf = cand
                if by1 <= cand_y < by2:
                    new_bot = cand_y
                    bot_conf = conf
                    notes.append(f'下ROI[{by1},{by2})→{cand_y}')

        return new_top, new_bot, top_conf, bot_conf, '边缘ROI:' + ','.join(notes) if notes else ''

    # ------------------------------------------------------------------
    def _fine_segment_band(self,
                           image: np.ndarray,
                           band: Tuple[int, int, int, int],
                           prior_mask: Optional[np.ndarray],
                           side: str) -> Optional[np.ndarray]:
        """
        在一条窄带 ROI 内做一次精细分割（GrabCut）

        初始化策略（和主分割的思路一致，但范围小得多）：

        - 窄带内、被主掩膜覆盖的像素 → 可能前景（PR_FGD）
        - 窄带内、主掩膜没覆盖的像素 → 可能背景（PR_BGD）
        - 主掩膜覆盖充分（≥30% 带宽）的行 → 确定前景（GC_FGD）
        - 窄带**远离检测框**的那一行 → 确定背景（GC_BGD）
          （上带的最上边是天空，下带的最下边是水面）
        - 窄带**贴着检测框**的那一行 → 可能前景（框内必有船）

        :param image: 全幅图像
        :param band: 窄带 (x1, y1, x2, y2)，全幅坐标，右下开区间
        :param prior_mask: 主分割掩膜（提供前景先验）
        :param side: 'top' / 'bottom'，决定哪一端是确定背景
        :return: 窄带内的前景掩膜（uint8 0/255，尺寸=窄带）；失败返回 None
        """
        if image is None or image.size == 0:
            return None

        bx1, by1, bx2, by2 = [int(v) for v in band]
        h, w = image.shape[:2]
        bx1 = max(0, min(bx1, w))
        by1 = max(0, min(by1, h))
        bx2 = max(bx1, min(bx2, w))
        by2 = max(by1, min(by2, h))
        cw = bx2 - bx1
        ch = by2 - by1
        if cw < 12 or ch < 4:
            return None

        crop = np.ascontiguousarray(image[by1:by2, bx1:bx2])
        if prior_mask is not None and prior_mask.size:
            prior = (prior_mask[by1:by2, bx1:bx2] > 0).astype(np.uint8)
            if prior.shape[:2] != (ch, cw):
                return None
        else:
            prior = np.zeros((ch, cw), dtype=np.uint8)

        # ── 水平方向收窄到"结构所在的那一段" ──
        #
        # 窄带常常横跨整条船（例如船体很宽、桅杆很窄），
        # 此时前景只占带宽的百分之几，GrabCut 的背景模型几乎学不到东西，
        # 结果不是"全前景"就是"全背景"，直接判定为退化。
        #
        # 解决办法：把窄带裁到**主掩膜在带内的水平范围**（再留一点余量）。
        # 对桅杆来说这就是几十像素宽的小窗口，前景/背景比例正常，
        # GrabCut 才能真正把桅杆与天空分开。
        cols = np.nonzero(prior.any(axis=0))[0]
        if cols.size:
            px1 = int(cols.min())
            px2 = int(cols.max()) + 1
            margin = max(6, int(round(0.25 * (px2 - px1))))
            px1 = max(0, px1 - margin)
            px2 = min(cw, px2 + margin)
            if px2 > px1:
                crop = np.ascontiguousarray(crop[:, px1:px2])
                prior = np.ascontiguousarray(prior[:, px1:px2])
                cw = px2 - px1

        gcm = np.full((ch, cw), cv2.GC_PR_BGD, dtype=np.uint8)
        gcm[prior > 0] = cv2.GC_PR_FGD

        # 主掩膜覆盖充分的一行 → 确定前景（给 GrabCut 干净的前景种子）
        widths = prior.sum(axis=1)
        solid = widths >= max(3, int(0.3 * cw))
        if np.any(solid):
            gcm[solid, :] = cv2.GC_FGD

        # 贴框的一行是船体（可能前景），离框最远的一行是天空/水面（确定背景）
        if side == 'top':
            gcm[-1, :] = np.where(gcm[-1, :] == cv2.GC_FGD, cv2.GC_FGD, cv2.GC_PR_FGD)
            gcm[0, :] = cv2.GC_BGD
        else:
            gcm[0, :] = np.where(gcm[0, :] == cv2.GC_FGD, cv2.GC_FGD, cv2.GC_PR_FGD)
            gcm[-1, :] = cv2.GC_BGD

        try:
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(crop, gcm, None, bgd_model, fgd_model,
                        iterCount=3, mode=cv2.GC_INIT_WITH_MASK)
        except Exception as exc:
            print(f'[分割] 边缘 ROI 精细分割失败: {exc}')
            return None

        fg = np.where((gcm == cv2.GC_FGD) | (gcm == cv2.GC_PR_FGD),
                      255, 0).astype(np.uint8)

        coverage = float((fg > 0).sum()) / float(max(ch * cw, 1))
        if coverage < 0.02 or coverage > 0.95:
            # 前景几乎铺满（或几乎没有）→ 判定为退化，不用它
            return None
        return fg

    # ------------------------------------------------------------------
    @staticmethod
    def _band_edge_candidate(band_mask: Optional[np.ndarray],
                             band_y1: int,
                             band_y2: int,
                             top: bool) -> Optional[Tuple[int, float]]:
        """
        从窄带前景掩膜里取出该处的边缘候选

        :param band_mask: 窄带前景掩膜（uint8）
        :param band_y1: 窄带起始行（全幅坐标）
        :param band_y2: 窄带结束行（全幅坐标，右开）
        :param top: True 取最靠上的前景行（桅杆顶），False 取最靠下的（水线）
        :return: (全幅行号, 置信度)；没有可用前景返回 None
        """
        if band_mask is None or band_mask.size == 0:
            return None
        rows = (band_mask > 0).sum(axis=1)
        # 单像素宽的噪声行不算结构，至少要 2 px
        valid = np.nonzero(rows >= 2)[0]
        if valid.size == 0:
            return None

        idx = int(valid.min()) if top else int(valid.max())
        coverage = float((band_mask > 0).sum()) / float(max(band_mask.size, 1))
        conf = float(np.clip(0.5 + 0.5 * coverage, 0.0, 1.0))
        return band_y1 + idx, conf

    # ------------------------------------------------------------------
    @staticmethod
    def _check_mask_plausibility(mask: np.ndarray,
                                 bbox: Tuple[int, int, int, int],
                                 check_area: bool = True
                                 ) -> Tuple[bool, str]:
        """
        校验分割掩膜与检测框是否指向**同一艘船**

        背景：COCO 预训练的 'boat' 类会把画面里所有小艇都检出来。
        自训练检测框给出的可能是"大船"（框高 400 px），
        而 YOLO-seg 在同一个框里选到了另一条小船（掩膜高 84 px），
        这种情况下采纳掩膜会让测高结果严重偏小。

        判据（任一不满足即判定为"不是同一艘船"）：

        1. 掩膜与检测框的**重叠面积**必须大于 0（完全不相交说明选错了实例）；
        2. 掩膜的**垂直跨度**（掩膜最低行 − 最高行）与框高之比，
           必须落在 ``[min_ratio, max_ratio]`` 内 —— 检测框是 YOLO 的紧致框，
           真实船体高度与框高之比实测在 0.6~1.5；
        3. 掩膜**面积**与框面积之比不能过小（说明掩膜只是框内的一小块）。
           该项只对神经网络路径生效（``check_area=True``）：
           GrabCut 的掩膜面积本来就可能远小于框（框画得松），
           对它做面积约束会误杀。

        :param mask: 全幅尺寸的 uint8 掩膜
        :param bbox: 检测框 (x1, y1, x2, y2)
        :param check_area: 是否启用面积比检查
        :return: ``(是否可信, 原因说明)``
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        bh = max(y2 - y1, 1)
        bw = max(x2 - x1, 1)

        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            return False, '掩膜为空'

        m_top = int(ys.min())
        m_bottom = int(ys.max())
        m_h = max(m_bottom - m_top, 1)

        # 1. 重叠面积
        ox1, ox2 = max(x1, int(xs.min())), min(x2, int(xs.max()))
        oy1, oy2 = max(y1, m_top), min(y2, m_bottom)
        overlap = max(0, ox2 - ox1) * max(0, oy2 - oy1)
        if overlap <= 0:
            return False, f'掩膜与检测框不相交 (掩膜 x[{int(xs.min())},{int(xs.max())}])'

        # 2. 垂直跨度比
        min_ratio, max_ratio = 0.35, 2.5
        ratio = m_h / bh
        if ratio < min_ratio:
            return False, f'掩膜高度仅为框高的 {ratio:.2f}（{m_h}px vs {bh}px）'
        if ratio > max_ratio:
            return False, f'掩膜高度是框高的 {ratio:.2f}（{m_h}px vs {bh}px）'

        # 3. 面积比
        if check_area:
            area_ratio = float(mask.sum() / 255.0) / float(bw * bh)
            if area_ratio < 0.05:
                return False, f'掩膜面积仅为框面积的 {area_ratio:.2%}'

        return True, 'ok'

    # ------------------------------------------------------------------
    def _grabcut_segment(self, image: np.ndarray,
                         bbox: Tuple[int, int, int, int],
                         edges: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """
        GrabCut 经典分割（最后的兜底路径）

        初始化策略：
        1. 以检测框为" probable FG"，框内缩一圈为" definite FG"
        2. 框外一圈为" definite BG"，其余为 " probable BG"
        3. 框内强边缘像素（来自 HED 先验）额外标为 definite FG
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            return None

        # ── 只在 ROI 上做 GrabCut ──
        #
        # 在整幅图（1920×1080）上跑 grabCut 实测要 7 s，视频链路完全跑不动。
        # GrabCut 的复杂度与像素数成正比，而我们要的只是"框内那块船体"，
        # 因此改成：把图裁到"检测框 + 背景环"再跑，最后贴回整幅尺寸。
        # 背景环给 GrabCut 提供背景样本，语义与原实现一致。
        pad = max(8, int(round(0.25 * min(bw, bh))))
        ox1 = max(0, x1 - pad)
        oy1 = max(0, y1 - pad)
        ox2 = min(w, x2 + pad)
        oy2 = min(h, y2 + pad)
        if ox2 - ox1 < 8 or oy2 - oy1 < 8:
            return None

        roi = np.ascontiguousarray(image[oy1:oy2, ox1:ox2])
        rh, rw = roi.shape[:2]

        # ── 降采样加速 ──
        #
        # GrabCut 的复杂度与像素数近似成正比：
        # 大船的 ROI 可达 1200×600 ≈ 70 万像素，实测单船要 10 s，
        # 视频链路完全跑不动。而我们要的只是"框内那块船体"的**轮廓**，
        # 对像素级精度要求并不高（后面还要做连通域清理与边缘精化）。
        # 因此把 ROI 缩到固定像素预算内再跑，最后把掩膜放大回去。
        scale = 1.0
        if rh * rw > self.GRABCUT_MAX_PIXELS:
            scale = (self.GRABCUT_MAX_PIXELS / float(rh * rw)) ** 0.5
            new_w = max(16, int(round(rw * scale)))
            new_h = max(16, int(round(rh * scale)))
            roi_small = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            roi_small = roi
            new_w, new_h = rw, rh
        sh, sw = roi_small.shape[:2]

        mask = np.zeros((sh, sw), dtype=np.uint8)
        mask[:] = cv2.GC_BGD

        # 局部坐标下的检测框（缩放到降采样后的坐标系）
        lx1, ly1 = x1 - ox1, y1 - oy1
        lx2, ly2 = x2 - ox1, y2 - oy1
        sx1, sy1 = int(round(lx1 * scale)), int(round(ly1 * scale))
        sx2, sy2 = int(round(lx2 * scale)), int(round(ly2 * scale))
        sx1 = max(0, min(sx1, sw - 1))
        sy1 = max(0, min(sy1, sh - 1))
        sx2 = max(sx1 + 1, min(sx2, sw))
        sy2 = max(sy1 + 1, min(sy2, sh))

        # 框外一圈 → 可能的背景（供 GrabCut 学习背景分布）
        mask[:] = cv2.GC_PR_BGD
        mask[sy1:sy2, sx1:sx2] = cv2.GC_PR_FGD

        # ── 确定前景（GC_FGD）的种子怎么选 ──
        #
        # GrabCut 的前景高斯模型是用 GC_FGD 像素的**颜色**初始化并迭代更新的，
        # 而 GC_FGD 的像素**永远不会被重新分类**。这里曾经把"框内缩 25% 的
        # 一整块"直接标成确定前景，只要那块区域混进背景像素（框偏上时框内
        # 上部是水面），背景颜色就进了前景模型 → 整幅 ROI 的背景都被判成
        # 前景（实测掩膜覆盖 99% 的 ROI，上下边缘跑到 y=86 / y=234）。
        #
        # 正确做法（GrabCut 原始矩形模式的精神）：框内 = 可能前景(PR_FGD)，
        # 框外 = 可能背景(PR_BGD)；只把**确实属于船体**的一小部分像素标成
        # 确定前景(GC_FGD)，靠"与背景环的颜色差异"选出来，而不是靠位置去猜。
        ring = np.ones((sh, sw), dtype=bool)
        ring[sy1:sy2, sx1:sx2] = False
        ring_px = roi_small[ring].reshape(-1, 3)
        bg_color = None
        if ring_px.shape[0] >= 32:
            bg_color = np.median(ring_px, axis=0)

        seed = None
        if bg_color is not None:
            inner = roi_small[sy1:sy2, sx1:sx2].reshape(-1, 3).astype(np.float32)
            diff = np.linalg.norm(inner - bg_color.reshape(1, 3), axis=1)
            # 阈值取"船体色差水平"的一半：
            #   diff 的 95 分位大致就是船体与背景的色差水平（只要船体在框内
            #   占 5% 以上），取它的一半可以把船体稳稳地选进来、
            #   又把背景像素（色差≈0）排除掉。
            # 注意不能用 60 分位做阈值 —— 船体占比接近 60% 时阈值会正好
            # 落在船体的色差上，">" 的严格比较会把整条船体排除掉。
            thr = max(15.0, 0.4 * float(np.percentile(diff, 95)))
            cand = diff > thr
            if int(cand.sum()) >= max(16, int(0.02 * inner.shape[0])):
                seed = cand.reshape(sy2 - sy1, sx2 - sx1)

        if seed is not None:
            region = mask[sy1:sy2, sx1:sx2]
            region[seed] = cv2.GC_FGD
            mask[sy1:sy2, sx1:sx2] = region
        else:
            # 退化路径：背景环不可用（框贴着图边）或框内与背景同色
            # → 只用**中心一小块**当确定前景。
            # 检测框中心几乎一定落在船体上；面积小 → 不易污染前景模型。
            ccx = (sx1 + sx2) // 2
            ccy = (sy1 + sy2) // 2
            rad = max(1, int(round(0.06 * min(sx2 - sx1, sy2 - sy1))))
            mx1, mx2 = max(sx1, ccx - rad), min(sx2, ccx + rad + 1)
            my1, my2 = max(sy1, ccy - rad), min(sy2, ccy + rad + 1)
            if mx2 > mx1 and my2 > my1:
                mask[my1:my2, mx1:mx2] = cv2.GC_FGD

        # HED 边缘先验：框内强边缘处补充为**可能**前景。
        #
        # 注意只能标 PR_FGD 而不能标 GC_FGD —— 强边缘同样可能落在水面反光、
        # 邻船边界上，标成确定前景会把背景颜色再次塞进前景模型。
        if edges is not None and edges.size:
            e = edges[y1:y2, x1:x2]
            if e.size and e.max() > 0:
                strong = (e > 0).astype(np.uint8)
                strong = cv2.erode(strong, np.ones((2, 2), np.uint8), iterations=1)
                if strong.shape[:2] != (sy2 - sy1, sx2 - sx1):
                    strong = cv2.resize(strong, (sx2 - sx1, sy2 - sy1),
                                        interpolation=cv2.INTER_NEAREST)
                region = mask[sy1:sy2, sx1:sx2]
                region[strong > 0] = cv2.GC_PR_FGD
                mask[sy1:sy2, sx1:sx2] = region

        try:
            bgd_model = np.zeros((1, 65), dtype=np.float64)
            fgd_model = np.zeros((1, 65), dtype=np.float64)
            cv2.grabCut(roi_small, mask, None, bgd_model, fgd_model,
                        iterCount=3, mode=cv2.GC_INIT_WITH_MASK)
        except Exception as e:
            print(f'[分割] GrabCut 失败: {e}')
            return None

        roi_binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0)
        roi_binary = roi_binary.astype(np.uint8)

        # ── 退化检查 ──
        #
        # 前景模型一旦被污染（背景颜色混进去），GrabCut 会把整幅 ROI 的背景
        # 都判成前景 —— 掩膜覆盖率接近 100%，上下边缘跑到船体外面的水/天空上，
        # 测高会严重偏大。这里直接判定为不可用，交给上层回退到检测框。
        coverage = float((roi_binary > 0).sum()) / float(max(sh * sw, 1))
        if coverage > 0.90:
            print(f'[分割] GrabCut 掩膜覆盖 {coverage:.0%} 的 ROI，'
                  f'判定为退化（前景模型被污染），放弃本次分割')
            return None

        # 放回 ROI 的原始分辨率
        if roi_binary.shape[:2] != (rh, rw):
            roi_binary = cv2.resize(roi_binary, (rw, rh),
                                    interpolation=cv2.INTER_NEAREST)

        # 贴回整幅尺寸（下游按整幅图坐标使用）
        binary = np.zeros((h, w), dtype=np.uint8)
        binary[oy1:oy2, ox1:ox2] = roi_binary

        # 形态学清理
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

        if not np.any(binary > 0):
            return None
        return binary

    # ------------------------------------------------------------------
    @staticmethod
    def _select_component(mask: np.ndarray,
                          bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        只保留与检测框最匹配的连通块

        旧实现是"取包含检测框中心的连通块"，但检测框中心**不一定**落在船上
        （实测 YOLO 的检测框中心就是背景），
        于是规则退化成"取面积最大的连通块"，还可能选中邻船。
        现在改成"与检测框重叠面积最大"，
        重叠相同时优先取包含框中心的块，再退到面积最大的块。
        """
        binary = (mask > 0).astype(np.uint8)
        if not np.any(binary):
            return mask

        x1, y1, x2, y2 = bbox
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num <= 1:
            return mask

        label_at_center = labels[min(cy, labels.shape[0] - 1), min(cx, labels.shape[1] - 1)]

        best_label = 0
        best_key = None
        for label in range(1, num):
            bx, by, bw, bh, area = stats[label]
            ox1, oy1 = max(x1, bx), max(y1, by)
            ox2, oy2 = min(x2, bx + bw), min(y2, by + bh)
            overlap = max(0, ox2 - ox1) * max(0, oy2 - oy1)
            key = (overlap, 1 if label == label_at_center else 0, area)
            if best_key is None or key > best_key:
                best_key = key
                best_label = label

        if best_label == 0:
            return mask
        return np.where(labels == best_label, 255, 0).astype(np.uint8)
