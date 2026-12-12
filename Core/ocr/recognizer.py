# Core/ocr/recognizer.py
"""
图像参数识别器

流程：
    1. 按固定 ROI 切出 OSD 区域（左上时间 / 右上角度焦距 / 中下距离）
    2. 每个 ROI 做**分级预处理**后送 OCR 引擎（三个 ROI **并行**识别）
    3. ROI 拿到的核心参数不足 2 个时，再用全图兜底识别
       （兜底走"先检测后按需识别"，整图不再 2 倍放大）
    4. 把文本交给 OSDParamParser 解析成结构化参数

相对旧实现的性能改动：
1. **分级预处理**：按输入尺寸自适应倍率（小 ROI 放大 2 倍、中等 1.5 倍、
   大图下采样到最长边 1280），倍率决策见 :meth:`_preprocess_scale_for`。
2. **三路 ROI 并行**：ONNX Runtime 推理释放 GIL，用 ``ThreadPoolExecutor``
   （最多 3 个 worker）并行；结果按 ``ROI_REGIONS`` 固定顺序回收，
   单个 ROI 抛异常只影响它自己。
3. **整图兜底降级**：不再 2 倍放大，改成"先检测后按需识别"。
4. **结果缓存**：按图像内容哈希做有界 LRU 缓存（容量 64）。
5. **可观测性**：:attr:`last_timing` 记录最近一次识别的分段耗时。
"""
from __future__ import annotations

import copy
import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..utils.app_paths import get_logs_dir
from .backend import OCREngine
from .parser import OSDParamParser
from .types import PARAM_KEYS, ImageParamRecognitionResult, OCRTextItem

#: 固定 ROI 名称与归一化坐标 (x1, y1, x2, y2)
ROI_REGIONS: Dict[str, Tuple[float, float, float, float]] = {
    "top_left": (0.00, 0.00, 0.38, 0.18),      # 拍摄时间
    "top_right": (0.40, 0.00, 1.00, 0.45),     # 视场角 / 焦距 / 变倍 / 云台角
    "center_bottom": (0.20, 0.60, 0.80, 1.00),  # 激光测距距离
}

#: 结果缓存容量（LRU，超过即淘汰最旧的）
CACHE_CAPACITY = 64

#: ROI 并行识别的最大 worker 数（三个 ROI）
MAX_OCR_WORKERS = 3

#: 分级预处理的尺寸阈值（按输入最长边 L 判定）
SCALE_SMALL_MAX = 640       # L <= 640        → 放大 2 倍
SCALE_MID_MAX = 1280        # 640 < L <= 1280 → 放大 1.5 倍
SCALE_LARGE_TARGET = 1280   # L > 1280        → 下采样到最长边 1280


# ----------------------------------------------------------------------
# 模块级纯函数（线程安全，供 ROI 并行 worker 直接调用）
# ----------------------------------------------------------------------
def _preprocess_scale_for_size(size: Tuple[int, int]) -> float:
    """
    按输入尺寸决定预处理倍率（纯函数，便于单测）。

    规则（按输入最长边 L）：

    * ``L <= 640``：放大 2 倍（小 ROI 放大有助识别）
    * ``640 < L <= 1280``：放大 1.5 倍
    * ``L > 1280``：不放大，反而下采样到最长边 1280（倍率 = 1280 / L < 1）

    :param size: (高, 宽)
    :return: 缩放倍率（>1 放大，<1 缩小，==1 原尺寸）
    """
    h = int(size[0])
    w = int(size[1])
    longest = max(h, w)
    if longest <= 0:
        return 1.0
    if longest <= SCALE_SMALL_MAX:
        return 2.0
    if longest <= SCALE_MID_MAX:
        return 1.5
    return SCALE_LARGE_TARGET / float(longest)


def _preprocess_image(img: np.ndarray, scale: float) -> np.ndarray:
    """
    缩放 + CLAHE + 中值滤波（纯 numpy/opencv 运算，线程安全）。

    放大用 INTER_CUBIC（小图放大要锐），缩小用 INTER_AREA（抗锯齿）。
    """
    if scale is None or abs(scale - 1.0) < 1e-6:
        scaled = img
    elif scale < 1.0:
        scaled = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        scaled = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY) if len(scaled.shape) == 3 else scaled.copy()

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.medianBlur(enhanced, 3)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)


def _ocr_roi_worker(roi_name: str, roi_img: np.ndarray, engine: OCREngine,
                     enable_preprocess: bool) -> Dict[str, Any]:
    """
    单个 ROI 的「预处理 + 识别」，供线程池并行调用。

    刻意做成**模块级函数**：只依赖显式传入的 ``engine``，
    不读写 recognizer 上的任何可变状态，天然满足线程安全要求。
    异常在这里被隔离成返回值，不会让整批失败。

    :return: {"name", "items", "processed", "pre_ms", "ocr_ms", "error"}
    """
    out: Dict[str, Any] = {
        "name": roi_name, "items": [], "processed": None,
        "pre_ms": 0.0, "ocr_ms": 0.0, "error": None,
    }
    try:
        t0 = time.perf_counter()
        if enable_preprocess:
            processed = _preprocess_image(
                roi_img, _preprocess_scale_for_size(roi_img.shape[:2])
            )
        else:
            processed = roi_img.copy()
        out["pre_ms"] = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        out["items"] = engine.recognize(processed)
        out["ocr_ms"] = (time.perf_counter() - t0) * 1000.0
        out["processed"] = processed
    except Exception as exc:  # 单个 ROI 失败不影响其它 ROI
        out["error"] = exc
    return out


class ImageParamRecognizer:
    """
    图像参数识别器

    :param backend: OCR 后端（auto / rapid / none）
    :param model_root: OCR 模型根目录（None 自动解析）
    :param use_fixed_roi: 是否按固定 ROI 切图
    :param enable_preprocess: 是否做 OCR 预处理
    :param debug: 是否保留调试图像
    """

    def __init__(self, backend: str = "auto", model_root: Optional[str] = None,
                 use_fixed_roi: bool = True, enable_preprocess: bool = True,
                 debug: bool = False, enable_full_fallback: bool = True,
                 fallback_max_side: int = 1280):
        self.use_fixed_roi = use_fixed_roi
        self.enable_preprocess = enable_preprocess
        self.debug = debug

        #: 是否允许"整图兜底"（ROI 没识别出东西时再扫一遍全图）
        self.enable_full_fallback = enable_full_fallback

        #: 整图兜底时把图缩到最长边不超过该值再检测。
        #: OSD 文字在画面里很大，缩到 1280 仍能检出，
        #: 但检测耗时与像素数成正比 —— 实测 1080p 兜底要 ~2.9 s，缩后 ~0.4 s。
        self.fallback_max_side = int(fallback_max_side)

        self.parser = OSDParamParser()
        self.engine = OCREngine(backend=backend, model_root=model_root, debug=debug)

        # 最近一次识别的分段耗时（毫秒），见 :meth:`recognize_from_image`
        self.last_timing: Dict[str, float] = {}

        # 有界 LRU 结果缓存：key = 图像内容哈希，value = ImageParamRecognitionResult
        self._cache: "OrderedDict[bytes, ImageParamRecognitionResult]" = OrderedDict()
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 属性透传（方便调用方查询后端状态）
    # ------------------------------------------------------------------
    @property
    def backend(self):
        """期望的后端"""
        return self.engine.requested_backend

    @property
    def actual_backend(self):
        """实际生效的后端"""
        return self.engine.actual_backend

    @property
    def model_root(self) -> Optional[str]:
        return self.engine.model_root

    # ------------------------------------------------------------------
    # 缓存
    # ------------------------------------------------------------------
    def clear_cache(self) -> None:
        """清空结果缓存（换了引擎/模型或怀疑命中了脏数据时调用）"""
        with self._cache_lock:
            self._cache.clear()

    @staticmethod
    def _cache_key(img: np.ndarray) -> bytes:
        """
        缓存 key = 图像内容哈希。

        用 blake2b（比 sha 快很多，16 字节足够），
        并把 shape 一起算进去，避免不同尺寸的图误命中。
        """
        h = hashlib.blake2b(digest_size=16)
        h.update(img.tobytes())
        h.update(repr(img.shape).encode("utf-8"))
        return h.digest()

    def _cache_get(self, key: bytes) -> Optional[ImageParamRecognitionResult]:
        """取缓存并顺带刷新 LRU 顺序"""
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
            return cached

    def _cache_put(self, key: bytes, result: ImageParamRecognitionResult) -> None:
        """写缓存，超出容量时淘汰最旧的"""
        with self._cache_lock:
            self._cache[key] = result
            self._cache.move_to_end(key)
            while len(self._cache) > CACHE_CAPACITY:
                self._cache.popitem(last=False)

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def recognize_from_image(self, img: np.ndarray) -> ImageParamRecognitionResult:
        """识别一张图里的 OSD 参数"""
        t_start = time.perf_counter()

        if img is None or img.size == 0:
            result = ImageParamRecognitionResult()
            result.message = "输入图像为空"
            self.last_timing = {"total_ms": (time.perf_counter() - t_start) * 1000.0}
            return result

        # —— 结果缓存：同一帧重复识别直接返回副本 ——
        cache_key = self._cache_key(img)
        cached = self._cache_get(cache_key)
        if cached is not None:
            self.last_timing = {
                "cache_hit": 1.0,
                "total_ms": (time.perf_counter() - t_start) * 1000.0,
            }
            return copy.deepcopy(cached)

        result = ImageParamRecognitionResult()
        H, W = img.shape[:2]

        roi_images, roi_boxes = self.extract_param_regions(img)
        result.used_rois = roi_boxes

        all_text_items: List[OCRTextItem] = []
        region_ocr_texts: Dict[str, str] = {}
        roi_ocr_ms: Dict[str, float] = {}
        roi_pre_ms = 0.0

        # —— 三个 ROI 并行识别（结果按 ROI_REGIONS 固定顺序回收）——
        roi_names = [name for name in ROI_REGIONS if name in roi_images]
        roi_results = self._recognize_rois(roi_images, roi_names)

        for roi_name in roi_names:
            item = roi_results.get(roi_name) or {}
            roi_ocr_ms[roi_name] = float(item.get("ocr_ms", 0.0))
            roi_pre_ms += float(item.get("pre_ms", 0.0))

            roi_img = roi_images[roi_name]
            processed = item.get("processed")
            if self.debug:
                result.debug_images[f"{roi_name}_raw"] = roi_img
                if processed is not None:
                    result.debug_images[f"{roi_name}_processed"] = processed

            text_items: List[OCRTextItem] = item.get("items") or []
            all_text_items.extend(text_items)
            region_ocr_texts[roi_name] = "\n".join(it.text for it in text_items)

            if item.get("error") is not None:
                print(f"[OCR DEBUG] ROI({roi_name}) 识别异常已忽略: {item['error']!r}")
                continue
            if text_items:
                texts = [it.text for it in text_items]
                self._append_debug_log(f"{roi_name}: {texts}")

        merged_text = self.merge_ocr_texts(all_text_items)

        # 先粗判一次：核心参数（焦距/视场角/水平角/俯仰角）拿到 2 个以上就不再跑全图
        preview = self.parser.parse(merged_text, region_texts=region_ocr_texts)
        identified = preview.get("identified_params", {})
        found_core = sum(1 for k in ("f_mm", "fov_deg", "pan_deg", "tilt_deg") if k in identified)

        # 全黑暖机图直接返回
        if img.sum() == 0:
            result.backend = self.engine.actual_backend.value
            result.raw_texts = all_text_items
            result.merged_text = merged_text
            result.message = "空白图像，跳过识别"
            self.last_timing = {
                "roi_preprocess_ms": roi_pre_ms,
                "roi_ocr_ms": roi_ocr_ms,
                "fallback_ms": 0.0,
                "total_ms": (time.perf_counter() - t_start) * 1000.0,
            }
            return result

        fallback_ms = 0.0
        # 整图兜底：ROI 没凑齐 2 个核心参数时，再扫一遍全图。
        #
        # 触发条件保持原样（found_core < 2）—— 不能收得更紧：
        # 热像 OSD 的时间字段有时能读出字（"00:0"）却解析不出任何参数，
        # 这时仍然需要靠整图扫描才能把焦距/距离找回来。
        #
        # 真正让整图兜底不再拖慢整条链路的，是**识别阈值修复**：
        # 阈值之前是失效的死参数（实际按 RapidOCR 默认 0.5 过滤），
        # 热像 OSD 文字全部被丢在门外 → found_core 恒为 0 → 每帧都触发兜底。
        # 阈值修好之后 ROI 直接解析出 4 个核心参数，兜底自然不再触发。
        if self.enable_full_fallback and found_core < 2:
            t0 = time.perf_counter()
            # 整图兜底：不再 2 倍放大（按分级预处理规则，大图会下采样到 1280），
            # 并且改成"先检测后按需识别"——整图没文本框就不跑整幅图的文字识别。
            processed_full = self.preprocess_for_ocr(img) if self.enable_preprocess else img.copy()
            # 再按 fallback_max_side 兜一次底：整图扫描的耗时与像素数成正比，
            # 而 OSD 文字在画面里很大，缩到 1280 仍能检出。
            if self.fallback_max_side > 0:
                fh, fw = processed_full.shape[:2]
                fl = max(fh, fw)
                if fl > self.fallback_max_side:
                    sc = self.fallback_max_side / float(fl)
                    processed_full = cv2.resize(
                        processed_full, (int(fw * sc), int(fh * sc)),
                        interpolation=cv2.INTER_AREA)
            n_boxes, full_items = self.engine.recognize_detect_first(processed_full)
            fallback_ms = (time.perf_counter() - t0) * 1000.0

            full_merged = self.merge_ocr_texts(full_items)
            if full_merged.strip():
                merged_text = (merged_text + "\n" + full_merged).strip()
                all_text_items.extend(full_items)
            if n_boxes == 0:
                print("[OCR DEBUG] 整图未检测到文本框，跳过整图兜底识别")
        elif found_core < 2 and not self.enable_full_fallback:
            print("[OCR DEBUG] 整图兜底已关闭，跳过")

        result.raw_texts = all_text_items
        result.backend = self.engine.actual_backend.value
        result.merged_text = merged_text

        parsed = self.parser.parse(merged_text, img_shape=(H, W), region_texts=region_ocr_texts)
        result.params = parsed

        identified_keys = [k for k in PARAM_KEYS if parsed.get(k) is not None]
        result.identified_keys = identified_keys
        result.success = len(identified_keys) > 0

        if result.success:
            result.message = f"识别成功，共提取 {len(identified_keys)} 项参数"
        else:
            print(f"[OCR识别失败] 原始识别文本内容:\n{merged_text}")
            result.message = "未识别到有效参数"

        self.last_timing = {
            "roi_preprocess_ms": roi_pre_ms,
            "roi_ocr_ms": roi_ocr_ms,
            "fallback_ms": fallback_ms,
            "total_ms": (time.perf_counter() - t_start) * 1000.0,
        }
        # 只打一行汇总，避免每帧刷屏（逐 ROI 明细仍写入调试日志文件）
        self._print_timing_summary(found_core, len(identified_keys))
        # 写入 LRU 缓存（下次同一帧直接命中）
        self._cache_put(cache_key, result)
        return result

    # ------------------------------------------------------------------
    # ROI 并行
    # ------------------------------------------------------------------
    def _recognize_rois(self, roi_images: Dict[str, np.ndarray],
                         roi_names: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        并行跑多个 ROI 的 OCR。

        * 用 ``ThreadPoolExecutor``（最多 3 个 worker）；
        * ONNX Runtime 推理会释放 GIL，线程并行是有效的；
        * 单个 ROI 抛异常在 worker 内被隔离，不影响其它 ROI；
        * 返回的字典按 ``roi_names`` 的固定顺序填充，与线程完成顺序无关。
        """
        results: Dict[str, Dict[str, Any]] = {}
        if not roi_names:
            return results

        engine = self.engine
        enable_preprocess = self.enable_preprocess

        with ThreadPoolExecutor(max_workers=min(MAX_OCR_WORKERS, len(roi_names))) as pool:
            futures = {
                pool.submit(_ocr_roi_worker, name, roi_images[name], engine,
                            enable_preprocess): name
                for name in roi_names
            }
            for future, name in futures.items():
                try:
                    results[name] = future.result()
                except Exception as exc:  # 理论上 worker 已兜底，这里再兜一层
                    results[name] = {
                        "name": name, "items": [], "processed": None,
                        "pre_ms": 0.0, "ocr_ms": 0.0, "error": exc,
                    }
        return results

    # ------------------------------------------------------------------
    # ROI 与预处理
    # ------------------------------------------------------------------
    def extract_param_regions(self, img: np.ndarray):
        """按归一化坐标切出 OSD 区域"""
        H, W = img.shape[:2]

        roi_boxes = {
            name: (
                int(W * x1), int(H * y1), int(W * x2), int(H * y2)
            )
            for name, (x1, y1, x2, y2) in ROI_REGIONS.items()
        }

        roi_images = {}
        for name, (x1, y1, x2, y2) in roi_boxes.items():
            x1 = max(0, min(x1, W - 1))
            x2 = max(1, min(x2, W))
            y1 = max(0, min(y1, H - 1))
            y2 = max(1, min(y2, H))
            if x2 > x1 and y2 > y1:
                roi_images[name] = img[y1:y2, x1:x2].copy()

        return roi_images, roi_boxes

    def _preprocess_scale_for(self, size: Tuple[int, int]) -> float:
        """
        按输入尺寸决定预处理倍率（抽出来便于单测）。

        规则见 :func:`_preprocess_scale_for_size`。
        """
        return _preprocess_scale_for_size(size)

    def preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        针对热像仪 OSD 文字的温和预处理（分级缩放 + CLAHE + 中值滤波）。

        旧实现对所有输入统一 2 倍放大，整幅 1080p 图会被放到 3840x2160，
        这是整条链路里最慢的一步；现在按尺寸自适应（见 :meth:`_preprocess_scale_for`）。
        """
        if img is None or img.size == 0:
            return img
        return _preprocess_image(img, self._preprocess_scale_for(img.shape[:2]))

    # ------------------------------------------------------------------
    # 文本合并
    # ------------------------------------------------------------------
    def merge_ocr_texts(self, text_items: List[OCRTextItem]) -> str:
        """合并多段 OCR 文本，并给无标签的数值补上语义前缀"""
        if not text_items:
            return ""

        texts = [it.text.strip() for it in text_items]
        texts = [t for t in texts if t and len(t) > 2]
        merged = "\n".join(texts)

        merged = re.sub(r"(^|\n)[视场角]*度([:：]\s*[0-9]+(?:\.[0-9]+)?\s*°?)", r"\1视场角度\2", merged)
        merged = re.sub(r"(^|\n)[焦距]*[位置]*([:：]\s*[0-9]+(?:\.[0-9]+)?\s*mm)", r"\1焦距位置\2", merged)
        merged = re.sub(r"(^|\n)[放大]*[倍数]*[:：]\s*([0-9]+(?:\.[0-9]+)?\s*/\s*[0-9]+(?:\.[0-9]+)?\s*x\s*[0-9]+(?:\.[0-9]+)?)",
                        r"\1放大倍数：\2", merged)
        merged = re.sub(r"(^|\n)([0-9]+(?:\.[0-9]+)?\s*(?:km|m))(?=\s|$)", r"\1激光测距：\2", merged)
        merged = re.sub(r"(^|\n)([+-]?[0-9]+(?:\.[0-9]+)?\s*°?\s*[\/|／]\s*[+-]?[0-9]+(?:\.[0-9]+)?\s*°?)",
                        r"\1云台：\2", merged)
        return merged

    # ------------------------------------------------------------------
    # 日志
    # ------------------------------------------------------------------
    def _append_debug_log(self, line: str) -> None:
        """把识别到的文本追加到用户日志目录（不再污染项目根目录）"""
        try:
            log_dir = get_logs_dir()
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, "ocr_debug.log"), "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def _print_timing_summary(self, found_core: int, n_identified: int) -> None:
        """每帧只打一行汇总（避免刷屏），逐 ROI 明细在 last_timing 里"""
        t = self.last_timing
        roi_ms = t.get("roi_ocr_ms", {}) or {}
        roi_part = ",".join(f"{k}={v:.0f}ms" for k, v in roi_ms.items())
        print(
            f"[OCR DEBUG] 核心参数={found_core} 提取={n_identified}项 | "
            f"ROI预处理={t.get('roi_preprocess_ms', 0.0):.0f}ms "
            f"ROI识别=[{roi_part}] "
            f"兜底={t.get('fallback_ms', 0.0):.0f}ms "
            f"总计={t.get('total_ms', 0.0):.0f}ms"
        )


# ----------------------------------------------------------------------
# 便捷函数
# ----------------------------------------------------------------------
def recognize_image_params(img: np.ndarray, backend: str = "auto",
                           use_fixed_roi: bool = True, enable_preprocess: bool = True,
                           debug: bool = False) -> ImageParamRecognitionResult:
    """
    一次性识别（内部自建识别器，适合脚本/测试/命令行）

    :param img: 待识别的图像（BGR）
    :param backend: OCR 引擎，见 :class:`ImageParamRecognizer`
    :param use_fixed_roi: 是否使用固定 OSD 区域
    :param enable_preprocess: 是否做预处理（去噪/增强）
    :param debug: 是否输出调试日志
    :return: :class:`ImageParamRecognitionResult`
    """
    recognizer = ImageParamRecognizer(
        backend=backend, use_fixed_roi=use_fixed_roi,
        enable_preprocess=enable_preprocess, debug=debug,
    )
    return recognizer.recognize_from_image(img)


def process_video_generator(video_path: str, seconds_interval: float = 20.0,
                            backend: str = "auto", use_fixed_roi: bool = True,
                            enable_preprocess: bool = True):
    """
    按时间间隔抽帧识别视频中的 OSD 参数

    :yield: (时间秒, 帧号, 帧图, 识别结果)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    recognizer = ImageParamRecognizer(
        backend=backend, use_fixed_roi=use_fixed_roi,
        enable_preprocess=enable_preprocess, debug=False,
    )

    frame_count = 0
    target_msec = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        if current_msec == 0.0 and frame_count > 10:
            current_msec = (frame_count / 25.0) * 1000.0

        if current_msec >= target_msec:
            result = recognizer.recognize_from_image(frame)
            yield current_msec / 1000.0, frame_count, frame, result
            target_msec += seconds_interval * 1000.0

        frame_count += 1

    cap.release()


def main(argv=None):
    """
    OSD 参数识别的命令行入口

    用法::

        # 识别单张图片
        python -m Core.ocr.recognizer 图片路径

        # 按 20 秒间隔抽帧识别视频
        python -m Core.ocr.recognizer 视频路径 --interval 20

    会把每一帧识别到的结构化参数打印出来（相机焦距、视场角、云台角度、时间戳等）。
    """
    import argparse
    import os

    parser = argparse.ArgumentParser(description="OSD 相机参数识别")
    parser.add_argument("path", help="图片或视频路径")
    parser.add_argument("--interval", type=float, default=20.0,
                        help="视频抽帧间隔（秒），默认 20")
    parser.add_argument("--backend", default="auto",
                        help="OCR 引擎：auto / rapid / none")
    parser.add_argument("--no-roi", action="store_true",
                        help="不使用固定 OSD 区域，整图识别")
    parser.add_argument("--debug", action="store_true", help="输出调试日志")
    args = parser.parse_args(argv)

    if not os.path.exists(args.path):
        print(f"错误：文件不存在: {args.path}")
        return 1

    is_video = args.path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.flv', '.ts'))

    if not is_video:
        from ..utils.image_io import imread_unicode
        img = imread_unicode(args.path)
        if img is None:
            print(f"错误：无法读取图片: {args.path}")
            return 1
        result = recognize_image_params(img, backend=args.backend,
                                         use_fixed_roi=not args.no_roi,
                                         debug=args.debug)
        print(f"识别引擎: {result.backend}")
        print(f"有效参数: {result.params.get('valid')}")
        for key, value in (result.params.get('identified_params') or {}).items():
            print(f"  {key} = {value}")
        if result.params.get('ocr_text'):
            print(f"原始文本: {result.params['ocr_text']}")
        return 0

    # 视频：按间隔抽帧
    print(f"按 {args.interval} 秒间隔抽帧识别: {args.path}")
    count = 0
    for seconds, frame_no, _frame, result in process_video_generator(
            args.path, seconds_interval=args.interval,
            backend=args.backend, use_fixed_roi=not args.no_roi):
        count += 1
        print(f"\n--- 帧 {frame_no}（{seconds:.1f}s）引擎={result.backend} ---")
        for key, value in (result.params.get('identified_params') or {}).items():
            print(f"  {key} = {value}")
    print(f"\n共处理 {count} 帧")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main() or 0)
