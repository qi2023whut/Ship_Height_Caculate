# -*- coding: utf-8 -*-
"""
图像参数识别模块

适配场景：
1. 船舶监控图像中的 OSD 参数识别
2. 重点识别左上角时间、右上角角度/焦距/倍率等参数
3. 支持从项目内置 OCR 模型目录加载，避免依赖用户缓存
"""

import os
import re
import cv2
import sys
import numpy as np
import traceback
import pyclipper
import builtins

builtins.pyclipper = pyclipper
from copy import deepcopy

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from .app_paths import get_logs_dir


def get_project_root() -> str:
    """
    获取项目资源根目录：
    - PyInstaller 打包后：优先使用 sys._MEIPASS
    - 普通 .py 运行：返回 Ship_Project 根目录
    """
    if hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS

    # 当前文件一般位于 Core/image_param_recognizer.py
    # 上一级是 Core，再上一级才是项目根目录
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_path(*parts: str) -> str:
    """
    基于运行时根目录拼接资源绝对路径
    """
    return os.path.join(get_project_root(), *parts)


def get_ocr_model_dirs() -> Tuple[str, str, str]:
    """
    获取 OCR 模型目录

    约定目录结构：
    assets/
      ocr_models/
        PP-OCRv5_server_det/
        PP-OCRv5_server_rec/
    """
    model_root = resource_path("assets", "ocr_models")
    det_model_dir = os.path.join(model_root, "PP-OCRv5_server_det")
    rec_model_dir = os.path.join(model_root, "PP-OCRv5_server_rec")
    return model_root, det_model_dir, rec_model_dir


class OCRBackend(Enum):
    AUTO = "auto"
    PADDLE = "paddle"
    RAPID = "rapid"
    TESSERACT = "tesseract"
    NONE = "none"


@dataclass
class OCRTextItem:
    text: str
    score: float = 0.0
    bbox: Optional[Any] = None


@dataclass
class ImageParamRecognitionResult:
    success: bool = False
    message: str = ""
    backend: str = "none"

    raw_texts: List[OCRTextItem] = field(default_factory=list)
    merged_text: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    used_rois: Dict[str, Tuple[int, int, int, int]] = field(default_factory=dict)
    debug_images: Dict[str, np.ndarray] = field(default_factory=dict)
    identified_keys: List[str] = field(default_factory=list)


class ImageParamRecognizer:
    """
    图像参数识别器
    """

    def __init__(
        self,
        backend: str = "auto",
        model_root: Optional[str] = None,
        use_fixed_roi: bool = True,
        enable_preprocess: bool = True,
        debug: bool = False
    ):
        self.backend = OCRBackend(backend) if backend in [e.value for e in OCRBackend] else OCRBackend.AUTO
        self.use_fixed_roi = use_fixed_roi
        self.enable_preprocess = enable_preprocess
        self.debug = debug

        self.paddle_ocr = None
        self.rapid_ocr = None
        self.tesseract_available = False
        self.actual_backend = OCRBackend.NONE

        self.model_root = model_root
        self.det_model_dir = None
        self.rec_model_dir = None

        self._init_ocr_backend()

    # ------------------------------------------------------------------
    # 工具函数
    # ------------------------------------------------------------------
    def _is_frozen(self) -> bool:
        return hasattr(sys, "_MEIPASS")

    def _print_runtime_env(self):
        print(f"[OCR] 项目根目录: {get_project_root()}")
        print(f"[OCR] 当前工作目录 cwd: {os.getcwd()}")
        print(f"[OCR] sys.executable: {sys.executable}")
        print(f"[OCR] 是否为打包环境: {self._is_frozen()}")
        if self._is_frozen():
            print(f"[OCR] sys._MEIPASS: {sys._MEIPASS}")

    def _write_error_log(self, exc: Exception):
        try:
            log_dir = get_logs_dir()
            os.makedirs(log_dir, exist_ok=True)
            error_log_path = os.path.join(log_dir, "ocr_init_error.log")

            with open(error_log_path, "w", encoding="utf-8") as f:
                f.write("=== OCR INIT ERROR LOG ===\n")
                f.write(f"cwd: {os.getcwd()}\n")
                f.write(f"sys.executable: {sys.executable}\n")
                f.write(f"is_frozen: {self._is_frozen()}\n")
                if self._is_frozen():
                    f.write(f"sys._MEIPASS: {sys._MEIPASS}\n")
                f.write(f"project_root: {get_project_root()}\n")
                f.write(f"model_root: {self.model_root}\n")
                f.write(f"det_model_dir: {self.det_model_dir}\n")
                f.write(f"rec_model_dir: {self.rec_model_dir}\n")
                f.write("\n")
                f.write(f"repr(e): {repr(exc)}\n\n")
                f.write(traceback.format_exc())

            print(f"[OCR] 完整异常已写入: {error_log_path}")
        except Exception as log_e:
            print(f"[OCR] 写错误日志失败: {repr(log_e)}")

    def _patch_paddlex_deps_for_exe(self):
        """
        仅在 exe 环境下，尝试绕过 PaddleX 的依赖检查。
        这是工程兼容补丁，不影响 .py 环境。
        """
        if not self._is_frozen():
            return

        try:
            import paddlex.utils.deps as pdx_deps

            def _noop_require_extra(*args, **kwargs):
                return None

            def _noop_require_deps(*args, **kwargs):
                return None

            pdx_deps.require_extra = _noop_require_extra
            pdx_deps.require_deps = _noop_require_deps

            print("[OCR] 已在 exe 环境下禁用 PaddleX extra / deps 依赖检查")
        except Exception as patch_e:
            print(f"[OCR] PaddleX 依赖检查补丁注入失败: {repr(patch_e)}")

    def _recursive_replace_model_dirs(self, obj: Any) -> Any:
        """
        递归替换 YAML 中所有可能的相对模型路径，尽量兼容不同结构。
        """
        if isinstance(obj, dict):
            new_obj = {}
            for k, v in obj.items():
                new_v = self._recursive_replace_model_dirs(v)

                if k == "model_dir" and isinstance(new_v, str):
                    norm = new_v.replace("\\", "/").strip()

                    # 检测模型
                    if "PP-OCRv5_server_det" in norm:
                        new_v = os.path.abspath(self.det_model_dir)

                    # 识别模型
                    elif "PP-OCRv5_server_rec" in norm:
                        new_v = os.path.abspath(self.rec_model_dir)

                new_obj[k] = new_v
            return new_obj

        if isinstance(obj, list):
            return [self._recursive_replace_model_dirs(i) for i in obj]

        return obj

    def _collect_model_dir_values(self, obj: Any, bucket: Optional[List[str]] = None) -> List[str]:
        if bucket is None:
            bucket = []

        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "model_dir":
                    bucket.append(str(v))
                else:
                    self._collect_model_dir_values(v, bucket)
        elif isinstance(obj, list):
            for i in obj:
                self._collect_model_dir_values(i, bucket)

        return bucket

    # ------------------------------------------------------------------
    # OCR 初始化
    # ------------------------------------------------------------------
    def _init_ocr_backend(self):
        """
        初始化 OCR 后端
        优先从项目本地模型目录加载，不依赖用户缓存目录

        针对 exe 场景增强：
        1. 完整打印 traceback
        2. 纯净 ONNX 模式初始化
        """
        print("[OCR] 极速核心激活：正在使用 RapidOCR (ONNX Runtime) 硬件加速引擎")
        os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

        if self.backend in [OCRBackend.AUTO, OCRBackend.RAPID]:
            try:
                # 强力手段：将当前 Python 解释器的包目录加入搜索路径
                import sys
                lib_path = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages")
                if lib_path not in sys.path:
                    sys.path.append(lib_path)
                
                from rapidocr_onnxruntime import RapidOCR
                
                # 路径兜底：如果外部没传 model_root，我们需要自己获取一次
                if not self.model_root:
                    # 尝试从本项目默认逻辑获取
                    try:
                        from .image_param_recognizer import get_ocr_model_dirs
                        self.model_root, _, _ = get_ocr_model_dirs()
                    except:
                        # 极端情况下尝试定位 assets/ocr_models
                        self.model_root = os.path.join(os.getcwd(), "assets", "ocr_models")

                onnx_root = os.path.join(self.model_root, "onnx")
                det_model = os.path.join(onnx_root, "ch_PP-OCRv4_det_infer.onnx")
                rec_model = os.path.join(onnx_root, "ch_PP-OCRv4_rec_infer.onnx")
                cls_model = os.path.join(onnx_root, "ch_ppocr_mobile_v2.0_cls_infer.onnx")
                
                # 如果本地有模型文件则指定，否则使用默认加载逻辑
                load_params = {}
                if os.path.exists(det_model): load_params["det_model_path"] = det_model
                if os.path.exists(rec_model): load_params["rec_model_path"] = rec_model
                if os.path.exists(cls_model): load_params["cls_model_path"] = cls_model
                
                # 针对红外图像降低分数阈值，并显式指定使用中文 (ch)
                load_params["rec_score_thresh"] = 0.3  # 默认通常是 0.5，红外图建议降低
                
                self.rapid_ocr = RapidOCR(**load_params)
                self.actual_backend = OCRBackend.RAPID
                print(f"[OCR] RapidOCR 初始化成功 (ONNX 模式) | 阈值: 0.3")
                
                # --- 引擎预热 (Warm-up) ---
                # 第一次识别通常需要 3-5 秒，我们在这里提前执行一次空识别，
                # 这样正式第一张图片的识别就能在 1 秒内完成。
                try:
                    dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
                    self.rapid_ocr(dummy_img)
                    print("[OCR] 引擎预热完成！")
                except:
                    pass
                return
            except Exception as e:
                print(f"[OCR] RapidOCR 初始化失败: {repr(e)}")

        self.actual_backend = OCRBackend.NONE
        print("[OCR] 后端初始化流程结束")

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def recognize_from_image(self, img: np.ndarray) -> ImageParamRecognitionResult:
        result = ImageParamRecognitionResult()

        if img is None or img.size == 0:
            result.success = False
            result.message = "输入图像为空"
            return result

        H, W = img.shape[:2]

        roi_images, roi_boxes = self.extract_param_regions(img)
        result.used_rois = roi_boxes

        all_text_items: List[OCRTextItem] = []
        region_ocr_texts = {} # 用于存储各区域提取的纯文本

        for roi_name, roi_img in roi_images.items():
            processed_img = self.preprocess_for_ocr(roi_img) if self.enable_preprocess else roi_img.copy()

            if self.debug:
                result.debug_images[f"{roi_name}_raw"] = roi_img
                result.debug_images[f"{roi_name}_processed"] = processed_img

            text_items = self.ocr_image(processed_img)
            all_text_items.extend(text_items)
            
            # 记录该区域的合并文本
            region_ocr_texts[roi_name] = "\n".join([it.text for it in text_items])
            
            # --- 增加调试输出与文件日志 ---
            roi_texts = [item.text for item in text_items]
            if roi_texts:
                msg = f"[OCR DEBUG] ROI({roi_name}) 识别到: {roi_texts}"
                print(msg)
                # 记录到文件
                try:
                    with open("ocr_debug.log", "a", encoding="utf-8") as f:
                        f.write(f"{roi_name}: {roi_texts}\n")
                except:
                    pass

        # ROI 没提取到核心参数时，全图兜底
        merged_text = self.merge_ocr_texts(all_text_items)
        identified_res = self.parse_params_from_text(merged_text, region_texts=region_ocr_texts)
        identified = identified_res.get("identified_params", {})
        # 性能关键点：优化全图兜底触发条件
        # 如果已经识别到了 [f_mm, fov_deg, pan_deg, tilt_deg] 中的 2 个及以上核心参数，
        # 则不再启动耗时 4 秒的全图兜底。局部识别已经足够。
        core_keys = ["f_mm", "fov_deg", "pan_deg", "tilt_deg"]
        found_core_count = sum(1 for k in core_keys if k in identified)
        
        # 特殊处理：如果是全黑的暖机图，直接返回，不触发全图
        if img.sum() == 0:
            return result

        if found_core_count < 2:
            print(f"[OCR] ROI识别仅获取 {found_core_count} 个核心参数，启动全图辅助识别...")
            processed_full = self.preprocess_for_ocr(img) if self.enable_preprocess else img.copy()
            full_text_items = self.ocr_image(processed_full)
            full_merged_text = self.merge_ocr_texts(full_text_items)

            if full_merged_text.strip():
                merged_text = (merged_text + "\n" + full_merged_text).strip()
                all_text_items.extend(full_text_items)

        result.raw_texts = all_text_items
        result.backend = self.actual_backend.value
        result.merged_text = merged_text

        parsed_params = self.parse_params_from_text(merged_text, img_shape=(H, W), region_texts=region_ocr_texts)
        result.params = parsed_params

        valid_param_keys = [
            "laser_distance",
            "f_mm",
            "pan_deg",
            "tilt_deg",
            "fov_deg",
            "zoom_ratio",
            "zoom_current",
            "zoom_max",
            "timestamp"
        ]

        identified_keys = [k for k in valid_param_keys if parsed_params.get(k) is not None]
        result.identified_keys = identified_keys
        result.success = len(identified_keys) > 0

        if not result.success:
            print(f"[OCR识别失败] 原始识别文本内容:\n{merged_text}")
            result.message = "未识别到有效参数"
        else:
            result.message = f"识别成功，共提取 {len(identified_keys)} 项参数"

        return result

    # ------------------------------------------------------------------
    # ROI 提取
    # ------------------------------------------------------------------
    def extract_param_regions(self, img: np.ndarray):
        H, W = img.shape[:2]

        roi_boxes = {
            "top_left": (
                int(W * 0.00),
                int(H * 0.00),
                int(W * 0.38),
                int(H * 0.18)
            ),
            "top_right": (
                int(W * 0.40),
                int(H * 0.00),
                int(W * 1.00),
                int(H * 0.45)
            ),
            "center_bottom": (
                int(W * 0.20),
                int(H * 0.60),
                int(W * 0.80),
                int(H * 1.00)
            )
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

    # ------------------------------------------------------------------
    # OCR 预处理
    # ------------------------------------------------------------------
    def preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        针对热像仪 OSD 文字优化的预处理 (温和版)
        """
        if img is None or img.size == 0:
            return img

        # 1. 适度放大 (从 1.5 提升到 2.0)
        scale = 2.0
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # 2. 轻微对比度增强 (CLAHE) - 降低 clipLimit 减少噪点
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # 3. 简单的中值滤波，消除二值化可能造成的毛刺
        denoised = cv2.medianBlur(enhanced, 3)

        # 转回 BGR
        processed = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
        return processed

    # ------------------------------------------------------------------
    # OCR 执行
    # ------------------------------------------------------------------
    def ocr_image(self, img: np.ndarray) -> List[OCRTextItem]:
        if img is None or img.size == 0:
            return []

        if self.actual_backend == OCRBackend.RAPID:
            return self._ocr_with_rapid(img)

        if self.actual_backend == OCRBackend.PADDLE:
            return self._ocr_with_paddle(img)

        if self.actual_backend == OCRBackend.TESSERACT:
            return self._ocr_with_tesseract(img)

        return []

    def _ocr_with_rapid(self, img: np.ndarray) -> List[OCRTextItem]:
        items: List[OCRTextItem] = []
        try:
            # RapidOCR 返回 (result, elapse)
            # result 结构为 [[bbox, text, score], ...]
            results, _ = self.rapid_ocr(img)
            
            if results is not None:
                for res in results:
                    bbox, text, score = res
                    items.append(OCRTextItem(
                        text=str(text).strip(),
                        score=float(score),
                        bbox=bbox
                    ))
        except Exception as e:
            print(f"[OCR] RapidOCR 识别失败: {e}")
        return items

    def _ocr_with_paddle(self, img: np.ndarray) -> List[OCRTextItem]:
        """
        兼容 PaddleOCR 3.x / PaddleX OCRResult 返回结构
        """
        items: List[OCRTextItem] = []

        try:
            results = self.paddle_ocr.predict(img)

            if results is None:
                return items

            for res in results:
                data = None

                if hasattr(res, "json"):
                    try:
                        data = res.json
                        if callable(data):
                            data = data()
                    except Exception:
                        data = None

                if isinstance(data, dict):
                    if "res" in data and isinstance(data["res"], dict):
                        data = data["res"]

                    rec_texts = data.get("rec_texts", [])
                    rec_scores = data.get("rec_scores", [])
                    dt_polys = data.get("dt_polys", [])

                    for i, text in enumerate(rec_texts):
                        if not text:
                            continue
                        score = float(rec_scores[i]) if i < len(rec_scores) else 0.0
                        bbox = dt_polys[i] if i < len(dt_polys) else None
                        items.append(OCRTextItem(
                            text=str(text).strip(),
                            score=score,
                            bbox=bbox
                        ))
                    continue

                rec_texts = getattr(res, "rec_texts", None)
                rec_scores = getattr(res, "rec_scores", None)
                dt_polys = getattr(res, "dt_polys", None)

                if rec_texts is not None:
                    for i, text in enumerate(rec_texts):
                        if not text:
                            continue
                        score = float(rec_scores[i]) if rec_scores is not None and i < len(rec_scores) else 0.0
                        bbox = dt_polys[i] if dt_polys is not None and i < len(dt_polys) else None
                        items.append(OCRTextItem(
                            text=str(text).strip(),
                            score=score,
                            bbox=bbox
                        ))

        except Exception as e:
            print(f"[OCR] PaddleOCR识别失败: {e}")

        return items

    def _ocr_with_tesseract(self, img: np.ndarray) -> List[OCRTextItem]:
        items: List[OCRTextItem] = []

        try:
            import pytesseract

            if len(img.shape) == 3:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                gray = img

            text = pytesseract.image_to_string(gray, config="--oem 3 --psm 6", lang="chi_sim+eng")
            text = text.strip()

            if text:
                for line in text.splitlines():
                    line = line.strip()
                    if line:
                        items.append(OCRTextItem(text=line, score=0.6, bbox=None))

        except Exception as e:
            print(f"[OCR] Tesseract识别失败: {e}")

        return items

    # ------------------------------------------------------------------
    # 文本合并与解析
    # ------------------------------------------------------------------
    def merge_ocr_texts(self, text_items: List[OCRTextItem]) -> str:
        if not text_items:
            return ""

        texts = []
        for item in text_items:
            text = item.text.strip()
            if text and len(text) > 2:
                texts.append(text)

        merged = "\n".join(texts)

        merged = re.sub(r"(^|\n)[视场角]*度([:：]\s*[0-9]+(?:\.[0-9]+)?\s*°?)", r"\1视场角度\2", merged)
        merged = re.sub(r"(^|\n)[焦距]*[位置]*([:：]\s*[0-9]+(?:\.[0-9]+)?\s*mm)", r"\1焦距位置\2", merged)
        merged = re.sub(r"(^|\n)[放大]*[倍数]*[:：]\s*([0-9]+(?:\.[0-9]+)?\s*/\s*[0-9]+(?:\.[0-9]+)?\s*x\s*[0-9]+(?:\.[0-9]+)?)", r"\1放大倍数：\2", merged)
        merged = re.sub(r"(^|\n)([0-9]+(?:\.[0-9]+)?\s*(?:km|m))(?=\s|$)", r"\1激光测距：\2", merged)
        merged = re.sub(r"(^|\n)([+-]?[0-9]+(?:\.[0-9]+)?\s*°?\s*[\/|／]\s*[+-]?[0-9]+(?:\.[0-9]+)?\s*°?)", r"\1云台：\2", merged)

        return merged

    def parse_params_from_text(self, text: str, img_shape: Optional[Tuple[int, int]] = None, region_texts: Dict[str, str] = None) -> Dict[str, Any]:
        normalized_text = self.normalize_text(text)

        params = {
            "laser_distance": None,
            "f_mm": None,
            "pan_deg": None,
            "tilt_deg": None,
            "fov_deg": None,
            "zoom_ratio": None,
            "zoom_current": None,
            "zoom_max": None,
            "timestamp": None,
            "params_identified": False,
            "identified_params": {},
            "ocr_raw_text": text,
            "ocr_normalized_text": normalized_text
        }

        timestamp = self.extract_timestamp(normalized_text)
        if timestamp is not None:
            params["timestamp"] = timestamp
            params["identified_params"]["timestamp"] = timestamp

        focal_mm = self.extract_focal_length(normalized_text)
        if focal_mm is not None:
            params["f_mm"] = focal_mm
            params["identified_params"]["f_mm"] = focal_mm

        pan_deg = self.extract_pan_deg(normalized_text)
        if pan_deg is not None:
            params["pan_deg"] = pan_deg
            params["identified_params"]["pan_deg"] = pan_deg

        tilt_deg = self.extract_tilt_deg(normalized_text)
        if tilt_deg is not None:
            params["tilt_deg"] = tilt_deg
            params["identified_params"]["tilt_deg"] = tilt_deg

        zoom_ratio, zoom_current, zoom_max = self.extract_zoom_info(normalized_text)
        if zoom_ratio is not None:
            params["zoom_ratio"] = zoom_ratio
            params["identified_params"]["zoom_ratio"] = zoom_ratio
        if zoom_current is not None:
            params["zoom_current"] = zoom_current
            params["identified_params"]["zoom_current"] = zoom_current
        if zoom_max is not None:
            params["zoom_max"] = zoom_max
            params["identified_params"]["zoom_max"] = zoom_max

        fov_deg = self.extract_fov_deg(normalized_text)
        if fov_deg is not None:
            params["fov_deg"] = fov_deg
            params["identified_params"]["fov_deg"] = fov_deg

        # 核心改进：优先从底部 ROI 提取，若失败则尝试全图搜索（但要求更严格）
        laser_distance = None
        if region_texts and "center_bottom" in region_texts:
            laser_distance = self.extract_laser_distance(self.normalize_text(region_texts["center_bottom"]))
        
        if laser_distance is None:
            # 尝试从全图中寻找带单位的距离，作为兜底
            laser_distance = self.extract_laser_distance(normalized_text, strict_unit=True)
        if laser_distance is not None:
            params["laser_distance"] = laser_distance
            params["identified_params"]["laser_distance"] = laser_distance
        
        params["params_identified"] = len(params["identified_params"]) > 0

        if img_shape is not None:
            H, W = img_shape
            params["W_img"] = W
            params["H_img"] = H

        return params

    def normalize_text(self, text: str) -> str:
        if not text:
            return ""

        s = text

        replacements = {
            "：": ":",
            "？": ":",
            "，": ",",
            "。": ".",
            "（": "(",
            "）": ")",
            "米": "m",
            "毫米": "mm",
            "倍": "x",
            "×": "x",
            "X": "x",
            "*": "x",
            "焦矩": "焦距",
            "俯角": "俯仰角",
            "水平角度": "视场角度",
            "视角高度": "视场角度",
            "视角角度": "视场角度",
            "视扬角": "视场角",
            "视角广度": "视场角度",
            "视角范围": "视场角度",
            "焦距位置": "焦距",
            "放大倍数": "放大倍数",
            "云台": "云台",
            "；": ":",
            ";": ":",
            "|": "/",
            "l": "/",
            "I": "/"
        }

        for old, new in replacements.items():
            s = s.replace(old, new)

        # 针对 OCR 常见误识别符号进行二次清理
        import re
        s = re.sub(r'云台[^\w\s\d\.\-\/]+', '云台:', s)
        s = re.sub(r'(?<=[一-龥])\s+(?=[\u4e00-\u9fa5A-Za-z0-9])', '', s)
        s = re.sub(r'(?<=[A-Za-z0-9])\s+(?=[\u4e00-\u9fa5])', '', s)
        s = re.sub(r'(?<=\d)\s+\.(?=\d)', '.', s)
        s = re.sub(r'(?<=\d)\.\s+(?=\d)', '.', s)
        # 处理多余的点（OCR 误识别 0 为 . 的情况，如 8.0.960 -> 80.960）
        s = re.sub(r'(\d)\.(\d)\.', r'\1\2.', s)
        # 清理“云台”后的干扰单数字（常见 OCR 伪影）
        s = re.sub(r'云台[:：\s\?？]*\d(?:\s*\n|\s*：|\s*:)', '云台:', s)
        s = re.sub(r'(?<=\d)\s+°', '°', s)
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r"\n+", "\n", s)
        return s.strip()

    # ------------------------------------------------------------------
    # 参数提取
    # ------------------------------------------------------------------
    def extract_timestamp(self, text: str) -> Optional[str]:
        if not text:
            return None

        # 预处理函数：解决 OCR 常见的 O/0, l/1 混淆
        def clean_numeric(s):
            if not s: return "00"
            # 处理 OCR 易错字符：O/0, I/L/1, Z/2, S/5
            c = s.upper().replace('O', '0').replace('I', '1').replace('L', '1').replace('Z', '2').replace('S', '5').strip()
            return "".join(filter(str.isdigit, c)) or "0"

        patterns = [
            # 模式1: 标准带分隔符 (增强：年份允许 z/Z/2，分隔符前后允许空格)
            r"([2zZ0][\dOo]{3})[-\./_—一 ]\s*([\dOo]{1,2})[-\./_—一 ]\s*([\dOo]{1,2})\s*([0-2][\dOo])\s*[:\.．/ ]\s*([\dOo]{1,2})\s*[:\.．/ ]\s*([\dOo]{1,2})",
            # 模式2: 只带分秒 (增强)
            r"([2zZ0][\dOo]{3})[-\./_—一 ]\s*([\dOo]{1,2})[-\./_—一 ]\s*([\dOo]{1,2})\s*([0-2][\dOo])\s*[:\.．/ ]\s*([\dOo]{1,2})",
            # 模式3: 完全紧凑型 YYYYMMDDHHMMSS
            r"([2zZ0]\d{3})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])([01]\d|2[0-3])([0-5]\d)([0-5]\d)",
            # 模式4: 时分秒 (独立存在时)
            r"([0-2][\dOo])\s*[:\.．/]\s*([\dOo]{1,2})\s*[:\.．/]\s*([\dOo]{1,2})"
        ]

        for pattern in patterns:
            m = re.search(pattern, text)
            if m:
                groups = m.groups()
                if len(groups) >= 5:
                    try:
                        year = clean_numeric(groups[0])
                        month = clean_numeric(groups[1])
                        day = clean_numeric(groups[2])
                        hour = clean_numeric(groups[3])
                        minute = clean_numeric(groups[4])
                        second = clean_numeric(groups[5]) if len(groups) > 5 else "00"
                        return f"{year}-{int(month):02d}-{int(day):02d} {int(hour):02d}:{int(minute):02d}:{int(second):02d}"
                    except:
                        continue
                
                if len(groups) == 3:
                    try:
                        h = clean_numeric(groups[0])
                        m_m = clean_numeric(groups[1])
                        s = clean_numeric(groups[2])
                        return f"{int(h):02d}:{int(m_m):02d}:{int(s):02d}"
                    except:
                        continue

        # 兜底：宽松模式 (允许任何非数字字符作为分隔符，年份允许 z/Z)
        fallback = re.search(r"([2zZ][\dOo][2-3][\dOo])[^\d]{1,5}([\dOo]{1,2})[^\d]{1,5}([\dOo]{1,2})[^\d]{1,10}([0-2][\dOo])[^\d]{1,5}([\dOo]{1,2})[^\d]{1,5}([\dOo]{1,2})", text)
        if fallback:
            try:
                groups = [clean_numeric(g) for g in fallback.groups()]
                return f"{groups[0]}-{int(groups[1]):02d}-{int(groups[2]):02d} {int(groups[3]):02d}:{int(groups[4]):02d}:{int(groups[5]):02d}"
            except: pass

        return None

    def extract_laser_distance(self, text: str, strict_unit: bool = False) -> Optional[float]:
        # 1. 预处理
        clean_text = text.replace("O", "0").replace("o", "0")
        clean_text = clean_text.replace("l", "1").replace("I", "1")
        
        # 针对 100? 的情况
        clean_text = re.sub(r'([0-9])\?+\b', r'\1', clean_text)
        
        patterns = [
            # 模式 A: 关键字 + 数字+单位
            r"(?:激光测距|测距|距离)[:：\s]*([0-9]{1,5}(?:[\.·,][0-9]+)?)\s*[^0-9m]*\s*(?:km|m|米|rn|nn|n|M)\b",
            # 模式 B: 纯数字 + 单位
            r"([0-9]{1,5}(?:\s*[0-9]{1,5})?(?:[\.·,][0-9]+)?)\s*[^0-9m]*\s*(?:km|m|米|rn|nn|n|M)\b",
        ]

        matches = []
        for i, pattern in enumerate(patterns):
            if strict_unit and i == 1:
                continue
            # 使用 finditer 找到所有可能的匹配
            for m in re.finditer(pattern, clean_text, flags=re.IGNORECASE):
                try:
                    # 排除带负号的数字（大概率是俯仰角）
                    pre_text = clean_text[max(0, m.start()-1):m.start()]
                    if pre_text == "-":
                        continue
                        
                    val_str = m.group(1).replace(" ", "").replace(",", ".").replace("·", ".")
                    value = float(val_str)
                    if 0.1 <= value <= 20000.0:
                        if "km" in m.group(0).lower():
                            value *= 1000.0
                        matches.append(value)
                except Exception:
                    continue
        
        if not matches:
            return None
            
        # 优先级逻辑：
        # 1. 如果有多个匹配，优先选择 > 100m 的（船舶测距通常较远）
        # 2. 如果都有，取最大值（防止被 12.5m 这种近距离干扰项误导）
        large_matches = [v for v in matches if v > 100]
        if large_matches:
            return max(large_matches)
        return max(matches)

    def extract_focal_length(self, text: str) -> Optional[float]:
        patterns = [
            r"(?:焦距|focal)[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*mm",
            r"f\s*[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*mm",
            r"([0-9]{2,4})\s*mm"
        ]
        
        # 避免识别到 100% 这种
        if "%" in text:
            text = text.replace("%", " ")

        candidates = []
        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            for value_str in matches:
                try:
                    value = float(value_str)
                    if 1.0 <= value <= 2000.0:
                        candidates.append(value)
                except Exception:
                    continue
        
        if candidates:
            # 优先返回最大的（通常长焦倍率大）
            return sorted(candidates, reverse=True)[0]
        return None

    def extract_pan_deg(self, text: str) -> Optional[float]:
        patterns = [
            # 模式 1: 优先匹配复合结构 (Pan / Tilt)，防止被关键词后的单个干扰数字拦截
            r"([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?\s*[\/|／|\||l|I|7]\s*[+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?\s*(?:°|o|0)?",
            # 模式 2: 关键字 + 数值
            r"(?:云台|水平角|pan|方位)[:：\s\?？]*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?",
            # 模式 3: 宽松模式
            r"(?:云台|水平角|pan|方位).*?([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?"
        ]
        for pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                try:
                    # 处理数值字符串中的干扰
                    val_str = m.group(1).replace(" ", "").replace(",", ".").replace("．", ".").replace("—", "-").replace("~", "-")
                    value = float(val_str)
                    if -360.0 <= value <= 360.0:
                        return value
                except Exception:
                    continue
        return None

    def extract_tilt_deg(self, text: str) -> Optional[float]:
        if not text:
            return None

        negative_keywords = [
            "焦距", "FOV", "W", "H", "放大", "Zoom", "倍", "秒", "野",
            "幅", "度", "米", "层", "x"
        ]

        patterns = [
            # 模式 1: 优先复合结构 (/ 或 7 后的第二个数值)
            r"(?:云台|水平角|pan|方位)[:：\s\?？]*[+-]?\s*[0-9.]+\s*(?:°|o|0)?\s*[\/|／|\||l|I|7]\s*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)",
            # 模式 2: 关键字 + 数值
            r"(?:俯仰|俯角|tilt|pitch|垂直)[:：\s;]*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?",
            # 模式 3: 水平后的俯仰
            r"(?:水平|pan)[\s\S]*?[+-]?[0-9.]+[\s\S]*?(?:俯仰|俯角|tilt|pitch)[:：\s\?？]*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)"
        ]

        for p in patterns:
            m = re.search(p, text, flags=re.IGNORECASE)
            if m:
                try:
                    val_str = m.group(1).replace('°', '').strip()
                    val = float(val_str)
                    if -90.0 <= val <= 90.0:
                        return val
                except Exception:
                    continue

        # 尝试从复合行中提取
        line_m = re.search(r"(?:云台|水平角|pan|方位).*?([0-9. \+\-\/°o0°]+)", text, flags=re.IGNORECASE)
        if line_m:
            numbers_part = line_m.group(1)
            num_strs = re.findall(r"[+-]?[0-9]+\.[0-9]{1,4}", numbers_part)
            if not num_strs:
                num_strs = re.findall(r"[+-]?[0-9]+", numbers_part)

            if len(num_strs) >= 2:
                valid_candidates = []
                for s in num_strs:
                    pos = numbers_part.find(s)
                    prefix = numbers_part[max(0, pos - 8):pos].upper()
                    if not any(nk.upper() in prefix for nk in negative_keywords):
                        valid_candidates.append(float(s))

                if valid_candidates:
                    last_val = valid_candidates[-1]
                    # 排除 10.00x 这种误匹配
                    if abs(last_val - 10.0) < 0.001 and len(valid_candidates) > 1:
                        return valid_candidates[-2]
                    return last_val

        # 尝试寻找 / 后的数字
        generic_p = r"[\/|7]\s*([+-]?[0-9]+(?:\.[0-9]+)?)"
        for m in re.finditer(generic_p, text):
            try:
                val_str = m.group(1)
                val = float(val_str)
                start_pos = m.start()
                context = text[max(0, start_pos - 10):start_pos].upper()
                if not any(nk.upper() in context for nk in negative_keywords):
                    if -90.0 <= val <= 90.0 and val != 10.0:
                        return val
            except Exception:
                continue

        return None

    def extract_fov_deg(self, text: str) -> Optional[float]:
        patterns = [
            r"(?:视场角度|视场[角]?|视角[度]?|视场角度|视角角度|视角|视场角|视场范围|[fF][oO][vV])[:：\s;]*([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?",
            r"(?:视|角|视场|野|幅|宽|度|范|围|角度)[^\n0-9\?\ufffd]*?[:：\s;]+([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?",
            r"(?:视|角|视场|野|幅|宽|度|范|围|角度)[^\n0-9\?\ufffd]*?([0-9]+\.[0-9]{1,3})\s*(?:°|o|0)?"
        ]
        for pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                try:
                    value = float(m.group(1))
                    if 0.1 <= value <= 180.0:
                        return value
                except Exception:
                    continue
        return None

    def extract_zoom_info(self, text: str):
        zoom_ratio = None
        zoom_current = None
        zoom_max = None

        # 模式1: × 7.73/10.00 x 1.0 或 7.73/10.00x1.0 或 7.73/10.00
        zoom_pattern = r"([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)(?:\s*[x×]\s*([0-9]+(?:\.[0-9]+)?))?"
        
        m = re.search(r"(?:放大|倍数|倍|zoom)[:：\s]*" + zoom_pattern, text, flags=re.IGNORECASE)
        if not m:
            m = re.search(zoom_pattern, text)
            
        if m:
            try:
                zoom_current = float(m.group(1))
                zoom_max = float(m.group(2))
                if m.group(3):
                    zoom_ratio = float(m.group(3))
                else:
                    zoom_ratio = 1.0
                return zoom_ratio, zoom_current, zoom_max
            except Exception:
                pass

        patterns = [
            r"(?:放大|倍数|倍|zoom)[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*x",
            r"\b([0-9]+(?:\.[0-9]+)?)\s*x\b",
            r"x\s*([0-9]+(?:\.[0-9]+)?)"
        ]

        candidates = []
        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            for value_str in matches:
                try:
                    value = float(value_str)
                    if 0.1 <= value <= 200.0:
                        candidates.append(value)
                except Exception:
                    continue

        if candidates:
            zoom_ratio = candidates[0]
            zoom_current = zoom_ratio

        return zoom_ratio, zoom_current, zoom_max


def recognize_image_params(
    img: np.ndarray,
    backend: str = "auto",
    use_fixed_roi: bool = True,
    enable_preprocess: bool = True,
    debug: bool = False
) -> ImageParamRecognitionResult:
    recognizer = ImageParamRecognizer(
        backend=backend,
        use_fixed_roi=use_fixed_roi,
        enable_preprocess=enable_preprocess,
        debug=debug
    )
    return recognizer.recognize_from_image(img)


def process_video_generator(
    video_path: str,
    seconds_interval: float = 20.0,
    backend: str = "auto",
    use_fixed_roi: bool = True,
    enable_preprocess: bool = True
):
    """
    分时间处理视频中的帧
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    recognizer = ImageParamRecognizer(
        backend=backend,
        use_fixed_roi=use_fixed_roi,
        enable_preprocess=enable_preprocess,
        debug=False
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
