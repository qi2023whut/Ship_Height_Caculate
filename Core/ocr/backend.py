# Core/ocr/backend.py
"""
OCR 推理后端封装

对外只暴露一个 ``OCREngine``：内部只有 **RapidOCR(ONNX)** 一条可用路径，
并负责预热、错误降级与日志。上层（ImageParamRecognizer）不需要关心具体引擎。

PaddleOCR / Tesseract 两条备用路径已按"难实现就删代码"的要求删除：
交付环境里既没装 paddleocr，也没装 tesseract + chi_sim 语言包，
这两条分支永远走不到，属于不可达死代码。

并发安全说明（多线程 ROI 识别的基础）
------------------------------------
**RapidOCR(ONNX)** 实例本身可以安全地被多个线程并发调用：
``__call__`` 不传 ``**kwargs`` 时不修改任何实例配置；
``text_det`` / ``text_rec`` / ``text_cls`` 的 ``postprocess_op`` 在推理中都是只读的；
ONNX Runtime 官方保证同一 Session 的并发 ``run`` 线程安全。
唯一被写入的 ``TextDetector.preprocess_op``，其参数来自配置且与输入尺寸无关，
取值恒定，并发写入不会改变任何一路的检测行为。
"""
from __future__ import annotations

import os
import sys
import traceback
from typing import List, Optional, Tuple

import numpy as np

from ..utils.app_paths import get_logs_dir
from .paths import get_ocr_model_dirs, get_rapid_onnx_models
from .types import OCRBackend, OCRTextItem

#: 红外/热像 OSD 的识别分数阈值（RapidOCR 默认 0.5，对热像文字偏严）
#:
#: 注意：RapidOCR 的置信度阈值是 **全局** 参数 ``text_score``。
#: 以前这里传的是 ``rec_score_thresh`` —— 它会被塞进 Rec 子配置里，
#: 但 TextRecognizer 从不读它，**阈值根本没被改过**（一直是默认的 0.5），
#: 打印出来的"识别阈值 0.3"是假的。
RAPID_SCORE_THRESH = 0.3

#: ONNX Runtime 的算子内并行线程数。
#:
#: 三个 ROI 是**并行**识别的，而每个 ORT session 默认会吃掉全部核心
#: （``intra_op_num_threads`` 默认 = 0 = 全部物理核）。
#: 3 个 ROI × 12 核 = 36 个线程抢 12 个核，实测单帧 OCR 从 1.2 s 变成 4.5 s。
#: 限制每个 session 的线程数，让"ROI 级并行"真正拿到核。
OCR_INTRA_THREADS = 4

#: ORT 图级并行线程数：1（并发由 ROI 线程池负责，图级并行只会加剧抢占）
OCR_INTER_THREADS = 1

#: 文本检测（DBNet）的输入尺寸策略。
#:
#: RapidOCR 默认是 ``limit_type='min' / limit_side_len=736``，
#: 意思是"把图像**短边**放大到至少 736 像素"再送进检测网络。
#: 本项目的 OSD 区域又宽又扁（例如 1152×486 的右上角区域），
#: 于是被**放大**成 736×1742 = 128 万像素 —— 比原图还大，
#: 检测耗时随之暴涨（实测三个 ROI 合计 3.3 s）。
#:
#: 改成 ``limit_type='max'`` 后变成"长边不超过 960"，同一批 ROI 只剩 39 万像素，
#: 检测耗时降到约 1/2.3，而**识别出的文字完全一致**（实测逐条比对）。
#: OSD 文字在画面里本来就很大，缩到 960 仍能稳定检出。
OCR_DET_LIMIT_TYPE = 'max'
OCR_DET_LIMIT_SIDE_LEN = 960


def _is_frozen() -> bool:
    """是否运行在 PyInstaller 打包出的 exe 中"""
    return hasattr(sys, "_MEIPASS")


def _write_init_error_log(exc: Exception, model_root: Optional[str],
                          det_model_dir: Optional[str], rec_model_dir: Optional[str]) -> None:
    """把 OCR 初始化异常写进用户日志目录，方便现场排查"""
    try:
        log_dir = get_logs_dir()
        os.makedirs(log_dir, exist_ok=True)
        path = os.path.join(log_dir, "ocr_init_error.log")
        with open(path, "w", encoding="utf-8") as f:
            f.write("=== OCR INIT ERROR LOG ===\n")
            f.write(f"cwd: {os.getcwd()}\n")
            f.write(f"sys.executable: {sys.executable}\n")
            f.write(f"is_frozen: {_is_frozen()}\n")
            f.write(f"model_root: {model_root}\n")
            f.write(f"det_model_dir: {det_model_dir}\n")
            f.write(f"rec_model_dir: {rec_model_dir}\n\n")
            f.write(f"repr(e): {repr(exc)}\n\n")
            f.write(traceback.format_exc())
        print(f"[OCR] 完整异常已写入: {path}")
    except Exception as log_e:  # pragma: no cover - 日志失败不能影响主流程
        print(f"[OCR] 写错误日志失败: {repr(log_e)}")


class OCREngine:
    """
    OCR 引擎封装

    :param backend: 期望的后端（auto/rapid/none）
    :param model_root: OCR 模型根目录（None 自动解析）
    :param debug: 是否打印调试信息
    """

    def __init__(self, backend: str = "auto", model_root: Optional[str] = None,
                 debug: bool = False):
        self.requested_backend = OCRBackend(backend) if backend in {
            e.value for e in OCRBackend} else OCRBackend.AUTO
        self.debug = debug

        self.rapid_ocr = None
        self.actual_backend = OCRBackend.NONE

        self.model_root = model_root
        self.det_model_dir: Optional[str] = None
        self.rec_model_dir: Optional[str] = None

        self._init_backend()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def _init_backend(self) -> None:
        """初始化后端（本项目只有 RapidOCR(ONNX) 一条路径）"""
        if self.requested_backend in (OCRBackend.AUTO, OCRBackend.RAPID):
            if self._init_rapid():
                return

        self.actual_backend = OCRBackend.NONE
        print("[OCR] 没有可用的 OCR 引擎，参数将只能来自手动输入")

    def _init_rapid(self) -> bool:
        """RapidOCR（ONNX Runtime）—— 项目默认，完全离线"""
        try:
            lib_path = os.path.join(os.path.dirname(sys.executable), "Lib", "site-packages")
            if lib_path not in sys.path:
                sys.path.append(lib_path)

            from rapidocr_onnxruntime import RapidOCR

            if not self.model_root:
                self.model_root, self.det_model_dir, self.rec_model_dir = get_ocr_model_dirs()
            else:
                onnx_root = os.path.join(self.model_root, "onnx")
                self.det_model_dir = onnx_root
                self.rec_model_dir = onnx_root

            det_model, rec_model, cls_model = get_rapid_onnx_models()
            load_params = {}
            if os.path.exists(det_model):
                load_params["det_model_path"] = det_model
            if os.path.exists(rec_model):
                load_params["rec_model_path"] = rec_model
            if os.path.exists(cls_model):
                load_params["cls_model_path"] = cls_model
            # 热像 OSD 文字对比度低，阈值放宽到 0.3
            # （RapidOCR 的置信度阈值是**全局**参数 text_score；
            #   传 rec_score_thresh 会落进 Rec 子配置且从不被读取 —— 那是无效参数）
            load_params["text_score"] = RAPID_SCORE_THRESH
            # 文本检测的输入尺寸策略：长边封顶 960（不要把扁 ROI 放大）
            load_params["det_limit_type"] = OCR_DET_LIMIT_TYPE
            load_params["det_limit_side_len"] = OCR_DET_LIMIT_SIDE_LEN
            # 限制每个 ORT session 的线程数，避免三个并行 ROI 互相抢核
            load_params["intra_op_num_threads"] = OCR_INTRA_THREADS
            load_params["inter_op_num_threads"] = OCR_INTER_THREADS

            self.rapid_ocr = RapidOCR(**load_params)
            self.actual_backend = OCRBackend.RAPID
            source = "项目内 ONNX" if load_params else "RapidOCR 内置权重"
            print(f"[OCR] RapidOCR(ONNX) 初始化成功（{source}），识别阈值 {RAPID_SCORE_THRESH}")
            self.warmup()
            return True
        except Exception as e:
            print(f"[OCR] RapidOCR 初始化失败: {repr(e)}")
            _write_init_error_log(e, self.model_root, self.det_model_dir, self.rec_model_dir)
            return False

    def warmup(self) -> None:
        """
        引擎预热：先跑一次"带文字"的图，把首次推理的 3~5 秒开销提前消化掉，
        保证正式识别第一张图时能 1 秒内返回。

        为什么必须画字而不是用空图：
        空图（纯黑）跑完整流水线时，**文本检测**找不到任何框，
        于是**文字识别模型（rec）根本没被调用** —— 而 rec 的首次推理
        才是真正的大头（实测首次 ~1.7 s，后续每次只要 ~0.25 s）。
        用空图预热等于没预热 rec，正式识别第一帧时照样卡 1.7 s。
        """
        if self.actual_backend != OCRBackend.RAPID:
            return
        try:
            import cv2
            dummy = np.full((200, 640, 3), 255, dtype=np.uint8)
            cv2.putText(dummy, "WARMUP 12345", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 2)
            self.rapid_ocr(dummy)
            print("[OCR] 引擎预热完成")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 识别
    # ------------------------------------------------------------------
    def recognize(self, img: np.ndarray) -> List[OCRTextItem]:
        """对单张图做 OCR，返回文本条目列表"""
        if img is None or img.size == 0:
            return []
        if self.actual_backend == OCRBackend.RAPID:
            return self._recognize_rapid(img)
        return []

    def recognize_detect_first(self, img: np.ndarray) -> Tuple[int, List[OCRTextItem]]:
        """
        **先检测后按需识别**：只跑一次文本检测，检测框为空时直接返回，
        根本不再跑文字识别（识别比检测还贵，整图兜底时省下的是大头）。

        与直接调用 ``recognize()`` 的结果**完全一致**（同一条流水线，
        只是把「检测」和「识别」两段拆开执行，检测结果被复用而不是重算）。

        :return: (检测框数量, 文本条目列表)
        """
        if img is None or img.size == 0:
            return 0, []
        if self.actual_backend != OCRBackend.RAPID:
            items = self.recognize(img)
            return len(items), items

        try:
            ocr = self.rapid_ocr
            raw_h, raw_w = img.shape[:2]

            # —— 与 RapidOCR.__call__ 完全相同的预处理/检测流程 ——
            img2, ratio_h, ratio_w = ocr.preprocess(img)
            op_record = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
            img2, op_record = ocr.maybe_add_letterbox(img2, op_record)
            dt_boxes, _ = ocr.auto_text_det(img2)
            if not dt_boxes:
                # 一个文本框都没有 → 没必要再跑识别
                return 0, []

            # —— 只有检测到文本才继续做方向分类 + 文字识别 ——
            crops = ocr.get_crop_img_list(img2, dt_boxes)
            crops, _cls_res, _ = ocr.text_cls(crops)
            rec_res, _ = ocr.text_rec(crops)
            dt_boxes = ocr._get_origin_points(dt_boxes, op_record, raw_h, raw_w)

            items: List[OCRTextItem] = []
            for box, res in zip(dt_boxes, rec_res):
                text, score = res[0], res[1]
                # 与 RapidOCR 的 filter_result 保持一致：低于阈值的丢弃
                if float(score) < float(ocr.text_score):
                    continue
                items.append(OCRTextItem(
                    text=str(text).strip(),
                    score=float(score),
                    bbox=np.asarray(box).tolist(),
                ))
            return len(dt_boxes), items
        except Exception as e:
            print(f"[OCR] RapidOCR 先检测后识别失败，回退到完整识别: {e}")
            items = self._recognize_rapid(img)
            return len(items), items

    def _recognize_rapid(self, img: np.ndarray) -> List[OCRTextItem]:
        items: List[OCRTextItem] = []
        try:
            results, _ = self.rapid_ocr(img)
            for res in results or []:
                bbox, text, score = res
                items.append(OCRTextItem(text=str(text).strip(), score=float(score), bbox=bbox))
        except Exception as e:
            print(f"[OCR] RapidOCR 识别失败: {e}")
        return items
