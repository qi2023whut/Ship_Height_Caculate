# Core/ocr/paths.py
"""
OCR 资源路径解析

打包（PyInstaller）与源码两种形态下的模型目录都从这里统一解析，
其它模块不要自己拼路径。
"""
from __future__ import annotations

import os
import sys
from typing import Tuple

from ..utils.app_paths import get_resource_root, resolve_resource_path


def get_project_root() -> str:
    """
    项目资源根目录：
    - PyInstaller 打包后：sys._MEIPASS（临时解包目录）
    - 源码运行：Ship_Project 根目录
    """
    if hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return get_resource_root()


def resource_path(*parts: str) -> str:
    """基于资源根目录拼接绝对路径"""
    return resolve_resource_path(*parts)


def get_ocr_model_dirs() -> Tuple[str, str, str]:
    """
    OCR 模型目录约定：

        assets/
          ocr_models/
            onnx/                       # RapidOCR 使用的 ONNX 权重（det / rec / cls）

    PaddleOCR / Tesseract 的备用目录已随那两条分支一起删除。

    :return: (模型根目录, det 模型目录, rec 模型目录)
    """
    model_root = resource_path("assets", "ocr_models")
    onnx_root = os.path.join(model_root, "onnx")
    return model_root, onnx_root, onnx_root


def get_rapid_onnx_models() -> Tuple[str, str, str]:
    """
    RapidOCR 使用的三个 ONNX 模型路径（PP-OCRv4 det / rec + 方向分类）。

    注意：返回的是**期望路径**，文件是否存在由调用方判断；
    文件不存在时 RapidOCR 会退回它自带的内置模型。
    """
    onnx_root = os.path.join(get_ocr_model_dirs()[0], "onnx")
    return (
        os.path.join(onnx_root, "ch_PP-OCRv4_det_infer.onnx"),
        os.path.join(onnx_root, "ch_PP-OCRv4_rec_infer.onnx"),
        os.path.join(onnx_root, "ch_ppocr_mobile_v2.0_cls_infer.onnx"),
    )
