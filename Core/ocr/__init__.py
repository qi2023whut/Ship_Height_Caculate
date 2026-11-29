# Core/ocr/__init__.py
"""
OCR 子包：图像 OSD 参数识别

模块划分：
    types.py       数据类型（OCRBackend / OCRTextItem / ImageParamRecognitionResult）
    paths.py       模型目录解析（打包 / 源码两种形态）
    backend.py     OCR 引擎封装（RapidOCR(ONNX) + 预热 + 降级）
    parser.py      OSD 文本 → 结构化参数（纯正则，无 OCR 依赖，可独立单测）
    recognizer.py  识别器主流程（ROI 切分 → 预处理 → 识别 → 解析）

典型用法：
    from Core.ocr import ImageParamRecognizer
    result = ImageParamRecognizer(backend="rapid").recognize_from_image(img)
    print(result.params)
"""
from .types import (
    PARAM_KEYS,
    ImageParamRecognitionResult,
    OCRBackend,
    OCRTextItem,
)
from .paths import (
    get_ocr_model_dirs,
    get_project_root,
    get_rapid_onnx_models,
    resource_path,
)
from .backend import OCREngine
from .parser import OSDParamParser
from .recognizer import (
    ROI_REGIONS,
    ImageParamRecognizer,
    process_video_generator,
    recognize_image_params,
)

__all__ = [
    # 类型
    'OCRBackend',
    'OCRTextItem',
    'ImageParamRecognitionResult',
    'PARAM_KEYS',
    # 路径
    'get_project_root',
    'resource_path',
    'get_ocr_model_dirs',
    'get_rapid_onnx_models',
    # 引擎与解析
    'OCREngine',
    'OSDParamParser',
    'ROI_REGIONS',
    # 识别器
    'ImageParamRecognizer',
    'recognize_image_params',
    'process_video_generator',
]
