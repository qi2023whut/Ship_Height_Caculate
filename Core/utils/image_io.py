# Core/utils/image_io.py
"""
图像读写的 Unicode 安全封装

OpenCV 的 ``cv2.imread`` / ``cv2.imwrite`` 在 Windows 上走的是**窄字符**接口，
路径会被按系统 ANSI 代码页转换。本项目的文件名、目录里大量使用中文
（例："413289060示例数据.jpg"），一旦进程的区域设置不是中文，
``cv2.imread`` 就会返回 ``None``（**不抛异常**），
表现为"打开图片没反应""图片尺寸为 0"，极难排查。

这里的封装统一改成：
- 读：``np.fromfile`` + ``cv2.imdecode``（走宽字符 API，任何路径都能读）
- 写：``cv2.imencode`` + ``tofile``（同上）
并保留对 OpenCV 特殊标志（``IMREAD_UNCHANGED`` 等）的支持。
"""
from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np


def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """
    安全读取图像（支持中文/任意 Unicode 路径）

    :param path: 图片路径
    :param flags: OpenCV 读取标志（默认彩色）
    :return: 图像数组；读取失败返回 ``None``（与 cv2.imread 一致）
    """
    if not path:
        return None
    try:
        if not os.path.isfile(path):
            return None
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, flags)
        if img is None:
            # 极少数情况下 fromfile 读不到，退回 OpenCV 自己的实现
            return cv2.imread(path, flags)
        return img
    except Exception:
        try:
            return cv2.imread(path, flags)
        except Exception:
            return None


def imwrite_unicode(path: str, img: Optional[np.ndarray],
                    params: Optional[list] = None) -> bool:
    """
    安全写出图像（支持中文/任意 Unicode 路径）

    :param path: 输出路径
    :param img: 图像数组
    :param params: OpenCV 编码参数（如 ``[cv2.IMWRITE_JPEG_QUALITY, 95]``）
    :return: 是否写成功
    """
    if not path or img is None:
        return False
    try:
        ext = os.path.splitext(path)[1] or '.png'
        ok, buf = cv2.imencode(ext, img, params if params else [])
        if not ok:
            return False
        buf.tofile(path)
        return True
    except Exception:
        try:
            return bool(cv2.imwrite(path, img, params if params else []))
        except Exception:
            return False


def imread_unicode_gray(path: str) -> Optional[np.ndarray]:
    """安全读取灰度图"""
    return imread_unicode(path, cv2.IMREAD_GRAYSCALE)
