# UI/threads/__init__.py
"""
后台工作线程

- VideoProcessThread：视频解码与异步检测
- ImageExtractThread：图像 OCR 与检测（两阶段）
"""
from .image import ImageExtractThread
from .video import VideoProcessThread

__all__ = ['VideoProcessThread', 'ImageExtractThread']
