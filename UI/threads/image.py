# UI/threads/image.py
"""只提取拍摄参数，用户确认距离后才进行检测、跟踪和预警。"""
from PyQt5.QtCore import QThread, pyqtSignal


class ImageExtractThread(QThread):
    """图像参数提取线程"""
    params_only  = pyqtSignal(dict)                  # 阶段1完成：仅拍摄时间/倍率等
    error_signal = pyqtSignal(str)

    def __init__(self, file_path, detector):
        super().__init__()
        self.file_path = file_path
        self.detector = detector

    def run(self):
        try:
            from Core.utils.image_io import imread_unicode
            img = imread_unicode(self.file_path)
            if img is None:
                self.error_signal.emit("无法读取图片文件，请检查路径或文件格式")
                return

            # ── 阶段1：只跑 OCR，获取拍摄时间和焦距等参数 ──────────────────
            ocr_params = {}
            try:
                if not hasattr(self.detector, '_param_recognizer'):
                    from Core.ocr import ImageParamRecognizer
                    self.detector._param_recognizer = ImageParamRecognizer(backend="auto")
                ocr_result = self.detector._param_recognizer.recognize_from_image(img)
                if ocr_result.success:
                    ocr_params = ocr_result.params
                    print("[Phase-1 OCR] 抽取成功:", list(ocr_result.identified_keys))
                else:
                    print("[Phase-1 OCR] 未识别到有效参数:", ocr_result.message)
            except Exception as e:
                print(f"[Phase-1 OCR] 调用失败: {e}")

            if self.isInterruptionRequested():
                return
            params = dict(ocr_params)
            params['H_img'], params['W_img'] = img.shape[:2]
            if params.get('fov_deg') is not None:
                params.setdefault('fov_w_deg', params['fov_deg'])
            self.params_only.emit(params)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_signal.emit(f"图像信息提取失败: {str(e)}")
