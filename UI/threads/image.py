# UI/threads/image.py
"""
图像参数提取线程

两阶段设计，保证体验流畅：
- 阶段1：只跑 OCR，极速（~1s），立即 emit params_only 信号通知UI更新拍摄时间
- 阶段2：跑 YOLO 船只检测，emit params_ready 信号附带标注图
"""
import cv2
from PyQt5.QtCore import QThread, pyqtSignal


class ImageExtractThread(QThread):
    """图像参数提取线程"""
    params_only  = pyqtSignal(dict)                  # 阶段1完成：仅拍摄时间/倍率等
    params_ready = pyqtSignal(object, object, dict)  # 阶段2完成：(img_draw, ships_info, params)
    error_signal = pyqtSignal(str)

    def __init__(self, file_path, detector, enable_features, distance_m=None,
                 distance_source=None):
        super().__init__()
        self.file_path = file_path
        self.detector = detector
        self.enable_features = enable_features
        self.distance_m = distance_m
        # 距离来源（'ais' / None）：界面在 AIS 同步状态下传 AIS 距离，
        # 由检测器按 AIS → OCR 的优先级决定实际用哪一个
        self.distance_source = distance_source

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

            # 立即通知 UI 更新时间显示 —— 用户不需要等 YOLO 完成
            self.params_only.emit(ocr_params)

            # ── 阶段2：跑 YOLO 船只检测 ──────────────────────────────────
            original_sr = self.detector.use_super_resolution
            original_opt = self.detector.use_optical_flow
            original_enh = self.detector.use_image_enhancement
            self.detector.use_super_resolution = self.enable_features.get('sr', False)
            self.detector.use_optical_flow = self.enable_features.get('optical', False)
            # 船体水线检测（Canny 结构密度塌陷法），独立于光流
            self.detector.use_waterline_detection = self.enable_features.get('waterline', True)
            self.detector.use_image_enhancement = self.enable_features.get('enhancement', False)
            # 图像分割（上下边缘精化）：与界面开关保持一致。
            # 这一项**不回滚** —— 回滚会把用户在检测过程中改的开关覆盖掉。
            self.detector.use_segmentation = self.enable_features.get('segmentation', True)

            # 传递具体的子选项
            self.detector.sr_methods = self.enable_features.get('sr_methods', [])
            self.detector.sr_scale = self.enable_features.get('sr_scale', 2.0)
            self.detector.enhancement_methods = self.enable_features.get('enhancement_methods', [])

            try:
                # 把已有 OCR 结果传进去，避免重复跑 OCR
                # 生成一份附带 fov_w_deg 的副本来作为 manual_params 进行重载计算
                pass_params = ocr_params.copy()
                if 'fov_deg' in pass_params:
                    pass_params['fov_w_deg'] = pass_params['fov_deg']
                pass_params['auto_extract'] = False  # OCR 已在 Phase-1 单独跑过

                # 告诉检测器这一帧的来源（超高事件要记来源路径，只存字符串不存图）
                try:
                    self.detector.set_source_context(
                        'image', str(getattr(self, 'file_path', '') or ''))
                except Exception:
                    pass

                img_draw, ships_info, params = self.detector.detect_ships(
                    img, self.distance_m,
                    manual_params=pass_params,
                    distance_source=self.distance_source,
                )

                # 为保证完整性，将提取结果补齐到 params
                for k in ('timestamp', 'zoom_ratio', 'zoom_current', 'zoom_max',
                          'f_mm', 'pan_deg', 'tilt_deg', 'fov_deg', 'laser_distance'):
                    if ocr_params.get(k) is not None and params.get(k) is None:
                        params[k] = ocr_params[k]

            finally:
                self.detector.use_super_resolution = original_sr
                self.detector.use_optical_flow = original_opt
                self.detector.use_image_enhancement = original_enh

            self.params_ready.emit(img_draw, ships_info, params)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.error_signal.emit(f"图像信息提取失败: {str(e)}")
