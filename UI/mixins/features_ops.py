# UI/mixins/features_ops.py
"""
功能开关（mixin）

超分辨率 / 光流法 / 图像增强的勾选联动，以及功能状态显示。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403


class FeaturesOpsMixin:
    """功能开关：超分 / 光流 / 增强与状态刷新"""

    def _exclusive_method(self, options):
        # 这两类算法每次只执行一种，不允许勾选多个却只运行其中一个。
        selected = self.sender()
        if selected in options and selected.isChecked():
            for item in options:
                if item is not selected:
                    previous = item.blockSignals(True)
                    item.setChecked(False)
                    item.blockSignals(previous)

    def _toggle_feature_sr(self, checked=None):
        """切换超分辨率功能"""
        # 收集具体的方法
        methods = []
        self._exclusive_method((self.sr_bicubic_checkbox, self.sr_lanczos_checkbox,
                                self.sr_inter_area_checkbox))
        if self.sr_bicubic_checkbox.isChecked(): methods.append('bicubic')
        if self.sr_lanczos_checkbox.isChecked(): methods.append('lanczos')
        if self.sr_inter_area_checkbox.isChecked(): methods.append('inter_area')

        # 检查是否启用了任何超分辨率方法
        sr_enabled = len(methods) > 0
        self.enable_features['sr'] = sr_enabled
        self.enable_features['sr_methods'] = methods

        try:
            scale_text = self.sr_scale_combo.currentText()
            # 兼容 "2.0x" 格式
            scale_val = float(scale_text.replace('x', ''))
            self.enable_features['sr_scale'] = scale_val
        except Exception:
            self.enable_features['sr_scale'] = 2.0

        # 启用/禁用倍数选择器
        self.sr_scale_combo.setEnabled(sr_enabled)

        self._update_feature_status()
        self._refresh_current_detection()

    def _toggle_feature_waterline(self, checked):
        """切换船体水线检测（Canny 结构密度塌陷法）

        打开：下边缘取"检测到的船-水交界"（与分割底边互相印证）；
        关闭：下边缘退回"分割掩膜底边"。
        """
        self.enable_features['waterline'] = bool(checked)
        self._update_feature_status()
        self._refresh_current_detection()

    def _toggle_feature_optical(self, checked):
        """切换光流法功能"""
        # 收集具体的方法
        methods = []
        self._exclusive_method((self.optical_lk_checkbox, self.optical_farneback_checkbox))
        if self.optical_lk_checkbox.isChecked(): methods.append('lk')
        if self.optical_farneback_checkbox.isChecked(): methods.append('fb')

        # 检查是否启用了任何光流方法
        optical_enabled = len(methods) > 0
        self.enable_features['optical'] = optical_enabled
        self.enable_features['optical_methods'] = methods

        # 立刻下发给检测器：勾哪个方法，水线检测就用哪个方法
        # （以前只写进 enable_features，只有 AIS 重检测那一路会读）
        detector = getattr(self, 'detector', None)
        if detector is not None:
            try:
                detector.set_optical_methods(methods)
            except Exception as exc:
                print(f"[光流] 下发光流方法失败: {exc}")

        self._update_feature_status()
        self._refresh_current_detection()

    def _toggle_feature_enhancement(self, checked=None):
        """切换图像增强功能"""
        # 忽略信号参数，直接根据 UI 状态读取
        checked = self.enhancement_checkbox.isChecked()
        self.enable_features['enhancement'] = checked

        # 启用/禁用子选项
        self.dehaze_checkbox.setEnabled(checked)
        self.denoise_checkbox.setEnabled(checked)
        self.sharpen_checkbox.setEnabled(checked)
        self.clahe_checkbox.setEnabled(checked)

        # 收集具体方法
        methods = []
        if checked:
            if self.dehaze_checkbox.isChecked(): methods.append('dehaze')
            if self.denoise_checkbox.isChecked(): methods.append('denoise')
            if self.sharpen_checkbox.isChecked(): methods.append('sharpen')
            if self.clahe_checkbox.isChecked(): methods.append('clahe')
        self.enable_features['enhancement_methods'] = methods

        # 关键修复：立即同步给 detector，确保视频线程能实时感知到勾选变化
        if hasattr(self, 'detector'):
            self.detector.enhancement_methods = methods
            self.detector.use_image_enhancement = checked

        # 关键修复：如果当前是视频暂停状态，请求刷新当前帧以显示增强效果
        if hasattr(self, 'video_thread') and self.video_thread and self.video_thread.pause:
            self.video_thread.refresh()

        # 如果禁用了主选项，取消选中子选项
        if not checked:
            # 暂时屏蔽信号以防递归调用
            self.dehaze_checkbox.blockSignals(True)
            self.denoise_checkbox.blockSignals(True)
            self.sharpen_checkbox.blockSignals(True)
            self.clahe_checkbox.blockSignals(True)
            self.dehaze_checkbox.setChecked(False)
            self.denoise_checkbox.setChecked(False)
            self.sharpen_checkbox.setChecked(False)
            self.clahe_checkbox.setChecked(False)
            self.dehaze_checkbox.blockSignals(False)
            self.denoise_checkbox.blockSignals(False)
            self.sharpen_checkbox.blockSignals(False)
            self.clahe_checkbox.blockSignals(False)

        self._update_feature_status()
        self._refresh_current_detection()

    def _toggle_feature_segmentation(self, checked=None):
        """切换图像分割（上下边缘精化）功能"""
        if not hasattr(self, 'segmentation_checkbox'):
            return
        checked = self.segmentation_checkbox.isChecked()
        self.enable_features['segmentation'] = checked

        detector = getattr(self, 'detector', None)
        if detector is not None and hasattr(detector, 'set_segmentation_enabled'):
            try:
                detector.set_segmentation_enabled(checked)
            except Exception as exc:
                print(f"[分割] 开关分割失败: {exc}")

        self._update_segmentation_status()
        self._refresh_current_detection()

    def _on_seg_roi_expand_changed(self, value):
        """
        上下边缘 ROI 扩展像素数变化

        需求："在检测框的上下边缘各扩展一定像素，然后在这两个 ROI 区域内
        做更精细化的分割" —— 扩展出来的窄带罩住桅杆顶与水线。

        第二十二轮：角点检测范围与它**保持同一数值**
        （角点检测范围 = 船舶检测框 上下左右各扩展 N 像素）。

        第二十七轮（需求4）：同一个数值还决定**水线搜索区域** ——
        "就按照我设置的边缘 ROI 扩展中的数值进行优化下边缘的提取；
        而且只在检测框的底边上下扩展该数值，然后在这个区域内进行"。
        因此这里下发的数值会被检测器同步给水线检测器。
        """
        try:
            expand = int(value)
        except (TypeError, ValueError):
            expand = 0

        detector = getattr(self, 'detector', None)
        if detector is not None and hasattr(detector, 'set_edge_roi_refine'):
            try:
                detector.set_edge_roi_refine(expand > 0, expand)
            except Exception as exc:
                print(f"[分割] 设置边缘 ROI 扩展失败: {exc}")

        # 角点检测范围跟着同步（改动其一，另一个跟着变）
        self._sync_corner_roi_expand(expand)
        self._apply_corner_roi_expand(expand)

        self._refresh_current_detection()

    # ------------------------------------------------------------------
    def _on_corner_roi_expand_changed(self, value):
        """
        角点检测范围（检测框上下左右各扩展 N 像素）变化

        第二十二轮交付："角点检测的范围…就在船舶检测框范围之内
        （上下左右各扩展 N 个像素，N 可设置、可与边缘 ROI 扩展
        保持一致的数值）"。
        """
        try:
            expand = int(value)
        except (TypeError, ValueError):
            expand = 0

        # 「边缘 ROI 扩展」与「角点检测扩展」是同一个数值：
        # 同步过去之后统一走 _on_seg_roi_expand_changed
        # （它会把两个参数都下发给检测器）。
        self._sync_seg_roi_expand(expand)
        self._on_seg_roi_expand_changed(expand)

    # ------------------------------------------------------------------
    def _apply_corner_roi_expand(self, expand: int) -> None:
        """把角点检测范围下发给检测器（姿态改正器）"""
        detector = getattr(self, 'detector', None)
        if detector is None:
            return
        setter = getattr(detector, 'set_corner_roi_expand_px', None)
        if setter is None:
            return
        try:
            setter(expand)
        except Exception as exc:
            print(f"[姿态] 设置角点检测扩展失败: {exc}")

    # ------------------------------------------------------------------
    def _sync_corner_roi_expand(self, expand: int) -> None:
        """让「角点检测扩展」与「边缘 ROI 扩展」保持同一数值"""
        spin = getattr(self, 'corner_roi_expand_spin', None)
        if spin is None or spin.value() == expand:
            return
        from PyQt5.QtCore import QSignalBlocker
        blocker = QSignalBlocker(spin)
        spin.setValue(expand)
        del blocker

    # ------------------------------------------------------------------
    def _sync_seg_roi_expand(self, expand: int) -> None:
        """让「边缘 ROI 扩展」与「角点检测扩展」保持同一数值"""
        spin = getattr(self, 'seg_roi_expand_spin', None)
        if spin is None or spin.value() == expand:
            return
        from PyQt5.QtCore import QSignalBlocker
        blocker = QSignalBlocker(spin)
        spin.setValue(expand)
        del blocker

    def _refresh_segmentation_model_list(self, select_path: str = "") -> int:
        """
        重新扫描 ``models/`` 目录，刷新分割模型下拉框

        只收录 ``*-seg.*`` 命名的分割权重（检测权重与分割权重是两个下拉框，
        混在一起会因为类别编号不同而检不出船）。

        :param select_path: 需要选中的权重路径（可选）
        :return: 下拉框里的分割模型条目数
        """
        combo = getattr(self, 'segmentation_model_combo', None)
        if combo is None:
            return 0

        current = select_path or (combo.currentData() or "")
        current_name = ""
        for i in range(combo.count()):
            if combo.itemData(i) == current:
                current_name = combo.itemText(i)
                break

        combo.blockSignals(True)
        combo.clear()
        models = list_segmentation_model_files()
        for name, path in models:
            combo.addItem(name, path)
        combo.blockSignals(False)

        target_index = -1
        for i in range(combo.count()):
            data = combo.itemData(i)
            if (select_path and data == select_path) or (current_name and combo.itemText(i) == current_name):
                target_index = i
                break
        if target_index >= 0:
            combo.setCurrentIndex(target_index)
        elif combo.count() > 0:
            # setCurrentIndex 本身会触发 currentIndexChanged →
            # _on_segmentation_model_changed 已经被调用过一次，这里不要再调第二遍
            combo.setCurrentIndex(0)

        self._update_segmentation_status()
        return len(models)

    def _on_segmentation_model_changed(self, index):
        """分割模型切换处理"""
        combo = getattr(self, 'segmentation_model_combo', None)
        if combo is None:
            return
        path = combo.itemData(index) if 0 <= index < combo.count() else None
        previous = self.enable_features.get('segmentation_model')

        detector = getattr(self, 'detector', None)
        if detector is not None and hasattr(detector, 'set_segmentation_model'):
            try:
                detector.set_segmentation_model(path)
                if getattr(detector, 'segmentation_model_path', path) != path:
                    raise ValueError('无法加载所选分割权重')
            except Exception as exc:
                combo.blockSignals(True)
                combo.setCurrentIndex(combo.findData(previous))
                combo.blockSignals(False)
                self.status_label.setText(f"分割模型切换失败：{exc}")
                return
        self.enable_features['segmentation_model'] = path

        self._update_segmentation_status()
        self._refresh_current_detection()

    def _update_segmentation_status(self):
        """把分割运行状态写进**下拉框的悬浮提示**（不再有单独的状态标签）

        交付反馈要求删掉分割模型下面那行绿色的"分割状态: 已启用"提示 ——
        开关是不是打开的，看复选框就知道；但"当前到底用的哪个权重、
        什么分割方法"还是有用的，只是不该单独占一行版面。
        """
        combo = getattr(self, 'segmentation_model_combo', None)
        if combo is None:
            return

        base = ("扫描 models/ 目录下的 *-seg.pt 分割权重；\n"
                "仓库自带的 yolo11n-seg.pt 为 COCO 预训练模型，可直接使用。")

        if not self.enable_features.get('segmentation', False):
            combo.setToolTip(base + "\n\n当前：分割已关闭，测高直接用检测框像素高度。")
            return

        detector = getattr(self, 'detector', None)
        segmenter = getattr(detector, 'segmenter', None) if detector is not None else None
        if segmenter is None:
            combo.setToolTip(base + "\n\n当前：未初始化（无可用分割模型）。")
            return

        model_path = getattr(segmenter, 'mask_model_path', None) or "自动搜索"
        try:
            method = segmenter.method_hint
        except Exception:
            method = "unknown"
        combo.setToolTip(
            base + f"\n\n当前：已启用 · 方法: {method}\n分割权重完整路径:\n{model_path}")

    def _refresh_current_detection(self):
        """当功能开关变化时，刷新当前显示的检测结果（针对静态图像和视频）"""
        if getattr(self, '_rebuilding_ui', False):
            return
        thread = getattr(self, 'video_thread', None)
        if thread and thread.isRunning():
            if thread.pause:
                thread.request_detect()
            return
        if hasattr(self, 'current_image_path') and self.current_image_path:
            # 图片模式：检查是否有检测结果需要刷新
            if getattr(self, '_image_measurement_active', False):
                self._on_main_measure_clicked()

    def _update_feature_status(self):
        """更新功能状态显示"""
        status = []

        # 超分辨率状态
        if self.sr_bicubic_checkbox.isChecked():
            scale = self.sr_scale_combo.currentText()
            status.append(f"[开] 双三次插值: {scale}")
        if self.sr_lanczos_checkbox.isChecked():
            status.append("[开] Lanczos插值")
        if self.sr_inter_area_checkbox.isChecked():
            status.append("[开] 区域插值")

        # 光流法状态
        if self.optical_lk_checkbox.isChecked():
            status.append("[开] Lucas-Kanade光流")
        if self.optical_farneback_checkbox.isChecked():
            status.append("[开] Farneback光流")

        if self.enable_features['enhancement']:
            methods = []
            if self.dehaze_checkbox.isChecked():
                methods.append("去雾")
            if self.denoise_checkbox.isChecked():
                methods.append("降噪")
            if self.sharpen_checkbox.isChecked():
                methods.append("锐化")
            if methods:
                status.append(f"[开] 图像增强: {', '.join(methods)}")
            else:
                status.append(f"[关] 图像增强: 已启用（未选择具体方法）")

        if not status:
            status = ["未启用任何增强功能"]

        self.feature_panel.features_info.setText('\n'.join(status))
