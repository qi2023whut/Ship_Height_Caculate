# UI/mixins/ui_builders.py
"""
界面构建（mixin）

主窗口左右面板、各选项卡与卡片的创建逻辑。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403
from PyQt5.QtCore import QEvent
from UI.prefs import DETECT_HZ_STEPS
from UI.style import (apply_app_font, get_stylesheet,
                      get_ui_scale, resolve_dark, scale_px, set_role,
                      set_ui_scale)
from UI.style import BASE_METRICS
from UI.panels_stats import AccuracyStatsPanel
from UI.panels_alert import AlertPanel
from UI.panels_settings import SettingsPanel
from UI.dialogs import ElidedLabel


class UiBuildersMixin:
    """界面构建：主布局、左侧画面区、右侧选项卡与各卡片"""

    def _init_ui(self):
        """初始化UI界面"""
        # 中心部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(6)
        main_layout.setContentsMargins(12, 12, 12, 12)

        # ---- 顶部工具条 ----
        #
        # 交付要求："缩放滑动条不要放在检测结果、误差改正等栏目上方，
        # 给放在设置里面" —— 顶栏不再放缩放滑块，缩放入口统一收敛到
        # 「设置 → 外观 → 界面缩放」，避免顶部再横一条与各栏目重复的控件。
        # （设置页的滑块是唯一入口，界面重建后由 _capture/_restore_ui_state 还原。）

        # 主分割器
        main_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(main_splitter)

        # ========== 左侧：画面显示区 ==========
        left_widget = self._create_left_panel()
        main_splitter.addWidget(left_widget)
        # 记住左面板（第三十一轮：布局体检与验收脚本要用到）
        self.left_panel = left_widget

        # ========== 右侧：信息显示区 ==========
        right_widget = self._create_right_panel()
        # 右侧是操作面板，里面全是表单和筛选条，宽度不够就会被裁。
        # 每一页都套了滚动区域，表单本身可以横向滚动，所以这里的下限
        # 只保证"面板不至于被压成一条缝"，不必按内容撑到很宽 ——
        # 否则界面缩放到 150% 时左右两块下限相加就超过屏幕宽度了。
        right_widget.setMinimumWidth(scale_px(640))
        main_splitter.addWidget(right_widget)
        # 记住右面板（全屏时要把它藏起来，见 ViewOpsMixin）
        self.right_panel = right_widget

        # 第三十一轮（需求1）：**主流软件的布局方式**
        #
        # * 字号、间距一律固定，**不按屏幕大小整体放大**
        #   （物理 DPI 由 Qt 的高 DPI 支持负责）；
        # * 窗口**铺满**屏幕可用区域（见 ScreenOpsMixin）；
        # * 两侧面板随窗口**自适应拉伸**（多余空间按 42 : 58 分配），
        #   画面区因此在大屏上真的变大，而不是把整块界面等比放大。
        main_splitter.setStretchFactor(0, 42)
        main_splitter.setStretchFactor(1, 58)
        main_splitter.setSizes([scale_px(620), scale_px(940)])

    def _on_trail_options_changed(self) -> None:
        """把标注显示选项下发到检测器（尾迹开关、条数、尺寸标注）"""
        detector = getattr(self, 'detector', None)
        if detector is None or not hasattr(detector, 'set_draw_options'):
            return
        try:
            count = 1
            combo = getattr(self, 'trail_count_combo', None)
            if combo is not None:
                try:
                    count = int(combo.currentText())
                except (ValueError, TypeError):
                    count = 1
            count = max(1, min(100, count))
            # 尾迹点数（滑动窗口长度）：用户可手动输入，默认 30。
            # 超出这个数量的历史点直接丢掉，只保留最新的那些。
            point_count = 30
            point_combo = getattr(self, 'trail_point_combo', None)
            if point_combo is not None:
                try:
                    point_count = int(str(point_combo.currentText()).strip())
                except (ValueError, TypeError):
                    point_count = 30
            point_count = max(1, min(500, point_count))
            detector.set_draw_options(
                show_trails=bool(self.trail_checkbox.isChecked()),
                max_trails=count,
                max_trail_points=point_count,
                show_segmentation=bool(self.segmentation_overlay_checkbox.isChecked()),
                show_match_points=bool(self.match_points_checkbox.isChecked()),
            )
        except Exception as exc:
            print(f"[显示] 更新标注选项失败: {exc}")

    # ── 缩放时需要保留状态的控件 ──────────────────────────────────
    # 这些控件在重建界面后要恢复用户之前的设置，否则换一次缩放
    # 就要把增强功能的开关重设一遍，很影响使用。
    _UI_STATE_WIDGETS = (
        # 增强功能开关
        'sr_bicubic_checkbox', 'sr_lanczos_checkbox', 'sr_inter_area_checkbox',
        'optical_lk_checkbox', 'optical_farneback_checkbox',
        'waterline_checkbox',
        'enhancement_checkbox', 'dehaze_checkbox', 'denoise_checkbox',
        'sharpen_checkbox', 'clahe_checkbox',
        'segmentation_checkbox',
        # 显示选项
        'trail_checkbox',
        'segmentation_overlay_checkbox', 'match_points_checkbox',
        # 其它开关
        'manual_override_checkbox', 'hardware_enable_checkbox',
        'hardware_laser_checkbox', 'hardware_ptz_checkbox',
        'hardware_camera_checkbox',
    )
    _UI_STATE_COMBOS = (
        'sr_scale_combo', 'trail_count_combo', 'trail_point_combo',
        'model_combo',
        'segmentation_model_combo',
        'freq_combo', 'db_source_type_combo',
        'hardware_laser_interface_combo', 'hardware_ptz_interface_combo',
        'hardware_camera_interface_combo', 'hardware_camera_id_combo',
        'hardware_laser_baudrate_combo', 'hardware_ptz_baudrate_combo',
    )
    _UI_STATE_EDITS = (
        'ais_csv_edit', 'ais_mmsi_edit', 'db_mmsi_edit',
        'hardware_laser_port_edit', 'hardware_ptz_port_edit',
        'hardware_laser_ip_edit', 'hardware_ptz_ip_edit', 'hardware_camera_ip_edit',
        'hardware_laser_netport_edit', 'hardware_ptz_netport_edit',
    )

    #: 需要在界面重建后恢复取值数字的控件
    _UI_STATE_SPINS = (
        'seg_roi_expand_spin',
        'far_reference_spin',
    )

    def _capture_ui_state(self) -> dict:
        """抓取需要在重建后恢复的界面状态"""
        state = {'tab_index': 0}
        tab = getattr(self, 'tab_widget', None)
        if tab is not None:
            try:
                state['tab_index'] = tab.currentIndex()
            except Exception:
                pass

        for name in self._UI_STATE_WIDGETS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'isChecked'):
                state[name] = w.isChecked()

        for name in self._UI_STATE_COMBOS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'currentText'):
                state[name] = w.currentText()

        for name in self._UI_STATE_EDITS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'text'):
                state[name] = w.text()

        for name in self._UI_STATE_SPINS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'value'):
                state[name] = w.value()

        # 手动参数输入框的内容也保留
        manual = getattr(self, 'manual_input_widgets', None)
        if manual:
            state['manual_dirty'] = set(self._manual_dirty_keys)
            state['manual_inputs'] = {
                k: (v.text() if hasattr(v, 'text') else '')
                for k, v in manual.items()
            }

        # 当前显示的画面也保留（重建会换掉 frame_label，画面不能白掉）
        frame = getattr(self, 'frame_label', None)
        if frame is not None:
            try:
                # 画面控件自己缩放绘制，取的是**原图**
                getter = getattr(frame, 'source_pixmap', None)
                state['frame_pixmap'] = (getter() if getter is not None
                                         else frame.pixmap())
            except Exception:
                pass
        return state

    def _restore_ui_state(self, state: dict) -> None:
        """重建后恢复界面状态"""
        for name in self._UI_STATE_WIDGETS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'setChecked') and name in state:
                try:
                    w.blockSignals(True)
                    w.setChecked(bool(state[name]))
                    w.blockSignals(False)
                except Exception:
                    pass

        for name in self._UI_STATE_COMBOS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'setCurrentText') and name in state:
                try:
                    w.blockSignals(True)
                    w.setCurrentText(state[name])
                    w.blockSignals(False)
                except Exception:
                    pass

        for name in self._UI_STATE_EDITS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'setText') and name in state:
                try:
                    w.blockSignals(True)
                    w.setText(state[name])
                    w.blockSignals(False)
                except Exception:
                    pass

        for name in self._UI_STATE_SPINS:
            w = getattr(self, name, None)
            if w is not None and hasattr(w, 'setValue') and name in state:
                try:
                    w.blockSignals(True)
                    w.setValue(int(state[name]))
                    w.blockSignals(False)
                except Exception:
                    pass

        manual = getattr(self, 'manual_input_widgets', None)
        if manual and state.get('manual_inputs'):
            self._manual_dirty_keys = set(state.get('manual_dirty', ()))
            self._on_manual_override_toggled(self.manual_override_checkbox.isChecked())
            for k, v in state['manual_inputs'].items():
                w = manual.get(k)
                if w is not None and hasattr(w, 'setText'):
                    try:
                        w.setText(v)
                    except Exception:
                        pass

        tab = getattr(self, 'tab_widget', None)
        if tab is not None:
            try:
                tab.setCurrentIndex(int(state.get('tab_index', 0)))
            except Exception:
                pass

        # 恢复重建前显示的画面
        pm = state.get('frame_pixmap')
        frame = getattr(self, 'frame_label', None)
        if pm is not None and not pm.isNull() and frame is not None:
            try:
                frame.setPixmap(pm)
            except Exception:
                pass

        # 重建后把开关状态重新下发到检测器
        try:
            self._on_trail_options_changed()
        except Exception:
            pass
        for toggle in ('_toggle_feature_sr', '_toggle_feature_optical',
                       '_toggle_feature_enhancement', '_toggle_feature_segmentation'):
            fn = getattr(self, toggle, None)
            if fn is None:
                continue
            try:
                # 这些方法大多忽略信号参数、直接读界面状态；
                # 传 None 兼容签名上要求必填 checked 的那一个。
                fn(None)
            except Exception:
                pass

        # 硬件使能状态：恢复勾选时是 blockSignals 恢复的，
        # _on_hardware_enable_changed 不会被触发 → use_hardware 仍是 False。
        # 这里按恢复后的界面状态重新下发一次。
        try:
            enable_cb = getattr(self, 'hardware_enable_checkbox', None)
            if enable_cb is not None:
                self._on_hardware_enable_changed(
                    2 if enable_cb.isChecked() else 0)
                self._on_hardware_checkbox_changed()
                self._on_laser_interface_changed(self.hardware_laser_interface_combo.currentText())
                self._on_ptz_interface_changed(self.hardware_ptz_interface_combo.currentText())
                self._on_camera_interface_changed(self.hardware_camera_interface_combo.currentText())
        except Exception:
            pass

        # 检测模型：下拉框是被 blockSignals 恢复的，检测器还停在默认权重上，
        # 界面显示的却是用户选的那个 —— 这里把模型真正换回去。
        try:
            self._reapply_selected_model()
        except Exception:
            pass

    def _reapply_selected_model(self) -> None:
        """把下拉框里选中的检测模型真正换到检测器上

        界面重建时下拉框是用 ``blockSignals`` 恢复的，``currentIndexChanged``
        不会触发，检测器因此还留在默认权重上 —— 界面显示什么和实际跑什么
        会对不上。这里按当前下拉框的值补一次切换。
        """
        combo = getattr(self, 'model_combo', None)
        detector = getattr(self, 'detector', None)
        if combo is None or detector is None:
            return
        idx = combo.currentIndex()
        if idx < 0:
            return
        data = combo.itemData(idx)
        if data and getattr(self, 'current_model_path', None) != data:
            self._on_model_changed(idx)

    def _on_ui_scale_changed(self, scale: Optional[float] = None) -> None:
        """用户拖动缩放滑块 → 重建界面并重刷字体与样式表

        为什么必须重建：
            界面上很多尺寸（最小宽度、内边距、圆角、行高）是构建时用
            ``scale_px()`` 算出来的**固定像素值**。只换字体不换尺寸的话，
            字变大了、框没变大，文字就被裁掉半截 —— 这正是"字体大了但
            有些部分显示不完全"的根因。重建一次让所有尺寸按新比例重算。

        :param scale: 目标缩放系数；None 表示从滑块上读当前值
        """
        if scale is None:
            # 缩放滑块现在只存在于设置页，没有滑块就直接不处理
            return
        scale = float(scale)
        if abs(scale - get_ui_scale()) < 1e-6:
            return

        set_ui_scale(scale)
        # 立刻把比例写进偏好文件（拖动过程中不写，避免每格都落一次盘）
        prefs = getattr(self, 'prefs', None)
        if prefs is not None:
            try:
                prefs.ui_scale = float(scale)
                prefs.save()
            except Exception:
                pass
        self._rebuild_ui(keep_scale_percent=int(round(scale * 100)))

    def _rebuild_ui(self, keep_scale_percent: Optional[int] = None) -> None:
        """按当前生效的缩放系数**重建整个界面**

        第二十九轮（需求3）：这个方法从 :meth:`_on_ui_scale_changed` 里
        拆出来，供"屏幕变了 → 自动缩放变了"共用 ——
        两者的差别只是缩放系数从哪来（滑块 / 屏幕），
        重建的过程完全一样。

        :param keep_scale_percent: 重建后把缩放滑块指回这个百分比；
            None 表示沿用当前用户缩放
        """
        app = QApplication.instance()
        if app is not None:
            apply_app_font(app)
            # 样式表要**跟着当前主题**重新生成：写死 dark=False 会把
            # 用户选的黑暗主题又覆盖回浅色。
            app.setStyleSheet(get_stylesheet(dark=resolve_dark()))

        # 重建前先把当前状态抓下来（缩放滑块本身也要保留当前值）
        state = self._capture_ui_state()
        if keep_scale_percent is not None:
            try:
                state['ui_scale'] = int(keep_scale_percent)
            except Exception:
                pass

        self._rebuilding_ui = True
        try:
            # 先摘掉检测器上的回调：旧的预警面板马上要被销毁，
            # 不摘的话这中间若触发一次回调就会打到已析构的 Qt 对象上。
            detector = getattr(self, 'detector', None)
            if detector is not None and hasattr(detector, 'set_alert_callback'):
                try:
                    detector.set_alert_callback(None)
                except Exception:
                    pass

            old = self.centralWidget()
            if old is not None:
                old.setParent(None)
                old.deleteLater()

            self._init_ui()
            self.setStyleSheet(get_stylesheet(dark=resolve_dark()))

            # 模型下拉框是构建完之后才扫描目录填的，
            # 重建后必须重新扫一遍，否则下拉框是空的。
            for refresher in ('_refresh_model_list',
                              '_refresh_segmentation_model_list'):
                fn = getattr(self, refresher, None)
                if fn is None:
                    continue
                try:
                    fn()
                except Exception:
                    pass

            # 缩放滑块的值在新界面里要还原（否则会退回默认）
            # 滑块只存在于设置页，重建后把它重新指向新值。
            try:
                percent = int(state.get('ui_scale') or 0)
                panel = getattr(self, 'settings_panel', None)
                new_slider = getattr(panel, 'scale_slider', None) if panel else None
                if new_slider is not None and percent:
                    new_slider.setValue(percent)
            except Exception:
                pass

            self._restore_ui_state(state)

            # 重建后参考图面板要恢复（参考图本体还在 self._reference_image 里）
            try:
                if getattr(self, '_reference_image', None) is not None:
                    self._set_reference_panel_visible(True)
                    self._update_reference_panel()
            except Exception:
                pass
        except Exception as exc:
            print(f"[界面] 按新比例重建界面失败: {exc}")
            import traceback
            traceback.print_exc()

        finally:
            self._rebuilding_ui = False
        self.updateGeometry()

    def _create_left_panel(self):
        """创建左侧画面显示区"""
        widget = QWidget()
        # 画面区可以窄，但别窄到看不清船；窗口不够宽时优先牺牲这里。
        # 下限不能太大：左右两侧的下限之和必须小于窗口宽度，
        # 否则缩放到 125%/150% 时窗口会被撑出屏幕（组件"超出框"）。
        widget.setMinimumWidth(scale_px(380))
        layout = QVBoxLayout(widget)
        layout.setSpacing(2)  # 减小间距
        layout.setContentsMargins(1, 1, 1, 1)  # 最小化边距

        # ---- 画面 / 控制面板之间的**横向分隔条** ------------------
        #
        # 交付要求："检测画面中现在可以左右拖动画面以调整界面大小；
        # 也可增加一个实现上下拖动画面，调整大小的" ——
        # 左右调画面宽度由**主分割条**（画面区 ↔ 右侧面板）负责，
        # 这里补一条**横向分隔条**，让画面区的高度也能上下拖动调整。
        #
        # 用 QSplitter 而不是 QVBoxLayout：布局里的控件比例是写死的，
        # 只有分割条才能让用户自己拖。
        self.left_splitter = QSplitter(Qt.Vertical)
        self.left_splitter.setObjectName("leftSplitter")
        # 不允许把某一侧拖没（否则画面区会缩成一条缝）
        self.left_splitter.setChildrenCollapsible(False)
        self.left_splitter.setHandleWidth(max(4, scale_px(6)))

        # 画面显示标签
        # 使用支持拖拽的 Label 组件
        # （RoiCanvasLabel = 拖拽 + 画中画 + 手动绘制检测框）
        self.frame_label = RoiCanvasLabel()
        self.frame_label.file_dropped.connect(self._on_file_dropped)
        self.frame_label.rois_changed.connect(self._on_rois_changed)
        self.frame_label.erase_regions_changed.connect(
            self._on_erase_regions_changed)
        # 点姿态参考图的画中画 → 弹出"全屏查看参考图"的选项
        self.frame_label.pip_clicked.connect(self._on_reference_pip_clicked)
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setMinimumSize(300, 450)
        self.frame_label.setObjectName("videoSurface")
        self.frame_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # 占位文字允许折行：窄面板下宁可多占一行，也不要把字裁掉半截
        self.frame_label.setWordWrap(True)
        # 添加提示文字（缩小padding和字体）
        self.frame_label.setText(
            "<html><body style='color:#8E8E93; text-align:center;'>"
            "<p style='font-size:130%;'>智测千帆</p>"
            "<p style='font-size:110%;'>基于视觉感知的船舶水上高度测量软件 V1.0</p>"
            "<p style='font-size:100%;'>请导入图片或视频开始检测</p>"
            "<p style='font-size:95%; color:#8E8E93;'>支持拖拽文件到此处</p>"
            "</body></html>")

        # ---- 显示容器：单幅画面（参考图以**画中画**叠在右下角）----
        #
        # 交付要求："载入参考图时，不进行窗口左右、上下拆分；而是在画面中
        # 某个地方增加一个画中画来显示角点检测的结果"。
        #
        # 原来是把画面拆成上下两块（参考图一块、待测图一块），一半屏幕
        # 被参考图占走，待测图上的检测框被压得很小。现在参考图改成
        # 画中画：主画面始终是待测图，参考图缩成右下角的小窗，
        # 角点（匹配点）标在小窗里。
        # 画面放进横向分隔条的上半区（用户可上下拖动调整画面高度）
        self.left_splitter.addWidget(self.frame_label)

        # 控制面板
        control_panel = QFrame()
        control_panel.setObjectName("controlPanel")
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(3)

        # 按钮行（紧凑布局）
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        # 基本控制按钮
        self.open_img_btn = QPushButton("图片")
        self.open_img_btn.clicked.connect(self.open_image)
        btn_row.addWidget(self.open_img_btn)

        self.prev_img_btn = QPushButton("上一张")
        self.prev_img_btn.setProperty("variant", "secondary")
        self.prev_img_btn.clicked.connect(self.prev_image)
        self.prev_img_btn.setEnabled(False)
        btn_row.addWidget(self.prev_img_btn)

        self.next_img_btn = QPushButton("下一张")
        self.next_img_btn.setProperty("variant", "secondary")
        self.next_img_btn.clicked.connect(self.next_image)
        self.next_img_btn.setEnabled(False)
        btn_row.addWidget(self.next_img_btn)

        self.open_video_btn = QPushButton("视频")
        self.open_video_btn.clicked.connect(self.open_video)
        btn_row.addWidget(self.open_video_btn)

        self.pause_video_btn = QPushButton("暂停")
        self.pause_video_btn.setProperty("variant", "secondary")
        self.pause_video_btn.clicked.connect(self.toggle_video_pause)
        self.pause_video_btn.setEnabled(False)
        btn_row.addWidget(self.pause_video_btn)

        self.stop_video_btn = QPushButton("停止")
        self.stop_video_btn.setProperty("variant", "secondary")
        self.stop_video_btn.clicked.connect(self.stop_video)
        self.stop_video_btn.setEnabled(False)
        btn_row.addWidget(self.stop_video_btn)

        # 状态标签（紧凑）
        #
        # 单独占一行：它和 6 个按钮挤在一行时，150% 字号下整行宽度超出侧栏，
        # Qt 只能从按钮里"抠"宽度，文字被裁掉半截（实测「上一张」差 2px）。
        # 状态胶囊挪到下一行右对齐，既腾出了空间，视觉上也更像状态条。
        # 状态胶囊：用 ElidedLabel —— 提示文字长度不可控，
        # 放不下时显示省略号（完整内容在 tooltip 里），而不是裁掉半截字。
        self.status_label = ElidedLabel("就绪")
        self.status_label.setObjectName("statusPill")

        btn_row.addStretch()

        control_layout.addLayout(btn_row)

        # ── 状态条：两个计数 + 状态胶囊 ──────────────────────────
        #
        # 「检测框: N」「去除范围: N」这两个计数原先跟在按钮后面，
        # 四个按钮合并成一行后就没地方放了 —— 挪到状态条上，
        # 既保住信息，又不占额外的一行。
        status_row = QHBoxLayout()
        status_row.setSpacing(10)

        self.roi_count_label = QLabel("检测框: 0")
        self.roi_count_label.setToolTip("已手动绘制的检测范围个数")
        self.roi_count_label.setProperty("role", "caption")
        status_row.addWidget(self.roi_count_label)

        self.roi_erase_count_label = QLabel("去除范围: 0")
        self.roi_erase_count_label.setToolTip("已绘制的去除范围个数")
        self.roi_erase_count_label.setProperty("role", "caption")
        status_row.addWidget(self.roi_erase_count_label)

        # 状态胶囊：吃掉行内的富余宽度，文字放不下时显示省略号
        status_row.addWidget(self.status_label, 1)

        # ── 全屏按钮（第二十轮新增）──────────────────────────────
        #
        # "增加缩放/全屏功能：点击全屏放大为『只有船舶检测可视化』的界面，
        #  再点还原"。按钮放在状态条最右端：那里宽度固定，
        # 不会被状态文字挤走。
        self.fullscreen_btn = QPushButton("全屏")
        self.fullscreen_btn.setProperty("compact", "true")
        self.fullscreen_btn.setToolTip("全屏显示船舶检测画面（Esc 退出）")
        self.fullscreen_btn.clicked.connect(self.toggle_fullscreen)
        status_row.addWidget(self.fullscreen_btn)

        control_layout.addLayout(status_row)

        # 模型选择 + 检测频率（**合成一行**）
        #
        # 第二十轮交付："调整检测频率的设置位置，增大可视化画面"。
        # 原来「模型 / 刷新 / 导入」一行、「检测频率」一行，两条横排
        # 把控制面板撑高将近 70px，画面区被挤小。现在合成一行：
        # 左边模型，右边检测频率（只在视频时可用）。
        model_freq_row = QHBoxLayout()
        model_freq_row.setSpacing(10)

        # 模型选择
        model_label = QLabel("模型:")
        model_label.setProperty("role", "secondary")
        model_freq_row.addWidget(model_label)

        self.model_combo = QComboBox()
        # 下拉里是权重文件名（可能很长）。不加约束的话，Qt 会按最长的一项
        # 算出 400 多像素的 sizeHint，把整行顶宽、把左侧视频区挤扁，
        # 表现为 150% 缩放下这一行偶尔被裁掉。
        # 这里限死最宽 150px（名字太长显示省略号），完整路径放到提示气泡里。
        # 限到 150 是为了给同一行右边的「频率」腾位置。
        self.model_combo.setMaximumWidth(scale_px(150))
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_freq_row.addWidget(self.model_combo)

        # 刷新模型列表（扫描 models/ 目录）
        self.refresh_model_btn = QPushButton("刷新")
        self.refresh_model_btn.setProperty("variant", "ghost")
        self.refresh_model_btn.setToolTip("重新扫描 models/ 目录下的检测模型")
        self.refresh_model_btn.clicked.connect(self._refresh_model_list)
        model_freq_row.addWidget(self.refresh_model_btn)

        # 导入自定义模型按钮
        self.import_model_btn = QPushButton("导入")
        self.import_model_btn.setProperty("variant", "secondary")
        self.import_model_btn.setToolTip("从其它目录导入权重（.pt/.pth）")
        self.import_model_btn.clicked.connect(self._import_custom_model)
        model_freq_row.addWidget(self.import_model_btn)

        # 检测频率（第二十轮：从"单独一行"挪到模型行）
        #
        # 原来它在模型行下面单独占一行，白白占掉一条控制面板的高度。
        # 现在缩成一个紧凑下拉并到模型行：省下一整行给画面。
        #
        # 为什么不放状态条：状态条要显示"当前状态 + 两个计数 + 全屏按钮"，
        # 而控制面板本身只有 ~500px 宽。把频率也塞进去，状态胶囊只剩
        # 139px，中文提示会被省略号截掉一多半（实测「手动」两字直接看不见）。
        # 状态胶囊的宽度直接决定提示信息能不能读全，所以频率让位。
        self.freq_combo = QComboBox()
        #
        # 第二十八轮需求4：条目必须带**整型数据**（item data）。
        #
        # 以前这里是 ``addItems(["1Hz", ...])`` —— 只有文字、没有 data，
        # 于是 ``combo.findData(int(prefs.detect_hz))`` 永远返回 -1，
        # "恢复上次的检测频率"这一步**静默失效**：
        # 偏好里存的是 2 Hz，工具栏却一直显示 1 Hz，
        # 而内部 ``self.detect_hz`` 用的又是 2 Hz ——
        # 界面显示与实际生效的频率对不上。
        #
        # 现在每个条目都带 data（1 / 2 / 5 / 10 Hz），
        # findData 能对上，设置页与工具栏也能互相同步。
        for hz in DETECT_HZ_STEPS:
            self.freq_combo.addItem(f'{hz}Hz', int(hz))
        # 默认 1 Hz（与 UI/prefs.py 里 detect_hz 的默认值一致）
        self.freq_combo.setCurrentIndex(0)
        self.freq_combo.currentIndexChanged.connect(self._on_freq_changed)
        self.freq_combo.setEnabled(False)  # 初始禁用，视频播放时启用
        self.freq_combo.setProperty("compact", "true")
        self.freq_combo.setToolTip("检测频率：仅视频可用，每秒检测几次")
        self.freq_combo.setMinimumWidth(scale_px(62))
        model_freq_row.addWidget(self.freq_combo)

        model_freq_row.addStretch()

        control_layout.addLayout(model_freq_row)

        # 界面缩放：**已移到「设置」页**。
        # 原来缩放滑块挤在顶栏的模型行里，和「模型 / 刷新 / 导入」抢宽度，
        # 150% 缩放下整行放不下。现在顶栏只留模型相关控件，
        # 缩放统一在 设置 → 外观 → 界面缩放 里调（默认 100%）。

        # ── 手动绘制检测框（框内补检） ──────────────────────────────
        #
        # 需求："在图片或者视频中手动绘制矩形框，然后在这个框内进行
        # 船舶检测、目标跟踪等操作，支持多个矩形框，且不影响自动检测结果"。
        # 界面上一律叫「检测框」，不出现 ROI 字样（内部实现仍是 ROI 矩形）。
        #
        # 语义澄清（交付第四轮）：**画出来的这个框只是"限定检测范围"**，
        # 不是检测结果本身 —— 画面上标出来的框是模型在范围内检出的船。
        # 所以提示语里明确写清楚，免得用户把两者混为一谈。
        roi_row = QHBoxLayout()
        roi_row.setSpacing(6)

        self.roi_draw_btn = QPushButton("绘制检测框")
        self.roi_draw_btn.setCheckable(True)
        self.roi_draw_btn.setProperty("variant", "secondary")
        self.roi_draw_btn.setProperty("compact", "true")
        self.roi_draw_btn.setToolTip(
            "打开后在画面上按住左键拖出一个范围；\n"
            "这个框只是**限定检测范围**，本身不是检测结果 ——\n"
            "画面上标出来的框是模型在这个范围内检出的船。\n"
            "范围内会单独做检测与跟踪，用来补模型漏检的船，\n"
            "不影响自动检测的结果。可画多个框。"
        )
        self.roi_draw_btn.toggled.connect(self._on_roi_draw_toggled)
        roi_row.addWidget(self.roi_draw_btn)

        self.roi_clear_btn = QPushButton("清除检测框")
        self.roi_clear_btn.setProperty("variant", "ghost")
        self.roi_clear_btn.setProperty("compact", "true")
        self.roi_clear_btn.setToolTip("清空所有手动绘制的检测框")
        self.roi_clear_btn.clicked.connect(self._on_roi_clear_clicked)
        roi_row.addWidget(self.roi_clear_btn)

        # ── 去除检测框（画一个区域，去掉区域内的检测框）───────────────
        #
        # 交付需求："清除检测框的机制和绘制检测框的机制一样，需要我绘制区域，
        # 然后去除这个区域内的检测框，包括自动检测的框也可以通过这种方式去除"。
        # 交互方式与上面的「绘制检测框」完全一致，语义相反：
        # 上面是**加**检测范围，这里是**减**。
        # 「去除检测框 / 清除去除范围」与上面四个按钮**同处一行**
        # （第二十轮交付："绘制检测框、清除检测框、去除检测框、清除去除范围
        #   放在同一行（现在两行）"）。
        self.roi_erase_btn = QPushButton("去除检测框")
        self.roi_erase_btn.setCheckable(True)
        self.roi_erase_btn.setProperty("variant", "secondary")
        self.roi_erase_btn.setProperty("compact", "true")
        self.roi_erase_btn.setToolTip(
            "打开后在画面上按住左键拖出一个范围；\n"
            "这个范围内的检测框会被**彻底去掉** ——\n"
            "画面上不画、结果面板里不显示、状态栏不计数。\n"
            "自动检测出来的框同样可以用这种方式去掉。\n"
            "可画多个范围。"
        )
        self.roi_erase_btn.toggled.connect(self._on_roi_erase_toggled)
        roi_row.addWidget(self.roi_erase_btn)

        self.roi_erase_clear_btn = QPushButton("清除去除范围")
        self.roi_erase_clear_btn.setProperty("variant", "ghost")
        self.roi_erase_clear_btn.setProperty("compact", "true")
        self.roi_erase_clear_btn.setToolTip("清空所有去除范围，恢复被去掉的检测框")
        self.roi_erase_clear_btn.clicked.connect(self._on_roi_erase_clear_clicked)
        roi_row.addWidget(self.roi_erase_clear_btn)

        # 两个计数（「检测框: N」「去除范围: N」）在状态条上，
        # 这里只留四个按钮 —— 150% 缩放下这一行的宽度刚好够四个按钮。
        roi_row.addStretch()
        control_layout.addLayout(roi_row)

        # 视频进度条（可拖动）
        self.video_slider = QSlider(Qt.Horizontal)
        self.video_slider.setVisible(False)
        self.video_slider.setMinimum(0)
        # 固定量程（千分比）：进度比例 = value / 最大值。
        # 固定量程的好处是换视频不用换量程，滑块和百分比条同源。
        self.video_slider.setMaximum(VIDEO_SLIDER_RANGE)
        self.video_slider.setValue(0)
        self.video_slider.sliderPressed.connect(self._on_slider_pressed)
        self.video_slider.sliderReleased.connect(self._on_slider_released)
        self.video_slider.valueChanged.connect(self._on_slider_value_changed)

        # 视频时间标签
        self.video_time_label = QLabel("00:00 / 00:00")
        self.video_time_label.setProperty("role", "caption")
        self.video_time_label.setVisible(False)
        # 固定最小宽度：否则时间从 "00:12" 变成 "01:02:33" 时标签会变宽，
        # 挤得滑块不停改变宽度（播放时抖一下）。
        _fm = QFontMetrics(self.video_time_label.font())
        self.video_time_label.setMinimumWidth(
            _fm.horizontalAdvance('00:00:00 / 00:00:00') + 6)

        # 视频进度区域（滑块 + 时间 + 百分比条）
        #
        # 滑块与百分比条放在**同一列**（网格布局），列宽相同、左边缘对齐；
        # 百分比条右侧再让出一个手柄宽度 —— 因为 Qt 滑块手柄的行程
        # 比滑槽短一个手柄宽，滑块已填充部分最远只能到"滑槽右端 - 手柄宽"。
        # 这样两条进度条的填充终点落在同一像素上，看上去就是同一条进度。
        video_progress_layout = QGridLayout()
        video_progress_layout.setContentsMargins(0, 0, 0, 0)
        video_progress_layout.setHorizontalSpacing(5)
        video_progress_layout.setVerticalSpacing(4)
        video_progress_layout.setColumnStretch(0, 1)
        video_progress_layout.addWidget(self.video_slider, 0, 0)
        video_progress_layout.addWidget(self.video_time_label, 0, 1)

        # 进度条（百分比）
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        bar_host = QWidget()
        bar_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        bar_host_layout = QHBoxLayout(bar_host)
        bar_host_layout.setContentsMargins(
            0, 0, scale_px(BASE_METRICS['slider_w']), 0)
        bar_host_layout.setSpacing(0)
        bar_host_layout.addWidget(self.progress_bar)
        video_progress_layout.addWidget(bar_host, 1, 0)
        control_layout.addLayout(video_progress_layout)

        # 控制面板外面套一层**滚动区域**：分隔条往下拖时控制面板会变矮，
        # 内容装不下就出滚动条，而不是被裁掉一半（"组件超出框"）。
        ctrl_scroll = QScrollArea()
        ctrl_scroll.setWidgetResizable(True)
        ctrl_scroll.setFrameShape(QScrollArea.NoFrame)
        ctrl_scroll.setObjectName("controlScroll")
        ctrl_scroll.setWidget(control_panel)

        # 控制面板放进横向分隔条的下半区
        self.left_splitter.addWidget(ctrl_scroll)
        layout.addWidget(self.left_splitter)

        # 初始比例：画面占大头，控制面板按自身内容高度
        # （控制面板内容多，sizeHint 高度大；给它固定高度，
        #   画面区就能把窗口里剩下的空间全吃掉）
        #
        # 第二十六轮修的 bug：默认打开界面时**视频百分比进度条显示不全**，
        # 原因是控制面板的默认高度按"没打开视频"算的 —— 滑块/时间标签/
        # 百分比条没打开视频时是隐藏的，Qt 的 sizeHint 不计隐藏控件；
        # 一打开视频，进度区就长出来把面板撑高，超出可视高度。
        #
        # 真正的"量一次"必须等界面**显示出来**之后做：构建期控件还没被
        # polish，隐藏→显示不会触发布局重算。这里先按 320 px 起步，
        # 再由 _reserve_control_panel_height() 在首次显示后修正。
        ctrl_h = scale_px(320)
        # 控制面板允许被拖矮（矮了就出滚动条），但不许被拖没
        ctrl_scroll.setMinimumHeight(scale_px(90))
        self.left_splitter.setStretchFactor(0, 1)
        self.left_splitter.setStretchFactor(1, 0)
        self.left_splitter.setSizes([scale_px(760), ctrl_h])

        # 记住控制面板（全屏时要把它藏起来，见 ViewOpsMixin）
        self.control_panel = control_panel
        # 记住滚动区域 —— 全屏时藏的是它（连着面板一起消失）
        self.control_scroll = ctrl_scroll

        return widget

    def _reserve_control_panel_height(self):
        """把"控制面板全部内容都在"的高度钉成最小高度（**首次显示后**调用）

        第二十六轮修的 bug：默认打开界面时，视频百分比进度条显示不全，
        得往下滚动才能找到。原因是控制面板的默认高度按"没打开视频"算的 ——
        滑块 / 时间标签 / 百分比条在没打开视频时是隐藏的，Qt 的 sizeHint
        不计隐藏控件，于是面板被"量矮"了；一打开视频，进度区就长出来
        把面板撑高，超出可视高度，进度条被挤到折叠线以下。

        这里把进度区临时显示出来量一次**真实**高度，钉成面板的最小高度：
        之后无论进度区显不显示，面板都按这个高度申请空间，
        默认打开即可完整显示，不需要滚动去找。

        必须在界面**显示出来之后**调用：构建期控件还没被 polish，
        隐藏→显示不会触发布局重算，量出来的仍是旧高度。
        """
        panel = getattr(self, 'control_panel', None)
        scroll = getattr(self, 'control_scroll', None)
        if panel is None or scroll is None:
            return
        widgets = (getattr(self, 'video_slider', None),
                   getattr(self, 'video_time_label', None),
                   getattr(self, 'progress_bar', None))
        widgets = [w for w in widgets if w is not None]
        was_visible = [w.isVisible() for w in widgets]
        for w in widgets:
            w.setVisible(True)
        layout = panel.layout()
        if layout is not None:
            layout.invalidate()
        try:
            full_h = int(panel.sizeHint().height())
        except Exception:
            full_h = 0
        finally:
            for w, vis in zip(widgets, was_visible):
                w.setVisible(vis)
            if layout is not None:
                layout.invalidate()
        if full_h <= 0:
            return
        full_h = max(scale_px(120), min(full_h, scale_px(360)))
        panel.setMinimumHeight(full_h)
        # 让分隔条按新的最小高度重新分配（画面区吃掉剩下的空间）
        try:
            sizes = self.left_splitter.sizes()
            if len(sizes) == 2:
                total = sizes[0] + sizes[1]
                video_h = max(scale_px(200), total - full_h)
                self.left_splitter.setSizes([video_h, full_h])
        except Exception:
            pass

    @staticmethod
    def _wrap_in_scroll(content):
        """把一整页内容放进滚动区域

        页面内容比窗口高时，Qt 会把靠下的控件挤到边框外面（看不见、点不到）。
        放进滚动区域后，内容再高也只是多一条滚动条，任何屏幕高度下
        所有栏目都能访问。
        """
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setWidget(content)
        return scroll

    def _create_right_panel(self):
        """创建右侧信息显示区"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(8)

        # 创建选项卡
        # 选项卡样式统一由 UI/style.py 的 macOS 风格样式表提供
        self.tab_widget = QTabWidget()
        self.tab_widget.setDocumentMode(True)
        self.tab_widget.setMovable(False)
        # 8 个页签必须**一次全排开**：既不出省略号，也不出左右滚动箭头
        # （箭头会把页签挤成两个字符，看不出是哪个功能）。
        tab_bar = self.tab_widget.tabBar()
        tab_bar.setExpanding(True)
        tab_bar.setElideMode(Qt.ElideNone)
        tab_bar.setUsesScrollButtons(False)

        # 选项卡1：检测结果（包含船舶信息和相机参数）
        tab_result = self._create_result_tab()
        self.tab_widget.addTab(tab_result, "检测结果")

        # 选项卡2：误差修正详情
        tab_error = self._create_error_tab()
        # 误差改正页的内容有最小高度，缩放到 125%/150% 时会超出边框，
        # 放进滚动区域就不会有控件被切掉。
        self.tab_widget.addTab(self._wrap_in_scroll(tab_error), "误差改正")

        # 选项卡3：增强功能控制
        tab_features = self._create_features_tab()
        self.tab_widget.addTab(tab_features, "增强功能")

        # 选项卡4：测量历史
        tab_history = self._create_history_tab()
        self.tab_widget.addTab(self._wrap_in_scroll(tab_history), "测量记录")

        # 选项卡5：数据库查询
        tab_database = self._create_database_tab()
        self.tab_widget.addTab(self._wrap_in_scroll(tab_database), "数据库查询")

        # 选项卡6：精度统计（独立功能栏）
        self.stats_panel = AccuracyStatsPanel(db_manager=self.db_manager)
        # 统计页里有 5 张图表 + 一张 11 列的样本表，最小宽度远大于侧栏；
        # 不放进滚动区域的话，这一页会把整个窗口的最小宽度顶出去。
        self.tab_widget.addTab(self._wrap_in_scroll(self.stats_panel), "精度统计")

        # 选项卡7：超限预警（桥梁净空阈值 + 预警联系人 + 超高事件）
        self.alert_panel = AlertPanel(db_manager=self.db_manager)
        self.alert_panel.attach_detector(getattr(self, 'detector', None))
        # 这一页顶部有两张配置卡（阈值 / 联系人）+ 一张事件表，
        # 窗口不够高时事件表会被挤出边框（用户反馈的"组件超出框"）。
        # 放进滚动区域后，内容再高也只会多一条滚动条，不会跑出框。
        self.tab_widget.addTab(self._wrap_in_scroll(self.alert_panel), "超限预警")

        # 选项卡8：设置（外观主题 / 运行偏好 / 数据与存储）
        self.settings_panel = SettingsPanel(
            window=self,
            db_manager=self.db_manager,
            detector=getattr(self, 'detector', None),
        )
        self.tab_widget.addTab(self._wrap_in_scroll(self.settings_panel), "设置")

        layout.addWidget(self.tab_widget)

        return widget

    def _create_result_tab(self):
        """创建检测结果选项卡 — 两步流程：先提取图像信息，再用AIS计算距离并检测

        整页放进**滚动区域**：
        原来 6 张卡片直接堆在固定高度里，窗口不够高时 Qt 会把下面几张
        压扁甚至遮住（"手动参数修正"这一栏首当其冲），用户根本点不到。
        滚动条兜底之后，任何屏幕高度下所有栏目都能访问。
        """
        tab = QWidget()
        outer = QVBoxLayout(tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(8)

        # 框一：图像信息提取区
        info_card = self._create_image_info_card()
        layout.addWidget(info_card)

        # 框二：手动参数修正区 (插入的新模块)
        manual_card = self._create_manual_input_card()
        layout.addWidget(manual_card)

        # 框三：AIS距离计算区
        ais_card = self._create_ais_distance_card()
        layout.addWidget(ais_card)

        # ── 新增加的检测触发按钮 ──
        #
        # 用途直接写进按钮标题（交付要求"组件后面标注（图片检测需点击该按钮）"），
        # 不再另起一行说明文字 —— 下方提示一律不给。
        self.main_measure_btn = QPushButton(
            "执行综合测量与高度计算（图片检测需点击该按钮）")
        self.main_measure_btn.setMinimumHeight(scale_px(45))
        self.main_measure_btn.clicked.connect(self._on_main_measure_clicked)
        layout.addWidget(self.main_measure_btn)

        # 硬件接口控制卡片（保留）
        hardware_card = self._create_hardware_control_card()
        layout.addWidget(hardware_card)

        # 船舶检测结果卡片
        ships_card = self._create_ships_result_card()
        layout.addWidget(ships_card, 1)

        scroll.setWidget(content)
        outer.addWidget(scroll)
        return tab

    # ── 框一：图像信息提取 ──────────────────────────────────────────────
    def _create_image_info_card(self):
        """框一：显示从图片中自动提取的相机参数与拍摄时间"""
        group = QGroupBox("① 图像信息提取")
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # 每一行放两组「标签 + 数值」，一共 4 列。
        #
        # 原来是一行塞四组（8 列），横向永远不够：字号一放大，
        # "物理焦距(mm):" 这类中文标签就被裁掉半截。改成两列一行后，
        # 界面放大时是"往下长"而不是"往右挤"，任何缩放档位都不会截字。
        def make_pair(key, col, row):
            lbl = QLabel(key + ":")
            lbl.setProperty("role", "secondary")
            val = QLabel("--")
            val.setProperty("role", "accent")
            layout.addWidget(lbl, row, col * 2)
            layout.addWidget(val, row, col * 2 + 1)
            return val

        self.camera_params = {}
        # 行 0：物理焦距 / 视场角
        self.camera_params["物理焦距"] = make_pair("物理焦距(mm)", 0, 0)
        self.camera_params["视场角"]   = make_pair("视场角度(°)",  1, 0)
        # 行 1：放大倍数 / 拍摄时间
        self.camera_params["放大倍数"] = make_pair("放大(×)",      0, 1)

        lbl_t = QLabel("拍摄时间:")
        lbl_t.setProperty("role", "secondary")
        self.img_timestamp_label = QLabel("--")
        self.img_timestamp_label.setProperty("role", "warning")
        layout.addWidget(lbl_t, 1, 2)
        layout.addWidget(self.img_timestamp_label, 1, 3)

        # 行 2：云台水平角 / 分辨率
        self.camera_params["云台水平角"] = make_pair("云台水平角(°)", 0, 2)
        # 移除让用户困惑的“像素焦距”内部变量显示，将分辨率占位前移
        self.camera_params["图像分辨率"] = make_pair("分辨率",        1, 2)

        # 行 3：参数状态 / 距离
        lbl_s = QLabel("参数状态:")
        lbl_s.setProperty("role", "secondary")
        self.camera_params["参数状态"] = QLabel("--")
        self.camera_params["参数状态"].setProperty("role", "accent")
        layout.addWidget(lbl_s, 3, 0)
        layout.addWidget(self.camera_params["参数状态"], 3, 1)

        lbl_d = QLabel("距离:")
        lbl_d.setProperty("role", "secondary")
        self.laser_distance_label = QLabel(self._format_distance(self.distance_m))
        self.laser_distance_label.setProperty("role", "success")
        layout.addWidget(lbl_d, 3, 2)
        layout.addWidget(self.laser_distance_label, 3, 3)

        # 标签列按内容自适应，数值列吃掉剩余宽度
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)

        return group

    # ── 框二：手动参数修正 ──────────────────────────────────────────────
    def _create_manual_input_card(self):
        """框二：手动修正参数，用于备选方案或OCR纠错"""
        group = QGroupBox("② 手动参数修正/输入 (可选)")
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # 启用开关
        self.manual_override_checkbox = QCheckBox("启用手动修正 (勾选后将覆盖图像提取结果)")
        self.manual_override_checkbox.toggled.connect(self._on_manual_override_toggled)
        layout.addWidget(self.manual_override_checkbox, 0, 0, 1, 4)

        self.manual_input_widgets = {}
        #: 用户**亲手改过**的字段（key 集合）。
        #: OCR 每帧都会回填参数，这些字段不能被自动覆盖 ——
        #: 否则用户手输的距离会被下一帧的 OCR 结果冲掉。
        self._manual_dirty_keys = set()

        def add_entry(name, key, row, col, placeholder=""):
            lbl = QLabel(name + ":")
            lbl.setProperty("role", "secondary")
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.setEnabled(False)
            # textEdited 只在**用户输入**时触发（程序 setText 不触发），
            # 正好用来区分"用户填的"和"自动回填的"。
            edit.textEdited.connect(
                lambda _text, k=key: self._on_manual_widget_edited(k))
            layout.addWidget(lbl, row, col * 2)
            layout.addWidget(edit, row, col * 2 + 1)
            self.manual_input_widgets[key] = edit

        # 每行只放 2 组（标签 + 输入框），这样即使放大到 150%
        # 标签文字也不会被挤掉 —— 3 组一行在窄面板里必然截断。
        add_entry("物理距离", "laser_distance", 1, 0, "m")
        add_entry("视场角", "fov_w_deg", 1, 1, "deg")

        add_entry("放大倍数", "zoom_ratio", 2, 0, "1.0")
        add_entry("物理焦距", "f_mm", 2, 1, "mm")

        add_entry("拍摄时间", "timestamp", 3, 0, "2024-03-25 10:00:00")
        add_entry("水平/俯仰", "pan_deg", 3, 1, "deg")

        add_entry("分辨率", "resolution", 4, 0, "1280x1024")

        # 列宽：输入框吸收多余宽度，标签保持自身 sizeHint
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)

        # ── 确定按钮 ──
        self.apply_manual_button = QPushButton("应用手动修正参数")
        self.apply_manual_button.setProperty("variant", "secondary")
        self.apply_manual_button.setEnabled(False)
        self.apply_manual_button.clicked.connect(self._on_manual_param_changed)
        layout.addWidget(self.apply_manual_button, 5, 0, 1, 4)

        return group

    def _on_manual_override_toggled(self, checked):
        """开关手动修正模式"""
        if not hasattr(self, 'manual_input_widgets'): return
        for edit in self.manual_input_widgets.values():
            edit.setEnabled(checked)
        self.apply_manual_button.setEnabled(checked)

        if hasattr(self, 'camera_params') and '参数状态' in self.camera_params:
            if checked:
                self.camera_params['参数状态'].setText("已开启手动")
                self.camera_params['参数状态'].setProperty("role", "warning")
            else:
                self.camera_params['参数状态'].setText("已识别" if getattr(self, 'current_image_path', None) else "--")
                self.camera_params['参数状态'].setProperty("role", "accent")

        if not checked:
            # 1. 取消勾选时，强制清空所有手动输入框的文本
            if hasattr(self, 'manual_input_widgets'):
                for edit in self.manual_input_widgets.values():
                    edit.clear()

            # 2. 清空内部手动参数缓存，并同步到视频线程
            self.manual_params = {}
            self._manual_dirty_keys.clear()
            if hasattr(self, 'video_thread') and self.video_thread:
                self.video_thread.update_manual_params({})

            # 3. 立即恢复界面显示为自动识别出的 OCR 结果
            # 优先使用提取出的参数包，如果没有，使用备份的视频参数
            params = getattr(self, '_extracted_params', {}) or getattr(self, '_cached_video_params', {}) or {}
            self.update_camera_params(params)

    def _on_manual_widget_edited(self, key: str) -> None:
        """
        用户亲手改了某个输入框

        做两件事：
        1. 把该字段标记为"手工值"，之后的 OCR 回填不再覆盖它；
        2. 立刻把当前手动参数同步给视频线程 —— 不必等用户点
           「应用手动修正参数」，视频里的测量就能用上手填的距离。
        """
        self._manual_dirty_keys.add(key)
        if not getattr(self, 'manual_override_checkbox', None):
            return
        if not self.manual_override_checkbox.isChecked():
            return
        try:
            m_params = self._parse_manual_widgets()
        except Exception:
            return
        self.manual_params = m_params
        thread = getattr(self, 'video_thread', None)
        if thread:
            try:
                thread.update_manual_params(self._edited_params(m_params))
            except Exception:
                pass

    def _edited_params(self, params):
        # OCR 自动回填的字段只供查看，不得因用户改了另一个值而被锁定。
        keys = set(self._manual_dirty_keys)
        for field, aliases in (('pan_deg', ['tilt_deg']), ('resolution', ['W_img', 'H_img']),
                               ('zoom_ratio', ['zoom_current', 'zoom_max'])):
            if field in keys:
                keys.update(aliases)
        return {k: v for k, v in params.items() if k in keys}

    def _parse_manual_widgets(self) -> Dict:
        """
        解析手动输入框里的文字 → 参数字典

        只读输入框当前内容，不依赖"用户点过应用按钮"，
        因此测量前随时能拿到用户刚填的距离。

        :return: 参数字典（空框对应 None）
        """
        m_params: Dict = {}
        for k, w in getattr(self, 'manual_input_widgets', {}).items():
            val = w.text().strip()
            if not val:
                # 如果用户主动清空了某个已经被自动填充的参数，我们要显式把它置为 None，
                # 防止下方的 fake_params 再次从历史缓存继承这个值，导致其他参数的起效被屏蔽。
                m_params[k] = None
                # 特殊情况连带清空
                if k == 'pan_deg': m_params['tilt_deg'] = None
                if k == 'zoom_ratio':
                    m_params['zoom_current'] = None
                    m_params['zoom_max'] = None
                continue
            if k == 'timestamp': m_params[k] = val
            elif k == 'pan_deg' and '/' in val:
                # 特殊处理 "307.840/-0.640" 这种格式
                pts = val.split('/')
                try:
                    m_params['pan_deg'] = float(pts[0].strip())
                    if len(pts) > 1:
                        m_params['tilt_deg'] = float(pts[1].strip())
                except:
                    pass
            elif k == 'zoom_ratio' and '/' in val:
                # 处理 "8.26/10.00/1.0" 这种格式
                pts = val.split('/')
                try:
                    m_params['zoom_current'] = float(pts[0].strip())
                    if len(pts) > 1: m_params['zoom_max'] = float(pts[1].strip())
                    if len(pts) > 2: m_params['zoom_ratio'] = float(pts[2].strip())
                    else: m_params['zoom_ratio'] = 1.0 # 默认倍数
                except: pass
            elif k == 'resolution':
                if 'x' in val.lower():
                    pts = val.lower().split('x')
                    m_params['W_img'], m_params['H_img'] = int(pts[0]), int(pts[1])
            else:
                try:
                    m_params[k] = float(val)
                except:
                    pass
        for key, value in self._edited_params(m_params).items():
            if isinstance(value, (int, float)) and not np.isfinite(value):
                raise ValueError('输入参数必须为有限数字')
            if value is not None and key in ('laser_distance', 'f_mm', 'fov_w_deg', 'W_img', 'H_img', 'zoom_ratio'):
                if value <= 0 or (key == 'fov_w_deg' and value >= 180):
                    raise ValueError('距离、焦距、倍率和分辨率必须为正，视场角应在 0 到 180 度之间')
        return m_params

    def current_manual_params(self) -> Dict:
        """
        当前生效的手动参数

        勾选了"启用手动修正"时以**输入框里的文字**为准（用户可能填完
        还没点「应用手动修正参数」）；没勾选则用已应用的缓存。
        """
        if not getattr(self, 'manual_override_checkbox', None):
            return {}
        if not self.manual_override_checkbox.isChecked():
            return {}
        try:
            return self._parse_manual_widgets()
        except Exception:
            return dict(getattr(self, 'manual_params', {}) or {})

    def _on_manual_param_changed(self):
        """手动输入框内容变化回调"""
        if not hasattr(self, 'manual_override_checkbox') or not self.manual_override_checkbox.isChecked():
            return
        try:
            m_params = self._parse_manual_widgets()

            # 1. 更新内部手动参数缓存
            self.manual_params = m_params
            if hasattr(self, 'video_thread') and self.video_thread:
                self.video_thread.update_manual_params(self._edited_params(m_params))

            # 将手动参数与当前提取的参数合并，构建完整的“虚假”参数包
            fake_params = (getattr(self, '_extracted_params', {}) or {}).copy()
            fake_params.update(m_params)
            # 强制标记为 valid 以便UI逻辑使用
            fake_params['valid'] = True

            # 2. 手动执行主UI参数显示更新
            self.update_camera_params(fake_params)

            if 'timestamp' in self._manual_dirty_keys:
                self.img_timestamp_label.setText(m_params.get('timestamp') or '--')
                self._auto_update_ais_distance()
            # 和综合测量走同一条链路，避免沿用上一次的距离、改正量和预警。
            if getattr(self, '_image_measurement_active', False):
                self._refresh_current_detection()
            elif self.video_thread and self.video_thread.isRunning():
                self.video_thread.request_detect()

            # 5. 按钮成功的视觉反馈
            if hasattr(self, 'apply_manual_button'):
                self.apply_manual_button.setText("√ 已应用修正")
                QTimer.singleShot(1500, lambda: (
                    self.apply_manual_button.setText("应用手动修正参数"),
                ))
        except Exception as e:
            QMessageBox.warning(self, "应用失败", f"参数解析错误: {e}")

    def _create_ais_distance_card(self):
        """框三：加载AIS数据、输入MMSI、按时间匹配插值计算距离，然后触发完整检测"""
        group = QGroupBox("③ AIS距离提取（MMSI追踪）")
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        # 布局原则：**一行只放一个字段**。
        # 之前把「标签 + 路径框 + 两个按钮 + 状态标签」全塞在同一行，
        # 放大到 125%/150% 时整张卡片会横向溢出，标签文字被裁掉半截。
        # 改成每行一个字段后，最宽的一行也只有「标签 + 输入框 + 一个按钮」，
        # 在任何缩放比例下都不会挤爆。

        # ── 第一行：数据文件选择 + 浏览 + 加载数据（同一行）────────
        #
        # 第二十轮交付："把【浏览】按钮与【AIS 数据文件输入框】、
        # 【加载数据】按钮放在同一行"。原来「浏览」独占第 0 行末尾、
        # 「加载数据」在第 1 行开头，卡片被撑成四行高。
        layout.addWidget(QLabel("AIS数据文件:"), 0, 0)
        self.ais_csv_edit = QLineEdit()
        self.ais_csv_edit.setPlaceholderText("选择或拖入 .csv 数据文件")
        # 路径**不写死**：交付到别的电脑时，项目 data/ 目录里的文件并不存在，
        # 预填一个失效路径只会让人以为"是不是坏了"。
        # 交付要求"启动时不要直接给出 AIS 路径"——所以这里**留空**，
        # 由用户自己浏览/拖入；上次用过的文件只用来决定"浏览"对话框的
        # 初始目录，不会自动加载、也不会出现在路径框里。
        layout.addWidget(self.ais_csv_edit, 0, 1)

        # 按钮：不要写死 setMinimumWidth —— 写死的值一旦小于文字实际需要的宽度，
        # 布局就会从按钮里"抠"出宽度，文字被裁掉半截。
        # 这里让它按内容自适应，宽度不够时优先压缩文件路径框。
        self.ais_browse_btn = QPushButton("浏览")
        self.ais_browse_btn.setProperty("variant", "secondary")
        self.ais_browse_btn.clicked.connect(self._ais_browse_file)
        layout.addWidget(self.ais_browse_btn, 0, 2)

        self.ais_load_btn = QPushButton("加载数据")
        self.ais_load_btn.setProperty("variant", "secondary")
        self.ais_load_btn.clicked.connect(self._ais_load_data)
        layout.addWidget(self.ais_load_btn, 0, 3)

        # ── 第二行：AIS 数据加载状态 ──
        #
        # 状态提示**独占一行**（横跨后三列）：这里会显示"AIS数据加载成功"
        # 或带绝对路径的错误信息，挤到按钮旁边会被按钮挤没/被裁掉半截。
        self.ais_load_status = QLabel("")
        self.ais_load_status.setWordWrap(True)
        # 自动换行的 QLabel，其 minimumSizeHint 是"整段文字不换行"的宽度。
        # 这段提示里有绝对路径，宽度会到 800px 以上，把整张卡片撑出框。
        # 给一个明确的最小宽度，让它按实际宽度折行。
        self.ais_load_status.setMinimumWidth(scale_px(80))
        layout.addWidget(self.ais_load_status, 1, 0, 1, 4)

        # ── 第三行：MMSI + 确认目标并同步（同一行）────────────────
        layout.addWidget(QLabel("船号(MMSI):"), 2, 0)
        self.ais_mmsi_edit = QLineEdit()
        self.ais_mmsi_edit.setPlaceholderText("输入目标船MMSI")
        # 用最小宽度而不是固定宽度：面板变窄时输入框自己让位给标签，
        # 标签永远不会被挤掉。
        self.ais_mmsi_edit.setMinimumWidth(scale_px(120))
        self.ais_mmsi_edit.textChanged.connect(self._on_mmsi_input_changed)
        layout.addWidget(self.ais_mmsi_edit, 2, 1)

        self.ais_detect_btn = QPushButton("确认目标并同步")
        self.ais_detect_btn.setProperty("compact", "true")
        self.ais_detect_btn.clicked.connect(self._compute_ais_and_detect)
        layout.addWidget(self.ais_detect_btn, 2, 2)

        # ── 第四行：MMSI 验证状态 + 结果 / 错误状态 ───────────────
        #
        # 「目标在库中 / 不在库」和「距离：XXX …」这两条提示**必须同处一行**，
        # 横向并排：MMSI 状态放在标签列（窄，文字短），
        # 结果提示横跨后三列（宽）。
        #
        # 两个提示都**不换行**：交付要求"注意显示信息不要分行"。
        # 结果提示用 ElidedLabel —— 放不下时从**尾部**截成省略号，
        # 但前面的 ✅ 图标和"距离: xxx m"始终看得见，完整内容进 tooltip。
        # 普通 QLabel 在这里会把整行撑宽，把卡片顶出面板。
        self.ais_mmsi_status = QLabel("等待输入...")
        self.ais_mmsi_status.setWordWrap(False)
        self.ais_mmsi_status.setMinimumWidth(scale_px(80))
        layout.addWidget(self.ais_mmsi_status, 3, 0)

        self.ais_result_label = ElidedLabel("")
        layout.addWidget(self.ais_result_label, 3, 1, 1, 3)

        # 设置列伸缩：路径框 / 状态文字吸收多余宽度，标签与按钮保持内容宽度
        layout.setColumnStretch(1, 1)

        # 内部状态存储
        self._ais_reader = None
        # **不再在启动时自动加载任何数据文件**：
        # 默认路径在别的电脑上不存在，硬加载只会得到一个"看起来有数据、
        # 其实是空的"的界面。AIS 数据一律由用户点「加载数据」显式导入。
        #
        # 启动提示也**不给出任何路径**：别人的电脑上那个路径不一定存在，
        # 写出来反而像"在提示你缺文件"。用户点「加载数据」自己选文件即可。
        self.ais_load_status.setText("未加载 AIS 数据，请点「加载数据」手动导入 CSV")

        return group

    def _create_hardware_control_card(self):
        """创建硬件接口控制卡片"""
        group = QGroupBox("硬件接口")
        # 交付要求：这一栏**只保留一行**四个开关，不再显示"接口层已就绪 /
        # 真实串口待接入"之类的说明文字（既占地方，也容易被当成故障提示）。
        # 驱动的接入状态改由"启用硬件接口"开关本身表达。
        layout = QGridLayout(group)
        layout.setContentsMargins(10, 15, 10, 10)
        layout.setSpacing(6)

        # 硬件使能开关 + 三个子设备开关：**全部放在同一行**。
        #
        # 原来开关占第 0 行、三个子开关占第 1 行，卡片凭空多出一行高度；
        # 交付要求"启用硬件接口和激光、云台、相机等在同一行（节省空间）"，
        # 这里把四个开关并到第 0 行，说明文字压成下面一行小字。
        self.hardware_enable_checkbox = QCheckBox("启用硬件接口")
        self.hardware_enable_checkbox.stateChanged.connect(self._on_hardware_enable_changed)
        layout.addWidget(self.hardware_enable_checkbox, 0, 0)

        # 激光测距仪
        self.hardware_laser_checkbox = QCheckBox("激光")
        self.hardware_laser_checkbox.setEnabled(False)
        self.hardware_laser_checkbox.stateChanged.connect(self._on_hardware_checkbox_changed)
        layout.addWidget(self.hardware_laser_checkbox, 0, 1)

        # 云台控制
        self.hardware_ptz_checkbox = QCheckBox("云台")
        self.hardware_ptz_checkbox.setEnabled(False)
        self.hardware_ptz_checkbox.stateChanged.connect(self._on_hardware_checkbox_changed)
        layout.addWidget(self.hardware_ptz_checkbox, 0, 2)

        # 相机参数
        self.hardware_camera_checkbox = QCheckBox("相机")
        self.hardware_camera_checkbox.setEnabled(False)
        self.hardware_camera_checkbox.stateChanged.connect(self._on_hardware_checkbox_changed)
        layout.addWidget(self.hardware_camera_checkbox, 0, 3)

        # 右边留白：四个开关靠左，剩余宽度不拉伸任何控件
        layout.setColumnStretch(4, 1)

        # ===== 硬件参数配置区域（默认隐藏）=====
        self.hardware_config_widget = QWidget()
        config_layout = QGridLayout(self.hardware_config_widget)
        config_layout.setContentsMargins(0, 5, 0, 0)
        config_layout.setSpacing(6)

        # 激光测距仪配置
        laser_config_label = QLabel("激光配置:")
        config_layout.addWidget(laser_config_label, 0, 0)

        self.hardware_laser_interface_combo = QComboBox()
        self.hardware_laser_interface_combo.addItems(["串口", "网络", "模拟"])
        self.hardware_laser_interface_combo.setFixedWidth(scale_px(100))
        config_layout.addWidget(self.hardware_laser_interface_combo, 0, 1)

        self.hardware_laser_port_edit = QLineEdit()
        self.hardware_laser_port_edit.setPlaceholderText("COM1")
        self.hardware_laser_port_edit.setFixedWidth(scale_px(120))
        config_layout.addWidget(self.hardware_laser_port_edit, 0, 2)

        self.hardware_laser_baudrate_combo = QComboBox()
        self.hardware_laser_baudrate_combo.addItems(["9600", "19200", "38400", "57600", "115200"])
        self.hardware_laser_baudrate_combo.setCurrentText("9600")
        self.hardware_laser_baudrate_combo.setFixedWidth(scale_px(100))
        config_layout.addWidget(self.hardware_laser_baudrate_combo, 0, 3)

        self.hardware_laser_ip_edit = QLineEdit()
        self.hardware_laser_ip_edit.setPlaceholderText("192.168.1.100")
        self.hardware_laser_ip_edit.setFixedWidth(scale_px(140))
        self.hardware_laser_ip_edit.hide()
        config_layout.addWidget(self.hardware_laser_ip_edit, 0, 4)

        self.hardware_laser_netport_edit = QLineEdit()
        self.hardware_laser_netport_edit.setPlaceholderText("端口")
        self.hardware_laser_netport_edit.setFixedWidth(scale_px(80))
        self.hardware_laser_netport_edit.hide()
        config_layout.addWidget(self.hardware_laser_netport_edit, 0, 5)

        # 云台控制器配置
        ptz_config_label = QLabel("云台配置:")
        config_layout.addWidget(ptz_config_label, 1, 0)

        self.hardware_ptz_interface_combo = QComboBox()
        self.hardware_ptz_interface_combo.addItems(["串口", "网络", "模拟"])
        self.hardware_ptz_interface_combo.setFixedWidth(scale_px(100))
        config_layout.addWidget(self.hardware_ptz_interface_combo, 1, 1)

        self.hardware_ptz_port_edit = QLineEdit()
        self.hardware_ptz_port_edit.setPlaceholderText("COM2")
        self.hardware_ptz_port_edit.setFixedWidth(scale_px(120))
        config_layout.addWidget(self.hardware_ptz_port_edit, 1, 2)

        self.hardware_ptz_baudrate_combo = QComboBox()
        self.hardware_ptz_baudrate_combo.addItems(["2400", "4800", "9600", "19200", "38400"])
        self.hardware_ptz_baudrate_combo.setCurrentText("2400")
        self.hardware_ptz_baudrate_combo.setFixedWidth(scale_px(100))
        config_layout.addWidget(self.hardware_ptz_baudrate_combo, 1, 3)

        self.hardware_ptz_ip_edit = QLineEdit()
        self.hardware_ptz_ip_edit.setPlaceholderText("192.168.1.101")
        self.hardware_ptz_ip_edit.setFixedWidth(scale_px(140))
        self.hardware_ptz_ip_edit.hide()
        config_layout.addWidget(self.hardware_ptz_ip_edit, 1, 4)

        self.hardware_ptz_netport_edit = QLineEdit()
        self.hardware_ptz_netport_edit.setPlaceholderText("端口")
        self.hardware_ptz_netport_edit.setFixedWidth(scale_px(80))
        self.hardware_ptz_netport_edit.hide()
        config_layout.addWidget(self.hardware_ptz_netport_edit, 1, 5)

        # 相机配置
        camera_config_label = QLabel("相机配置:")
        config_layout.addWidget(camera_config_label, 2, 0)

        self.hardware_camera_interface_combo = QComboBox()
        self.hardware_camera_interface_combo.addItems(["USB", "GigE", "模拟"])
        self.hardware_camera_interface_combo.setFixedWidth(scale_px(100))
        config_layout.addWidget(self.hardware_camera_interface_combo, 2, 1)

        self.hardware_camera_ip_edit = QLineEdit()
        self.hardware_camera_ip_edit.setPlaceholderText("192.168.1.100")
        self.hardware_camera_ip_edit.setFixedWidth(scale_px(140))
        self.hardware_camera_ip_edit.hide()
        config_layout.addWidget(self.hardware_camera_ip_edit, 2, 2)

        self.hardware_camera_id_combo = QComboBox()
        self.hardware_camera_id_combo.addItems(["0", "1", "2", "3"])
        self.hardware_camera_id_combo.setFixedWidth(scale_px(80))
        self.hardware_camera_id_combo.setToolTip("USB 相机设备编号")
        config_layout.addWidget(self.hardware_camera_id_combo, 2, 2)

        self.hardware_capture_btn = QPushButton("采集图片")
        self.hardware_capture_btn.setEnabled(False)
        self.hardware_capture_btn.clicked.connect(self._capture_camera_image)
        config_layout.addWidget(self.hardware_capture_btn, 2, 3)

        # 连接按钮
        self.hardware_connect_btn = QPushButton("连接硬件")
        self.hardware_connect_btn.setProperty("variant", "secondary")
        self.hardware_connect_btn.setEnabled(False)
        self.hardware_connect_btn.clicked.connect(self._on_hardware_connect_clicked)
        config_layout.addWidget(self.hardware_connect_btn, 2, 4, 1, 2)

        # 隐藏配置区域
        self.hardware_config_widget.hide()
        layout.addWidget(self.hardware_config_widget, 2, 0, 1, 5)

        # 连接接口类型变化信号
        self.hardware_laser_interface_combo.currentTextChanged.connect(self._on_laser_interface_changed)
        self.hardware_ptz_interface_combo.currentTextChanged.connect(self._on_ptz_interface_changed)
        self.hardware_camera_interface_combo.currentTextChanged.connect(self._on_camera_interface_changed)

        return group

    def _create_ships_result_card(self):
        """创建船舶检测结果卡片"""
        group = QGroupBox("船舶检测结果")

        layout = QVBoxLayout(group)
        layout.setContentsMargins(10, 12, 10, 10)
        layout.setSpacing(6)

        # 船舶检测结果文本（更大）
        self.ships_result_text = QTextEdit()
        self.ships_result_text.setReadOnly(True)
        self.ships_result_text.setMinimumHeight(scale_px(450))  # 调整高度
        # 按控件宽度换行：卡片里的检测结果必须**完整可见**，
        # 不能因为一行太长就出现横向滚动条、还要拖着才能看全。
        self.ships_result_text.setLineWrapMode(QTextEdit.WidgetWidth)
        self.ships_result_text.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff)
        self.ships_result_text.setToolTip(
            "船舶测量参数按「测高结果 / 目标与测距 / 水线检测 / 分割精化」分组展示。")
        self.ships_result_text.setText("等待检测...")
        layout.addWidget(self.ships_result_text)

        return group

    def _create_error_tab(self):
        """创建误差修正选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        # ---- 改正参数（开关 + 姿态改正的远景门限）----
        layout.addWidget(self._create_correction_control_card())

        self.error_panel = ErrorCorrectionPanel()
        self.error_panel.setMinimumHeight(scale_px(420))  # 增大高度
        layout.addWidget(self.error_panel, 1)

        return tab

    # ------------------------------------------------------------------
    def _create_correction_control_card(self):
        """
        误差改正参数卡

        这里暴露的是**真正参与测高**的三件事：

        1. 误差改正总开关（关掉就等于不做任何改正）；
        2. 边缘改正 e1（分割 / 光流精化上下边缘）；
        3. 姿态改正 e2（观测平台姿态变化的几何改正）；
        4. 姿态改正的**远景参考门限**：只有距离 ≥ 该门限的图像才会被选为
           参考帧；还没出现远景图像时改正**延后开始**，界面同步提示。
        """
        group = QGroupBox("改正参数")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(scale_px(12), scale_px(10),
                                  scale_px(12), scale_px(10))
        layout.setSpacing(scale_px(6))

        self.correction_enable_check = QCheckBox("启用误差改正")
        self.correction_enable_check.setChecked(True)
        self.correction_enable_check.setToolTip(
            "关闭后不再做任何改正：高度直接用检测框测得值，\n"
            "数据库里的「改正前 / 改正后」两列会完全相同。")
        self.correction_enable_check.toggled.connect(self._on_correction_options_changed)
        layout.addWidget(self.correction_enable_check)

        self.edge_correction_check = QCheckBox("边缘改正 e1（分割 / 光流精化上下边缘）")
        self.edge_correction_check.setChecked(True)
        self.edge_correction_check.toggled.connect(self._on_correction_options_changed)
        layout.addWidget(self.edge_correction_check)

        self.attitude_correction_check = QCheckBox("姿态改正 e2（观测平台姿态变化）")
        self.attitude_correction_check.setChecked(True)
        self.attitude_correction_check.toggled.connect(self._on_correction_options_changed)
        layout.addWidget(self.attitude_correction_check)

        # 远景参考门限
        far_row = QHBoxLayout()
        far_label = QLabel("  姿态改正远景门限:")
        far_label.setProperty("role", "secondary")
        far_row.addWidget(far_label)

        self.far_reference_spin = QSpinBox()
        self.far_reference_spin.setRange(200, 50000)
        self.far_reference_spin.setSingleStep(100)
        self.far_reference_spin.setValue(3000)
        self.far_reference_spin.setSuffix(" m")
        self.far_reference_spin.setToolTip(
            "距离 ≥ 该门限的图像才作为姿态改正的参考帧。\n"
            "尚未出现远景图像时，姿态改正会**等待**并在界面上提示，\n"
            "直到出现远景图像后才开始。")
        self.far_reference_spin.valueChanged.connect(self._on_correction_options_changed)
        far_row.addWidget(self.far_reference_spin)
        far_row.addStretch()
        layout.addLayout(far_row)

        # 状态提示（等待远景 / 改正进行中）
        self.correction_status_label = QLabel("")
        self.correction_status_label.setWordWrap(True)
        self.correction_status_label.setProperty("role", "caption")
        layout.addWidget(self.correction_status_label)

        # ---- 姿态参考图（图片模式的双图流程）----
        #
        # 视频模式：系统自动缓存"第一个距离 > 远景门限（默认 3 km）的帧"作参考图，
        #           不需要用户干预；
        # 图片模式：没有视频流，用户手动指定一张参考图，
        #           界面把参考图与待测图并排显示，并标出两边的匹配点。
        ref_title = QLabel("姿态参考图（图片模式）")
        ref_title.setProperty("role", "secondary")
        layout.addWidget(ref_title)

        ref_row = QHBoxLayout()
        ref_row.setSpacing(6)

        self.load_reference_btn = QPushButton("载入参考图")
        self.load_reference_btn.setToolTip(
            "选择一张远景参考图。\n"
            "载入后参考图以**画中画**叠在画面右下角，里面标出参与\n"
            "姿态改正匹配的角点，方便确认是否真的在匹配。\n"
            "角点检测只在**检测框附近**进行，画面上的 OSD 文字不会被误当成角点。")
        self.load_reference_btn.clicked.connect(self._on_load_attitude_reference)
        ref_row.addWidget(self.load_reference_btn)

        self.clear_reference_btn = QPushButton("清除")
        self.clear_reference_btn.setProperty("variant", "secondary")
        self.clear_reference_btn.setToolTip(
            "清除参考图。清除后不做姿态改正，画中画同时消失。")
        self.clear_reference_btn.clicked.connect(self._on_clear_attitude_reference)
        self.clear_reference_btn.setEnabled(False)
        ref_row.addWidget(self.clear_reference_btn)

        ref_row.addStretch()
        layout.addLayout(ref_row)

        self.reference_status_label = QLabel("")
        self.reference_status_label.setWordWrap(True)
        self.reference_status_label.setProperty("role", "caption")
        layout.addWidget(self.reference_status_label)

        return group

    # ------------------------------------------------------------------
    def _on_correction_options_changed(self, *_args) -> None:
        """把改正参数下发到检测器，并刷新状态提示

        签名带 ``*_args``：``toggled`` / ``valueChanged`` 都会带参数，
        这里统一忽略。
        """
        detector = getattr(self, 'detector', None)
        if detector is None:
            return
        try:
            enable = bool(self.correction_enable_check.isChecked())
            detector.enable_error_correction(enable)
            corrector = getattr(detector, 'height_corrector', None)
            if corrector is not None:
                corrector.enable_edge = bool(self.edge_correction_check.isChecked())
                corrector.enable_ship_attitude = bool(
                    self.attitude_correction_check.isChecked())
                sa = getattr(corrector, 'ship_attitude_corrector', None)
                if sa is not None:
                    new_threshold = float(self.far_reference_spin.value())
                    sa.max_distance_threshold = new_threshold
                    # 门限改了之后，已缓存的远景帧可能不再达标 → 释放掉，
                    # 让视频流重新挑选（图片模式则回到"无参考图片"的提示）
                    try:
                        ref = sa.reference_status()
                        if (ref.get('has_reference')
                                and not ref.get('manual')
                                and sa.reference_distance is not None
                                and float(sa.reference_distance) <= new_threshold):
                            sa.clear_reference_image()
                    except Exception:
                        pass
        except Exception as exc:
            print(f"[误差改正] 应用参数失败: {exc}")
        self._refresh_correction_status()

    def _refresh_correction_status(self) -> None:
        """刷新改正状态提示（等待远景 / 改正进行中 / 无参考图片）"""
        label = getattr(self, 'correction_status_label', None)
        if label is None:
            return
        detector = getattr(self, 'detector', None)
        if detector is None:
            label.setText('')
            return
        try:
            details = detector.get_error_correction_details() or {}
        except Exception:
            details = {}
        if not details.get('overall_enabled'):
            label.setText('误差改正已关闭：高度为检测框直接测得值（未做任何改正）')
        else:
            ref = details.get('attitude_reference') or {}
            status = str(ref.get('status') or '')
            message = str(ref.get('message') or '')
            if status in ('ready', 'ready_near'):
                label.setText(f'✓ {message}')
            elif status == 'no_reference':
                label.setText(f'⚠ {message}（画面已恢复单幅）')
            elif status in ('waiting_far', 'no_candidate'):
                label.setText(f'⏳ {message}')
            else:
                label.setText('姿态改正：等待参考帧')

        # 参考图状态单独一行：告诉用户当前是自动缓存还是手动指定
        ref_label = getattr(self, 'reference_status_label', None)
        if ref_label is not None:
            ref = details.get('attitude_reference') or {}
            status = str(ref.get('status') or '')
            source = str(ref.get('source') or 'auto')
            if status == 'ready' and source == 'manual':
                ref_label.setText('参考图：已手动指定（用于姿态改正的图像匹配）')
            elif status == 'ready':
                ref_label.setText('参考图：已自动缓存首个远景帧')
            elif status == 'no_reference':
                ref_label.setText('参考图：无（图片模式下请手动载入参考图）')
            elif status in ('waiting_far', 'no_candidate'):
                ref_label.setText('参考图：等待视频流中出现远景帧')
            else:
                ref_label.setText('')

        # 清除按钮只在确实有手动参考图时才可用
        clear_btn = getattr(self, 'clear_reference_btn', None)
        if clear_btn is not None:
            try:
                clear_btn.setEnabled(bool(ref.get('manual')))
            except Exception:
                pass

    def _create_features_tab(self):
        """创建增强功能控制选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(12)

        # 使用滚动区域，以便在小屏幕上也能显示完整内容
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        scroll_content = QWidget()
        # 增强功能页内容本来写死 800px 最小宽度，比右侧面板还宽，
        # 结果整页被裁掉右边一截。改成不设死宽度，由内容自适应 + 滚动条兜底。
        scroll_content.setMinimumWidth(scale_px(420))
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(12)

        # 功能控制组 - 超分辨率
        sr_group = QGroupBox("超分辨率重建")
        sr_group.setMinimumHeight(scale_px(160))
        sr_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        sr_layout = QVBoxLayout(sr_group)
        sr_layout.setContentsMargins(12, 12, 12, 12)
        sr_layout.setSpacing(8)

        # 超分辨率 - 拆分成三个独立选项
        self.sr_bicubic_checkbox = QCheckBox("双三次插值 (Bicubic)")
        self.sr_bicubic_checkbox.toggled.connect(lambda: self._toggle_feature_sr())
        sr_layout.addWidget(self.sr_bicubic_checkbox)

        sr_scale_row1 = QHBoxLayout()
        sr_scale_row1.addWidget(QLabel("  倍数:"))
        self.sr_scale_combo = QComboBox()
        self.sr_scale_combo.addItems(["1.5x", "2.0x", "2.5x", "3.0x"])
        self.sr_scale_combo.setCurrentIndex(1)
        self.sr_scale_combo.setEnabled(False)
        self.sr_scale_combo.currentIndexChanged.connect(lambda: self._toggle_feature_sr())
        sr_scale_row1.addWidget(self.sr_scale_combo)
        sr_scale_row1.addStretch()
        sr_layout.addLayout(sr_scale_row1)

        self.sr_lanczos_checkbox = QCheckBox("Lanczos插值")
        self.sr_lanczos_checkbox.toggled.connect(lambda: self._toggle_feature_sr())
        sr_layout.addWidget(self.sr_lanczos_checkbox)

        self.sr_inter_area_checkbox = QCheckBox("区域插值 (Inter Area)")
        self.sr_inter_area_checkbox.toggled.connect(lambda: self._toggle_feature_sr())
        sr_layout.addWidget(self.sr_inter_area_checkbox)

        # 将超分辨率组添加到滚动区域
        scroll_layout.addWidget(sr_group)

        # 功能控制组 - 边缘优化（水线 / 光流）
        optical_group = QGroupBox("边缘优化（水线 / 光流）")
        optical_group.setMinimumHeight(scale_px(160))
        optical_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        optical_layout = QVBoxLayout(optical_group)
        optical_layout.setContentsMargins(12, 12, 12, 12)
        optical_layout.setSpacing(8)

        # 船体水线检测（Canny 船体结构密度塌陷法）
        # 打开后下边缘取"检测到的船-水交界"，关闭则取"分割掩膜底边"。
        self.waterline_checkbox = QCheckBox("船体水线检测")
        self.waterline_checkbox.setChecked(True)
        self.waterline_checkbox.toggled.connect(self._toggle_feature_waterline)
        optical_layout.addWidget(self.waterline_checkbox)

        # 光流法 - 拆分成两个选项
        self.optical_lk_checkbox = QCheckBox("Lucas-Kanade 方法")
        self.optical_lk_checkbox.toggled.connect(self._toggle_feature_optical)
        optical_layout.addWidget(self.optical_lk_checkbox)

        self.optical_farneback_checkbox = QCheckBox("Farneback 方法")
        self.optical_farneback_checkbox.toggled.connect(self._toggle_feature_optical)
        optical_layout.addWidget(self.optical_farneback_checkbox)

        # 将光流法组添加到滚动区域
        scroll_layout.addWidget(optical_group)

        # 功能控制组 - 图像增强
        enhancement_group = QGroupBox("图像增强处理")
        enhancement_group.setMinimumHeight(scale_px(250))
        enhancement_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        enhancement_layout = QVBoxLayout(enhancement_group)
        enhancement_layout.setContentsMargins(12, 12, 12, 12)
        enhancement_layout.setSpacing(8)

        # 图像增强 - 拆分成三个独立选项
        self.enhancement_checkbox = QCheckBox("启用图像增强")
        self.enhancement_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.enhancement_checkbox)

        self.dehaze_checkbox = QCheckBox("  去雾 (Dehaze)")
        self.dehaze_checkbox.setEnabled(False)
        self.dehaze_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.dehaze_checkbox)

        self.denoise_checkbox = QCheckBox("  降噪 (Denoise)")
        self.denoise_checkbox.setEnabled(False)
        self.denoise_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.denoise_checkbox)

        self.sharpen_checkbox = QCheckBox("  锐化 (Sharpen)")
        self.sharpen_checkbox.setEnabled(False)
        self.sharpen_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.sharpen_checkbox)

        self.clahe_checkbox = QCheckBox("  自适应对比度 (CLAHE)")
        self.clahe_checkbox.setEnabled(False)
        self.clahe_checkbox.toggled.connect(lambda: self._toggle_feature_enhancement())
        enhancement_layout.addWidget(self.clahe_checkbox)

        scroll_layout.addWidget(enhancement_group)

        # 功能控制组 - 图像分割（上下边缘精化）
        seg_group = QGroupBox("图像分割精化上下边缘")
        seg_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        seg_layout = QVBoxLayout(seg_group)
        seg_layout.setContentsMargins(12, 12, 12, 12)
        seg_layout.setSpacing(8)

        self.segmentation_checkbox = QCheckBox("启用图像分割（精化上下边缘）")
        self.segmentation_checkbox.setChecked(True)
        self.segmentation_checkbox.setToolTip(
            "使用分割模型对检测框做实例分割，得到精确的上边缘与水线，\n"
            "使测高用的像素高度不再受检测框抖动影响。\n"
            "（卡片宽度有限，完整说明放在这里）"
        )
        self.segmentation_checkbox.toggled.connect(self._toggle_feature_segmentation)
        seg_layout.addWidget(self.segmentation_checkbox)

        # 分割模型选择（只列出 *-seg.pt 权重，与检测模型分开）
        seg_model_row = QHBoxLayout()
        seg_model_row.addWidget(QLabel("  分割模型:"))
        self.segmentation_model_combo = QComboBox()
        self.segmentation_model_combo.setToolTip(
            "扫描 models/ 目录下的 *-seg.pt 分割权重；\n"
            "仓库自带的 yolo11n-seg.pt 为 COCO 预训练模型，可直接使用。"
        )
        self.segmentation_model_combo.currentIndexChanged.connect(
            self._on_segmentation_model_changed
        )
        seg_model_row.addWidget(self.segmentation_model_combo, 1)

        self.segmentation_refresh_btn = QPushButton("刷新")
        self.segmentation_refresh_btn.setProperty("variant", "ghost")
        self.segmentation_refresh_btn.setToolTip("重新扫描 models/ 目录下的分割模型")
        self.segmentation_refresh_btn.clicked.connect(self._refresh_segmentation_model_list)
        seg_model_row.addWidget(self.segmentation_refresh_btn)
        seg_layout.addLayout(seg_model_row)

        # 上下边缘 ROI 精细分割：检测框上/下边缘各向外扩展多少像素
        roi_row = QHBoxLayout()
        roi_row.addWidget(QLabel("  边缘 ROI 扩展:"))
        self.seg_roi_expand_spin = QSpinBox()
        self.seg_roi_expand_spin.setRange(0, 200)
        self.seg_roi_expand_spin.setValue(12)
        self.seg_roi_expand_spin.setSuffix(" px")
        self.seg_roi_expand_spin.setToolTip(
            "在检测框的上边缘与下边缘各向外扩展这么多像素，形成两条窄带；\n"
            "只在这两条窄带（桅杆顶 / 水线）里再做一次精细分割，\n"
            "像素高度因此更准。0 = 关闭 ROI 精细分割。\n"
            "第二十七轮起，同一个数值还决定**水线搜索区域**：\n"
            "检测框底边上下各扩展这么多像素，水线只在该区域内判定。"
        )
        self.seg_roi_expand_spin.valueChanged.connect(
            self._on_seg_roi_expand_changed)
        roi_row.addWidget(self.seg_roi_expand_spin, 1)

        # 角点（姿态特征）检测范围：检测框上下左右各扩展 N 像素。
        # 第二十二轮交付："角点检测的范围…就在船舶检测框范围之内
        # （上下左右各扩展 N 个像素，N 可设置、可与边缘 ROI 扩展
        # 保持一致的数值）" —— 默认与上面的边缘 ROI 扩展同一个值，
        # 改动其中一个时另一个跟着同步。
        roi_row.addWidget(QLabel("  角点检测扩展:"))
        self.corner_roi_expand_spin = QSpinBox()
        self.corner_roi_expand_spin.setRange(0, 200)
        self.corner_roi_expand_spin.setValue(12)
        self.corner_roi_expand_spin.setSuffix(" px")
        self.corner_roi_expand_spin.setToolTip(
            "姿态改正的角点（特征点）检测范围：\n"
            "只在船舶检测框**上下左右各扩展这么多像素**的范围内找角点，\n"
            "范围之外一律不检测 —— 画面上的 OSD 文字因此不会被当成角点。\n"
            "默认值与「边缘 ROI 扩展」一致，改动其中一个另一个同步。"
        )
        self.corner_roi_expand_spin.valueChanged.connect(
            self._on_corner_roi_expand_changed)
        roi_row.addWidget(self.corner_roi_expand_spin, 1)
        roi_row.addStretch()
        seg_layout.addLayout(roi_row)

        # 原来这里有一行绿色的"分割状态: 已启用 · 方法: … · 权重: …"提示。
        # 交付反馈：状态是"开了复选框"就能看出来的事，单独占一行反而挤版面；
        # 真正需要知道的是**当前用的是哪个权重** —— 那放进下拉框的悬浮提示里。
        # （不再有 status_label，运行期状态改写到 combo 的 tooltip 上）

        scroll_layout.addWidget(seg_group)

        # 功能控制组 - 标注显示（航迹尾迹等）
        display_group = QGroupBox("标注与航迹显示")
        display_group.setMinimumHeight(scale_px(170))
        display_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        display_layout = QVBoxLayout(display_group)
        display_layout.setContentsMargins(12, 12, 12, 12)
        display_layout.setSpacing(8)

        self.trail_checkbox = QCheckBox("显示历史航迹尾迹")
        self.trail_checkbox.setChecked(True)
        self.trail_checkbox.setToolTip(
            "在船尾下方绘制最近若干条航迹的运动轨迹（越旧越淡）。\n"
            "只有一条粗曲线，不再画残影框与方向箭头。"
        )
        self.trail_checkbox.toggled.connect(self._on_trail_options_changed)
        display_layout.addWidget(self.trail_checkbox)

        # 一行放两组「标签 + 下拉框」：
        # 原来两组挤在同一行，缩放到 150% 时整行宽度超出卡片。
        trail_count_row = QHBoxLayout()
        trail_count_row.setSpacing(6)
        trail_count_row.addWidget(QLabel("  航迹条数:"))
        self.trail_count_combo = QComboBox()
        # 默认 1 条（第二十四轮改：启动时只显示 1 条航迹），
        # 但仍然允许手动输入数量（1 ~ 100），也可从下拉里选。
        self.trail_count_combo.setEditable(True)
        self.trail_count_combo.addItems(["1", "3", "5", "8", "12"])
        self.trail_count_combo.setCurrentText("1")
        self.trail_count_combo.setToolTip(
            "同时显示多少条历史航迹的尾迹。\n"
            "默认 1；可以直接输入数字（1 ~ 100）。")
        self.trail_count_combo.setValidator(QIntValidator(1, 100, self))
        self.trail_count_combo.currentTextChanged.connect(self._on_trail_options_changed)
        trail_count_row.addWidget(self.trail_count_combo)

        # 尾迹点数（滑动窗口长度）：**默认 30，支持手动输入**。
        # 交付要求"只显示设定数值内的轨迹点，超过就只显示最新的"——
        # 这就是一个滑动窗口，超出的旧点直接丢掉，不做累积。
        # 原来只有 1/3/5/8/12 五个固定档位，想调 10 或 20 都做不到。
        #
        # 默认值从 10 提到 30：尾迹的**可见长度**≈ 点数 ÷ 检测频率。
        # 1 Hz 检测时 10 个点只有 10 秒航迹，远处的慢船走不了几个像素，
        # 尾迹短到看不见（用户反馈"轨迹显示还是没有体现"）。
        # 30 个点在 1 Hz 下覆盖约 30 秒，明显看得出航迹方向。
        trail_count_row.addSpacing(scale_px(10))
        trail_count_row.addWidget(QLabel("尾迹点数:"))
        self.trail_point_combo = QComboBox()
        self.trail_point_combo.setEditable(True)
        self.trail_point_combo.addItems(["5", "10", "20", "30", "50"])
        self.trail_point_combo.setCurrentText("30")
        self.trail_point_combo.setToolTip(
            "每条航迹最多显示多少个历史轨迹点（滑动窗口）。\n"
            f"默认 30；可以直接输入数字（1 ~ {int(TrackState.MAX_HISTORY)}）。\n"
            "船运动超出这个数量时，只保留最新的那些点，不累积冗余。\n"
            "尾迹的可见长度 ≈ 点数 ÷ 检测频率：1 Hz 时 30 个点约合 30 秒航迹；\n"
            "把检测频率调高（10 Hz）时，同样的点数只覆盖 3 秒，需要调大点数。")
        # 只允许输入整数，避免输入 "abc" 之后整条链路拿不到数字。
        # 上限必须与 TrackState.MAX_HISTORY 一致：跟踪器只保留这么多条历史观测，
        # 允许填更大的数字只会让人以为能看到 500 个点，实际最多也只有 50 个。
        self.trail_point_combo.setValidator(
            QIntValidator(1, int(TrackState.MAX_HISTORY), self))
        # 可编辑下拉框：用户改的是 lineEdit 的文本，用 currentTextChanged
        self.trail_point_combo.currentTextChanged.connect(
            self._on_trail_options_changed)
        trail_count_row.addWidget(self.trail_point_combo)
        trail_count_row.addStretch()
        display_layout.addLayout(trail_count_row)

        # 注意：这里**不能**再叫 segmentation_checkbox ——
        # 上面「图像分割精化上下边缘」组里已经有一个同名属性表示
        # "是否启用分割功能"，同名会互相覆盖，导致关掉分割功能也没反应。
        # 这个是"是否把分割结果画出来"，属于显示选项，单独命名。
        self.segmentation_overlay_checkbox = QCheckBox("显示图像分割结果")
        self.segmentation_overlay_checkbox.setChecked(True)
        self.segmentation_overlay_checkbox.setToolTip(
            "把实例分割的掩膜以半透明色块叠在原图上，并标出精化后的上/下边缘\n"
            "与「分割把边缘改了多少像素」的徽标 —— 用来直观核对分割是否真的改进了精度。"
        )
        self.segmentation_overlay_checkbox.toggled.connect(
            self._on_trail_options_changed)
        display_layout.addWidget(self.segmentation_overlay_checkbox)

        # 姿态角点：把参与姿态改正的 ORB 匹配点画在**当前帧**上。
        # 参考图（画中画）上的参考侧点一直都有，主画面上以前没有，
        # 视频链路里用户因此以为"检测不出角点"。
        self.match_points_checkbox = QCheckBox("显示姿态角点")
        self.match_points_checkbox.setChecked(True)
        self.match_points_checkbox.setToolTip(
            "在当前帧上标出参与姿态改正的 ORB 匹配点（与参考图画中画上的点一一对应）\n"
            "视频为逐帧自动测量，角点会随每一帧自动刷新"
        )
        self.match_points_checkbox.toggled.connect(
            self._on_trail_options_changed)
        display_layout.addWidget(self.match_points_checkbox)

        scroll_layout.addWidget(display_group)

        # 功能状态显示
        self.feature_panel = EnhancedDisplayPanel()
        scroll_layout.addWidget(self.feature_panel)

        scroll_layout.addStretch()

        # 将滚动区域添加到tab
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

        return tab

    def _create_history_tab(self):
        """创建测量历史选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        self.history_panel = MeasurementHistoryPanel()
        self.history_panel.setMinimumHeight(scale_px(600))  # 增大高度
        layout.addWidget(self.history_panel)

        return tab

    def _create_database_tab(self):
        """创建数据库查询选项卡"""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setSpacing(10)

        # --- 1. 搜索控制区 ---
        #
        # 布局说明：这里用「标签列 + 控件列」两列结构，控件独占一行。
        # 早先是 4 列网格（开始/结束时间并排），但 QDateTimeEdit 的
        # minimumSizeHint 有 348px，两个并排就把卡片撑到 908px，
        # 比面板还宽 —— 结果「查询条件」卡片溢出、右侧内容被裁。
        # 改成两列后，同一行只放一个时间框，卡片宽度回到 ~540px。
        search_group = QGroupBox("查询条件")
        search_layout = QGridLayout(search_group)
        search_layout.setSpacing(6)
        search_layout.setColumnStretch(1, 1)

        # 第 0 行：快捷时间范围（省得每次都要拨日期）+ 快捷操作
        search_layout.addWidget(QLabel("快捷范围:"), 0, 0)
        quick_row = QHBoxLayout()
        quick_row.setSpacing(scale_px(6))
        self.db_quick_range_combo = QComboBox()
        self.db_quick_range_combo.addItems(
            ["自定义", "最近 1 小时", "今天", "最近 7 天", "最近 30 天", "全部"])
        self.db_quick_range_combo.setToolTip(
            "选一个就直接查；选「自定义」可以自己拨开始/结束时间")
        self.db_quick_range_combo.currentIndexChanged.connect(
            self._on_db_quick_range_changed)
        quick_row.addWidget(self.db_quick_range_combo, 1)

        self.db_reset_filters_btn = QPushButton("重置条件")
        self.db_reset_filters_btn.setProperty("variant", "ghost")
        self.db_reset_filters_btn.setToolTip("清空所有筛选条件，回到默认状态")
        self.db_reset_filters_btn.clicked.connect(self._on_database_reset_filters)
        quick_row.addWidget(self.db_reset_filters_btn)

        self.db_search_btn = QPushButton("查询")
        self.db_search_btn.setProperty("variant", "secondary")
        self.db_search_btn.clicked.connect(self._on_database_search)
        quick_row.addWidget(self.db_search_btn)
        search_layout.addLayout(quick_row, 0, 1)

        # 第 1 行：开始时间
        search_layout.addWidget(QLabel("开始时间:"), 1, 0)
        self.db_start_time = QDateTimeEdit()
        self.db_start_time.setCalendarPopup(True)
        self.db_start_time.setDateTime(QDateTime.currentDateTime().addDays(-7))
        self.db_start_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        search_layout.addWidget(self.db_start_time, 1, 1)

        # 第 2 行：结束时间
        search_layout.addWidget(QLabel("结束时间:"), 2, 0)
        self.db_end_time = QDateTimeEdit()
        self.db_end_time.setCalendarPopup(True)
        self.db_end_time.setDateTime(QDateTime.currentDateTime())
        self.db_end_time.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        search_layout.addWidget(self.db_end_time, 2, 1)

        # 第 3 行：高度范围（最小/最大并排，放在同一行里）
        search_layout.addWidget(QLabel("高度范围:"), 3, 0)
        height_row = QHBoxLayout()
        height_row.setSpacing(scale_px(6))
        height_row.addWidget(QLabel("最小"))
        self.db_min_height = QLineEdit()
        self.db_min_height.setPlaceholderText("例如: 10.0")
        height_row.addWidget(self.db_min_height, 1)
        height_row.addWidget(QLabel("最大"))
        self.db_max_height = QLineEdit()
        self.db_max_height.setPlaceholderText("例如: 50.0")
        height_row.addWidget(self.db_max_height, 1)
        search_layout.addLayout(height_row, 3, 1)

        # 第 4 行：数据类型筛选
        search_layout.addWidget(QLabel("数据类型:"), 4, 0)
        self.db_source_type_combo = QComboBox()
        self.db_source_type_combo.addItems(["全部", "从图片截取", "从视频截取"])
        search_layout.addWidget(self.db_source_type_combo, 4, 1)

        # 第 5 行：MMSI 检索（统一身份标识：按船号查，跨会话、跨视频都能查全）
        search_layout.addWidget(QLabel("MMSI:"), 5, 0)
        self.db_mmsi_edit = QLineEdit()
        self.db_mmsi_edit.setPlaceholderText("按船号检索，留空查全部")
        self.db_mmsi_edit.setClearButtonEnabled(True)
        self.db_mmsi_edit.setToolTip(
            "按 MMSI（船舶唯一编号）检索。\n"
            "MMSI 是本系统的统一身份标识 —— 同一艘船换视频、换会话，ID 都不会变。")
        search_layout.addWidget(self.db_mmsi_edit, 5, 1)

        # 第 6 行：航迹筛选（可选中某一条航迹做统计）
        search_layout.addWidget(QLabel("航迹:"), 6, 0)
        self.db_track_combo = QComboBox()
        self.db_track_combo.setEditable(True)
        self.db_track_combo.setInsertPolicy(QComboBox.NoInsert)
        self.db_track_combo.addItem("")
        self.db_track_combo.setToolTip(
            "按航迹筛选：下拉里列出数据库里已出现的航迹，\n"
            "也可以直接输入航迹标识的前缀（留空表示全部）。")
        self.db_track_combo.setCurrentText("")
        search_layout.addWidget(self.db_track_combo, 6, 1)

        # 第 7 行：删除 / 批量删除 / 导出
        self.db_delete_btn = QPushButton("删除选中")  # 红色警告样式
        self.db_delete_btn.setProperty("variant", "danger")
        self.db_delete_btn.setToolTip("删除表格里当前选中的记录")
        self.db_delete_btn.clicked.connect(self._on_database_delete_selected)

        self.db_batch_delete_btn = QPushButton("批量删除(时间范围)")
        self.db_batch_delete_btn.setProperty("variant", "danger")
        self.db_batch_delete_btn.setToolTip("删除查询条件覆盖到的全部记录")
        self.db_batch_delete_btn.clicked.connect(self._on_database_batch_delete)

        self.db_export_csv_btn = QPushButton("导出CSV（与当前筛选一致）")
        self.db_export_csv_btn.setProperty("variant", "secondary")
        self.db_export_csv_btn.setToolTip(
            "导出的内容与表格里看到的完全一致（含 MMSI / 时间 / 高度筛选）")
        self.db_export_csv_btn.clicked.connect(self._on_database_export_csv)

        action_row = QHBoxLayout()
        action_row.setSpacing(scale_px(6))
        action_row.addWidget(self.db_delete_btn)
        action_row.addWidget(self.db_batch_delete_btn)
        action_row.addStretch()
        search_layout.addLayout(action_row, 7, 0, 1, 2)

        # 导出按钮单独一行：它的文字最长（"导出CSV（与当前筛选一致）"），
        # 和其它按钮挤在一行时，150% 缩放下整排要 750px，面板只有 ~670px，
        # 按钮会被挤出可视区。
        export_row = QHBoxLayout()
        export_row.setSpacing(scale_px(6))
        export_row.addWidget(self.db_export_csv_btn)
        export_row.addStretch()
        search_layout.addLayout(export_row, 8, 0, 1, 2)

        layout.addWidget(search_group)

        # --- 1.5 结果摘要条 ---
        self.db_summary_label = QLabel("查询结果：0 条")
        set_role(self.db_summary_label, "caption")
        self.db_summary_label.setWordWrap(True)
        layout.addWidget(self.db_summary_label)

        # --- 2. 结果显示区 ---
        self.db_table = QTableWidget()
        # 13 列：最后加一列「航迹」，让一条记录能看出属于哪条航迹，
        # 也才能"选中航迹"后按整条航迹做统计。
        self.db_table.setColumnCount(13)
        self.db_table.setHorizontalHeaderLabels([
            "记录号", "来源", "时间", "MMSI（船号）", "原始高度", "改正高度", "改正量",
            "置信度", "距离", "焦距", "水平角", "俯仰角", "航迹"
        ])
        self.db_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.db_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.db_table.setAlternatingRowColors(True)
        self.db_table.setWordWrap(False)
        self.db_table.setSortingEnabled(True)   # 点表头按列排序
        self.db_table.verticalHeader().setDefaultSectionSize(scale_px(26))

        # 设置表格属性
        horizontal_header = self.db_table.horizontalHeader()
        horizontal_header.setSectionResizeMode(QHeaderView.Interactive)
        horizontal_header.setHighlightSections(False)
        horizontal_header.setSortIndicatorShown(True)
        horizontal_header.setMinimumSectionSize(scale_px(24))

        # 13 列的列宽按**可用宽度自适应**（见 _apply_db_column_widths）：
        # 每列下限 = 表头文字宽，理想 = 能放下典型取值，
        # 富余宽度按"理想-下限"分配。
        # 以前这里是写死的 80/60/220/150/160 + 其余默认 100，
        # 13 列合计 1502px，而右面板只有 ~835px ——
        # 表格的最小宽度会把整页内容撑到 1520px，
        # 「查询条件」卡片跟着被挤出可视区。
        self._db_col_min, self._db_col_ideal, self._db_col_protected = \
            self._db_column_plan()
        for i, w in enumerate(self._db_col_min):
            self.db_table.setColumnWidth(i, w)
        # 表格自己的最小宽度 = 各列下限之和；
        # 外面再套一层横向滚动区域，所以超宽时是**表格内部出滚动条**，
        # 不会把整页撑破。
        self.db_table.setMinimumWidth(sum(self._db_col_min))

        # 表格单独套滚动区域：列宽实在放不下时（150% 缩放 + 窄屏），
        # 只有表格横向滚动，「查询条件」等控件始终留在可视区。
        self.db_table_scroll = QScrollArea()
        self.db_table_scroll.setWidgetResizable(True)
        self.db_table_scroll.setFrameShape(QScrollArea.NoFrame)
        self.db_table_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.db_table_scroll.setWidget(self.db_table)
        # 盯的是**视口**：面板宽度变化时先变的是视口，
        # 滚动区域本身有时不产生 Resize 事件（切页签时就是这样）。
        self.db_table_scroll.viewport().installEventFilter(self)
        # 视口第一次拿到真实宽度往往发生在"窗口显示之后"，
        # 而数据库页签通常不是当前页签 → 视口收不到 Show/Resize 事件，
        # 列宽会一直停在"全是下限"（表格右边空一截，看着像少了一列）。
        # 排一个 0 延时的事件，等界面摆好之后再算一次。
        QTimer.singleShot(0, self._apply_db_column_widths)

        layout.addWidget(self.db_table_scroll, 1)

        # --- 3. 复用定位按钮区 ---
        locate_layout = QHBoxLayout()
        self.db_locate_btn = QPushButton("复用定位")
        self.db_locate_btn.setProperty("variant", "secondary")
        self.db_locate_btn.clicked.connect(self._on_database_locate)
        self.db_locate_btn.setEnabled(False)  # 初始禁用，选中行后启用
        locate_layout.addWidget(self.db_locate_btn)

        # 注：第二十五轮起删除了「统计选中航迹」按钮 ——
        # 「选中航迹」这条统计口径已整条移除（「精度统计」的下拉里
        # 也没有这个选项了），留着一个点下去没反应的按钮比没有更糟。
        locate_layout.addStretch()
        layout.addLayout(locate_layout)

        # 连接表格点击事件，用于启用定位按钮和记录当前选中行
        self.db_table.itemClicked.connect(self._on_db_table_clicked)

        return tab

    def _db_column_plan(self):
        """算出 13 列的 (下限宽度, 舒适宽度, 是否受保护)

        下限   = 表头文字实际像素宽 + 一点内边距（再窄表头就只剩「…」）；
        舒适宽 = 下限与**典型单元格内容**宽度取大者
                 （例如时间列要放得下 "2026-12-10 10:00:00"）；
        受保护 = 面板变窄时**最后才压缩**的列（时间、MMSI），
                 否则时间戳会被截成 "2026-12-10 10:…"，看不出是哪一刻。
        """
        header = self.db_table.horizontalHeader()
        hfm = QFontMetrics(header.font())
        fm = QFontMetrics(self.db_table.font())
        # 各列典型取值（与 database_ops 里写进单元格的格式一致）
        samples = [
            "12345",                # 记录号
            "视频",                 # 来源
            "2026-12-10 10:00:00",  # 时间
            "413567890",            # MMSI（船号）
            "12.3456",              # 原始高度
            "12.3456",              # 改正高度
            "+1.2345",              # 改正量
            "95.00%",               # 置信度
            "1234.5",               # 距离
            "12.0",                 # 焦距
            "12.34",                # 水平角
            "-3.21",                # 俯仰角
            "20261210100000",       # 航迹
        ]
        # 受保护的列（索引）：时间、MMSI
        protected = {2, 3}
        floors, needs = [], []
        for col in range(self.db_table.columnCount()):
            head_text = self.db_table.horizontalHeaderItem(col).text()
            need = max(hfm.horizontalAdvance(head_text) + scale_px(6),
                       fm.horizontalAdvance(samples[col]) + scale_px(10))
            floors.append(hfm.horizontalAdvance(head_text) + scale_px(6))
            needs.append(need)
        return floors, needs, protected

    def _apply_db_column_widths(self):
        """按表格可视宽度重新分配 13 列的宽度

        受保护的列（时间、MMSI）先拿够自己的宽度，
        剩下的宽度按"舒适宽 - 下限宽"的比例分给其余列，
        分不到就压到下限（表头仍看得清，数值用省略号 + 悬停提示看全）。
        连下限都放不下时保持下限，横向滚动条出现（只滚表格，不滚整页）。
        """
        scroll = getattr(self, 'db_table_scroll', None)
        if scroll is None:
            return
        avail = scroll.viewport().width()
        if avail <= 0:
            return
        floors, needs = self._db_col_min, self._db_col_ideal
        protected = self._db_col_protected
        widths = [0] * len(floors)
        rest_idx = [i for i in range(len(floors)) if i not in protected]
        prot_need = sum(needs[i] for i in protected)
        if avail <= prot_need + sum(floors[i] for i in rest_idx):
            # 极端窄屏：其余列全压到下限，受保护的两列分剩下的宽度
            #
            # 分法：先给两列各自的下限，剩余宽度按"还能长多少"的比例分，
            # 这样**列宽之和正好等于可用宽度** ——
            # 既不会超宽到必须出横向滚动条，也不会剩下十几像素的空隙。
            widths = list(floors)
            remain = avail - sum(floors[i] for i in rest_idx)
            extra = max(0, remain - sum(floors[i] for i in protected))
            grow = sum(needs[i] - floors[i] for i in protected)
            if extra > 0 and grow > 0:
                given = 0
                for i in protected:
                    add = int((needs[i] - floors[i]) * extra / grow)
                    widths[i] += add
                    given += add
                # 取整丢掉的几像素补给最后一个受保护列
                for i in sorted(protected, reverse=True):
                    if extra - given <= 0:
                        break
                    widths[i] += 1
                    given += 1
            for i, w in enumerate(widths):
                self.db_table.setColumnWidth(i, w)
            return
        rest_avail = avail - prot_need
        rest_floor = sum(floors[i] for i in rest_idx)
        rest_need = sum(needs[i] for i in rest_idx)
        ratio = ((rest_avail - rest_floor) / (rest_need - rest_floor)
                 if rest_need > rest_floor else 0.0)
        for i in protected:
            widths[i] = needs[i]
        for i in rest_idx:
            widths[i] = floors[i] + int((needs[i] - floors[i]) * ratio)
        # 取整的零头、以及全部分到"舒适宽"之后的富余，都交给最后一列
        # （相当于老式表格的"末列拉伸"）——
        # 不然表格右边会空出一大块，看着像少了一列。
        deficit = avail - sum(widths)
        if deficit > 0 and widths:
            widths[-1] += deficit
        for i, w in enumerate(widths):
            self.db_table.setColumnWidth(i, w)

    def eventFilter(self, obj, event):
        """表格视口尺寸变化时重算列宽

        注意：本类是 mixin，MRO 里排在 ViewOpsMixin 前面，
        所以必须把事件继续交给 super()，画布的全屏按钮定位才不会被顶掉。
        """
        scroll = getattr(self, 'db_table_scroll', None)
        if scroll is not None and obj is scroll.viewport():
            if event.type() in (QEvent.Resize, QEvent.Show):
                if not getattr(self, '_db_applying_widths', False):
                    self._db_applying_widths = True
                    try:
                        self._apply_db_column_widths()
                    finally:
                        self._db_applying_widths = False
        return super().eventFilter(obj, event)
