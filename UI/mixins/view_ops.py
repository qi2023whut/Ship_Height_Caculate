# UI/mixins/view_ops.py
"""
全屏查看（mixin）

第二十轮交付："增加缩放/全屏功能：点击全屏放大为『只有船舶检测可视化』
的界面，再点还原；图片或视频都可以放大，姿态参考图等也可以放大
（视频中截取的也可以）"。

做法：
    * 进入全屏时**整个窗口**铺满屏幕，右侧操作面板与画面下方的控制面板
      一起隐藏，只留船舶检测画面；
    * 画面控件按控件大小**等比缩放**绘制（见 UI/dialogs.py 的
      RoiCanvasLabel），所以控件一变大，画面与右下角的"参考图画中画"
      一起放大 —— 姿态参考图（视频里截取的那一帧）同样放得更大；
    * 再点一次（或按 Esc）还原到原来的窗口几何。
"""
from .common import *  # noqa: F401,F403
from PyQt5.QtCore import Qt, QEvent, QTimer
from PyQt5.QtWidgets import QPushButton


class ViewOpsMixin:
    """全屏查看：只留船舶检测画面"""

    # ------------------------------------------------------------------
    # 进入 / 退出
    # ------------------------------------------------------------------
    def toggle_fullscreen(self) -> None:
        """全屏 ↔ 还原（界面上那个按钮走这里）"""
        if getattr(self, '_in_fullscreen', False):
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    # ------------------------------------------------------------------
    # 姿态参考图：点画中画 → 全屏看参考图
    # ------------------------------------------------------------------
    def _on_reference_pip_clicked(self) -> None:
        """点击画中画 → **直接**切换全屏画面（不再多弹一次菜单）

        交付要求（第二轮）："增加点击姿态参考图时，也可以给出选项全屏操作，
        这时待检测的船舶视频或者图像就变成画中画形式"。

        第二十三轮改成**单击即切换**：
        · 常态（主画面 = 待测画面，画中画 = 姿态参考图）→ 点画中画
          → **姿态参考图变全屏**，待测画面退成画中画；
        · 已是"姿态参考图全屏"（主画面 = 参考图，画中画 = 待测画面）
          → 点画中画（此时画中画里就是待测画面）→ **待测画面变全屏**，
          姿态参考图退成画中画。

        画中画还能按住拖动（改位置），拖动结束不会误触发这次单击。
        """
        label = getattr(self, 'frame_label', None)
        if label is None or not label.has_pip():
            return
        if getattr(self, '_fs_reference_mode', False):
            # 当前是"参考图全屏"，画中画里是待测画面 → 直接互换回去
            self.swap_reference_and_measure()
            return
        # 常态 → 姿态参考图全屏（待测画面自动退成画中画）
        self.enter_reference_fullscreen()

    # ------------------------------------------------------------------
    def swap_reference_and_measure(self) -> None:
        """参考图 ↔ 待测画面 互换

        · 当前主画面是参考图、画中画是待测画面 → 互换：
          待测画面回到主画面（全屏），参考图退为画中画；
        · 反向也支持。

        画中画是可拖动的浮窗（:class:`UI.dialogs.PiPDisplayLabel`），
        互换时位置保持不变。
        """
        label = getattr(self, 'frame_label', None)
        if label is None:
            return
        try:
            main_pm = label.source_pixmap()
            pip_pm = label.pip_pixmap()
            if main_pm is None or pip_pm is None:
                self._sync_status("没有可互换的画面")
                return
            caption = label.pip_caption() or '参考图'
            if getattr(self, '_fs_reference_mode', False):
                # 当前主画面 = 参考图、画中画 = 待测画面 → 互换之后
                # 画中画里放的是参考图 —— 用之前存下来的标题
                caption = getattr(self, '_fs_ref_saved_caption', '') or '参考图'
            else:
                # 当前主画面 = 待测画面 → 互换之后画中画里放的是待测画面
                caption = '待测画面'
            # 主画面 ← 画中画那份；画中画 ← 主画面那份
            label.set_pip_pixmap(main_pm, caption)
            label.setPixmap(pip_pm)
            self._fs_reference_mode = not getattr(self, '_fs_reference_mode', False)
            # 按钮文案跟着换，免得用户以为退出的还是"参考图全屏"
            btn = getattr(self, '_fs_exit_btn', None)
            if btn is not None:
                if self._fs_reference_mode:
                    btn.setText("退出参考图全屏 (Esc)")
                else:
                    btn.setText("退出全屏 (Esc)")
            self._sync_status("已互换：参考图与待测画面位置对调")
        except Exception as exc:
            print(f"[全屏] 互换参考图与待测画面失败: {exc}")

    def _reference_fullscreen_pixmap(self):
        """姿态参考图的原分辨率图像（标过角点的那一张）

        画中画里的那份被缩到 640 px，直接铺满全屏会糊；
        这里用留存的原始帧重新生成。
        """
        frame = getattr(self, '_reference_frame_numpy', None)
        if frame is None:
            return None
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            if w <= 0 or h <= 0:
                return None
            qt_img = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
            return QPixmap.fromImage(qt_img)
        except Exception as exc:
            print(f"[全屏] 准备参考图全屏画面失败: {exc}")
            return None

    def enter_reference_fullscreen(self) -> None:
        """姿态参考图全屏：参考图占满画面，待测画面退为画中画"""
        label = getattr(self, 'frame_label', None)
        if label is None or not label.has_pip():
            self._sync_status("当前没有姿态参考图画中画，无法全屏查看")
            return

        # 记下还原时要放回去的两张图
        self._fs_ref_saved_pip = label.pip_pixmap()
        self._fs_ref_saved_caption = label.pip_caption()
        self._fs_reference_mode = True

        # 主画面换成参考图
        pm = self._reference_fullscreen_pixmap()
        if pm is None:
            pm = label.pip_pixmap()
        if pm is not None:
            label.setPixmap(pm)
        # 待测画面退到画中画
        source = label.source_pixmap()
        if source is not None:
            label.set_pip_pixmap(source, '待测画面')

        self.enter_fullscreen(reference=True)

    def enter_fullscreen(self, reference: bool = False) -> None:
        """进入全屏：整个窗口只留船舶检测画面

        :param reference: True 时是"姿态参考图全屏" ——
            主画面显示参考图，待测画面退为画中画。
        """
        if getattr(self, '_in_fullscreen', False):
            return

        # 记住进入前的状态，退出时原样恢复
        self._fs_geometry = self.geometry()
        self._fs_state = self.windowState()

        self._in_fullscreen = True
        self._fs_reference_mode = bool(reference)

        # 隐藏右侧面板与控制面板
        #
        # 第二十三轮起控制面板外面多了一层滚动区域（分隔条把它拖矮时
        # 出滚动条），全屏时要把**滚动区域**一起藏掉 ——
        # 只藏里面的面板会剩一个空的框，把画面挤矮。
        for name in ('right_panel', 'control_scroll', 'control_panel'):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(False)

        # 画布上的"退出全屏"按钮（画布是它的父控件，
        # 跟着画布一起移动、一起放大）
        self._show_fullscreen_exit_button(True)

        self.showFullScreen()
        self._schedule_frame_refresh()
        if reference:
            self._sync_status("姿态参考图全屏中（待测画面已退为画中画，"
                              "Esc 或点右上角退出）")
        else:
            self._sync_status("全屏显示中（Esc 或点右上角退出）")

    def exit_fullscreen(self) -> None:
        """退出全屏：恢复原来的窗口与面板"""
        if not getattr(self, '_in_fullscreen', False):
            return
        self._in_fullscreen = False

        # 姿态参考图全屏 → 还原：把参考图放回画中画，主画面还给待测图
        if getattr(self, '_fs_reference_mode', False):
            self._fs_reference_mode = False
            label = getattr(self, 'frame_label', None)
            if label is not None:
                saved_pip = getattr(self, '_fs_ref_saved_pip', None)
                caption = getattr(self, '_fs_ref_saved_caption', '')
                if saved_pip is not None:
                    label.set_pip_pixmap(saved_pip, caption)
                else:
                    label.clear_pip()
                # 主画面被换成了参考图 → 这里还原成待测画面
                # （_fs_reference_mode 已经清掉，show_frame 会走正常分支）
                frame = getattr(self, '_last_display_frame', None)
                if frame is not None:
                    try:
                        self.show_frame(frame)
                    except Exception as exc:
                        print(f"[全屏] 还原待测画面失败: {exc}")

        self._show_fullscreen_exit_button(False)

        for name in ('right_panel', 'control_scroll', 'control_panel'):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(True)

        # 恢复窗口几何（showNormal 会把最大化状态清掉，
        # 所以先恢复尺寸再恢复最大化）
        geometry = getattr(self, '_fs_geometry', None)
        if geometry is not None:
            self.setGeometry(geometry)
        state = getattr(self, '_fs_state', None)
        if state is not None and state & Qt.WindowMaximized:
            self.showMaximized()
        else:
            self.showNormal()

        self._sync_status("已退出全屏")
        self._schedule_frame_refresh()

    # ------------------------------------------------------------------
    # 画面重绘
    # ------------------------------------------------------------------
    def _schedule_frame_refresh(self) -> None:
        """窗口尺寸变了 → 按新尺寸重新渲染当前画面

        画面是按控件尺寸预缩放后贴上去的（见 media_ops.show_frame），
        窗口一变大，贴的还是原来那张小图 —— 全屏里看到的就只是被拉大的模糊图。
        这里等布局落定后按新尺寸重画一次。
        """
        QTimer.singleShot(0, self._refresh_frame_for_size)

    def _refresh_frame_for_size(self) -> None:
        """按当前控件尺寸重新渲染最近一帧"""
        frame = getattr(self, '_last_display_frame', None)
        if frame is None:
            return
        try:
            self.show_frame(frame)
        except Exception as exc:
            print(f"[全屏] 重新渲染画面失败: {exc}")

    def _sync_status(self, text: str) -> None:
        """更新状态条（状态条在全屏下被隐藏了，写不写都无害）"""
        label = getattr(self, 'status_label', None)
        if label is not None:
            try:
                label.setText(text)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 画布上的退出按钮
    # ------------------------------------------------------------------
    def _build_fullscreen_exit_button(self) -> None:
        """在画布右上角放一个"退出全屏"按钮（只在全屏时可见）"""
        if getattr(self, '_fs_exit_btn', None) is not None:
            return
        frame = getattr(self, 'frame_label', None)
        if frame is None:
            return
        btn = QPushButton("退出全屏 (Esc)", frame)
        btn.setProperty("variant", "secondary")
        btn.setToolTip("退出全屏，回到完整界面")
        btn.clicked.connect(self.exit_fullscreen)
        btn.hide()
        self._fs_exit_btn = btn
        # 画布尺寸变了就跟着挪（事件过滤器）
        frame.installEventFilter(self)

    def _show_fullscreen_exit_button(self, visible: bool) -> None:
        """显示 / 隐藏画布上的"退出全屏"按钮"""
        btn = getattr(self, '_fs_exit_btn', None)
        if btn is None:
            self._build_fullscreen_exit_button()
            btn = getattr(self, '_fs_exit_btn', None)
        if btn is None:
            return
        btn.setVisible(bool(visible))
        if visible:
            self._reposition_fullscreen_exit_button()
            btn.raise_()
            # 参考图全屏时按钮文案跟着变，免得用户以为退出的是"画面全屏"
            if getattr(self, '_fs_reference_mode', False):
                btn.setText("退出参考图全屏 (Esc)")
            else:
                btn.setText("退出全屏 (Esc)")

    def _reposition_fullscreen_exit_button(self) -> None:
        """把"退出全屏"按钮放到画布右上角"""
        btn = getattr(self, '_fs_exit_btn', None)
        frame = getattr(self, 'frame_label', None)
        if btn is None or frame is None:
            return
        btn.move(max(0, frame.width() - btn.width() - 12), 12)

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        """画布尺寸变化时把"退出全屏"按钮挪到右上角"""
        try:
            if event.type() == QEvent.Resize and obj is getattr(self, 'frame_label', None):
                self._reposition_fullscreen_exit_button()
        except Exception:
            pass
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        """Esc 退出全屏"""
        try:
            if event.key() == Qt.Key_Escape and getattr(self, '_in_fullscreen',
                                                       False):
                self.exit_fullscreen()
                event.accept()
                return
        except Exception:
            pass
        super().keyPressEvent(event)
