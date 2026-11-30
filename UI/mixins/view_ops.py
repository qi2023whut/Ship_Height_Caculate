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

    def enter_fullscreen(self) -> None:
        """进入全屏：整个窗口只留船舶检测画面"""
        if getattr(self, '_in_fullscreen', False):
            return

        # 记住进入前的状态，退出时原样恢复
        self._fs_geometry = self.geometry()
        self._fs_state = self.windowState()

        self._in_fullscreen = True

        # 隐藏右侧面板与控制面板
        for name in ('right_panel', 'control_panel'):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setVisible(False)

        # 画布上的"退出全屏"按钮（画布是它的父控件，
        # 跟着画布一起移动、一起放大）
        self._show_fullscreen_exit_button(True)

        self.showFullScreen()
        self._schedule_frame_refresh()
        self._sync_status("全屏显示中（Esc 或点右上角退出）")

    def exit_fullscreen(self) -> None:
        """退出全屏：恢复原来的窗口与面板"""
        if not getattr(self, '_in_fullscreen', False):
            return
        self._in_fullscreen = False

        self._show_fullscreen_exit_button(False)

        for name in ('right_panel', 'control_panel'):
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
