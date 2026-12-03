# UI/mixins/screen_ops.py
"""
屏幕自适应（mixin，第二十九轮需求3 → **第三十一轮需求1 重做**）

用户反馈原文（第三十一轮）：
    "屏幕自动缩放没有处理好，这是个大问题（使用主流软件的处理方式）"

第二十九轮的做法
----------------
按屏幕可用区域推导一个**几何缩放系数**，与用户滑块相乘：
屏幕比 1920×1080 大多少，界面就整体放大多少。
实测下来这正是"没处理好"的根源 —— 在 4K 屏上整个界面被等比放大，
字号、按钮、间距全都变大一圈，右侧面板被撑得放不下内容，
而左侧画面区相对反而显得小。

主流软件的做法（第三十一轮起采用）
---------------------------------
Chrome / VS Code / JetBrains / Office 都不做几何缩放，它们的做法是：

1. **字号与间距固定**（逻辑像素），需要更大更小由用户显式缩放
   （浏览器式 Ctrl+滚轮 / 界面缩放滑块）；
2. **窗口铺满**屏幕可用区域（工作区），而不是缩在左上角；
3. **布局自适应**：多余的空间给可拉伸的部分（这里给画面区），
   固定宽度的操作面板保持稳定，页面内容用滚动区兜底；
4. **物理 DPI** 交给操作系统（Qt 的 ``AA_EnableHighDpiScaling``）。

本文件现在负责三件事：

1. :meth:`ScreenOpsMixin._fit_window_to_screen` —— 窗口**铺满**屏幕可用区域；
2. :meth:`ScreenOpsMixin._on_screen_changed` —— 换屏后重新摆位
   （**不再重建界面**，因为界面不再随屏幕变化）；
3. :meth:`ScreenOpsMixin._apply_screen_scale` —— 保留接口，
   但"自动缩放"已取消，实际只保证自动缩放恒为 1.0。

"自动缩放"这一层在 :mod:`UI.style` 里被取消
（``compute_auto_scale`` 恒返回 1.0）。
"""
from .common import *  # noqa: F401,F403
from UI.style import (apply_auto_scale_for_screen, compute_auto_scale,
                      get_auto_scale, scale_px, set_auto_scale)

#: 窗口初始尺寸占屏幕可用区域的比例（第三十一轮：铺满）
INIT_WINDOW_W_RATIO = 1.0
INIT_WINDOW_H_RATIO = 1.0

#: 窗口相对屏幕可用区域的留白（像素，每一边）
SCREEN_MARGIN = 24

#: 判定"窗口已经是铺满状态"的阈值（占屏幕可用区域的比例）
FILLED_RATIO = 0.85


class ScreenOpsMixin:
    """屏幕自适应：窗口铺满、换屏跟随、缩放层已取消"""

    # ------------------------------------------------------------------
    def _screen_available_size(self):
        """当前窗口所在屏幕的可用区域尺寸（逻辑像素）；取不到返回 None"""
        try:
            screen = self.screen()
        except Exception:
            screen = None
        if screen is None:
            try:
                screen = QApplication.primaryScreen()
            except Exception:
                screen = None
        if screen is None:
            return None
        try:
            geo = screen.availableGeometry()
            return int(geo.width()), int(geo.height())
        except Exception:
            return None

    # ------------------------------------------------------------------
    def _apply_screen_scale(self, rebuild: bool = True) -> float:
        """
        自动缩放层已取消（第三十一轮需求1）：这里只保证系数恒为 1.0

        第二十九轮这里会按屏幕大小推导缩放系数，变了就**重建整个界面** ——
        重建既慢又会让用户在拖窗口的过程中看到界面闪一下。
        现在的界面不随屏幕变化，所以**不需要重建**。

        :param rebuild: 保留参数（兼容旧调用方）；本实现不再重建界面
        :return: 实际生效的自动缩放系数（恒为 1.0）
        """
        old_scale = get_auto_scale()
        avail_w, avail_h = self._screen_available_size() or (0, 0)
        new_scale = set_auto_scale(compute_auto_scale(avail_w, avail_h))
        if abs(new_scale - old_scale) > 1e-6:
            print(f"[屏幕] 自动缩放层已取消：{old_scale:.2f} → {new_scale:.2f}"
                  f"（界面不再随屏幕大小整体放大）")
        return new_scale

    # ------------------------------------------------------------------
    def _on_screen_changed(self, *_args) -> None:
        """屏幕切换 / 分辨率变化 → 把窗口重新摆到屏幕内（**不重建界面**）

        连接点有两个：

        * ``QApplication.screenChanged`` —— 系统的屏幕配置变了
          （插拔显示器、改分辨率）；
        * ``QEvent.ScreenChangeInternal`` —— 窗口被**拖到了**另一块屏幕。

        两条路径都要处理：只处理前者的话，
        "把窗口从笔记本屏拖到大屏"这种最常见的操作不会触发重算。

        第三十一轮：界面不再随屏幕变化，因此这里**只调整窗口摆位**，
        不再有"缩放变了 → 重建界面"这一步。
        """
        try:
            self._apply_screen_scale(rebuild=False)
        except Exception as exc:
            print(f"[屏幕] 屏幕变化处理失败: {exc}")
        try:
            self._fit_window_to_screen(refill=self._window_is_filled())
        except Exception as exc:
            print(f"[屏幕] 重新摆位失败: {exc}")

    # ------------------------------------------------------------------
    def _window_is_filled(self) -> bool:
        """窗口当前是否已经是"铺满"状态（占屏幕可用区域的比例够大）"""
        size = self._screen_available_size()
        if not size:
            return False
        avail_w, avail_h = size
        if avail_w <= 0 or avail_h <= 0:
            return False
        ratio = min(self.width() / float(avail_w),
                    self.height() / float(avail_h))
        return ratio >= FILLED_RATIO

    # ------------------------------------------------------------------
    def _fit_window_to_screen(self, refill: bool = True) -> None:
        """把窗口调整到**屏幕可用区域之内**（铺满工作区）

        第三十一轮（需求1）起：

        * 启动时窗口**铺满**可用区域（四周留 ``SCREEN_MARGIN`` 的余量），
          界面内部靠"画面区吸收多余空间"来适配 ——
          这才是主流软件的处理方式（大屏上画面变大，文字不变大）；
        * 换屏时：窗口原本是铺满的 → 在新屏上继续铺满；
          用户自己缩小过 → 保持用户给的尺寸，只保证不出屏。
        """
        size = self._screen_available_size()
        if size is None:
            return
        avail_w, avail_h = size
        try:
            min_w = self.minimumWidth()
            min_h = self.minimumHeight()
        except Exception:
            min_w, min_h = 1280, 800

        # 不许超过屏幕可用区域（否则底部被任务栏挡住）
        max_w = max(min_w, avail_w - SCREEN_MARGIN)
        max_h = max(min_h, avail_h - SCREEN_MARGIN)

        cur_w, cur_h = self.width(), self.height()
        if refill:
            want_w = min(int(avail_w * INIT_WINDOW_W_RATIO) - SCREEN_MARGIN,
                         max_w)
            want_h = min(int(avail_h * INIT_WINDOW_H_RATIO) - SCREEN_MARGIN,
                         max_h)
        else:
            # 用户自己定过尺寸：只做"别超出屏幕"的收缩
            want_w = min(cur_w, max_w)
            want_h = min(cur_h, max_h)
        want_w = max(want_w, min_w)
        want_h = max(want_h, min_h)

        if cur_w == want_w and cur_h == want_h:
            return
        self.resize(want_w, want_h)
