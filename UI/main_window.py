# UI/main_window.py
"""
船舶水上高度测量系统 - 主界面（组合式）

本文件只保留主窗口骨架（__init__ / 工具方法 / 工厂函数），
具体的界面构建与业务逻辑拆分到以下子模块，便于审阅：

    UI/style.py          全局样式表
    UI/dialogs.py        AIS 距离对话框、拖拽标签
    UI/panels.py         增强功能面板、误差改正面板、测量记录面板
    UI/threads/video.py  视频处理线程
    UI/threads/image.py  图片参数提取线程
    UI/mixins/           主窗口各功能分组（界面构建 / AIS / 硬件 / 数据库 /
                         功能开关 / 媒体处理 / 结果展示）

版本：v2.0
"""
import os
import sys

from PyQt5.QtCore import QRect
from PyQt5.QtWidgets import QApplication, QMainWindow

from Core.hardware.hardware_interface import get_hardware_manager  # type: ignore
from Core.database import DatabaseManager  # type: ignore
from Core.utils.cv_runtime import configure_cv_runtime  # type: ignore

from .style import (apply_app_font, apply_theme, enable_high_dpi_scaling,
                    get_main_stylesheet, get_stylesheet, set_ui_scale,
                    apply_auto_scale_for_screen)
from .dialogs import DragDropLabel, RoiCanvasLabel
from .panels import (
    EnhancedDisplayPanel, ErrorCorrectionPanel, MeasurementHistoryPanel,
)
from .prefs import AppPreferences
from .threads import ImageExtractThread, VideoProcessThread
from .mixins import (
    UiBuildersMixin, AisOpsMixin, HardwareOpsMixin, DatabaseOpsMixin,
    FeaturesOpsMixin, MediaOpsMixin, ResultOpsMixin, ScreenOpsMixin,
    ViewOpsMixin,
)

#: Qt 里"窗口换屏"类事件的编号（PyQt5 5.15 没导出
#: ``QEvent.ScreenChangeInternal``，只能按 Qt 源码里的编号判断）：
#:   214 = QEvent::WindowChangeInternal
#:   216 = QEvent::ScreenChangeInternal
SCREEN_CHANGE_EVENT_TYPES = (214, 216)

__all__ = [
    "ShipHeightMainWindow", "create_main_window",
    "DragDropLabel", "RoiCanvasLabel",
    "EnhancedDisplayPanel", "ErrorCorrectionPanel", "MeasurementHistoryPanel",
    "VideoProcessThread", "ImageExtractThread",
]


class ShipHeightMainWindow(
    UiBuildersMixin,
    AisOpsMixin,
    HardwareOpsMixin,
    DatabaseOpsMixin,
    FeaturesOpsMixin,
    MediaOpsMixin,
    ResultOpsMixin,
    ScreenOpsMixin,
    ViewOpsMixin,
    QMainWindow,
):
    """主UI窗口（全面可视化版）

    各功能由 mixin 提供，本类只负责窗口级别的初始化与通用工具方法。
    """

    def __init__(self, detector, prefs=None):
        super().__init__()
        # OpenCV 并行线程配置：必须在任何 OpenCV 并行区之前完成，
        # 否则视频线程里的大图 resize 可能触发 Intel OpenMP 运行时冲突
        # （进程直接 abort，无任何 Python 异常）。详见 Core/utils/cv_runtime.py。
        configure_cv_runtime()
        self.detector = detector
        self.video_thread = None
        # 用户偏好（主题 / 缩放 / 检测频率等），启动时从磁盘读、退出时写回
        self.prefs = prefs if prefs is not None else AppPreferences.load()
        self.distance_m = 0  # 初始为0，表示未设置
        self.enable_features = {
            'sr': False,
            'optical': False,
            'enhancement': False,
            # 船体水线检测（Canny 船体结构密度塌陷法）：在锚定到真实船底的
            # 搜索 ROI 内定位"船-水交界"，作为下边缘；关掉则用分割掩膜底边。
            'waterline': True,
            # 图像分割（上下边缘精化）：用 models/ 下的 *-seg.pt 权重，
            # 直接对检测框做实例分割，得到精确的上/下边缘，使像素高度准确。
            'segmentation': True,
            'segmentation_model': None,
        }

        # 模型相关
        self.current_model_path = None  # 当前使用的模型路径

        # 视频检测频率（Hz），默认1Hz
        self.detect_hz = 1

        # 视频进度条拖动状态
        self._slider_pressed = False
        # 拖动**之前**的播放状态（暂停中 / 播放中）——
        # 释放滑块时按它恢复，避免"用户先暂停、再拖进度条"被强行恢复播放。
        self._slider_pause_before = False
        # 拖动**之前**是不是**已经播完**（第二十九轮需求1）——
        # "播完"不等于"暂停"：播完时线程停在片尾待命（pause 仍是 False）。
        # 播完后往回拖进度条要**保持暂停**，不能自己播起来。
        self._slider_ended_before = False

        # 视频参数缓存（用于非检测帧时保持显示）
        self._cached_video_params = {}

        # 手动参数
        self.manual_params = {}

        # 硬件管理器
        self.hardware_manager = get_hardware_manager()
        self.use_hardware = False  # 硬件使能开关

        # 数据库管理器
        # 航迹、预警、测量和查询必须共用一个管理器，才能一起切换存储位置。
        store = getattr(self.detector, 'track_store', None)
        self.db_manager = getattr(store, 'db', None) or DatabaseManager()

        # 图片切换相关
        self.current_image_path = None
        self.image_folder = None
        self.image_files = []
        self.current_image_index = -1

        # Phase-1 提取缓存（后台线程写入，Phase-2 检测时读取）
        self._extracted_params = {}
        self._extract_thread = None
        # AIS 数据读取器（框二持有，_create_ais_distance_card 中初始化）
        self._ais_reader = None

        # ── 姿态改正的参考图（图片模式的双图流程）──
        # _reference_image : 用户手动指定的参考图（BGR）
        # _auto_reference_image : 视频模式自动缓存的"首个远景帧"
        # _current_measure_image : 当前待测图（匹配点要标注在它上面）
        self._reference_image = None
        self._auto_reference_image = None
        self._current_measure_image = None
        # 标过角点的参考图原始帧（全屏查看姿态参考图时用，画中画那份是缩过的）
        self._reference_frame_numpy = None
        # 画中画（参考图）左上角的标题文字
        self._pip_caption = ''
        # 是否处于"姿态参考图全屏"（主画面=参考图，待测画面=画中画）
        self._fs_reference_mode = False

        # 当前数据源类型（'image' / 'video'）：切换时必须重置跟踪状态
        self._media_mode = None

        # 视频会话是否已经自然播完（第二十六轮新增）：播完后线程虽退出，
        # 用户面对的仍然是"视频场景"，此时点「执行综合测量与高度计算」
        # 应当提示"视频为逐帧自动测量"，而不是拿"打开视频前那张旧图"
        # 去偷偷重跑一次图片检测。
        self._video_session_ended = False

        # ── 状态锁：标记该图片是否已执行过“综合测量” ──
        self._image_measurement_active = False

        # ── 手动框选的 ROI（需求 18）──
        # 坐标是**显示帧**坐标（下发给检测器前会换算成检测帧坐标）
        self._manual_rois = []
        self._roi_display_size = (0, 0)

        # ── 去除范围（画区域 → 去掉区域内的检测框）──
        # 同样是显示帧坐标
        self._erase_regions = []

        # 窗口基础设置
        self.setWindowTitle("智测千帆——基于视觉感知的船舶水上高度测量软件 V1.0")
        self.setMinimumSize(1280, 800)
        self.setStyleSheet(self._get_main_stylesheet())

        # 初始化UI
        self._init_ui()


        # ── 屏幕自适应（第二十九轮需求3 → 第三十一轮需求1 重做）────
        # 第三十一轮起改用**主流软件的处理方式**：不再按屏幕大小整体放大
        # 界面（字号、间距固定），而是 ① 窗口铺满屏幕可用区域；
        # ② 画面区吸收多余空间，操作面板宽度稳定；③ 物理 DPI 交给 Qt。
        # 订阅系统的屏幕变化（插拔显示器 / 改分辨率）仍然保留。
        try:
            self._apply_screen_scale(rebuild=False)
        except Exception as exc:
            print(f"[屏幕] 应用屏幕缩放失败: {exc}")
        try:
            app = QApplication.instance()
            if app is not None:
                # Qt 5（PyQt5）没有 ``screenChanged`` 这个信号，
                # 用 Qt 5.10 起就有的 ``primaryScreenChanged``
                # 以及"插拔显示器"的 ``screenAdded`` / ``screenRemoved``。
                for sig_name in ('primaryScreenChanged', 'screenAdded',
                                 'screenRemoved'):
                    sig = getattr(app, sig_name, None)
                    if sig is None:
                        continue
                    try:
                        sig.connect(self._on_screen_changed)
                    except Exception:
                        pass
        except Exception as exc:
            print(f"[屏幕] 订阅屏幕变化失败: {exc}")
        try:
            self._fit_window_to_screen()
        except Exception as exc:
            print(f"[屏幕] 窗口初始摆位失败: {exc}")

        # 扫描 models/ 目录，把可用的检测模型填进下拉框
        try:
            count = self._refresh_model_list()
            if count:
                print(f"[模型] models/ 目录下发现 {count} 个权重，可在界面顶部切换")
        except Exception as exc:
            print(f"[模型] 扫描 models/ 目录失败: {exc}")

        # 扫描 models/ 目录，把可用的分割模型（*-seg.pt）填进下拉框
        try:
            seg_count = self._refresh_segmentation_model_list()
            if seg_count:
                print(f"[分割] models/ 目录下发现 {seg_count} 个分割权重")
            else:
                print("[分割] models/ 目录下未发现分割权重，将尝试自动搜索")
        except Exception as exc:
            print(f"[分割] 扫描 models/ 目录失败: {exc}")

        # 先填充权重列表，再恢复选中项并将其下发给检测器。
        self._apply_preferences_to_ui()

        # 把界面的分割开关状态同步给检测器
        try:
            if hasattr(self.detector, 'set_segmentation_enabled'):
                self.detector.set_segmentation_enabled(
                    self.enable_features.get('segmentation', True)
                )
        except Exception as exc:
            print(f"[分割] 同步分割开关失败: {exc}")

        # 把界面上的标注显示选项（尾迹开关、条数等）下发一次，
        # 否则要用到界面默认值的选项时得先动一下控件才生效
        try:
            self._on_trail_options_changed()
        except Exception as exc:
            print(f"[显示] 同步标注选项失败: {exc}")

        # 把分割的「边缘 ROI 扩展」参数下发一次，
        # 否则要用到界面默认的扩展像素数得先动一下控件才生效
        try:
            spin = getattr(self, 'seg_roi_expand_spin', None)
            if spin is not None:
                self._on_seg_roi_expand_changed(spin.value())
        except Exception as exc:
            print(f"[分割] 同步边缘 ROI 扩展参数失败: {exc}")

        # 角点检测范围（检测框上下左右各扩展 N 像素）同样下发一次，
        # 否则要用到界面默认的扩展像素数得先动一下控件才生效
        try:
            spin = getattr(self, 'corner_roi_expand_spin', None)
            if spin is not None:
                self._on_corner_roi_expand_changed(spin.value())
        except Exception as exc:
            print(f"[姿态] 同步角点检测扩展参数失败: {exc}")

    def _apply_preferences_to_ui(self) -> None:
        """
        把磁盘上的偏好灌到界面上

        注意顺序：**先**把检测频率设好，**再**触发下拉框的信号，
        否则视频线程还没起来，频率改了也不会生效。
        """
        prefs = getattr(self, 'prefs', None)
        if prefs is None:
            return

        # 检测频率
        try:
            self.detect_hz = int(prefs.detect_hz)
            combo = getattr(self, 'freq_combo', None)
            if combo is not None:
                idx = combo.findData(int(prefs.detect_hz))
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        except Exception as exc:
            print(f"[偏好] 恢复检测频率失败: {exc}")

        # 上次选中的模型
        try:
            combo = getattr(self, 'model_combo', None)
            if combo is not None:
                idx = combo.findData(prefs.last_model) if prefs.last_model else -1
                if idx < 0 and prefs.last_model and os.path.isfile(prefs.last_model):
                    combo.addItem(os.path.basename(prefs.last_model), prefs.last_model)
                    idx = combo.count() - 1
                if idx < 0 and combo.count() > 0:
                    # 上次选的模型没了 → 落到列表里的第一个
                    idx = 0
                if idx >= 0:
                    combo.setCurrentIndex(idx)
        except Exception:
            pass
        try:
            combo = getattr(self, 'segmentation_model_combo', None)
            if combo is not None and prefs.last_segmentation_model:
                idx = combo.findData(prefs.last_segmentation_model)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
                    if self.enable_features.get('segmentation_model') != combo.currentData():
                        self._on_segmentation_model_changed(idx)
        except Exception as exc:
            print(f"[偏好] 恢复分割模型失败: {exc}")

        # 窗口几何（要等窗口显示后才有有效尺寸，这里只记下来）
        try:
            if prefs.window_geometry:
                parts = [int(x) for x in prefs.window_geometry.split(',')]
                if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
                    self._pending_geometry = parts
        except Exception:
            pass

    def _format_distance(self, distance):
        """格式化激光距离显示，未设置时返回'--'"""
        if distance and distance > 0:
            return f"{distance:.0f} m"
        return "--"

    def _get_main_stylesheet(self):
        """获取主样式表（macOS 视觉规范）"""
        return get_main_stylesheet()

    def showEvent(self, event):
        """窗口显示后：把控制面板的"完整高度"钉死（第二十六轮新增）

        构建期控件还没被 polish，隐藏→显示不会触发布局重算，
        所以"控制面板全部内容都在"的高度必须在**显示之后**才量得准。
        量完之后视频百分比进度条就不会被挤到折叠线以下了。
        """
        super().showEvent(event)
        if not getattr(self, '_ctrl_height_reserved', False):
            self._ctrl_height_reserved = True
            try:
                self._reserve_control_panel_height()
            except Exception as exc:
                print(f"[布局] 预留控制面板高度失败: {exc}")
        # 恢复上次退出时的窗口位置与大小（偏好里记着，_restore_ui_state 解析）
        self._restore_window_geometry()

    def _restore_window_geometry(self):
        """把窗口放回上次退出时的位置与大小

        几何信息在 ``_restore_ui_state`` 里解析成 ``_pending_geometry``，
        但要等窗口**显示后**才能应用（显示前 setGeometry 会被布局覆盖）。
        位置落在当前所有屏幕之外时只恢复大小 —— 否则窗口会"消失"。
        """
        geom = getattr(self, '_pending_geometry', None)
        if not geom:
            return
        self._pending_geometry = None
        try:
            x, y, w, h = [int(v) for v in geom]
        except Exception:
            return
        try:
            screens = QApplication.screens()
            visible = any(s.availableGeometry().intersects(
                QRect(x, y, w, h)) for s in screens)
            if visible:
                self.setGeometry(x, y, w, h)
            else:
                self.resize(w, h)
        except Exception as exc:
            print(f"[窗口] 恢复窗口几何失败: {exc}")

    def changeEvent(self, event):
        """窗口被拖到**另一块屏幕**上 → 重新推导缩放（第二十九轮需求3）

        ``QEvent.ScreenChangeInternal`` 只在"窗口换屏"时触发，
        与 ``QApplication.screenChanged``（系统屏幕配置变化）互补。

        注意：PyQt5 5.15 **没有导出** ``QEvent.ScreenChangeInternal``
        这个枚举名（Qt6 才有），所以这里按 Qt 的事件号判断
        （``ScreenChangeInternal = 216``、``WindowChangeInternal = 214``）。
        """
        try:
            super().changeEvent(event)
        except Exception:
            pass
        try:
            if int(event.type()) in SCREEN_CHANGE_EVENT_TYPES:
                self._on_screen_changed()
        except Exception as exc:
            print(f"[屏幕] 窗口换屏处理失败: {exc}")


# ========== 必须的创建窗口函数 ==========
def create_main_window(detector):
    """创建主窗口 (如果已存在 app 则复用)"""
    app = QApplication.instance()
    if app is None:
        # 高 DPI 属性必须早于 QApplication 创建
        enable_high_dpi_scaling()
        app = QApplication(sys.argv)

    # ── 用户偏好：先读盘，再建界面 ──
    # 主题必须在**建界面之前**生效，否则用户上次选的 150% 要等下次启动才对。
    # 缩放则**不跟随上次**（交付要求"启动默认 100% 缩放"）；
    # 缩放滑条在「设置 → 外观」里，随用随调即可。
    prefs = AppPreferences.load()
    set_ui_scale(1.0)

    # 第三十一轮（需求1）：**取消了按屏幕大小的"自动缩放"**。
    # 界面所有尺寸都由 ``scale_px()`` 算出，只反映用户的显式缩放（默认 100%）；
    # 屏幕适配改由"窗口铺满 + 布局自适应"负责。这里仍调用一次
    # （返回恒为 1.0），把这条路径留着，以后要恢复"按屏幕自动缩放"改一处即可。
    try:
        auto = apply_auto_scale_for_screen()
        print(f"[屏幕] 自动缩放系数 {auto:.2f}（界面不随屏幕大小整体放大）")
    except Exception as exc:
        print(f"[屏幕] 计算自动缩放失败: {exc}")

    apply_app_font(app)
    apply_theme(app, prefs.theme)

    # macOS 观感：系统字体栈 + 自绘样式表（不再叠加 qt_material，避免两套主题打架）
    if not app.styleSheet():
        app.setStyleSheet(get_stylesheet(dark=False))

    window = ShipHeightMainWindow(detector, prefs=prefs)
    return app, window
