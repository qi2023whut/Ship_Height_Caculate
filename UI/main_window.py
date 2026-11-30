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
import sys

from PyQt5.QtWidgets import QApplication, QMainWindow

from Core.hardware.hardware_interface import get_hardware_manager  # type: ignore
from Core.database import DatabaseManager  # type: ignore
from Core.utils.cv_runtime import configure_cv_runtime  # type: ignore

from .style import (apply_app_font, apply_theme, enable_high_dpi_scaling,
                    get_main_stylesheet, get_stylesheet, set_ui_scale)
from .dialogs import DragDropLabel, MMSIDistanceDialog, RoiCanvasLabel
from .panels import (
    EnhancedDisplayPanel, ErrorCorrectionPanel, MeasurementHistoryPanel,
)
from .prefs import AppPreferences
from .threads import ImageExtractThread, VideoProcessThread
from .mixins import (
    UiBuildersMixin, AisOpsMixin, HardwareOpsMixin, DatabaseOpsMixin,
    FeaturesOpsMixin, MediaOpsMixin, ResultOpsMixin, ViewOpsMixin,
)

__all__ = [
    "ShipHeightMainWindow", "create_main_window",
    "DragDropLabel", "MMSIDistanceDialog", "RoiCanvasLabel",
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
        self.custom_model_path = None
        self.current_model_path = None  # 当前使用的模型路径

        # 视频检测频率（Hz），默认1Hz
        self.detect_hz = 1

        # 视频进度条拖动状态
        self._slider_pressed = False
        self._slider_max_set = False

        # 视频参数缓存（用于非检测帧时保持显示）
        self._cached_video_params = {}

        # 手动参数
        self.manual_params = {}

        # 硬件管理器
        self.hardware_manager = get_hardware_manager()
        self.use_hardware = False  # 硬件使能开关

        # 数据库管理器
        self.db_manager = DatabaseManager()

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
        # _reference_image  : 用户手动指定的参考图（BGR）
        # _reference_path   : 参考图的文件路径
        # _auto_reference_image : 视频模式自动缓存的"首个远景帧"
        # _current_measure_image : 当前待测图（匹配点要标注在它上面）
        self._reference_image = None
        self._reference_path = None
        self._auto_reference_image = None
        self._current_measure_image = None
        # 画中画（参考图）左上角的标题文字
        self._pip_caption = ''

        # 当前数据源类型（'image' / 'video'）：切换时必须重置跟踪状态
        self._media_mode = None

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

        # 把磁盘上的偏好灌到界面上（检测频率、上次目录等）
        self._apply_preferences_to_ui()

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
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
        except Exception as exc:
            print(f"[偏好] 恢复检测频率失败: {exc}")

        # 上次选中的模型
        try:
            combo = getattr(self, 'model_combo', None)
            if combo is not None:
                idx = combo.findData(prefs.last_model) if prefs.last_model else -1
                if idx < 0 and combo.count() > 0:
                    # 上次选的模型没了 → 落到列表里的第一个
                    idx = 0
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
        except Exception:
            pass
        try:
            combo = getattr(self, 'segmentation_model_combo', None)
            if combo is not None and prefs.last_segmentation_model:
                idx = combo.findData(prefs.last_segmentation_model)
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
        except Exception:
            pass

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


# ========== 必须的创建窗口函数 ==========
def create_main_window(detector):
    """创建主窗口 (如果已存在 app 则复用)"""
    app = QApplication.instance()
    if app is None:
        # 高 DPI 属性必须早于 QApplication 创建
        enable_high_dpi_scaling()
        app = QApplication(sys.argv)

    # ── 用户偏好：先读盘，再建界面 ──
    # 主题必须在**建界面之前**生效，否则界面会按默认比例建好，
    # 用户上次选的 150% 就要等下一次启动才对。
    #
    # 缩放则**不跟随上次**：交付要求"启动默认 100% 缩放"，
    # 上次留的 150% 会让新用户一进来就看到被裁掉的栏目。
    # 缩放滑条在「设置 → 外观」里，随用随调即可。
    prefs = AppPreferences.load()
    set_ui_scale(1.0)
    apply_app_font(app)
    apply_theme(app, prefs.theme)

    # macOS 观感：系统字体栈 + 自绘样式表（不再叠加 qt_material，避免两套主题打架）
    if not app.styleSheet():
        app.setStyleSheet(get_stylesheet(dark=False))

    window = ShipHeightMainWindow(detector, prefs=prefs)
    return app, window
