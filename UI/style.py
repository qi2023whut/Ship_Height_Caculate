# UI/style.py
"""
界面设计系统（macOS Sonoma / Sequoia 视觉规范）

设计要点（对齐 macOS 原生观感）：

* 字体：SF Pro 优先，回落到苹方 / 微软雅黑，基础字号 13px（macOS 系统字号 13px，
  本项目是数据密集型工程软件，取 13px 以保证一屏能多显示内容又不失可读性）
* 色彩：系统语义色 —— 强调蓝 #007AFF、成功 #34C759、警告 #FF9F0A、危险 #FF3B30
* 层次：窗口底色 #F2F2F7，卡片纯白，分隔线 #E5E5EA
* 圆角：按钮/输入框 8px，卡片与分组框 12px
* 反馈：hover 提亮、pressed 压深、focus 显示 3px 半透明聚焦环
* 控件：原生标题栏、细滚动条、无网格表格、macOS 风格开关与滑块

**高 DPI（HiDPI）与字号缩放**

本模块把"尺寸"从颜色令牌里单独拆出来，做成可整体缩放的度量表：

1. **系统缩放**由 Qt 的 ``AA_EnableHighDpiScaling`` 负责（必须在创建
   ``QApplication`` **之前**设置，见 ``Core/main/main.py``）。
   在 200% 缩放的屏幕上，Qt 会把整个界面按 2 倍渲染：
   13px 的字体在物理像素上占 26px，既清晰又符合"随屏幕放大"的直觉。
   未开启时 Qt 处于 DPI-unaware 模式，13px 只占 13 个物理像素 ——
   在 2880×1800 的屏幕上看起来只有一半大，这正是"字体偏小且不随屏幕变化"的根因。

2. **用户缩放**由本模块的 ``ui_scale`` 提供（界面右上角的「缩放」滑块），
   在系统缩放之上再乘一个系数（50% ~ 150% 连续可调），用于照顾不同视力与不同工位。

对外接口：
    get_stylesheet(dark=False, scale=None)  取整份 QSS
    apply_app_font(app, scale=None)         把系统字体栈应用到 QApplication
    get_ui_scale() / set_ui_scale(s)        读写用户缩放系数
    scale_px(n)                              把逻辑像素换算成缩放后的值
"""
from __future__ import annotations

import os
import tempfile
from typing import Dict, Optional

# ----------------------------------------------------------------------
# 颜色令牌
# ----------------------------------------------------------------------
FONT_STACK = ('-apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", '
              '"Helvetica Neue", "PingFang SC", "Hiragino Sans GB", '
              '"Microsoft YaHei UI", "Microsoft YaHei", Arial, sans-serif')
MONO_STACK = ('"SF Mono", "JetBrains Mono", Menlo, Consolas, '
              '"Sarasa Mono SC", "Microsoft YaHei", monospace')

LIGHT = {
    "window": "#F2F2F7",
    "surface": "#FFFFFF",
    "surface_alt": "#FAFAFC",
    "control": "#FFFFFF",
    "border": "#D1D1D6",
    "separator": "#E5E5EA",
    "text": "#1C1C1E",
    "text_secondary": "rgba(60, 60, 67, 0.62)",
    "text_tertiary": "rgba(60, 60, 67, 0.32)",
    "accent": "#007AFF",
    "accent_hover": "#0A6FD8",
    "accent_pressed": "#0059B0",
    "accent_soft": "rgba(0, 122, 255, 0.12)",
    "success": "#34C759",
    "warning": "#FF9F0A",
    "danger": "#FF3B30",
    "success_soft": "rgba(52, 199, 89, 0.16)",
    "warning_soft": "rgba(255, 159, 10, 0.16)",
    "danger_soft": "rgba(255, 59, 48, 0.14)",
    "disabled_bg": "#E5E5EA",
    "disabled_text": "rgba(60, 60, 67, 0.30)",
    "hover_fill": "rgba(0, 0, 0, 0.045)",
    "press_fill": "rgba(0, 0, 0, 0.085)",
    "scroll_handle": "#C7C7CC",
    "shadow": "rgba(0, 0, 0, 0.12)",
}

DARK = {
    "window": "#1C1C1E",
    "surface": "#252527",
    "surface_alt": "#2C2C2E",
    "control": "#2C2C2E",
    "border": "#3A3A3C",
    "separator": "#38383A",
    "text": "#F5F5F7",
    "text_secondary": "rgba(235, 235, 245, 0.62)",
    "text_tertiary": "rgba(235, 235, 245, 0.30)",
    "accent": "#0A84FF",
    "accent_hover": "#3D9BFF",
    "accent_pressed": "#0060DF",
    "accent_soft": "rgba(10, 132, 255, 0.20)",
    "success": "#32D74B",
    "warning": "#FF9F0A",
    "danger": "#FF453A",
    "success_soft": "rgba(50, 215, 75, 0.22)",
    "warning_soft": "rgba(255, 159, 10, 0.22)",
    "danger_soft": "rgba(255, 69, 58, 0.24)",
    "disabled_bg": "#3A3A3C",
    "disabled_text": "rgba(235, 235, 245, 0.28)",
    "hover_fill": "rgba(255, 255, 255, 0.08)",
    "press_fill": "rgba(255, 255, 255, 0.14)",
    "scroll_handle": "#48484A",
    "shadow": "rgba(0, 0, 0, 0.5)",
}

# ----------------------------------------------------------------------
# 尺寸令牌（逻辑像素，scale=1.0 时的基准值）
#
# 这里刻意把"字号"和"控件尺寸"都放进同一张表：
# 用户缩放一次，整个界面的比例关系保持不变，不会出现"字大了、按钮还是原来那么小"
# 这种业余的观感。
# ----------------------------------------------------------------------
BASE_METRICS: Dict[str, int] = {
    # 字号
    #
    # 交付反馈"字体普遍偏大"：正文从 15px 降到 13px（≈10pt），
    # 标题 24→20px，脚注 12→11px。数据密集型界面里，
    # 正文 13px / 标题 20px 的比例更接近 macOS 原生观感，
    # 同一屏能多显示约 15% 的行。
    "font_body": 13,       # 正文 / 表格内容
    "font_label": 13,      # 表单标签
    "font_caption": 12,    # 次要说明
    "font_small": 11,      # 脚注 / 状态角标
    "font_subhead": 15,    # 卡片小标题
    "font_head": 20,       # 区块标题
    "font_title": 24,      # 页面级标题
    "font_mono": 12,       # 等宽（数值列）
    # 控件
    "radius_control": 8,
    "radius_card": 12,
    "radius_pill": 11,
    "radius_list": 10,
    "control_pad_v": 6,
    "control_pad_h": 12,
    "control_min_h": 20,
    "row_pad_v": 6,
    "row_pad_h": 8,
    "tab_pad_v": 9,
    "tab_pad_h": 12,
    "group_margin": 16,
    "group_pad": 14,
    "progress_h": 8,
    "slider_w": 14,
    "scroll_w": 11,
    "checkbox": 15,
    "focus_ring": 3,
}

#: 用户缩放系数（由界面上的「缩放」滑块控制）
_UI_SCALE: float = 1.0

# ----------------------------------------------------------------------
# 自动缩放（第三十一轮需求1：**取消**按屏幕大小整体放大）
# ----------------------------------------------------------------------
#
# 第二十九轮需求3 的做法是"按屏幕可用区域推导一个几何缩放系数，
# 再与用户滑块相乘"：屏幕比 1920×1080 大多少，界面就整体放大多少。
#
# 第三十一轮用户指出"屏幕自动缩放没有处理好，这是个大问题"，
# 并要求"使用主流软件的处理方式"。主流桌面软件
# （Chrome / VS Code / JetBrains / Office）**都不这么做**：
#
# ==========================  ==========================================
# 主流做法                    本项目的落实
# ==========================  ==========================================
# 字号、间距是**固定的逻辑像素**  不再按屏幕大小放大；物理 DPI 由
#                            Qt 的 ``AA_EnableHighDpiScaling`` 负责
# 窗口**铺满**屏幕可用区域      ``_fit_window_to_screen`` 填满工作区
# 布局**自适应**（拉伸/滚动）    画面区吸收多余空间，操作面板宽度稳定
# 用户缩放是**显式的浏览器式缩放** 保留「设置 → 外观 → 界面缩放」滑块，
#                            它是唯一会整体放大界面的开关
# ==========================  ==========================================
#
# 也就是说：**"自动缩放"这一层被取消了**，
# ``compute_auto_scale`` 恒为 1.0（函数保留，避免调用方全部改造），
# 实际生效的缩放 = 用户滑块。
#
#: 自动缩放系数（第三十一轮起**恒为 1.0**）
_AUTO_SCALE: float = 1.0

#: 自动缩放的下限（第三十一轮起与上限相同 —— 不再有"自动放大"）
AUTO_SCALE_MIN = 1.0

#: 自动缩放的上限（第三十一轮起与下限相同 —— 不再有"自动放大"）
AUTO_SCALE_MAX = 1.0

#: 设计基准分辨率（1920×1080 的逻辑像素）
#:
#: 第三十一轮起它**不再参与缩放计算**，只作为"这套布局是按多大屏幕
#: 设计的"这一事实的记录，保留是为了让后来的人一眼看懂
#: 布局里那些魔法数字（如 620 / 940）的来历。
SCREEN_REF_WIDTH = 1920
SCREEN_REF_HEIGHT = 1080

#: 缩放滑块的最小值（百分比）
UI_SCALE_MIN = 50

#: 缩放滑块的最大值（百分比）
UI_SCALE_MAX = 150

#: 缩放滑块的默认值（百分比）
UI_SCALE_DEFAULT = 100

#: 缩放滑块的步长（百分比）
UI_SCALE_STEP = 5

#: 旧的离散档位（90/100/110/125/150）已经删掉了 —— 界面缩放改成
#: 50% ~ 150% 的连续滑块（见 :mod:`UI.scale_slider`），
#: 固定五档满足不了实际需求，留着只会误导下一个人。

# ----------------------------------------------------------------------
# 主题（跟随系统 / 明亮 / 黑暗）
#
# 交付给企业时，值班人员常常是夜班 —— 界面必须能切暗色；
# 但也有客户要求"跟系统走"，避免用户自己改系统主题时界面不一致。
# 所以三档都要支持。
# ----------------------------------------------------------------------
THEME_SYSTEM = 'system'
THEME_LIGHT = 'light'
THEME_DARK = 'dark'

THEME_LABELS: Dict[str, str] = {
    THEME_SYSTEM: '跟随系统',
    THEME_LIGHT: '明亮',
    THEME_DARK: '黑暗',
}

#: 当前主题
_THEME: str = THEME_SYSTEM


def get_theme() -> str:
    """当前主题（system / light / dark）"""
    return _THEME


def set_theme(theme: str) -> str:
    """
    设置主题

    :param theme: ``system`` / ``light`` / ``dark``；非法值按 ``system`` 处理
    :return: 实际生效的主题
    """
    global _THEME
    value = str(theme or '').strip().lower()
    if value not in THEME_LABELS:
        value = THEME_SYSTEM
    _THEME = value
    return _THEME


def system_prefers_dark() -> bool:
    """
    系统当前是不是暗色主题

    优先用 Qt 的 ``styleHints().colorScheme()``（Qt ≥ 5.14）；
    老版本 Qt 或取不到时退回调色板亮度判断。
    """
    try:
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance()
        if app is None:
            return False
        scheme = app.styleHints().colorScheme()
        if scheme == Qt.DarkColorScheme:
            return True
        if scheme == Qt.LightColorScheme:
            return False
    except Exception:
        pass

    # 兜底：看窗口底色亮不亮
    try:
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance()
        if app is None:
            return False
        color = app.palette().color(app.palette().Window)
        return color.lightnessF() < 0.5
    except Exception:
        return False


def resolve_dark(theme: Optional[str] = None) -> bool:
    """
    把主题解析成"要不要用暗色"

    :param theme: 主题名；None 表示用当前主题
    :return: True 表示用暗色样式表
    """
    name = _THEME if theme is None else str(theme or '').strip().lower()
    if name == THEME_DARK:
        return True
    if name == THEME_LIGHT:
        return False
    return system_prefers_dark()


def get_app_stylesheet(theme: Optional[str] = None) -> str:
    """按当前主题取整份样式表"""
    return get_stylesheet(dark=resolve_dark(theme))


def apply_theme(app, theme: str) -> bool:
    """
    把主题应用到 QApplication

    :param app: QApplication 实例
    :param theme: 主题名
    :return: 实际是否用了暗色
    """
    set_theme(theme)
    dark = resolve_dark()
    if app is not None:
        app.setStyleSheet(get_stylesheet(dark=dark))
    return dark




# ----------------------------------------------------------------------
# 高 DPI 引导
# ----------------------------------------------------------------------
def enable_high_dpi_scaling() -> None:
    """
    开启 Qt 的高 DPI 支持（**必须在创建 QApplication 之前调用**）

    这一步是"字体不随屏幕放大"的根因修复：

    未开启时，Qt 处于 **DPI-unaware** 模式 —— 它把 2880×1800 的物理屏幕
    当成 2880×1800 的逻辑屏幕，于是：

    * 13px 的字体只占 13 个**物理**像素，在 200% 缩放的屏上看起来只有一半大；
    * 1280×800 的窗口只占屏幕的四分之一；
    * 位图按 1:1 绘制，放大后发虚。

    开启后 Qt 把设备像素比识别为 2.0，整个界面按 2 倍渲染：

    * 13px 字体占 26 个物理像素，清晰且大小正常；
    * 窗口几何回到真实的 1440×900；
    * 位图按 2 倍绘制，不发虚。

    （实测数据见 ``tools/verify_functions.py`` 的 "高 DPI" 用例。）
    """
    try:
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication
    except Exception:
        return
    try:
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    except Exception:
        pass


# ----------------------------------------------------------------------
# 用户缩放
# ----------------------------------------------------------------------
def get_ui_scale() -> float:
    """当前用户缩放系数"""
    return _UI_SCALE


def set_ui_scale(scale: float) -> float:
    """
    设置用户缩放系数（会钳制到合理范围）

    :param scale: 目标系数，1.0 表示 100%
    :return: 实际生效的系数
    """
    global _UI_SCALE
    try:
        value = float(scale)
    except (TypeError, ValueError):
        value = 1.0
    # 50% ~ 150%：与界面滑块的行程一致。
    # 再小就看不清，再大布局会挤（左侧控制面板至少要留 420 逻辑像素）。
    _UI_SCALE = min(UI_SCALE_MAX / 100.0, max(UI_SCALE_MIN / 100.0, value))
    return _UI_SCALE


# ----------------------------------------------------------------------
# 自动缩放（屏幕自适应，第二十九轮需求3）
# ----------------------------------------------------------------------
def get_auto_scale() -> float:
    """当前**自动缩放**系数

    第三十一轮起**恒为 1.0** —— 界面不再按屏幕大小整体放大
    （改用主流软件的处理方式：固定字号 + 窗口铺满 + 布局自适应）。
    函数保留是为了让调用方（界面 mixin、验收脚本）不必大改。
    """
    return _AUTO_SCALE


def set_auto_scale(scale: float) -> float:
    """
    设置自动缩放系数（会钳制到 ``[AUTO_SCALE_MIN, AUTO_SCALE_MAX]``）

    第三十一轮起 ``AUTO_SCALE_MIN == AUTO_SCALE_MAX == 1.0``，
    因此**任何输入都会被钳成 1.0** —— "自动缩放"这一层已经取消，
    实际生效的缩放只由用户滑块决定。

    :param scale: 目标系数（会被忽略）
    :return: 实际生效的系数（恒为 1.0）
    """
    global _AUTO_SCALE
    try:
        value = float(scale)
    except (TypeError, ValueError):
        value = 1.0
    if value != value or value <= 0:      # NaN / 非正数
        value = 1.0
    _AUTO_SCALE = min(AUTO_SCALE_MAX, max(AUTO_SCALE_MIN, value))
    return _AUTO_SCALE


def get_effective_scale() -> float:
    """**实际生效**的缩放系数 = 自动缩放 × 用户缩放

    第三十一轮起自动缩放恒为 1.0，所以实际生效的就是**用户滑块**的值
    —— 与主流软件里"浏览器式缩放"是同一个概念：
    用户想要更大更小的界面时，用那个唯一的缩放入口，而不是让程序
    替用户猜一个"屏幕大就该放大"的比例。

    界面里所有 ``scale_px`` / ``font_px`` / 样式表度量都走这个值。
    """
    return float(get_ui_scale()) * float(get_auto_scale())


def compute_auto_scale(avail_width: int, avail_height: int) -> float:
    """
    根据屏幕**可用区域**推导自动缩放系数

    .. deprecated:: 31
        第三十一轮需求1：**恒返回 1.0**。

    第二十九轮需求3 的做法是"屏幕比 1920×1080 大多少，界面就放大多少"
    （2560×1440 → 1.33、3840×2160 → 1.50）。
    用户指出这是个大问题，要求"使用主流软件的处理方式" ——
    主流桌面软件（Chrome / VS Code / JetBrains）**不做几何缩放**：
    字号固定、窗口铺满、布局自适应、物理 DPI 交给操作系统。

    本函数保留（调用方不必大改），但**不再按屏幕大小放大**：
    屏幕适配改由 :meth:`ScreenOpsMixin._fit_window_to_screen`
    （窗口铺满可用区域）与布局的拉伸策略（画面区吸收多余空间）负责。

    :param avail_width: 屏幕可用宽度（逻辑像素）
    :param avail_height: 屏幕可用高度（逻辑像素）
    :return: 恒为 1.0
    """
    return 1.0


def screen_available_size(screen=None):
    """
    取屏幕的**可用区域**尺寸（逻辑像素）

    "可用区域"是扣掉任务栏 /  docks 之后的区域，
    窗口按它来摆才不会顶到任务栏上。

    :param screen: :class:`QScreen`；None 表示用当前主屏幕
    :return: ``(宽, 高)``；取不到返回 ``None``
    """
    try:
        from PyQt5.QtWidgets import QApplication
        if screen is None:
            app = QApplication.instance()
            if app is None:
                return None
            screen = app.primaryScreen()
        if screen is None:
            return None
        geo = screen.availableGeometry()
        return int(geo.width()), int(geo.height())
    except Exception:
        return None


def apply_auto_scale_for_screen(screen=None) -> float:
    """
    按屏幕可用区域设置**自动缩放**系数（第二十九轮需求3）

    第三十一轮（需求1）起这一层已被取消：
    自动缩放恒为 1.0，屏幕适配改由"窗口铺满 + 布局自适应"负责。
    函数保留是为了让启动路径（``UI/main_window.py``）不必大改。

    :param screen: :class:`QScreen`；None 表示用当前主屏幕
    :return: 实际生效的自动缩放系数（恒为 1.0）
    """
    size = screen_available_size(screen)
    if size is None:
        return get_auto_scale()
    return set_auto_scale(compute_auto_scale(size[0], size[1]))


def scale_px(value: int, scale: Optional[float] = None) -> int:
    """
    把基准逻辑像素换算成缩放后的值

    用于 Python 侧的布局边距 / 间距（QSS 覆盖不到的部分），
    这样用户缩放时布局间距也跟着变，视觉上才是等比缩放。

    第二十九轮（需求3）：默认缩放系数改成**实际生效系数**
    （自动缩放 × 用户缩放），大屏上组件才会整体放大。

    第三十一轮（需求1）："自动缩放"被取消，实际生效系数 = 用户滑块。
    也就是说这套度量**只反映用户的显式选择**，不再反映屏幕大小。
    """
    s = get_effective_scale() if scale is None else float(scale)
    return max(1, int(round(value * s)))


def _metrics(scale: float) -> Dict[str, int]:
    """按缩放系数生成一份尺寸令牌"""
    return {k: max(1, int(round(v * scale))) for k, v in BASE_METRICS.items()}


def font_px(key: str, scale: Optional[float] = None) -> int:
    """
    取某个字号令牌的**缩放后**像素值

    Python 侧写 ``setStyleSheet('font-size: 20px')`` 时必须用它 ——
    写死的像素值不随界面缩放走：缩到 150% 时周围的字都变大了，
    只有这一处还是原尺寸，视觉上就是"字体出格"。
    字号偏大时优先选用已有的令牌键（font_body / font_caption / …）。

    :param key: :data:`BASE_METRICS` 里的字号键名
    :param scale: 缩放系数；None 表示用当前生效值
    :return: 像素值
    """
    s = get_effective_scale() if scale is None else float(scale)
    base = BASE_METRICS.get(key)
    if base is None:
        base = BASE_METRICS['font_body']
    return max(1, int(round(base * s)))


# ----------------------------------------------------------------------
# 样式表
# ----------------------------------------------------------------------
def _qss(d: dict, m: Dict[str, int]) -> str:
    """把设计令牌渲染成 QSS 片段（集中管理，避免散落的魔法值）"""
    return f"""
            /* ---------- 基础 ---------- */
            QWidget {{
                font-family: {FONT_STACK};
                font-size: {m['font_body']}px;
                color: {d['text']};
            }}
            QMainWindow, QDialog {{
                background-color: {d['window']};
            }}
            QWidget#centralWidget, QScrollArea > QWidget > QWidget {{
                background-color: transparent;
            }}

            /* ---------- 文本 ---------- */
            QLabel {{
                color: {d['text']};
                background: transparent;
            }}
            QLabel[heading="true"] {{
                font-size: {m['font_head']}px;
                font-weight: 700;
                color: {d['text']};
            }}
            QLabel[subheading="true"] {{
                font-size: {m['font_subhead']}px;
                font-weight: 600;
                color: {d['text']};
            }}
            QLabel[caption="true"] {{
                font-size: {m['font_caption']}px;
                color: {d['text_secondary']};
            }}
            QLabel[mono="true"] {{
                font-family: {MONO_STACK};
                font-size: {m['font_mono']}px;
            }}
            QLabel[role="caption"] {{
                font-size: {m['font_caption']}px;
                color: {d['text_secondary']};
            }}
            QLabel[role="secondary"] {{
                color: {d['text_secondary']};
            }}
            QLabel[role="success"] {{
                color: {d['success']};
                font-weight: 600;
            }}
            QLabel[role="warning"] {{
                color: {d['warning']};
                font-weight: 600;
            }}
            QLabel[role="danger"] {{
                color: {d['danger']};
                font-weight: 600;
            }}
            QLabel[role="accent"] {{
                color: {d['accent']};
                font-weight: 600;
            }}

            /* ---------- 分组框（卡片）---------- */
            QGroupBox {{
                background-color: {d['surface']};
                border: 1px solid {d['separator']};
                border-radius: {m['radius_card']}px;
                margin-top: {m['group_margin']}px;
                padding: {m['group_pad']}px {m['group_pad']}px {m['group_pad']}px {m['group_pad']}px;
                font-size: {m['font_label']}px;
                font-weight: 600;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: {m['group_pad']}px;
                top: 2px;
                padding: 2px 6px;
                color: {d['text']};
                background-color: transparent;
            }}

            /* ---------- 按钮 ---------- */
            QPushButton {{
                background-color: {d['accent']};
                color: #FFFFFF;
                border: none;
                border-radius: {m['radius_control']}px;
                padding: {m['control_pad_v']}px {m['control_pad_h']}px;
                min-height: {m['control_min_h']}px;
                font-size: {m['font_body']}px;
                font-weight: 500;
            }}
            QPushButton:hover {{
                background-color: {d['accent_hover']};
            }}
            QPushButton:pressed {{
                background-color: {d['accent_pressed']};
            }}
            QPushButton:focus {{
                border: {m['focus_ring']}px solid {d['accent_soft']};
            }}
            QPushButton:disabled {{
                background-color: {d['disabled_bg']};
                color: {d['disabled_text']};
            }}
            /* 次要按钮：白底描边 */
            QPushButton[variant="secondary"] {{
                background-color: {d['surface']};
                color: {d['text']};
                border: 1px solid {d['border']};
            }}
            QPushButton[variant="secondary"]:hover {{
                background-color: {d['hover_fill']};
            }}
            QPushButton[variant="secondary"]:pressed {{
                background-color: {d['press_fill']};
            }}
            QPushButton[variant="secondary"]:disabled {{
                color: {d['disabled_text']};
                border-color: {d['separator']};
            }}
            /* 幽灵按钮：透明底 */
            QPushButton[variant="ghost"] {{
                background-color: transparent;
                color: {d['accent']};
                border: none;
            }}
            QPushButton[variant="ghost"]:hover {{
                background-color: {d['hover_fill']};
            }}
            /* 紧凑按钮：一行里要放四五个控件时用，字号与内边距都收一收 */
            QPushButton[compact="true"] {{
                padding: {m['control_pad_v']}px {m['radius_control']}px;
                min-height: {m['control_min_h']}px;
                font-size: {m['font_caption']}px;
            }}
            /* 危险操作 */
            QPushButton[variant="danger"] {{
                background-color: {d['danger']};
            }}
            QPushButton[variant="danger"]:hover {{
                background-color: #E0352B;
            }}
            QPushButton[variant="success"] {{
                background-color: {d['success']};
            }}
            QPushButton[variant="success"]:hover {{
                background-color: #2EB44C;
            }}

            /* ---------- 输入控件 ---------- */
            QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox,
            QDateTimeEdit, QComboBox {{
                background-color: {d['control']};
                color: {d['text']};
                border: 1px solid {d['border']};
                border-radius: {m['radius_control']}px;
                padding: {m['control_pad_v']}px {m['control_pad_h']}px;
                font-size: {m['font_body']}px;
                selection-background-color: {d['accent']};
                selection-color: #FFFFFF;
            }}
            QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover,
            QDateTimeEdit:hover, QComboBox:hover {{
                border-color: {d['accent_soft']};
            }}
            QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
            QSpinBox:focus, QDoubleSpinBox:focus, QDateTimeEdit:focus,
            QComboBox:focus {{
                border: 1px solid {d['accent']};
            }}
            QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{
                background-color: {d['surface_alt']};
                color: {d['disabled_text']};
            }}
            QComboBox::drop-down {{
                border: none;
                width: 22px;
                subcontrol-origin: padding;
                subcontrol-position: center right;
            }}
            QComboBox::down-arrow {{
                image: none;
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid {d['text_secondary']};
                margin-right: 8px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {d['surface']};
                border: 1px solid {d['border']};
                border-radius: {m['radius_list']}px;
                padding: 4px;
                outline: none;
                selection-background-color: {d['accent']};
                selection-color: #FFFFFF;
            }}
            QSpinBox::up-button, QDoubleSpinBox::up-button,
            QSpinBox::down-button, QDoubleSpinBox::down-button {{
                background: transparent;
                border: none;
                width: 16px;
            }}

            /* ---------- 复选框 / 单选框 ---------- */
            QCheckBox, QRadioButton {{
                spacing: 8px;
                font-size: {m['font_body']}px;
                color: {d['text']};
                background: transparent;
                padding: 2px;
            }}
            QCheckBox::indicator, QRadioButton::indicator {{
                width: {m['checkbox']}px;
                height: {m['checkbox']}px;
                border: 1px solid {d['border']};
                background-color: {d['control']};
            }}
            QCheckBox::indicator {{
                border-radius: 5px;
            }}
            QRadioButton::indicator {{
                border-radius: 9px;
            }}
            QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
                border-color: {d['accent']};
            }}
            QCheckBox::indicator:checked {{
                background-color: {d['accent']};
                border-color: {d['accent']};
                image: url(%(check)s);
            }}
            QRadioButton::indicator:checked {{
                background-color: {d['accent']};
                border: 4px solid {d['control']};
                outline: 1px solid {d['accent']};
            }}

            /* ---------- 选项卡（macOS 下划线风格）---------- */
            QTabWidget::pane {{
                border: none;
                background-color: transparent;
                top: -1px;
            }}
            QTabBar {{
                qproperty-drawBase: 0;
                background: transparent;
            }}
            QTabBar::tab {{
                background: transparent;
                color: {d['text_secondary']};
                border: none;
                border-bottom: 2px solid transparent;
                padding: {m['tab_pad_v']}px {m['tab_pad_h']}px;
                margin-right: 2px;
                font-size: {m['font_body']}px;
                font-weight: 500;
            }}
            QTabBar::tab:hover:!selected {{
                color: {d['text']};
                background-color: {d['hover_fill']};
                border-bottom: 2px solid {d['separator']};
            }}
            QTabBar::tab:selected {{
                color: {d['accent']};
                border-bottom: 2px solid {d['accent']};
            }}
            QTabBar::tab:focus {{
                outline: none;
            }}

            /* ---------- 表格（macOS 无网格列表风格）---------- */
            QTableWidget, QTableView {{
                background-color: {d['surface']};
                alternate-background-color: {d['surface_alt']};
                border: 1px solid {d['separator']};
                border-radius: {m['radius_list']}px;
                gridline-color: transparent;
                outline: none;
                selection-background-color: {d['accent_soft']};
                selection-color: {d['text']};
            }}
            QTableWidget::item, QTableView::item {{
                padding: {m['row_pad_v']}px {m['row_pad_h']}px;
                border: none;
            }}
            QTableWidget::item:selected, QTableView::item:selected {{
                background-color: {d['accent_soft']};
                color: {d['text']};
            }}
            QHeaderView::section {{
                background-color: {d['surface_alt']};
                color: {d['text_secondary']};
                border: none;
                border-bottom: 1px solid {d['separator']};
                padding: {m['row_pad_v']}px {m['row_pad_h']}px;
                font-size: {m['font_caption']}px;
                font-weight: 600;
            }}

            /* ---------- 滚动条（悬浮细条）---------- */
            QScrollBar:vertical {{
                background: transparent;
                width: {m['scroll_w']}px;
                margin: 4px 2px 4px 2px;
            }}
            QScrollBar::handle:vertical {{
                background: {d['scroll_handle']};
                border-radius: 5px;
                min-height: 32px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {d['text_tertiary']};
            }}
            QScrollBar:horizontal {{
                background: transparent;
                height: {m['scroll_w']}px;
                margin: 2px 4px 2px 4px;
            }}
            QScrollBar::handle:horizontal {{
                background: {d['scroll_handle']};
                border-radius: 5px;
                min-width: 32px;
            }}
            QScrollBar::handle:horizontal:hover {{
                background: {d['text_tertiary']};
            }}
            QScrollBar::add-line, QScrollBar::sub-line {{
                height: 0px;
                width: 0px;
                border: none;
                background: none;
            }}
            QScrollBar::add-page, QScrollBar::sub-page {{
                background: none;
            }}
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
            /* 分割条手柄：画面区 ↔ 控制面板（第二十三轮新增的横向分隔条）。
               平时是一条细灰线，鼠标悬停变强调色 —— 让用户看得见
               "这里可以拖" */
            QSplitter::handle {{
                background: {d['separator']};
            }}
            QSplitter::handle:hover {{
                background: {d['accent']};
            }}

            /* ---------- 进度条 / 滑块 ---------- */
            QProgressBar {{
                border: none;
                border-radius: 4px;
                background-color: {d['separator']};
                height: {m['progress_h']}px;
                text-align: center;
                color: {d['text_secondary']};
            }}
            QProgressBar::chunk {{
                background-color: {d['accent']};
                border-radius: 4px;
            }}
            QSlider::groove:horizontal {{
                border: none;
                height: 4px;
                background-color: {d['separator']};
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background-color: {d['accent']};
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: #FFFFFF;
                border: 1px solid {d['border']};
                width: {m['slider_w']}px;
                height: {m['slider_w']}px;
                margin: -7px 0;
                border-radius: 8px;
            }}
            QSlider::handle:horizontal:hover {{
                background: {d['accent']};
            }}

            /* ---------- 其它 ---------- */
            QToolButton {{
                background: transparent;
                border: none;
                border-radius: 6px;
                padding: 4px 8px;
                color: {d['text']};
                font-size: {m['font_body']}px;
            }}
            QToolButton:hover {{
                background-color: {d['hover_fill']};
            }}
            QStatusBar {{
                background: transparent;
                color: {d['text_secondary']};
                font-size: {m['font_caption']}px;
            }}
            QStatusBar::item {{
                border: none;
            }}
            QSplitter::handle {{
                background-color: {d['separator']};
            }}
            QSplitter::handle:horizontal {{
                width: 1px;
            }}
            QSplitter::handle:vertical {{
                height: 1px;
            }}
            QFrame[role="separator"] {{
                background-color: {d['separator']};
                max-height: 1px;
                border: none;
            }}
            QFrame#separatorLine {{
                background-color: {d['separator']};
                max-height: 1px;
                border: none;
            }}
            QWidget#cardPanel {{
                background-color: {d['surface']};
                border: 1px solid {d['separator']};
                border-radius: {m['radius_card']}px;
            }}
            QFrame#controlPanel {{
                background-color: {d['surface']};
                border: 1px solid {d['separator']};
                border-radius: {m['radius_card']}px;
            }}
            QLabel#videoSurface {{
                background-color: #1C1C1E;
                border: 1px solid {d['separator']};
                border-radius: {m['radius_card']}px;
            }}
            QLabel#videoSurface:hover {{
                border: 1px solid {d['accent']};
            }}
            QLabel#statusPill {{
                background-color: {d['accent_soft']};
                color: {d['accent']};
                border-radius: {m['radius_pill']}px;
                padding: 4px 12px;
                font-size: {m['font_caption']}px;
                font-weight: 600;
            }}
            QTextBrowser {{
                border: 1px solid {d['separator']};
                border-radius: {m['radius_list']}px;
                background-color: {d['surface']};
                padding: 8px;
            }}
    """


def _make_check_icon(dark: bool = False) -> str:
    """
    生成 macOS 风格的白色对勾图标（QSS 里用 url() 引用）

    QSS 不支持矢量绘制，只能引用图片；这里用 QPainter 现场画一张 PNG。
    """
    try:
        from PyQt5.QtCore import Qt, QPoint
        from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor
        from PyQt5.QtWidgets import QApplication
    except Exception:
        return ""

    # QPixmap 必须在 QApplication 存在之后创建，否则会直接崩溃
    if QApplication.instance() is None:
        return ""

    folder = os.path.join(tempfile.gettempdir(), "shipheight_style")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "check_dark.png" if dark else "check.png")

    size = 32
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor("#FFFFFF"))
    pen.setWidth(4)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    painter.drawPolyline(QPoint(8, 17), QPoint(14, 23), QPoint(25, 10))
    painter.end()
    pixmap.save(path)
    return path.replace("\\", "/")


def get_stylesheet(dark: bool = False, scale: Optional[float] = None) -> str:
    """
    获取整份样式表（macOS 风格）

    :param dark: 是否深色
    :param scale: 用户缩放系数（None 表示用当前设置）
    """
    tokens = DARK if dark else LIGHT
    s = get_effective_scale() if scale is None else float(scale)
    m = _metrics(s)
    check = _make_check_icon(dark)
    body = _qss(tokens, m)
    if check:
        body = body.replace("%(check)s", check)
    else:
        body = body.replace("image: url(%(check)s);", "")
    return body


def get_main_stylesheet() -> str:
    """主窗口样式表（**跟随当前主题**）

    原来这里写死 ``dark=False``，而主窗口在构造时又把它设成了
    **窗口级**样式表 —— 窗口级样式表优先级高于 application 级，
    于是 ``apply_theme()`` 换的那份暗色表被窗口这份浅色表整个盖住，
    用户在设置里选「黑暗」却什么都没发生。

    这里改成按当前主题生成，配合 :func:`apply_theme` 就能真正切主题。
    """
    return get_stylesheet(dark=resolve_dark())


def html_tokens(dark: Optional[bool] = None) -> Dict[str, str]:
    """
    给富文本（QTextBrowser 的 HTML）用的颜色令牌

    QSS 管不到 ``setHtml()`` 里的内联样式，所以富文本必须自己用同一套令牌，
    否则卡片用 macOS 蓝、结果卡片用 Chakra 绿，整个界面就是两套语言。

    :param dark: 是否深色；``None`` 表示跟随当前主题（默认行为）
    :return: ``{用途: 颜色}``
    """
    use_dark = resolve_dark() if dark is None else bool(dark)
    d = DARK if use_dark else LIGHT
    return {
        "surface": d["surface"],
        "surface_alt": d["surface_alt"],
        "window": d["window"],
        "border": d["separator"],
        "text": d["text"],
        "text2": d["text_secondary"],
        "text3": d["text_tertiary"],
        "accent": d["accent"],
        "accent_soft": d["accent_soft"],
        "success": d["success"],
        "success_soft": d["success_soft"],
        "warning": d["warning"],
        "warning_soft": d["warning_soft"],
        "danger": d["danger"],
        "danger_soft": d["danger_soft"],
    }


def set_role(widget, role: str) -> None:
    """
    给控件设置语义角色（secondary / caption / success / warning / danger / accent）

    Qt 的动态属性在运行时改变后不会自动重新匹配样式表，
    因此这里显式调用 unpolish/polish 让 QSS 立即生效。

    注意：表格项（QTableWidgetItem）没有 ``setProperty``，
    这种对象请改用 ``setForeground()`` —— 这里对不支持的调用一律忽略，
    不能因为设置个颜色就把整个表格刷崩。
    """
    if widget is None:
        return
    try:
        widget.setProperty("role", role)
    except Exception:
        return
    try:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()
    except Exception:
        pass


def apply_app_font(app, scale: Optional[float] = None) -> None:
    """
    把 macOS 系统字体栈应用到整个 QApplication

    字号用**点**（pt）而不是像素：点字号会跟随屏幕 DPI 换算，
    在 200% 缩放的屏幕上自动变大；QSS 里再按同一基准写 px，两者的观感一致。
    """
    from PyQt5.QtGui import QFont
    s = get_effective_scale() if scale is None else float(scale)
    font = QFont()
    font.setFamilies([
        "-apple-system", "SF Pro Text", "PingFang SC", "Microsoft YaHei UI",
        "Microsoft YaHei", "Helvetica Neue", "Arial",
    ])
    # 基准 10pt ≈ 13.3px @96dpi，与 QSS 的 font_body(13px) 视觉等效
    font.setPointSizeF(10.0 * s)
    font.setHintingPreference(QFont.PreferFullHinting)
    app.setFont(font)
