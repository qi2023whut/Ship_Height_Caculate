# UI/scale_slider.py
"""
界面缩放滑块

原来缩放是一个**下拉框**（90/100/110/125/150 五档），只能挑固定比例，
不是用户要的效果。交付反馈明确要求："可以有一个滑动条来选择，
例如从 50% 到 150% 等拖动等"。

这个控件把「标题 + 滑块 + 百分比读数」打包成一行，
放在「设置 → 外观 → 界面缩放」里（顶栏不再重复放一条）。

两个信号，职责分开：

* ``scaleChanged``    —— 拖动过程中实时发，只用来更新读数 / 存偏好
* ``scaleCommitted``  —— **松手后**（或停手 0.4 s）才发，用来真正重建界面

为什么要分开：改缩放要**重建整个界面**（尺寸是构建时算死的）。
如果每拖一格就重建一次，一是会卡，二是重建会把正在拖的滑块本身销毁，
拖到一半手感就没了。所以拖动时只更新读数，松手才应用。

滑块的**值本身**就是百分比（50 ~ 150，步长 5），
换算成缩放系数是 ``value / 100``，与 :mod:`UI.style` 的约定一致。
"""
from __future__ import annotations

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget

from .style import (UI_SCALE_DEFAULT, UI_SCALE_MAX, UI_SCALE_MIN,
                    UI_SCALE_STEP, scale_px)

#: 停止拖动多久后算"松手"（毫秒）
COMMIT_DELAY_MS = 400


class ScaleSlider(QWidget):
    """一行式缩放滑块（标题 | 滑块 | 百分比读数）"""

    #: 缩放系数变化时发出（参数为 0.5 ~ 1.5 的浮点数）—— 拖动过程中实时发
    scaleChanged = pyqtSignal(float)
    #: 缩放系数"定下来"时发出 —— 松手 / 停手后发，用来真正重建界面
    scaleCommitted = pyqtSignal(float)

    def __init__(self, title: str = '缩放:', parent=None,
                 minimum: int = UI_SCALE_MIN, maximum: int = UI_SCALE_MAX,
                 step: int = UI_SCALE_STEP, default: int = UI_SCALE_DEFAULT):
        super().__init__(parent)
        self._minimum = int(minimum)
        self._maximum = int(maximum)
        self._step = max(1, int(step))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(scale_px(6))

        self.title_label = QLabel(title)
        self.title_label.setProperty('role', 'secondary')
        # 标题与读数都按自身文字宽度占位：否则 150% 缩放时窗口一窄，
        # 布局会把它们挤到 sizeHint 以下，「缩放:」「150%」就被裁掉。
        self.title_label.setMinimumWidth(self.title_label.sizeHint().width())
        layout.addWidget(self.title_label)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(self._minimum)
        self.slider.setMaximum(self._maximum)
        self.slider.setSingleStep(self._step)
        self.slider.setPageStep(self._step * 2)
        self.slider.setTracking(True)
        self.slider.setMinimumWidth(scale_px(96))
        self.slider.setToolTip(
            f'拖动调整界面整体缩放比例（{self._minimum}% ~ {self._maximum}%）。\n'
            '字体、间距、内边距、圆角按同一比例变化。\n'
            '松手后界面会按新比例重排。\n'
            '系统级 HiDPI 缩放由 Qt 自动处理，此处为额外微调。')
        self.slider.valueChanged.connect(self._on_slider_moved)
        self.slider.sliderReleased.connect(self._on_slider_released)
        layout.addWidget(self.slider, 1)

        self.value_label = QLabel('100%')
        self.value_label.setProperty('role', 'accent')
        # 读数最宽是「150%」，按它的宽度占位（scale_px(38) 在 150% 下不够）
        widest = max((self.value_label.fontMetrics().horizontalAdvance(t)
                      for t in ('50%', '100%', '150%')), default=38)
        self.value_label.setMinimumWidth(widest + 4)
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(self.value_label)

        # 停手多久算"定下来"（键盘微调时也靠它）
        self._commit_timer = QTimer(self)
        self._commit_timer.setSingleShot(True)
        self._commit_timer.setInterval(COMMIT_DELAY_MS)
        self._commit_timer.timeout.connect(self._commit)

        self.setValue(default)

    # ------------------------------------------------------------------
    def _on_slider_moved(self, value: int) -> None:
        """滑块被拖动 → 更新读数、通知外部（不重建界面）"""
        self.value_label.setText(f'{value}%')
        self.scaleChanged.emit(value / 100.0)
        self._commit_timer.start()

    def _on_slider_released(self) -> None:
        """松手 → 立刻定下来"""
        self._commit_timer.stop()
        self._commit()

    def _commit(self) -> None:
        """把当前比例作为"最终值"抛出去"""
        self.scaleCommitted.emit(self.slider.value() / 100.0)

    def value(self) -> int:
        """当前百分比（50 ~ 150）"""
        return int(self.slider.value())

    def scale(self) -> float:
        """当前缩放系数（0.5 ~ 1.5）"""
        return self.slider.value() / 100.0

    def setValue(self, value: int) -> None:
        """设置百分比（超出范围会被钳制；不发信号，避免重建界面）"""
        try:
            v = int(round(float(value)))
        except (TypeError, ValueError):
            v = UI_SCALE_DEFAULT
        v = max(self._minimum, min(self._maximum, v))
        # 对齐到步长
        v = int(round(v / self._step)) * self._step
        v = max(self._minimum, min(self._maximum, v))
        self._commit_timer.stop()
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.value_label.setText(f'{v}%')

    def set_scale(self, scale: float) -> None:
        """按缩放系数（0.5 ~ 1.5）设置"""
        self.setValue(int(round(float(scale) * 100)))

    def set_label_text(self, text: str) -> None:
        """改标题（设置页写「界面缩放:」）"""
        self.title_label.setText(text)
        self.title_label.setMinimumWidth(self.title_label.sizeHint().width())
