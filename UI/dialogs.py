# UI/dialogs.py
"""
界面对话框与可复用控件

- MMSIDistanceDialog：AIS 船舶距离计算窗口
- DragDropLabel：支持拖拽上传的标签控件
"""
import os

from PyQt5.QtCore import Qt, pyqtSignal, QRect
from PyQt5.QtCore import QSize
from PyQt5.QtGui import (QColor, QDragEnterEvent, QDropEvent, QPainter,
                         QPen, QPixmap, QFont, QFontMetrics)
from PyQt5.QtWidgets import (
    QDialog, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QAbstractItemView, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QSizePolicy,
)

from Core.distance.integrated_distance_calculator import (  # type: ignore
    AISDataReader, CAMERA_LAT, CAMERA_LON, haversine,
)


class ElidedLabel(QLabel):
    """文字过长时用省略号收尾的标签

    状态条上的提示文字长度**不可控**（"已加载: best.pt"、AIS 同步的整句话…），
    而状态条本身宽度有限。普通 QLabel 会把多出来的字**直接裁掉**，
    用户看到的是半截字；这里改成显示省略号，完整内容放进 tooltip。

    实现上不重写 paintEvent（那会把 QSS 的胶囊底色弄丢），
    而是按当前宽度把文字缩写成省略号版本再交给 QLabel 画。
    """

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._full_text = text or ""
        self._shown_text = self._full_text
        self.setToolTip(self._full_text)
        # 宽度由布局决定，sizeHint 只作为"最小占位"，
        # 否则长文本会把整条状态条撑宽（正是要避免的）。
        # 水平方向用 Expanding：行内的富余宽度全给它，
        # 文字放得下就完整显示，放不下才出现省略号。
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setMinimumWidth(60)

    def setText(self, text):  # noqa: N802 - 沿用 Qt 的命名
        """Qt 风格的方法名（覆盖 QLabel.setText）"""
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        self._relayout_text()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._relayout_text()

    def _relayout_text(self) -> None:
        """按当前宽度算出省略版文字并交给 QLabel 显示"""
        fm = QFontMetrics(self.font())
        width = max(self.width() - 6, 24)
        elided = fm.elidedText(self._full_text, Qt.ElideRight, width)
        if elided == self._shown_text:
            return
        self._shown_text = elided
        super().setText(elided)

    def minimumSizeHint(self):  # noqa: N802
        return QSize(self.minimumWidth(),
                     super().minimumSizeHint().height())

    def sizeHint(self):  # noqa: N802
        return QSize(self.minimumWidth(), super().sizeHint().height())


class MMSIDistanceDialog(QDialog):
    """AIS 船舶距离计算窗口"""
    distance_selected = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AIS 船舶距离计算")
        self.setMinimumSize(600, 450)
        self.reader = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # 文件选择区域
        file_group = QGroupBox("数据文件")
        file_layout = QHBoxLayout(file_group)
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText("选择 AIS .csv 文件")
        # 不预填任何默认路径：交付到别的电脑上时项目目录里的文件并不存在，
        # 写死的默认路径只会让人以为"是不是坏了"。一律手动导入。

        self.file_btn = QPushButton("浏览...")
        self.file_btn.clicked.connect(self._browse_file)
        self.load_btn = QPushButton("加载数据")
        self.load_btn.clicked.connect(self._load_data)
        file_layout.addWidget(self.file_edit)
        file_layout.addWidget(self.file_btn)
        file_layout.addWidget(self.load_btn)
        layout.addWidget(file_group)

        # 船号输入区域
        mmsi_group = QGroupBox("查询")
        mmsi_layout = QHBoxLayout(mmsi_group)
        mmsi_layout.addWidget(QLabel("船号(MMSI):"))
        self.mmsi_edit = QLineEdit()
        self.mmsi_edit.setPlaceholderText("请输入 MMSI")
        self.calc_btn = QPushButton("查询轨迹与距离")
        self.calc_btn.setProperty("variant", "success")
        self.calc_btn.clicked.connect(self._calc_distance)
        mmsi_layout.addWidget(self.mmsi_edit)
        mmsi_layout.addWidget(self.calc_btn)
        layout.addWidget(mmsi_group)

        # 结果表格
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["时间", "经度", "纬度", "距离(m)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.itemDoubleClicked.connect(self._on_item_double_clicked)
        layout.addWidget(self.table)

        hint = QLabel("提示：双击表格中的某一行，即可将该距离返回应用到主界面的手动参数中。")
        hint.setProperty("role", "caption")
        layout.addWidget(hint)

    def _browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择AIS数据", "", "CSV Files (*.csv)")
        if file_path:
            self.file_edit.setText(file_path)

    def _load_data(self):
        file_path = self.file_edit.text().strip()
        if not os.path.exists(file_path):
            QMessageBox.warning(self, "错误", "文件不存在")
            return

        try:
            self.reader = AISDataReader(file_path)
            self.reader.load_data()
            QMessageBox.information(self, "成功", f"成功加载 {len(self.reader.mmsi_index)} 艘船舶数据")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载数据失败: {str(e)}")

    def _calc_distance(self):
        if not hasattr(self, 'reader') or self.reader is None or not self.reader.is_loaded:
            QMessageBox.warning(self, "错误", "请先加载数据")
            return
        mmsi_str = self.mmsi_edit.text().strip()
        if not mmsi_str:
            QMessageBox.warning(self, "提示", "请输入有效的 MMSI")
            return

        trajectory = self.reader.get_ship_trajectory(mmsi_str)
        if not trajectory:
            QMessageBox.warning(self, "提示", "找不到该船轨迹或该船在数据中没有记录")
            self.table.setRowCount(0)
            return

        self.table.setRowCount(len(trajectory))
        for row, point in enumerate(trajectory):
            ship_lat = point['latitude']
            ship_lon = point['longitude']
            record_time = point['datetime_str']
            dist = haversine(CAMERA_LAT, CAMERA_LON, ship_lat, ship_lon)

            self.table.setItem(row, 0, QTableWidgetItem(record_time))
            self.table.setItem(row, 1, QTableWidgetItem(f"{ship_lon:.6f}"))
            self.table.setItem(row, 2, QTableWidgetItem(f"{ship_lat:.6f}"))

            dist_item = QTableWidgetItem(f"{dist:.2f}")
            dist_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, 3, dist_item)

    def _on_item_double_clicked(self, item):
        row = item.row()
        dist_str = self.table.item(row, 3).text()
        try:
            dist_val = float(dist_str)
            self.distance_selected.emit(dist_val)
            self.accept()
        except ValueError:
            pass


class DragDropLabel(QLabel):
    """支持拖拽上传的Label组件"""
    file_dropped = pyqtSignal(str)  # 当文件被拖入时发出信号

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent):
        """拖拽进入事件"""
        if event.mimeData().hasUrls():
            # 检查文件类型
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                ext = os.path.splitext(file_path)[1].lower()
                if ext in ('.bmp', '.jpg', '.jpeg', '.png', '.mp4', '.avi', '.mov', '.mkv'):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent):
        """拖拽放下事件"""
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                file_path = urls[0].toLocalFile()
                ext = os.path.splitext(file_path)[1].lower()
                if ext in ('.bmp', '.jpg', '.jpeg', '.png'):
                    self.file_dropped.emit(file_path)
                    event.acceptProposedAction()
                elif ext in ('.mp4', '.avi', '.mov', '.mkv'):
                    self.file_dropped.emit(file_path)
                    event.acceptProposedAction()


class PiPDisplayLabel(DragDropLabel):
    """
    带**画中画（PiP）**的显示控件

    交付要求："载入参考图时，不进行窗口左右、上下拆分；而是在画面中
    某个地方增加一个画中画来显示角点检测的结果"。

    于是参考图不再另占一块屏幕，而是作为小窗叠在主画面的右下角，
    画中画里显示的是参考图 + 上面检出的角点（匹配点）。

    画中画本身只是一个 QPixmap，由主窗口在每次检测后刷新。

    画中画可以被点击（:attr:`pip_clicked`）—— 主窗口据此弹出
    "全屏查看姿态参考图"的选项。

    第二十二轮交付：画中画改成**浮于画面之上的可拖动小窗** ——
    按住左键可以把它拖到任意位置（左右、上下两个方向都能拖），
    拖动结束不触发点击（单击才触发 :attr:`pip_clicked`）。
    """

    #: 画中画被点击时发出
    pip_clicked = pyqtSignal()

    #: 画中画被拖动时发出（携带新的左上角坐标）
    pip_moved = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pip_pixmap = None
        self._pip_caption = ""
        #: 画中画宽度占控件宽度的比例
        self._pip_ratio = 0.32
        #: 画中画相对"默认右下角位置"的偏移（可拖动）
        self._pip_offset = (0, 0)
        #: 拖动过程的状态
        self._pip_dragging = False
        self._pip_press_pos = None
        self._pip_press_offset = (0, 0)

    # -- 外部接口 --------------------------------------------------
    def set_pip_pixmap(self, pixmap, caption: str = "") -> None:
        """设置画中画内容（``None`` 表示清除）"""
        self._pip_pixmap = pixmap
        self._pip_caption = caption or ""
        self.update()

    def clear_pip(self) -> None:
        self._pip_pixmap = None
        self._pip_caption = ""
        self._pip_offset = (0, 0)
        self.update()

    def has_pip(self) -> bool:
        return self._pip_pixmap is not None and not self._pip_pixmap.isNull()

    def pip_pixmap(self):
        """当前画中画的图像（没有则为 None）"""
        return self._pip_pixmap

    def pip_caption(self) -> str:
        """当前画中画标题文字"""
        return self._pip_caption

    def pip_offset(self):
        """画中画相对默认位置的偏移 ``(dx, dy)``"""
        return tuple(self._pip_offset)

    def reset_pip_position(self) -> None:
        """把画中画放回默认位置（右下角）"""
        self._pip_offset = (0, 0)
        self.update()

    # -- 鼠标事件 --------------------------------------------------
    def mousePressEvent(self, event):
        """画中画：单击 → pip_clicked；按住 → 开始拖动"""
        try:
            if event.button() == Qt.LeftButton:
                rect = self._pip_rect()
                if rect is not None and rect.contains(event.pos()):
                    self._pip_dragging = True
                    self._pip_press_pos = (event.x(), event.y())
                    self._pip_press_offset = tuple(self._pip_offset)
                    self.setCursor(Qt.ClosedHandCursor)
                    event.accept()
                    return
        except Exception:
            pass
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """拖动画中画（左右、上下都能拖）"""
        if not self._pip_dragging or self._pip_press_pos is None:
            super().mouseMoveEvent(event)
            return
        try:
            dx = event.x() - self._pip_press_pos[0]
            dy = event.y() - self._pip_press_pos[1]
            self._set_pip_offset(self._pip_press_offset[0] + dx,
                                 self._pip_press_offset[1] + dy)
        except Exception:
            pass

    def mouseReleaseEvent(self, event):
        """松开：位移很小算单击，否则算拖动"""
        if not self._pip_dragging:
            super().mouseReleaseEvent(event)
            return
        self._pip_dragging = False
        self._pip_press_pos = None
        self.setCursor(Qt.ArrowCursor)
        try:
            moved = abs(self._pip_offset[0] - self._pip_press_offset[0]) + \
                abs(self._pip_offset[1] - self._pip_press_offset[1])
            if moved < 5:
                # 单击（没拖动）→ 交给上层做"全屏/互换"之类的操作
                self.pip_clicked.emit()
        except Exception:
            pass

    def _set_pip_offset(self, dx: int, dy: int) -> None:
        """设置画中画偏移（自动夹在底图范围内，不会被拖出画面）"""
        rect = self._pip_rect()
        host = self._content_rect()
        if rect is None or host is None:
            self._pip_offset = (int(dx), int(dy))
            self.update()
            return
        # 默认位置（右下角）+ 偏移 = 期望位置，再夹回底图内
        base_x = rect.x() - self._pip_offset[0]
        base_y = rect.y() - self._pip_offset[1]
        x = base_x + int(dx)
        y = base_y + int(dy)
        x = max(host.x(), min(host.x() + host.width() - rect.width(), x))
        y = max(host.y(), min(host.y() + host.height() - rect.height(), y))
        self._pip_offset = (x - base_x, y - base_y)
        self.update()
        self.pip_moved.emit(x, y)

    # -- 绘制 ------------------------------------------------------
    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        try:
            self._draw_pip(painter)
        finally:
            painter.end()

    def _content_rect(self):
        """画中画依附的底图矩形；没有底图时就是控件本身"""
        return QRect(0, 0, self.width(), self.height())

    def _pip_rect(self):
        """画中画在控件里的矩形（默认贴底图右下角，可拖动偏移）"""
        pm = self._pip_pixmap
        if pm is None or pm.isNull():
            return None
        if pm.width() <= 0 or pm.height() <= 0:
            return None

        host = self._content_rect()
        if host is None or host.width() <= 0 or host.height() <= 0:
            return None

        target_w = max(80, int(host.width() * self._pip_ratio))
        target_h = int(pm.height() * (target_w / float(pm.width())))
        if target_h <= 0 or target_h >= host.height():
            return None
        margin = 8
        x = host.x() + host.width() - target_w - margin
        y = host.y() + host.height() - target_h - margin
        # 拖动偏移（夹在底图内）
        x += int(self._pip_offset[0])
        y += int(self._pip_offset[1])
        x = max(host.x(), min(host.x() + host.width() - target_w, x))
        y = max(host.y(), min(host.y() + host.height() - target_h, y))
        if x < host.x() or y < host.y():
            return None
        return QRect(x, y, target_w, target_h)

    def _draw_pip(self, painter):
        """把画中画画到 painter 上（子类复用，避免重复实现）"""
        pm = self._pip_pixmap
        if pm is None or pm.isNull():
            return
        rect = self._pip_rect()
        if rect is None:
            return

        painter.drawPixmap(rect, pm)
        painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
        painter.drawRect(rect)

        if self._pip_caption:
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(QRect(rect.x(), max(0, rect.y() - 22),
                                   rect.width(), 20),
                             Qt.AlignLeft | Qt.AlignVCenter, self._pip_caption)


class RoiCanvasLabel(PiPDisplayLabel):
    """
    支持在画面上拖拽绘制矩形框的显示控件（手动检测框）

    需求："可以在图片或者视频中手动绘制矩形框，然后在这个框内进行
    船舶检测、目标跟踪等操作，支持手动绘制多个矩形框"。

    交互：
    · 打开「绘制检测框」后，在画面上按住左键拖出一个矩形，松开即生效；
    · 框选范围用**图像像素坐标**保存（不是控件坐标），
      这样窗口缩放、画面分辨率变化都不会让框跑位；
    · 每新增一个框就发出 ``rois_changed``，主窗口据此触发框内检测；
    · 打开「去除检测框」后，同样是按住左键拖出矩形，但语义相反：
      落在这个矩形里的检测框会被**彻底剔除**（画面、面板、计数都没有）。
    """

    #: ROI 集合变化时发出（图像坐标的列表）
    rois_changed = pyqtSignal(list)

    #: 去除范围集合变化时发出（图像坐标的列表）
    erase_regions_changed = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rois = []          # 图像坐标 [(x1, y1, x2, y2), ...]
        self._erase_regions = []  # 图像坐标 [(x1, y1, x2, y2), ...]
        self._image_size = (0, 0)  # 当前画面的原始像素尺寸
        self._draw_enabled = False
        self._erase_enabled = False
        self._drag_start = None
        self._drag_now = None
        #: 原图（自己缩放绘制，不交给 QLabel 直接画）
        self._source_pixmap = None

    # -- 画面 ------------------------------------------------------
    def setPixmap(self, pm):
        """保存原图并重绘（画面按控件大小等比缩放，不裁切）"""
        self._source_pixmap = pm
        # 原图交给 QLabel 会按原始像素画（超出控件就裁掉一半），
        # 这里清空 QLabel 自己的 pixmap，改由 paintEvent 缩放绘制。
        super().setPixmap(QPixmap())
        self.update()

    def setText(self, text):  # noqa: N802 - 与 Qt 命名保持一致
        """设置占位文字（同时清掉画面）"""
        self._source_pixmap = None
        super().setText(text)
        self.update()

    def _content_rect(self):
        """画面在控件里的矩形（等比缩放后居中）；没有画面时返回 None"""
        geo = self._pixmap_geometry()
        if geo is None:
            return None
        return QRect(geo[0], geo[1], geo[2], geo[3])

    def source_pixmap(self):
        """当前画面的原图（缩放前）；没有画面时返回 None"""
        return self._source_pixmap

    # -- 外部接口 --------------------------------------------------
    def set_image_size(self, width: int, height: int) -> None:
        """告诉控件当前画面的原始像素尺寸（坐标换算要用）"""
        self._image_size = (int(width or 0), int(height or 0))

    def set_rois(self, rois) -> None:
        """设置 ROI 列表（图像坐标）"""
        cleaned = []
        for r in (rois or []):
            try:
                cleaned.append(tuple(int(v) for v in r))
            except (TypeError, ValueError):
                continue
        self._rois = cleaned
        self.update()

    def get_rois(self):
        """当前 ROI 列表（图像坐标）"""
        return list(self._rois)

    def set_draw_enabled(self, enabled: bool) -> None:
        """开关「拖拽画框」模式"""
        self._draw_enabled = bool(enabled)
        if not self._draw_enabled:
            self._drag_start = None
            self._drag_now = None
        # 两种拖拽模式互斥：不能同时"画检测框"和"画去除范围"
        if self._draw_enabled:
            self._erase_enabled = False
        self.setCursor(Qt.CrossCursor if self._draw_enabled else Qt.ArrowCursor)
        self.update()

    def is_draw_enabled(self) -> bool:
        return self._draw_enabled

    # -- 去除范围 --------------------------------------------------
    def set_erase_enabled(self, enabled: bool) -> None:
        """开关「拖拽画去除范围」模式

        交付需求："清除检测框的机制和绘制检测框的机制一样，需要我绘制区域，
        然后去除这个区域内的检测框" —— 交互方式完全一致，只是语义相反。
        """
        self._erase_enabled = bool(enabled)
        if not self._erase_enabled:
            self._drag_start = None
            self._drag_now = None
        if self._erase_enabled:
            self._draw_enabled = False
        self.setCursor(Qt.CrossCursor if self._erase_enabled else Qt.ArrowCursor)
        self.update()

    def is_erase_enabled(self) -> bool:
        return self._erase_enabled

    def set_erase_regions(self, regions) -> None:
        """设置去除范围列表（图像坐标）"""
        cleaned = []
        for r in (regions or []):
            try:
                cleaned.append(tuple(int(v) for v in r))
            except (TypeError, ValueError):
                continue
        self._erase_regions = cleaned
        self.update()

    def get_erase_regions(self):
        """当前去除范围列表（图像坐标）"""
        return list(self._erase_regions)

    # -- 坐标换算 --------------------------------------------------
    def _pixmap_geometry(self):
        """画面在控件里的实际矩形 (x, y, w, h)；没有画面时返回 None

        画面按**等比缩放**铺满控件（上下或左右留白），
        这样窗口变大（全屏）时画面跟着放大，而不是被裁掉一半。
        """
        pm = self._source_pixmap
        if pm is None or pm.isNull():
            return None
        pw, ph = pm.width(), pm.height()
        aw, ah = self.width(), self.height()
        if pw <= 0 or ph <= 0 or aw <= 0 or ah <= 0:
            return None
        scale = min(aw / float(pw), ah / float(ph))
        dw = max(1, min(aw, int(round(pw * scale))))
        dh = max(1, min(ah, int(round(ph * scale))))
        return ((aw - dw) // 2, (ah - dh) // 2, dw, dh)

    def _widget_to_image(self, wx: int, wy: int):
        """控件坐标 → 图像坐标；落在画面外返回 None"""
        geo = self._pixmap_geometry()
        if geo is None:
            return None
        px, py, pw, ph = geo
        iw, ih = self._image_size
        if iw <= 0 or ih <= 0:
            return None
        ix = (wx - px) * iw / float(pw)
        iy = (wy - py) * ih / float(ph)
        if ix < 0 or iy < 0 or ix >= iw or iy >= ih:
            return None
        return int(ix), int(iy)

    def _image_to_widget(self, ix: int, iy: int):
        """图像坐标 → 控件坐标"""
        geo = self._pixmap_geometry()
        if geo is None:
            return None
        px, py, pw, ph = geo
        iw, ih = self._image_size
        if iw <= 0 or ih <= 0:
            return None
        return (px + ix * pw / float(iw), py + iy * ph / float(ih))

    # -- 鼠标事件 --------------------------------------------------
    def mousePressEvent(self, event):
        if not (self._draw_enabled or self._erase_enabled):
            super().mousePressEvent(event)
            return
        if event.button() != Qt.LeftButton:
            return
        pos = self._widget_to_image(event.x(), event.y())
        if pos is None:
            return
        self._drag_start = pos
        self._drag_now = pos
        self.update()

    def mouseMoveEvent(self, event):
        if not (self._draw_enabled or self._erase_enabled) \
                or self._drag_start is None:
            super().mouseMoveEvent(event)
            return
        pos = self._widget_to_image(event.x(), event.y())
        if pos is None:
            return
        self._drag_now = pos
        self.update()

    def mouseReleaseEvent(self, event):
        if not (self._draw_enabled or self._erase_enabled) \
                or self._drag_start is None:
            super().mouseReleaseEvent(event)
            return
        start = self._drag_start
        pos = self._widget_to_image(event.x(), event.y())
        self._drag_start = None
        self._drag_now = None
        if pos is not None:
            x1, x2 = sorted((start[0], pos[0]))
            y1, y2 = sorted((start[1], pos[1]))
            if (x2 - x1) >= 8 and (y2 - y1) >= 8:
                if self._erase_enabled:
                    self._erase_regions.append((x1, y1, x2, y2))
                    self.erase_regions_changed.emit(list(self._erase_regions))
                else:
                    self._rois.append((x1, y1, x2, y2))
                    self.rois_changed.emit(list(self._rois))
        self.update()

    # -- 绘制 ------------------------------------------------------
    def paintEvent(self, event):
        # 先让 QLabel 画自己的底色（QSS 里的背景/边框）
        super().paintEvent(event)

        painter = QPainter(self)
        try:
            # 画面：等比缩放铺满控件（控件越大画面越大）
            geo = self._pixmap_geometry()
            if geo is not None and self._source_pixmap is not None:
                painter.drawPixmap(QRect(geo[0], geo[1], geo[2], geo[3]),
                                   self._source_pixmap)

            # 画中画（姿态参考图 + 角点），贴着画面右下角
            self._draw_pip(painter)

            # **范围不常驻显示**（交付反馈："绘制检测框时，不在画面中显示
            # （我只是给一个范围，不要显示在画面中）"）：画完之后不再画框，
            # 画面上只保留模型检出的船的检测框。
            # 这里只画**正在拖拽的那一个**框 —— 拖的时候必须有实时反馈，
            # 松开即消失。
            if not (self._drag_start and self._drag_now):
                return

            # 去除范围用红色，与"检测框"（紫色）区分开
            if self._erase_enabled:
                pen = QPen(QColor(235, 70, 70), 2, Qt.DashLine)
            else:
                pen = QPen(QColor(200, 60, 220), 2, Qt.DashLine)
            painter.setPen(pen)
            font = QFont(self.font())
            font.setPointSize(10)
            font.setBold(True)
            painter.setFont(font)

            x1, x2 = sorted((self._drag_start[0], self._drag_now[0]))
            y1, y2 = sorted((self._drag_start[1], self._drag_now[1]))
            p1 = self._image_to_widget(x1, y1)
            p2 = self._image_to_widget(x2, y2)
            if p1 is not None and p2 is not None:
                painter.drawRect(QRect(int(p1[0]), int(p1[1]),
                                       int(p2[0] - p1[0]),
                                       int(p2[1] - p1[1])))
        finally:
            painter.end()
