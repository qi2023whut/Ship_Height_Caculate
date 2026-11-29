# UI/dialogs.py
"""
界面对话框与可复用控件

- MMSIDistanceDialog：AIS 船舶距离计算窗口
- DragDropLabel：支持拖拽上传的标签控件
"""
import os

from PyQt5.QtCore import Qt, pyqtSignal, QRect
from PyQt5.QtGui import (QColor, QDragEnterEvent, QDropEvent, QPainter,
                         QPen, QPixmap, QFont)
from PyQt5.QtWidgets import (
    QDialog, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel,
    QLineEdit, QMessageBox, QPushButton, QAbstractItemView, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from Core.distance.integrated_distance_calculator import (  # type: ignore
    AISDataReader, CAMERA_LAT, CAMERA_LON, haversine,
)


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
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pip_pixmap = None
        self._pip_caption = ""
        #: 画中画宽度占控件宽度的比例
        self._pip_ratio = 0.32

    # -- 外部接口 --------------------------------------------------
    def set_pip_pixmap(self, pixmap, caption: str = "") -> None:
        """设置画中画内容（``None`` 表示清除）"""
        self._pip_pixmap = pixmap
        self._pip_caption = caption or ""
        self.update()

    def set_pip_caption(self, caption: str) -> None:
        self._pip_caption = caption or ""
        self.update()

    def clear_pip(self) -> None:
        self._pip_pixmap = None
        self._pip_caption = ""
        self.update()

    def has_pip(self) -> bool:
        return self._pip_pixmap is not None and not self._pip_pixmap.isNull()

    # -- 绘制 ------------------------------------------------------
    def paintEvent(self, event):
        super().paintEvent(event)
        pm = self._pip_pixmap
        if pm is None or pm.isNull():
            return
        if pm.width() <= 0 or pm.height() <= 0:
            return

        painter = QPainter(self)
        try:
            target_w = max(80, int(self.width() * self._pip_ratio))
            target_h = int(pm.height() * (target_w / float(pm.width())))
            if target_h <= 0 or target_h >= self.height():
                return
            margin = 8
            x = self.width() - target_w - margin
            y = self.height() - target_h - margin
            if x < 0 or y < 0:
                return

            painter.drawPixmap(QRect(x, y, target_w, target_h), pm)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 2))
            painter.drawRect(QRect(x, y, target_w, target_h))

            if self._pip_caption:
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(QRect(x, max(0, y - 22), target_w, 20),
                                 Qt.AlignLeft | Qt.AlignVCenter, self._pip_caption)
        finally:
            painter.end()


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
        """返回 (左上角 x, 左上角 y, 宽, 高)；没有画面时返回 None"""
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        pw, ph = pm.width(), pm.height()
        if pw <= 0 or ph <= 0:
            return None
        # frame_label 的对齐方式是 AlignCenter，画面正好居中
        return ((self.width() - pw) // 2, (self.height() - ph) // 2, pw, ph)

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
        super().paintEvent(event)

        painter = QPainter(self)
        try:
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
