# UI/mixins/common.py
"""
主窗口各 mixin 组共用的导入

把这些名字集中放在一处，各 mixin 用 `from .common import *` 引入，
避免每个文件重复一大段 import，也避免漏掉某个名字导致运行期 NameError。
"""
import os
import sys
import cv2
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QLineEdit, QGroupBox,
    QGridLayout, QScrollArea, QSplitter, QTextEdit,
    QSizePolicy, QCheckBox, QComboBox, QTabWidget, QTabBar,
    QProgressBar, QFrame, QButtonGroup, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QDateTimeEdit,
    QAbstractItemView, QMessageBox, QDialog, QSpinBox,
)
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPalette, QDragEnterEvent, QDropEvent,
    QFontDatabase, QFontMetrics, QIntValidator,
)
from PyQt5.QtCore import (Qt, QThread, pyqtSignal, QTimer, QDateTime, QDate,
                         QTime, QMimeData)

# 可排序的表格单元放在中立模块里（避免 panels_stats ↔ mixins 的循环导入）
from ..table_items import SortableTableItem  # noqa: F401


from Core.measurement.detector import ShipDetector  # type: ignore
from Core.hardware.hardware_interface import (  # type: ignore
    HardwareManager, HardwareType, get_hardware_manager,
)
from Core.database import DatabaseManager  # type: ignore
from Core.tracking.types import TrackState  # type: ignore
from Core.utils.app_paths import (  # type: ignore
    get_logs_dir, list_model_files, list_segmentation_model_files,
)
from Core.utils.timeparse import parse_timestamp_ms  # type: ignore
from Core.distance.integrated_distance_calculator import (  # type: ignore
    AISDataReader, CAMERA_LAT, CAMERA_LON, haversine,
)

from ..dialogs import (DragDropLabel, MMSIDistanceDialog, PiPDisplayLabel,
                      RoiCanvasLabel)
from ..panels import (
    EnhancedDisplayPanel, ErrorCorrectionPanel, MeasurementHistoryPanel,
)
from ..threads import ImageExtractThread, VideoProcessThread

#: 视频进度滑块的量程（千分比）。
#:
#: 滑块量程固定，不再随视频长度变化：进度比例 = value / 最大值。
#: 百分比进度条、时间标签都由**同一个比例**驱动，两者必然同步。
VIDEO_SLIDER_RANGE = 1000
