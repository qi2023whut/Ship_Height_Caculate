# UI/panels_settings.py
"""
设置面板（外观 / 偏好 / 数据）

交付给企业时，这一页是"运维入口"，只放**操作员能改、且改了有影响**的东西：

* **外观**：跟随系统 / 明亮 / 黑暗，界面缩放（滑块，50% ~ 150% 连续可调）
* **偏好**：检测频率、是否自动入库、删除前是否确认等，会持久化到磁盘
* **数据**：数据库位置、导出全部记录、打开数据目录

（原来还有「自检」和「运行环境」两张表 —— 逐项依赖状态、操作系统 / Python /
各依赖版本。交付反馈认为这些对操作员没有决策价值，已整体删除；
真正影响作业的"能不能用"在检测流程里就地提示。）
"""
from __future__ import annotations

import os
import tempfile
import sys
from typing import List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from .prefs import DETECT_HZ_STEPS, AppPreferences
from .scale_slider import ScaleSlider
from .style import (
    THEME_DARK, THEME_LABELS, THEME_LIGHT, THEME_SYSTEM, get_ui_scale, scale_px,
)


def _open_in_explorer(path: str) -> None:
    """在系统文件管理器里打开目录（或定位到文件）"""
    if not path:
        return
    try:
        target = path if os.path.isdir(path) else os.path.dirname(path)
        if not target or not os.path.isdir(target):
            return
        if sys.platform.startswith('win'):
            os.startfile(target)  # type: ignore[attr-defined]
        elif sys.platform == 'darwin':
            os.system(f'open "{target}"')
        else:
            os.system(f'xdg-open "{target}"')
    except Exception:
        pass


def _human_size(num_bytes: float) -> str:
    """把字节数转成人能看的字符串"""
    try:
        value = float(num_bytes)
        for unit in ('B', 'KB', 'MB', 'GB'):
            if value < 1024 or unit == 'GB':
                return f'{value:.1f} {unit}'
            value /= 1024
    except Exception:
        return '--'
    return '--'


def _dir_size(path: str) -> float:
    """目录占用总字节数（递归）"""
    total = 0.0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
    except Exception:
        pass
    return total


# ---------------------------------------------------------------------------
# 默认路径（用于浏览对话框的初始位置；真正生效的路径由 app_paths 决定）
# ---------------------------------------------------------------------------
def _default_data_dir() -> str:
    from Core.utils.app_paths import get_data_dir
    return get_data_dir()


def _default_logs_dir() -> str:
    from Core.utils.app_paths import get_logs_dir
    return get_logs_dir()


def _default_export_dir() -> str:
    from Core.utils.app_paths import get_export_dir
    return get_export_dir()


class SettingsPanel(QWidget):
    """
    设置面板

    :param window: 主窗口（用于读写主窗口上的控件）
    :param db_manager: 数据库管理器
    :param detector: 检测器
    """

    def __init__(self, window=None, db_manager=None, detector=None, parent=None):
        super().__init__(parent)
        self.window = window
        self.db_manager = db_manager
        self.detector = detector
        # 复用主窗口的偏好对象：另起一个 AppPreferences.load() 会得到
        # **另一份内存副本**，勾选"自动入库 / 记录指标样本"之类的开关
        # 要到重启才生效。这里直接共用同一个对象，改动立即可见。
        win_prefs = getattr(window, 'prefs', None)
        self.prefs: AppPreferences = win_prefs if win_prefs is not None \
            else AppPreferences.load()

        #: 存储路径输入框的标签（顺序即表单顺序）
        self._path_labels = {
            'db_path': '数据库文件:',
            'logs_dir': '日志目录:',
            'export_dir': '导出目录:',
        }

        self._build_ui()
        self._load_from_prefs()
        self.refresh_info()

    # ==================================================================
    # 界面
    # ==================================================================
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(scale_px(12), scale_px(12), scale_px(12), scale_px(12))
        root.setSpacing(scale_px(10))

        top_row = QVBoxLayout()
        top_row.setSpacing(scale_px(10))

        # ---- 外观 ----
        look_group = QGroupBox("外观")
        look_form = QFormLayout(look_group)
        look_form.setContentsMargins(scale_px(12), scale_px(10),
                                     scale_px(12), scale_px(10))
        look_form.setSpacing(scale_px(8))

        self.theme_combo = QComboBox()
        for key in (THEME_SYSTEM, THEME_LIGHT, THEME_DARK):
            self.theme_combo.addItem(THEME_LABELS[key], key)
        self.theme_combo.setToolTip(
            "「跟随系统」会读取操作系统的深/浅色设置；\n"
            "夜班值班建议固定为「黑暗」，避免白底刺眼。")
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        look_form.addRow("主题:", self.theme_combo)

        # 界面缩放：**滑块**，50% ~ 150% 连续可调。
        # 原来是五档下拉框，交付要求改成可以拖动的连续比例。
        # 缩放入口只保留这一处（顶栏不再放滑块）。
        self.scale_slider = ScaleSlider('界面缩放:')
        # 启动一律 100%（不跟随上次的缩放）
        self.scale_slider.setValue(int(round(get_ui_scale() * 100)))
        # 拖动时只更新读数与偏好，松手才重建界面
        self.scale_slider.scaleChanged.connect(self._on_scale_preview)
        self.scale_slider.scaleCommitted.connect(self._on_scale_changed)
        look_form.addRow(self.scale_slider)

        look_btn = QHBoxLayout()
        self.reset_look_btn = QPushButton("恢复默认外观")
        self.reset_look_btn.setProperty("variant", "secondary")
        self.reset_look_btn.clicked.connect(self._on_reset_look)
        look_btn.addWidget(self.reset_look_btn)
        look_btn.addStretch()
        look_form.addRow(look_btn)

        # 外观 / 运行偏好上下排布：并排时每张卡只分到一半宽度，
        # 缩放到 150% 后 "界面缩放:" 这类标签就被压扁、显示不全。
        top_row.addWidget(look_group)

        # ---- 运行偏好 ----
        pref_group = QGroupBox("运行偏好")
        pref_form = QFormLayout(pref_group)
        pref_form.setContentsMargins(scale_px(12), scale_px(10),
                                     scale_px(12), scale_px(10))
        pref_form.setSpacing(scale_px(8))

        self.freq_combo = QComboBox()
        for hz in DETECT_HZ_STEPS:
            self.freq_combo.addItem(f'{hz} Hz', hz)
        self.freq_combo.setToolTip("视频模式下的检测频率（每秒检测几帧）")
        pref_form.addRow("检测频率:", self.freq_combo)

        self.autosave_check = QCheckBox("测量结果自动写入数据库")
        pref_form.addRow(self.autosave_check)

        self.metric_check = QCheckBox("采集精度统计样本")
        self.metric_check.setToolTip(
            "在「精度统计」里累积误差改正前/后的对比指标")
        pref_form.addRow(self.metric_check)

        self.confirm_check = QCheckBox("删除记录前弹出确认框")
        pref_form.addRow(self.confirm_check)

        self.restore_dir_check = QCheckBox("启动时回到上次打开的目录")
        pref_form.addRow(self.restore_dir_check)

        top_row.addWidget(pref_group)
        root.addLayout(top_row)

        # ---- 数据与存储 ----
        #
        # 原来这里还有「自检」表（模型 / OCR / 数据库 / 相机参数 / 超分 / 硬件
        # 的逐项状态）和一张「运行环境」表（操作系统 / Python / 各依赖版本）。
        # 交付反馈：这两张表对操作员没有决策价值 —— 真正影响作业的"能不能用"
        # 已经在检测流程里就地提示了（缺参数、缺模型都会弹明确的信息），
        # 所以整块删除，设置页只保留"能改的东西"。
        data_group = QGroupBox("数据与存储")
        data_layout = QVBoxLayout(data_group)
        data_layout.setContentsMargins(scale_px(12), scale_px(10),
                                       scale_px(12), scale_px(10))
        data_layout.setSpacing(scale_px(6))

        # 存储路径可改（不写死）
        path_form = QFormLayout()
        path_form.setContentsMargins(0, 0, 0, 0)
        path_form.setSpacing(scale_px(6))
        path_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)

        self.db_path_edit = self._mk_path_row(
            path_form, 'db_path',
            "数据库文件（.db）。留空 = 使用项目内默认位置",
            self._on_browse_db)
        self.logs_dir_edit = self._mk_path_row(
            path_form, 'logs_dir',
            "日志目录。留空 = 使用项目内默认位置",
            self._on_browse_logs)
        self.export_dir_edit = self._mk_path_row(
            path_form, 'export_dir',
            "导出目录（CSV / 报告）。留空 = 使用项目内默认位置",
            self._on_browse_export)
        data_layout.addLayout(path_form)

        # 明确告诉用户"不改动就存在哪里" —— 默认全部落在项目内的 DataBase/ 下。
        self.storage_hint = QLabel()
        self.storage_hint.setProperty("role", "caption")
        self.storage_hint.setWordWrap(True)
        # 自动换行的 QLabel 默认会把 minimumSizeHint 设成"整段文字不换行"的宽度，
        # 路径越长这个宽度越大，最后把整张卡片撑出框。这里给一个明确的最小宽度，
        # 让它按实际宽度折行（QLabel 用的是 WrapAtWordBoundaryOrAnywhere，
        # 长路径也能断行）。
        self.storage_hint.setMinimumWidth(scale_px(120))
        self.storage_hint.setToolTip(
            "不修改上面的路径时，数据库、日志、导出文件都存放在项目内的 "
            "DataBase 目录里。")
        data_layout.addWidget(self.storage_hint)

        path_btn = QHBoxLayout()
        self.apply_paths_btn = QPushButton("应用存储路径")
        self.apply_paths_btn.setProperty("variant", "secondary")
        self.apply_paths_btn.setToolTip(
            "立即切换到新的数据库 / 日志 / 导出位置，并保存到设置文件")
        self.apply_paths_btn.clicked.connect(self._on_apply_paths)
        self.reset_paths_btn = QPushButton("恢复默认路径")
        self.reset_paths_btn.setProperty("variant", "ghost")
        self.reset_paths_btn.clicked.connect(self._on_reset_paths)
        path_btn.addWidget(self.apply_paths_btn)
        path_btn.addWidget(self.reset_paths_btn)
        path_btn.addStretch()
        data_layout.addLayout(path_btn)

        self.data_table = self._mk_table(['位置', '路径', '大小'], stretch_col=1)
        data_layout.addWidget(self.data_table)

        data_btn = QHBoxLayout()
        self.export_btn = QPushButton("导出全部测量记录")
        self.export_btn.setProperty("variant", "secondary")
        self.export_btn.clicked.connect(self._on_export_all)
        self.open_data_btn = QPushButton("打开数据目录")
        self.open_data_btn.setProperty("variant", "secondary")
        self.open_data_btn.clicked.connect(self._on_open_data_dir)
        self.backup_btn = QPushButton("备份数据库")
        self.backup_btn.setProperty("variant", "secondary")
        self.backup_btn.setToolTip("备份全部测量、航迹、统计与预警数据，测量可以继续进行")
        self.backup_btn.clicked.connect(self._on_backup_database)
        self._backup_thread = None
        self.save_prefs_btn = QPushButton("保存设置")
        self.save_prefs_btn.clicked.connect(self._on_save_prefs)
        for b in (self.export_btn, self.backup_btn, self.open_data_btn, self.save_prefs_btn):
            data_btn.addWidget(b)
        data_btn.addStretch()
        data_layout.addLayout(data_btn)
        root.addWidget(data_group, 1)

        # ---- 关于 ----
        #
        # 第二十四轮删除：用户要求设置页**不显示**这段提示
        # （"智测千帆——基于视觉感知的XXXX，本页面所有设置xxxx"）。
        # 提示信息对操作没有帮助，反而把设置页底部撑出一块空白。
        # 版权与版本信息仍在窗口标题栏（`UI/main_window.py`）里。

    @staticmethod
    def _mk_table(headers: List[str], stretch_col: Optional[int] = None) -> QTableWidget:
        """
        造一个信息表格

        列宽策略：**按内容自适应**（ResizeToContents），只有指定的那一列
        （``stretch_col``）拉伸占满剩余宽度。

        之前用 ``setStretchLastSection(True)``，它会把最后一列的
        ResizeToContents **覆盖掉**，于是最后一列被压得比文字还窄
        （例如"值"列只剩 112px，"Windows 10 (AMD64)" 直接被截断）。
        改成显式指定拉伸列，各列职责就清楚了。
        """
        table = QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.setTextElideMode(Qt.ElideRight)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setStretchLastSection(False)
        if stretch_col is not None and 0 <= stretch_col < len(headers):
            header.setSectionResizeMode(stretch_col, QHeaderView.Stretch)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        return table

    # ------------------------------------------------------------------
    def _mk_path_row(self, form: QFormLayout, attr: str,
                     tooltip: str, browse_cb) -> QLineEdit:
        """在表单里放一行「标签 + 路径输入框 + 浏览按钮」"""
        row = QHBoxLayout()
        row.setSpacing(scale_px(6))

        edit = QLineEdit()
        edit.setPlaceholderText('留空 = 使用默认位置')
        edit.setToolTip(tooltip)
        edit.setClearButtonEnabled(True)
        row.addWidget(edit, 1)

        btn = QPushButton('浏览…')
        btn.setProperty('variant', 'secondary')
        btn.setToolTip(tooltip)
        btn.clicked.connect(browse_cb)
        row.addWidget(btn)

        form.addRow(self._path_labels[attr], row)
        return edit

    # ------------------------------------------------------------------
    # 存储路径
    # ------------------------------------------------------------------
    def _on_browse_db(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, '选择数据库文件', self.db_path_edit.text() or
            os.path.join(_default_data_dir(), 'ship_measurements.db'),
            'SQLite 数据库 (*.db *.sqlite *.sqlite3)')
        if path:
            self.db_path_edit.setText(os.path.abspath(path))

    def _on_browse_logs(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, '选择日志目录', self.logs_dir_edit.text() or _default_logs_dir())
        if path:
            self.logs_dir_edit.setText(os.path.abspath(path))

    def _on_browse_export(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, '选择导出目录', self.export_dir_edit.text() or _default_export_dir())
        if path:
            self.export_dir_edit.setText(os.path.abspath(path))

    def _on_apply_paths(self) -> None:
        """把界面上的路径设置真正应用下去（并保存）"""
        from Core.utils.app_paths import apply_path_overrides, resolve_database_path

        paths = {
            'db_path': self.db_path_edit.text().strip(),
            'logs_dir': self.logs_dir_edit.text().strip(),
            'export_dir': self.export_dir_edit.text().strip(),
        }
        db = getattr(self.window, 'db_manager', None) or self.db_manager
        old_paths = {key: getattr(self.prefs, key) for key in paths}
        old_db = db.db_path if db else None
        try:
            for folder in (paths['logs_dir'], paths['export_dir']):
                if folder:
                    os.makedirs(folder, exist_ok=True)
                    with tempfile.TemporaryFile(dir=folder):
                        pass
            target = resolve_database_path(paths['db_path'])
            if db is None or not db.switch_path(target):
                raise OSError(f'无法打开或写入数据库 {target}')
            self.prefs.update(**paths)
            if not self.prefs.save():
                raise OSError('无法保存偏好文件')
        except Exception as exc:
            self.prefs.update(**old_paths)
            if db and old_db != db.db_path and not db.switch_path(old_db):
                exc = OSError(f'{exc}，原数据库恢复失败，请停止测量并检查存储')
            QMessageBox.warning(self, '设置', f'应用存储路径失败：{exc}')
            return

        apply_path_overrides(paths)
        self.db_manager = db
        self.refresh_info()
        self._refresh_storage_hint()
        self._sync_prefs_to_window()
        QMessageBox.information(
            self, '设置', f'存储路径已应用并保存。\n数据库：{target}\n旧记录仍在原数据库中。')

    def _on_reset_paths(self) -> None:
        """清空三个输入框并回到默认位置"""
        self.db_path_edit.clear()
        self.logs_dir_edit.clear()
        self.export_dir_edit.clear()
        self._on_apply_paths()


    # ==================================================================
    # 偏好读写
    # ==================================================================
    def _load_from_prefs(self) -> None:
        """把磁盘上的偏好灌到界面控件上"""
        for widget, setter in (
            (self.theme_combo, lambda w, v: w.setCurrentIndex(w.findData(v))),
            (self.freq_combo, lambda w, v: w.setCurrentIndex(w.findData(v))),
        ):
            try:
                widget.blockSignals(True)
                if widget is self.theme_combo:
                    setter(widget, self.prefs.theme)
                else:
                    setter(widget, int(self.prefs.detect_hz))
                widget.blockSignals(False)
            except Exception:
                pass

        # 缩放滑块（不是下拉框，没有 findData）
        try:
            self.scale_slider.setValue(int(round(get_ui_scale() * 100)))
        except Exception:
            pass

        for widget, value in (
            (self.autosave_check, self.prefs.autosave_to_db),
            (self.metric_check, self.prefs.record_metric_samples),
            (self.confirm_check, self.prefs.confirm_delete),
            (self.restore_dir_check, self.prefs.auto_load_last_dir),
        ):
            try:
                widget.blockSignals(True)
                widget.setChecked(bool(value))
                widget.blockSignals(False)
            except Exception:
                pass

        # 存储路径
        for edit, value in (
            (self.db_path_edit, self.prefs.db_path),
            (self.logs_dir_edit, self.prefs.logs_dir),
            (self.export_dir_edit, self.prefs.export_dir),
        ):
            try:
                edit.setText(str(value or ''))
            except Exception:
                pass

        self._refresh_storage_hint()

    def _refresh_storage_hint(self) -> None:
        """提示"不改动路径时数据存在哪儿"。"""
        label = getattr(self, 'storage_hint', None)
        if label is None:
            return
        try:
            from Core.utils.app_paths import display_path, get_storage_root
            root = display_path(get_storage_root())
            custom = any(str(v or '').strip() for v in (
                self.prefs.db_path, self.prefs.logs_dir, self.prefs.export_dir))
            if custom:
                text = f"已自定义存储位置；未自定义的部分仍使用项目内 {root}。"
            else:
                text = (f"未修改路径时，数据库、日志、导出文件全部存放在项目内的 "
                        f"{root} 目录下。")
            label.setText(text)
        except Exception as exc:
            print(f"[设置] 存储路径提示刷新失败: {exc}")

    def _collect_prefs(self) -> AppPreferences:
        """从界面控件收集偏好"""
        try:
            self.prefs.theme = str(self.theme_combo.currentData() or THEME_SYSTEM)
        except Exception:
            pass
        try:
            self.prefs.ui_scale = float(self.scale_slider.scale())
        except Exception:
            pass
        try:
            self.prefs.detect_hz = int(self.freq_combo.currentData() or 1)
        except Exception:
            pass
        for attr, widget in (
            ('autosave_to_db', self.autosave_check),
            ('record_metric_samples', self.metric_check),
            ('confirm_delete', self.confirm_check),
            ('auto_load_last_dir', self.restore_dir_check),
        ):
            try:
                setattr(self.prefs, attr, bool(widget.isChecked()))
            except Exception:
                pass
        return self.prefs

    def _on_save_prefs(self) -> None:
        """保存偏好到磁盘"""
        self._collect_prefs()
        if any(getattr(self.prefs, key) != getattr(self, key + '_edit').text().strip()
               for key in ('db_path', 'logs_dir', 'export_dir')):
            self._on_apply_paths()
            return
        if self.prefs.save():
            self._sync_prefs_to_window()
            QMessageBox.information(self, '设置', '设置已保存。')
        else:
            QMessageBox.warning(self, '设置', '保存失败，请检查用户数据目录的写权限。')

    def _sync_prefs_to_window(self) -> None:
        """把偏好同步到主窗口（检测频率等）"""
        win = self.window
        if win is None:
            return
        try:
            win.detect_hz = int(self.prefs.detect_hz)
        except Exception:
            pass
        try:
            combo = getattr(win, 'freq_combo', None)
            if combo is not None:
                # 与顶栏操作共用信号，立即更新检测器和正在播放的视频。
                combo.setCurrentIndex(combo.findData(int(self.prefs.detect_hz)))
        except Exception:
            pass

    # ==================================================================
    # 主题 / 缩放
    # ==================================================================
    def _on_theme_changed(self) -> None:
        """切换主题 → 立即重刷样式表"""
        theme = str(self.theme_combo.currentData() or THEME_SYSTEM)
        self.prefs.theme = theme
        self.prefs.save()
        win = self.window
        if win is None:
            return
        try:
            from PyQt5.QtWidgets import QApplication
            from .style import apply_theme, get_main_stylesheet
            app = QApplication.instance()
            apply_theme(app, theme)
            # 主窗口自己持有一份**窗口级**样式表，它的优先级高于
            # application 级 —— 不跟着换，窗口就会一直显示旧主题。
            # （原来写的是 win.setStyleSheet(win.styleSheet())，
            #   等于把旧的那份又贴回去，永远切不动。）
            win.setStyleSheet(get_main_stylesheet())
            # 富文本区域（检测结果）用的是另一套内联颜色，也要跟着换
            win._refresh_html_panels()
        except Exception as exc:
            print(f"[设置] 切换主题失败: {exc}")

    def _on_scale_preview(self, scale: float = None) -> None:
        """拖动缩放滑块过程中：只更新读数与偏好（不重建界面）

        缩放滑块只存在于设置页，拖动过程中不做任何镜像同步 ——
        真正生效在松手时（``_on_scale_changed``）。
        """
        try:
            value = float(self.scale_slider.scale() if scale is None else scale)
            self.prefs.ui_scale = value
        except Exception:
            pass

    def _on_scale_changed(self, scale: Optional[float] = None) -> None:
        """设置页里的缩放滑块松手 → 复用主窗口的重建逻辑

        :param scale: 缩放系数（0.5 ~ 1.5）；None 表示从滑块读当前值
        """
        if scale is None:
            scale = self.scale_slider.scale()
        scale = float(scale)
        self.prefs.ui_scale = scale
        self.prefs.save()
        win = self.window
        if win is None:
            return
        try:
            win._on_ui_scale_changed(scale)
        except Exception as exc:
            print(f"[设置] 应用缩放失败: {exc}")

    def _on_reset_look(self) -> None:
        """恢复默认外观（100% + 跟随系统）"""
        self.prefs.theme = THEME_SYSTEM
        self.prefs.ui_scale = 1.0
        self.prefs.save()
        self._load_from_prefs()
        self._on_theme_changed()
        self._on_scale_changed(1.0)

    # ==================================================================
    # 数据位置
    # ==================================================================
    def refresh_info(self) -> None:
        """刷新数据位置表"""
        self._fill_data_locations()

    def _fill_data_locations(self) -> None:
        """数据位置表（显示**当前生效**的路径）

        项目内的路径显示成**相对路径**（``DataBase/data/xxx.db``）——
        交付要求"路径跟着项目走"：写死盘符对别的电脑毫无意义。
        完整绝对路径放进悬浮提示里，需要时仍能查看/复制。
        """
        from Core.utils.app_paths import (display_path, get_database_path,
                                         get_export_dir, get_logs_dir,
                                         get_models_dir, get_user_data_root)
        rows = [
            ('数据库', get_database_path()),
            ('导出目录', get_export_dir()),
            ('日志', get_logs_dir()),
            ('用户数据', get_user_data_root()),
            ('模型', get_models_dir()),
        ]
        self.data_table.setRowCount(len(rows))
        for r, (name, path) in enumerate(rows):
            exists = os.path.exists(path)
            size = _dir_size(path) if os.path.isdir(path) else (
                os.path.getsize(path) if exists else 0)
            self.data_table.setItem(r, 0, QTableWidgetItem(name))
            # 路径往往比列宽长，Qt 会显示成 "…"；完整路径放到 tooltip，
            # 鼠标悬停即可复制/查看，不会被截断后无从查证。
            path_item = QTableWidgetItem(display_path(path))
            path_item.setToolTip(str(path))
            self.data_table.setItem(r, 1, path_item)
            size_item = QTableWidgetItem(
                _human_size(size) if exists else '不存在')
            size_item.setToolTip(f'{size} 字节')
            self.data_table.setItem(r, 2, size_item)

    # ==================================================================
    # 数据操作
    # ==================================================================
    def _on_export_all(self) -> None:
        """导出全部测量记录为 CSV"""
        if self.db_manager is None:
            QMessageBox.warning(self, '设置', '数据库未初始化。')
            return
        from Core.utils.app_paths import get_export_dir
        default_csv = os.path.join(get_export_dir(), 'measurements_all.csv')
        path, _ = QFileDialog.getSaveFileName(
            self, '导出全部测量记录', default_csv, 'CSV 文件 (*.csv)')
        if not path:
            return
        try:
            count = self.db_manager.export_measurements_csv(path)
            if count:
                QMessageBox.information(self, '设置', f'已导出 {count} 条记录到\n{path}')
            else:
                QMessageBox.information(self, '设置', '数据库里还没有测量记录。')
        except Exception as exc:
            QMessageBox.warning(self, '设置', f'导出失败：{exc}')

    def _on_open_data_dir(self) -> None:
        """在文件管理器里打开项目内的数据根目录（DataBase/）"""
        from Core.utils.app_paths import get_storage_root
        _open_in_explorer(get_storage_root())

    def _on_backup_database(self) -> None:
        if self.db_manager is None or self._backup_thread is not None:
            return
        try:
            from datetime import datetime
            from Core.utils.app_paths import get_export_dir
            from .threads.database import DatabaseBackupThread
            default_path = os.path.join(
                get_export_dir(), f'ship_backup_{datetime.now():%Y%m%d_%H%M%S}.db')
            path, _ = QFileDialog.getSaveFileName(
                self, '备份数据库', default_path, 'SQLite 数据库 (*.db)')
            if not path:
                return
            if not path.lower().endswith(('.db', '.sqlite', '.sqlite3')):
                path += '.db'
            worker = DatabaseBackupThread(self.db_manager, path, self)
            self._closing = False
            self._backup_thread = worker
            worker.finished.connect(self._on_backup_finished)
            worker.finished.connect(worker.deleteLater)
            self.backup_btn.setText('正在备份…')
            for button in (self.backup_btn, self.apply_paths_btn, self.reset_paths_btn):
                button.setEnabled(False)
            worker.start()
        except Exception as exc:
            self._backup_thread = None
            self.backup_btn.setText('备份数据库')
            for button in (self.backup_btn, self.apply_paths_btn, self.reset_paths_btn):
                button.setEnabled(True)
            QMessageBox.warning(self, '备份失败', str(exc))

    def _on_backup_finished(self) -> None:
        worker = self._backup_thread
        if worker is None:
            return
        self._backup_thread = None
        self.backup_btn.setText('备份数据库')
        for button in (self.backup_btn, self.apply_paths_btn, self.reset_paths_btn):
            button.setEnabled(True)
        if getattr(self, '_closing', False):
            return
        if worker.success:
            QMessageBox.information(self, '备份完成', f'数据库已完整备份到：\n{worker.target}')
        elif not worker.cancelled:
            QMessageBox.warning(self, '备份失败', worker.error)

    def stop_background_tasks(self) -> None:
        self._closing = True
        worker = self._backup_thread
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.wait()

