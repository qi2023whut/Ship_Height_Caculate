# UI/panels_alert.py
"""
桥梁超高预警面板

一个独立的「超限预警」功能页，做四件事：

1. **设净空**：填上桥梁通航净空（比如 30 m）
2. **定等级**：每一档用**绝对高度**触发（净空 30 m → 一级 25 / 二级 28 / 三级 30），
   可以在表里逐档改成现场要的高度
3. **配预警**：联系人（姓名/电话/关注等级）
4. **看记录**：所有超高事件按时间倒序列出，可标记为已处理、可导出 CSV

记录只留"那一刻发生了什么"的轻量字段（时间、MMSI、高度、等级、来源文件路径），
**不存图片快照** —— 视频逐帧截图会迅速吃光内存，需要回看时按
source_path + frame_index 回到原视频里翻更省事。
"""
from __future__ import annotations

import csv
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from Core.alerting.config import (
    LEVEL_ORDER, BridgeAlertConfig,
)
from .style import scale_px


def _mk_table(headers: List[str], stretch_col: Optional[int] = None) -> QTableWidget:
    """
    建一个表格（统一样式）

    列宽策略：按内容自适应，只有指定的那一列拉伸占满剩余宽度。
    不用 ``setStretchLastSection(True)`` —— 它会覆盖最后一列的
    ResizeToContents，把"已处理"这种短列拉成一大片空白。
    """
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    # **多选**。
    #
    # 第三十二轮之前这里是 SingleSelection：界面上写着「处理选中」「删除选中」，
    # 提示语也是"选中的**这几条**"，但单选模式下用户按住 Ctrl 再点另一行，
    # Qt 会把上一行的选择清掉 —— 最后永远只有一行被处理，
    # 用户看到的就是"我选了好几条，处理完还有几条没处理"。
    #
    # 事件表是多行记录表，"处理选中 / 删除选中"这两个按钮也都是复数语义，
    # 所以必须给 ExtendedSelection（Ctrl 加选、Shift 连选）。
    table.setSelectionMode(QAbstractItemView.ExtendedSelection)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.verticalHeader().setVisible(False)
    table.setTextElideMode(Qt.ElideRight)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeToContents)
    header.setStretchLastSection(False)
    if stretch_col is not None and 0 <= stretch_col < len(headers):
        header.setSectionResizeMode(stretch_col, QHeaderView.Stretch)
    table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    # 表格的自然最小宽度是"所有列宽之和"，列一多整页就被撑宽，
    # 缩放到 125%/150% 时把窗口顶出屏幕。这里给一个下限，
    # 列放不下时表格自己出横向滚动条，页面宽度不再被撑。
    table.setMinimumWidth(scale_px(260))
    return table


class _AddLevelDialog(QDialog):
    """
    新增预警等级时弹出的输入框

    以前新增一档只能"自动 +1 m"，现场想要的档位（比如 25.5 m、31.2 m）
    根本填不进去。这里让等级名与触发高度都能当场填。
    """

    def __init__(self, suggested_name: str, suggested_value: float,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("新增预警等级")

        lay = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(scale_px(8))

        self.name_edit = QLineEdit(suggested_name)
        self.name_edit.setPlaceholderText("例如：四级")
        self.name_edit.setMinimumWidth(scale_px(160))

        self.value_spin = QDoubleSpinBox()
        self.value_spin.setRange(0.01, 9999.0)
        self.value_spin.setDecimals(2)
        self.value_spin.setSingleStep(0.1)
        self.value_spin.setSuffix(" m")
        self.value_spin.setValue(float(suggested_value))
        self.value_spin.setMinimumWidth(scale_px(140))

        form.addRow("等级名称:", self.name_edit)
        form.addRow("触发高度:", self.value_spin)
        lay.addLayout(form)

        hint = QLabel(
            "触发高度＝船舶实测高度达到该值时报这一级，可填小数（如 28.50 m）。\n"
            "新增后仍可在下方等级表里直接改数值。")
        hint.setProperty("role", "caption")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("添加")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def values(self):
        """:return: (等级名, 触发高度)"""
        return self.name_edit.text().strip(), float(self.value_spin.value())


class AlertPanel(QWidget):
    """
    超限预警面板

    :param db_manager: 数据库管理器（可为空，此时只做界面与本地记录）
    """

    def __init__(self, db_manager=None, parent=None):
        super().__init__(parent)
        self.db_manager = db_manager
        self.config: BridgeAlertConfig = BridgeAlertConfig.load()
        #: **尚未入库**的事件缓冲。
        #:
        #: 第三十三轮起这里只放"还没写进数据库"的事件；一旦入库成功，
        #: 那条记录就从缓冲里删掉 —— 数据库成为**唯一**事实来源。
        #:
        #: 以前这里是"所有收到过的事件"，数据库里删掉的记录会从这份缓冲里
        #: **复活**（界面上看着像没删掉），而且复活的那一行还没有主键，
        #: 后面"处理选中"会按时间乱匹配、处理到别的记录上去。
        self._events: List[Dict[str, Any]] = []
        self._rows: List[Dict[str, Any]] = []   # 最近一次查询结果（导出用）
        self._session_id: str = ''              # 当前检测会话号（「本次会话」筛选用）
        self._last_op_note: str = ''            # 最近一次批量操作的结果提示

        self._build_ui()
        self._apply_config_to_ui()
        self.refresh()

    # ==================================================================
    # 界面
    # ==================================================================
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(scale_px(12), scale_px(12), scale_px(12), scale_px(12))
        root.setSpacing(scale_px(10))

        # ---- 顶部横幅：当前预警状态 ----
        banner_row = QHBoxLayout()
        banner_row.setSpacing(scale_px(8))

        self.banner = QLabel("未检测到超高船舶")
        self.banner.setProperty("role", "success")
        self.banner.setWordWrap(True)
        self.banner.setMinimumHeight(scale_px(30))
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        banner_row.addWidget(self.banner, 1)

        # 「全部处理」按钮：只针对"超高船舶"这一类记录，
        # 不再承担"清空全部跟踪状态"之类的通用职责。
        #
        # 文案统一用「处理」而不是「确认」/「复位」：用户反馈"确认"
        # 与"已处理"两个词混用、看不出点下去会发生什么，
        # 这里全流程只保留「处理」一个动词。
        self.banner_reset_btn = QPushButton("全部处理")
        self.banner_reset_btn.setProperty("variant", "secondary")
        self.banner_reset_btn.setToolTip(
            "把当前所有「待处理」的超高事件标记为已处理。\n"
            "只改状态、不删记录；误操作可用「删除已处理」删掉。")
        self.banner_reset_btn.clicked.connect(self._on_acknowledge_all)
        banner_row.addWidget(self.banner_reset_btn)
        root.addLayout(banner_row)

        # ---- 上排：阈值设置 + 等级说明 ----
        #
        # 阈值卡片与联系人卡片**上下排布**（不是左右并排）：
        # 并排时每张卡只能分到面板宽度的一半，界面缩放到 150% 后
        # "等级基准:"这类标签就被压到 0 宽，文字直接看不见。
        # 上下排布后每张卡独占整行，缩放再大也不会被裁。
        top_row = QVBoxLayout()
        top_row.setSpacing(scale_px(10))

        threshold_group = QGroupBox("桥梁净空阈值")
        tform = QFormLayout(threshold_group)
        tform.setContentsMargins(scale_px(12), scale_px(10), scale_px(12), scale_px(10))
        tform.setSpacing(scale_px(8))

        self.enabled_checkbox = QCheckBox("启用超高预警")
        self.enabled_checkbox.toggled.connect(self._on_settings_changed)
        tform.addRow(self.enabled_checkbox)

        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 9999.0)
        self.threshold_spin.setDecimals(2)
        self.threshold_spin.setSingleStep(0.5)
        self.threshold_spin.setSuffix(" m")
        self.threshold_spin.setMinimumWidth(scale_px(120))
        self.threshold_spin.setToolTip(
            "该桥的通航净空（米）。\n"
            "填 0 表示不做高度判定（例如没有具体桥梁时）。\n"
            "改动净空后，各等级阈值会按原来的相对档位自动重算。")
        self.threshold_spin.valueChanged.connect(self._on_clearance_changed)
        tform.addRow("桥梁净空:", self.threshold_spin)

        # ---- 等级阈值表（可编辑）----
        #
        # 每一档是**绝对高度**（米），不是"超阈多少倍"。
        # 净空 30 m 的桥 → 一级 25 m / 二级 28 m / 三级 30 m，
        # 值班人员对着表就能直接判断该报哪一级。
        level_form = QFormLayout()
        level_form.setContentsMargins(0, 0, 0, 0)
        level_form.setSpacing(scale_px(6))

        self.level_table = QTableWidget(0, 2)
        self.level_table.setHorizontalHeaderLabels(['等级', '触发高度 (m)'])
        self.level_table.verticalHeader().setVisible(False)
        self.level_table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.AnyKeyPressed)
        self.level_table.setMinimumHeight(scale_px(96))
        self.level_table.setMinimumWidth(scale_px(180))
        header = self.level_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        self.level_table.itemChanged.connect(self._on_levels_edited)
        level_form.addRow(self.level_table)

        level_btn = QHBoxLayout()
        add_level_btn = QPushButton("新增等级")
        add_level_btn.setToolTip("在最后追加一档等级，等级名与触发高度都可当场填写")
        add_level_btn.clicked.connect(self._on_add_level)
        del_level_btn = QPushButton("删除选中")
        del_level_btn.clicked.connect(self._on_remove_level)
        level_btn.addWidget(add_level_btn)
        level_btn.addWidget(del_level_btn)
        level_btn.addStretch()
        level_form.addRow(level_btn)

        tform.addRow(level_form)

        btn_row = QHBoxLayout()
        self.save_btn = QPushButton("保存设置")
        self.save_btn.clicked.connect(self._on_save_config)
        self.reset_btn = QPushButton("恢复默认")
        self.reset_btn.clicked.connect(self._on_reset_config)
        btn_row.addWidget(self.save_btn)
        btn_row.addWidget(self.reset_btn)
        btn_row.addStretch()
        tform.addRow(btn_row)
        top_row.addWidget(threshold_group)

        root.addLayout(top_row)

        # ---- 事件列表 ----
        event_group = QGroupBox("超高事件记录")
        e_lay = QVBoxLayout(event_group)
        e_lay.setContentsMargins(scale_px(12), scale_px(10), scale_px(12), scale_px(10))
        e_lay.setSpacing(scale_px(6))

        # 筛选条：MMSI / 等级 / 状态 / 时间范围
        #
        # 这些条件**下推到数据库查询**（不是查完再在界面里过滤），
        # 十万条量级时界面依然不卡。
        filter_row = QHBoxLayout()
        filter_row.setSpacing(scale_px(6))

        filter_row.addWidget(QLabel("MMSI:"))
        self.filter_mmsi = QLineEdit()
        self.filter_mmsi.setPlaceholderText("精确匹配，留空为全部")
        self.filter_mmsi.setClearButtonEnabled(True)
        self.filter_mmsi.setMaximumWidth(scale_px(160))
        self.filter_mmsi.textChanged.connect(self._on_filters_changed)
        filter_row.addWidget(self.filter_mmsi)

        filter_row.addWidget(QLabel("等级:"))
        self.filter_level = QComboBox()
        # 选项**不写死**：等 _refresh_level_choices() 按用户当前配置的
        # 等级表来填（建了几级就有几级，删了一级就少一级）。
        self.filter_level.addItem("全部", "")
        self.filter_level.currentIndexChanged.connect(self._on_filters_changed)
        filter_row.addWidget(self.filter_level)

        self.filter_pending_only = QCheckBox("只看待处理")
        self.filter_pending_only.toggled.connect(self._on_filters_changed)
        filter_row.addWidget(self.filter_pending_only)

        filter_row.addStretch()
        e_lay.addLayout(filter_row)

        # 第二行：时间范围 + 重置
        # 筛选条件拆成两行：一行五个控件在 150% 缩放下需要 1000+px，
        # 而面板只有 ~650px，会把整排控件挤出可视区（用户反馈的
        # "栏目被遮挡"就是这里）。
        filter_row2 = QHBoxLayout()
        filter_row2.setSpacing(scale_px(6))

        filter_row2.addWidget(QLabel("来源:"))
        self.filter_source = QComboBox()
        self.filter_source.addItem("全部", "")
        self.filter_source.addItem("图片", "image")
        self.filter_source.addItem("视频", "video")
        self.filter_source.currentIndexChanged.connect(self._on_filters_changed)
        filter_row2.addWidget(self.filter_source)

        self.filter_session_only = QCheckBox("本次会话")
        self.filter_session_only.setToolTip("只看当前这次检测产生的事件")
        self.filter_session_only.toggled.connect(self._on_filters_changed)
        filter_row2.addWidget(self.filter_session_only)

        filter_row2.addWidget(QLabel("时间:"))
        self.filter_range = QComboBox()
        for text, days in (("全部", -1), ("今天", 0), ("最近 7 天", 7),
                           ("最近 30 天", 30), ("最近 90 天", 90)):
            self.filter_range.addItem(text, days)
        self.filter_range.currentIndexChanged.connect(self._on_filters_changed)
        filter_row2.addWidget(self.filter_range)

        self.filter_reset_btn = QPushButton("重置条件")
        self.filter_reset_btn.setProperty("variant", "secondary")
        self.filter_reset_btn.clicked.connect(self._on_reset_filters)
        filter_row2.addWidget(self.filter_reset_btn)

        filter_row2.addStretch()
        e_lay.addLayout(filter_row2)

        # 统计条：总数 / 待处理 / 分等级计数 / 最大超阈倍数
        self.stat_label = QLabel("共 0 条")
        self.stat_label.setProperty("role", "secondary")
        self.stat_label.setWordWrap(True)
        # 换行标签必须显式打开 heightForWidth：
        # 否则布局只按 1 行高度分配，文字第二行会被整块裁掉
        # （"共 N 条…最高 X m…" 这条统计语在 150% 缩放下正好折两行）。
        _sp = self.stat_label.sizePolicy()
        _sp.setHeightForWidth(True)
        self.stat_label.setSizePolicy(_sp)
        # 先按两行预留高度：统计语较长，在 150% 缩放下会折成两行，
        # 只给一行的话第二行会被整块裁掉。
        _fm = self.stat_label.fontMetrics()
        self.stat_label.setMinimumHeight(_fm.height() * 2 + 4)
        e_lay.addWidget(self.stat_label)

        # 不拉伸任何一列：9 列内容宽度本来就超过面板宽度，
        # 一旦把「时间」列设成 Stretch，它会被挤到只剩 100px 出头，
        # 时间戳直接显示成「2026-03-…」。宁可让表格出横向滚动条。
        self.event_table = _mk_table([
            '时间', 'MMSI', '高度(m)', '触发(m)', '净空(m)', '等级',
            '来源', '距离(m)', '已处理', '检测时间',
        ])
        self.event_table.setSortingEnabled(True)
        e_lay.addWidget(self.event_table)

        # 操作按钮行
        e_btn = QHBoxLayout()
        self.ack_btn = QPushButton("处理选中")
        self.ack_btn.setToolTip("把选中的超高事件标记为已处理（不再计入待处理数）")
        self.ack_btn.clicked.connect(self._on_acknowledge)
        self.delete_btn = QPushButton("删除选中")
        self.delete_btn.setProperty("variant", "danger")
        self.delete_btn.setToolTip("彻底删除选中的这几条超高事件记录（不可恢复）")
        self.delete_btn.clicked.connect(self._on_delete_selected)
        self.ack_all_btn = QPushButton("全部处理")
        self.ack_all_btn.setToolTip("把当前筛选条件下的全部未处理事件标记为已处理")
        self.ack_all_btn.clicked.connect(self._on_acknowledge_all)
        self.export_btn = QPushButton("导出 CSV")
        self.export_btn.setToolTip("导出当前筛选条件下的全部事件（含来源文件、帧号等完整字段）")
        self.export_btn.clicked.connect(self.export_csv)
        self.clear_btn = QPushButton("删除已处理")
        self.clear_btn.setToolTip("彻底删除当前筛选条件下的已处理记录（不可恢复）")
        self.clear_btn.clicked.connect(self._on_clear)
        for b in (self.ack_btn, self.delete_btn, self.ack_all_btn,
                  self.export_btn, self.clear_btn):
            e_btn.addWidget(b)
        e_btn.addStretch()
        e_lay.addLayout(e_btn)
        root.addWidget(event_group, 1)

    # ==================================================================
    # 配置
    # ==================================================================
    def _apply_config_to_ui(self) -> None:
        """把配置写回界面控件"""
        self.enabled_checkbox.blockSignals(True)
        self.enabled_checkbox.setChecked(bool(self.config.enabled))
        self.enabled_checkbox.blockSignals(False)

        self.threshold_spin.blockSignals(True)
        self.threshold_spin.setValue(float(self.config.threshold_m))
        self.threshold_spin.blockSignals(False)

        self._fill_level_table()
        self._refresh_level_choices()

    # ------------------------------------------------------------------
    # 等级阈值表
    # ------------------------------------------------------------------
    def _level_choices(self) -> List[str]:
        """当前可用的等级名（按严重程度从低到高）"""
        try:
            return self.config.sorted_levels()
        except Exception:
            return list(LEVEL_ORDER)

    def _refresh_level_choices(self) -> None:
        """
        按当前配置的等级表重建所有"等级"下拉框

        交付需求："超高事件记录中选择等级要与我创建的等级一致"——
        建了三级就显示三级，新建了第四级就显示四级，删掉一级就同步少一级。

        影响的是事件表上方的「等级」筛选下拉。
        """
        names = self._level_choices()

        combo = getattr(self, 'filter_level', None)
        if combo is not None:
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("全部", "")
            for name in names:
                combo.addItem(name, name)
            idx = combo.findData(current) if current else -1
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)

    def _fill_level_table(self) -> None:
        """把配置里的等级写进等级表"""
        table = self.level_table
        table.blockSignals(True)
        table.setRowCount(0)
        for name, value in self.config.level_thresholds():
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(str(name)))
            table.setItem(row, 1, QTableWidgetItem(f'{float(value):.2f}'))
        table.blockSignals(False)

    def _collect_levels(self) -> None:
        """从等级表收集 ``{等级名: 触发高度(米)}``"""
        table = self.level_table
        levels: Dict[str, float] = {}
        for r in range(table.rowCount()):
            name_item = table.item(r, 0)
            value_item = table.item(r, 1)
            name = (name_item.text().strip() if name_item is not None else '')
            if not name:
                continue
            try:
                value = float(value_item.text().strip()) if value_item else 0.0
            except (TypeError, ValueError):
                continue
            if value <= 0:
                continue
            levels[name] = round(value, 2)
        if levels:
            self.config.levels = levels
            self.config.level_mode = 'absolute'

    def _on_levels_edited(self) -> None:
        """等级表被编辑 → 立即更新配置"""
        self._collect_levels()
        self._refresh_level_choices()
        self._push_to_detector()

    def _on_add_level(self) -> None:
        """新增一档等级（等级名与触发高度都可当场填写）"""
        self._collect_levels()
        table = self.level_table
        current = self.config.level_thresholds()
        top = current[-1][1] if current else float(self.config.threshold_m)

        dlg = _AddLevelDialog(self._next_level_name(), top + 1.0, self)
        if dlg.exec_() != QDialog.Accepted:
            return

        name, value = dlg.values()
        if not name:
            QMessageBox.information(self, "超限预警", "等级名称不能为空。")
            return
        if value <= 0:
            QMessageBox.information(self, "超限预警", "触发高度必须大于 0 米。")
            return

        row = table.rowCount()
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(name))
        table.setItem(row, 1, QTableWidgetItem(f'{value:.2f}'))
        self._collect_levels()
        self._refresh_level_choices()
        self._push_to_detector()

    def _next_level_name(self) -> str:
        """下一个可用的等级名（'一级' → '二级' → …）"""
        used = set(self.config.levels.keys())
        for name in LEVEL_ORDER:
            if name not in used:
                return name
        return f'等级{len(used) + 1}'

    def _on_remove_level(self) -> None:
        """删除选中的等级"""
        rows = {i.row() for i in self.level_table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, "超限预警", "请先选中要删除的等级。")
            return
        for r in sorted(rows, reverse=True):
            self.level_table.removeRow(r)
        self._collect_levels()
        self._refresh_level_choices()
        self._push_to_detector()

    def _on_clearance_changed(self) -> None:
        """净空改了 → 各等级阈值按原来的相对档位重算"""
        try:
            value = float(self.threshold_spin.value())
        except (TypeError, ValueError):
            return
        if value <= 0:
            self.config.enabled = False
            self.enabled_checkbox.blockSignals(True)
            self.enabled_checkbox.setChecked(False)
            self.enabled_checkbox.blockSignals(False)
        self.config.apply_clearance(value, len(self.config.levels) or 3)
        self._fill_level_table()
        self._refresh_level_choices()
        self._on_settings_changed()

    # ------------------------------------------------------------------
    def _on_settings_changed(self) -> None:
        """界面上的阈值/等级变化 → 立即生效并下发到检测器"""
        self.config.enabled = bool(self.enabled_checkbox.isChecked())
        self.config.threshold_m = float(self.threshold_spin.value())
        self._collect_levels()
        self._push_to_detector()

    def _on_save_config(self) -> None:
        """保存配置到磁盘"""
        if self.config.save():
            self._push_to_detector()
            QMessageBox.information(self, "超限预警",
                                    "预警设置已保存。")
        else:
            QMessageBox.warning(self, "超限预警", "保存失败，请检查目录权限。")

    def _on_reset_config(self) -> None:
        """恢复默认设置"""
        self.config = BridgeAlertConfig()
        self._apply_config_to_ui()
        self._push_to_detector()

    def _push_to_detector(self) -> None:
        """把阈值与等级下发到检测器"""
        detector = getattr(self, 'detector', None)
        if detector is None:
            return
        try:
            detector.set_bridge_threshold(self.config.threshold_m,
                                          self.config.enabled,
                                          dict(self.config.levels))
        except Exception as exc:
            print(f"[预警] 阈值下发失败: {exc}")

    def attach_detector(self, detector) -> None:
        """绑定检测器（下发阈值 + 注册回调）"""
        self.detector = detector
        self._push_to_detector()
        try:
            detector.set_alert_callback(self.on_over_height)
        except Exception as exc:
            print(f"[预警] 回调注册失败: {exc}")

    # ==================================================================
    # 事件
    # ==================================================================
    def on_over_height(self, event: Dict[str, Any]) -> None:
        """
        收到超高事件（由检测器回调）

        :param event: 事件字典（键名与数据库列一致）
        """
        try:
            record = dict(event)
        except Exception:
            return
        # 缓冲里只留"还没入库"的；入库成功后立刻从缓冲里删掉，
        # 数据库就是唯一事实来源（否则删掉的记录会"复活"）。
        record['_persisted_id'] = 0
        self._events.append(record)

        # 落库（只存时刻信息，不存图片）
        if self.db_manager is not None:
            try:
                new_id = int(self.db_manager.insert_over_height_event(record) or 0)
            except Exception as exc:
                print(f"[预警] 事件入库失败: {exc}")
                new_id = 0
            if new_id > 0:
                record['_persisted_id'] = new_id
                # 已入库 → 从缓冲里移除（按**对象身份**移除，不用 ==，
                # 否则两条内容完全一样的事件会被误删）
                for i, item in enumerate(self._events):
                    if item is record:
                        del self._events[i]
                        break

        level = str(event.get('alert_level', '') or '') or self.config.first_level()
        height = float(event.get('height_m', 0.0) or 0.0)
        thr = float(event.get('threshold_m', 0.0) or 0.0)
        level_thr = float(event.get('level_threshold_m', 0.0) or 0.0)
        mmsi = str(event.get('mmsi', '') or '')
        who = mmsi if mmsi else '未知船'
        self.banner.setText(
            f'⚠ 【{level}】船舶 {who} 实测 {height:.2f} m，'
            f'触发 {level_thr:.2f} m（桥梁净空 {thr:.2f} m）')
        self.banner.setProperty('role', 'danger')
        self._repolish(self.banner)
        self.refresh()

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        """属性变化后强制重新套用样式表（Qt 不会自动重绘 role 变化）"""
        try:
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 查询条件
    # ------------------------------------------------------------------
    def set_session(self, session_id: str) -> None:
        """记录当前检测会话号（供「本次会话」筛选使用）"""
        self._session_id = str(session_id or '')
        self.refresh()

    def _current_session_id(self) -> str:
        """当前会话号：优先用外部告知的，其次从检测器取"""
        if self._session_id:
            return self._session_id
        detector = getattr(self, 'detector', None)
        store = getattr(detector, 'track_store', None) if detector else None
        return str(getattr(store, 'session_id', '') or '')

    def _collect_filters(self) -> Dict[str, Any]:
        """
        收集界面上的筛选条件

        :return: 传给 ``query_over_height_events`` 的关键字参数
        """
        kwargs: Dict[str, Any] = {'limit': 2000}

        mmsi = self.filter_mmsi.text().strip()
        if mmsi:
            kwargs['mmsi'] = mmsi

        level = self.filter_level.currentData()
        if level:
            kwargs['alert_level'] = str(level)

        source = self.filter_source.currentData()
        if source:
            kwargs['source_type'] = str(source)

        if self.filter_session_only.isChecked():
            session_id = self._current_session_id()
            if session_id:
                kwargs['session_id'] = session_id

        if self.filter_pending_only.isChecked():
            kwargs['acknowledged'] = 0

        days = self.filter_range.currentData()
        try:
            days = int(days)
        except (TypeError, ValueError):
            days = -1
        if days == 0:
            kwargs['since'] = datetime.now().strftime('%Y-%m-%d 00:00:00')
        elif days > 0:
            since = datetime.now() - timedelta(days=days)
            kwargs['since'] = since.strftime('%Y-%m-%d 00:00:00')
        return kwargs

    def _on_filters_changed(self) -> None:
        """筛选条件变了 → 清掉上一次操作提示并重新载入"""
        self._last_op_note = ''
        self.refresh()

    def _on_reset_filters(self) -> None:
        """重置所有筛选条件"""
        self.filter_mmsi.blockSignals(True)
        self.filter_mmsi.clear()
        self.filter_mmsi.blockSignals(False)
        self.filter_level.blockSignals(True)
        self.filter_level.setCurrentIndex(0)
        self.filter_level.blockSignals(False)
        self.filter_source.blockSignals(True)
        self.filter_source.setCurrentIndex(0)
        self.filter_source.blockSignals(False)
        self.filter_session_only.blockSignals(True)
        self.filter_session_only.setChecked(False)
        self.filter_session_only.blockSignals(False)
        self.filter_pending_only.blockSignals(True)
        self.filter_pending_only.setChecked(False)
        self.filter_pending_only.blockSignals(False)
        self.filter_range.blockSignals(True)
        self.filter_range.setCurrentIndex(0)
        self.filter_range.blockSignals(False)
        self.refresh()

    # ==================================================================
    # 事件
    # ==================================================================
    def refresh(self) -> None:
        """按当前筛选条件从数据库重新载入事件列表"""
        rows: List[Dict[str, Any]] = []
        total = 0
        pending_total = 0
        filters = self._collect_filters()
        count_filters = {k: v for k, v in filters.items() if k != 'limit'}
        if self.db_manager is not None:
            try:
                rows = self.db_manager.query_over_height_events(**filters)
                # 「共 N 条」必须用数据库的真实计数，不能用 len(rows)
                # —— len(rows) 被 limit 截断过，显示条数少的时候会把
                # "还有多少条" 一起算错。
                total = int(self.db_manager.count_over_height_events(
                    **count_filters))
                # 待处理数必须**在当前筛选条件之上**再加一条 acknowledged=0。
                # 这里要把 count_filters 里的 acknowledged 摘掉再显式传，
                # 否则同一个关键字传两次 → TypeError → except 把 rows 清空
                # （用户看到的现象是"勾选只看待处理，事件记录里就没数据了"）。
                pending_filters = {k: v for k, v in count_filters.items()
                                   if k != 'acknowledged'}
                pending_total = int(self.db_manager.count_over_height_events(
                    acknowledged=0, **pending_filters))
            except Exception as exc:
                print(f"[预警] 读取事件失败: {exc}")
                rows = []
        else:
            # 没有数据库时退回到内存记录（按同样条件过滤）
            rows = self._filter_local(self._events, filters)
            total = len(rows)
            pending_total = sum(
                1 for r in rows if not int(r.get('acknowledged', 0) or 0))

        # 内存里尚未入库的也要能看到，但**必须同样过筛**，
        # 否则"只看待处理""限定等级"时仍会冒出不该显示的记录。
        #
        # 第三十三轮：缓冲里只可能有"还没写进数据库"的事件
        # （入库成功的当场就从缓冲里删掉了），所以这里不会出现
        # "库里已经删掉的记录又冒出来"的情况。
        local = self._filter_local(self._events, filters)
        known = {self._event_key(r) for r in rows}
        extra: List[Dict[str, Any]] = []
        for ev in local:
            key = self._event_key(ev)
            if key not in known:
                extra.append(ev)
                known.add(key)
        if extra:
            # 新的在最前面（表本身按时间倒序）
            rows = extra + rows
            total += len(extra)
            pending_total += sum(
                1 for r in extra if not int(r.get('acknowledged', 0) or 0))
        # 与查询条数保持一致：limit 是"最多显示多少条"
        limit = filters.get('limit')
        try:
            cap = int(limit) if limit else 0
        except (TypeError, ValueError):
            cap = 0
        if cap > 0 and len(rows) > cap:
            rows = rows[:cap]

        self._rows = rows

        table = self.event_table
        sorting = table.isSortingEnabled()
        table.setSortingEnabled(False)
        table.setRowCount(0)
        for r in rows:
            row = table.rowCount()
            table.insertRow(row)
            level = str(r.get('alert_level', '') or '')
            ack = int(r.get('acknowledged', 0) or 0)
            cells = [
                str(r.get('event_time', '')),
                str(r.get('mmsi', '') or '--'),
                f"{float(r.get('height_m', 0) or 0):.2f}",
                f"{float(r.get('level_threshold_m', 0) or 0):.2f}",
                f"{float(r.get('threshold_m', 0) or 0):.2f}",
                level,
                self._source_label(r.get('source_type', '')),
                f"{float(r.get('distance_m', 0) or 0):.0f}",
                '是' if ack else '否',
                str(r.get('detected_at', '') or '--'),
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                # 第 0 列记录数据库主键，处理时按 id 精确定位，
                # 不用"时间相同就算同一条"这种会撞车的方式
                if col == 0:
                    try:
                        item.setData(Qt.UserRole, int(r.get('id', 0) or 0))
                    except (TypeError, ValueError):
                        item.setData(Qt.UserRole, 0)
                    # 再存一份事件去重键：内存里尚未入库的记录没有主键，
                    # 删除时靠这个键定位到内存列表里的那一条
                    item.setData(Qt.UserRole + 1, self._event_key(r))
                if col == 5:
                    # 颜色按严重度给，不再写死"三级/四级才是红"——
                    # 用户自建的等级也要能一眼看出轻重
                    item.setForeground(
                        Qt.GlobalColor.darkRed
                        if self.config.level_rank(level) >= 2
                        else Qt.GlobalColor.darkYellow)
                table.setItem(row, col, item)
                # 列宽不够时 Qt 会省略显示，把完整内容放进 tooltip，
                # 悬停仍能看到原文
                if text:
                    item.setToolTip(text)
        table.setSortingEnabled(sorting)

        self._update_stat(rows, total, pending_total)

    @staticmethod
    def _source_label(source_type: Any) -> str:
        """
        来源列的中文显示

        表里存的是 'image' / 'video'，界面上一直直接显示这两个英文，
        而筛选下拉写的是「图片 / 视频」—— 同一列两种说法，
        用户按"视频"筛完再在表里找 'video'，很容易以为筛错了
        （第三十三轮用户反馈"检索还是有几条不对"）。
        """
        src = str(source_type or '').strip().lower()
        if src == 'image':
            return '图片'
        if src == 'video':
            return '视频'
        return src or '--'

    @staticmethod
    def _event_key(ev: Dict[str, Any]) -> str:
        """
        事件去重键

        只用「时间 + 船号 + 高度」会误合并：同一段视频里两次测到同一艘船
        高度相同时就是两条不同的记录。这里补上会话号与帧号。
        """
        return '|'.join([
            str(ev.get('session_id', '') or ''),
            str(ev.get('event_time', '') or ''),
            str(ev.get('mmsi', '') or ''),
            f"{float(ev.get('height_m', 0) or 0):.2f}",
            str(ev.get('frame_index', '') or ''),
        ])

    @staticmethod
    def _filter_local(rows: List[Dict[str, Any]],
                      filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """按同样条件过滤内存记录（与数据库查询口径一致）"""
        out = list(rows)
        mmsi = filters.get('mmsi')
        if mmsi:
            # 精确匹配：与数据库查询口径一致。
            # 原来用的是 startswith（"413" 能带出 413289060），
            # 用户输入一个不相关的 MMSI 却仍能检索到别人的船。
            out = [r for r in out if str(r.get('mmsi', '') or '') == str(mmsi)]
        level = filters.get('alert_level')
        if level:
            out = [r for r in out if str(r.get('alert_level', '')) == str(level)]
        source = filters.get('source_type')
        if source:
            out = [r for r in out if str(r.get('source_type', '')) == str(source)]
        session_id = filters.get('session_id')
        if session_id:
            out = [r for r in out
                   if str(r.get('session_id', '')) == str(session_id)]
        if filters.get('acknowledged') == 0:
            out = [r for r in out if not int(r.get('acknowledged', 0) or 0)]
        since = filters.get('since')
        if since:
            out = [r for r in out if str(r.get('event_time', '')) >= str(since)]
        return out

    def _update_stat(self, rows: List[Dict[str, Any]],
                      total: Optional[int] = None,
                      pending_total: Optional[int] = None) -> None:
        """更新统计条：总数 / 待处理 / 分等级计数 / 最大超阈倍数"""
        shown = len(rows)
        total = shown if total is None else int(total)
        pending = (sum(1 for r in rows if not int(r.get('acknowledged', 0) or 0))
                   if pending_total is None else int(pending_total))
        by_level: Dict[str, int] = {}
        max_ratio = 0.0
        max_height = 0.0
        for r in rows:
            lv = str(r.get('alert_level', '') or '')
            by_level[lv] = by_level.get(lv, 0) + 1
            try:
                max_ratio = max(max_ratio, float(r.get('exceed_ratio', 0) or 0))
                max_height = max(max_height, float(r.get('height_m', 0) or 0))
            except (TypeError, ValueError):
                pass
        # 分等级计数按当前配置的等级顺序列出；
        # 配置里已经删掉但历史记录里还有的等级，追加在后面（不能凭空消失）
        ordered = list(self._level_choices())
        ordered += [name for name in sorted(by_level) if name not in ordered]
        level_bits = "  ".join(
            f"{name} {by_level.get(name, 0)}"
            for name in ordered if by_level.get(name, 0)
        )
        head = f'共 {total} 条'
        if shown < total:
            head += f'（只显示前 {shown} 条，下面的统计基于这 {shown} 条）'
        text = (f'{head}，待处理 {pending} 条'
                f'　|　最高 {max_height:.2f} m，最大超阈 {max_ratio:.2f} 倍')
        if level_bits:
            text += f'　|　{level_bits}'
        # 最近一次操作的结果也要看得见 ——
        # 以前点完「处理选中」界面**一点变化都没有**，
        # 用户只能猜是不是没生效（第三十三轮用户反馈）。
        note = str(getattr(self, '_last_op_note', '') or '')
        if note:
            text += f'　|　{note}'
        self.stat_label.setText(text)
        # 文字变长后折行数会变，重新计算高度并让布局重排，
        # 否则第二行会被裁掉。
        self.stat_label.updateGeometry()
        self._fit_stat_label()

    def _fit_stat_label(self) -> None:
        """按当前宽度重算统计条需要的行高（折行后不裁字）"""
        lbl = getattr(self, 'stat_label', None)
        if lbl is None:
            return
        width = max(1, lbl.width())
        need = lbl.heightForWidth(width)
        if need > 0:
            lbl.setMinimumHeight(need)
        lbl.updateGeometry()

    def _on_acknowledge(self) -> None:
        """
        把选中的事件标记为已处理（按数据库主键精确定位）

        第三十三轮重写。原来有三个问题：

        1. 整个循环包在一个 try 里 —— **任何一行**出错，后面的行就全都不处理，
           而且只在控制台 print，界面上一点提示都没有
           （用户看到的现象就是"处理选中总有几条没处理"）。
        2. 没有主键的行（还没入库）走的是"按 event_time 找第一条"回退匹配。
           event_time 只到**秒**，1 Hz 检测时同一秒可能有好几条事件，
           于是会处理到**别的记录**上去。
        3. 事件表是单选模式，用户根本选不中多行。
        """
        rows = sorted({i.row() for i in self.event_table.selectedIndexes()})
        if not rows:
            QMessageBox.information(self, "超限预警", "请先选中要处理的事件。")
            return

        done = 0            # 已处理（写进库并生效）
        local_only = 0      # 还没入库，只能在本机标记
        failed: List[str] = []   # 失败的行（附时间 + 船号，便于用户定位）
        local_notes: List[str] = []   # 未入库的行 —— 说清楚原因
        keys: List[str] = []

        for r in rows:
            item = self.event_table.item(r, 0)
            if item is None:
                continue
            key = item.data(Qt.UserRole + 1)
            if key:
                keys.append(str(key))
            label = item.text()
            try:
                event_id = int(item.data(Qt.UserRole) or 0)
            except (TypeError, ValueError):
                event_id = 0
            try:
                if event_id <= 0 and self.db_manager is not None:
                    # 没有主键 → 按**完整事件键**回查（不是只按时间），
                    # 避免处理到同一秒里的另一条记录
                    event_id = self._lookup_event_id(item)
                if event_id > 0 and self.db_manager is not None:
                    changed = int(self.db_manager.acknowledge_over_height_events(
                        event_id) or 0)
                    if changed > 0:
                        done += 1
                    else:
                        failed.append(f'{label}（记录已不存在）')
                else:
                    # 这条**根本没进库**（入库失败），只能在本机标记。
                    # 顺带看看库里同船同刻还有几条 —— 如实告诉用户原因，
                    # 免得用户以为是"处理选中"坏了。
                    near = self._near_match_count(item)
                    local_notes.append(
                        f'{label}（未入库；同船同刻库中另有 {near} 条）'
                        if near else f'{label}（未入库）')
                    local_only += 1
            except Exception as exc:
                print(f"[预警] 处理失败: {exc}")
                failed.append(f'{label}（{exc}）')

        # 内存副本也要改成"已处理" —— 否则刷新后这一行又变回"待处理"，
        # 待处理计数也跟着对不上
        if keys:
            key_set = set(keys)
            stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            for ev in self._events:
                if self._event_key(ev) in key_set:
                    ev['acknowledged'] = 1
                    ev['ack_time'] = stamp

        parts = []
        if done:
            parts.append(f'已处理 {done} 条')
        if local_only:
            parts.append(f'{local_only} 条未入库（仅在本机标记）')
        if failed:
            parts.append(f'{len(failed)} 条失败')
        self._last_op_note = '；'.join(parts) if parts else '没有可处理的记录'
        if failed:
            QMessageBox.warning(
                self, "超限预警",
                f'已处理 {done} 条，但有 {len(failed)} 条没能处理：\n'
                + '\n'.join(failed[:8])
                + ('\n…' if len(failed) > 8 else ''))
        elif local_notes:
            # 不算失败，但要说清楚：这几条压根没进库
            QMessageBox.information(
                self, "超限预警",
                f'已处理 {done} 条。另有 {local_only} 条未入库，'
                f'只在本机标记（库里没有对应记录）：\n'
                + '\n'.join(local_notes[:8])
                + ('\n…' if len(local_notes) > 8 else ''))
        self.refresh()

    def _lookup_event_id(self, item: QTableWidgetItem) -> int:
        """
        按完整事件键回查主键（行上没有主键时用）

        事件键 = 会话号 + 事件时刻 + 船号 + 高度 + 帧号。
        **不能只按事件时刻**：它只到秒，同一秒可能有多条不同的记录。

        **只认完整键，不做"近似匹配"**：
        界面上没有主键的行，说明这条事件当初**根本没入库**
        （写库失败）。它在库里没有对应记录，
        拿"帧号对不上"之类的近似条件去套，
        套中的必然是**另一条记录** —— 那比不处理更糟
        （用户点的是这条，库却被标了那条）。
        这种行只在本机标记，界面会明说"N 条未入库（仅在本机标记）"。
        """
        if self.db_manager is None:
            return 0
        try:
            row = self._row_by_key(item)
            if row is None:
                return 0
            return int(self.db_manager.find_over_height_event_id(
                session_id=str(row.get('session_id', '') or ''),
                event_time=str(row.get('event_time', '') or ''),
                mmsi=str(row.get('mmsi', '') or ''),
                height_m=float(row.get('height_m', 0.0) or 0.0),
                frame_index=int(row.get('frame_index', 0) or 0)))
        except Exception as exc:
            print(f"[预警] 按事件键回查失败: {exc}")
            return 0

    def _near_match_count(self, item: QTableWidgetItem) -> int:
        """
        库里"同船同刻"还有几条记录（给没入库的行做诊断用）

        用户看到"这一条没处理"时，最想知道的是**为什么**。
        如果库里同船同刻压根一条都没有，说明是这条事件没写进去；
        如果有，说明是同一秒里的其它事件 —— 界面如实报出来，
        而不是让用户猜。
        """
        if self.db_manager is None:
            return 0
        try:
            row = self._row_by_key(item)
            if row is None:
                return 0
            cands = self.db_manager.find_over_height_event_ids(
                session_id=str(row.get('session_id', '') or ''),
                event_time=str(row.get('event_time', '') or ''),
                mmsi=str(row.get('mmsi', '') or ''),
                height_m=None, frame_index=None, limit=50)
            return len(cands)
        except Exception as exc:
            print(f"[预警] 近似冲突诊断失败: {exc}")
            return 0

    def _row_by_key(self, item: QTableWidgetItem) -> Optional[Dict[str, Any]]:
        """按界面行上的事件键，从当前结果里找出完整的那条记录"""
        key = item.data(Qt.UserRole + 1)
        if not key:
            return None
        for r in self._rows:
            if self._event_key(r) == str(key):
                return r
        return None

    def _selected_keys(self) -> List[str]:
        """取选中行的事件去重键（用于定位内存里的那条记录）"""
        keys: List[str] = []
        for r in {i.row() for i in self.event_table.selectedIndexes()}:
            item = self.event_table.item(r, 0)
            if item is None:
                continue
            key = item.data(Qt.UserRole + 1)
            if key:
                keys.append(str(key))
        return keys

    def _on_delete_selected(self) -> None:
        """删除选中的超高事件记录（一条一条地删）

        第二十轮交付："超高事件记录支持删除某一条" ——
        原来只能「清空已处理」批量删，现在可以只删选中的那几条。
        """
        rows = {i.row() for i in self.event_table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, "超限预警", "请先选中要删除的事件。")
            return

        event_ids: List[int] = []
        keys: List[str] = []
        for r in rows:
            item = self.event_table.item(r, 0)
            if item is None:
                continue
            try:
                event_id = int(item.data(Qt.UserRole) or 0)
            except (TypeError, ValueError):
                event_id = 0
            if event_id > 0:
                event_ids.append(event_id)
            key = item.data(Qt.UserRole + 1)
            if key:
                keys.append(str(key))

        if not event_ids and not keys:
            QMessageBox.information(self, "超限预警", "选中的行没有可删除的记录。")
            return

        answer = QMessageBox.question(
            self, "超限预警",
            f"将删除选中的 {len(event_ids) or len(keys)} 条超高事件记录。\n"
            f"删除后无法恢复，是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return

        if event_ids and self.db_manager is not None:
            try:
                deleted = int(self.db_manager.clear_over_height_events(
                    event_ids=event_ids) or 0)
            except Exception as exc:
                print(f"[预警] 删除失败: {exc}")
                deleted = 0
        else:
            deleted = 0

        # 缓冲里还没入库的那几条也一并去掉，否则刷新后它又冒出来
        # （内存里没删，界面照旧显示）
        local_deleted = 0
        if keys:
            key_set = set(keys)
            before = len(self._events)
            self._events = [ev for ev in self._events
                            if self._event_key(ev) not in key_set]
            local_deleted = before - len(self._events)
        self._last_op_note = (f'已删除 {deleted} 条'
                              + (f'（另有 {local_deleted} 条未入库记录一并清除）'
                                 if local_deleted else ''))
        self.refresh()

    def _on_acknowledge_all(self) -> None:
        """把当前筛选条件下的全部未处理事件标记为已处理

        "全部"指的是**当前筛选结果里的全部**：MMSI、等级、时间范围都算在内。
        处理前先把条数告诉用户，避免误操作。
        """
        if self.db_manager is None:
            self.refresh()
            return

        filters = self._collect_filters()
        filters.pop('limit', None)
        # "只看待处理"这个开关对批量处理没有意义（本来就只处理未处理的），
        # 去掉它避免和下面的 acknowledged=0 重复传参。
        filters.pop('acknowledged', None)
        # 只对待处理的事件做批量处理，已经处理过的没有意义
        try:
            count = int(self.db_manager.count_over_height_events(
                acknowledged=0, **filters))
        except Exception as exc:
            print(f"[预警] 统计待处理事件失败: {exc}")
            count = 0

        if count <= 0:
            QMessageBox.information(
                self, "超限预警", "当前筛选条件下没有待处理的事件。")
            self.refresh()
            return

        answer = QMessageBox.question(
            self, "超限预警",
            f"将把当前筛选条件下的 {count} 条待处理事件标记为已处理。\n"
            f"是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return

        try:
            changed = int(self.db_manager.acknowledge_over_height_events(
                **filters) or 0)
        except Exception as exc:
            print(f"[预警] 批量处理失败: {exc}")
            changed = 0
        # 缓冲里**还没入库**的那几条也要一起标记，
        # 否则"只看待处理"时它们还会冒出来（库里没有、内存里还是待处理）。
        local_changed = self._ack_local_matching(filters)
        self._last_op_note = (f'已处理 {changed} 条'
                              + (f'，另有 {local_changed} 条未入库记录已在本机标记'
                                 if local_changed else ''))
        self.banner.setText('未检测到超高船舶')
        self.banner.setProperty('role', 'success')
        self._repolish(self.banner)
        self.refresh()

    def _ack_local_matching(self, filters: Dict[str, Any]) -> int:
        """把缓冲里符合筛选条件的未入库事件标记为已处理，返回条数"""
        stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        n = 0
        for ev in self._filter_local(self._events, filters):
            if int(ev.get('acknowledged', 0) or 0):
                continue
            ev['acknowledged'] = 1
            ev['ack_time'] = stamp
            n += 1
        return n

    def _on_clear(self) -> None:
        """删除当前筛选条件下的已处理事件记录"""
        if self.db_manager is None:
            self.refresh()
            return
        filters = self._collect_filters()
        filters.pop('limit', None)
        filters.pop('acknowledged', None)
        try:
            count = int(self.db_manager.count_over_height_events(
                acknowledged=1, **filters))
        except Exception as exc:
            print(f"[预警] 统计已处理事件失败: {exc}")
            count = 0
        if count <= 0:
            QMessageBox.information(
                self, "超限预警", "当前筛选条件下没有已处理的事件记录。")
            self.refresh()
            return
        answer = QMessageBox.question(
            self, "超限预警",
            f"将删除当前筛选条件下的 {count} 条已处理事件记录。\n删除后无法恢复，是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            deleted = int(self.db_manager.clear_over_height_events(
                acknowledged_only=True, **filters) or 0)
        except Exception as exc:
            print(f"[预警] 清理失败: {exc}")
            deleted = 0
        # 缓冲里还没入库、但已经被标记成"已处理"的那几条也一并清掉，
        # 否则它们会在刷新后**复活**（第三十三轮修掉的"删了还在"的根因）。
        local_deleted = self._drop_local_acknowledged(filters)
        self._last_op_note = (f'已删除 {deleted} 条'
                              + (f'（另有 {local_deleted} 条未入库记录一并清除）'
                                 if local_deleted else ''))
        self.refresh()

    def _drop_local_acknowledged(self, filters: Dict[str, Any]) -> int:
        """把缓冲里符合筛选条件、且已标记为已处理的未入库事件清掉"""
        targets = [ev for ev in self._filter_local(self._events, filters)
                   if int(ev.get('acknowledged', 0) or 0)]
        if not targets:
            return 0
        keys = {self._event_key(ev) for ev in targets}
        self._events = [ev for ev in self._events
                        if self._event_key(ev) not in keys]
        return len(targets)

    def export_csv(self) -> None:
        """
        导出事件列表到 CSV

        导出的是**当前筛选条件下的全部记录**（含来源文件、帧号、距离、
        置信度、检测时间等完整字段），而不是界面上那几列的残缺版本。
        """
        try:
            from Core.utils.app_paths import get_export_dir
            default_dir = get_export_dir()
        except Exception:
            default_dir = ''
        default_path = os.path.join(default_dir, '超高事件.csv') if default_dir \
            else '超高事件.csv'
        path, _ = QFileDialog.getSaveFileName(
            self, '导出超高事件', default_path, 'CSV 文件 (*.csv)')
        if not path:
            return
        rows = getattr(self, '_rows', [])
        try:
            with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
                writer = csv.writer(fh)
                writer.writerow(['时间', '检测时间', 'MMSI', '高度(m)', '阈值(m)',
                                 '超阈(倍)', '等级', '来源类型', '来源文件', '帧号',
                                 '距离(m)', '置信度', '已处理', '会话', '航迹', '备注'])
                for r in rows:
                    writer.writerow([
                        r.get('event_time', ''),
                        r.get('detected_at', ''),
                        r.get('mmsi', ''),
                        f"{float(r.get('height_m', 0) or 0):.2f}",
                        f"{float(r.get('threshold_m', 0) or 0):.2f}",
                        f"{float(r.get('exceed_ratio', 0) or 0):.2f}",
                        r.get('alert_level', ''),
                        r.get('source_type', ''),
                        r.get('source_path', ''),
                        r.get('frame_index', ''),
                        f"{float(r.get('distance_m', 0) or 0):.1f}",
                        f"{float(r.get('confidence', 0) or 0):.3f}",
                        '是' if int(r.get('acknowledged', 0) or 0) else '否',
                        r.get('session_id', ''),
                        r.get('track_uid', ''),
                        r.get('notes', ''),
                    ])
            QMessageBox.information(self, '超限预警',
                                    f'已导出 {len(rows)} 条记录到\n{path}')
        except Exception as exc:
            QMessageBox.warning(self, '超限预警', f'导出失败：{exc}')
