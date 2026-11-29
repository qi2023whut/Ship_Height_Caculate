# UI/panels_alert.py
"""
桥梁超高预警面板

一个独立的「超限预警」功能页，做四件事：

1. **设净空**：填上桥梁通航净空（比如 30 m）
2. **定等级**：每一档用**绝对高度**触发（净空 30 m → 一级 25 / 二级 28 / 三级 30），
   可以在表里逐档改成现场要的高度
3. **配预警**：联系人（姓名/电话/邮箱/关注等级）+ 邮件通知（SMTP 参数 + 授权码）
4. **看记录**：所有超高事件按时间倒序列出，可复位（确认）、可导出 CSV

记录只留"那一刻发生了什么"的轻量字段（时间、MMSI、高度、等级、来源文件路径），
**不存图片快照** —— 视频逐帧截图会迅速吃光内存，需要回看时按
source_path + frame_index 回到原视频里翻更省事。
"""
from __future__ import annotations

import csv
import os
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from Core.alerting.config import (
    LEVEL_ORDER, AlertContact, BridgeAlertConfig, EmailSettings,
)
from Core.alerting.notifier import (
    build_alert_email, collect_recipients, send_email, send_test_email,
)
from .style import scale_px


def _mk_table(headers: List[str], stretch_col: Optional[int] = None) -> QTableWidget:
    """
    建一个表格（统一样式）

    列宽策略：按内容自适应，只有指定的那一列拉伸占满剩余宽度。
    不用 ``setStretchLastSection(True)`` —— 它会覆盖最后一列的
    ResizeToContents，把"已复位"这种短列拉成一大片空白。
    """
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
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

    #: 邮件发送结果回传（发信在线程里做，结果用信号回主线程刷新界面）
    _mail_result = pyqtSignal(str, bool)

    def __init__(self, db_manager=None, parent=None):
        super().__init__(parent)
        self.db_manager = db_manager
        self.config: BridgeAlertConfig = BridgeAlertConfig.load()
        self._events: List[Dict[str, Any]] = []
        self._rows: List[Dict[str, Any]] = []   # 最近一次查询结果（导出用）

        self._mail_result.connect(self._on_mail_result)

        self._build_ui()
        self._load_contacts_to_table()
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

        # 复位（= 值班确认）按钮：只针对"超高船舶"这一类记录，
        # 不再承担"清空全部跟踪状态"之类的通用职责。
        #
        # 按钮文案用「全部确认」而不是「复位」：这里的"复位"是
        # *把事件标记为已处理*，不是把程序状态复位，用词统一后
        # 用户一眼能看懂点下去会发生什么。
        self.banner_reset_btn = QPushButton("全部确认")
        self.banner_reset_btn.setProperty("variant", "secondary")
        self.banner_reset_btn.setToolTip(
            "把当前所有「待处理」的超高事件标记为已处理（值班确认）。\n"
            "只改状态、不删记录；误操作可用「清空已处理」删掉。")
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

        # ---- 联系人 ----
        contact_group = QGroupBox("预警联系人")
        c_lay = QVBoxLayout(contact_group)
        c_lay.setContentsMargins(scale_px(12), scale_px(10), scale_px(12), scale_px(10))
        c_lay.setSpacing(scale_px(6))

        self.contact_table = _mk_table(['姓名', '电话', '邮箱', '关注等级'],
                                       stretch_col=2)
        # 联系人表**要能直接编辑**（姓名/电话/邮箱就地改），
        # 关注等级用下拉框选，避免手打错字。
        self.contact_table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.AnyKeyPressed)
        self.contact_table.setMinimumHeight(scale_px(120))
        self.contact_table.itemChanged.connect(self._on_contact_edited)
        c_lay.addWidget(self.contact_table)

        c_btn = QHBoxLayout()
        add_btn = QPushButton("新增联系人")
        add_btn.clicked.connect(self._on_add_contact)
        del_btn = QPushButton("删除选中")
        del_btn.clicked.connect(self._on_remove_contact)
        c_btn.addWidget(add_btn)
        c_btn.addWidget(del_btn)
        c_btn.addStretch()
        c_lay.addLayout(c_btn)
        top_row.addWidget(contact_group)

        # ---- 邮件通知 ----
        #
        # 上一版只有一行 notify_mode='email'，界面上没有任何 SMTP 参数，
        # 选了也没人发信。这里把服务器 / 端口 / 授权码 / 收件人全做成可填的，
        # 并提供「测试发送」按钮——上线前能自己确认通道是通的。
        mail_group = QGroupBox("邮件通知")
        m_form = QFormLayout(mail_group)
        m_form.setContentsMargins(scale_px(12), scale_px(10),
                                  scale_px(12), scale_px(10))
        m_form.setSpacing(scale_px(6))

        self.mail_enabled_check = QCheckBox("启用邮件通知")
        self.mail_enabled_check.setToolTip(
            "开启后，检测到超高船舶会立即向收件人发送预警邮件。")
        self.mail_enabled_check.toggled.connect(self._on_settings_changed)
        m_form.addRow(self.mail_enabled_check)

        self.smtp_host_edit = QLineEdit()
        self.smtp_host_edit.setPlaceholderText("smtp.qq.com")
        self.smtp_host_edit.setMaximumWidth(scale_px(220))
        m_form.addRow("SMTP 服务器:", self.smtp_host_edit)

        port_row = QHBoxLayout()
        self.smtp_port_spin = QDoubleSpinBox()
        self.smtp_port_spin.setRange(1, 65535)
        self.smtp_port_spin.setDecimals(0)
        self.smtp_port_spin.setMaximumWidth(scale_px(90))
        port_row.addWidget(self.smtp_port_spin)
        port_row.addStretch()
        m_form.addRow("端口:", port_row)

        # 「使用 SSL」原来和端口框挤在同一行，两项加起来比整张卡片还宽，
        # 缩放到 150% 时会把这一页顶出可视区。单独占一行后就只影响自身宽度。
        self.smtp_ssl_check = QCheckBox("使用 SSL (465 端口)")
        m_form.addRow(self.smtp_ssl_check)

        self.mail_verify_check = QCheckBox("跳过 TLS 证书校验")
        self.mail_verify_check.setToolTip(
            "默认会校验服务器证书（更安全）。\n"
            "只有内网自签证书的邮件服务器才需要勾选这里。")
        m_form.addRow(self.mail_verify_check)

        self.mail_sender_edit = QLineEdit()
        self.mail_sender_edit.setPlaceholderText("发件邮箱（QQ 邮箱填完整地址）")
        m_form.addRow("发件邮箱:", self.mail_sender_edit)

        self.mail_password_edit = QLineEdit()
        self.mail_password_edit.setEchoMode(QLineEdit.Password)
        self.mail_password_edit.setPlaceholderText(
            "客户端授权码（不是邮箱登录密码）")
        self.mail_password_edit.setToolTip(
            "QQ 邮箱需要先在「设置 → 账户」里开启 SMTP 服务并生成授权码，\n"
            "这里填那个授权码。")
        m_form.addRow("授权码:", self.mail_password_edit)

        self.mail_recipients_edit = QLineEdit()
        self.mail_recipients_edit.setPlaceholderText(
            "收件人邮箱，多个用分号或逗号分隔")
        self.mail_recipients_edit.setToolTip(
            "留空时使用「预警联系人」里填了邮箱的联系人。")
        m_form.addRow("收件人:", self.mail_recipients_edit)

        mail_btn = QHBoxLayout()
        self.mail_test_btn = QPushButton("测试发送")
        self.mail_test_btn.setProperty("variant", "secondary")
        self.mail_test_btn.setToolTip(
            "按上面的参数发一封测试邮件，确认通道是通的。")
        self.mail_test_btn.clicked.connect(self._on_test_email)
        mail_btn.addWidget(self.mail_test_btn)
        mail_btn.addStretch()
        m_form.addRow(mail_btn)

        top_row.addWidget(mail_group)
        root.addLayout(top_row)

        # ---- 等级说明 ----
        level_hint = QLabel(
            '等级按「绝对高度」判定：实测高度达到哪一档的触发高度，就报哪一档'
            '（取满足条件的最严重一档）。'
            '例如净空 30 m、一级 25 m / 二级 28 m / 三级 30 m 时，'
            '测得 28.4 m 报二级，测得 31 m 报三级。'
            '联系人只接收达到其"关注等级"及以上的预警。')
        level_hint.setProperty("role", "caption")
        level_hint.setWordWrap(True)
        root.addWidget(level_hint)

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
        self.filter_mmsi.setPlaceholderText("前缀匹配，留空为全部")
        self.filter_mmsi.setClearButtonEnabled(True)
        self.filter_mmsi.setMaximumWidth(scale_px(160))
        self.filter_mmsi.textChanged.connect(self.refresh)
        filter_row.addWidget(self.filter_mmsi)

        filter_row.addWidget(QLabel("等级:"))
        self.filter_level = QComboBox()
        # 选项**不写死**：等 _refresh_level_choices() 按用户当前配置的
        # 等级表来填（建了几级就有几级，删了一级就少一级）。
        self.filter_level.addItem("全部", "")
        self.filter_level.currentIndexChanged.connect(self.refresh)
        filter_row.addWidget(self.filter_level)

        self.filter_pending_only = QCheckBox("只看待处理")
        self.filter_pending_only.toggled.connect(self.refresh)
        filter_row.addWidget(self.filter_pending_only)

        filter_row.addStretch()
        e_lay.addLayout(filter_row)

        # 第二行：时间范围 + 重置
        # 筛选条件拆成两行：一行五个控件在 150% 缩放下需要 1000+px，
        # 而面板只有 ~650px，会把整排控件挤出可视区（用户反馈的
        # "栏目被遮挡"就是这里）。
        filter_row2 = QHBoxLayout()
        filter_row2.setSpacing(scale_px(6))

        filter_row2.addWidget(QLabel("时间:"))
        self.filter_range = QComboBox()
        for text, days in (("全部", -1), ("今天", 0), ("最近 7 天", 7),
                           ("最近 30 天", 30), ("最近 90 天", 90)):
            self.filter_range.addItem(text, days)
        self.filter_range.currentIndexChanged.connect(self.refresh)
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
            '来源', '距离(m)', '已处理',
        ])
        self.event_table.setSortingEnabled(True)
        e_lay.addWidget(self.event_table)

        # 「复位」到底怎么用 —— 在事件表上方明说，省得用户猜。
        ack_hint = QLabel(
            '事件产生后默认是「待处理」，会一直计入上方的待处理统计。'
            '「确认」＝值班人员已经核实并处理了该船，事件被标记为「已处理」'
            '（数据库里只改状态，不删记录，可随时导出回看）。'
            '「清空已处理」才会真正把已确认的记录从数据库删除。')
        ack_hint.setProperty("role", "caption")
        ack_hint.setWordWrap(True)
        e_lay.addWidget(ack_hint)

        e_btn = QHBoxLayout()
        self.ack_btn = QPushButton("确认选中")
        self.ack_btn.setToolTip("把选中的超高事件标记为已处理（不再计入待处理数）")
        self.ack_btn.clicked.connect(self._on_acknowledge)
        self.ack_all_btn = QPushButton("全部确认")
        self.ack_all_btn.setToolTip("把当前筛选条件下的全部未处理事件标记为已处理")
        self.ack_all_btn.clicked.connect(self._on_acknowledge_all)
        self.export_btn = QPushButton("导出 CSV")
        self.export_btn.setToolTip("导出当前筛选条件下的全部事件（含来源文件、帧号等完整字段）")
        self.export_btn.clicked.connect(self.export_csv)
        self.clear_btn = QPushButton("清空已处理")
        self.clear_btn.setToolTip("彻底删除当前筛选条件下的已处理记录（不可恢复）")
        self.clear_btn.clicked.connect(self._on_clear)
        for b in (self.ack_btn, self.ack_all_btn, self.export_btn, self.clear_btn):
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
        self._apply_email_to_ui()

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

        影响两处下拉：
        · 事件表上方的「等级」筛选
        · 联系人表里的「关注等级」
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

        table = getattr(self, 'contact_table', None)
        if table is None:
            return
        for r in range(table.rowCount()):
            cell = table.cellWidget(r, 3)
            if not isinstance(cell, QComboBox):
                continue
            selected = cell.currentText().strip()
            cell.blockSignals(True)
            cell.clear()
            for name in names:
                cell.addItem(name)
            idx = cell.findText(selected)
            if idx < 0:
                if selected:
                    # 配置里已经删掉的等级，保留在名单里但不让它选错
                    cell.addItem(selected)
                    idx = cell.count() - 1
                else:
                    idx = 0
            cell.setCurrentIndex(max(0, idx))
            cell.blockSignals(False)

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
    # 邮件参数
    # ------------------------------------------------------------------
    def _apply_email_to_ui(self) -> None:
        """把邮件配置写回界面"""
        cfg = self.config.email
        self.mail_enabled_check.blockSignals(True)
        self.mail_enabled_check.setChecked(bool(cfg.enabled))
        self.mail_enabled_check.blockSignals(False)
        self.smtp_host_edit.setText(cfg.smtp_host)
        self.smtp_port_spin.setValue(float(cfg.smtp_port))
        self.smtp_ssl_check.setChecked(bool(cfg.use_ssl))
        self.mail_verify_check.setChecked(not bool(cfg.verify_ssl))
        self.mail_sender_edit.setText(cfg.sender)
        self.mail_password_edit.setText(cfg.password)
        self.mail_recipients_edit.setText('; '.join(cfg.recipients))

    def _collect_email(self) -> None:
        """从界面收集邮件配置"""
        raw = self.mail_recipients_edit.text()
        recipients: List[str] = []
        for chunk in raw.replace(',', ';').replace('，', ';').split(';'):
            text = chunk.strip()
            if text and text not in recipients:
                recipients.append(text)
        self.config.email = EmailSettings(
            enabled=bool(self.mail_enabled_check.isChecked()),
            smtp_host=self.smtp_host_edit.text().strip() or 'smtp.qq.com',
            smtp_port=int(self.smtp_port_spin.value()),
            use_ssl=bool(self.smtp_ssl_check.isChecked()),
            verify_ssl=not bool(self.mail_verify_check.isChecked()),
            sender=self.mail_sender_edit.text().strip(),
            password=self.mail_password_edit.text(),
            recipients=recipients,
            subject_prefix=self.config.email.subject_prefix,
        )

    def _on_test_email(self) -> None:
        """「测试发送」：按当前参数发一封测试邮件"""
        self._collect_email()
        cfg = self.config.email
        targets = collect_recipients(cfg, self.config.contacts)
        if not targets:
            QMessageBox.warning(
                self, "超限预警",
                "请先填写收件人邮箱\n（在上面的「收件人」里填，或在联系人表里给联系人填邮箱）。")
            return
        # 「收件人」已经由上面的合并结果保证了，这里只看还缺什么
        missing = [item for item in cfg.missing() if item != '收件人']
        if missing:
            QMessageBox.warning(
                self, "超限预警",
                "还缺少：{'、'.join(missing)}\n（授权码在邮箱网页版的「设置 → 账户」里生成）")
            return
        ok, msg = send_test_email(cfg, targets[0])
        if ok:
            QMessageBox.information(self, "超限预警", f"✅ {msg}")
        else:
            QMessageBox.warning(self, "超限预警", f"❌ {msg}")

    # ------------------------------------------------------------------
    def _on_settings_changed(self) -> None:
        """界面上的阈值/等级/邮件开关变化 → 立即生效并下发到检测器"""
        self.config.enabled = bool(self.enabled_checkbox.isChecked())
        self.config.threshold_m = float(self.threshold_spin.value())
        self._collect_levels()
        self._collect_email()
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
        self._load_contacts_to_table()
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
    # 联系人
    # ==================================================================
    def _load_contacts_to_table(self) -> None:
        self.contact_table.blockSignals(True)
        self.contact_table.setRowCount(0)
        for c in self.config.contacts:
            row = self.contact_table.rowCount()
            self.contact_table.insertRow(row)
            self.contact_table.setItem(row, 0, QTableWidgetItem(c.name))
            self.contact_table.setItem(row, 1, QTableWidgetItem(c.phone))
            self.contact_table.setItem(row, 2, QTableWidgetItem(c.email))
            self.contact_table.setCellWidget(row, 3, self._make_level_combo(c.min_level))
        self.contact_table.blockSignals(False)

    def _make_level_combo(self, level: str) -> QComboBox:
        """生成"关注等级"下拉（避免手打错字）"""
        combo = QComboBox()
        for name in self._level_choices():
            combo.addItem(name)
        text = str(level or '').strip()
        idx = combo.findText(text)
        if idx < 0:
            if text:
                combo.addItem(text)
                idx = combo.count() - 1
            else:
                idx = 0
        combo.setCurrentIndex(max(0, idx))
        combo.currentIndexChanged.connect(self._on_contact_edited)
        return combo

    def _on_contact_edited(self) -> None:
        """联系人表格内容变化 → 立即收集到配置"""
        self._collect_contacts()

    def _on_add_contact(self) -> None:
        """新增一行联系人（默认关注最轻的一档）"""
        row = self.contact_table.rowCount()
        self.contact_table.insertRow(row)
        self.contact_table.setItem(row, 0, QTableWidgetItem(''))
        self.contact_table.setItem(row, 1, QTableWidgetItem(''))
        self.contact_table.setItem(row, 2, QTableWidgetItem(''))
        self.contact_table.setCellWidget(
            row, 3, self._make_level_combo(self.config.first_level()))
        # 让用户直接填第 0 列
        cell = self.contact_table.item(row, 0)
        if cell is not None:
            self.contact_table.editItem(cell)

    def _on_remove_contact(self) -> None:
        """删除选中的联系人"""
        rows = {i.row() for i in self.contact_table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, "超限预警", "请先选中要删除的联系人。")
            return
        for r in sorted(rows, reverse=True):
            self.contact_table.removeRow(r)
        self._collect_contacts()

    def _collect_contacts(self) -> None:
        """从表格收集联系人到配置"""
        contacts: List[AlertContact] = []
        for r in range(self.contact_table.rowCount()):
            def cell(idx: int) -> str:
                it = self.contact_table.item(r, idx)
                return it.text().strip() if it is not None else ''
            combo = self.contact_table.cellWidget(r, 3)
            level = combo.currentText().strip() if combo is not None else ''
            if not level:
                it = self.contact_table.item(r, 3)
                level = it.text().strip() if it is not None else ''
            contacts.append(AlertContact(
                name=cell(0), phone=cell(1), email=cell(2),
                min_level=level or self.config.first_level(),
            ))
        self.config.contacts = contacts

    def commit_contacts(self) -> None:
        """表格内容变化后由外部调用，收集到配置"""
        self._collect_contacts()

    # ==================================================================
    # 事件
    # ==================================================================
    def on_over_height(self, event: Dict[str, Any]) -> None:
        """
        收到超高事件（由检测器回调）

        :param event: 事件字典（键名与数据库列一致）
        """
        try:
            self._events.append(dict(event))
        except Exception:
            return

        # 落库（只存时刻信息，不存图片）
        if self.db_manager is not None:
            try:
                self.db_manager.insert_over_height_event(event)
            except Exception as exc:
                print(f"[预警] 事件入库失败: {exc}")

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

        # 邮件通知（失败只提示，不打断测量）
        self._send_alert_mail(event)

    def _send_alert_mail(self, event: Dict[str, Any]) -> None:
        """
        把超高事件以邮件发出

        发信在**后台线程**里做：SMTP 握手 + 登录最坏要等十几秒，
        放在主线程会把视频处理卡住。结果用信号回主线程刷新横幅。
        """
        try:
            self._collect_email()
            cfg = self.config.email
            if not cfg.enabled:
                return
            targets = collect_recipients(cfg, self.config.contacts)
            if not targets:
                print('[预警] 已开启邮件通知，但没有收件人')
                return
            subject, body = build_alert_email(event, cfg)
        except Exception as exc:
            print(f"[预警] 邮件通知异常: {exc}")
            return

        def worker() -> None:
            try:
                ok, msg = send_email(cfg, subject, body, recipients=targets)
            except Exception as exc:            # 兜底，绝不让线程静默死掉
                ok, msg = False, f'发送异常：{exc}'
            if ok:
                print(f'[预警] 邮件已发送: {msg}')
            else:
                print(f'[预警] 邮件发送失败: {msg}')
            self._mail_result.emit(msg, bool(ok))

        threading.Thread(target=worker, daemon=True).start()

    def _on_mail_result(self, msg: str, ok: bool) -> None:
        """邮件发送结果回到主线程（刷新横幅）"""
        try:
            if not ok:
                self.banner.setText(f'{self.banner.text()}　（邮件未发出：{msg}）')
            else:
                self.banner.setText(f'{self.banner.text()}　（邮件已发出）')
        except Exception:
            pass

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

    def _on_reset_filters(self) -> None:
        """重置所有筛选条件"""
        self.filter_mmsi.blockSignals(True)
        self.filter_mmsi.clear()
        self.filter_mmsi.blockSignals(False)
        self.filter_level.blockSignals(True)
        self.filter_level.setCurrentIndex(0)
        self.filter_level.blockSignals(False)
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
        filters = self._collect_filters()
        if self.db_manager is not None:
            try:
                rows = self.db_manager.query_over_height_events(**filters)
            except Exception as exc:
                print(f"[预警] 读取事件失败: {exc}")
                rows = []
        else:
            # 没有数据库时退回到内存记录（按同样条件过滤）
            rows = self._filter_local(self._events, filters)

        # 内存里尚未入库的也要能看到
        known = {str(r.get('event_time')) + '|' + str(r.get('mmsi')) + '|' +
                 str(r.get('height_m')) for r in rows}
        for ev in self._events:
            key = (str(ev.get('event_time')) + '|' + str(ev.get('mmsi')) + '|' +
                   str(ev.get('height_m')))
            if key not in known:
                rows.insert(0, ev)
                known.add(key)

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
                str(r.get('source_type', '')),
                f"{float(r.get('distance_m', 0) or 0):.0f}",
                '是' if ack else '否',
            ]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                # 第 0 列记录数据库主键，复位时按 id 精确定位，
                # 不用"时间相同就算同一条"这种会撞车的方式
                if col == 0:
                    try:
                        item.setData(Qt.UserRole, int(r.get('id', 0) or 0))
                    except (TypeError, ValueError):
                        item.setData(Qt.UserRole, 0)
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

        self._update_stat(rows)

    @staticmethod
    def _filter_local(rows: List[Dict[str, Any]],
                      filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """无数据库时按同样条件过滤内存记录"""
        out = list(rows)
        mmsi = filters.get('mmsi')
        if mmsi:
            out = [r for r in out if str(r.get('mmsi', '')).startswith(str(mmsi))]
        level = filters.get('alert_level')
        if level:
            out = [r for r in out if str(r.get('alert_level', '')) == str(level)]
        if filters.get('acknowledged') == 0:
            out = [r for r in out if not int(r.get('acknowledged', 0) or 0)]
        since = filters.get('since')
        if since:
            out = [r for r in out if str(r.get('event_time', '')) >= str(since)]
        return out

    def _update_stat(self, rows: List[Dict[str, Any]]) -> None:
        """更新统计条：总数 / 待处理 / 分等级计数 / 最大超阈倍数"""
        total = len(rows)
        pending = sum(1 for r in rows if not int(r.get('acknowledged', 0) or 0))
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
        text = (f'共 {total} 条，待处理 {pending} 条'
                f'　|　最高 {max_height:.2f} m，最大超阈 {max_ratio:.2f} 倍')
        if level_bits:
            text += f'　|　{level_bits}'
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
        """复位选中的事件（按数据库主键精确定位）"""
        rows = {i.row() for i in self.event_table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, "超限预警", "请先选中要复位的事件。")
            return
        if self.db_manager is not None:
            try:
                for r in rows:
                    item = self.event_table.item(r, 0)
                    if item is None:
                        continue
                    event_id = int(item.data(Qt.UserRole) or 0)
                    if event_id <= 0:
                        # 没有 id（内存记录）→ 退回按时间 + MMSI 匹配
                        self._ack_by_key(item.text())
                        continue
                    self.db_manager.acknowledge_over_height_events(event_id)
            except Exception as exc:
                print(f"[预警] 复位失败: {exc}")
        self.refresh()

    def _ack_by_key(self, event_time: str) -> None:
        """按事件时间回退匹配（老数据没有 id 时使用）"""
        try:
            for row in self.db_manager.query_over_height_events(limit=2000):
                if str(row.get('event_time')) == event_time:
                    self.db_manager.acknowledge_over_height_events(int(row['id']))
                    return
        except Exception as exc:
            print(f"[预警] 复位回退匹配失败: {exc}")

    def _on_acknowledge_all(self) -> None:
        """复位当前筛选条件下的全部未确认事件

        "全部"指的是**当前筛选结果里的全部**：MMSI、等级、时间范围都算在内。
        复位前先把条数告诉用户，避免误操作。
        """
        if self.db_manager is None:
            self.refresh()
            return

        filters = self._collect_filters()
        filters.pop('limit', None)
        # "只看待处理"这个开关对批量复位没有意义（本来就只复位未处理的），
        # 去掉它避免和下面的 acknowledged=0 重复传参。
        filters.pop('acknowledged', None)
        # 只对待处理的事件做批量复位，已经复位过的没有意义
        try:
            count = int(self.db_manager.count_over_height_events(
                acknowledged=0, **filters))
        except Exception as exc:
            print(f"[预警] 统计待复位事件失败: {exc}")
            count = 0

        if count <= 0:
            QMessageBox.information(
                self, "超限预警", "当前筛选条件下没有待复位的事件。")
            self.refresh()
            return

        answer = QMessageBox.question(
            self, "超限预警",
            f"将把当前筛选条件下的 {count} 条待处理事件标记为已复位。\n"
            f"是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return

        try:
            self.db_manager.acknowledge_over_height_events(**filters)
        except Exception as exc:
            print(f"[预警] 批量复位失败: {exc}")
        self.banner.setText('未检测到超高船舶')
        self.banner.setProperty('role', 'success')
        self._repolish(self.banner)
        self.refresh()

    def _on_clear(self) -> None:
        """清空当前筛选条件下的已复位事件记录"""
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
            print(f"[预警] 统计已复位事件失败: {exc}")
            count = 0
        if count <= 0:
            QMessageBox.information(
                self, "超限预警", "当前筛选条件下没有已复位的事件记录。")
            self.refresh()
            return
        answer = QMessageBox.question(
            self, "超限预警",
            f"将删除当前筛选条件下的 {count} 条已复位事件记录。\n删除后无法恢复，是否继续？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer != QMessageBox.Yes:
            return
        try:
            self.db_manager.clear_over_height_events(acknowledged_only=True,
                                                     **filters)
        except Exception as exc:
            print(f"[预警] 清理失败: {exc}")
        self.refresh()

    def export_csv(self) -> None:
        """
        导出事件列表到 CSV

        导出的是**当前筛选条件下的全部记录**（含来源文件、帧号、距离、
        置信度、已通知人等完整字段），而不是界面上那几列的残缺版本。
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
                writer.writerow(['时间', 'MMSI', '高度(m)', '阈值(m)', '超阈(倍)',
                                 '等级', '来源类型', '来源文件', '帧号', '距离(m)',
                                 '置信度', '已通知', '已复位', '会话', '航迹', '备注'])
                for r in rows:
                    writer.writerow([
                        r.get('event_time', ''),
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
                        r.get('notified', ''),
                        '是' if int(r.get('acknowledged', 0) or 0) else '否',
                        r.get('session_id', ''),
                        r.get('track_uid', ''),
                        r.get('notes', ''),
                    ])
            QMessageBox.information(self, '超限预警',
                                    f'已导出 {len(rows)} 条记录到\n{path}')
        except Exception as exc:
            QMessageBox.warning(self, '超限预警', f'导出失败：{exc}')
