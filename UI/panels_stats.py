# UI/panels_stats.py
"""
精度统计面板

一个独立的「精度统计」功能页，回答三个问题：

1. **这次测得准不准？** → 与人工标注的参考真值比较（相对误差 / RMSE / 合格率）
2. **测得稳不稳？** → 同一条船连续帧的高度抖动（精密度，不需要真值）
3. **误差改正到底有没有用？** → 改正前 vs 改正后的指标对比

设计上刻意把"准确度"和"精密度"分开呈现，因为两者的前提完全不同：
没有参考真值时只能算精密度，硬把抖动叫成"精度"是不诚实的。

图表用 matplotlib 的 Qt 后端直接嵌进界面（``backend_qtagg``），
不是把图导成 PNG 再贴标签 —— 那样放大是糊的，也没法交互。
"""
from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional, Sequence

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSizePolicy, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from Core.measurement.metrics import (
    REL_ERROR_PASS, AccuracySummary, MetricsCollector, build_sample,
    group_by_track, rel_error_pass_rate, summarize,
)
from .table_items import SortableTableItem
from .style import font_px, get_ui_scale, scale_px, set_role

# 与界面设计令牌一致的图表配色（macOS 语义色）
C_ACCENT = '#007AFF'
C_ORANGE = '#FF9F0A'
C_GREEN = '#34C759'
C_RED = '#FF3B30'
C_PURPLE = '#AF52DE'
C_GRID = '#E5E5EA'
C_TEXT = '#1C1C1E'
C_TEXT2 = '#3C3C43'
C_BG = '#FFFFFF'


def _setup_matplotlib() -> bool:
    """配置 matplotlib（Qt 后端 + 中文字体），返回是否可用"""
    try:
        import matplotlib
        matplotlib.use('QtAgg', force=False)
        from matplotlib import rcParams
    except Exception:
        return False
    try:
        rcParams['font.sans-serif'] = [
            'Microsoft YaHei UI', 'Microsoft YaHei', 'SimHei',
            'PingFang SC', 'DejaVu Sans',
        ]
        rcParams['axes.unicode_minus'] = False
        rcParams['font.size'] = 9
        rcParams['figure.facecolor'] = C_BG
        rcParams['axes.facecolor'] = C_BG
        rcParams['axes.edgecolor'] = C_GRID
        rcParams['axes.labelcolor'] = C_TEXT2
        rcParams['xtick.color'] = C_TEXT2
        rcParams['ytick.color'] = C_TEXT2
        rcParams['grid.color'] = C_GRID
        rcParams['grid.linewidth'] = 0.8
    except Exception:
        pass
    return True


_HAS_MPL = _setup_matplotlib()


class _KpiCard(QFrame):
    """单个 KPI 指标卡"""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName('cardPanel')
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setProperty('role', 'caption')
        lay.addWidget(self.title_label)

        self.value_label = QLabel('--')
        # 字号必须跟着界面缩放走：写死 20px 时，缩到 150% 周围的字都变大了，
        # 只有 KPI 数字还是原尺寸，视觉上"出格"。
        self.value_label.setStyleSheet(
            f"font-size: {font_px('font_head')}px; font-weight: 700;")
        lay.addWidget(self.value_label)

        self.hint_label = QLabel('')
        self.hint_label.setProperty('role', 'caption')
        self.hint_label.setStyleSheet(f"font-size: {font_px('font_small')}px;")
        lay.addWidget(self.hint_label)

    def set_value(self, value: str, hint: str = '', role: str = '') -> None:
        self.value_label.setText(value)
        self.hint_label.setText(hint)
        set_role(self.value_label, role or 'accent')


class AccuracyStatsPanel(QWidget):
    """
    精度统计面板

    对外接口：
        ``record_ship()``     登记一次测量（图片/视频链路都会调用）
        ``refresh()``         从数据库重新加载并重绘
        ``set_reference()``   给某条样本补录参考真值
        ``export_csv()``      导出指标样本
    """

    #: 图表固定留白（画布 4×2.6 英寸时的比例），见 ``_plot()`` 里的说明
    #: right 要留够：最后一个刻度标签是以刻度为中心画的，
    #: 宽度的一半会伸到坐标区外面，右边距不够就会顶出画布。
    _PLOT_MARGINS = {'left': 0.20, 'right': 0.94, 'top': 0.86, 'bottom': 0.19}
    #: 横轴标签要旋转的图，底部要多留一点、右侧留更多
    #: （右侧还要给"平均抖动"那根副轴的标题让位）
    _PLOT_MARGINS_ROTATED = {'left': 0.20, 'right': 0.80, 'top': 0.86, 'bottom': 0.32}
    #: 图表画布基准像素尺寸（会按界面缩放比例放大）
    _CANVAS_W = 400
    _CANVAS_H = 260
    #: 图表画布的 dpi（字号从"磅"换算成像素时要用）
    _CANVAS_DPI = 100
    #: 「各航迹指标对比」最多画几条航迹（再多航迹名会互相压）
    _MAX_TRACK_GROUPS = 10

    def __init__(self, db_manager=None, parent=None):
        super().__init__(parent)
        self.db_manager = db_manager
        self.collector = MetricsCollector()
        self._samples: List[Dict[str, Any]] = []
        self._session_id = ''
        #: 「选中航迹」统计范围下的航迹标识
        self._selected_track_uid = ''

        #: 实时高度曲线的数据点 ``[(序号, 改正后高度, 改正前高度), ...]``
        self._live_points: List[tuple] = []
        #: 实时曲线的重绘节流定时器（视频 10Hz 时不至于把界面卡住）
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(250)
        self._live_timer.setSingleShot(True)
        self._live_timer.timeout.connect(self._draw_live_curve)

        self._build_ui()

    # ------------------------------------------------------------------
    # 界面
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # ── 顶部：标题 + 工具条 ──
        #
        # 标题单独一行，工具条另起一行：
        # 挤在一行时，界面缩放到 125% 以上，标题会被挤扁、
        # 文字显示不全（"测量精度统计" 被压到 138px，只放得下 4 个字）。
        title = QLabel('测量精度统计')
        title.setProperty('heading', 'true')
        root.addWidget(title)

        header = QHBoxLayout()
        header.setSpacing(8)

        self.source_combo = QComboBox()
        self.source_combo.addItem('当前会话', 'session')
        self.source_combo.addItem('全部记录', 'all')
        self.source_combo.addItem('选中航迹', 'track')
        self.source_combo.setToolTip('统计范围：\n'
                                      '· 当前会话 —— 只算本次打开的视频/图片序列\n'
                                      '· 全部记录 —— 数据库里所有样本\n'
                                      '· 选中航迹 —— 只算「数据库查询」里选中的那条航迹')
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        header.addWidget(self.source_combo)

        self.correction_combo = QComboBox()
        self.correction_combo.addItem('全部样本', 'all')
        self.correction_combo.addItem('已改正', 'corrected')
        self.correction_combo.addItem('未改正', 'raw')
        self.correction_combo.setToolTip(
            '按"本次是否开启了误差改正"过滤样本。\n'
            '开启/关闭改正各跑一遍，就能直接对比改正的效果。')
        self.correction_combo.currentIndexChanged.connect(self._on_source_changed)
        header.addWidget(self.correction_combo)

        self.refresh_btn = QPushButton('刷新')
        self.refresh_btn.setProperty('variant', 'secondary')
        self.refresh_btn.clicked.connect(self.refresh)
        header.addWidget(self.refresh_btn)

        self.export_btn = QPushButton('导出 CSV')
        self.export_btn.setProperty('variant', 'secondary')
        self.export_btn.clicked.connect(self.export_csv)
        header.addWidget(self.export_btn)

        self.clear_btn = QPushButton('清空')
        self.clear_btn.setProperty('variant', 'danger')
        self.clear_btn.clicked.connect(self.clear_all)
        header.addWidget(self.clear_btn)

        header.addStretch()
        root.addLayout(header)

        # ── 参考值行 ────────────────────────────────────────────────
        #
        # 「参考真值」以前只能一格一格手填。一条船几十上百帧时根本填不完，
        # 这里给一个自动口径：**取前 N 次测量的平均值**（或全部测量的平均值）
        # 作为参考值，点「统计」一次算完并把结果写回样本表。
        #
        # 口径上改正前与改正后**分开算**：
        #   改正前的指标 → 用"改正前 N 点平均值"当参考值；
        #   改正后的指标 → 用"改正后 N 点平均值"当参考值。
        # 所以这里会显示两个参考值，样本表里也存两列。
        ref_row = QHBoxLayout()
        ref_row.setSpacing(6)

        ref_row.addWidget(QLabel('参考值:'))

        self.ref_mode_combo = QComboBox()
        self.ref_mode_combo.addItem('前 N 次测量取平均', 'first')
        self.ref_mode_combo.addItem('全部测量取平均', 'all')
        self.ref_mode_combo.setToolTip(
            '参考值的取法：\n'
            '· 前 N 次测量取平均 —— 用最早的 N 次结果作为基准\n'
            '· 全部测量取平均 —— 用当前范围内的全部结果作为基准\n'
            '改正前与改正后各算各的参考值：\n'
            '改正前的指标以「改正前 N 点平均值」为参考，\n'
            '改正后的指标以「改正后 N 点平均值」为参考。')
        self.ref_mode_combo.currentIndexChanged.connect(
            self._on_ref_mode_changed)
        ref_row.addWidget(self.ref_mode_combo)

        self.ref_count_spin = QDoubleSpinBox()
        self.ref_count_spin.setRange(1, 100000)
        self.ref_count_spin.setDecimals(0)
        self.ref_count_spin.setValue(10)
        self.ref_count_spin.setSuffix(' 次')
        self.ref_count_spin.setMaximumWidth(scale_px(90))
        self.ref_count_spin.setToolTip('取最早的几次测量参与平均')
        ref_row.addWidget(self.ref_count_spin)

        self.ref_run_btn = QPushButton('统计')
        self.ref_run_btn.setToolTip(
            '按上面的口径算出参考值（改正前/改正后各一个），'
            '写回样本并重画全部图表')
        self.ref_run_btn.clicked.connect(self._on_run_statistics)
        ref_row.addWidget(self.ref_run_btn)

        # 统计口径说明单独占一行：跟按钮挤在同一行时，
        # 这个标签的固有宽度会把整个统计页的最小宽度顶到 850px 以上，
        # 125%/150% 缩放下页面就被撑出屏幕。
        self.ref_value_label = QLabel('改正后参考值: --　|　改正前参考值: --')
        self.ref_value_label.setProperty('role', 'accent')
        self.ref_value_label.setWordWrap(True)

        ref_row.addStretch()
        root.addLayout(ref_row)
        root.addWidget(self.ref_value_label)

        # ── KPI 卡片行（4 × 2）──
        kpi_row = QGridLayout()
        kpi_row.setSpacing(8)
        self.kpi_cards = {
            'samples': _KpiCard('样本数'),
            'grade': _KpiCard('综合评级'),
            'rel': _KpiCard('平均相对误差'),
            'pass': _KpiCard('合格率'),
            'rmse': _KpiCard('RMSE'),
            'jitter': _KpiCard('时序抖动'),
            'improve': _KpiCard('改正改善（抖动）'),
            'improve_err': _KpiCard('改正改善（误差）'),
        }
        for i, card in enumerate(self.kpi_cards.values()):
            kpi_row.addWidget(card, i // 4, i % 4)
        root.addLayout(kpi_row)

        # ── 图表区 ──
        charts_box = QGroupBox('指标图表')
        charts_layout = QGridLayout(charts_box)
        charts_layout.setSpacing(8)

        self.canvas_height = self._make_canvas()
        self.canvas_error = self._make_canvas()
        self.canvas_hist = self._make_canvas()
        self.canvas_track = self._make_canvas()
        #: 实时高度曲线（每次测量追加一点，立刻反映最新高度）
        self.canvas_live = self._make_canvas()

        self.charts_layout = charts_layout
        self.charts_box = charts_box
        #: 前四张图按网格排布，最后一张（实时曲线）横跨整行
        self._chart_widgets = [self.canvas_height, self.canvas_error,
                               self.canvas_hist, self.canvas_track,
                               self.canvas_live]
        self._chart_cols = 0
        self._apply_chart_columns()
        root.addWidget(charts_box, 1)

        # ── 样本表 ──
        table_box = QGroupBox('指标样本（可直接填写「参考真值」以计算绝对精度）')
        table_layout = QVBoxLayout(table_box)

        # 批量操作条：一条船往往有几十上百帧，真值是同一个，
        # 逐格填写太折磨人 —— 这里支持"一次填给整条航迹"。
        batch_row = QHBoxLayout()
        batch_row.setSpacing(6)
        batch_row.addWidget(QLabel('批量设置参考真值:'))
        self.batch_ref_edit = QLineEdit()
        self.batch_ref_edit.setPlaceholderText('参考真值 (m)')
        self.batch_ref_edit.setMaximumWidth(scale_px(140))
        batch_row.addWidget(self.batch_ref_edit)
        self.batch_ref_btn = QPushButton('应用到选中航迹')
        self.batch_ref_btn.setProperty('variant', 'secondary')
        self.batch_ref_btn.setToolTip(
            '把上面的参考真值一次写给选中行所属的整条航迹\n'
            '（一条船的各帧高度应当对应同一个真值）')
        self.batch_ref_btn.clicked.connect(self._on_batch_reference)
        batch_row.addWidget(self.batch_ref_btn)
        batch_row.addStretch()
        table_layout.addLayout(batch_row)

        self.table = QTableWidget(0, 13)
        self.table.setHorizontalHeaderLabels([
            '时间', '航迹', '改正前(m)', '改正后(m)', '参考真值(m)',
            '改正前参考(m)',
            '改正前相对误差', '改正后相对误差', '抖动(m)', '距离(m)',
            '置信度', '改正', '检测时间',
        ])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked
                                   | QAbstractItemView.EditKeyPressed)
        self.table.verticalHeader().setVisible(False)
        self.table.setSortingEnabled(True)
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.ResizeToContents)
        header_view.setSectionResizeMode(4, QHeaderView.Stretch)
        # 12 列按内容自适应后的总宽度远超面板宽度，Qt 会把它当成
        # "必须占"的最小宽度，把整个统计页撑到屏幕外（125%/150% 下
        # 尤其明显）。这里给一个下限，宽度不够时表格自己出横向滚动条，
        # 页面宽度不再被撑开。
        self.table.setMinimumWidth(scale_px(260))
        self.table.itemChanged.connect(self._on_table_item_changed)
        table_layout.addWidget(self.table)
        root.addWidget(table_box, 1)

        self.status_label = QLabel('尚无统计数据')
        self.status_label.setProperty('role', 'caption')
        root.addWidget(self.status_label)

        self._render_empty()

    def _make_canvas(self) -> QWidget:
        """创建一个图表画布（matplotlib 不可用时退化成占位提示）"""
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(4, 4, 4, 4)

        if not _HAS_MPL:
            placeholder = QLabel('未安装 matplotlib，无法绘制图表')
            placeholder.setAlignment(Qt.AlignCenter)
            placeholder.setProperty('role', 'caption')
            layout.addWidget(placeholder)
            holder._figure = None
            holder._canvas = None
            return holder

        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure
            # 画布跟着界面缩放走：早先固定 4×2.6 英寸，界面放大到 150%
            # 之后图表仍然只有 400 px 宽，字号却是绝对磅值不变 ——
            # 结果就是"字挤在一起、互相遮挡"。这里按缩放比例同步放大画布。
            w = scale_px(self._CANVAS_W)
            h = scale_px(self._CANVAS_H)
            figure = Figure(figsize=(w / 100.0, h / 100.0),
                            dpi=self._CANVAS_DPI)
            canvas = FigureCanvasQTAgg(figure)
            # 画布的 minimumSizeHint 等于 Figure 的像素尺寸，布局会把它当成
            # "不可压缩"，窗口一窄就把整个右侧面板顶出去。宽度给一个更小的
            # 下限，让布局可以压缩（FigureCanvasQTAgg 在 resizeEvent 里会
            # 按新尺寸重新排版，压小之后图还是会自动适配）。
            canvas.setMinimumWidth(scale_px(300))
            # 高度必须锁死：图表的留白是按画布**像素高度**定的比例，
            # 画布一矮，横轴标题就会掉到画布外面被切掉（实测「绝对误差 (m)」
            # 被裁掉一半）。宽度可以变，高度不能变。
            canvas.setFixedHeight(scale_px(self._CANVAS_H))
            layout.addWidget(canvas)
            holder._figure = figure
            holder._canvas = canvas
        except Exception:
            placeholder = QLabel('matplotlib 后端初始化失败')
            placeholder.setAlignment(Qt.AlignCenter)
            layout.addWidget(placeholder)
            holder._figure = None
            holder._canvas = None
        return holder

    def _apply_chart_columns(self) -> None:
        """按当前宽度决定图表排成 1 列还是 2 列

        图表字号是**绝对磅值**，画布越窄字越挤。面板窄的时候硬塞两列，
        每一张图都会被压到"字压字"；宽的时候只排一列又白白浪费横向空间。
        这里按可用宽度切换：够宽排两列，不够宽就排一列（整幅铺开）。
        """
        widgets = getattr(self, '_chart_widgets', None)
        if not widgets:
            return
        width = self.charts_box.width()
        need_two = scale_px(340) * 2 + self.charts_layout.spacing()
        cols = 2 if width >= need_two else 1
        if cols == self._chart_cols:
            return
        self._chart_cols = cols

        grid, live = widgets[:4], widgets[4]
        for w in grid + [live]:
            self.charts_layout.removeWidget(w)
        for i, w in enumerate(grid):
            row, col = divmod(i, cols)
            self.charts_layout.addWidget(w, row, col)
        rows = (len(grid) + cols - 1) // cols
        self.charts_layout.addWidget(live, rows, 0, 1, cols)
        for r in range(rows + 1):
            self.charts_layout.setRowStretch(r, 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_chart_columns()

    @staticmethod
    def _pt(size: float) -> float:
        """
        图表字号（磅）按界面缩放比例放大

        matplotlib 的字号单位是**磅**，与画布像素是两套坐标；
        画布放大而字号不变，文字就会挤在一起互相遮挡。
        这里把磅值也按缩放比例放大，保证"图大字也大"。
        """
        try:
            return max(5.0, float(size) * float(get_ui_scale()))
        except Exception:
            return float(size)

    def _fit_track_groups(self, groups: Sequence[Dict], labels: Sequence[str],
                          canvas_w: int = 0):
        """按画布可用宽度决定「各航迹指标对比」能画几条航迹

        横轴标签是 45° 旋转的，标签的水平投影宽度约为
        ``(字宽 * cos45 + 字高 * sin45)``；相邻标签必须留出这个间距，
        否则 "#10" 会直接压在 "#9" 上（用户反馈的"图表遮挡"）。
        宁可少画几条，也不缩小字号。

        ``canvas_w`` 必须传**画布的实际宽度**：图表排成两列时画布只有
        设计宽度的一半，按设计宽度算就会算多、标签照样压在一起。
        """
        if not groups:
            return list(groups), list(labels)
        margins = self._PLOT_MARGINS_ROTATED
        if not canvas_w or canvas_w <= 0:
            canvas_w = scale_px(self._CANVAS_W)
        plot_w = canvas_w * (margins['right'] - margins['left'])
        # matplotlib 的字号单位是**磅**，画布是像素，1 磅 = dpi/72 像素
        font_px = self._pt(7) * (self._CANVAS_DPI / 72.0)
        max_chars = max(len(str(s)) for s in labels)
        label_w = max_chars * font_px * 0.62
        # 45° 旋转后标签占的水平宽度 = 文字宽 * cos45 + 字高 * sin45
        need = (label_w + font_px) * 0.707 * 1.1
        fit = int(plot_w // max(need, 1.0))
        limit = max(1, min(fit, self._MAX_TRACK_GROUPS))
        return list(groups[:limit]), list(labels[:limit])

    def _legend(self, ax, **kwargs):
        """统一图例样式

        - 字号跟随界面缩放
        - 带半透明底色，避免图例文字直接压在数据线上看不清
        """
        opts = {'loc': 'best', 'frameon': True, 'framealpha': 0.88,
                'fontsize': self._pt(8)}
        opts.update(kwargs)
        leg = ax.legend(**opts)
        try:
            if leg is not None and leg.get_frame() is not None:
                leg.get_frame().set_edgecolor(C_GRID)
                leg.get_frame().set_linewidth(0.8)
        except Exception:
            pass
        return leg

    # ------------------------------------------------------------------
    # 数据登记
    # ------------------------------------------------------------------
    def record_ship(self,
                    ship: Any,
                    session_id: str = '',
                    source_type: str = 'image',
                    source_path: str = '',
                    timestamp: str = '',
                    detected_at: str = '',
                    frame_index: int = 0,
                    track_uid: str = '',
                    reference_height: float = 0.0,
                    raw_reference_height: float = 0.0,
                    error_correction: bool = False) -> Optional[Dict[str, Any]]:
        """
        登记一次测量并写入数据库

        :param ship: 检测结果
        :param error_correction: 本次是否开启了误差改正
        :return: 写入的样本行（失败返回 None）
        """
        key = track_uid or f"t{int(getattr(ship, 'track_id', -1) or -1)}"
        jitter, raw_jitter = self.collector.observe(
            key,
            float(getattr(ship, 'height', 0.0) or 0.0),
            float(getattr(ship, 'raw_height', 0.0) or 0.0),
        )

        sample = build_sample(
            ship,
            session_id=session_id or self._session_id,
            detected_at=detected_at,
            source_type=source_type,
            source_path=source_path,
            timestamp=timestamp,
            frame_index=frame_index,
            track_uid=track_uid,
            reference_height=reference_height,
            raw_reference_height=raw_reference_height,
            error_correction=error_correction,
            jitter=jitter,
            raw_jitter=raw_jitter,
        )
        row = sample.to_row()

        if self.db_manager is not None:
            try:
                row_id = self.db_manager.insert_metric_sample(row)
                # 记下自增 id：后面补录参考真值时要靠它 UPDATE，
                # 再 INSERT 一条会变成重复记录
                if row_id:
                    row['id'] = row_id
            except Exception as exc:
                print(f"[精度统计] 写入指标样本失败: {exc}")

        self._samples.append(row)

        # 实时高度曲线：追加一点（改正前 / 改正后）
        self._live_points.append((
            len(self._live_points) + 1,
            float(getattr(ship, 'height', 0.0) or 0.0),
            float(getattr(ship, 'raw_height', 0.0) or 0.0),
        ))
        self._schedule_live_redraw()
        return row

    def set_session(self, session_id: str) -> None:
        """切换统计会话（切换视频时调用）"""
        self._session_id = session_id or ''
        self.collector.reset()

    def set_selected_track(self, track_uid: str) -> None:
        """按指定航迹统计（由「数据库查询」的「统计选中航迹」调用）

        统计范围切到「选中航迹」，只算这一条航迹的样本。
        """
        self._selected_track_uid = (track_uid or '').strip()
        try:
            idx = self.source_combo.findData('track')
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
        except Exception:
            pass
        self.status_label.setText(
            f'统计范围：选中航迹 {self._selected_track_uid}'
            if self._selected_track_uid else '尚未选中航迹')
        self.refresh()

    # ------------------------------------------------------------------
    # 载入与刷新
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        """从数据库重新加载样本并重绘"""
        if self.db_manager is None:
            self._render()
            return
        try:
            scope = self.source_combo.currentData()
            if scope == 'session' and self._session_id:
                rows = self.db_manager.query_metric_samples(session_id=self._session_id)
            elif scope == 'track' and self._selected_track_uid:
                rows = self.db_manager.query_metric_samples(
                    track_uid=self._selected_track_uid)
            else:
                rows = self.db_manager.query_metric_samples()
        except Exception as exc:
            print(f"[精度统计] 读取指标样本失败: {exc}")
            rows = list(self._samples)

        if rows:
            self._samples = list(rows)
        self._rebuild_live_points()
        self._render()

    def _rebuild_live_points(self) -> None:
        """用当前样本重建实时曲线的点（切换统计范围后要跟着变）"""
        self._live_points = [
            (i + 1,
             float(s.get('corrected_height') or 0.0),
             float(s.get('raw_height') or 0.0))
            for i, s in enumerate(self._filtered_samples())
        ]
        self._schedule_live_redraw()

    def clear_all(self) -> None:
        """清空统计（内存 + 数据库）"""
        scope = self.source_combo.currentData()
        if scope == 'track' and self._selected_track_uid:
            # 只清这条航迹的样本 —— 不能因为当前是"选中航迹"范围
            # 就把整库样本删掉。
            self._samples = [s for s in self._samples
                             if str(s.get('track_uid') or '')
                             != self._selected_track_uid]
        else:
            self._samples.clear()
        self._live_points.clear()
        self.collector.reset()
        if self.db_manager is not None:
            try:
                if scope == 'session' and self._session_id:
                    self.db_manager.clear_metrics(session_id=self._session_id)
                elif scope == 'track' and self._selected_track_uid:
                    self.db_manager.clear_metrics(
                        track_uid=self._selected_track_uid)
                else:
                    self.db_manager.clear_metrics()
            except Exception as exc:
                print(f"[精度统计] 清空指标失败: {exc}")
        self._render()

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------
    def _filtered_samples(self) -> List[Dict[str, Any]]:
        """按"统计范围 + 是否开启误差改正"过滤样本"""
        scope = self.source_combo.currentData()
        if scope == 'session' and self._session_id:
            rows = [s for s in self._samples
                    if s.get('session_id') == self._session_id]
        elif scope == 'track' and self._selected_track_uid:
            rows = [s for s in self._samples
                    if str(s.get('track_uid') or '') == self._selected_track_uid]
        else:
            rows = list(self._samples)

        mode = self.correction_combo.currentData() if hasattr(self, 'correction_combo') else 'all'
        if mode == 'corrected':
            rows = [s for s in rows if int(s.get('error_correction') or 0)]
        elif mode == 'raw':
            rows = [s for s in rows if not int(s.get('error_correction') or 0)]
        return rows

    def _render(self) -> None:
        samples = self._filtered_samples()
        summary = summarize(samples)

        self._update_kpis(summary, samples)
        self._update_table(samples)
        self._update_charts(samples, summary)

        if not samples:
            self.status_label.setText('尚无统计数据 —— 处理图片或视频后自动记录')
        else:
            text = f'共 {len(samples)} 个样本'
            if summary.with_reference_count:
                text += f'，其中 {summary.with_reference_count} 个已录入参考真值'
            else:
                text += '（未录入参考真值，仅统计精密度/抖动）'
            self.status_label.setText(text)

    def _update_kpis(self, summary: AccuracySummary, samples: Sequence[Dict]) -> None:
        cards = self.kpi_cards

        cards['samples'].set_value(
            f'{summary.sample_count}',
            f'改正样本 {summary.corrected_sample_count} 个'
            if summary.corrected_sample_count else '未开启误差改正')

        grade, role = summary.grade()
        grade_hint = ''
        if summary.with_reference_count:
            grade_hint = f'基于 {summary.with_reference_count} 个真值样本'
        else:
            grade_hint = '基于时序抖动'
        cards['grade'].set_value(grade, grade_hint, role)

        if summary.mean_rel_error is not None:
            cards['rel'].set_value(
                f'{summary.mean_rel_error * 100:+.2f}%',
                f'最大 {summary.max_rel_error * 100:+.2f}%' if summary.max_rel_error is not None else '',
                'success' if abs(summary.mean_rel_error) <= REL_ERROR_PASS else 'danger')
        else:
            cards['rel'].set_value('--', '需要参考真值', 'secondary')

        if summary.pass_rate is not None:
            role = 'success' if summary.pass_rate >= 90 else (
                'warning' if summary.pass_rate >= 70 else 'danger')
            cards['pass'].set_value(
                f'{summary.pass_rate:.1f}%',
                f'合格线 ±{REL_ERROR_PASS * 100:.0f}%', role)
        else:
            cards['pass'].set_value('--', '需要参考真值', 'secondary')

        if summary.rmse_abs_error is not None:
            cards['rmse'].set_value(
                f'{summary.rmse_abs_error:.3f} m',
                f'最大 {summary.max_abs_error:.3f} m' if summary.max_abs_error is not None else '')
        else:
            cards['rmse'].set_value('--', '需要参考真值', 'secondary')

        if summary.mean_jitter is not None:
            hint = ''
            if summary.mean_raw_jitter is not None:
                hint = f'改正前 {summary.mean_raw_jitter:.3f} m'
            cards['jitter'].set_value(f'{summary.mean_jitter:.3f} m', hint)
        else:
            cards['jitter'].set_value('--', '需要连续帧样本', 'secondary')

        improvement = summary.jitter_reduction
        if improvement is None:
            cards['improve'].set_value('--', '需要改正前后样本', 'secondary')
        else:
            role = 'success' if improvement > 0 else ('danger' if improvement < -5 else 'warning')
            cards['improve'].set_value(f'{improvement:+.1f}%', '抖动下降幅度', role)

        err_improvement = summary.error_reduction
        if err_improvement is None:
            cards['improve_err'].set_value('--', '需要参考真值', 'secondary')
        else:
            role = 'success' if err_improvement > 0 else (
                'danger' if err_improvement < 0 else 'warning')
            cards['improve_err'].set_value(f'{err_improvement:+.1f}%', '相对误差下降幅度', role)

    def _update_table(self, samples: Sequence[Dict]) -> None:
        self.table.blockSignals(True)
        sorting = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        try:
            self.table.setRowCount(len(samples))
            for row, s in enumerate(samples):
                rel = s.get('rel_error')
                rel_text = f'{rel * 100:+.2f}%' if rel is not None else '--'
                raw_rel = s.get('raw_rel_error')
                raw_rel_text = f'{raw_rel * 100:+.2f}%' if raw_rel is not None else '--'
                jitter = s.get('jitter')
                jitter_text = f'{jitter:+.3f}' if jitter is not None else '--'
                ref = float(s.get('reference_height') or 0.0)
                raw_ref = float(s.get('raw_reference_height') or 0.0)
                values = [
                    str(s.get('timestamp') or '--'),
                    str(s.get('track_uid') or s.get('track_id') or '--'),
                    f'{float(s.get("raw_height") or 0):.2f}',
                    f'{float(s.get("corrected_height") or 0):.2f}',
                    f'{ref:.3f}' if ref else '',
                    f'{raw_ref:.3f}' if raw_ref else '',
                    raw_rel_text,
                    rel_text,
                    jitter_text,
                    f'{float(s.get("distance") or 0):.0f}',
                    f'{float(s.get("confidence") or 0):.0%}',
                    '是' if int(s.get('error_correction') or 0) else '否',
                    str(s.get('detected_at') or '--'),
                ]
                # 数值列的排序键（按数字排，而不是按显示文本排）
                sort_keys = [
                    str(s.get('timestamp') or ''),
                    str(s.get('track_uid') or s.get('track_id') or ''),
                    float(s.get('raw_height') or 0),
                    float(s.get('corrected_height') or 0),
                    ref or None,
                    raw_ref or None,
                    raw_rel,
                    rel,
                    jitter,
                    float(s.get('distance') or 0),
                    float(s.get('confidence') or 0),
                    int(s.get('error_correction') or 0),
                    str(s.get('detected_at') or ''),
                ]
                for col, text in enumerate(values):
                    item = SortableTableItem(text, sort_keys[col])
                    # 把样本 id 挂在单元格里：表格可以被用户排序，
                    # 排序后"行号 → 样本"就对不上了，编辑参考真值时
                    # 必须按 id 找样本，不能按行号找。
                    item.setData(Qt.UserRole, s.get('id'))
                    if col == 4:
                        # 「参考真值」是唯一可编辑列
                        item.setFlags(item.flags() | Qt.ItemIsEditable)
                    else:
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    self.table.setItem(row, col, item)
        finally:
            self.table.setSortingEnabled(sorting)
            self.table.blockSignals(False)

    def _on_batch_reference(self) -> None:
        """把参考真值一次写给选中行所属的整条航迹"""
        try:
            ref = float(self.batch_ref_edit.text().strip() or 0)
        except ValueError:
            QMessageBox.warning(self, '精度统计', '参考真值请填一个数字（米）。')
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, '精度统计',
                                    '请先在表格里选中至少一行（选中哪条船的哪一帧都行）。')
            return

        # 找出选中行所属的航迹（航迹优先，没有航迹就按会话+来源归组）
        samples = self._filtered_samples()
        keys = set()
        for r in rows:
            s = self._sample_by_row(r, samples)
            if not s:
                continue
            keys.add((str(s.get('track_uid') or ''),
                      str(s.get('session_id') or ''),
                      str(s.get('source_path') or '')))

        targets = []
        for i, s in enumerate(samples):
            key = (str(s.get('track_uid') or ''),
                   str(s.get('session_id') or ''),
                   str(s.get('source_path') or ''))
            if key in keys:
                targets.append(i)

        if not targets:
            QMessageBox.information(self, '精度统计', '没有找到可更新的样本。')
            return

        for i in targets:
            self._apply_reference(samples[i], ref)
        self._render()
        self.status_label.setText(
            f'已为 {len(targets)} 个样本设置参考真值 {ref:.3f} m')

    def _apply_reference(self, sample: Dict[str, Any], ref: float,
                         raw_ref: Optional[float] = None) -> None:
        """
        给一个样本设置参考值并重算误差（同时回写数据库）

        改正前与改正后**各用各的参考值**：
        改正前的指标以"改正前 N 点平均值"为参考，改正后的指标以
        "改正后 N 点平均值"为参考。手工只填一个真值时，两边用同一个值。

        :param sample: 样本字典（会被就地修改）
        :param ref: 改正后口径的参考值（米）；0 表示清除
        :param raw_ref: 改正前口径的参考值（米）；None 表示与 ref 相同
        """
        if raw_ref is None:
            raw_ref = ref
        sample['reference_height'] = ref or None
        sample['raw_reference_height'] = raw_ref or None
        corrected = float(sample.get('corrected_height') or 0)
        raw = float(sample.get('raw_height') or 0)
        if ref and ref > 0:
            if corrected > 0:
                sample['abs_error'] = corrected - ref
                sample['rel_error'] = (corrected - ref) / ref
        else:
            sample['abs_error'] = None
            sample['rel_error'] = None
        if raw_ref and raw_ref > 0:
            if raw > 0:
                sample['raw_abs_error'] = raw - raw_ref
                sample['raw_rel_error'] = (raw - raw_ref) / raw_ref
        else:
            sample['raw_abs_error'] = None
            sample['raw_rel_error'] = None

        # 回写数据库：样本已存在 → UPDATE（再 INSERT 会产生重复记录）
        if self.db_manager is not None:
            try:
                row_id = sample.get('id')
                if row_id and hasattr(self.db_manager, 'update_metric_sample'):
                    self.db_manager.update_metric_sample(int(row_id), sample)
                else:
                    self.db_manager.insert_metric_sample(sample)
            except Exception as exc:
                print(f"[精度统计] 更新参考真值失败: {exc}")

    def _sample_by_row(self, row: int, samples: Sequence[Dict]) -> Dict:
        """按表格行号找到对应的样本

        表格可以被用户排序，行号 ≠ 样本在列表里的下标，
        所以优先用单元格里的样本 id 匹配；取不到 id 才退回按行号。
        """
        try:
            item = self.table.item(row, 0)
        except Exception:
            item = None
        sample_id = item.data(Qt.UserRole) if item is not None else None
        if sample_id is not None:
            for s in samples:
                if s.get('id') == sample_id:
                    return s
        if 0 <= row < len(samples):
            return samples[row]
        return {}

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        """用户修改「参考真值」列 → 重算该样本的误差"""
        if item.column() != 4:
            return
        row = item.row()
        try:
            ref = float(item.text().strip() or 0)
        except ValueError:
            ref = 0.0
        samples = self._filtered_samples()
        sample = self._sample_by_row(row, samples)
        if not sample:
            return
        self._apply_reference(sample, ref)
        self._render()

    # ------------------------------------------------------------------
    # 图表
    # ------------------------------------------------------------------
    def _render_empty(self) -> None:
        for key in ('canvas_height', 'canvas_error', 'canvas_hist',
                    'canvas_track', 'canvas_live'):
            holder = getattr(self, key, None)
            if holder is None or getattr(holder, '_figure', None) is None:
                continue
            fig = holder._figure
            fig.clear()
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, '暂无数据', ha='center', va='center',
                    color=C_TEXT2, fontsize=self._pt(11))
            ax.set_axis_off()
            holder._canvas.draw_idle()

    # ------------------------------------------------------------------
    # 参考值：按"前 N 次 / 全部"取平均
    # ------------------------------------------------------------------
    def _on_ref_mode_changed(self) -> None:
        """参考值口径变了 → 只有"前 N 次"才需要填次数"""
        needs_count = self.ref_mode_combo.currentData() == 'first'
        self.ref_count_spin.setEnabled(needs_count)

    def _on_run_statistics(self) -> None:
        """「统计」按钮：算参考值 → 写回样本 → 重画图表

        交付要求的口径：**改正前用改正前的 N 点平均值作参考值，
        改正后用改正后的 N 点平均值作参考值**，两套指标各算各的。
        """
        samples = self._filtered_samples()
        if not samples:
            QMessageBox.information(
                self, '精度统计',
                '当前筛选范围里还没有样本。\n先处理一张图片或一段视频再点统计。')
            return

        mode = self.ref_mode_combo.currentData()
        count = int(self.ref_count_spin.value())
        pool = samples if mode == 'all' else samples[:max(1, count)]

        # 改正后口径的参考值：改正后高度的 N 点平均值
        corrected_heights = [float(s.get('corrected_height') or 0.0) for s in pool]
        corrected_heights = [h for h in corrected_heights if h > 0]
        # 改正前口径的参考值：改正前高度的 N 点平均值
        raw_heights = [float(s.get('raw_height') or 0.0) for s in pool]
        raw_heights = [h for h in raw_heights if h > 0]

        if not corrected_heights and not raw_heights:
            QMessageBox.warning(
                self, '精度统计',
                '参与平均的样本里没有有效高度，无法算出参考值。')
            return

        reference = (sum(corrected_heights) / len(corrected_heights)
                     if corrected_heights else 0.0)
        raw_reference = (sum(raw_heights) / len(raw_heights)
                         if raw_heights else reference)

        self._apply_reference_value(samples, reference, raw_reference)

        scope = ('全部 %d 个样本' % len(pool) if mode == 'all'
                 else '前 %d 个样本' % len(pool))
        self.ref_value_label.setText(
            f'改正后参考值: {reference:.3f} m　|　'
            f'改正前参考值: {raw_reference:.3f} m（{scope}）')
        self._render()

    def _apply_reference_value(self, samples: Sequence[Dict[str, Any]],
                               reference: float,
                               raw_reference: Optional[float] = None) -> None:
        """把算出来的参考值写回样本（内存 + 数据库），并重算误差

        复用 :meth:`_apply_reference`，与手工填写「参考真值」列是同一条路径，
        这样两条来源的参考值在内存和数据库里保持一致。

        :param reference: 改正后口径的参考值
        :param raw_reference: 改正前口径的参考值；None 表示与 reference 相同
        """
        for sample in samples:
            try:
                self._apply_reference(sample, float(reference), raw_reference)
            except Exception as exc:
                print(f"[精度统计] 写回参考值失败: {exc}")

    # ------------------------------------------------------------------
    # 实时高度曲线
    # ------------------------------------------------------------------
    def _schedule_live_redraw(self) -> None:
        """登记一次测量后请求重绘实时曲线（节流，避免视频时卡界面）"""
        try:
            if not self._live_timer.isActive():
                self._live_timer.start()
        except Exception:
            pass

    def _draw_live_curve(self) -> None:
        """画实时高度曲线（改正前 / 改正后）"""
        holder = getattr(self, 'canvas_live', None)
        if holder is None or getattr(holder, '_figure', None) is None:
            return
        points = self._live_points
        if not points:
            self._plot(holder, '实时高度曲线', lambda ax: (
                ax.text(0.5, 0.5, '等待第一次测量…', ha='center', va='center',
                        color=C_TEXT2, fontsize=self._pt(10), transform=ax.transAxes),
                ax.set_axis_off(),
            ))
            return

        xs = [p[0] for p in points]
        corrected = [p[1] for p in points]
        raw = [p[2] for p in points]

        def _draw(ax):
            ax.plot(xs, raw, color=C_ORANGE, lw=1.2, ls='--',
                    label='改正前', alpha=0.85)
            ax.plot(xs, corrected, color=C_ACCENT, lw=1.8, label='改正后')
            # 最近一点标出来，看当前高度最直观
            ax.plot([xs[-1]], [corrected[-1]], marker='o', ms=5,
                    color=C_ACCENT)
            ax.annotate(f'{corrected[-1]:.2f} m', (xs[-1], corrected[-1]),
                        textcoords='offset points', xytext=(-6, 8),
                        ha='right', fontsize=self._pt(9), color=C_ACCENT)
            self._legend(ax)
            ax.set_ylabel('高度 (m)')
            ax.set_xlabel('测量序号')

        self._plot(holder, '实时高度曲线（每次测量即时更新）', _draw)

    def _update_charts(self, samples: Sequence[Dict], summary: AccuracySummary) -> None:
        if not _HAS_MPL:
            return
        if not samples:
            self._render_empty()
            return

        xs = list(range(len(samples)))
        corrected = [float(s.get('corrected_height') or 0) for s in samples]
        raw = [float(s.get('raw_height') or 0) for s in samples]
        rel = [s.get('rel_error') for s in samples]
        raw_rel = [s.get('raw_rel_error') for s in samples]
        jitter = [s.get('jitter') for s in samples]

        # ---- 图1：高度序列（改正前 vs 改正后）----
        self._plot(self.canvas_height, '高度序列（改正前 / 改正后）', lambda ax: (
            ax.plot(xs, raw, color=C_ORANGE, lw=1.4, ls='--',
                    label='改正前', alpha=0.9),
            ax.plot(xs, corrected, color=C_ACCENT, lw=1.8, label='改正后'),
            self._legend(ax),
            ax.set_ylabel('高度 (m)'),
        ))

        # ---- 图2：相对误差（改正前 vs 改正后）----
        has_rel = any(v is not None for v in rel)
        if has_rel:
            rx = [i for i, v in enumerate(rel) if v is not None]
            rrv = [rel[i] * 100 for i in rx]
            rrx = [i for i, v in enumerate(raw_rel) if v is not None]
            rraw = [raw_rel[i] * 100 for i in rrx]
            self._plot(self.canvas_error, '相对误差（对比参考真值）', lambda ax: (
                ax.plot(rx, rrv, color=C_ACCENT, lw=1.6, marker='o', ms=3,
                        label='改正后'),
                ax.plot(rrx, rraw, color=C_ORANGE, lw=1.2, ls='--',
                        marker='s', ms=2.5, label='改正前', alpha=0.85),
                ax.axhline(0, color=C_GRID, lw=1),
                ax.axhline(REL_ERROR_PASS * 100, color=C_RED, lw=1, ls=':',
                            label=f'合格线 ±{REL_ERROR_PASS * 100:.0f}%'),
                ax.axhline(-REL_ERROR_PASS * 100, color=C_RED, lw=1, ls=':'),
                self._legend(ax),
                ax.set_ylabel('相对误差 (%)'),
            ))
        else:
            self._plot(self.canvas_error, '相对误差（对比参考真值）', lambda ax: (
                ax.text(0.5, 0.5, '未录入参考真值\n无法计算相对误差',
                        ha='center', va='center', color=C_TEXT2, fontsize=self._pt(10),
                        transform=ax.transAxes),
                ax.set_axis_off(),
            ))

        # ---- 图3：误差分布直方图 ----
        abs_err = [abs(float(v)) for v in rel if v is not None]
        if abs_err:
            self._plot(self.canvas_hist, '绝对误差分布', lambda ax: (
                ax.hist(abs_err, bins=min(20, max(4, len(abs_err))),
                        color=C_PURPLE, alpha=0.85, edgecolor='white'),
                ax.set_xlabel('绝对误差 (m)'),
                ax.set_ylabel('样本数'),
            ))
        else:
            self._plot(self.canvas_hist, '绝对误差分布', lambda ax: (
                ax.text(0.5, 0.5, '未录入参考真值\n无法统计误差分布',
                        ha='center', va='center', color=C_TEXT2, fontsize=self._pt(10),
                        transform=ax.transAxes),
                ax.set_axis_off(),
            ))

        # ---- 图4：各航迹平均误差 / 抖动 ----
        # 两个指标单位不同（% 与 m），共用一根 y 轴会让小数值被压扁，
        # 而且长 y 标题 + 竖排航迹名互相遮挡 → 改成左右双轴。
        groups = group_by_track(samples)
        groups = [g for g in groups if g.get('sample_count', 0) >= 1]
        total_groups = len(groups)
        labels = []
        for g in groups:
            tid = g.get('track_id')
            # 注意：track_id == 0 是合法值，不能写成 `tid or -1`（0 是假值）
            if tid is not None and int(tid) >= 0:
                labels.append(f'#{int(tid)}')
            else:
                uid = str(g.get('track_uid') or '?')
                # track_uid 格式是 "<会话>:<航迹号>" 或 "mmsi:<MMSI>"，
                # 有区分度的是冒号后面那段，前面都是公共前缀。
                tail = uid.rsplit(':', 1)[-1].strip() or uid
                labels.append(tail if len(tail) <= 8 else '…' + tail[-7:])
        # 按可用宽度自动决定画几条：航迹名太长时不缩小字号，
        # 宁可少画几条，也不要让标签互相压着看不清。
        track_cw = 0
        try:
            track_cw = int(self.canvas_track._canvas.width())
        except Exception:
            track_cw = 0
        groups, labels = self._fit_track_groups(groups, labels, track_cw)
        chart_title = '各航迹指标对比'
        if total_groups > len(groups):
            chart_title += f'（样本最多的 {len(groups)} 条 / 共 {total_groups} 条）'
        if groups:
            means = [g.get('mean_rel_error') for g in groups]
            jitters = [g.get('mean_jitter') for g in groups]
            has_rel_group = any(v is not None for v in means)
            has_jitter_group = any(v is not None for v in jitters)

            def _draw(ax):
                idx = list(range(len(groups)))
                handles, labels_leg = [], []
                if has_rel_group:
                    vals = [(v * 100 if v is not None else 0) for v in means]
                    b1 = ax.bar([i - 0.2 for i in idx], vals, width=0.4,
                                color=C_ACCENT, label='平均相对误差 (%)')
                    handles.append(b1)
                    labels_leg.append('平均相对误差 (%)')
                    ax.axhline(0, color=C_GRID, lw=1)
                    ax.set_ylabel('平均相对误差 (%)')
                if has_jitter_group:
                    jv = [abs(v) if v is not None else 0 for v in jitters]
                    ax2 = ax.twinx()
                    b2 = ax2.bar([i + 0.2 for i in idx], jv, width=0.4,
                                 color=C_GREEN, label='平均抖动 (m)')
                    handles.append(b2)
                    labels_leg.append('平均抖动 (m)')
                    ax2.set_ylabel('抖动 (m)', color=C_GREEN)
                    ax2.tick_params(axis='y', labelsize=self._pt(8),
                                    colors=C_GREEN)
                    ax2.spines['top'].set_visible(False)
                    try:
                        ax2.margins(y=0.18)
                    except Exception:
                        pass
                ax.set_xticks(idx)
                ax.set_xticklabels(labels, rotation=45, ha='right',
                                   fontsize=self._pt(7))
                # 两个指标共用**一个**图例：副轴再放一个会顶到画布边缘被切掉，
                # 而且两个图例互相独立时读者要来回对照。
                self._legend(ax, handles=handles, labels=labels_leg)

            self._plot(self.canvas_track, chart_title, _draw,
                       margins=self._PLOT_MARGINS_ROTATED)
        else:
            self._plot(self.canvas_track, chart_title, lambda ax: (
                ax.text(0.5, 0.5, '暂无航迹分组', ha='center', va='center',
                        color=C_TEXT2, fontsize=self._pt(10), transform=ax.transAxes),
                ax.set_axis_off(),
            ))

    def _plot(self, holder, title: str, draw_fn, margins=None) -> None:
        """在画布上重绘一张图"""
        if holder is None or getattr(holder, '_figure', None) is None:
            return
        fig = holder._figure
        fig.clear()
        ax = fig.add_subplot(111)
        # 固定留白，不用 fig.tight_layout()。
        # tight_layout 会在渲染时逐个文本算紧包围盒；这一步与工作线程
        # （OpenCV / PyTorch / ONNX Runtime）并发时会让 matplotlib 的原生层
        # 直接 abort（退出码 0xC0000409，Python 层没有任何异常信息）。
        # 改成固定边距后图表内容不变，留白数值按本面板各图的实际标签调过。
        #
        # 必须在 draw_fn 之前设置：``ax.twinx()`` 是在 draw_fn 里创建的，
        # 它会**拷贝主轴当时的位置**；如果先画再调边距，副轴就会留在
        # 默认位置（0.125~0.9），它的标题和图例会跑到画布外面被切掉。
        fig.subplots_adjust(**(margins or self._PLOT_MARGINS))
        try:
            draw_fn(ax)
        except Exception as exc:
            print(f"[精度统计] 绘图失败（{title}）: {exc}")
            ax.clear()
            ax.text(0.5, 0.5, '绘图失败', ha='center', va='center',
                    color=C_RED, fontsize=self._pt(10), transform=ax.transAxes)
            ax.set_axis_off()
        ax.set_title(title, fontsize=self._pt(10), color=C_TEXT, pad=self._pt(6))
        if ax.axison:
            ax.grid(True, axis='y', alpha=0.55, ls='-')
            ax.set_axisbelow(True)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)
            # 刻度与轴标题的字号跟着界面缩放走，否则大图小字会挤在一起
            try:
                ax.tick_params(labelsize=self._pt(8))
                ax.xaxis.label.set_size(self._pt(9))
                ax.yaxis.label.set_size(self._pt(9))
            except Exception:
                pass
            # 关掉科学计数法偏移量：那行"0.025 / +40"会跑到画布右上角，
            # 画布小的时候直接被切掉，读者也看不懂它是干什么的。
            try:
                ax.ticklabel_format(style='plain', useOffset=False)
            except Exception:
                pass
            # 刻度太多时标签会叠在一起（相对误差那张图最明显）
            try:
                from matplotlib.ticker import MaxNLocator
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            except Exception:
                pass
            # 顶部留白：图例用 loc='best' 时会自动挑空处，
            # 不留余量就容易压在数据线上（用户反馈的"遮挡"）
            try:
                ax.margins(y=0.18)
            except Exception:
                pass
        # 固定留白，不用 fig.tight_layout()。
        # tight_layout 会在渲染时逐个文本算紧包围盒；这一步与工作线程
        # （OpenCV / PyTorch / ONNX Runtime）并发时会让 matplotlib 的原生层
        # 直接 abort（退出码 0xC0000409，Python 层没有任何异常信息）。
        # 改成固定边距后图表内容不变，留白数值按本面板各图的实际标签调过。
        # draw_idle 只是把重绘排进 Qt 事件队列，renderer 要等真正绘制时才建。
        # 这里先把 renderer 建起来：紧接着读画布缓冲的代码（导出快照、
        # 离屏自检）否则会撞上 'FigureCanvasQTAgg' object has no attribute
        # 'renderer'。
        try:
            holder._canvas.get_renderer()
        except Exception:
            pass
        holder._canvas.draw_idle()

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def export_csv(self) -> None:
        """把指标样本导出为 CSV"""
        samples = self._filtered_samples()
        if not samples:
            self.status_label.setText('没有可导出的样本')
            return
        try:
            from Core.utils.app_paths import get_export_dir
            default_dir = get_export_dir()
        except Exception:
            default_dir = ''
        default_path = os.path.join(default_dir, '精度指标.csv') if default_dir \
            else '精度指标.csv'
        path, _ = QFileDialog.getSaveFileName(
            self, '导出指标样本', default_path, 'CSV 文件 (*.csv)')
        if not path:
            return
        columns = [
            'timestamp', 'session_id', 'track_uid', 'track_id',
            'raw_height', 'corrected_height', 'reference_height',
            'raw_reference_height',
            'abs_error', 'rel_error', 'raw_abs_error', 'raw_rel_error',
            'jitter', 'raw_jitter', 'distance', 'confidence',
            'e1_edge', 'e2_attitude', 'e_total',
            'correction_ratio', 'meters_per_pixel', 'pixel_height',
            'error_correction', 'source_type', 'source_path', 'notes',
        ]
        try:
            with open(path, 'w', newline='', encoding='utf-8-sig') as fh:
                writer = csv.DictWriter(fh, fieldnames=columns,
                                        extrasaction='ignore')
                writer.writeheader()
                for s in samples:
                    writer.writerow(s)
        except Exception as exc:
            self.status_label.setText(f'导出失败: {exc}')
            return
        self.status_label.setText(f'已导出 {len(samples)} 条样本 → {os.path.basename(path)}')

    # ------------------------------------------------------------------
    def _on_source_changed(self) -> None:
        self.refresh()
