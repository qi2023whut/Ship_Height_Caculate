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
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from Core.measurement.metrics import (
    REL_ERROR_PASS, REL_ERROR_WITHIN, AccuracySummary, MetricsCollector,
    build_sample, preview_within_tolerance_share, summarize,
)
from .style import font_px, get_ui_scale, html_tokens, scale_px, set_role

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

_MPL_ERROR = ''


def _report_chart_error() -> str:
    """Keep the traceback available even in a windowed executable."""
    detail = traceback.format_exc()
    try:
        from Core.utils.app_paths import get_debug_log_path
        path = get_debug_log_path('charts.log')
        with open(path, 'a', encoding='utf-8') as stream:
            stream.write(detail + '\n')
        return path
    except Exception:
        return detail.strip().splitlines()[-1]


def _setup_matplotlib() -> bool:
    """配置 matplotlib（Qt 后端 + 中文字体），返回是否可用"""
    global _MPL_ERROR
    try:
        import matplotlib
        from matplotlib import rcParams
        # Use the embedded canvas directly. Switching pyplot's global backend
        # can fail when another library has already selected a backend.
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: F401
    except Exception:
        _MPL_ERROR = _report_chart_error()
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
        ``export_csv()``      导出指标样本
    """

    #: 图表固定留白（画布 4×2.6 英寸时的比例），见 ``_plot()`` 里的说明
    #: right 要留够：最后一个刻度标签是以刻度为中心画的，
    #: 宽度的一半会伸到坐标区外面，右边距不够就会顶出画布。
    _PLOT_MARGINS = {'left': 0.20, 'right': 0.94, 'top': 0.86, 'bottom': 0.19}
    #: 图表画布基准像素尺寸（会按界面缩放比例放大）
    _CANVAS_W = 400
    _CANVAS_H = 260
    #: 图表画布的 dpi（字号从"磅"换算成像素时要用）
    _CANVAS_DPI = 100

    def __init__(self, db_manager=None, parent=None):
        super().__init__(parent)
        self.db_manager = db_manager
        self.collector = MetricsCollector()
        self._samples: List[Dict[str, Any]] = []
        self._session_id = ''
        # 注：第二十五轮起**没有**「选中航迹」这个统计范围了 ——
        # 「选中航迹」功能已整条移除（数据库页的「统计选中航迹」按钮
        # 与「精度统计」里的对应选项一起去掉），这里不再保存航迹标识。

        #: 实时曲线的数据点
        #: ``[(序号, 改正后高度, 改正前高度, 改正后像素, 改正前像素), ...]``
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

        # 统计范围：**固定为「当前会话」**（第二十六轮）
        #
        # 以前这里有两个选项：「当前会话」/「全部记录」。
        # 「全部记录」会带来两个实际问题：
        #   1) 不同会话的样本混在一起算 RMSE/合格率，
        #      距离、相机姿态、天气都变了，混算出来的指标没有物理意义；
        #   2) 「清空」按钮会按当前范围去删数据库，
        #      选「全部记录」时**一次点击就把历史测量全删了**。
        # 因此只保留「当前会话」，并把下拉置为不可选（明确表达"没有别的选择"）。
        self.source_combo = QComboBox()
        self.source_combo.addItem('当前会话', 'session')
        self.source_combo.setEnabled(False)
        self.source_combo.setToolTip('统计范围：当前会话\n'
                                      '只统计本次打开的视频 / 图片序列的测量样本。\n'
                                      '（历史会话的样本不会被混入，也不会被「清空」误删。）')
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        header.addWidget(self.source_combo)

        # 注：第二十五轮起**去掉了**「全部样本 / 已改正 / 未改正」这个下拉。
        # 原来它按"本次是否开启了误差改正"过滤样本，但改正前与改正后的
        # 指标**本来就同时算**（改正前用改正前均值当参考、改正后用改正后
        # 均值当参考），再让用户去挑一遍反而挡住了对比。直接就是全部样本。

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
        #
        # 第二十五轮起改成用户给的写法：
        #   N个样本：高度参考（改正后 x m / 改正前 y m） | 像素参考（改正后 a px / 改正前 b px）
        # 一行看清「用了多少个样本 + 两套口径的高度参考 + 两套口径的像素参考」。
        self.ref_value_label = QLabel(self._ref_value_text(0))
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
            'rel': _KpiCard('平均绝对相对误差'),
            'pass': _KpiCard('合格率'),
            'rmse': _KpiCard('RMSE'),
            'jitter': _KpiCard('时序抖动'),
            'improve': _KpiCard('改正改善（抖动）'),
            'improve_err': _KpiCard('改正改善（误差）'),
        }
        for i, card in enumerate(self.kpi_cards.values()):
            kpi_row.addWidget(card, i // 4, i % 4)
        root.addLayout(kpi_row)

        # ── 高一致度占比（第二十八轮需求2）──────────────────────────
        #
        # "高度曲线中（已改正、未改正）相对误差在 1% 内的样本数
        #  占**总检测数**的百分比"。
        #
        # 不画图（用户明确说"可以不用画图，但需要体现出来"），
        # 用一行文字把两套口径的"个数 / 占比 / 分母"都说清楚。
        #
        # 分母是**总检测数**（样本总数），不是"有参考值的样本数" ——
        # 用户问的就是"这些测量里有多少测得准"。
        self.within_label = QLabel('1% 内占比：--')
        self.within_label.setProperty('role', 'accent')
        self.within_label.setWordWrap(True)
        root.addWidget(self.within_label)

        # ── 图表区 ──
        #
        # **四张图，两行**（第二十七轮要求）：
        #   第一行：实时高度曲线（改正前/改正后）| 像素数值曲线（改正前/改正后）
        #   第二行：相对误差曲线（高度）        | 绝对误差分布（高度）
        #
        # 第二十七轮把"像素的绝对误差 / 相对误差"两张图去掉了：
        # 像素数值本身会随检测框口径变化（框差一点、像素就差一截），
        # 拿像素误差画图看着吓人，但它**换算成高度后基本不变**，
        # 属于口径差异而不是精度差异，画出来只会误导判读。
        # 像素**数值曲线**保留（它是测量的直接产物，不是误差）。
        charts_box = QGroupBox('指标图表')
        charts_layout = QGridLayout(charts_box)
        charts_layout.setSpacing(8)

        #: 实时高度曲线（每次测量追加一点，立刻反映最新高度）
        self.canvas_live = self._make_canvas()
        #: 像素数值曲线（改正前像素 / 改正后像素）
        self.canvas_pixel = self._make_canvas()
        #: 相对误差曲线（高度，对比参考真值）
        self.canvas_error = self._make_canvas()
        #: 绝对误差分布（高度）
        self.canvas_hist = self._make_canvas()

        self.charts_layout = charts_layout
        self.charts_box = charts_box
        #: 顺序即排布顺序：两列两行
        self._chart_widgets = [self.canvas_live, self.canvas_pixel,
                               self.canvas_error, self.canvas_hist]
        self._chart_cols = 0
        self._apply_chart_columns()
        root.addWidget(charts_box, 1)

        # ── 样本表 ──
        #
        # 第二十二轮：指标样本表（含「参考真值」逐格填写、「应用到选中航迹」
        # 批量填写）整块移除。参考值改由上面的「参考值」行统一给出 ——
        # 一条船几十上百帧，逐格填真值既折磨人，也会和自动参考值口径打架。
        # 样本数据本身仍然入库，导出 CSV 与图表照常可用。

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
            placeholder = QLabel('图表组件加载失败\n' + _MPL_ERROR)
            placeholder.setWordWrap(True)
            placeholder.setTextInteractionFlags(Qt.TextSelectableByMouse)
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
            detail = _report_chart_error()
            placeholder = QLabel('图表画布初始化失败\n' + detail)
            placeholder.setWordWrap(True)
            placeholder.setTextInteractionFlags(Qt.TextSelectableByMouse)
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

        六张图按"两列三行"排：第 1、2 行分别是实时曲线与相对误差，
        第 3 行是绝对误差分布（第二十二轮要求的布局）。

        第二十七轮起只剩**四张图**：像素的绝对误差图与相对误差图已移除
        （像素口径本身会漂，换算成高度才稳定），排布变成**两列两行**。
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

        for w in widgets:
            self.charts_layout.removeWidget(w)
        for i, w in enumerate(widgets):
            row, col = divmod(i, cols)
            self.charts_layout.addWidget(w, row, col)
        rows = (len(widgets) + cols - 1) // cols
        for r in range(rows):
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

        # 实时曲线：追加一点（改正前 / 改正后，高度 + 像素两套口径）
        corrected_px, raw_px = self._ship_pixel_pair(ship)
        self._live_points.append((
            len(self._live_points) + 1,
            float(getattr(ship, 'height', 0.0) or 0.0),
            float(getattr(ship, 'raw_height', 0.0) or 0.0),
            corrected_px,
            raw_px,
        ))
        self._schedule_live_redraw()
        return row

    @staticmethod
    def _ship_pixel_pair(ship: Any) -> Tuple[float, float]:
        """取一次测量的像素口径数值 ``(改正后像素, 改正前像素)``

        改正前 = 检测框所占像素高度；
        改正后 = 精化后上下边缘之差 + 姿态改正折算回像素的部分
        （姿态改正量是米制的，除以"米/像素"就折回像素）。
        """
        err = getattr(ship, 'error_analysis', None) or {}
        try:
            e2_px = float(err.get('e2_attitude_px') or 0.0)
        except (TypeError, ValueError):
            e2_px = 0.0
        try:
            raw_px = float(getattr(ship, 'raw_pixel_height', 0.0) or 0.0)
        except (TypeError, ValueError):
            raw_px = 0.0
        try:
            final_px = float(getattr(ship, 'pixel_height', 0.0) or 0.0)
        except (TypeError, ValueError):
            final_px = 0.0
        return final_px + e2_px, raw_px

    def set_session(self, session_id: str) -> None:
        """切换统计会话（切换视频时调用）"""
        session_id = session_id or ''
        if session_id != self._session_id:
            self._samples.clear()
            self._live_points.clear()
        self._session_id = session_id
        self.collector.reset()
        self._render()
        self._draw_live_curve()

    # 注：第二十五轮起删除了 `set_selected_track()` ——
    # 「选中航迹」统计范围已整条移除，数据库页的「统计选中航迹」按钮
    # 也一并去掉，这里留着只会是一个永远没人调用的死入口。

    # ------------------------------------------------------------------
    # 载入与刷新
    # ------------------------------------------------------------------
    def refresh(self) -> None:
        """从数据库重新加载样本并重绘"""
        if self.db_manager is None or not self._session_id:
            self._render()
            return
        try:
            # 统计范围固定为「当前会话」（第二十六轮）
            rows = self.db_manager.query_metric_samples(session_id=self._session_id)
        except Exception as exc:
            print(f"[精度统计] 读取指标样本失败: {exc}")
            rows = list(self._samples)

        if rows:
            # 保留"已登记但还没落库"的样本（写库失败时的兜底）。
            #
            # 第二十八轮需求1：以前这里是 ``self._samples = list(rows)`` ——
            # 写库失败的样本会被这一行**直接抹掉**，于是"最新一次测量"
            # 在曲线上凭空消失（用户看到的"最新点数值不更新"）。
            db_ids = {int(r['id']) for r in rows if r.get('id')}
            pending = [s for s in self._samples
                       if not (s.get('id') and int(s['id']) in db_ids)]
            self._samples = list(rows) + pending
        self._rebuild_live_points()
        self._render()

    @staticmethod
    def _sample_order_key(sample: Dict[str, Any]) -> Tuple[str, int]:
        """样本的"测量先后"排序键

        第二十八轮需求1：**不能**按 ``timestamp`` 排序 ——
        ``timestamp`` 是画面上的 OSD 时间，同一段视频被反复检测时
        它会乱序，于是"最新一点"其实不是最新那次测量。

        这里用 ``detected_at``（本次检测发生的时刻）+ ``id``（写入次序）
        排序：前者保证时间先后，后者保证同一时刻内的稳定次序。
        """
        detected_at = str(sample.get('detected_at') or '')
        try:
            row_id = int(sample.get('id') or 0)
        except (TypeError, ValueError):
            row_id = 0
        return (detected_at, row_id)

    def _rebuild_live_points(self) -> None:
        """用当前样本重建实时曲线的点（切换统计范围后要跟着变）

        排序按"测量先后"（:meth:`_sample_order_key`），
        **最后一点就是最新一次测量** —— 曲线上标注的"最新高度"
        必须真的是最新那次的值（第二十八轮需求1）。
        """
        samples = sorted(self._filtered_samples(), key=self._sample_order_key)
        self._live_points = [
            (i + 1,
             float(s.get('corrected_height') or 0.0),
             float(s.get('raw_height') or 0.0),
             float(s.get('pixel_height') or 0.0),
             float(s.get('raw_pixel_height') or 0.0))
            for i, s in enumerate(samples)
        ]
        self._schedule_live_redraw()

    def clear_all(self) -> None:
        """清空统计（内存 + 数据库）

        第二十六轮：范围固定为「当前会话」，
        因此「清空」**只删当前会话**的样本，不会误删历史测量。
        """
        if self.db_manager is not None and self._session_id:
            try:
                self.db_manager.clear_metrics(session_id=self._session_id)
            except Exception as exc:
                print(f"[精度统计] 清空指标失败: {exc}")
                self.status_label.setText(f'清空失败，原统计已保留：{exc}')
                return
        self._samples.clear()
        self._live_points.clear()
        self.collector.reset()
        self._render()
        self._draw_live_curve()

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------
    def _filtered_samples(self) -> List[Dict[str, Any]]:
        """按"统计范围"过滤样本

        第二十六轮起统计范围**固定为「当前会话」**：
        「全部记录」这个选项已删除 —— 不同会话的距离、姿态、天气都不同，
        混在一起算 RMSE / 合格率没有物理意义，
        「清空」时还可能把历史测量整片删掉。

        没有会话标识时（如刚启动、还没打开任何数据源），
        退化为"不过滤"，避免面板空着没有任何提示。
        """
        if self._session_id:
            return [s for s in self._samples
                    if s.get('session_id') == self._session_id]
        return list(self._samples)

    def _render(self) -> None:
        samples = self._filtered_samples()
        summary = summarize(samples)

        self._update_kpis(summary, samples)
        self._update_within_label(samples, summary)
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

    def _update_within_label(self, samples: Sequence[Dict[str, Any]],
                             summary: AccuracySummary) -> None:
        """更新"1% 内占比"提示行（第二十八轮需求2）

        口径：

        * 分子 = |相对误差| ≤ 1% 的样本数（改正前 / 改正后各一套）；
        * 分母 = **总检测数**（样本总数）。

        样本已经带参考值（点过「统计」）时用**存下来的**参考值算；
        还没有参考值时，用"前 N 次测量的平均值"当**临时参考值**做只读预览，
        这样用户在点「统计」之前也能看到这一项（预览不写数据库）。
        """
        label = getattr(self, 'within_label', None)
        if label is None:
            return
        if not samples:
            label.setText('1% 内占比：--（尚无样本）')
            return

        total = len(samples)
        if summary.within_rate is not None or summary.raw_within_rate is not None:
            share = {
                'total': total,
                'corrected_count': summary.within_count,
                'corrected_rate': summary.within_rate,
                'raw_count': summary.raw_within_count,
                'raw_rate': summary.raw_within_rate,
                'temporary': False,
            }
        else:
            count = (int(self.ref_count_spin.value())
                     if self.ref_mode_combo.currentData() == 'first' else total)
            share = preview_within_tolerance_share(samples, count=count)
            share['total'] = total

        def _part(count: int, rate: Optional[float]) -> str:
            if rate is None:
                return '--'
            return f'{count}/{total} = {rate:.1f}%'

        corrected = _part(int(share.get('corrected_count') or 0),
                          share.get('corrected_rate'))
        raw = _part(int(share.get('raw_count') or 0), share.get('raw_rate'))
        suffix = '（临时参考值：前若干次平均）' if share.get('temporary') else ''
        label.setText(
            f'1% 内占比（|相对误差| ≤ {REL_ERROR_WITHIN * 100:.0f}%）：'
            f'改正后 {corrected} ｜ 改正前 {raw}'
            f'（分母：总检测数 {total}）{suffix}')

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
                f'{summary.mean_rel_error * 100:.2f}%',
                f'最大 {summary.max_rel_error * 100:.2f}%' if summary.max_rel_error is not None else '',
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

    def _apply_reference(self, sample: Dict[str, Any], ref: float,
                         raw_ref: Optional[float] = None,
                         pixel_ref: Optional[float] = None,
                         raw_pixel_ref: Optional[float] = None) -> None:
        """
        给一个样本设置参考值并重算误差（同时回写数据库）

        改正前与改正后**各用各的参考值**：
        改正前的指标以"改正前 N 点平均值"为参考，改正后的指标以
        "改正后 N 点平均值"为参考。

        高度与像素是两套口径，各有各的参考值：
        ``ref`` / ``raw_ref`` 是米制参考值，
        ``pixel_ref`` / ``raw_pixel_ref`` 是像素参考值。

        :param sample: 样本字典（会被就地修改）
        :param ref: 改正后口径的参考值（米）；0 表示清除
        :param raw_ref: 改正前口径的参考值（米）；None 表示与 ref 相同
        :param pixel_ref: 改正后口径的参考像素值；None 表示不设
        :param raw_pixel_ref: 改正前口径的参考像素值；None 表示与 pixel_ref 相同
        """
        if raw_ref is None:
            raw_ref = ref
        if raw_pixel_ref is None:
            raw_pixel_ref = pixel_ref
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

        # ---- 像素口径的误差 ----
        sample['pixel_reference_height'] = (pixel_ref or None)
        sample['raw_pixel_reference_height'] = (raw_pixel_ref or None)
        corrected_px = float(sample.get('pixel_height') or 0)
        raw_px = float(sample.get('raw_pixel_height') or 0)
        if pixel_ref and pixel_ref > 0 and corrected_px > 0:
            sample['pixel_abs_error'] = corrected_px - pixel_ref
            sample['pixel_rel_error'] = (corrected_px - pixel_ref) / pixel_ref
        else:
            sample['pixel_abs_error'] = None
            sample['pixel_rel_error'] = None
        if raw_pixel_ref and raw_pixel_ref > 0 and raw_px > 0:
            sample['raw_pixel_abs_error'] = raw_px - raw_pixel_ref
            sample['raw_pixel_rel_error'] = ((raw_px - raw_pixel_ref)
                                              / raw_pixel_ref)
        else:
            sample['raw_pixel_abs_error'] = None
            sample['raw_pixel_rel_error'] = None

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

    # ------------------------------------------------------------------
    # 图表
    # ------------------------------------------------------------------
    def _render_empty(self) -> None:
        for key in ('canvas_live', 'canvas_pixel', 'canvas_error',
                    'canvas_hist'):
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
        """参考值口径变了 → 只有"前 N 次"才需要填次数

        第二十八轮需求6：选「全部测量取平均」时，后面的"10 次"必须
        **变虚化且不能改动**（它在这个口径下根本不参与计算）。

        ``setEnabled(False)`` 会让 Qt 把控件画成灰色并且不接受输入，
        这里再叠一层样式（降低不透明度），让"虚化"在任何主题下都看得出来；
        切回「前 N 次测量取平均」时恢复原样。
        """
        needs_count = self.ref_mode_combo.currentData() == 'first'
        self.ref_count_spin.setEnabled(needs_count)
        if needs_count:
            self.ref_count_spin.setStyleSheet('')
            self.ref_count_spin.setToolTip('取最早的几次测量参与平均')
        else:
            # 虚化样式走设计令牌（UI/style.py 的 text3），不硬编码颜色
            muted = html_tokens()['text3']
            self.ref_count_spin.setStyleSheet(
                f'QDoubleSpinBox {{ color: {muted}; }}')
            self.ref_count_spin.setToolTip(
                '当前口径是「全部测量取平均」，次数不参与计算，此处不可修改。')

    def _on_run_statistics(self) -> None:
        """「统计」按钮：算参考值 → 写回样本 → 重画图表

        交付要求的口径：**改正前用改正前的 N 点平均值作参考值，
        改正后用改正后的 N 点平均值作参考值**，两套指标各算各的。

        高度与像素各算一套参考值（第二十二轮）：高度是"像素数 × d/f"，
        像素才是误差的源头，两套参考值都要给出来。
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

        # ---- 像素口径的参考值 ----
        corrected_pixels = [float(s.get('pixel_height') or 0.0) for s in pool]
        corrected_pixels = [p for p in corrected_pixels if p > 0]
        raw_pixels = [float(s.get('raw_pixel_height') or 0.0) for s in pool]
        raw_pixels = [p for p in raw_pixels if p > 0]
        pixel_reference = (sum(corrected_pixels) / len(corrected_pixels)
                           if corrected_pixels else 0.0)
        raw_pixel_reference = (sum(raw_pixels) / len(raw_pixels)
                               if raw_pixels else pixel_reference)

        self._apply_reference_value(samples, reference, raw_reference,
                                    pixel_reference, raw_pixel_reference)

        # 提示行只报「用了多少个样本 + 两套口径的参考值」，
        # 取值口径（前 N 次 / 全部）在这个下拉框里已经写明了，不用再重复一遍。
        self.ref_value_label.setText(
            self._ref_value_text(len(pool), reference, raw_reference,
                                 pixel_reference, raw_pixel_reference))
        self._render()

    @staticmethod
    def _ref_value_text(count: int,
                        reference: Optional[float] = None,
                        raw_reference: Optional[float] = None,
                        pixel_reference: Optional[float] = None,
                        raw_pixel_reference: Optional[float] = None
                        ) -> str:
        """参考值提示行文案

        第二十八轮按用户给的格式定稿：

            --个样本｜高度参考：改正后-- m / 改正前-- m，像素参考：改正后-- px / 改正前-- px

        有值时把 ``--`` 换成实际数字即可。没统计过的时候用 ``--`` 占位。
        """
        if reference is None:
            return ('--个样本｜高度参考：改正后-- m / 改正前-- m，'
                    '像素参考：改正后-- px / 改正前-- px')
        return (f'{count}个样本｜高度参考：改正后 {reference:.3f} m / '
                f'改正前 {raw_reference:.3f} m，'
                f'像素参考：改正后 {pixel_reference:.2f} px / '
                f'改正前 {raw_pixel_reference:.2f} px')

    def _apply_reference_value(self, samples: Sequence[Dict[str, Any]],
                               reference: float,
                               raw_reference: Optional[float] = None,
                               pixel_reference: float = 0.0,
                               raw_pixel_reference: float = 0.0) -> None:
        """把算出来的参考值写回样本（内存 + 数据库），并重算误差

        复用 :meth:`_apply_reference`，高度与像素两套参考值一起写回，
        这样两条口径的误差在内存和数据库里保持一致。

        :param reference: 改正后口径的参考值（米）
        :param raw_reference: 改正前口径的参考值（米）；None 表示与 reference 相同
        :param pixel_reference: 改正后口径的参考像素值
        :param raw_pixel_reference: 改正前口径的参考像素值
        """
        for sample in samples:
            try:
                self._apply_reference(sample, float(reference), raw_reference,
                                      float(pixel_reference or 0.0),
                                      float(raw_pixel_reference or 0.0))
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
            self._draw_live_pixel_curve()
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
        self._draw_live_pixel_curve()

    def _draw_live_pixel_curve(self) -> None:
        """画像素数值曲线（改正前像素 / 改正后像素）

        与实时高度曲线配套：高度是"像素数 × d/f"换算出来的，
        像素本身才是误差的源头，两条线放在一起才看得出
        "高度在动"到底是像素在动还是距离在动。
        """
        holder = getattr(self, 'canvas_pixel', None)
        if holder is None or getattr(holder, '_figure', None) is None:
            return
        points = self._live_points
        usable = [p for p in points if len(p) >= 5 and (p[3] or p[4])]
        if not usable:
            self._plot(holder, '像素数值曲线', lambda ax: (
                ax.text(0.5, 0.5, '等待第一次测量…', ha='center', va='center',
                        color=C_TEXT2, fontsize=self._pt(10), transform=ax.transAxes),
                ax.set_axis_off(),
            ))
            return

        xs = [p[0] for p in usable]
        corrected = [p[3] for p in usable]
        raw = [p[4] for p in usable]

        def _draw(ax):
            ax.plot(xs, raw, color=C_ORANGE, lw=1.2, ls='--',
                    label='改正前（检测框）', alpha=0.85)
            ax.plot(xs, corrected, color=C_ACCENT, lw=1.8,
                    label='改正后（精化后）')
            ax.plot([xs[-1]], [corrected[-1]], marker='o', ms=5,
                    color=C_ACCENT)
            ax.annotate(f'{corrected[-1]:.1f} px', (xs[-1], corrected[-1]),
                        textcoords='offset points', xytext=(-6, 8),
                        ha='right', fontsize=self._pt(9), color=C_ACCENT)
            self._legend(ax)
            ax.set_ylabel('像素高度 (px)')
            ax.set_xlabel('测量序号')

        self._plot(holder, '像素数值曲线（改正前 / 改正后）', _draw)

    def _update_charts(self, samples: Sequence[Dict], summary: AccuracySummary) -> None:
        """画执行统计后的两张小图（第二行）

        · 相对误差曲线（高度）
        · 绝对误差分布（高度）

        第二十七轮：像素的绝对误差 / 相对误差两张图**已移除** ——
        像素数值本身会随检测框口径漂移，换算成高度后基本不变，
        画像素误差会让人误判精度。像素**数值曲线**（第一行右）保留。
        """
        if not _HAS_MPL:
            return
        if not samples:
            self._render_empty()
            return

        rel = [s.get('rel_error') for s in samples]
        raw_rel = [s.get('raw_rel_error') for s in samples]

        # ---- 第二行左：相对误差（高度）----
        has_rel = any(v is not None for v in rel)
        if has_rel:
            rx = [i for i, v in enumerate(rel) if v is not None]
            rrv = [rel[i] * 100 for i in rx]
            rrx = [i for i, v in enumerate(raw_rel) if v is not None]
            rraw = [raw_rel[i] * 100 for i in rrx]
            self._plot(self.canvas_error, '相对误差（高度，对比参考真值）', lambda ax: (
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
            self._plot(self.canvas_error, '相对误差（高度，对比参考真值）', lambda ax: (
                ax.text(0.5, 0.5, '未录入参考真值\n无法计算相对误差',
                        ha='center', va='center', color=C_TEXT2, fontsize=self._pt(10),
                        transform=ax.transAxes),
                ax.set_axis_off(),
            ))

        # ---- 第二行右：绝对误差分布（高度）----
        abs_err = [abs(float(s['abs_error'])) for s in samples
                   if s.get('abs_error') is not None]
        if abs_err:
            self._plot(self.canvas_hist, '绝对误差分布（高度）', lambda ax: (
                ax.hist(abs_err, bins=min(20, max(4, len(abs_err))),
                        color=C_PURPLE, alpha=0.85, edgecolor='white'),
                ax.set_xlabel('绝对误差 (m)'),
                ax.set_ylabel('样本数'),
            ))
        else:
            self._plot(self.canvas_hist, '绝对误差分布（高度）', lambda ax: (
                ax.text(0.5, 0.5, '未录入参考真值\n无法统计误差分布',
                        ha='center', va='center', color=C_TEXT2, fontsize=self._pt(10),
                        transform=ax.transAxes),
                ax.set_axis_off(),
            ))

        # ---- 像素误差图已移除 ----
        #
        # 第二十七轮：不再画像素的绝对误差与相对误差。
        # 原因：像素数值受检测框口径影响很大（框边差 1 px，像素高度就差 1 px），
        # 但换算成高度后基本不变 —— 画出来的是**口径差**，不是精度差，
        # 只会让人误判。像素的原始数值与误差列仍然入库、仍然导出 CSV，
        # 只是**不再画成图**。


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
            'raw_pixel_height', 'pixel_reference_height',
            'raw_pixel_reference_height',
            'pixel_abs_error', 'pixel_rel_error',
            'raw_pixel_abs_error', 'raw_pixel_rel_error',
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
