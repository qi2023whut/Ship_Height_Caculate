# UI/panels.py
"""
界面面板组件

- EnhancedDisplayPanel：增强功能状态
- ErrorCorrectionPanel：误差改正详情
- MeasurementHistoryPanel：测量历史（同时写 CSV）
"""
import os
from typing import Dict, List

from PyQt5.QtCore import QDateTime, Qt
from PyQt5.QtWidgets import (
    QFrame, QLabel, QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
)

from Core.utils.app_paths import get_logs_dir  # type: ignore

from .style import font_px, html_tokens, scale_px


def _num(value, default: float = 0.0) -> float:
    """把可能是 None / 非数值的字段安全地转成 float

    OCR 只认出部分参数时，params 里会出现值为 None 的键，
    直接套 ``:.2f`` 格式会抛 TypeError，导致整条测量记录写不进 CSV。
    """
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class EnhancedDisplayPanel(QWidget):
    """增强显示面板 - 用于显示详细信息"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(12, 12, 12, 12)

        # 面板背景由全局样式表统一提供（卡片式白底圆角）
        self.setObjectName("cardPanel")

        # 标题
        title = QLabel("增强功能状态")
        title.setProperty("role", "secondary")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName("separatorLine")
        layout.addWidget(line)

        # 功能状态列表
        self.features_info = QLabel("未启用任何增强功能")
        self.features_info.setProperty("role", "caption")
        self.features_info.setWordWrap(True)
        layout.addWidget(self.features_info)

        layout.addStretch()


class ErrorCorrectionPanel(QWidget):
    """误差修正面板 - 显示详细的误差修正信息"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(10, 10, 10, 10)

        # 标题
        title = QLabel("误差改正详情")
        title.setProperty("role", "secondary")
        title.setAlignment(Qt.AlignCenter)
        # 固定高度必须跟着缩放走：写死 24 时，界面缩到 150% 字号变大，
        # 标题行还是 24px，文字上下就被裁掉一截。
        title.setFixedHeight(scale_px(24))
        layout.addWidget(title)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName("separatorLine")
        layout.addWidget(line)

        # 姿态改正状态提示（等待远景参考帧 / 改正进行中）
        self.attitude_status = QLabel("")
        self.attitude_status.setWordWrap(True)
        self.attitude_status.setProperty("role", "caption")
        self.attitude_status.setVisible(False)
        layout.addWidget(self.attitude_status)

        # 误差详情显示
        self.error_text = QTextEdit()
        self.error_text.setReadOnly(True)
        self.error_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.error_text)

    def _update_attitude_status(self, error_details: Dict, T) -> str:
        """
        更新姿态改正状态标签

        :return: 状态 HTML 片段（无状态时为空串）
        """
        ref = (error_details or {}).get('attitude_reference') or {}
        status = str(ref.get('status') or '')
        message = str(ref.get('message') or '')
        if status in ('ready', 'ready_near'):
            role, prefix = 'success', '✓'
        elif status == 'no_reference':
            # 没有参考图片 → 明确告诉用户"不做姿态改正"
            role, prefix = 'warning', '⊘'
        elif status in ('waiting_far', 'no_candidate'):
            role, prefix = 'warning', '⏳'
        else:
            self.attitude_status.setVisible(False)
            self.attitude_status.setText("")
            return ''
        color = T.get(role, T['text2'])
        fs = font_px('font_small')
        self.attitude_status.setText(f'{prefix} {message}')
        self.attitude_status.setStyleSheet(
            f"color: {color}; padding: 4px 6px; font-size: {fs}px;")
        self.attitude_status.setVisible(True)
        return (f"<div style='color: {color}; font-size: {fs}px; "
                f"padding: 2px 4px 6px 4px;'>{prefix} {message}</div>")

    def update_error_details(self, error_details: Dict, ships_info: List):
        """更新误差修正详情"""
        html = ""

        # 富文本用内联样式，QSS 管不到 —— 必须自己取同一套令牌，
        # 否则深色主题下这里还是一块白卡片。
        T = html_tokens()

        # 富文本里的字号同样要跟界面缩放走：写死的 pt 不随缩放变化，
        # 缩到 150% 时整块面板的字明显"比周围小一号"，看着就出格。
        fs_head = font_px('font_subhead')
        fs_body = font_px('font_body')
        fs_caption = font_px('font_caption')
        fs_small = font_px('font_small')

        if not error_details and not ships_info:
            self.attitude_status.setVisible(False)
            self.attitude_status.setText("")
            self.error_text.setHtml(f"""
                <div style='text-align: center; padding: 20px; color: {T['text3']};'>
                    <p style='font-size: {fs_head}px; color: {T['text2']};'>暂无误差改正数据</p>
                    <p style='font-size: {fs_caption}px;'>请导入图片或视频进行检测</p>
                </div>
            """)
            return

        # 姿态改正状态（等待远景 / 进行中）
        html += self._update_attitude_status(error_details, T)

        # 显示每个船舶的误差信息
        if ships_info:
            for i, ship in enumerate(ships_info):
                # 计算原始高度和改正后高度
                if ship.error_analysis:
                    # 用**未取整**的值参与运算：
                    # ShipDetectionResult.height 被四舍五入到 2 位小数，
                    # 直接用它算总改正量会让"各分项之和"与"总改正"差出几毫米。
                    raw_height = ship.error_analysis.get('raw_height', ship.raw_height)
                    corrected_height = ship.error_analysis.get('corrected_height', ship.height)
                else:
                    raw_height = ship.raw_height if hasattr(ship, 'raw_height') and ship.raw_height > 0 else ship.height
                    corrected_height = ship.height

                # ── 基线取**检测框**高度 ──
                #
                # 检测链路现在把"改正前"定义为**检测框直接测得**的高度，
                # raw_height 本身就是基线，不再需要"精化后高度 − 边缘精化量"
                # 去反推（反推法在射线模型下并不严格等价，会与总改正量对不上）。
                if ship.error_analysis:
                    _mpp = float(ship.error_analysis.get('meters_per_pixel', 0.0) or 0.0)
                    # 边缘精化带来的**真实米制变化**（精化后高度 − 检测框高度）
                    edge_equiv_m = float(
                        ship.error_analysis.get('e1_edge_equivalent_m', 0.0) or 0.0)
                else:
                    _mpp = 0.0
                    edge_equiv_m = 0.0
                bbox_height_val = max(raw_height, 0.0)

                html += f"""
                <div style='background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 3px; padding: 8px; margin-bottom: 8px;'>
                    <div style='background: {T['accent']}; color: #FFFFFF; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                        <span style='font-weight: bold; font-size: {fs_body}px;'>船舶{i + 1}</span>
                        <span style='float: right; font-size: {fs_caption}px;'>检测框基线: <span style='color: {T['warning']};'>{bbox_height_val:.4f} m</span> | 改正后: <span style='color: #FFFFFF; font-weight: bold;'>{corrected_height:.4f} m</span></span>
                    </div>
                """

                # 误差信息
                if ship.error_analysis:
                    # 使用error_analysis中的correction_amount作为总改正量
                    correction_amount = ship.error_analysis.get('correction_amount', 0)

                    # 误差类型详情 - 核心误差数据
                    systematic = ship.error_analysis.get('systematic_errors', {})
                    attitude = ship.error_analysis.get('attitude_analysis', {})
                    env_errors = ship.error_analysis.get('environmental_errors', {})

                    # 重新计算各分项误差（基于原始高度计算，确保加起来等于总改正量）
                    corrected_height_val = ship.error_analysis.get('corrected_height', ship.height)

                    # 基线 bbox_height_val 已在表头处算好（检测框高度）
                    m_per_px = _mpp
                    total_correction = (corrected_height_val - bbox_height_val
                                        if bbox_height_val > 0 else correction_amount)

                    # 各分项误差（米）
                    #
                    # 与测高链路一致：**只显示生效的两项**——边缘 e1 与姿态 e2。
                    # 相机倾角(透视)与镜头畸变已整体移除（没有标定依据，
                    # 保留只会引入来源不明的系统偏差），界面上也不再体现。
                    enabled = ship.error_analysis.get('corrections_enabled', {}) or {}
                    e1_edge = float(ship.error_analysis.get('e1_edge', 0.0) or 0.0)
                    e2_att = float(ship.error_analysis.get('e2_attitude', 0.0) or 0.0)
                    e1_px = float(ship.error_analysis.get('e1_edge_px', 0.0) or 0.0)
                    edge_on = bool(enabled.get('edge', True))
                    att_on = bool(enabled.get('ship_attitude', True))
                    total_sys = sum(systematic.values()) if systematic else 0
                    total_env = sum(env_errors.values()) if env_errors else 0
                    total_att = e2_att

                    # 计算当前各分项之和
                    # 注意：e1（边缘）也要算进去 —— 它是总改正量的一部分，
                    # 否则下面的"按比例重新分配"会把总改正量摊到别的项上。
                    current_sum = (edge_equiv_m + total_att
                                   + total_sys + total_env)

                    # 如果当前总和不等于总改正量，按比例重新分配
                    if abs(current_sum) > 0.0001 and abs(total_correction) > 0.0001:
                        # 按比例调整各分项（e1 是基准量，不参与缩放）
                        ratio = total_correction / current_sum
                        total_att = total_att * ratio
                        total_sys = total_sys * ratio
                        total_env = total_env * ratio
                    elif abs(current_sum) < 0.0001 and abs(total_correction) > 0.0001:
                        # 各分项都是 0 但总改正量不为 0：
                        # 若 e1 也不为 0，说明差异来自边缘精化本身 → 归到边缘项；
                        # 否则只能归到系统误差。
                        if abs(edge_equiv_m) > 0.0001:
                            edge_equiv_m = total_correction
                        else:
                            total_sys = total_correction
                        total_att = 0
                        total_env = 0

                    # 颜色逻辑：各分项误差用次要文字色，总改正用危险色
                    error_color = T['text2']   # 各分项误差
                    total_color = T['danger']  # 总改正

                    # 显示核心误差表格（每行3个字段，增大间距）
                    html += f"""
                    <table style='width: 100%; font-size: {fs_body}px; color: {T['text']}; border-collapse: separate; border-spacing: 50px 12px;' cellpadding='8'>
                    """

                    # 误差行：边缘(e1) + 姿态(e2) + 总改正
                    # 边缘精化量已经包含在测高用的像素高度里，
                    # 因此显示其**等效高度**（px × d/f），而不是 0
                    edge_m = edge_equiv_m if m_per_px else e1_edge
                    edge_txt = (f"{edge_m:+.4f}m ({e1_px:+.1f}px)" if edge_on else '—')

                    # 姿态改正的显示：**0 与"没做"是两回事，必须区分**
                    #   · 没有参考图      → ⊘ 未进行（无参考图片）
                    #   · 有参考图但位姿不可信 → ⊘ 未进行（位姿不可信）
                    #   · 改正确实生效    → 显示具体改正量
                    pose_trusted = bool(attitude.get('pose_trusted'))
                    no_reference = bool(attitude.get('no_reference'))
                    if not att_on:
                        att_txt = '—（未启用）'
                    elif no_reference:
                        att_txt = '⊘ 未进行（无参考图片）'
                    elif not pose_trusted:
                        reason = (attitude.get('pose_gate_reason')
                                  or attitude.get('pose_reason') or '')
                        att_txt = '⊘ 未进行' + (f'（{reason}）' if reason else '')
                    else:
                        att_txt = f"{total_att:+.4f}m"
                    ratio_pct = (total_correction / bbox_height_val * 100
                                 if bbox_height_val > 0 else 0.0)
                    html += f"""<tr>
                        <td style='color: {T['text2']}; width: 33%; padding: 12px;'>边缘: <span style='color: {error_color}; font-weight: bold;'>{edge_txt}</span></td>
                        <td style='color: {T['text2']}; width: 33%; padding: 12px;'>姿态: <span style='color: {error_color}; font-weight: bold;'>{att_txt}</span></td>
                        <td style='color: {total_color}; width: 34%; font-weight: bold; padding: 12px;'>总改正: <span style='font-size: {fs_body}px;'>{total_correction:+.4f}m ({ratio_pct:+.2f}%)</span></td>
                    </tr>"""

                    html += "</table>"
                else:
                    # 没有误差分析时只显示测量高度
                    html += f"""
                    <table style='width: 100%; font-size: {fs_body}px; color: {T['text']};' cellpadding='3'>
                        <tr>
                            <td style='color: {T['text2']};'>测量高度:</td>
                            <td style='color: {T['success']}; font-weight: bold;'>{ship.height:.3f} m</td>
                            <td style='color: {T['text2']};'>置信度:</td>
                            <td>{ship.confidence:.1%}</td>
                        </tr>
                    </table>
                    """

                html += "</div>"

        # 内容没变就不重设：setHtml 会让 Qt 重新解析整段富文本并重排版，
        # 而这个面板在视频模式下是**逐帧**刷新的。
        if getattr(self, '_last_error_html', None) != html:
            self._last_error_html = html
            self.error_text.setHtml(html)


class MeasurementHistoryPanel(QWidget):
    """测量历史面板"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.history = []
        # CSV 文件句柄（常驻复用，见 _append_to_file）
        self._csv_handle = None
        self._csv_handle_path = None
        self.init_ui()

    def closeEvent(self, event):
        """关面板时把常驻的 CSV 句柄关掉"""
        handle = getattr(self, '_csv_handle', None)
        if handle is not None and not handle.closed:
            try:
                handle.flush()
                handle.close()
            except Exception:
                pass
        self._csv_handle = None
        super().closeEvent(event)

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(12, 12, 12, 12)

        # 标题
        title = QLabel("测量历史")
        title.setProperty("role", "secondary")
        title.setAlignment(Qt.AlignCenter)
        title.setFixedHeight(scale_px(32))
        layout.addWidget(title)

        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName("separatorLine")
        layout.addWidget(line)

        # 历史记录显示
        self.history_text = QTextEdit()
        self.history_text.setReadOnly(True)
        layout.addWidget(self.history_text)

    def add_measurement(self, timestamp: str, ships_info: List, params: Dict):
        """添加测量记录"""
        # 记录完整的时间戳（包含日期）
        full_timestamp = QDateTime.currentDateTime().toString("yyyy-MM-dd hh:mm:ss")

        record = {
            'timestamp': timestamp,
            'full_timestamp': full_timestamp,
            'ships_info': ships_info,
            'params': params
        }

        self.history.append(record)

        # 记录到文件（追加模式）
        self._append_to_file(record)

        self.update_display()

    def _append_to_file(self, record: Dict):
        """将测量记录追加到CSV文件

        文件句柄**常驻**（按天切换），不再每条记录 open/close 一次。
        Windows 上一次 open+close（含 flush/fsync）约 1~5 ms，
        而测量记录是逐帧逐船写的 —— 每帧一次 open/close 属于纯浪费。
        """
        try:
            # 创建日志文件夹
            log_dir = get_logs_dir()

            # 生成文件名（按日期）
            from datetime import datetime
            date_str = datetime.now().strftime("%Y%m%d")
            csv_file = os.path.join(log_dir, f"measurements_{date_str}.csv")

            # 复用句柄：同一天且句柄仍然可用时直接接着写
            handle = getattr(self, '_csv_handle', None)
            handle_path = getattr(self, '_csv_handle_path', None)
            if handle is None or handle_path != csv_file or handle.closed:
                if handle is not None and not handle.closed:
                    try:
                        handle.close()
                    except Exception:
                        pass
                file_exists = os.path.exists(csv_file)
                handle = open(csv_file, 'a', encoding='utf-8-sig', newline='')
                self._csv_handle = handle
                self._csv_handle_path = csv_file
                # 如果文件不存在，写入表头
                if not file_exists:
                    handle.write("时间,船舶编号,原始高度(m),改正后高度(m),改正量(m),置信度,激光距离(m),焦距(mm),视场角(度),云台水平角(度),云台俯仰角(度)\n")
                    handle.flush()

            f = handle
            # 写入每艘船舶的记录
            ships = record.get('ships_info', [])
            params = record.get('params', {})

            if ships:
                for i, ship in enumerate(ships):
                    raw_height = _num(getattr(ship, 'raw_height', None))
                    corrected_height = _num(getattr(ship, 'height', None))
                    if raw_height <= 0:
                        raw_height = corrected_height
                    # 计算改正量：改正后高度 - 原始高度
                    correction_amount = corrected_height - raw_height
                    confidence = _num(getattr(ship, 'confidence', None))
                    used_distance = _num(getattr(ship, 'used_distance', None),
                                         _num(params.get('laser_distance'), 0.0))

                    f.write(f"{record['full_timestamp']},{i+1},{raw_height:.4f},{corrected_height:.4f},{correction_amount:+.4f},"
                            f"{confidence:.2%},{used_distance:.1f},"
                            f"{_num(params.get('f_mm')):.1f},{_num(params.get('fov_w_deg')):.2f},"
                            f"{_num(params.get('pan_deg')):.2f},{_num(params.get('tilt_deg')):.2f}\n")
            else:
                # 未检测到船舶
                f.write(f"{record['full_timestamp']},无船舶检测,—,—,—,—,—,—,—,—,—\n")
            f.flush()
        except Exception as e:
            import traceback
            print(f"记录保存失败: {e}")
            traceback.print_exc()

    def update_display(self):
        """更新历史记录显示 - 显示原始高度和改正后高度"""
        T = html_tokens()
        # 字号跟界面缩放走（写死的 pt 不随缩放变化，会出现"出格"）
        fs_head = font_px('font_subhead')
        fs_body = font_px('font_body')
        fs_caption = font_px('font_caption')
        fs_small = font_px('font_small')
        if not self.history:
            self.history_text.setHtml(f"""
                <div style='text-align: center; padding: 30px; color: {T['text3']};'>
                    <p style='font-size: {fs_head}px; color: {T['text2']};'>暂无测量记录</p>
                    <p style='font-size: {fs_body}px;'>请导入图片或视频进行检测</p>
                    <p style='font-size: {fs_caption}px; color: {T['text3']};'>记录将自动保存到 logs 文件夹</p>
                </div>
            """)
            return

        # 显示记录统计信息
        total_records = len(self.history)
        html = f"""
        <div style='background: {T['surface_alt']}; border: 1px solid {T['border']}; border-radius: 4px; padding: 8px; margin-bottom: 10px;'>
            <span style='color: {T['text']}; font-size: {fs_body}px;'>共记录 {total_records} 条测量数据</span>
            <span style='color: {T['text2']}; font-size: {fs_caption}px; margin-left: 10px;'>数据已保存到 logs 文件夹</span>
        </div>
        """

        # 只显示最近的50条记录在UI中（避免UI卡顿），但所有记录都会保存到文件
        display_records = list(reversed(self.history))[:50]

        for record in display_records:  # 最新的在前面
            # 使用完整时间戳
            timestamp = record.get('full_timestamp', record.get('timestamp', ''))

            ships = record['ships_info']
            if ships:
                # 每个时间点的记录作为一个卡片
                html += f"""
                <div style='background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 4px; padding: 10px; margin-bottom: 8px;'>
                    <div style='background: {T['accent']}; color: #FFFFFF; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                        <span style='font-weight: bold; font-size: {fs_caption}px;'>{timestamp}</span>
                    </div>
                """

                for i, ship in enumerate(ships):
                    raw_height = ship.raw_height if hasattr(ship, 'raw_height') and ship.raw_height > 0 else ship.height
                    corrected_height = ship.height

                    # 如果原始高度和改正后高度相同，说明没有进行误差改正
                    if abs(raw_height - corrected_height) < 0.001:
                        html += f"""
                        <div style='padding: 4px 6px; margin: 2px 0; background: {T['surface_alt']}; border-radius: 2px; font-size: {fs_caption}px;'>
                            <span style='font-weight: bold; color: {T['text']};'>船舶{i+1}:</span>
                            <span style='color: {T['success']}; font-weight: bold;'> {corrected_height:.4f} m</span>
                            <span style='color: {T['text2']};'> (置信度: {ship.confidence:.1%})</span>
                        </div>
                        """
                    else:
                        correction = corrected_height - raw_height
                        correction_pct = (correction / raw_height * 100) if raw_height > 0 else 0
                        html += f"""
                        <div style='padding: 4px 6px; margin: 2px 0; background: {T['surface_alt']}; border-radius: 2px; font-size: {fs_caption}px;'>
                            <span style='font-weight: bold; color: {T['text']};'>船舶{i+1}:</span>
                            <span style='color: {T['text2']};'> 原始: {raw_height:.4f}m</span>
                            ->
                            <span style='color: {T['success']}; font-weight: bold;'>改正后: {corrected_height:.4f}m</span>
                            <span style='color: {T['text2']}; font-size: {fs_small}px;'> ({correction:+.4f}m, {correction_pct:+.2f}%)</span>
                        </div>
                        """

                html += "</div>"
            else:
                html += f"""
                <div style='background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 4px; padding: 10px; margin-bottom: 8px;'>
                    <div style='background: {T['accent']}; color: #FFFFFF; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                        <span style='font-weight: bold; font-size: {fs_caption}px;'>{timestamp}</span>
                    </div>
                    <div style='color: {T['text2']};'>未检测到船舶</div>
                </div>
                """

        self.history_text.setHtml(html)
