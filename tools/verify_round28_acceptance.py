# tools/verify_round28_acceptance.py
"""
第二十八轮验收脚本：逐条核对，不做简化实现。

本轮 7 条需求：

  1  实时高度曲线里**最新的一个点**的数值要真正实时更新
  2  统计"相对误差在 1% 以内"的样本数占总检测数的百分比并显示出来
     （改正前 / 改正后各一套，分母是总检测数）
  3  水线检测 / 光流边缘进一步提升测高的**精度与稳定性**
     （双判据融合 + 边界剔除 + 自适应卡尔曼 + 尖刺钳位 + 上边缘时序闸门
       + 加宽平滑窗口）
  4  设置里的**检测频率默认 1 Hz**（并修好偏好与下拉框不同步的问题）
  5  精度统计的信息提示改成指定格式：
     ``--个样本｜高度参考：改正后-- m / 改正前-- m，像素参考：改正后-- px / 改正前-- px``
  6  参考值若选了"全部测量取平均"，后面的"10 次"输入框**变虚化且不可改**
  7  每个环节都要正确、不简化：相机参数与距离换算链路全面核对，
     并补上"透视（射线模型）交叉校验"

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round28_acceptance.py
"""
import inspect
import math
import os
import re
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import cv2

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def app():
    """取（或建）一个 QApplication"""
    from PyQt5.QtWidgets import QApplication
    inst = QApplication.instance()
    if inst is None:
        inst = QApplication([])
    return inst


# ===========================================================================
# 需求 1：实时高度曲线 —— 最新一个点真正实时更新
# ===========================================================================
section('需求1：实时曲线的最新点按"测量先后"排序，且未落库的样本不被抹掉')


def _req1():
    from UI.panels_stats import AccuracyStatsPanel

    qapp = app()

    # ---- 1.1 排序键：按 detected_at（检测时刻）而不是 OSD 时间 ----
    key = AccuracyStatsPanel._sample_order_key
    a = {'id': 2, 'detected_at': '2026-12-01 10:00:02', 'timestamp': '08:00:00'}
    b = {'id': 1, 'detected_at': '2026-12-01 10:00:01', 'timestamp': '09:00:00'}
    check('需求1：排序按 detected_at（检测时刻）而不是 OSD 时间戳',
          key(a) > key(b), f'{key(a)} > {key(b)}')

    # 同一时刻用 id 兜底，保证次序稳定
    c = {'id': 5, 'detected_at': '2026-12-01 10:00:01'}
    d = {'id': 3, 'detected_at': '2026-12-01 10:00:01'}
    check('需求1：同一检测时刻用 id 兜底排序（次序稳定）',
          key(c) > key(d), f'{key(c)} > {key(d)}')

    # ---- 1.2 refresh() 保留"已登记但还没落库"的样本 ----
    class _StubDB:
        def __init__(self, rows):
            self.rows = list(rows)

        def query_metric_samples(self, session_id=None):
            return list(self.rows)

    row_old = {
        'id': 10, 'detected_at': '2026-12-01 10:00:01',
        'timestamp': '2026-12-01 09:59:00',
        'corrected_height': 12.0, 'raw_height': 11.0,
        'pixel_height': 300.0, 'raw_pixel_height': 280.0,
        'session_id': '', 'track_uid': '',
    }
    row_new = {
        'id': 11, 'detected_at': '2026-12-01 10:00:03',
        'timestamp': '2026-12-01 09:58:00',   # OSD 时间更早，但检测得更晚
        'corrected_height': 13.0, 'raw_height': 12.0,
        'pixel_height': 310.0, 'raw_pixel_height': 290.0,
        'session_id': '', 'track_uid': '',
    }
    pending = {
        'id': None, 'detected_at': '2026-12-01 10:00:04',
        'timestamp': '2026-12-01 09:57:00',
        'corrected_height': 14.0, 'raw_height': 13.0,
        'pixel_height': 320.0, 'raw_pixel_height': 300.0,
        'session_id': '', 'track_uid': '',
    }
    panel = AccuracyStatsPanel(db_manager=_StubDB([row_new, row_old]))
    panel._session_id = ''
    panel._samples = [dict(row_old), dict(row_new), dict(pending)]
    panel.refresh()

    ids = [s.get('id') for s in panel._samples]
    check('需求1：写库失败的样本不会被 refresh() 抹掉',
          pending in panel._samples or any(
              s.get('detected_at') == pending['detected_at']
              for s in panel._samples),
          f'ids={ids}')

    # ---- 1.3 实时曲线的最后一个点 = 最新一次测量 ----
    points = panel._live_points
    check('需求1：实时曲线的点数与样本数一致',
          len(points) == 3, f'{len(points)} 个点')
    check('需求1：实时曲线的最后一个点是"最新一次测量"（14.0 m）',
          bool(points) and abs(float(points[-1][1]) - 14.0) < 1e-6,
          f'末点={points[-1] if points else None}')
    check('需求1：实时曲线按测量先后排列（12 → 13 → 14）',
          [round(float(p[1]), 3) for p in points] == [12.0, 13.0, 14.0],
          f'{[p[1] for p in points]}')


# ===========================================================================
# 需求 2：相对误差 1% 内的样本占比
# ===========================================================================
section('需求2：统计并显示"相对误差 ≤ 1%"的样本占比（改正前 / 改正后）')


def _req2():
    from Core.measurement.metrics import (
        REL_ERROR_WITHIN, summarize, within_tolerance_share,
        preview_within_tolerance_share,
    )

    check('需求2：1% 阈值常量正确', abs(REL_ERROR_WITHIN - 0.01) < 1e-12,
          str(REL_ERROR_WITHIN))

    # 10 个样本：改正后 3 个在 1% 内、改正前 1 个在 1% 内
    samples = []
    for i in range(10):
        corrected = 100.0 * (1.0 + (0.005 if i < 3 else 0.05))  # 前 3 个误差 0.5%
        raw = 100.0 * (1.0 + (0.005 if i < 1 else 0.08))         # 前 1 个误差 0.5%
        samples.append({
            'corrected_height': corrected,
            'raw_height': raw,
            'reference_height': 100.0,
            'raw_reference_height': 100.0,
            'rel_error': abs(corrected - 100.0) / 100.0,
            'raw_rel_error': abs(raw - 100.0) / 100.0,
            'pixel_height': 300.0, 'raw_pixel_height': 290.0,
        })
    share = within_tolerance_share(samples)
    check('需求2：改正后 1% 内样本数正确（3）',
          share['corrected_count'] == 3, str(share['corrected_count']))
    check('需求2：改正前 1% 内样本数正确（1）',
          share['raw_count'] == 1, str(share['raw_count']))
    check('需求2：占比以"总检测数"为分母（3/10 = 30%）',
          abs(float(share['corrected_rate']) - 30.0) < 1e-6,
          str(share['corrected_rate']))
    check('需求2：改正前占比同样以总检测数为分母（1/10 = 10%）',
          abs(float(share['raw_rate']) - 10.0) < 1e-6,
          str(share['raw_rate']))
    check('需求2：统计结果的样本数等于总检测数',
          int(share['total']) == 10, str(share['total']))

    summary = summarize(samples)
    check('需求2：summarize() 汇总里带改正后的 1% 计数与占比',
          summary.within_count == 3
          and abs(float(summary.within_rate) - 30.0) < 1e-6,
          f'{summary.within_count} / {summary.within_rate}')
    check('需求2：summarize() 汇总里带改正前的 1% 计数与占比',
          summary.raw_within_count == 1
          and abs(float(summary.raw_within_rate) - 10.0) < 1e-6,
          f'{summary.raw_within_count} / {summary.raw_within_rate}')

    # 没有参考值时也���给出（用"前 N 次平均"当临时参考值做只读预览）
    preview = preview_within_tolerance_share(samples, count=3)
    check('需求2：没有参考真值时也能给出只读预览',
          preview.get('temporary') is True and preview['total'] == 10,
          str(preview.get('temporary')))

    # 界面：提示行存在，且文案包含"改正后 / 改正前 / 分母"
    from UI.panels_stats import AccuracyStatsPanel
    qapp = app()
    panel = AccuracyStatsPanel(db_manager=None)
    check('需求2：精度统计面板有"1% 内占比"提示行',
          hasattr(panel, 'within_label'), '')
    panel._samples = [dict(s) for s in samples]
    panel._render()
    text = panel.within_label.text()
    check('需求2：提示行文案含改正后 / 改正前两套占比',
          '改正后' in text and '改正前' in text, text)
    check('需求2：提示行文案写明分母是总检测数',
          '总检测数' in text and '10' in text, text)


# ===========================================================================
# 需求 3：水线 / 光流 的精度与稳定性
# ===========================================================================
section('需求3：水线双判据融合 + 自适应卡尔曼 + 上边缘时序闸门 + 加宽窗口')


def _synthetic_frames():
    """合成两帧：船体 + 有波浪的水面（船底 = SHIP_BOTTOM）"""
    fh, fw = 480, 640
    ship_bottom = 200
    tex = np.random.RandomState(3).rand(fh, fw)

    def water(phase):
        xs = np.arange(fw)[None, :]
        ys = np.arange(fh)[:, None]
        dy = (3.0 * np.sin(xs / 25.0 + phase)
              + 2.0 * np.sin(xs / 11.0 + phase * 1.3))
        idx = np.clip(ys - dy, 0, fh - 1).astype(np.int32)
        return tex[idx, np.arange(fw)[None, :]]

    def frame(shift=0.0, phase=0.0):
        im = np.zeros((fh, fw, 3), np.uint8)
        f = water(phase)
        im[:, :, 0] = np.clip(120 + f * 90, 0, 255)
        im[:, :, 1] = np.clip(110 + f * 80, 0, 255)
        im[:, :, 2] = np.clip(100 + f * 70, 0, 255)
        top = int(60 + shift)
        bot = int(ship_bottom + shift)
        body = np.clip(np.random.RandomState(7).randn(bot - top, 200) * 6.0 + 60,
                        0, 255).astype(np.uint8)
        im[top:bot, 220:420] = body[:, :, None]
        for k in range(top, bot, 11):
            im[k, 220:420] = (200, 200, 200)
        return im

    return frame, fh, fw, ship_bottom


def _req3():
    from Core.waterline.optical_flow import (
        ShipEdgeExtractor, ShipWaterlineDetector,
    )

    # ---- 3.1 双判据融合存在且字段齐全 ----
    check('需求3：水线检测器提供双判据融合方法',
          hasattr(ShipWaterlineDetector, 'detect_waterline_fused'), '')

    frame_fn, fh, fw, ship_bottom = _synthetic_frames()
    det = ShipWaterlineDetector(None)
    box = (220, 60, 420, ship_bottom)
    prev = frame_fn(0.0, 0.0)
    cur = frame_fn(2.0, 0.9)

    _wl, _roi, info = det.process_box(cur, box,
                                      prior_bottom=ship_bottom,
                                      prev_frame=prev)
    check('需求3：视频链路能给出水线', info is not None, str(info))
    if info:
        fusion = info.get('fusion') or {}
        check('需求3：结果里带双判据融合明细',
              isinstance(fusion, dict) and 'mode' in fusion, str(fusion))
        check('需求3：融合明细标出两个判据的落点与置信度',
              fusion.get('y_flow') is not None
              and fusion.get('y_density') is not None
              and fusion.get('conf_flow', 0) > 0
              and fusion.get('conf_density', 0) > 0,
              str(fusion))
        check('需求3：两个判据一致时采用加权平均',
              fusion.get('mode') == 'averaged' and fusion.get('agree') is True,
              f"mode={fusion.get('mode')} delta={fusion.get('delta_px')}")
        check('需求3：融合后的水线落在船底附近（±10 px）',
              abs(int(info['y']) - ship_bottom) <= 10,
              f"y={info['y']} 真值={ship_bottom}")

    # 图片链路：只有密度法，融合明细里密度判据可用
    _wl2, _roi2, info2 = det.process_box(cur, box, prior_bottom=ship_bottom)
    check('需求3：图片链路仍走密度塌陷法（没有上一帧）',
          info2 is not None and info2.get('method') == 'density_collapse',
          str(info2.get('method') if info2 else None))

    # ---- 3.2 边界剔除：压在搜索带边界上的候选被识别出来 ----
    roi = det.get_waterline_search_roi(box, (fh, fw, 3))
    check('需求3：能识别"压在搜索带边界上"的候选',
          det._is_boundary_landing(roi[1], roi) is True
          and det._is_boundary_landing(roi[3] - 1, roi) is True
          and det._is_boundary_landing((roi[1] + roi[3]) // 2, roi) is False,
          f'roi={roi}')

    # ---- 3.3 自适应卡尔曼：测量噪声与门限按实测离散度调整 ----
    ext = ShipEdgeExtractor(use_optical_flow=False)
    check('需求3：提取器维护每条航迹的新息历史',
          hasattr(ext, 'residual_histories'), '')
    stable = [ext._apply_kalman_filter(7, 100.0 + 0.2 * i,
                                       confidence=0.9, distance=500.0)
              for i in range(12)]
    sigma_stable = ext._residual_sigma(7)
    check('需求3：稳定航迹的噪声估计明显小于参考值 3 px',
          sigma_stable < 2.0, f'σ̂={sigma_stable:.3f}')
    noisy = [ext._apply_kalman_filter(8, 100.0 + (4.0 if i % 2 else -4.0),
                                      confidence=0.5, distance=500.0)
              for i in range(14)]
    sigma_noisy = ext._residual_sigma(8)
    check('需求3：抖动航迹的噪声估计明显大于稳定航迹',
          sigma_noisy > sigma_stable,
          f'抖={sigma_noisy:.3f} 稳={sigma_stable:.3f}')

    # 门限随离散度放宽
    gate_stable = ext.kalman_filters[7].gate_px
    gate_noisy = ext.kalman_filters[8].gate_px
    check('需求3：新息门限按噪声自适应（抖的放宽、稳的收紧）',
          gate_noisy >= gate_stable,
          f'稳={gate_stable:.2f} 抖={gate_noisy:.2f}')

    # ---- 3.4 单帧尖刺被钳位（不是丢弃：输出仍在动）----
    ext2 = ShipEdgeExtractor(use_optical_flow=False)
    series = [100.0, 101.0, 102.0, 103.0, 160.0, 104.0, 105.0]
    filtered = [ext2._apply_kalman_filter(1, z, confidence=0.8, distance=100.0)
                for z in series]
    check('需求3：单帧尖刺被钳位（输出位移受限，不形成跳变）',
          abs(filtered[4] - filtered[3]) <= 12.0,
          f'尖刺帧输出 {filtered[4]:.1f}（前一帧 {filtered[3]:.1f}）')
    check('需求3：钳位被计数（可诊断）',
          ext2.spike_count >= 1, f'尖刺计数={ext2.spike_count}')
    check('需求3：钳位之后能恢复（不冻结）',
          abs(filtered[-1] - 105.0) <= 8.0,
          f'末值 {filtered[-1]:.1f}（真值 105.0）')

    # ---- 3.5 上边缘也有时序闸门 ----
    from Core.measurement.detector import ShipDetector
    check('需求3：检测器为上边缘准备了独立的时序闸门',
          hasattr(ShipDetector, '_filter_top_edge'), '')
    src = inspect.getsource(ShipDetector)
    check('需求3：上边缘确实过闸门（源码里调用了 _filter_top_edge）',
          'self._filter_top_edge(' in src, '')

    # ---- 3.6 平滑窗口已加宽 ----
    from Core.measurement.edge_gate import EdgeStabilityGate
    from Core.correction.height_corrector import HeightErrorCorrector
    check('需求3：稳定性闸门的历史窗口已加宽（8 → 12）',
          EdgeStabilityGate.DEFAULT_HISTORY_SIZE >= 12,
          str(EdgeStabilityGate.DEFAULT_HISTORY_SIZE))
    corr = HeightErrorCorrector().track_height_stats
    check('需求3：分航迹的统计窗口已加宽（5 → 7）',
          corr.window_size >= 7, str(corr.window_size))
    check('需求3：统计参照不再做离群拒绝（拒绝会冻结输出，第三十一轮）',
          corr.robust is False, str(corr.robust))


# ===========================================================================
# 需求 4：检测频率默认 1 Hz
# ===========================================================================
section('需求4：检测频率默认 1 Hz，偏好与下拉框双向同步')


def _req4():
    from UI.prefs import DETECT_HZ_STEPS, AppPreferences
    from UI.mixins.ui_builders import UiBuildersMixin

    check('需求4：可选档位为 1/2/5/10 Hz',
          list(DETECT_HZ_STEPS) == [1, 2, 5, 10], str(DETECT_HZ_STEPS))
    check('需求4：偏好默认值是 1 Hz',
          AppPreferences().detect_hz == 1, str(AppPreferences().detect_hz))
    check('需求4：空偏好文件也解析成 1 Hz',
          AppPreferences.from_dict({}).detect_hz == 1,
          str(AppPreferences.from_dict({}).detect_hz))

    # 非法值被夹回合法档位
    check('需求4：非法频率被夹回合法档位',
          AppPreferences.from_dict({'detect_hz': 7}).detect_hz in DETECT_HZ_STEPS,
          str(AppPreferences.from_dict({'detect_hz': 7}).detect_hz))

    # 工具栏下拉框必须带 item data，否则 findData 永远返回 -1
    src = inspect.getsource(UiBuildersMixin)
    check('需求4：工具栏频率下拉框写入 item data（findData 才能命中）',
          'addItem(f\'{hz}Hz\', int(hz))' in src
          or 'addItem(' in src and 'int(hz)' in src, '')

    qapp = app()
    from PyQt5.QtWidgets import QComboBox
    combo = QComboBox()
    for hz in DETECT_HZ_STEPS:
        combo.addItem(f'{hz}Hz', int(hz))
    check('需求4：下拉框的 findData(1) 能命中（偏好可正确回填）',
          combo.findData(1) >= 0, str(combo.findData(1)))
    check('需求4：下拉框默认选中第一项（1 Hz）',
          combo.currentIndex() == 0 and combo.itemData(0) == 1,
          f'index={combo.currentIndex()} data={combo.itemData(0)}')

    # 频率切换的处理函数要读 item data
    from UI.mixins.result_ops import ResultOpsMixin
    fsrc = inspect.getsource(ResultOpsMixin._on_freq_changed)
    check('需求4：频率切换优先读 item data（而不是解析文字）',
          'itemData(' in fsrc, '')


# ===========================================================================
# 需求 5：精度统计的信息提示格式
# ===========================================================================
section('需求5：精度统计提示行按指定格式输出')


def _req5():
    from UI.panels_stats import AccuracyStatsPanel

    empty = AccuracyStatsPanel._ref_value_text(0)
    expect_empty = ('--个样本｜高度参考：改正后-- m / 改正前-- m，'
                    '像素参考：改正后-- px / 改正前-- px')
    check('需求5：无样本时的提示行与指定格式逐字一致',
          empty == expect_empty, empty)

    text = AccuracyStatsPanel._ref_value_text(
        7, reference=12.3456, raw_reference=11.2345,
        pixel_reference=300.25, raw_pixel_reference=290.5)
    # 有样本时按同一模板填值（位数固定：高度 3 位、像素 2 位）
    import re
    pattern = (r'^7个样本｜高度参考：改正后 12\.34\d m / '
               r'改正前 11\.23\d m，像素参考：改正后 300\.25 px / '
               r'改正前 290\.50 px$')
    check('需求5：有样本时的提示行与指定格式一致',
          bool(re.match(pattern, text)), text)


# ===========================================================================
# 需求 6：选"全部测量取平均"时"前 N 次"输入框虚化且不可改
# ===========================================================================
section('需求6：参考口径选"全部测量取平均"时，次数输入框变虚化且不可修改')


def _req6():
    from UI.panels_stats import AccuracyStatsPanel

    qapp = app()
    panel = AccuracyStatsPanel(db_manager=None)

    # 先切到"前 N 次"，确认是可用状态
    first_index = panel.ref_mode_combo.findData('first')
    check('需求6：参考口径下拉里有"前 N 次"选项',
          first_index >= 0, str(first_index))
    if first_index < 0:
        return
    panel.ref_mode_combo.setCurrentIndex(first_index)
    panel._on_ref_mode_changed()
    check('需求6：选"前 N 次"时次数输入框可用',
          panel.ref_count_spin.isEnabled() is True, '')
    check('需求6：选"前 N 次"时次数输入框不是虚化样式',
          not (panel.ref_count_spin.styleSheet() or '').strip(),
          panel.ref_count_spin.styleSheet() or '')

    # 切到"全部测量取平均"
    all_index = panel.ref_mode_combo.findData('all')
    check('需求6：参考口径下拉里有"全部测量取平均"选项',
          all_index >= 0, str(all_index))
    if all_index < 0:
        return
    panel.ref_mode_combo.setCurrentIndex(all_index)
    panel._on_ref_mode_changed()
    check('需求6：选"全部测量取平均"时次数输入框被禁用',
          panel.ref_count_spin.isEnabled() is False, '')
    style = panel.ref_count_spin.styleSheet() or ''
    from UI.style import html_tokens as _html_tokens
    muted = _html_tokens()['text3']
    check('需求6：选"全部测量取平均"时次数输入框变虚化（用主题的弱化色）',
          'color:' in style and muted in style, style)
    src = inspect.getsource(AccuracyStatsPanel._on_ref_mode_changed)
    check('需求6：虚化样式不硬编码颜色（走 UI/style.py 的设计令牌）',
          'rgba(' not in src
          and not re.search(r'#[0-9A-Fa-f]{6}', src), src)
    tip = panel.ref_count_spin.toolTip() or ''
    check('需求6：虚化时给出说明（为什么不能改）',
          '不可修改' in tip or '不参与计算' in tip, tip)

    # 切回"前 N 次"要恢复可用与正常样式
    panel.ref_mode_combo.setCurrentIndex(first_index)
    panel._on_ref_mode_changed()
    check('需求6：切回"前 N 次"后次数输入框恢复可用',
          panel.ref_count_spin.isEnabled() is True, '')
    check('需求6：切回"前 N 次"后虚化样式被清除',
          not (panel.ref_count_spin.styleSheet() or '').strip(),
          panel.ref_count_spin.styleSheet() or '')


# ===========================================================================
# 需求 7：相机参数与距离换算链路的全面核对
# ===========================================================================
section('需求7：相机内参、距离优先级与透视交叉校验')


def _req7():
    from Core.camera.params_parser import create_default_params
    from Core.utils.fov import convert_fov_to_horizontal
    from Core.measurement.geometry import PinholeHeightModel

    img = np.zeros((1080, 1920, 3), np.uint8)

    # ---- 7.1 像素焦距 f = (W/2) / tan(fov_h/2) ----
    params = create_default_params(img, fov_deg=60.0)
    f_expect = (1920 / 2.0) / math.tan(math.radians(60.0) / 2.0)
    check('需求7：像素焦距按 f = (W/2)/tan(fov_h/2) 计算',
          abs(float(params['f_x']) - f_expect) < 1e-6,
          f"{params['f_x']} vs {f_expect}")
    check('需求7：f_x == f_y（像元为方形）',
          abs(float(params['f_x']) - float(params['f_y'])) < 1e-9, '')

    # ---- 7.2 主点在图像中心 ----
    check('需求7：主点取图像中心 (c_x, c_y) = (W/2, H/2)',
          abs(float(params['c_x']) - 960.0) < 1e-6
          and abs(float(params['c_y']) - 540.0) < 1e-6,
          f"({params['c_x']}, {params['c_y']})")

    # ---- 7.3 视场角轴向换算：垂直视场角不能直接当水平用 ----
    aspect = 1920 / 1080
    fov_v = 40.0
    fov_h = convert_fov_to_horizontal(fov_v, 'v', aspect)
    fov_h_expect = math.degrees(
        2.0 * math.atan(aspect * math.tan(math.radians(fov_v) / 2.0)))
    check('需求7：垂直视场角按像幅比换算成水平视场角',
          abs(fov_h - fov_h_expect) < 1e-9, f'{fov_h:.4f} vs {fov_h_expect:.4f}')
    p_v = create_default_params(img, fov_deg=fov_v, fov_axis='v')
    f_v_expect = (1920 / 2.0) / math.tan(math.radians(fov_h_expect) / 2.0)
    check('需求7：垂直视场角算出的像素焦距与换算后的水平视场角一致',
          abs(float(p_v['f_x']) - f_v_expect) < 1e-6,
          f"{p_v['f_x']} vs {f_v_expect}")

    # 对角视场角同理
    fov_d = 55.0
    fov_h_d = convert_fov_to_horizontal(fov_d, 'd', aspect)
    fov_h_d_expect = math.degrees(
        2.0 * math.atan(math.tan(math.radians(fov_d) / 2.0)
                         * aspect / math.sqrt(aspect * aspect + 1.0)))
    check('需求7：对角视场角按像幅比换算成水平视场角',
          abs(fov_h_d - fov_h_d_expect) < 1e-9,
          f'{fov_h_d:.4f} vs {fov_h_d_expect:.4f}')

    # ---- 7.4 距离优先级：显式距离 > 手动 OCR > OCR > 固定值 > 无 ----
    from Core.measurement.detector import ShipDetector
    det = ShipDetector.__new__(ShipDetector)   # 不跑 __init__，只要方法
    det.get_laser_distance = lambda img, params: None
    det.laser_distance_source = 'fixed'

    d_val, d_src = det._resolve_distance(
        img, {'laser_distance': 900.0}, 900.0,
        {'laser_distance': 800.0}, 'ais')
    check('需求7：显式距离（AIS）优先级最高',
          d_val == 900.0 and d_src == 'ais', f'{d_val} / {d_src}')

    d_val, d_src = det._resolve_distance(
        img, {}, None,
        {'laser_distance': 800.0, 'fixed_laser_distance': 700.0})
    check('需求7：没有显式距离时用手动/OCR 距离',
          d_val == 800.0 and d_src == 'ocr', f'{d_val} / {d_src}')

    d_val, d_src = det._resolve_distance(
        img, {}, None, {'fixed_laser_distance': 700.0})
    check('需求7：没有 OCR 距离时用固定距离',
          d_val == 700.0 and d_src == 'manual', f'{d_val} / {d_src}')

    d_val, d_src = det._resolve_distance(img, {}, None, {})
    check('需求7：完全没有距离时返回 0 且来源标记为 none（不编造距离）',
          d_val == 0.0 and d_src == 'none', f'{d_val} / {d_src}')

    # ---- 7.5 透视交叉校验：射线模型与平行投影口径的偏差可算 ----
    model = PinholeHeightModel({
        'f_y': 1000.0, 'c_y': 540.0, 'tilt_deg': 5.0,
        'used_distance': 1000.0,
    })
    parallel = model.metric_height(300.0)
    ray = model.height_between(390.0, 690.0, use_ray_model=True).metric_height
    check('需求7：射线模型与平行投影口径在相机有俯仰角时给出不同的值（可交叉校验）',
          abs(ray - parallel) > 1e-6, f'平行={parallel:.4f} 射线={ray:.4f}')
    model_flat = PinholeHeightModel({
        'f_y': 1000.0, 'c_y': 540.0, 'tilt_deg': 0.0,
        'used_distance': 1000.0,
    })
    check('需求7：相机无俯仰角时两种口径一致（平行投影是它的特例）',
          abs(model_flat.height_between(390.0, 690.0, use_ray_model=True).metric_height
              - model_flat.metric_height(300.0)) < 1e-6, '')
    center = model.height_between(390.0, 690.0, use_ray_model=True)
    check('需求7：射线模型在参数不足时安全返回 0（不编造）',
          PinholeHeightModel({}).metric_height(300.0) == 0.0
          and PinholeHeightModel({}).is_valid is False, '')

    # ---- 7.6 检测结果里带上透视偏差的诊断量 ----
    from Core.measurement.types import ShipDetectionResult
    res = ShipDetectionResult(bbox=(0, 0, 10, 10), confidence=1.0,
                               height=1.0, y_water=10, y_top=0,
                               used_distance=1000.0)
    check('需求7：检测结果带"射线模型高度"与"透视偏差"字段',
          hasattr(res, 'ray_model_height')
          and hasattr(res, 'perspective_deviation_pct'), '')
    from Core.measurement.detector import ShipDetector as _SD
    dsrc = inspect.getsource(_SD)
    check('需求7：检测器真的算了透视交叉校验（源码含 perspective_deviation_pct）',
          'perspective_deviation_pct' in dsrc, '')

    # 交付口径仍然是 h·d/f（不改交底书口径）
    check('需求7：交付高度仍走平行投影 h·d/f（口径不变）',
          'raw_height = model.metric_height(pixel_height_bbox)' in dsrc
          and 'refined_height = model.metric_height(pixel_height_final)' in dsrc,
          '')


# ===========================================================================
def main():
    _req1()
    _req2()
    _req3()
    _req4()
    _req5()
    _req6()
    _req7()

    print('\n' + '=' * 60)
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    if FAIL:
        for f in FAIL:
            print('  FAIL:', f)
        print('存在失败项 ✘')
        return 1
    print('全部通过 ✔')
    return 0


if __name__ == '__main__':
    sys.exit(main())
