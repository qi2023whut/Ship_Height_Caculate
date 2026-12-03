# tools/verify_round31_acceptance.py
"""
第三十一轮验收脚本：逐条核对，不做简化实现。

本轮 2 条需求（用户原话）：

  1  "屏幕自动缩放没有处理好，这是个大问题（使用主流软件的处理方式）"
      → 取消"按屏幕大小整体放大界面"的几何缩放，改用主流软件的处理方式：
        字号/间距固定（物理 DPI 交给 Qt）、窗口铺满屏幕可用区域、
        两侧面板随窗口自适应拉伸；用户滑块是唯一的整体缩放入口。
        （本轮**取代**第二十九轮需求3 的几何缩放口径，取代关系已登记）

  2  "高度计算时的稳定性，更差了，再修改"
      → 病因已定位：第三十轮的链把 Hampel 放在中位数窗**之后**，
        Hampel 看到的是**阶梯**序列（容差退化），真实的台阶变化
        被误判成离群 → "先冻住、再跳一下"。
        换成：Hampel(原始) → 稳健局部线性(两遍 Theil–Sen)
              → 滑动中位数(3) → 自适应限速；
        并把距离平滑从"按来源分路"改成"单一窗口"。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round31_acceptance.py
"""
import inspect
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


# ===========================================================================
# 真实视频 1 Hz 链路实测的高度序列（36 帧，第三十一轮诊断采样）
# ===========================================================================
REAL_SERIES = [
    22.557, 22.657, 22.909, 22.706, 23.112, 22.793, 22.856, 23.023,
    22.313, 22.446, 22.313, 22.424, 22.324, 22.037, 22.195, 21.266,
    22.494, 21.718, 22.003, 21.444, 21.711, 21.291, 22.105, 21.319,
    20.960, 20.955, 20.583, 20.355, 20.156, 20.449, 21.171, 20.878,
    20.391, 20.700, 21.083, 21.244,
]

#: 实测：min_tolerance = 0.5 × meters_per_pixel
M_PER_PX = 0.0627
#: 与 M_PER_PX 对应的真实测距参数（f_y = 1000 px 时 distance = 62.7 m）
DIST_M = M_PER_PX * 1000.0


# ===========================================================================
# 需求 1：屏幕适配 —— 主流软件的处理方式
# ===========================================================================
def _req1_scaling():
    section('需求1-A：取消按屏幕大小的几何缩放（主流做法）')

    from UI.style import (AUTO_SCALE_MAX, AUTO_SCALE_MIN, compute_auto_scale,
                          get_auto_scale, get_effective_scale, set_auto_scale,
                          set_ui_scale, scale_px)

    # ---- 1.1 任何屏幕都不再触发"整体放大" --------------------------
    for (w, h) in ((1366, 768), (1920, 1080), (2560, 1440), (3840, 2160)):
        check(f'需求1：{w}×{h} → 自动缩放恒为 1.0（不整体放大界面）',
              abs(compute_auto_scale(w, h) - 1.0) < 1e-6,
              f'{compute_auto_scale(w, h):.3f}')
    check('需求1：自动缩放的上下限都是 1.0（这一层已被取消）',
          abs(AUTO_SCALE_MIN - 1.0) < 1e-6 and abs(AUTO_SCALE_MAX - 1.0) < 1e-6,
          f'[{AUTO_SCALE_MIN}, {AUTO_SCALE_MAX}]')

    old_auto = get_auto_scale()
    try:
        set_auto_scale(1.4)
        check('需求1：即使外部要求放大，自动缩放也被钳成 1.0',
              abs(get_auto_scale() - 1.0) < 1e-6, f'{get_auto_scale()}')
    finally:
        set_auto_scale(old_auto)

    # ---- 1.2 用户滑块是唯一的整体缩放入口 --------------------------
    try:
        set_ui_scale(1.0)
        check('需求1：实际缩放 = 用户滑块（自动缩放已是 1.0）',
              abs(get_effective_scale() - 1.0) < 1e-6,
              f'{get_effective_scale()}')
        set_ui_scale(1.25)
        check('需求1：用户滑块仍然整体放大界面（浏览器式缩放）',
              abs(get_effective_scale() - 1.25) < 1e-6
              and scale_px(100) == 125,
              f'scale_px(100)={scale_px(100)}')
    finally:
        set_ui_scale(1.0)

    # ---- 1.3 物理 DPI 仍由 Qt 负责 -----------------------------------
    from UI.style import enable_high_dpi_scaling
    src = inspect.getsource(enable_high_dpi_scaling)
    check('需求1：高 DPI 支持仍在（物理缩放交给 Qt/系统）',
          'AA_EnableHighDpiScaling' in src
          and 'AA_UseHighDpiPixmaps' in src, '')


def _req1_window():
    section('需求1-B：窗口铺满屏幕 + 布局自适应')

    from PyQt5.QtWidgets import QApplication

    from Core.measurement.detector import ShipDetector
    from Core.utils.app_paths import find_model_file
    from UI.main_window import create_main_window

    qapp = QApplication.instance()
    if qapp is None:
        qapp = QApplication(sys.argv[:1])
    detector = ShipDetector(model_path=find_model_file('best.pt'))
    qapp, win = create_main_window(detector)
    win.show()
    qapp.processEvents()
    try:
        real_size = win._screen_available_size

        def _use_virtual_screen(w, h):
            win._screen_available_size = lambda: (w, h)

        # ---- 1.4 窗口铺满可用区域 ------------------------------------
        for (sw, sh) in ((1920, 1080), (2560, 1440), (3840, 2160)):
            _use_virtual_screen(sw, sh)
            win._fit_window_to_screen()
            qapp.processEvents()
            check(f'需求1：{sw}×{sh} 下窗口铺满可用区域',
                  win.width() >= sw - 60 and win.height() >= sh - 60
                  and win.width() <= sw and win.height() <= sh,
                  f'窗口 {win.width()}×{win.height()}')

        # ---- 1.5 换屏不再重建界面、尺寸不再整体放大 ------------------
        _use_virtual_screen(1920, 1080)
        win._on_screen_changed()
        qapp.processEvents()
        base_min = win.right_panel.minimumWidth()
        base_col = win.db_table.columnWidth(2)
        base_tabs = win.tab_widget.count()

        _use_virtual_screen(3840, 2160)
        win._on_screen_changed()
        qapp.processEvents()
        check('需求1：换屏后右面板下限不变（字号与布局固定）',
              win.right_panel.minimumWidth() == base_min,
              f'{base_min} → {win.right_panel.minimumWidth()} px')
        check('需求1：换屏后表格列宽不变（不再按屏幕放大）',
              win.db_table.columnWidth(2) == base_col,
              f'{base_col} → {win.db_table.columnWidth(2)} px')
        check('需求1：换屏后界面仍然可用（未重建、页签数不变）',
              win.tab_widget.count() == base_tabs == 8,
              f'{win.tab_widget.count()} 页')

        # ---- 1.6 大屏上画面区真的变大（而不是整体放大） --------------
        _use_virtual_screen(1920, 1080)
        win._on_screen_changed()
        win.resize(1600, 900)
        qapp.processEvents()
        left_small = win.left_panel.width()
        font_small = win.tab_widget.tabBar().font().pixelSize()

        _use_virtual_screen(3840, 2160)
        win._on_screen_changed()
        win.resize(3400, 1900)
        qapp.processEvents()
        left_big = win.left_panel.width()
        font_big = win.tab_widget.tabBar().font().pixelSize()

        check('需求1：大屏上画面区变大（布局自适应）',
              left_big > left_small + 200,
              f'{left_small} → {left_big} px')
        check('需求1：大屏上**字号不变**（不是整体放大）',
              font_big == font_small and font_big > 0,
              f'{font_small} → {font_big} px')

        # ---- 1.7 用户缩放仍然能整体放大（唯一的缩放入口） ------------
        from UI.style import set_ui_scale
        set_ui_scale(1.25)
        try:
            win._rebuild_ui()
            qapp.processEvents()
            font_zoom = win.tab_widget.tabBar().font().pixelSize()
            check('需求1：用户缩放 125% 时字号真的变大（缩放入口有效）',
                  font_zoom > font_small,
                  f'{font_small} → {font_zoom} px')
        finally:
            set_ui_scale(1.0)
            win._rebuild_ui()
            qapp.processEvents()
    finally:
        try:
            win._screen_available_size = real_size
        except Exception:
            pass
        try:
            win.close()
            win.deleteLater()
            qapp.processEvents()
        except Exception:
            pass


# ===========================================================================
# 需求 2：高度稳定性
# ===========================================================================
def _old_chain(raw):
    """第三十轮的链：中位(7) → Hampel(7) → 局部线性(5)（用于对照）"""
    from Core.correction.random_error import RandomErrorCorrector
    from Core.tracking.signal_filters import RobustTrendFilter

    corr = RandomErrorCorrector(window_size=7, robust=True,
                                min_tolerance=0.5 * M_PER_PX)
    ft = RobustTrendFilter(window=7, trend_window=5, n_sigma=3.0,
                            min_samples=4)
    out = []
    for v in raw:
        m = corr.add_measurement(v, key=1)
        r = ft.update(m, key=1, scale_floor=0.5 * M_PER_PX)
        out.append(r['value'])
    return out


def _new_chain(raw):
    """第三十一轮的链（走生产代码：HeightErrorCorrector）"""
    from Core.correction.height_corrector import HeightErrorCorrector

    hc = HeightErrorCorrector()
    out = []
    for v in raw:
        r = hc.correct_height(v, {'track_id': 1, 'rotation': None,
                                  'f_y': 1000.0,
                                  'used_distance': DIST_M},
                              (0, 0, 100, 100))
        out.append(r['height'])
    return out


def _max_step(seq):
    arr = np.asarray(seq, dtype=float)
    return float(np.abs(np.diff(arr)).max())


def _req2_filters():
    section('需求2-A：新滤波器（稳健局部线性 / 自适应限速）')

    import Core.tracking as trk
    check('需求2：新滤波器已导出到 Core.tracking',
          all(hasattr(trk, n) for n in
              ('RobustLocalLinearTrend', 'AdaptiveSlewLimiter',
               'RobustHeightFilter')), '')

    from Core.tracking.signal_filters import (AdaptiveSlewLimiter,
                                               RobustLocalLinearTrend)

    # ---- 2.1 稳健局部线性：尖刺被剔除，取值不外推过冲 ---------------
    ll = RobustLocalLinearTrend(window=7, k=3.0, min_samples=4,
                                 floor=M_PER_PX, lead=1.0)
    vals = [10.0, 10.1, 9.9, 10.0, 10.05, 30.0, 10.0, 10.05, 9.98]
    outs = [ll.update(v, key=1)[0] for v in vals]
    check('需求2：稳健局部线性不被单点尖刺带偏',
          all(abs(o - 10.0) < 0.5 for o in outs[:-1]),
          f'{[round(o, 3) for o in outs]}')
    check('需求2：稳健局部线性不过冲（取值夹在观测区间内）',
          max(outs) <= 30.0 and min(outs) >= 9.9,
          f'最大 {max(outs):.3f} / 最小 {min(outs):.3f}')
    check('需求2：稳健局部线性剔除了离群内点',
          ll.rejected_count >= 1, f'剔除 {ll.rejected_count} 个')

    # ---- 2.2 自适应限速：平稳时收紧、剧烈变化时放宽 ---------------
    slew = AdaptiveSlewLimiter(window=8, k=4.0, min_step=0.5 * M_PER_PX)
    out, limited = [], []
    for v in (20.0, 20.02, 20.01, 20.03, 20.0, 20.02):
        o, lim = slew.update(v, key=1)
        out.append(o)
        limited.append(lim)
    check('需求2：自适应限速在平稳序列上把微跳压住',
          _max_step(out) <= 0.5 * M_PER_PX + 1e-9,
          f'最大跳 {_max_step(out):.4f} m')

    slew2 = AdaptiveSlewLimiter(window=8, k=4.0, min_step=0.5 * M_PER_PX)
    o1, _ = slew2.update(20.0, key=1)
    for v in (20.0, 20.0, 20.0, 20.0, 20.0):
        slew2.update(v, key=1)
    o2, lim2 = slew2.update(30.0, key=1)
    check('需求2：自适应限速在剧烈变化时**放宽**（真实台阶不被削平）',
          (o2 - o1) > 1.0, f'一步走了 {o2 - o1:.3f} m（限速={lim2}）')


def _req2_corrector():
    section('需求2-B：视频链路的滤波链（生产代码）')

    from Core.correction.height_corrector import HeightErrorCorrector

    hc = HeightErrorCorrector()
    out = hc.correct_height(10.0, {'track_id': 5, 'rotation': None},
                            (0, 0, 100, 100))
    rand = out.get('error_analysis', {}).get('random_errors', {})
    check('需求2：视频链路的滤波口径 = 稳健局部线性',
          rand.get('method') == 'robust_local_linear', str(rand.get('method')))
    check('需求2：视频链路的前置滤波链已换新',
          rand.get('pre_filter') == 'hampel+robust_local_linear+median3+slew',
          str(rand.get('pre_filter')))
    check('需求2：统计参照窗口 ≥ 7',
          hc.track_height_stats.window_size >= 7,
          f'window={hc.track_height_stats.window_size}')

    # 图片链路（无航迹号）行为不变
    out2 = hc.correct_height(10.0, {'rotation': None}, (0, 0, 100, 100))
    rand2 = out2.get('error_analysis', {}).get('random_errors', {})
    check('需求2：图片链路（无航迹号）仍是移动平均（行为不变）',
          rand2.get('method') == 'moving_average', str(rand2.get('method')))

    # ---- 2.3 真实序列：新链的最大跳变明显小于旧链 ------------------
    old_out = _old_chain(REAL_SERIES)
    new_out = _new_chain(REAL_SERIES)
    old_step, new_step = _max_step(old_out), _max_step(new_out)
    check('需求2：真实序列上输出最大跳变明显变小',
          new_step < old_step * 0.85,
          f'旧链 {old_step:.3f} m → 新链 {new_step:.3f} m')

    old_std = float(np.std(np.abs(np.diff(old_out))))
    new_std = float(np.std(np.abs(np.diff(new_out))))
    check('需求2：真实序列上逐帧抖动的离散度变小',
          new_std < old_std,
          f'旧链 {old_std:.3f} → 新链 {new_std:.3f}')

    # ---- 2.4 端到端：带尖刺的序列 → 输出显著更平 -------------------
    hc2 = HeightErrorCorrector()
    rng = np.random.RandomState(20260301)
    noisy = []
    for i in range(40):
        v = 30.0 + rng.normal(0.0, 0.25)
        if i % 9 == 4:
            v += 4.0                      # 每 9 帧一个尖刺
        noisy.append(v)
    outputs = []
    for v in noisy:
        r = hc2.correct_height(v, {'track_id': 42, 'rotation': None,
                                    'f_y': 1000.0, 'used_distance': DIST_M},
                                (0, 0, 100, 100))
        outputs.append(r['height'])
    check('需求2：端到端 —— 输出曲线的最大跳变显著小于输入',
          _max_step(outputs) < _max_step(noisy) * 0.35,
          f'输入 {_max_step(noisy):.3f} m → 输出 {_max_step(outputs):.3f} m')
    check('需求2：端到端 —— 输出没有偏离真实值太多',
          abs(float(np.median(outputs[-10:])) - 30.0) < 0.6,
          f'末段中位数 {np.median(outputs[-10:]):.3f} m（真值 30.0）')

    # ---- 2.5 真实台阶要跟得上（不能被冻死）-------------------------
    hc3 = HeightErrorCorrector()
    step_vals = []
    n_old, n_new = 15, 25
    for i in range(n_old + n_new):
        v = 20.0 if i < n_old else 26.0
        r = hc3.correct_height(v, {'track_id': 7, 'rotation': None,
                                    'f_y': 1000.0, 'used_distance': DIST_M},
                                (0, 0, 100, 100))
        step_vals.append(r['height'])
    check('需求2：真实台阶变化能跟上（输出没有被冻死）',
          step_vals[-1] > 25.0, f'末值 {step_vals[-1]:.3f} m（真值 26.0）')
    tail = step_vals[n_old:]
    lag = next((i for i, val in enumerate(tail) if val > 25.0), None)
    check('需求2：真实台阶在有限帧数内跟上（不是慢慢磨）',
          lag is not None and lag <= 8,
          f'台阶后第 {lag} 帧越过 25.0 m' if lag is not None else '从未越过')

    # ---- 2.6 "先冻住、再跳一下"的老症状不再出现 ---------------------
    #
    # 第三十轮：Hampel 看的是中位数窗的**阶梯**输出 → 容差退化 →
    # 真实台阶被判成离群 → 先冻住几帧、再跳一下。
    # 这里用"连续 8 帧抬升 2 m"的缓慢台阶复现：
    # 旧链会出现"某一帧突然跳掉"，新链必须**逐帧平滑地**跟上去。
    hc4 = HeightErrorCorrector()
    ramp = [20.0 + 0.25 * i for i in range(24)]
    ramp_out = []
    for v in ramp:
        r = hc4.correct_height(v, {'track_id': 9, 'rotation': None,
                                    'f_y': 1000.0, 'used_distance': DIST_M},
                                (0, 0, 100, 100))
        ramp_out.append(r['height'])
    tail = ramp_out[12:]
    step_max = max(abs(tail[i] - tail[i - 1]) for i in range(1, len(tail)))
    check('需求2：缓慢真实台阶不会变成"某一帧突然跳一下"',
          step_max < 0.6, f'台阶段最大单帧变化 {step_max:.3f} m（输入 0.25 m/帧）')


def _req2_distance():
    section('需求2-C：距离平滑改成单一窗口')

    from Core.measurement.detector import ShipDetector
    from Core.tracking.signal_filters import MedianWindowFilter

    det = ShipDetector.__new__(ShipDetector)
    det._distance_filter = MedianWindowFilter(window=3, hampel=True,
                                              n_sigma=3.0)
    det._distance_last_raw = {}

    # 来源逐帧翻转（OCR / 手动交替）时，平滑必须仍然成立
    vals = []
    for i, v in enumerate((1000.0, 1002.0, 998.0, 1001.0, 999.0, 1000.5)):
        vals.append(det._smooth_distance(v, 'ocr' if i % 2 else 'manual'))
    check('需求2：距离来源翻转时平滑依然生效（单一窗口）',
          max(abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))) < 3.0,
          f'平滑后序列 {[round(v, 2) for v in vals]}')

    big = det._smooth_distance(1500.0, 'ocr')
    check('需求2：距离大幅变化（换目标/改设置）立即采信，不被平滑拖住',
          abs(big - 1500.0) < 1e-6, f'{big}')

    # 换视频时窗口必须清空
    check('需求2：检测器在重置跟踪时会清空距离窗口',
          'self._distance_filter.reset()' in
          inspect.getsource(ShipDetector.reset_tracking), '')


# ===========================================================================
def main():
    _req1_scaling()
    _req1_window()
    _req2_filters()
    _req2_corrector()
    _req2_distance()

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
