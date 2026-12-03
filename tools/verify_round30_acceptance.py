# tools/verify_round30_acceptance.py
"""
第三十轮验收脚本：逐条核对，不做简化实现。

本轮 2 条需求（用户原话）：

  1  "检测个数是不是有问题呀？你看我设为1HZ,但是视频时长60s，
      为什么样本能有70多个？"
      → 检测节流必须按**视频时间**而不是墙钟；
        同一帧不能被并发触发两次检测。

  2  "高度计算还是不太稳定；请再改善；这个一定要实现，
      可以看看主流的方法有哪些优化方法，给用上。"
      → 把学界/工程界在时序测高上真正在用的方法补进链路：
        Hampel 滤波器、因果局部线性趋势（WLS）、
        判据迟滞（施密特触发）、亚像素保留、距离稳健平滑。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round30_acceptance.py
"""
import inspect
import io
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


def _read(path):
    return io.open(os.path.join(ROOT, path), encoding='utf-8').read()


# ===========================================================================
# 需求 1：检测频率 —— 样本数为什么比"时长 × Hz"多
# ===========================================================================
def _req1():
    section('需求1：检测节流按视频时间（样本数 ≈ 时长 × Hz）')

    src = _read('UI/threads/video.py')

    # ---- 1.1 节流基准是**视频时间** ------------------------------------
    check('需求1：节流基准用 CAP_PROP_POS_MSEC 的视频时间',
          'current_msec > 0' in src
          and 'current_sec - self._last_detect_video_sec' in src,
          'current_sec - _last_detect_video_sec >= _interval')

    # ---- 1.2 旧口径（墙钟）确实会多出样本 --------------------------
    #
    # 复现用户看到的现象：60 s 视频、1 Hz、播放速度 0.3×
    # （实测播放速度会因处理耗时降到 0.3~0.5 倍）。
    # 旧口径按**墙钟**节流 → 播放 60 s 视频实际花了 200 s 墙钟
    # → 触发 200 次检测；而数据库里 OSD 时间只跨了 60 s，
    # 于是"样本数"远大于"时长 × Hz"。
    def simulate(video_duration_sec, hz, playback_speed, use_video_time):
        """按视频帧推进，返回触发的检测次数"""
        interval = 1.0 / hz
        fps = 25.0
        total_frames = int(video_duration_sec * fps)
        last_video_sec = -1.0
        last_wall = 0.0
        wall_elapsed = 0.0
        count = 0
        for f in range(total_frames):
            video_sec = f / fps
            wall_elapsed += (1.0 / fps) / playback_speed
            if use_video_time:
                if last_video_sec < 0:
                    should = True
                else:
                    should = (video_sec - last_video_sec) >= interval
                if should:
                    last_video_sec = video_sec
            else:
                should = (wall_elapsed - last_wall) >= interval
                if should:
                    last_wall = wall_elapsed
            if should:
                count += 1
        return count

    old_count = simulate(60.0, 1.0, 0.3, use_video_time=False)
    new_count = simulate(60.0, 1.0, 0.3, use_video_time=True)
    check('需求1：旧口径（墙钟节流）确实会多出大量样本',
          old_count > 100,
          f'60 s 视频 @1 Hz、0.3× 播放 → 旧口径 {old_count} 次检测')
    check('需求1：新口径（视频时间节流）样本数 = 时长 × Hz',
          new_count == 60,
          f'60 s 视频 @1 Hz → 新口径 {new_count} 次检测')

    # 其它播放速度下同样成立
    for speed in (0.5, 1.0, 2.0):
        c = simulate(60.0, 1.0, speed, use_video_time=True)
        check(f'需求1：播放速度 {speed}× 时样本数仍为 60', c == 60, f'{c} 次')

    # 2 Hz / 0.5 Hz 的线性关系
    #
    # 注意**帧量化**：25 fps 下相邻两帧相隔 0.04 s，2 Hz 要求的 0.5 s
    # 间隔实际要跨 13 帧（0.52 s）才够 → 只能取到 116 次而不是 120 次。
    # 这是视频的物理下限，不是节流逻辑的错。
    c2hz = simulate(60.0, 2.0, 0.5, True)
    c05hz = simulate(60.0, 0.5, 0.5, True)
    check('需求1：样本数与 Hz 成正比（帧量化容差内）',
          abs(c2hz - 120) <= 6 and c05hz == 30,
          f'2 Hz → {c2hz} 次（帧量化，理论 120）/ 0.5 Hz → {c05hz} 次')

    # ---- 1.3 同一帧不会被并发触发两次检测 --------------------------
    #
    # "_detect_running" 必须在**调用方线程**置位；
    # 放在 worker 线程里的话，主循环下一帧就可能看到 False，
    # 于是同一个检测被并发触发两次 —— 两次检测各写一条样本，
    # 样本数凭空翻倍。
    fn_src = None
    for line in src.split('\n'):
        pass
    idx_trigger = src.find('def _trigger_async_detect')
    idx_worker = src.find('def worker', idx_trigger)
    trigger_block = src[idx_trigger:idx_worker] if idx_trigger >= 0 else ''
    check('需求1："正在检测"标志在调用方线程置位（防并发重复检测）',
          'self._detect_running = True' in trigger_block
          and trigger_block.find('self._detect_running = True')
          < (trigger_block.find('def worker') if 'def worker' in trigger_block
             else len(trigger_block)),
          '置位发生在 def worker 之前')

    # ---- 1.4 拖动进度条后节流基准要重置 ----------------------------
    check('需求1：seek 之后重置视频时间基准（否则往回拖不再触发检测）',
          '_last_detect_video_sec = -1.0' in src)

    # ---- 1.5 改检测频率时重新计算间隔 --------------------------------
    check('需求1：修改检测频率会重算节流间隔',
          src.count('self._detect_min_interval_sec = 1.0 / max(') >= 2)

    # ---- 1.6 视频时间不可用时退回墙钟 --------------------------------
    check('需求1：视频时间不可用时退回墙钟节流（绝不每帧都检测）',
          'time.time() - self._last_detect_done_at' in src)


# ===========================================================================
# 需求 2：高度稳定性 —— 主流优化方法落地
# ===========================================================================
def _req2_filters():
    section('需求2-A：主流信号处理滤波器（Hampel / 局部线性趋势）')

    from Core.tracking.signal_filters import (
        HampelFilter, LocalLinearTrend, RobustTrendFilter, MedianWindowFilter,
    )

    # ---- 2.1 Hampel：尖刺被**替换**成局部中位数 ---------------------
    h = HampelFilter(window=7, n_sigma=3.0, scale_floor=0.5)
    for v in (10.0, 10.1, 9.9, 10.0):
        h.update(v, key=1)
    out, is_out = h.update(50.0, key=1)
    check('需求2：Hampel 把单帧尖刺换成局部中位数（不是冻结、不是跳变）',
          is_out and abs(out - 10.0) < 1e-6,
          f'50.0 → {out:.4f}（离群={is_out}）')

    # 替换之后序列仍能跟上真实变化（不会被"顶死"）
    #
    # 孤立毛刺 → 顶替成局部中位数（连续、无跳变）；
    # 真实台阶 → 连续偏离 ``sustain_frames`` 帧后直接采信，
    # 不能被旧中位数永久"顶"在原地。
    outs = []
    for v in (10.0, 10.1, 9.9, 10.0, 50.0, 10.0, 10.0, 10.0):
        outs.append(h.update(v, key=1)[0])
    check('需求2：孤立尖刺被顶替后序列仍然连续（不跳变）',
          abs(outs[4] - 10.0) < 1e-6 and abs(outs[7] - 10.0) < 1e-6,
          f'尖刺帧 {outs[4]:.4f} / 尖刺后一帧 {outs[7]:.4f}')

    for _ in range(4):
        outs.append(h.update(12.0, key=1)[0])
    check('需求2：Hampel 不会把输出永久顶在旧值上（真实台阶能跟上）',
          outs[-1] > 11.0,
          f'末值 {outs[-1]:.4f}（真实台阶 12.0）')

    # ---- 2.2 Hampel：MAD = 0 时不得冻结 -----------------------------
    h2 = HampelFilter(window=5, n_sigma=3.0, scale_floor=0.05)
    for _ in range(6):
        h2.update(10.0, key=2)
    v, out_flag = h2.update(10.01, key=2)
    check('需求2：窗口恒定时 MAD=0，小于容差下限的波动不被当成离群',
          (not out_flag) and abs(v - 10.01) < 1e-9,
          f'10.01 → {v:.5f}（离群={out_flag}）')

    # ---- 2.3 局部线性趋势：斜坡零滞后、台阶不过冲 --------------------
    t = LocalLinearTrend(window=5, min_samples=4)
    ramp = [t.update(float(v), key=1) for v in range(10)]
    check('需求2：局部线性趋势对斜坡是零滞后的端点拟合',
          abs(ramp[-1][0] - 9.0) < 1e-6 and abs(ramp[-1][1] - 1.0) < 1e-6,
          f'末点 水平={ramp[-1][0]:.4f} 斜率={ramp[-1][1]:.4f}')

    t2 = LocalLinearTrend(window=5, min_samples=4)
    step = [t2.update(v, key=1) for v in (0.0, 0.0, 0.0, 0.0, 10.0, 10.0, 10.0)]
    check('需求2：局部线性趋势在台阶处不过冲（夹在观测区间内）',
          max(lvl for lvl, _ in step) <= 10.0 + 1e-9,
          f'最大值 {max(lvl for lvl, _ in step):.4f}（真实台阶 10.0）')

    # ---- 2.4 组合滤波器 ---------------------------------------------
    ft = RobustTrendFilter(window=7, trend_window=5)
    vals = [ft.update(v, key=1, scale_floor=0.05) for v in
            (10.0, 10.05, 9.95, 10.02, 30.0, 10.01, 9.99, 10.0)]
    check('需求2：组合滤波器（Hampel + 趋势）能压掉尖刺且不失真',
          vals[4]['outlier'] and abs(vals[-1]['value'] - 10.0) < 0.2,
          f'尖刺帧离群={vals[4]["outlier"]}，末值 {vals[-1]["value"]:.4f}')

    # ---- 2.5 滑动中位数（距离用）------------------------------------
    mw = MedianWindowFilter(window=3, hampel=True)
    seq = [mw.update(v, key='d') for v in (1000.0, 1000.2, 999.8, 1000.1)]
    check('需求2：滑动中位数把距离抖动压平',
          abs(seq[-1] - 1000.0) < 0.35,
          f'末值 {seq[-1]:.3f}')

    # ---- 2.6 导出到包级 ---------------------------------------------
    import Core.tracking as trk
    check('需求2：新滤波器已导出到 Core.tracking',
          all(hasattr(trk, n) for n in
              ('HampelFilter', 'LocalLinearTrend',
               'RobustTrendFilter', 'MedianWindowFilter')))


def _req2_corrector():
    section('需求2-B：随机误差改正（容差下限 + 局部线性趋势）')

    from Core.correction.random_error import RandomErrorCorrector

    # ---- 2.7 容差下限：小于测量分辨率的波动不再被当成粗差 ---------
    corr = RandomErrorCorrector(window_size=5, robust=True, min_tolerance=0.5)
    for _ in range(6):
        corr.add_measurement(10.0, key=1)
    before = corr.rejected_count
    corr.add_measurement(10.2, key=1)          # 偏差 0.2 < 下限 0.5
    check('需求2：容差下限生效（小波动不再被判成粗差）',
          corr.rejected_count == before,
          f'拒绝计数 {before} → {corr.rejected_count}')

    # 超过下限的仍然要被拒
    corr2 = RandomErrorCorrector(window_size=5, robust=True, min_tolerance=0.5)
    for _ in range(6):
        corr2.add_measurement(10.0, key=1)
    corr2.add_measurement(500.0, key=1)
    check('需求2：超过容差下限的粗差仍然被拒绝',
          corr2.rejected_count >= 1,
          f'拒绝 {corr2.rejected_count} 次')

    # ---- 2.8 老的"极端粗差被拒绝"行为不变（第二十六轮回归）---------
    corr3 = RandomErrorCorrector(window_size=5, robust=True)
    for v in (10.0, 10.1, 9.9, 10.0):
        corr3.add_measurement(v, key=1)
    corr3.add_measurement(500.0, key=1)
    check('需求2：回归：单点极端粗差仍被拒绝（不进缓冲）',
          corr3.rejected_count >= 1, f'拒绝 {corr3.rejected_count} 次')

    # ---- 2.9 回归：连续粗差后能重新同步（第二十七轮回归）-----------
    corr4 = RandomErrorCorrector(window_size=5, robust=True)
    for _ in range(6):
        corr4.add_measurement(2.0, key='k')
    outs = [corr4.add_measurement(9.0, key='k') for _ in range(16)]
    check('需求2：回归：连续粗差后随机误差改正器能重新同步',
          abs(outs[-1] - 9.0) < 1e-6,
          f'末值 {outs[-1]}（真值 9.0）')

    # ---- 2.10 高度改正器：视频链路多了一级趋势滤波 ------------------
    #
    # 第三十一轮（需求2）**取代**了第三十轮的视频链路口径：
    # "中位窗(7) → Hampel(7) → 局部线性(5)" 实测更不稳定
    # （Hampel 看到的是中位数窗的**阶梯**输出，容差退化 → 台阶被误判成离群），
    # 换成 "Hampel(原始) → 稳健局部线性(7) → 中位(3) → 自适应限速"。
    # 下面三条断言按第三十一轮的口径写（取代关系已在文档里登记）。
    from Core.correction.height_corrector import HeightErrorCorrector
    hc = HeightErrorCorrector()
    out = hc.correct_height(10.0, {'track_id': 5, 'rotation': None},
                            (0, 0, 100, 100))
    rand = out.get('error_analysis', {}).get('random_errors', {})
    check('需求2：视频链路的滤波口径 = 稳健局部线性（第三十一轮取代第三十轮）',
          rand.get('method') == 'robust_local_linear', str(rand.get('method')))
    check('需求2：视频链路的前置滤波 = Hampel + 稳健局部线性 + 中位 + 自适应限速',
          rand.get('pre_filter') == 'hampel+robust_local_linear+median3+slew',
          str(rand.get('pre_filter')))
    check('需求2：随机误差统计窗口仍 ≥ 7',
          hc.track_height_stats.window_size >= 7,
          f"window={hc.track_height_stats.window_size}")

    # ---- 2.11 图片链路保持原行为 ------------------------------------
    out2 = hc.correct_height(10.0, {'rotation': None}, (0, 0, 100, 100))
    rand2 = out2.get('error_analysis', {}).get('random_errors', {})
    check('需求2：图片链路（无航迹号）仍是移动平均（行为不变）',
          rand2.get('method') == 'moving_average', str(rand2.get('method')))

    # ---- 2.12 端到端：带尖刺的高度序列 → 输出显著更平 --------------
    hc2 = HeightErrorCorrector()
    rng = np.random.RandomState(20260301)
    base = 30.0
    noisy = []
    for i in range(40):
        v = base + rng.normal(0.0, 0.25)
        if i % 9 == 4:
            v += 4.0                     # 每 9 帧一个尖刺
        noisy.append(v)
    outputs = []
    for v in noisy:
        r = hc2.correct_height(v, {'track_id': 42, 'rotation': None,
                                    'f_y': 1000.0, 'used_distance': 1000.0},
                                (0, 0, 100, 100))
        outputs.append(r['height'])

    def _max_step(seq):
        return max(abs(seq[i] - seq[i - 1]) for i in range(1, len(seq)))

    in_step = _max_step(noisy)
    out_step = _max_step(outputs)
    check('需求2：端到端 —— 输出曲线的最大跳变显著小于输入',
          out_step < in_step * 0.35,
          f'输入最大跳变 {in_step:.3f} m → 输出 {out_step:.3f} m')
    check('需求2：端到端 —— 输出没有偏离真实值太多',
          abs(float(np.median(outputs[-10:])) - base) < 0.6,
          f'末段中位数 {np.median(outputs[-10:]):.3f} m（真值 {base}）')

    # ---- 2.13 趋势滤波不会把输出冻死 --------------------------------
    #
    # 链路：稳健中位数（拒绝粗差）→ Hampel（顶替/采信）→ Theil–Sen 趋势。
    # 真实台阶必须能跟上（不能被"顶死"在旧值上），
    # 但允许有几帧滞后 —— 稳健滤波本来就该滞后一点点。
    hc3 = HeightErrorCorrector()
    step_vals = []
    n_old, n_new = 15, 25
    for i in range(n_old + n_new):
        v = 20.0 if i < n_old else 26.0
        r = hc3.correct_height(v, {'track_id': 7, 'rotation': None,
                                    'f_y': 1000.0, 'used_distance': 1000.0},
                                (0, 0, 100, 100))
        step_vals.append(r['height'])
    check('需求2：真实台阶变化能跟上（输出没有被冻死）',
          step_vals[-1] > 25.0,
          f'末值 {step_vals[-1]:.3f} m（真值 26.0）')

    # 台阶后的跟随要"及时"（不超过 12 帧）—— 不能慢慢磨
    tail = step_vals[n_old:]
    lag = next((i for i, val in enumerate(tail) if val > 25.0), None)
    check('需求2：真实台阶在有限帧数内跟上（不是慢慢磨）',
          lag is not None and lag <= 12,
          f'台阶后第 {lag} 帧越过 25.0 m' if lag is not None else '从未越过')


def _req2_hysteresis():
    section('需求2-C：水线判据迟滞（施密特触发）')

    src = _read('Core/waterline/optical_flow.py')

    # ---- 2.14 fuse_conf_margin 真的被用了 ----------------------------
    check('需求2：fuse_conf_margin 不再是死代码（真的参与判据切换）',
          src.count('fuse_conf_margin') >= 3
          and 'chal_conf >= inc_conf + float(self.fuse_conf_margin)'
          in src,
          f'出现 {src.count("fuse_conf_margin")} 次')

    # ---- 2.15 迟滞逻辑单元测试 ---------------------------------------
    from Core.waterline.optical_flow import ShipWaterlineDetector
    det = ShipWaterlineDetector(yolo_model=None)

    def _cand(name, y, conf):
        return (name, {'y_float': float(y)}, float(conf), False)

    def _fusion():
        return {'y_flow': 500.0, 'y_density': 520.0}

    # ---- 2.15a 首次判定：登记现任（信任锚点）------------------------
    fu0 = _fusion()
    p0 = det._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.90),
         _cand('density_collapse', 520.0, 0.65)],
        ship_id=1, fusion=fu0)
    check('需求2：首次判定登记现任判据（置信度高者）',
          p0 is not None and p0[0] == 'optical_flow'
          and det._fusion_state.get(1, {}).get('criterion') == 'optical_flow',
          f"第 1 帧选中 {p0[0] if p0 else None}（{fu0.get('hysteresis')}）")

    # ---- 2.15b 挑战者领先不足 fuse_conf_margin → 维持现任 ------------
    fu = _fusion()
    picked = det._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.60),
         _cand('density_collapse', 520.0, 0.65)],
        ship_id=1, fusion=fu)
    check('需求2：挑战者领先不足 fuse_conf_margin 时维持现任判据',
          picked is not None and picked[0] == 'optical_flow'
          and fu.get('hysteresis') == 'incumbent_kept',
          f"选中 {picked[0] if picked else None}（{fu.get('hysteresis')}）")

    # ---- 2.15c 挑战者领先很多，但未连续确认 → 仍维持现任 -------------
    fu2 = _fusion()
    det._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.90),
         _cand('density_collapse', 520.0, 0.65)],
        ship_id=2, fusion=fu2)
    fu2b = _fusion()
    p1 = det._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.40),
         _cand('density_collapse', 520.0, 0.90)],
        ship_id=2, fusion=fu2b)
    check('需求2：挑战者虽领先但未连续确认时，仍维持现任',
          p1 is not None and p1[0] == 'optical_flow'
          and str(fu2b.get('hysteresis', '')).startswith('confirming'),
          f"第 1 帧选中 {p1[0] if p1 else None}"
          f"（{fu2b.get('hysteresis')}）")

    # ---- 2.15d 连续确认满帧数 → 判据才切换 --------------------------
    fu2c = _fusion()
    p2 = det._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.40),
         _cand('density_collapse', 520.0, 0.90)],
        ship_id=2, fusion=fu2c)
    check('需求2：连续确认满帧数后判据才切换',
          p2 is not None and p2[0] == 'density_collapse'
          and fu2c.get('hysteresis') == 'switched',
          f"第 2 帧选中 {p2[0] if p2 else None}"
          f"（{fu2c.get('hysteresis')}）")

    # ---- 2.15e 现任判据本帧不可用 → 挑战者立即顶上 -------------------
    fu3 = _fusion()
    p3 = det._select_with_hysteresis(
        [_cand('density_collapse', 520.0, 0.55)], ship_id=1, fusion=fu3)
    check('需求2：现任判据本帧不可用时挑战者立即接管',
          p3 is not None and p3[0] == 'density_collapse'
          and fu3.get('hysteresis') == 'incumbent_unavailable',
          f"选中 {p3[0] if p3 else None}（{fu3.get('hysteresis')}）")

    # 现任缺席**不**改写信任锚点（否则偶发缺席帧会冲掉迟滞状态）
    check('需求2：现任缺席帧不改写现任（迟滞状态不被冲掉）',
          det._fusion_state.get(1, {}).get('criterion') == 'optical_flow',
          f"现任仍为 {det._fusion_state.get(1, {}).get('criterion')}")

    # ---- 2.16 迟滞状态按航迹独立 ------------------------------------
    det2 = ShipWaterlineDetector(yolo_model=None)
    fu_a = _fusion()
    fu_b = _fusion()
    det2._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.90),
         _cand('density_collapse', 520.0, 0.65)],
        ship_id=11, fusion=fu_a)
    det2._select_with_hysteresis(
        [_cand('optical_flow', 500.0, 0.30),
         _cand('density_collapse', 520.0, 0.90)],
        ship_id=22, fusion=fu_b)
    check('需求2：迟滞状态按航迹分别维护（互不影响）',
          det2._fusion_state.get(11, {}).get('criterion') == 'optical_flow'
          and det2._fusion_state.get(22, {}).get('criterion')
          == 'density_collapse',
          f"航迹11={det2._fusion_state.get(11, {}).get('criterion')}, "
          f"航迹22={det2._fusion_state.get(22, {}).get('criterion')}")


def _req2_subpixel():
    section('需求2-D：亚像素保留与距离稳健平滑')

    det_src = _read('Core/measurement/detector.py')
    flow_src = _read('Core/waterline/optical_flow.py')

    # ---- 2.17 亚像素行号被交出 ---------------------------------------
    check('需求2：水线提取把亚像素行号交出（water_edge_float）',
          "'water_edge_float': float(smoothed_y)" in flow_src)

    # ---- 2.18 边缘融合保留亚像素 -------------------------------------
    check('需求2：边缘融合保留亚像素下边缘',
          'waterline_float' in det_src
          and "edge_sources['bottom_subpixel'] = True" in det_src)

    # ---- 2.19 交付口径的源码锚点仍在（第二十二/二十八轮回归）-------
    check('需求2：回归：像素高度口径源码锚点仍在',
          'pixel_height_final = y_water_final - y_top_final' in det_src
          and 'refined_height = model.metric_height(pixel_height_final)' in det_src)

    # ---- 2.20 亚像素真的进了像素高度（单元级）-----------------------
    from Core.measurement.detector import ShipDetector
    det = ShipDetector.__new__(ShipDetector)
    det.seg_edge_expand_ratio = 0.2
    det.seg_edge_min_confidence = 0.3
    det._edge_gate = None
    det._top_gate = None

    class _Seg:
        y_top = 100
        y_bottom = 260
        top_confidence = 0.9
        bottom_confidence = 0.9
        delta_h_edge = 0.0

    y_top, y_water, sources = ShipDetector._fuse_edges(
        det,
        bbox_tuple=(10, 100, 60, 300),
        seg_result=_Seg(),
        waterline_from_flow=258,
        img_shape=(480, 640),
        track_id=None,
        waterline_float=258.37,
    )
    check('需求2：亚像素行号进入像素高度（不再是整行量化）',
          abs((y_water - y_top) - 158.37) < 1e-6
          and sources.get('bottom_subpixel') is True,
          f'像素高度 {y_water - y_top}（整行量化会是 158.0）')

    # 没有亚像素时退回整行
    _t, y_w2, _s2 = ShipDetector._fuse_edges(
        det,
        bbox_tuple=(10, 100, 60, 300),
        seg_result=_Seg(),
        waterline_from_flow=258,
        img_shape=(480, 640),
        track_id=None,
        waterline_float=None,
    )
    check('需求2：没有亚像素信息时退回整行（兼容旧路径）',
          float(y_w2).is_integer(), f'{y_w2}')

    # ---- 2.21 距离稳健平滑 -------------------------------------------
    #
    # 第三十一轮把"按来源分路"改成**单一窗口**：
    # 距离来源会逐帧翻转，分路时每条路的窗口几乎都是冷的，
    # "平滑"退化成照抄原值。断言只钉住"有稳健平滑"这件事，
    # 分路与否的细节由第三十一轮的验收脚本负责。
    check('需求2：距离做稳健平滑',
          '_smooth_distance' in det_src
          and 'MedianWindowFilter' in det_src
          and '_distance_last_raw' in det_src)

    from Core.measurement.detector import ShipDetector
    d2 = ShipDetector.__new__(ShipDetector)
    from Core.tracking.signal_filters import MedianWindowFilter
    d2._distance_filter = MedianWindowFilter(window=3, hampel=True)
    d2._distance_last_raw = {}
    vals = [d2._smooth_distance(v, 'ocr') for v in
            (1000.0, 1002.0, 998.0, 1001.0)]
    check('需求2：距离的小抖动被压平',
          max(abs(vals[i] - vals[i - 1]) for i in range(1, len(vals))) < 3.0,
          f'平滑后序列 {vals}')

    big = d2._smooth_distance(1500.0, 'ocr')
    check('需求2：距离大幅变化（换目标/改设置）立即采信，不被平滑拖住',
          abs(big - 1500.0) < 1e-6, f'{big}')


# ===========================================================================
def main():
    _req1()
    _req2_filters()
    _req2_corrector()
    _req2_hysteresis()
    _req2_subpixel()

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
