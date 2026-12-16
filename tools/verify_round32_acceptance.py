# tools/verify_round32_acceptance.py
"""
第三十二轮验收脚本：逐条核对，不做简化实现。

本轮需求（用户原话）：

  "高度计算还是需要再优化，而且Farneback方法在刚开始检测时还会存在
   高度计算偏高（仅有水线检测时也偏高）；需要再优化高度处理时稳定性以及精度；
   一定要优化"

参考数据：
  视频  test_example_data/413289060示例数据片段1.mp4
  AIS   test_example_data/413289060示例数据.csv
  MMSI  413289060

本轮三条主线：

  需求1  **Farneback 判据本身是错的**（方向反了），必须重写。
         旧判据拿"行内离散度 IQR"当湍动度，指望"船体相干 → 水面湍动"。
         实测这条船的成像恰好相反：船体是**无纹理暗区**，Farneback 在那一带
         基本是噪声（IQR ≈ 0.19 px）；水面有浪纹，光流反而算得更准
         （IQR ≈ 0.03 px）。于是旧前提几乎从不成立 ——
         实测**相邻帧命中率只有 0.8%**，光流判据等于没在工作；
         偶尔成立时落点又比真水线**低 4~10 px**（画面更靠下 = 船更高），
         这正是"Farneback 导致高度偏高"的机制。
         新判据改看"**整行相对相机的垂直位移**"：船体是刚体，整块随相机
         一起动（残差 ≈ 0）；水面被浪推着动（残差明显偏离 0）。
         阈值取**船体参考带**的稳健水平再除以系数 → 随帧间运动量自动缩放。

  需求2  **融合阶段不得让高度偏高**。
         即使单判据偶尔偏差，融合结果只要密度判据可信，
         就不允许比它更低（更低 = 船更高），最多低 fuse_max_downward_px 像素，
         并在 fusion 里如实记录夹紧事实。

  需求3  **"刚开始检测"不得偏高**。
         卡尔曼的第一次测量原本原样成为初始位置（不做平滑），
         而第一帧恰恰最不稳（刚建轨、框还在收敛、判据刚起效）。
         现在先攒够 kalman_warmup_samples 个测量，用**中位数**作为初始位置。

实测口径：
  · 端到端链路按 **1 Hz** 走（与界面一致：detect_hz=1），
    每 30 帧一次检测；上一检测帧即光流判据的"上一帧"（生产口径）。
  · 光流判据的**相邻帧**表现另测一遍（上一帧 = 紧邻的一帧）。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round32_acceptance.py

    附加参数：
        --det-count N   端到端检测帧数（默认 40，约 40 秒视频）
        --flow-count N  相邻帧光流比对的样本数（默认 40）
"""
import argparse
import io
import os
import sys
import time
from collections import deque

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


MMSI = '413289060'
VIDEO = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
CSV = os.path.join(ROOT, 'test_example_data', '413289060示例数据.csv')

# ---------------------------------------------------------------------------
# 改造前（第三十二轮开工时）用同一套脚本、同一份素材量出来的基线
# ---------------------------------------------------------------------------
OLD_FLOW_HIT_ADJACENT = 0.008      # 旧光流判据相邻帧命中率（1/120）
OLD_FLOW_BIAS_5F = +4.16           # 旧光流落点偏差（5 帧间隔，正 = 更靠下 = 船更高）
OLD_FLOW_BIAS_WORST = +10.2        # 旧光流最坏单帧落点偏差
OLD_START_BIAS_PX = +3.17          # 旧光流在"刚开始"区段的落点偏差
OLD_HEIGHT_STD = 0.500             # 改造前全视频高度序列标准差（m）
OLD_FLOW_PARTICIPATED = 52         # 改造前 475 采样帧中光流参与的帧数
OLD_TOTAL_SAMPLED = 475


# ===========================================================================
# 需求 1：Farneback 判据重写
# ===========================================================================
def _flow_method_body(src):
    """截出 detect_waterline_by_flow 的函数体。"""
    start = src.find('def detect_waterline_by_flow')
    if start < 0:
        return ''
    nxt = src.find('\n    def ', start + 10)
    return src[start: nxt if nxt > 0 else len(src)]


def _req1_code():
    section('需求1-A：光流判据的实现结构（不再是 IQR 湍动度）')

    from Core.waterline.optical_flow import ShipWaterlineDetector

    from Core.utils.app_paths import find_model_file

    src = _read('Core/waterline/optical_flow.py')
    body = _flow_method_body(src)
    det = ShipWaterlineDetector(find_model_file('best.pt'))

    # ---- 1.1 新判据的核心量是"整行相对相机的垂直位移" ----------------
    check('需求1：判据用「整行相对相机的垂直位移」(coh = |row_med − camera_vy|)',
          'coh = np.abs(row_med - camera_vy)' in src,
          '刚体相干 → 自由水面')
    check('需求1：行中位数取自垂直位移场 row_med = median(vy, axis=1)',
          'row_med = np.median(vy, axis=1)' in src)
    check('需求1：相机全局垂直运动取自船体带的中位数',
          'camera_vy = float(np.median(band))' in src)

    # ---- 1.2 旧判据（IQR 湍动度）不再参与判定 -------------------------
    check('需求1：旧的「行内离散度」不再作为判据量（函数体内无 turbulence）',
          'turbulence' not in body)
    check('需求1：函数体内不再出现 q75/q25 四分位离散度',
          'q75' not in body and 'q25' not in body)

    # ---- 1.3 阈值随帧间运动量自动缩放 ---------------------------------
    check('需求1：阈值 = 船体参考带稳健水平 / 系数（自动缩放）',
          'thr = max(base / max(float(self.flow_coh_k), 1e-3)' in src
          and 'base = float(np.percentile(ref, int(self.flow_coh_pct)))' in src)

    # ---- 1.4 参数落位 --------------------------------------------------
    check('需求1：flow_coh_k 在 2.0~3.0 之间（实测偏差最小区间）',
          2.0 <= det.flow_coh_k <= 3.0, f'k={det.flow_coh_k}')
    check('需求1：flow_coh_pct = 85（船体参考带稳健水平）',
          det.flow_coh_pct == 85, f'pct={det.flow_coh_pct}')
    check('需求1：flow_ref_margin_px = 20（参考带下沿距框底）',
          det.flow_ref_margin_px == 20, f'{det.flow_ref_margin_px} px')
    check('需求1：flow_coh_sustain = 3（偏离必须持续的行数）',
          det.flow_coh_sustain == 3, f'{det.flow_coh_sustain} 行')
    check('需求1：flow_coh_floor > 0（相对位移的绝对下限）',
          det.flow_coh_floor > 0.0, f'{det.flow_coh_floor} px')

    # ---- 1.5 不做亚像素插值（实测插值更差）----------------------------
    check('需求1：落点不插值到亚像素（实测插值反而 MAE 变大）',
          'subpixel' not in body and 'np.interp' not in body)

    # ---- 1.6 判据结果里带相机位移，供帧间运动补偿复用 ------------------
    check('需求1：结果里保留 camera_vy（供帧间运动补偿复用）',
          "'camera_vy': camera_vy" in body)


def _req1_measure(samples):
    section('需求1-B：真实视频实测（光流判据 vs 密度判据）')

    adj = [s for s in samples if s['yf_adj'] is not None]
    if not adj:
        check('需求1：相邻帧光流命中率（实测）', False, '一次都没命中')
        return
    hit_adj = len(adj) / max(len(samples), 1)
    d_adj = np.array([s['yf_adj'] - s['yd'] for s in adj
                      if s['yd'] is not None], dtype=np.float64)
    print(f'  [实测] 相邻帧 {len(samples)} 帧，光流命中 {len(adj)} 帧'
          f'（{hit_adj:.0%}）；落点偏差 均值 {d_adj.mean():+.2f} px / '
          f'标准差 {d_adj.std():.2f} px')

    check(f'需求1：相邻帧光流命中率 ≥ 60%（改造前实测 '
          f'{OLD_FLOW_HIT_ADJACENT:.1%}）',
          hit_adj >= 0.60, f'实测 {hit_adj:.0%}')
    check('需求1：相邻帧光流落点平均偏差 ≤ 2 px（不再系统性偏低）',
          abs(float(d_adj.mean())) <= 2.0, f'{d_adj.mean():+.2f} px')
    check('需求1：相邻帧光流落点标准差 ≤ 4 px（落点稳定）',
          float(d_adj.std()) <= 4.0, f'{d_adj.std():.2f} px')
    check(f'需求1：最坏单帧落点偏差 ≤ 10 px（改造前最坏 '
          f'{OLD_FLOW_BIAS_WORST:+.1f} px，且是**系统性**偏移）',
          float(np.abs(d_adj).max()) <= 10.0,
          f'最坏 {np.abs(d_adj).max():.2f} px')
    check('需求1：落点偏差的**正向尾部**（偏低 = 高度偏高）≤ 9 px',
          float(d_adj.max()) <= 9.0, f'{d_adj.max():+.2f} px')

    # ---- 生产帧间隔（30 帧）下的表现 -----------------------------------
    prod = [s for s in samples if s['yf_30'] is not None
            and s['yd'] is not None]
    if prod:
        d30 = np.array([s['yf_30'] - s['yd'] for s in prod], dtype=np.float64)
        hit30 = len(prod) / max(len(samples), 1)
        print(f'  [实测] 生产间隔（30 帧）命中 {len(prod)} 帧（{hit30:.0%}）；'
              f'落点偏差 {d30.mean():+.2f} px')
        check('需求1：生产帧间隔光流命中率 ≥ 60%',
              hit30 >= 0.60, f'{hit30:.0%}')
        check('需求1：生产帧间隔落点偏差 |bias| ≤ 3 px',
              abs(float(d30.mean())) <= 3.0, f'{d30.mean():+.2f} px')
        check('需求1：生产帧间隔下光流落点**不系统性地落在密度水线之下**'
              '（落得更靠下 = 船更高 = 高度偏高）',
              float(d30.mean()) <= 1.0,
              f'{d30.mean():+.2f} px（改造前 {OLD_FLOW_BIAS_5F:+.2f} px）')


def _req1_start(samples):
    section('需求1-C：刚开始检测区段（用户反馈"偏高"的部位）')

    head = samples[:max(3, len(samples) // 5)]
    seg = [s for s in head if s['yf_adj'] is not None and s['yd'] is not None]
    if not seg:
        check('需求1：开头区段的光流落点偏差', False, '样本不足')
        return
    d = np.array([s['yf_adj'] - s['yd'] for s in seg], dtype=np.float64)
    print(f'  [实测] 开头 {len(seg)} 个样本：光流落点偏差 {d.mean():+.2f} px '
          f'（正 = 水线判得更低 = 船更高）')
    check(f'需求1：开头区段光流落点偏差 ≤ +1.5 px'
          f'（改造前 {OLD_START_BIAS_PX:+.2f} px）',
          float(d.mean()) <= 1.5, f'{d.mean():+.2f} px')


# ===========================================================================
# 需求 2：融合阶段防偏高
# ===========================================================================
def _req2_code():
    section('需求2-A：融合阶段的防偏高硬约束')

    from Core.waterline.optical_flow import ShipWaterlineDetector

    from Core.utils.app_paths import find_model_file

    src = _read('Core/waterline/optical_flow.py')
    det = ShipWaterlineDetector(find_model_file('best.pt'))

    check('需求2：融合里存在"不得比密度水线更低"的夹紧',
          'downward_clamped' in src and 'fuse_max_downward_px' in src)
    check('需求2：夹紧量有上限（fuse_max_downward_px = 2 px）',
          det.fuse_max_downward_px == 2.0, f'{det.fuse_max_downward_px} px')
    check('需求2：密度判据的信任门槛有下限（fuse_density_trust_conf = 0.5）',
          det.fuse_density_trust_conf == 0.5, f'{det.fuse_density_trust_conf}')
    check('需求2：夹紧事实如实记录（downward_clamped / clamp_from / clamp_to）',
          all(k in src for k in ("'downward_clamped'", "'clamp_from'", "'clamp_to'")))


def _req2_clamp_functional():
    """功能性验证：把光流判据打桩成"明显偏低"，确认夹紧真的生效。"""
    section('需求2-C：夹紧的功能性验证（打桩）')

    import numpy as np
    from Core.utils.app_paths import find_model_file
    from Core.waterline.optical_flow import ShipWaterlineDetector

    det = ShipWaterlineDetector(find_model_file('best.pt'))
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    roi = (600, 500, 1000, 560)

    def fake_flow(prev_gray, curr_gray, search_roi, frame_width=None,
                  prior_row=None, anchor_row=None):
        return {'y': 900, 'y_float': 900.0, 'confidence': 0.9,
                'line': (0, 900, 100, 900), 'method': 'optical_flow',
                'camera_vy': 0.0, 'profile': {}, 'roi': search_roi,
                'roi_width': 100}

    def fake_density(roi_frame, search_roi, frame_width, prior_row=None):
        return {'y': 800, 'y_float': 800.0, 'confidence': 0.9,
                'line': (0, 800, 100, 800), 'method': 'density_collapse',
                'profile': {}, 'roi': search_roi, 'roi_width': 100}

    det.detect_waterline_by_flow = fake_flow
    det.detect_waterline_detailed = fake_density

    res = det.detect_waterline_fused(frame, roi, prev_frame=frame,
                                     frame_width=1920, anchor_bottom=520,
                                     ship_id=None)
    fus = (res or {}).get('fusion') or {}
    y = float(fus.get('y_final') or (res or {}).get('y_float') or -1)
    print(f'  [打桩] 光流落点 900 / 密度落点 800 → 融合落点 {y:.1f}，'
          f'夹紧标记 {fus.get("downward_clamped")}')
    check('需求2：光流落点远低于密度水线时，融合落点被夹到 密度+2 px',
          abs(y - 802.0) <= 1e-6, f'{y:.1f} px')
    check('需求2：夹紧被如实标记（downward_clamped = True）',
          bool(fus.get('downward_clamped')) is True)
    check('需求2：夹紧来源与去向被如实记录',
          fus.get('clamp_from') is not None and fus.get('clamp_to') is not None,
          f'{fus.get("clamp_from")} → {fus.get("clamp_to")}')


def _req3_warmup_functional():
    """功能性验证：卡尔曼预热期间输出的是中位数，不是原始值。"""
    section('需求3-C：预热的功能性验证（打桩）')

    from Core.utils.app_paths import find_model_file
    from Core.waterline.optical_flow import ShipEdgeExtractor

    ext = ShipEdgeExtractor(use_optical_flow=False)
    ext.model = None
    # 用一个假的 YOLO 结果集跑不通，这里直接调卡尔曼入口
    ext.kalman_warmup_samples = 3

    out = []
    for v in (100.0, 130.0, 110.0, 112.0):
        out.append(float(ext._apply_kalman_filter(7, v, confidence=0.9,
                                                  distance=1000.0)))
    print(f'  [打桩] 连续输入 100 / 130 / 110 / 112 → 输出 '
          f'{[round(o, 2) for o in out]}')
    check('需求3：第 1 帧输出原始值（还没有可取中位数的样本）',
          abs(out[0] - 100.0) <= 1e-6, f'{out[0]:.2f}')
    check('需求3：第 2 帧输出前两个样本的中位数（不是原始值 130）',
          abs(out[1] - 115.0) <= 1e-6, f'{out[1]:.2f}')
    check('需求3：第 3 帧用三个样本的中位数作为初始位置',
          abs(out[2] - 110.0) <= 1e-6, f'{out[2]:.2f}')
    check('需求3：预热结束后卡尔曼接手（输出随测量平滑变化）',
          out[3] != out[2], f'{out[2]:.2f} → {out[3]:.2f}')


def _req2_measure(series):
    section('需求2-B：真实视频实测（融合结果 vs 密度水线）')

    # ---- 夹紧事实的记账 -----------------------------------------------
    clamped = [r for r in series if r['clamped']]
    bad = [r for r in clamped
           if r['yd'] is None or r['clamp_to'] is None
           or abs(float(r['clamp_to']) - (float(r['yd']) + 2.0)) > 1e-6]
    check('需求2：被夹紧的帧如实记录 clamp_to = 密度水线 + 2 px',
          len(bad) == 0, f'夹紧 {len(clamped)} 帧，异常 {len(bad)} 帧')
    if clamped:
        print('  [实测] 夹紧明细：' + '; '.join(
            f'f{r["frame"]} {r["clamp_from"]:.1f}→{r["clamp_to"]:.1f}'
            for r in clamped[:5]))

    # ---- 融合结果：密度判据可信时，绝不允许比它低超过 2 px -------------
    #
    # （水线落得更靠下 = 像素高度更大 = "高度偏高"。）
    # y_final 是**融合（含夹紧）之后**的落点，不是后续时序滤波的结果。
    trusted = [r for r in series
               if r['yd'] is not None and (r['cd'] or 0.0) >= 0.5
               and r['y_final'] is not None]
    if trusted:
        d = np.array([float(r['y_final']) - float(r['yd']) for r in trusted])
        print(f'  [实测] 可信密度帧 {len(trusted)} 帧：融合落点 − 密度水线 '
              f'均值 {d.mean():+.2f} px / 最大 {d.max():+.2f} px')
        check('需求2：密度判据可信时，融合落点不低于密度水线 2 px 以上'
              '（= 不得把高度抬高）',
              float(d.max()) <= 2.0 + 1e-6, f'{d.max():+.2f} px')
    else:
        check('需求2：密度判据可信时，融合落点不低于密度水线 2 px 以上',
              False, '没有可信密度样本')

    # ---- 原始光流落点越界的帧数 ----------------------------------------
    #
    # 光流原始落点偶尔会跑到密度水线下方 2 px 以外。
    # 融合有两条消化路径：
    #   ① 两者一致 → 加权平均，落点自然被拉回；
    #   ② 直接采用光流 → 必须被夹紧（downward_clamped）。
    over_raw = [r for r in series
                if r['yf'] is not None and r['yd'] is not None
                and (float(r['yf']) - float(r['yd'])) > 2.0
                and (r['cd'] or 0.0) >= 0.5]
    flow_chosen = [r for r in over_raw if r['fm'] == 'optical_flow']
    check('需求2：直接采用光流落点且越界 2 px 的帧，必须被夹紧',
          all(r['clamped'] for r in flow_chosen),
          f'原始越界 {len(over_raw)} 帧（其中直接采用光流 {len(flow_chosen)} 帧，'
          f'已夹紧 {sum(1 for r in flow_chosen if r["clamped"])} 帧）')
    check('需求2：融合里如实记录夹紧后的最终落点 y_final',
          all(r['y_final'] is not None for r in series),
          f'{len(series)} 帧')

    # ---- 全部帧的融合−密度（只作报告，密度不可信时不做硬性要求）-------
    fus = [r for r in series
           if r['y_water_f'] is not None and r['yd'] is not None]
    if fus:
        d = np.array([float(r['y_water_f']) - float(r['yd']) for r in fus])
        print(f'  [实测] 全部帧 融合水线 − 密度水线：均值 {d.mean():+.2f} px / '
              f'最大 {d.max():+.2f} px（{len(fus)} 帧）')


# ===========================================================================
# 需求 3：高度稳定性与精度
# ===========================================================================
def _req3_code():
    section('需求3-A：卡尔曼预热（"刚开始检测"不得偏高）')

    src = _read('Core/waterline/optical_flow.py')

    check('需求3：存在预热采样数配置（kalman_warmup_samples）',
          'kalman_warmup_samples' in src)
    check('需求3：预热期间用中位数顶替原始测量',
          'np.median(list(warm))' in src
          and 'return median' in src,
          '预热分支返回已攒样本的中位数')
    check('需求3：预热缓冲在重置时被清空（不会沿用上一段检测的样本）',
          'self.kalman_warmup.clear()' in src)
    check('需求3：预热缓冲随航迹回收（不泄漏）',
          'self.kalman_warmup.pop(sid, None)' in src)


def _req3_measure(series):
    section('需求3-B：真实视频实测（高度稳定性与精度）')

    if not series:
        check('需求3：端到端高度序列（未取到检测结果）', False)
        return

    hs = np.array([r['height'] for r in series
                   if r['height'] is not None and np.isfinite(r['height'])],
                  dtype=np.float64)
    check('需求3：端到端高度序列全部有限（无 NaN / None）',
          len(hs) == len(series) and hs.size > 0,
          f'{hs.size}/{len(series)} 帧有效')

    if hs.size < 5:
        check('需求3：高度序列样本量足够（≥5）', False, f'{hs.size}')
        return

    med = float(np.median(hs))
    std = float(hs.std())
    # 去趋势后的抖动：把序列减去线性趋势（高度本身随距离缓变，
    # 那不是"不稳定"，要去掉），剩下的才是抖动。
    t = np.arange(hs.size, dtype=np.float64)
    if hs.size >= 4:
        k, b = np.polyfit(t, hs, 1)
        resid = hs - (k * t + b)
    else:
        resid = hs - med
    jitter = float(resid.std())
    print(f'  [实测] 高度中位数 {med:.3f} m / 标准差 {std:.3f} m / '
          f'去趋势抖动 {jitter:.3f} m（{hs.size} 帧）')

    check(f'需求3：高度标准差 ≤ 0.60 m（改造前 {OLD_HEIGHT_STD:.3f} m）',
          std <= 0.60, f'{std:.3f} m')
    check('需求3：去趋势后的抖动 ≤ 0.40 m（稳定性）',
          jitter <= 0.40, f'{jitter:.3f} m')

    # ---- 光流参与度：判据真的在工作 -----------------------------------
    participated = sum(1 for r in series if r['yf'] is not None)
    check(f'需求3：光流判据参与融合的比例 ≥ 50%'
          f'（改造前 {OLD_FLOW_PARTICIPATED}/{OLD_TOTAL_SAMPLED} ≈ 11%）',
          participated >= 0.5 * len(series),
          f'{participated}/{len(series)} = '
          f'{participated / max(len(series), 1):.0%}')


# ===========================================================================
# 真实素材测量：一次过视频，同时拿到
#   · 端到端检测结果（1 Hz：框、水线、融合、高度）
#   · 相邻帧 / 30 帧间隔的光流落点
# ===========================================================================
def _measure(det_count, flow_count, video=VIDEO):
    import cv2
    from Core.measurement.detector import ShipDetector
    from Core.distance.integrated_distance_calculator import AISDataReader
    from Core.utils.app_paths import find_model_file
    from Core.utils.timeparse import parse_timestamp_ms
    from Core.waterline.optical_flow import ShipWaterlineDetector, _to_gray

    reader = AISDataReader(CSV)
    reader.load_data()
    detector = ShipDetector(model_path=find_model_file('best.pt'),
                            use_error_correction=True,
                            use_optical_flow=True,
                            use_segmentation=True)
    detector.set_source_context('video', video)

    # 光流判据单独跑一遍（只测判据本身，不牵扯检测框以外的链路）
    wl = ShipWaterlineDetector(find_model_file('best.pt'))

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f'[测量] 视频 {fps:.1f} fps / {total} 帧', flush=True)

    # 灰度环形缓冲：保留最近 31 帧，供"上一帧 / 上一检测帧"两种口径取用
    gray_buf = deque(maxlen=31)
    idx = -1
    first_frame = None
    ocr = None
    series = []
    samples = []

    while True:
        ok, fr = cap.read()
        if not ok:
            break
        idx += 1
        if first_frame is None:
            first_frame = fr.copy()
            ocr = detector._ocr_extract(first_frame, None) or {}
            ts = ocr.get('timestamp')
            base_ms = parse_timestamp_ms(str(ts)) if ts else None
            print(f'[测量] OSD 时间戳 {ts} -> {base_ms}', flush=True)
        gray_buf.append(_to_gray(fr))

        if idx % 30 != 0 or len(series) >= det_count:
            continue

        # ---- 端到端检测（1 Hz 生产口径）--------------------------------
        abs_ms = base_ms + int(idx / fps * 1000) if base_ms else None
        dist = None
        if abs_ms:
            dist, _note = reader.get_interpolated_distance_at_time(
                MMSI, abs_ms, max_time_diff_ms=300000)
        manual = dict(ocr)
        manual['auto_extract'] = False
        manual['laser_distance'] = 0.0
        _img, ships, _params = detector.detect_ships(
            fr, dist, manual_params=manual, distance_source='ais')

        ship = None
        for s in ships:
            if ship is None or (s.bbox[2] - s.bbox[0]) > (ship.bbox[2] - ship.bbox[0]):
                ship = s
        if ship is None:
            continue

        ei = ship.edge_info or {}
        fus = ei.get('waterline_fusion') or {}
        row = {
            'frame': idx,
            'height': ship.height,
            'pixel_height': ship.pixel_height,
            'y_top': ship.y_top,
            'y_water': ship.y_water,
            'y_water_f': ei.get('water_edge_float'),
            'method': ei.get('waterline_method'),
            'yf': fus.get('y_flow'),
            'yd': fus.get('y_density'),
            'cf': fus.get('conf_flow'),
            'cd': fus.get('conf_density'),
            'clamped': fus.get('downward_clamped'),
            'clamp_from': fus.get('clamp_from'),
            'clamp_to': fus.get('clamp_to'),
            'y_final': fus.get('y_final'),
            'fm': fus.get('mode'),
        }
        series.append(row)

        # ---- 光流判据的两种帧间隔 --------------------------------------
        if len(samples) < flow_count and len(gray_buf) >= 31:
            box = tuple(int(v) for v in ship.bbox)
            roi = wl.get_waterline_search_roi(box, fr.shape[:2],
                                              anchor_bottom=box[3])
            cur_g = gray_buf[-1]
            prev_g = gray_buf[-2]
            prev30_g = gray_buf[-31]
            f1 = wl.detect_waterline_by_flow(prev_g, cur_g, roi, fr.shape[1],
                                             prior_row=None, anchor_row=box[3])
            f30 = wl.detect_waterline_by_flow(prev30_g, cur_g, roi, fr.shape[1],
                                              prior_row=None, anchor_row=box[3])
            d = wl.detect_waterline_detailed(fr[roi[1]:roi[3], roi[0]:roi[2]],
                                             roi, fr.shape[1], prior_row=None)
            samples.append({
                'frame': idx,
                'yf_adj': None if f1 is None else float(f1['y_float']),
                'yf_30': None if f30 is None else float(f30['y_float']),
                'yd': None if d is None else float(d['y_float']),
            })
        if len(series) % 10 == 0:
            print(f'[测量] 已完成 {len(series)} 次检测', flush=True)
    cap.release()
    return series, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--det-count', type=int, default=40)
    ap.add_argument('--flow-count', type=int, default=40)
    ap.add_argument('--video', default=VIDEO, help='同一 MMSI、同一 AIS 文件覆盖的其他测试片段')
    args = ap.parse_args()
    if not os.path.isfile(args.video):
        ap.error(f'找不到视频 {args.video}')

    print('第三十二轮验收：Farneback 判据重写 / 融合防偏高 / 预热防开头偏高')
    print(f'参考视频：{args.video}')
    print(f'参考 AIS ：{CSV}（MMSI {MMSI}）')

    t0 = time.time()
    _req1_code()
    _req2_code()
    _req2_clamp_functional()
    _req3_code()
    _req3_warmup_functional()

    series, samples = _measure(args.det_count, args.flow_count, args.video)

    _req1_measure(samples)
    _req1_start(samples)
    _req2_measure(series)
    _req3_measure(series)

    print(f'\n=== 汇总 ===（耗时 {time.time() - t0:.1f} s）')
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    for f in FAIL:
        print('  FAIL: ' + f)
    return 0 if not FAIL else 1


if __name__ == '__main__':
    sys.exit(main())
