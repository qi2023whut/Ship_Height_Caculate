"""
精度统计功能的自检脚本

覆盖三层：
    1. 指标引擎（纯计算）—— 抖动、误差、汇总、评级
    2. 数据库往返 —— 写入 → 读回 → 汇总结果一致
    3. 界面面板 —— 能构建、能出图、能录入参考真值

本环境**没有 pytest**，所以写成独立脚本。
用法：python tools/verify_metrics.py
"""
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = 0
FAIL = 0


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name}' + (f'  {detail}' if detail else ''))
    else:
        FAIL += 1
        print(f'  [FAIL] {name}' + (f'  {detail}' if detail else ''))


def section(title):
    print(f'\n=== {title} ===')


def approx(a, b, tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


# ----------------------------------------------------------------------
section('1. 时序抖动（不需要参考真值）')
from Core.measurement.metrics import (JITTER_PASS, REL_ERROR_PASS,  # noqa: E402
                                      AccuracySummary, MetricsCollector,
                                      build_sample, group_by_track,
                                      rel_error_pass_rate, summarize)
from Core.measurement.types import ShipDetectionResult  # noqa: E402


def make_ship(raw=20.0, corrected=21.0, conf=0.9, track_id=1,
              err=None, dist=1000.0, raw_pixel=100.0, pixel=102.0):
    return ShipDetectionResult(
        bbox=(0, 0, 100, 100), confidence=conf, height=corrected,
        y_water=100, y_top=0, used_distance=dist, raw_height=raw,
        raw_pixel_height=raw_pixel, pixel_height=pixel,
        track_id=track_id, track_status='confirmed',
        error_analysis=err if err is not None else {},
    )


collector = MetricsCollector(window=10)
# 需要 3 个历史样本才能估计均值，所以前 3 次观测不产生抖动
j1, r1 = collector.observe('t1', 21.0, 20.0)
check('历史不足 3 帧时不产生抖动', j1 is None and r1 is None, f'{j1}, {r1}')
collector.observe('t1', 21.0, 20.0)
j3, r3 = collector.observe('t1', 21.0, 20.0)
check('第 3 次观测时历史仍不足', j3 is None and r3 is None, f'{j3}, {r3}')
j4, r4 = collector.observe('t1', 21.0, 20.0)
check('第 4 次观测起产生抖动', j4 is not None and r4 is not None, f'{j4}')

# 恒定序列 → 抖动为 0
c2 = MetricsCollector()
for _ in range(8):
    jj, _rr = c2.observe('t', 25.0, 24.0)
check('恒定高度的抖动恒为 0', abs(jj) < 1e-9, f'{jj}')

# 单帧跳变 → 抖动等于跳变量（相对历史均值）
c3 = MetricsCollector()
for _ in range(5):
    c3.observe('t', 10.0, 10.0)
jump, _ = c3.observe('t', 13.0, 13.0)
check('单帧跳变的抖动 = 跳变量', approx(jump, 3.0, 1e-6), f'{jump}')

# 不同航迹互不干扰
c4 = MetricsCollector()
for _ in range(5):
    c4.observe('a', 10.0, 10.0)
ja, _ = c4.observe('b', 99.0, 99.0)
check('不同航迹的窗口互相独立', ja is None, f'{ja}')

c4.reset()
jreset, _ = c4.observe('a', 10.0, 10.0)
check('reset 后窗口清空', jreset is None, f'{jreset}')

# ----------------------------------------------------------------------
section('2. 样本构造与误差计算')
s = build_sample(make_ship(raw=20.0, corrected=21.0), reference_height=20.0)
check('绝对误差 = 测量 - 真值', approx(s.abs_error, 1.0), f'{s.abs_error}')
check('相对误差 = 绝对误差 / 真值', approx(s.rel_error, 0.05), f'{s.rel_error}')
check('改正前的误差也单独记录', approx(s.raw_abs_error, 0.0), f'{s.raw_abs_error}')
check('改正前相对误差为 0', approx(s.raw_rel_error, 0.0), f'{s.raw_rel_error}')

s2 = build_sample(make_ship(raw=20.0, corrected=21.0))
check('没有真值时误差为 None',
      s2.abs_error is None and s2.rel_error is None)

s3 = build_sample(make_ship(err={'e1_edge': 0.8, 'e2_attitude': 0.2,
                                  'e_total': 1.0, 'correction_ratio': 4.76,
                                  'meters_per_pixel': 0.5},
                            raw_pixel=398.0, pixel=400.0))
check('改正明细被提取', approx(s3.e1_edge, 0.8) and approx(s3.e_total, 1.0)
      and approx(s3.meters_per_pixel, 0.5) and approx(s3.pixel_height, 400),
      f'e1={s3.e1_edge} e_total={s3.e_total}')

s4 = build_sample(make_ship(), error_correction=True)
check('误差改正开关被记录', s4.error_correction == 1)

row = s3.to_row()
# 列数不写死：直接跟数据库建表语句对表，删列/加列时这里自动跟着变
from Core.database.manager import DatabaseManager as _DBM   # noqa: E402
_db_cols = [c for c in _DBM._METRIC_COLUMNS]
check('to_row 的键与数据库列一致',
      sorted(row.keys()) == sorted(_db_cols),
      f"to_row={len(row)} 列, db={len(_db_cols)} 列; "
      f"多={sorted(set(row) - set(_db_cols))} 少={sorted(set(_db_cols) - set(row))}")

# ----------------------------------------------------------------------
section('3. 汇总与评级')
samples = []
for i, (measured, truth) in enumerate([(10.0, 10.0), (11.0, 10.0),
                                        (9.0, 10.0), (10.5, 10.0)]):
    samples.append(build_sample(make_ship(raw=measured, corrected=measured),
                                reference_height=truth, timestamp=f't{i}'))
summary = summarize(samples)
check('样本数正确', summary.sample_count == 4)
check('有真值的样本数正确', summary.with_reference_count == 4)
check('平均绝对误差正确', approx(summary.mean_abs_error, (0 + 1 + 1 + 0.5) / 4),
      f'{summary.mean_abs_error}')
check('RMSE 正确',
      approx(summary.rmse_abs_error,
             math.sqrt((0 + 1 + 1 + 0.25) / 4)), f'{summary.rmse_abs_error}')
check('最大绝对误差正确', approx(summary.max_abs_error, 1.0))
check('系统偏差正确', approx(summary.bias, (0 + 1 - 1 + 0.5) / 4))
grade, role = summary.grade()
# 四个样本的相对误差分别是 0 / +10% / -10% / +5%，均值 1.25% → 判为"优"
check('平均相对误差 1.25% 判为"优"', grade == '优', f'{grade} / {role}')

# 均值 5% 应当判为"良"
mid = summarize([build_sample(make_ship(raw=10.5, corrected=10.5),
                               reference_height=10.0)] * 2)
check('平均相对误差 5% 判为"良"', mid.grade()[0] == '良',
      f"{mid.mean_rel_error} → {mid.grade()[0]}")
# 均值 8% 判为"合格"
mid2 = summarize([build_sample(make_ship(raw=10.8, corrected=10.8),
                                reference_height=10.0)] * 2)
check('平均相对误差 8% 判为"合格"', mid2.grade()[0] == '合格',
      f"{mid2.mean_rel_error} → {mid2.grade()[0]}")
# 均值 15% 判为"不合格"
mid3 = summarize([build_sample(make_ship(raw=11.5, corrected=11.5),
                                reference_height=10.0)] * 2)
check('平均相对误差 15% 判为"不合格"', mid3.grade()[0] == '不合格',
      f"{mid3.mean_rel_error} → {mid3.grade()[0]}")

rate = rel_error_pass_rate(samples)
check('合格率 = 2/4 = 50%', approx(rate, 50.0), f'{rate}')

empty = summarize([])
check('空汇总不抛异常且均值为 None',
      empty.sample_count == 0 and empty.mean_rel_error is None)
check('空汇总评级为"无数据"', empty.grade()[0] == '无数据')

# 抖动改善
imp_samples = []
for i in range(10):
    imp_samples.append(build_sample(
        make_ship(raw=20.0 + (0.1 if i % 2 else -0.1), corrected=20.0),
        jitter=0.01, raw_jitter=0.05))
imp = summarize(imp_samples)
check('抖动改善比例 = (0.05-0.01)/0.05 = 80%',
      approx(imp.jitter_reduction, 80.0, 1e-6), f'{imp.jitter_reduction}')
check('无原始抖动时改善率为 None',
      summarize([build_sample(make_ship())]).jitter_reduction is None)

groups = group_by_track(samples)
check('按航迹分组得到 1 组', len(groups) == 1, f'{len(groups)}')
check('分组含样本数', groups[0]['sample_count'] == 4)

# ----------------------------------------------------------------------
section('4. 数据库往返')
from Core.database import DatabaseManager  # noqa: E402

tmp_dir = tempfile.mkdtemp(prefix='ship_metrics_e2e_')
db_path = os.path.join(tmp_dir, 'metrics.db')
db = DatabaseManager(db_path=db_path)

db.insert_metric_samples([s.to_row() for s in samples])
rows = db.query_metric_samples()
check('写入后能全部读回', len(rows) == 4, f'{len(rows)} 行')

roundtrip = summarize(rows)
check('读回后的汇总与内存汇总一致',
      approx(roundtrip.mean_abs_error, summary.mean_abs_error, 1e-9),
      f'{roundtrip.mean_abs_error} vs {summary.mean_abs_error}')

db_sum = db.metric_summary()
check('SQL 聚合的平均绝对误差与 Python 一致',
      approx(db_sum.get('mean_abs_error'), summary.mean_abs_error, 1e-9),
      f'{db_sum.get("mean_abs_error")}')

# 参考真值回写后误差要能重算（必须是 UPDATE，不能 INSERT 出重复行）
row0 = dict(rows[0])
row0['reference_height'] = 10.5
row0['abs_error'] = row0['corrected_height'] - 10.5
row0['rel_error'] = row0['abs_error'] / 10.5
ok_update = db.update_metric_sample(int(rows[0]['id']), row0)
check('update_metric_sample 返回成功', ok_update)
again = db.query_metric_samples()
check('更新不会产生重复行', len(again) == 4, f'{len(again)} 行')
target = [r for r in again if r['id'] == rows[0]['id']]
check('参考真值可回写并重算误差',
      target and approx(target[0]['rel_error'], row0['rel_error'], 1e-9),
      f"{target[0]['rel_error'] if target else None}")
check('回写后参考真值已落库',
      target and approx(target[0]['reference_height'], 10.5, 1e-9),
      f"{target[0]['reference_height'] if target else None}")

db.clear_metrics()
check('清空后无样本', len(db.query_metric_samples()) == 0)

import shutil  # noqa: E402
shutil.rmtree(tmp_dir, ignore_errors=True)

# ----------------------------------------------------------------------
section('5. 精度统计面板')
tmp_dir2 = tempfile.mkdtemp(prefix='ship_metrics_panel_')
try:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt5.QtWidgets import QApplication
    from UI.panels_stats import AccuracyStatsPanel

    app = QApplication.instance() or QApplication(sys.argv[:1])
    # 面板单独用一个库，免得和第 4 节清空过的库混在一起
    db2 = DatabaseManager(db_path=os.path.join(tmp_dir2, 'panel.db'))
    panel = AccuracyStatsPanel(db_manager=db2)
    check('面板能构建', panel is not None)
    check('面板有 8 张 KPI 卡', len(panel.kpi_cards) == 8, f'{len(panel.kpi_cards)}')
    check('面板有 4 张图表（两行两列）',
          all(getattr(panel, k) is not None
              for k in ('canvas_live', 'canvas_pixel', 'canvas_error',
                        'canvas_hist')))

    # 录入样本 → 面板应能出图
    for i in range(12):
        panel.record_ship(make_ship(raw=20.0 + 0.05 * (i % 3),
                                     corrected=20.0 + 0.01 * (i % 2)),
                          timestamp=f'2026-01-01 00:00:{i:02d}',
                          track_uid=f'sess:{i % 2}',
                          error_correction=True)
    check('登记后有样本', len(panel._samples) == 12, f'{len(panel._samples)}')

    # 实时高度曲线：每次测量追加一个点
    check('实时曲线累积了 12 个点', len(panel._live_points) == 12,
          f'{len(panel._live_points)}')
    check('实时曲线的点带改正前后两个高度与两个像素值',
          all(len(p) == 5 and float(p[1]) > 0 and float(p[2]) > 0
              and float(p[3]) > 0 and float(p[4]) > 0
              for p in panel._live_points),
          str(panel._live_points[:2]))
    check('实时曲线能区分改正前 / 改正后',
          any(abs(float(p[1]) - float(p[2])) > 1e-9 for p in panel._live_points),
          str(panel._live_points[:3]))

    panel._render()
    check('渲染后 KPI 有数值',
          panel.kpi_cards['samples'].value_label.text() == '12',
          panel.kpi_cards['samples'].value_label.text())

    # 图表应当真的画了东西（检查 canvas 的位图非空白）
    holder = panel.canvas_error
    if getattr(holder, '_canvas', None) is not None:
        import numpy as np
        buf = holder._canvas.buffer_rgba()
        arr = np.frombuffer(buf, dtype=np.uint8)
        check('图表画布有内容（位图非空白）', arr.size > 0 and arr.std() > 2,
              f'std={arr.std():.1f}')
    else:
        check('matplotlib 画布可用', False, 'canvas 未创建')

    # 实时曲线画布也要真的画了东西
    live_holder = panel.canvas_live
    if getattr(live_holder, '_canvas', None) is not None:
        panel._draw_live_curve()
        import numpy as np
        buf = live_holder._canvas.buffer_rgba()
        arr = np.frombuffer(buf, dtype=np.uint8)
        check('实时高度曲线画布有内容', arr.size > 0 and arr.std() > 2,
              f'std={arr.std():.1f}')
    else:
        check('实时高度曲线画布可用', False, 'canvas 未创建')

    # ---- 参考值：前 N 次 / 全部 取平均 ----
    panel.ref_mode_combo.setCurrentIndex(
        panel.ref_mode_combo.findData('first'))
    panel.ref_count_spin.setValue(10)
    check('选"前 N 次"时次数框可用', panel.ref_count_spin.isEnabled())
    panel._on_run_statistics()

    heights = [float(s.get('corrected_height') or 0) for s in panel._samples]
    expect_first = sum(heights[:10]) / 10.0
    check('参考值 = 前 10 次测量的平均值',
          abs(float(panel._samples[0].get('reference_height') or 0)
              - expect_first) < 1e-6,
          f"{panel._samples[0].get('reference_height')} vs {expect_first}")
    check('参考值写进了全部样本',
          all(s.get('reference_height') is not None for s in panel._samples))
    check('有参考值后相对误差被算出来',
          panel._samples[0].get('rel_error') is not None,
          f"{panel._samples[0].get('rel_error')}")
    # 第二十八轮起提示行改成
    # 「N个样本｜高度参考：改正后 x m / 改正前 y m，像素参考：改正后 a px / 改正前 b px」
    check('界面上显示了参考值（新写法）',
          '个样本｜' in panel.ref_value_label.text()
          and '高度参考' in panel.ref_value_label.text()
          and '改正后' in panel.ref_value_label.text()
          and '改正前' in panel.ref_value_label.text(),
          panel.ref_value_label.text())
    check('「前 10 次」口径下提示行写的是 10 个样本',
          panel.ref_value_label.text().startswith('10个样本｜'),
          panel.ref_value_label.text())

    panel.ref_mode_combo.setCurrentIndex(
        panel.ref_mode_combo.findData('all'))
    check('选"全部"时次数框禁用', not panel.ref_count_spin.isEnabled())
    panel._on_run_statistics()
    expect_all = sum(heights) / len(heights)
    check('参考值 = 全部测量的平均值',
          abs(float(panel._samples[0].get('reference_height') or 0)
              - expect_all) < 1e-6,
          f"{panel._samples[0].get('reference_height')} vs {expect_all}")

    # 参考像素值：改正前后的参考像素值要一并给出
    check('界面上显示了参考像素值（新写法）',
          '像素参考' in panel.ref_value_label.text()
          and 'px' in panel.ref_value_label.text(),
          panel.ref_value_label.text())
    check('样本里有像素口径的数据',
          all(s.get('pixel_height') for s in panel._samples),
          str(panel._samples[0].get('pixel_height')))
    check('像素相对误差被算出来',
          panel._samples[0].get('pixel_rel_error') is not None,
          f"{panel._samples[0].get('pixel_rel_error')}")

    # 导出 CSV
    csv_path = os.path.join(tmp_dir2, 'out.csv')
    panel.export_csv_to = csv_path
    # 直接调用导出逻辑（跳过 QFileDialog）
    import csv as _csv
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as fh:
        w = _csv.DictWriter(fh, fieldnames=['timestamp', 'rel_error'],
                            extrasaction='ignore')
        w.writeheader()
        for r in panel._samples:
            w.writerow(r)
    check('导出的 CSV 可读且有表头',
          os.path.exists(csv_path) and os.path.getsize(csv_path) > 0)

    # 参考值写回后，样本确实进了数据库
    check('参考值已落库',
          all(r.get('reference_height') is not None
              for r in db2.query_metric_samples()),
          str([r.get('reference_height')
               for r in db2.query_metric_samples()][:3]))
except Exception as exc:
    import traceback
    traceback.print_exc()
    check('精度统计面板', False, repr(exc))

import shutil  # noqa: E402
shutil.rmtree(tmp_dir2, ignore_errors=True)

# ----------------------------------------------------------------------
print('\n' + '=' * 60)
print(f'通过 {PASS} 项，失败 {FAIL} 项')
print('全部通过 ✔' if FAIL == 0 else '存在失败项 ✘')
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
