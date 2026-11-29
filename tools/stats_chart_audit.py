#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/stats_chart_audit.py —— 精度统计图表"遮挡"量化审计

用户反馈：「精度统计中指标图表画图会有遮挡等情况」。
遮挡有两类：

1. **文字互相压**（刻度标签压轴标题、图例压曲线、航迹名挤成一团）
2. **文字被画布切掉**（标签伸到画布外面，看不全）

本脚本用 matplotlib 的渲染器拿到每一个 Text 元素的**像素包围盒**，
然后做两件事：

* 两两求交 → 报告重叠的文字对；
* 与画布包围盒求交 → 报告被切掉的文字。

界面缩放会同时放大画布像素和字号，所以要在 100% / 125% / 150% 三档都跑一遍。
只跑 100% 会漏掉"放大后才挤在一起"的情况。

运行：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/stats_chart_audit.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5.QtWidgets import QApplication  # noqa: E402

from Core.measurement.metrics import summarize  # noqa: E402
from UI.panels_stats import AccuracyStatsPanel  # noqa: E402
from UI.style import set_ui_scale  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
from matplotlib.text import Text  # noqa: E402


def _make_samples(n_tracks: int = 12, per_track: int = 3,
                  long_uid: bool = False, mmsi: bool = False) -> list:
    """造一批样本：多条航迹、每条多帧，覆盖图1~图4 的各种极端情况

    ``long_uid=True`` 模拟"只有 track_uid、没有 track_id"的数据源，
    这时图4 的横轴只能显示 uid，是最容易把标签挤爆的情况。
    ``mmsi=True`` 模拟有 MMSI 的跨会话航迹（uid 形如 "mmsi:413123456"）。
    """
    samples = []
    idx = 0
    for t in range(n_tracks):
        # 和项目里 track_store.track_uid() 的真实格式一致
        track_uid = (f'mmsi:41312345{t:02d}' if mmsi else f'session-1:{t}')
        for k in range(per_track):
            idx += 1
            true_h = 12.0 + t * 0.37
            corr = true_h * (1.0 + (0.01 * ((t % 5) - 2)))
            raw = corr * (1.0 + 0.03)
            samples.append({
                'id': idx,
                'session_id': 'session-1',
                'source_type': 'video',
                'source_path': 'x.mp4',
                'frame_index': k,
                'timestamp': '2026-11-28 10:00:00',
                'track_uid': track_uid,
                'track_id': -1 if long_uid else t,
                'raw_height': raw,
                'corrected_height': corr,
                'reference_height': true_h,
                'rel_error': (corr - true_h) / true_h,
                'raw_rel_error': (raw - true_h) / true_h,
                'abs_error': abs(corr - true_h),
                'jitter': 0.02 + 0.01 * (t % 4),
                'raw_jitter': 0.05,
                'confidence': 0.8 + 0.01 * (t % 10),
                'error_correction': True,
            })
    return samples


def _owner_axes(fig):
    """Text → 所属坐标轴的映射

    matplotlib 的刻度标签 ``.axes`` 属性是 None，只能从坐标轴的子对象里反查；
    刻度标签挂在 Axis 下，Axis 又挂在坐标轴下，所以要递归往下找。
    """
    owners = {}

    def walk(artist, ax):
        for child in artist.get_children():
            owners[id(child)] = ax
            walk(child, ax)

    for ax in fig.axes:
        walk(ax, ax)
    return owners


def _tick_labels(fig):
    """刻度标签 → (所属 Tick, 数据位置, 视图区间)

    用来判断"这个刻度标签到底画出来没有"：
    * 坐标轴视图区之外的刻度（例如 xlim 是 -1.75~36.75 时定位器给出的
      -5 和 40）虽然 Text 对象存在，一个像素都不会画出来；
    * 每根刻度有 label1 / label2 两个标签，只有可见的那一个会画。
    """
    out = {}
    for ax in fig.axes:
        for which, axis, lim in (('x', ax.xaxis, ax.get_xlim()),
                                 ('y', ax.yaxis, ax.get_ylim())):
            for tick in list(getattr(axis, 'majorTicks', [])) + \
                    list(getattr(axis, 'minorTicks', [])):
                for label in (getattr(tick, 'label1', None),
                              getattr(tick, 'label2', None)):
                    if label is None:
                        continue
                    try:
                        loc = tick.get_loc()
                    except Exception:
                        loc = None
                    out[id(label)] = (tick, loc, lim)
    return out


def _is_drawn(t, tickmap):
    """刻度标签要"属于可见的刻度"且"落在视图区间内"才算真的画出来了"""
    info = tickmap.get(id(t))
    if info is None:
        return True
    tick, loc, lim = info
    try:
        if not tick.get_visible():
            return False
    except Exception:
        pass
    if loc is None:
        return True
    lo, hi = min(lim), max(lim)
    return (lo - 1e-9) <= loc <= (hi + 1e-9)


def _texts(fig, tickmap):
    out = []
    for obj in fig.findobj(Text):
        try:
            if not obj.get_visible():
                continue
            txt = obj.get_text()
            if not txt or not txt.strip():
                continue
            if obj.get_window_extent is None:
                continue
            if not _is_drawn(obj, tickmap):
                continue
            out.append(obj)
        except Exception:
            continue
    return out


def _overlap(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    w = min(ax1, bx1) - max(ax0, bx0)
    h = min(ay1, by1) - max(ay0, by0)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h


def audit_figure(fig, label: str) -> list:
    """返回该图上的问题列表"""
    problems = []
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except Exception as exc:
        return [f'{label}: 渲染失败 {exc}']

    fw, fh = fig.canvas.get_width_height()
    tickmap = _tick_labels(fig)
    boxes = []
    for t in _texts(fig, tickmap):
        try:
            bb = t.get_window_extent(renderer)
        except Exception:
            continue
        boxes.append((t, (bb.x0, bb.y0, bb.x1, bb.y1)))

    # 1) 文字互相压
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            t1, b1 = boxes[i]
            t2, b2 = boxes[j]
            area = _overlap(b1, b2)
            if area <= 1.0:
                continue
            # 图例本身是一个集合，内部文字互相压是正常的
            if _in_same_legend(t1, t2):
                continue
            a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            small = min(a1, a2)
            if small > 0 and area / small > 0.12:
                problems.append(
                    f'{label}: 文字重叠 "{t1.get_text()[:14]}" x '
                    f'"{t2.get_text()[:14]}" '
                    f'(重叠 {area:.0f}px², 占比 {area / small:.0%})')

    # 2) 文字被画布切掉
    for t, bb in boxes:
        if bb[0] < -0.5 or bb[1] < -0.5 or bb[2] > fw + 0.5 or bb[3] > fh + 0.5:
            problems.append(
                f'{label}: 文字出界 "{t.get_text()[:14]}" '
                f'({bb[0]:.0f},{bb[1]:.0f})-({bb[2]:.0f},{bb[3]:.0f}) '
                f'画布 {fw}x{fh}')

    return problems


_LEGEND_TEXTS = {}


def _in_same_legend(t1, t2) -> bool:
    l1 = t1.axes
    l2 = t2.axes
    if l1 is None or l2 is None:
        return False
    if l1 is not l2:
        return False
    try:
        leg = l1.get_legend()
        if leg is None:
            return False
        texts = {id(x) for x in leg.get_texts()}
        return id(t1) in texts and id(t2) in texts
    except Exception:
        return False


def main() -> int:
    app = QApplication.instance() or QApplication([])

    scales = [1.0, 1.25, 1.5]
    scenarios = [
        ('常规（12 条航迹，有 track_id）', dict(n_tracks=12, long_uid=False)),
        ('超量（30 条航迹）', dict(n_tracks=30, long_uid=False)),
        ('长 uid（无 track_id）', dict(n_tracks=12, long_uid=True)),
        ('MMSI 航迹', dict(n_tracks=8, long_uid=True, mmsi=True)),
    ]
    #: 面板宽度（基准像素）：宽面板排两列，窄面板排一列，
    #: 「紧凑双列」是排两列时最挤的情况 —— 画布最窄，最容易挤字。
    widths = [('宽面板', 1200), ('紧凑双列', 720), ('窄面板单列', 520)]
    all_problems = []
    coverage = []
    for sc in scales:
        for title, kwargs in scenarios:
            for wname, base_w in widths:
                set_ui_scale(sc)
                panel = AccuracyStatsPanel(db_manager=None)
                panel.resize(int(base_w * sc), 900)
                # 必须真的 show 出来：不显示的控件布局不会展开，
                # 画布拿到的宽度和真实界面不一样，量出来的结论不作数。
                panel.show()
                for _ in range(4):
                    app.processEvents()
                samples = _make_samples(**kwargs)
                summary = summarize(samples)
                panel._update_charts(samples, summary)
                panel._draw_live_curve()
                for _ in range(2):
                    app.processEvents()
                tag = f'scale={sc} [{title}/{wname} ' \
                      f'cols={panel._chart_cols} ' \
                      f'cw={panel.canvas_height.width()}]'
                coverage.append(f'{tag} 画布宽={panel.canvas_height.width()}px '
                                f'列数={panel._chart_cols}')
                for key in ('canvas_height', 'canvas_error', 'canvas_hist',
                            'canvas_track', 'canvas_live'):
                    holder = getattr(panel, key, None)
                    fig = getattr(holder, '_figure', None)
                    if fig is None:
                        all_problems.append(f'{tag} {key}: 没有画布')
                        continue
                    all_problems.extend(audit_figure(fig, f'{tag} {key}'))
                panel.deleteLater()

    print('=' * 70)
    print(f'已检查 {len(coverage)} 种布局组合（列数 / 画布实际宽度）：')
    for line in sorted(set(coverage)):
        print('  ' + line)
    print('=' * 70)
    if all_problems:
        print(f'发现 {len(all_problems)} 处遮挡/出界问题：')
        for p in all_problems:
            print('  - ' + p)
    else:
        print('未发现文字互相遮挡或被画布切掉的情况。')
    print('=' * 70)
    return 1 if all_problems else 0


if __name__ == '__main__':
    sys.exit(main())
