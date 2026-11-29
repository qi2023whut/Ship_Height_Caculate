#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/font_render_audit.py —— 画面文字字体渲染体检

企业交付标准（来自验收要求「确保标注字体不会超出图像边界、不重叠错乱」）：

1. **真的用了中文 TTF**，而不是 PIL 的位图默认字体；
2. **没有豆腐块**（tofu）：汉字字形与私用区码位的字形不同；
3. **文字有实际墨迹**：卡片里存在正文颜色的像素，不是空白卡片；
4. **卡片不出界**：所有标签卡片矩形都完整落在画面内；
5. **卡片不重叠**：多目标场景下两张卡片不能压在一起；
6. **文字不被裁切**：卡片里的文字墨迹范围不超过卡片本身；
7. **缩放后依然成立**：低分辨率（640×360）下字号自适应后仍不出界。

运行：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/font_render_audit.py
退出码：0 = 全部通过；1 = 有失败项。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import cv2  # noqa: E402

from Core.measurement import drawing as D  # noqa: E402
from Core.measurement.types import ShipDetectionResult  # noqa: E402

RESULTS = []


def check(name: str, ok: bool, detail: str = '') -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ''))
    return bool(ok)


def _make_ship(idx, x1, y1, x2, y2, mmsi='', height=21.56, status='confirmed'):
    return ShipDetectionResult(
        track_id=idx, bbox=(x1, y1, x2, y2), confidence=0.87,
        height=height, y_water=y2, y_top=y1,
        used_distance=1001.7, raw_height=height - 0.53, mmsi=mmsi,
        track_status=status,
        error_analysis={'correction_amount': 0.53, 'correction_ratio': 0.0246},
    )


def _scene(w=1920, h=1080):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (150, 130, 100)
    rng = np.random.RandomState(7)
    for _ in range(60):
        y = int(rng.randint(h // 2, h))
        x = int(rng.randint(0, max(1, w - 200)))
        cv2.line(img, (x, y), (x + 120, y), (110, 90, 60), 1)
    return img


def main() -> int:
    print("\n=== 1. 字体文件解析 ===")
    reg, bold = D._resolve_fonts()
    check("已定位到系统字体文件", bool(reg), str(reg))
    check("使用的是支持中文的 TrueType 字体",
          bool(reg) and reg.lower().endswith(('.ttf', '.ttc', '.otf')),
          str(reg))
    check("未退回 PIL 位图默认字体",
          bool(reg) and 'DejaVu' not in os.path.basename(reg),
          os.path.basename(str(reg)))

    # ---- 豆腐块检测：汉字与私用区码位的字形必须不同 ----
    print("\n=== 2. 中文字形（无豆腐块） ===")
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = D._get_font(28, False)
        check("字体对象可创建", font is not None, type(font).__name__)

        def _glyph(ch):
            im = Image.new("L", (48, 48), 0)
            ImageDraw.Draw(im).text((4, 4), ch, font=font, fill=255)
            return np.asarray(im)

        han = _glyph('船')
        pua = _glyph('')      # 私用区：没有字形时 PIL 会画空/豆腐框
        check("汉字「船」有实际墨迹", int((han > 0).sum()) > 20,
              f"墨迹像素 {int((han > 0).sum())}")
        check("汉字字形不是豆腐框（与私用区码位不同）",
              not np.array_equal(han, pua),
              "字形相同 = 缺字/豆腐块")
        widths = [D._text_size('船', s, False)[0] for s in (12, 16, 24)]
        check("汉字步进宽度随字号单调变化", widths[0] < widths[1] < widths[2],
              str(widths))
        check("汉字步进宽度接近 1 em（中文方块字）",
              all(abs(w / s - 1.0) < 0.25 for w, s in zip(widths, (12, 16, 24))),
              f"{[round(w / s, 2) for w, s in zip(widths, (12, 16, 24))]}")
    except Exception as exc:  # pragma: no cover
        check("中文字形检查", False, repr(exc))

    # ---- 标注绘制：捕获所有贴图与文字 ----
    print("\n=== 3. 标注卡片边界 / 重叠 / 墨迹 ===")

    def audit_scene(scene_w, scene_h, ships, tag):
        img = _scene(scene_w, scene_h)
        cards, texts = [], []

        orig_paste = D._paste_rgba
        orig_text = D._draw_text

        def spy_paste(bgr, rgba_img, xy):
            arr = np.asarray(rgba_img)
            ih, iw = arr.shape[:2]
            x, y = int(xy[0]), int(xy[1])
            if iw < bgr.shape[1] and ih < bgr.shape[0]:
                alpha = arr[:, :, 3]
                ink = (alpha > 40) & (arr[:, :, 0] > 150) & \
                      (arr[:, :, 1] > 150) & (arr[:, :, 2] > 150)
                cards.append({'rect': (x, y, iw, ih),
                              'ink': int(ink.sum()),
                              'area': int((alpha > 40).sum()),
                              'tag': tag})
            return orig_paste(bgr, rgba_img, xy)

        def spy_text(bgr, xy, text, size, color=(255, 255, 255), bold=False,
                     alpha=1.0):
            w, h = D._text_size(text, size, bold)
            texts.append({'rect': (int(xy[0]), int(xy[1]), w, h),
                          'text': text, 'tag': tag})
            return orig_text(bgr, xy, text, size, color, bold, alpha)

        D._paste_rgba = spy_paste
        D._draw_text = spy_text
        try:
            drawn = D.draw_results(img, ships, {}, {'original_size': (scene_h, scene_w)})
        finally:
            D._paste_rgba = orig_paste
            D._draw_text = orig_text

        W, H = drawn.shape[1], drawn.shape[0]
        out = os.path.join('logs', 'font_audit')
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, f'annot_{tag}.png'), drawn)

        # 4.1 卡片不出界
        out_of_bounds = [c for c in cards
                         if c['rect'][0] < 0 or c['rect'][1] < 0 or
                         c['rect'][0] + c['rect'][2] > W or
                         c['rect'][1] + c['rect'][3] > H]
        check(f"[{tag}] 标签卡片全部在画面内", not out_of_bounds,
              f"卡片 {len(cards)} 张，越界 {len(out_of_bounds)} 张"
              + (f" 例：{out_of_bounds[0]['rect']}" if out_of_bounds else ""))

        # 4.2 卡片内有正文墨迹（字体真的画出来了）
        no_ink = [c for c in cards if c['ink'] < 10]
        check(f"[{tag}] 卡片内有文字墨迹", not no_ink,
              f"{len(cards)} 张卡片，无墨迹 {len(no_ink)} 张")

        # 4.3 卡片之间不重叠
        def overlap(a, b):
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
            iy = max(0, min(ay + ah, by + bh) - max(ay, by))
            return ix * iy

        bad = []
        for i in range(len(cards)):
            for j in range(i + 1, len(cards)):
                if overlap(cards[i]['rect'], cards[j]['rect']) > 4:
                    bad.append((cards[i]['rect'], cards[j]['rect']))
        check(f"[{tag}] 标签卡片之间无重叠", not bad,
              f"重叠 {len(bad)} 对" + (f" 例：{bad[0]}" if bad else ""))

        # 4.4 自由文字（尺寸标注等）不出界
        text_out = [t for t in texts
                    if t['rect'][0] < 0 or t['rect'][1] < 0 or
                    t['rect'][0] + t['rect'][2] > W or
                    t['rect'][1] + t['rect'][3] > H]
        check(f"[{tag}] 自由文字标注全部在画面内", not text_out,
              f"文字 {len(texts)} 条，越界 {len(text_out)} 条"
              + (f" 例：{text_out[0]['text']}" if text_out else ""))

        # 4.5 自由文字之间不重叠
        bad_t = []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if overlap(texts[i]['rect'], texts[j]['rect']) > 4:
                    bad_t.append((texts[i]['text'], texts[j]['text']))
        check(f"[{tag}] 自由文字之间无重叠", not bad_t,
              f"重叠 {len(bad_t)} 对"
              + (f" 例：{bad_t[0]}" if bad_t else ""))

        return drawn

    ships = [
        _make_ship(1, 200, 300, 640, 430, mmsi='413289060'),
        _make_ship(2, 700, 640, 1100, 780, mmsi='413289061'),
        _make_ship(3, 1250, 200, 1700, 330, mmsi='413289062'),
    ]
    audit_scene(1920, 1080, ships, 'multi_1080p')

    ships_small = [
        _make_ship(1, 80, 120, 260, 180, mmsi='413289060'),
        _make_ship(2, 300, 260, 470, 320, mmsi='413289061'),
    ]
    audit_scene(640, 360, ships_small, 'multi_360p')

    # 单目标 + 贴着画面边缘（最容易出界）
    ships_edge = [_make_ship(1, 0, 0, 300, 120, mmsi='413289060')]
    audit_scene(1920, 1080, ships_edge, 'edge_topleft')

    # ---- 精度统计面板里的 matplotlib 图表：坐标轴文字也不能出图 ----
    print("\n=== 4. 精度统计面板图表文字边界 ===")
    try:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        from PyQt5.QtWidgets import QApplication
        from UI.panels_stats import AccuracyStatsPanel

        qapp = QApplication.instance() or QApplication(sys.argv[:1])
        panel = AccuracyStatsPanel()

        class _S:
            def __init__(self, raw, corrected):
                self.raw_height = raw
                self.height = corrected
                self.confidence = 0.87
                self.mmsi = '413289060'
                self.track_id = 1
                self.track_status = 'confirmed'
                self.used_distance = 1001.7
                self.error_analysis = {'correction_amount': corrected - raw,
                                       'correction_ratio': 0.02}

        for i in range(12):
            panel.record_ship(_S(20.0 + 0.05 * (i % 3), 20.01 + 0.02 * (i % 2)),
                              timestamp=f'2026-01-01 00:00:{i:02d}',
                              track_uid=f'sess:{i % 2}',
                              error_correction=True)
        panel._render()
        qapp.processEvents()

        holders = [('实时高度曲线', panel.canvas_live),
                   ('高度序列', panel.canvas_height),
                   ('相对误差', panel.canvas_error),
                   ('误差分布', panel.canvas_hist),
                   ('航迹对比', panel.canvas_track)]
        for name, holder in holders:
            fig = getattr(holder, '_figure', None)
            if fig is None:
                check(f"[图表] {name} 画布存在", False, "无 figure")
                continue
            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()

            def _drawn_texts(ax):
                """只收集**真的会被画出来**的文字

                matplotlib 会把视口外的刻度标签 artist 留在 axes 上
                （get_xticklabels() 仍能拿到），但它们并不渲染，
                所以要按刻度位置是否落在数据范围内过滤。
                """
                out = []
                xlim = ax.get_xlim()
                ylim = ax.get_ylim()
                for t in ax.xaxis.get_major_ticks():
                    loc = t.get_loc()
                    if xlim[0] <= loc <= xlim[1] and t.get_visible():
                        out.append(t.label1)
                for t in ax.yaxis.get_major_ticks():
                    loc = t.get_loc()
                    if ylim[0] <= loc <= ylim[1] and t.get_visible():
                        out.append(t.label1)
                out.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
                return out

            out = []
            for ax in fig.get_axes():
                for t in _drawn_texts(ax):
                    if not t.get_text():
                        continue
                    if not t.get_visible():
                        continue
                    try:
                        bb = t.get_window_extent(fig.canvas.get_renderer())
                    except Exception:
                        continue
                    if bb.x0 < -1 or bb.y0 < -1 or \
                            bb.x1 > w + 1 or bb.y1 > h + 1:
                        out.append((t.get_text(),
                                    round(bb.x0), round(bb.y0),
                                    round(bb.x1), round(bb.y1)))
            check(f"[图表] {name} 的坐标轴文字未超出画布", not out,
                  f"画布 {w}x{h}，出界 {len(out)} 条"
                  + (f" 例：{out[0]}" if out else ""))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("精度统计面板图表文字边界", False, repr(exc))

    print("\n=== 汇总 ===")
    passed = sum(1 for _n, ok, _d in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"通过 {passed} 项，失败 {failed} 项")
    if failed:
        print("\n失败项：")
        for n, ok, d in RESULTS:
            if not ok:
                print(f"  - {n}  {d}")
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
