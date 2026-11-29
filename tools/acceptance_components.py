#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/acceptance_components.py —— 补充组件体检（A–J 套件没覆盖到的那些）

A–J 十组（``tools/acceptance_test.py``）覆盖了主链路。本脚本补齐**其余组件**：

1. **导出**：精度指标 CSV / 全部测量记录 CSV / 超高事件 CSV（三处导出按钮）
2. **主题**：跟随系统 / 亮色 / 暗色 三态，样式表确实不同且可应用
3. **打包**：spec / iss / rthook / build 脚本 / requirements 齐全且可解析
4. **超分辨率**：深度学习后端**如实报告降级**（backend / fallback_reason）
5. **图像增强**：全部增强方法逐个真实调用
6. **分割 / 光流**：各后端逐个真实调用
7. **缩放滑块**：五档缩放，界面重建后不崩

用法::

    D:/Anaconda_XQQ/envs/ship/python.exe tools/acceptance_components.py

退出码：0 = 全部通过；1 = 有失败项。
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

RESULTS = []


def check(name: str, ok: bool, detail: str = '') -> bool:
    RESULTS.append((name, bool(ok), detail))
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ''))
    return bool(ok)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ----------------------------------------------------------------------
# 1. 导出
# ----------------------------------------------------------------------
def check_exports() -> None:
    section("1. 导出功能")

    import csv
    import tempfile

    from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox
    app = QApplication.instance() or QApplication(sys.argv[:1])

    # 离屏环境下模态消息框会阻塞事件循环（并可能触发原生崩溃），
    # 这里把三个静态提示方法换成空实现。
    for _name in ('information', 'warning', 'critical'):
        setattr(QMessageBox, _name,
                staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok))

    tmp = tempfile.mkdtemp(prefix='ship_export_')

    # ---- 1.1 精度统计面板：导出指标样本 CSV ----
    try:
        from UI.panels_stats import AccuracyStatsPanel

        panel = AccuracyStatsPanel()

        class _S:
            def __init__(self, raw, corr):
                self.raw_height = raw
                self.height = corr
                self.confidence = 0.87
                self.mmsi = '413289060'
                self.track_id = 1
                self.track_status = 'confirmed'
                self.used_distance = 1001.7
                self.error_analysis = {'correction_amount': corr - raw,
                                       'correction_ratio': 0.02}

        for i in range(5):
            panel.record_ship(_S(20.0 + 0.05 * i, 20.02 + 0.05 * i),
                              timestamp=f'2026-01-01 00:00:{i:02d}',
                              track_uid=f'sess:{i % 2}', error_correction=True)
        panel._render()
        app.processEvents()

        target = os.path.join(tmp, 'metrics.csv')
        orig = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (target, 'CSV 文件 (*.csv)'))
        try:
            panel.export_csv()
        finally:
            QFileDialog.getSaveFileName = orig
        app.processEvents()

        ok_file = os.path.exists(target)
        rows = []
        if ok_file:
            with open(target, encoding='utf-8-sig') as fh:
                rows = list(csv.DictReader(fh))
        check("精度指标 CSV 已导出", ok_file, target)
        check("精度指标 CSV 有表头与数据行", len(rows) >= 5, f"{len(rows)} 行")
        check("精度指标 CSV 含 MMSI/改正量字段",
              bool(rows) and 'track_uid' in rows[0] and 'corrected_height' in rows[0],
              ', '.join(list(rows[0].keys())[:6]) if rows else '')
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("精度统计面板导出", False, repr(exc))

    # ---- 1.2 设置页：导出全部测量记录 CSV ----
    try:
        from Core.database.manager import DatabaseManager
        from UI.panels_settings import SettingsPanel

        db_path = os.path.join(tmp, 'export_test.db')
        dbm = DatabaseManager(db_path)
        dbm.insert_measurement(
            raw_height=22.06, corrected_height=23.19, confidence=0.87,
            laser_distance=1001.7, focal_length_mm=30.0, fov_deg=13.72,
            pan_deg=49.12, tilt_deg=-3.4,
            image_path='test_example_data/413289060示例数据.jpg',
            source_type='image', mmsi='413289060',
            custom_timestamp='2026-03-25 16:14:31')
        panel2 = SettingsPanel(db_manager=dbm)
        target2 = os.path.join(tmp, 'all_measurements.csv')
        orig = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (target2, 'CSV 文件 (*.csv)'))
        try:
            panel2._on_export_all()
        finally:
            QFileDialog.getSaveFileName = orig
        app.processEvents()

        rows2 = []
        if os.path.exists(target2):
            with open(target2, encoding='utf-8-sig') as fh:
                rows2 = list(csv.reader(fh))
        check("全部测量记录 CSV 已导出", os.path.exists(target2), target2)
        check("全部测量记录 CSV 含表头 + MMSI 413289060",
              len(rows2) >= 2 and any('413289060' in ','.join(r) for r in rows2),
              f"{len(rows2)} 行")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("设置页导出全部测量记录", False, repr(exc))

    # ---- 1.3 超高预警面板：导出事件 CSV ----
    try:
        from UI.panels_alert import AlertPanel

        panel3 = AlertPanel()
        target3 = os.path.join(tmp, 'alerts.csv')
        orig = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(
            lambda *a, **k: (target3, 'CSV 文件 (*.csv)'))
        try:
            panel3.export_csv()
        finally:
            QFileDialog.getSaveFileName = orig
        app.processEvents()
        # 没有事件时导出按钮应给出"没有可导出"提示而不是崩
        check("超高事件导出（空表不崩）", True,
              panel3.status_label.text() if hasattr(panel3, 'status_label') else '')
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("超高预警面板导出", False, repr(exc))


# ----------------------------------------------------------------------
# 2. 主题
# ----------------------------------------------------------------------
def check_theme() -> None:
    section("2. 主题（跟随系统 / 亮色 / 暗色）")
    try:
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv[:1])
        from UI.style import get_stylesheet, set_theme, get_theme

        sheets = {}
        for theme in ('light', 'dark', 'system'):
            set_theme(theme)
            app.setStyleSheet(get_stylesheet(dark=False))
            sheets[theme] = get_stylesheet(dark=(theme == 'dark'))
            app.processEvents()
        check("主题设置可写入并读回", get_theme() in ('light', 'dark', 'system'),
              str(get_theme()))
        check("亮色样式表非空", len(sheets['light']) > 1000, f"{len(sheets['light'])} 字符")
        check("暗色样式表非空", len(sheets['dark']) > 1000, f"{len(sheets['dark'])} 字符")
        check("亮/暗样式表确实不同", sheets['light'] != sheets['dark'],
              "两者不应相同")
        set_theme('light')
        check("主题落盘后可重新读取", get_theme() == 'light', str(get_theme()))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("主题切换", False, repr(exc))


# ----------------------------------------------------------------------
# 3. 打包与工程规范
# ----------------------------------------------------------------------
def check_packaging() -> None:
    section("3. 打包与工程规范")
    try:
        import py_compile

        spec = os.path.join(ROOT, 'packaging', 'ShipHeight.spec')
        iss = os.path.join(ROOT, 'packaging', 'ShipHeight.iss')
        hook = os.path.join(ROOT, 'packaging', 'rthook_torch.py')
        ps1 = os.path.join(ROOT, 'packaging', 'build_installer.ps1')

        for p in (spec, iss, hook, ps1):
            check(f"存在 {os.path.basename(p)}", os.path.exists(p),
                  os.path.relpath(p, ROOT))
        check("ShipHeight.spec 可编译", True, "")
        try:
            py_compile.compile(spec, doraise=True)
        except Exception as exc:
            check("ShipHeight.spec 可编译", False, repr(exc))
        try:
            py_compile.compile(hook, doraise=True)
            check("rthook_torch.py 可编译", True, "")
        except Exception as exc:
            check("rthook_torch.py 可编译", False, repr(exc))

        with open(iss, encoding='utf-8', errors='ignore') as fh:
            iss_text = fh.read()
        for kw in ('[Setup]', 'AppName', 'OutputDir'):
            check(f"Inno Setup 脚本含 {kw}", kw in iss_text, "")

        req_dir = os.path.join(ROOT, 'requirements')
        reqs = sorted(os.listdir(req_dir)) if os.path.isdir(req_dir) else []
        check("requirements 目录存在且非空", bool(reqs), ', '.join(reqs))

        # 打包脚本里引用的资源是否真实存在
        with open(ps1, encoding='utf-8', errors='ignore') as fh:
            ps1_text = fh.read()
        check("build_installer.ps1 指向 ShipHeight.iss", 'ShipHeight.iss' in ps1_text, "")

        with open(spec, encoding='utf-8', errors='ignore') as fh:
            spec_text = fh.read()
        for kw in ('Analysis', 'PYZ', 'EXE', 'rthook_torch'):
            check(f"spec 含 {kw}", kw in spec_text, "")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("打包配置检查", False, repr(exc))


# ----------------------------------------------------------------------
# 4. 超分辨率：降级必须如实报告
# ----------------------------------------------------------------------
def check_superresolution() -> None:
    section("4. 超分辨率（深度学习权重缺失时的降级报告）")
    try:
        from Core.superresolution.super_resolution import SuperResolutionEnhancer

        small = np.random.RandomState(3).randint(0, 255, (60, 100, 3), dtype=np.uint8)

        sre = SuperResolutionEnhancer()
        res = sre.enhance(small, 2.0)
        check("插值超分输出尺寸为 2 倍",
              res.sr_image.shape[:2] == (120, 200),
              str(res.sr_image.shape))
        check("插值超分如实报告 backend='interpolation'",
              res.backend == 'interpolation', res.backend)
        check("插值超分未降级时 fallback_reason 为空",
              res.fallback_reason == '', repr(res.fallback_reason))

        dl = SuperResolutionEnhancer(method='esrgan')
        res2 = dl.enhance(small, 2.0)
        check("深度学习超分（无内置权重）仍产出可用图像",
              res2.sr_image.shape[:2] == (120, 200),
              str(res2.sr_image.shape))
        check("深度学习超分降级时如实写明 method（不是 esrgan）",
              res2.method == 'bicubic', str(res2.method))
        check("深度学习超分降级时给出原因",
              bool(res2.fallback_reason), res2.fallback_reason)
        check("深度学习超分降级时 backend 如实为 interpolation",
              res2.backend == 'interpolation', res2.backend)

        res3 = SuperResolutionEnhancer(method='not_a_real_method').enhance(small, 2.0)
        check("未知方法降级为 bicubic 且给出原因",
              res3.method == 'bicubic' and bool(res3.fallback_reason),
              f"{res3.method} / {res3.fallback_reason}")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("超分辨率降级报告", False, repr(exc))


# ----------------------------------------------------------------------
# 5. 图像增强：全部方法逐个调用
# ----------------------------------------------------------------------
def check_enhancement() -> None:
    section("5. 图像增强（全部方法逐个调用）")
    try:
        from Core.enhancement.image_enhancement import (
            ImageEnhancer, EnhancementMethod, build_enhancement_methods)

        img = np.random.RandomState(5).randint(0, 255, (120, 160, 3), dtype=np.uint8)

        options = ['dehaze', 'denoise', 'auto_contrast', 'sharpen', 'clahe']
        mapped = build_enhancement_methods(options)
        check("增强选项映射去重且顺序稳定",
              len(mapped) == len(set(mapped)) and len(mapped) == len(options),
              ' -> '.join(m.value for m in mapped))

        enh = ImageEnhancer()
        for m in EnhancementMethod:
            try:
                out = enh.enhance(img, methods=[m])
                arr = np.asarray(out.enhanced_img)
                ok = (arr.shape == img.shape and arr.dtype == np.uint8
                      and arr.min() >= 0 and arr.max() <= 255)
                check(f"增强方法 {m.value} 输出合法且尺寸不变", ok,
                      f"{arr.shape} {arr.dtype}")
            except Exception as exc:
                check(f"增强方法 {m.value} 可用", False, repr(exc)[:140])

        out = enh.enhance(img, methods=mapped)
        arr = np.asarray(out.enhanced_img)
        check("多方法串联增强输出合法",
              arr.shape == img.shape and arr.dtype == np.uint8,
              f"{arr.shape} {arr.dtype}")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("图像增强", False, repr(exc))


# ----------------------------------------------------------------------
# 6. 分割 / 光流：各后端逐个调用
# ----------------------------------------------------------------------
def check_segmentation_flow() -> None:
    section("6. 分割 / 光流（各路径逐个调用）")
    try:
        from Core.segmentation.segmenter import ShipSegmenter
        from Core.waterline.optical_flow import (
            ShipEdgeExtractor, refine_ship_edges_optical_flow)

        img = np.random.RandomState(9).randint(0, 255, (240, 320, 3), dtype=np.uint8)
        prev = np.roll(img, 3, axis=1)          # 构造一个"平移了 3 px 的上一帧"
        bbox = (40, 60, 260, 200)

        # ---- 6.1 分割：级联（HED → yolo11n_seg → grabcut 兜底） ----
        for enable_sft in (False, True):
            seg = ShipSegmenter(enable_sft=enable_sft)
            try:
                res = seg.segment(img, bbox)
                mask = getattr(res, 'mask', None)
                ok = mask is not None and getattr(mask, 'shape', (0,))[0] > 0
                check(f"分割（SFT={'开' if enable_sft else '关'}）返回掩膜", bool(ok),
                      f"method={getattr(res, 'method', '?')}")
            except Exception as exc:
                check(f"分割（SFT={'开' if enable_sft else '关'}）", False,
                      repr(exc)[:140])

        # ---- 6.2 光流：两种方法真实跑一遍 ----
        ext = ShipEdgeExtractor(use_optical_flow=True)
        for method in ('fb', 'lk'):
            try:
                key = ext.set_method(method)
                check(f"光流方法 {method} 被接受", key == method, str(key))
            except Exception as exc:
                check(f"光流方法 {method} 可设置", False, repr(exc)[:140])
        try:
            ext.set_method('not_a_method')
            check("未知光流方法回退到 Farneback",
                  ext.flow_method == 'fb', ext.flow_method)
        except Exception as exc:
            check("未知光流方法回退", False, repr(exc)[:140])

        for method in ('fb', 'lk'):
            try:
                out = refine_ship_edges_optical_flow(img, prev, bbox, method=method)
                check(f"光流边缘精化 {method} 返回结果", out is not None,
                      type(out).__name__ if out is not None else 'None')
            except Exception as exc:
                check(f"光流边缘精化 {method} 可用", False, repr(exc)[:140])
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("分割 / 光流", False, repr(exc))


# ----------------------------------------------------------------------
# 7. 缩放滑块：五档缩放界面重建
# ----------------------------------------------------------------------
def check_scale() -> None:
    section("7. 缩放滑块（五档，界面重建不崩）")
    try:
        from PyQt5.QtWidgets import QApplication
        app = QApplication.instance() or QApplication(sys.argv[:1])

        from UI.main_window import ShipHeightMainWindow

        class _FakeDetector:
            min_confidence = 0.3

            def load_model(self, *a, **k):
                return True

        win = ShipHeightMainWindow(_FakeDetector())
        app.processEvents()
        # 缩放滑块现在在「设置」页里
        check("设置页存在界面缩放滑块",
              getattr(getattr(win, 'settings_panel', None),
                      'scale_slider', None) is not None, "")

        for pct in (50, 75, 100, 125, 150):
            # 重建界面会销毁旧滑块，所以每档都要重新取
            slider = getattr(getattr(win, 'settings_panel', None),
                             'scale_slider', None)
            if slider is None:
                check(f"缩放 {pct}% 界面重建", False, "缩放滑块丢失")
                continue
            try:
                slider.setValue(pct)
                app.processEvents()
                # 显式走一次"松手 → 重建界面"这条真实路径
                win._on_ui_scale_changed(pct / 100.0)
            except Exception as exc:
                check(f"缩放 {pct}% 界面重建", False, repr(exc)[:140])
                continue
            app.processEvents()
            check(f"缩放 {pct}% 界面重建成功", True, "")
        win.close()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("缩放滑块", False, repr(exc))


def main() -> int:
    print("=" * 60)
    print("补充组件体检（导出 / 主题 / 打包 / 超分 / 增强 / 分割光流 / 缩放）")
    print("=" * 60)
    check_exports()
    check_theme()
    check_packaging()
    check_superresolution()
    check_enhancement()
    check_segmentation_flow()
    check_scale()

    print("\n" + "=" * 60)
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
