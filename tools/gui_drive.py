"""
GUI 自检驱动脚本（交付前人工/自动核对界面用）

做三件事：
1. 打开示例图片，跑完整的「OCR → YOLO → 分割 → 测高 → 标注」链路，
   把**最终标注画面**存成 PNG（用来肉眼检查框、标签、尺寸标注是否清晰）；
2. 载入示例 AIS CSV，让距离是真实解算值而不是 0；
3. 逐个标签页截图存 PNG（用来检查栏目有没有被遮挡/截断）。

用法：python tools/gui_drive.py [输出目录]
"""
import os
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PyQt5.QtWidgets import QApplication  # noqa: E402

from UI.style import enable_high_dpi_scaling  # noqa: E402

enable_high_dpi_scaling()
app = QApplication(sys.argv[:1])

from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.measurement.detector import ShipDetector  # noqa: E402
from UI.main_window import create_main_window  # noqa: E402

out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'logs', 'gui_check')
os.makedirs(out_dir, exist_ok=True)

sample_dir = os.path.join(ROOT, 'test_example_data')
sample_img = os.path.join(sample_dir, '413289060示例数据.jpg')
sample_csv = os.path.join(sample_dir, '413289060示例数据.csv')

detector = ShipDetector(model_path=find_model_file('best.pt'))
app, win = create_main_window(detector)
win.resize(1500, 950)
win.show()


def pump(seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


pump(0.5)

# ── 1. 载入 AIS（让距离是真实解算值） ───────────────────────────
if os.path.exists(sample_csv):
    try:
        win.ais_csv_edit.setText(sample_csv)
        win._ais_load_data()
        pump(0.5)
        print('[AIS] 已载入', sample_csv)
    except Exception as exc:
        print('[AIS] 载入失败:', exc)

# ── 2. 检测示例图片 ────────────────────────────────────────────
if os.path.exists(sample_img):
    # 走和用户「打开图片」一样的入口（会设置 current_image_path 等状态）
    win.current_image_path = sample_img
    win.image_folder = os.path.dirname(sample_img)
    win.image_files = [sample_img]
    win.current_image_index = 0
    win._detect_image(sample_img)
    deadline = time.time() + 90
    while time.time() < deadline:
        pump(0.3)
        th = getattr(win, '_extract_thread', None)
        if th is not None and not th.isRunning():
            break
    pump(1.0)
    print('[检测] 完成')

    # ── 2b. 填 MMSI → 自动按 OSD 时间戳插值出距离 ────────────────
    try:
        win.ais_mmsi_edit.setText('413289060')
        pump(1.5)
        print('[AIS] 距离标签 =', win.laser_distance_label.text())
        print('[AIS] 结果标签 =', win.ais_result_label.text().replace('\n', ' '))
    except Exception as exc:
        print('[AIS] MMSI 联动失败:', exc)

    # ── 2c. 点「执行综合测量」→ 出高度结论 ───────────────────────
    try:
        win.main_measure_btn.click()
        deadline = time.time() + 90
        while time.time() < deadline:
            pump(0.3)
            th = getattr(win, '_extract_thread', None)
            if th is None or not th.isRunning():
                break
        pump(1.0)
        ships = getattr(win, '_last_ships_info', None) or []
        print(f'[测量] 状态栏 = {win.status_label.text()}')
        print(f'[测量] 结果框 = {win.ships_result_text.toPlainText()[:300]}')
        print(f'[测量] _last_ships_info = {len(ships)} 艘')
        for s in ships:
            height = getattr(s, 'height', None)
            raw = getattr(s, 'raw_height', None)
            err = getattr(s, 'error_analysis', None) or {}
            print(f'[测量] 高度 {height} m（原始 {raw} m）  '
                  f'改正 {err.get("final_formula", "")}  '
                  f'e1={err.get("e1_edge")} e2={err.get("e2_attitude")} '
                  f'e_total={err.get("e_total")}')
    except Exception as exc:
        print('[测量] 失败:', exc)

    # 保存最终标注画面
    try:
        lbl = win.frame_label
        getter = getattr(lbl, 'source_pixmap', None)
        pix = getter() if getter is not None else lbl.pixmap()
        if pix is not None and not pix.isNull():
            path = os.path.join(out_dir, 'annotated.png')
            pix.save(path)
            print('[截图] 标注画面 ->', path, pix.width(), 'x', pix.height())
        else:
            print('[截图] 画面为空')
    except Exception as exc:
        print('[截图] 失败:', exc)

# ── 3. 逐个标签页截图 ───────────────────────────────────────────
tabs = getattr(win, 'tab_widget', None)
if tabs is not None:
    for i in range(tabs.count()):
        title = tabs.tabText(i)
        tabs.setCurrentIndex(i)
        pump(0.4)
        safe = title.replace('/', '_')
        path = os.path.join(out_dir, f'tab_{i}_{safe}.png')
        try:
            win.grab().save(path)
            print(f'[截图] {title} -> {path}')
        except Exception as exc:
            print(f'[截图] {title} 失败: {exc}')

print('[完成] 输出目录:', out_dir)
