# tools/verify_round2_acceptance.py
"""
第二轮（19 条需求）验收脚本：逐条在**真实运行的界面**上核对。

覆盖 18 条功能需求（对应需求清单 1 ~ 18），每条都落到真实代码路径上：

  1  硬件接口区只保留一行
  2  AIS 路径启动时不预填
  3  检测框字体够大、且不显示模型名
  4  航迹尾迹＝滑动窗口（同色线，超出只留最新）
  5  默认 100% 缩放 + 顶部缩放滑条
  6  路径跟着项目走（源码里不写死盘符）
  7  黑暗主题真的生效
  8  去雾用暗通道先验（何凯明 CVPR）
  9  复位（确认）功能的用法写在界面上
  10 预警等级阈值可手动设置（非 1 m 步进）
  11 多船颜色互不相同
  12 参考图画中画 + 角点只在检测框附近
  13 尾迹数量默认 10 且支持手动输入
  14 上下边缘 ROI 精细分割
  15 信息标注不用箭头指向
  16 手动填了距离就不再提示"没有距离"
  17 视频逐帧 OCR，并把结果实时回填到手动参数区
  18 手动绘制矩形框 → 框内检测 + 跟踪（多框、不影响自动检测）

用法：
    python tools/verify_round2_acceptance.py
"""
import os
import re
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import cv2

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


SAMPLE_DIR = os.path.join(ROOT, 'test_example_data')
SAMPLE_IMG = os.path.join(SAMPLE_DIR, '413289060示例数据.jpg')


def _pick_sample_mp4():
    """挑一个真实存在的示例视频。

    示例视频被拆分/改名过（例如 `413289060示例数据片段1.mp4`），
    写死文件名会让视频相关的验收项全部假失败。
    """
    preferred = os.path.join(SAMPLE_DIR, '413289060示例数据.mp4')
    if os.path.exists(preferred):
        return preferred
    if not os.path.isdir(SAMPLE_DIR):
        return preferred
    for name in sorted(os.listdir(SAMPLE_DIR)):
        if name.lower().endswith('.mp4'):
            return os.path.join(SAMPLE_DIR, name)
    return preferred


SAMPLE_MP4 = _pick_sample_mp4()


def pump(app, seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


# ======================================================================
# A. 源码层合规（不需要界面）
# ======================================================================
section('A. 源码层合规扫描')

# ---- 需求 6：路径必须跟着项目走，不能写死盘符 --------------------
# 只针对"代码里真正用到的字符串"（用 ast 取，排除注释与文档字符串）。
# 系统字体目录（C:/Windows/Fonts/...）是操作系统资源，不是项目路径，不算。
import ast  # noqa: E402

drive_re = re.compile(r'[A-Za-z]:\\\\')
project_re = re.compile(r'(Ship_Height_Caculate|Ship_Project[/\\])')
offenders = []
for base in ('UI', 'Core'):
    for dirpath, _dirs, files in os.walk(os.path.join(ROOT, base)):
        for fn in files:
            if not fn.endswith('.py'):
                continue
            path = os.path.join(dirpath, fn)
            try:
                tree = ast.parse(open(path, 'r', encoding='utf-8',
                                      errors='ignore').read())
            except SyntaxError:
                continue
            docstrings = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.ClassDef,
                                     ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = getattr(node, 'body', None)
                    if body and isinstance(body[0], ast.Expr) and \
                            isinstance(body[0].value, ast.Constant) and \
                            isinstance(body[0].value.value, str):
                        docstrings.add(id(body[0].value))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if id(node) in docstrings:
                        continue
                    if drive_re.search(node.value) or project_re.search(node.value):
                        offenders.append(
                            f'{os.path.relpath(path, ROOT)}:{node.lineno}')
check('需求6：UI/Core 源码里没有写死的数据路径（盘符 / 项目目录）',
      not offenders, ', '.join(offenders[:5]))

# 运行期：界面上的数据库 / 日志路径必须来自 app_paths（即跟着项目走）
from Core.utils.app_paths import get_database_path, get_logs_dir  # noqa: E402
check('需求6：数据库路径由 app_paths 推导（跟着项目走）',
      os.path.normcase(get_database_path()).startswith(os.path.normcase(ROOT)),
      get_database_path())
check('需求6：日志目录由 app_paths 推导（跟着项目走）',
      os.path.normcase(get_logs_dir()).startswith(os.path.normcase(ROOT)),
      get_logs_dir())

# ---- 需求 8：去雾必须是暗通道先验 --------------------------------
from Core.enhancement.image_enhancement import ImageEnhancer  # noqa: E402
enh = ImageEnhancer()
check('需求8：去雾器提供暗通道计算', hasattr(enh.dehazer, 'get_dark_channel'))
hazy = np.full((120, 160, 3), 220, dtype=np.uint8)
hazy[:, :, 2] = 250
hazy[40:80, 40:80] = (30, 40, 50)
out = enh.dehazer.dehaze(hazy)
check('需求8：dehaze 输出合法且与输入不同',
      out is not None and out.shape == hazy.shape and not np.array_equal(out, hazy),
      f'均值 {hazy.mean():.1f} → {out.mean():.1f}')

# ---- 需求 15：信息标注不用箭头指向 ------------------------------
# 检测框旁的信息卡片（_draw_ship_label / _draw_label_card）不再画箭头连线。
import Core.measurement.drawing as drawing  # noqa: E402
import inspect  # noqa: E402
label_src = inspect.getsource(drawing._draw_ship_label) + \
    inspect.getsource(drawing._draw_label_card)
check('需求15：检测框信息卡片不再用箭头指向检测框',
      'draw_arrow' not in label_src)

# ---- 需求 3：标注文字里不能出现模型名 ----------------------------
# 只看**真正会被画到画面上**的代码（跳过注释行）
model_words = ('yolo11n', 'yolo11', 'seg_sft', '.pt')
code_lines = []
for raw in open(drawing.__file__, 'r', encoding='utf-8'):
    stripped = raw.strip()
    if stripped.startswith('#') or stripped.startswith('"""') or stripped.startswith("'''"):
        continue
    code_lines.append(raw)
draw_txt = '\n'.join(code_lines).lower()
hits = [w for w in model_words if w in draw_txt]
check('需求3：标注绘制代码里不含模型名', not hits, str(hits))


# ======================================================================
# B. 界面默认状态
# ======================================================================
section('B. 界面默认状态（离屏运行）')

from PyQt5.QtWidgets import QApplication, QDoubleSpinBox  # noqa: E402

from UI.style import enable_high_dpi_scaling  # noqa: E402

enable_high_dpi_scaling()
app = QApplication(sys.argv[:1])

from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.measurement.detector import ShipDetector  # noqa: E402
from UI.main_window import create_main_window  # noqa: E402

detector = ShipDetector(model_path=find_model_file('best.pt'))
app, win = create_main_window(detector)
win.resize(1500, 950)
win.show()
pump(app, 0.6)

# ---- 需求 2：AIS 路径启动不预填 ----------------------------------
ais_path = win.ais_csv_edit.text().strip()
check('需求2：启动后 AIS 文件路径为空', ais_path == '', repr(ais_path))

# ---- 需求 1：硬件接口区只保留一行 -------------------------------
hw_texts = []
for name in dir(win):
    obj = getattr(win, name, None)
    try:
        if hasattr(obj, 'text') and isinstance(obj, (type(win.ais_csv_edit),)):
            hw_texts.append((name, obj.text()))
    except Exception:
        pass
banned = [t for t in hw_texts if '接口层已就绪' in t[1] or '真实串口' in t[1]]
check('需求1：界面不再显示「接口层已就绪 / 真实串口」', not banned, str(banned))
hw_switches = [n for n in ('hardware_enable_checkbox', 'hardware_laser_checkbox',
                           'hardware_ptz_checkbox', 'hardware_camera_checkbox')
               if getattr(win, n, None) is not None]
check('需求1：硬件区保留 4 个开关（同一行）', len(hw_switches) == 4, str(hw_switches))

# ---- 需求 5：默认 100% 缩放 + 缩放滑条只在「设置」里 --------------
from UI.scale_slider import ScaleSlider  # noqa: E402
sliders = win.findChildren(ScaleSlider)
slider = sliders[0] if sliders else None
check('需求5：存在缩放滑条', slider is not None, f'{len(sliders)} 个')
settings_panel = getattr(win, 'settings_panel', None)
check('需求5：缩放滑条位于「设置」页内',
      settings_panel is not None and slider is not None and
      slider in settings_panel.findChildren(ScaleSlider))
check('需求5：顶栏不再放缩放滑条',
      getattr(win, 'top_scale_slider', None) is None)
if slider is not None:
    check('需求5：缩放滑条默认 100%', slider.value() == 100, str(slider.value()))
    check('需求5：滑条行程 50% ~ 150%',
          slider.slider.minimum() == 50 and slider.slider.maximum() == 150,
          f'{slider.slider.minimum()}~{slider.slider.maximum()}')

# ---- 需求 13：航迹条数默认 1（第二十四轮）且可手动输入 -----------
# 「尾迹点数」的默认值第九轮由 10 改为 30：尾迹的可见长度 ≈ 点数 ÷ 检测
# 频率，1 Hz 检测时 10 个点只有 10 秒航迹，远处慢船的尾迹短到看不见
# （用户反馈"轨迹显示还是没有体现"）。下拉框仍可手动输入 1 ~ 50。
# 「航迹条数」（同时显示多少条历史航迹）第二十四轮由 10 改为 1：
# 启动时默认只显示 1 条，需要更多时可在下拉里选或直接输入数字。
tc = win.trail_count_combo
tp = win.trail_point_combo
check('需求13：航迹条数默认 1（第二十四轮由 10 改为 1）',
      tc.currentText() == '1', tc.currentText())
check('需求13：航迹条数可手动输入', tc.isEditable())
check('需求13：尾迹点数默认 30（第九轮为尾迹可见性修订）',
      tp.currentText() == '30', tp.currentText())
check('需求13：尾迹点数可手动输入', tp.isEditable())

# ---- 需求 14：上下边缘 ROI 扩展可调 -----------------------------
spin = getattr(win, 'seg_roi_expand_spin', None)
check('需求14：存在「上下边缘 ROI 扩展」输入框', spin is not None)
if spin is not None:
    check('需求14：默认扩展 12 px', spin.value() == 12, str(spin.value()))
    check('需求14：可手动设置扩展像素', spin.maximum() >= 50, str(spin.maximum()))

# ---- 需求 18：手动绘制检测框控件 --------------------------------
check('需求18：存在「绘制检测框」按钮', getattr(win, 'roi_draw_btn', None) is not None)
check('需求18：存在「清除检测框」按钮', getattr(win, 'roi_clear_btn', None) is not None)
check('需求18：存在检测框计数标签', getattr(win, 'roi_count_label', None) is not None)
draw_btn = getattr(win, 'roi_draw_btn', None)
if draw_btn is not None:
    check('需求18：按钮文案用「检测框」而不是「ROI」',
          '检测框' in draw_btn.text() and 'ROI' not in draw_btn.text().upper(),
          draw_btn.text())
clear_btn = getattr(win, 'roi_clear_btn', None)
if clear_btn is not None:
    check('需求18：清除按钮文案用「检测框」',
          '检测框' in clear_btn.text(), clear_btn.text())
cnt = getattr(win, 'roi_count_label', None)
if cnt is not None:
    check('需求18：计数标签显示「检测框」',
          '检测框' in cnt.text(), cnt.text())

# ---- 需求 10：预警阈值可手动设置 --------------------------------
from UI.panels_alert import _AddLevelDialog  # noqa: E402
dlg = _AddLevelDialog('四级', 30.0)
check('需求10：新增等级用 QDoubleSpinBox（可填小数）',
      isinstance(dlg.value_spin, QDoubleSpinBox))
check('需求10：阈值步进为 0.1 m（不是 1 m）',
      dlg.value_spin.singleStep() <= 0.5, str(dlg.value_spin.singleStep()))
check('需求10：阈值保留 2 位小数', dlg.value_spin.decimals() == 2)
dlg.deleteLater()

# ---- 需求 9：复位（确认）功能用法写在界面上 ----------------------
tip_found = False
alert_panel = getattr(win, 'alert_panel', None)
for owner, btn_name in ((win, 'banner_reset_btn'),
                        (alert_panel, 'banner_reset_btn'),
                        (alert_panel, 'reset_btn')):
    if owner is None:
        continue
    btn = getattr(owner, btn_name, None)
    if btn is None:
        continue
    tip = btn.toolTip() or ''
    # 第二十二轮：文案统一用「处理」（"确认"与"已处理"混用看不清会发生什么）
    if btn.text() and ('处理' in btn.text() or '复位' in btn.text()) and len(tip) >= 8:
        tip_found = True
        print(f'  · {btn_name} 文案="{btn.text()}" 提示="{tip[:70]}"')
check('需求9：处理（复位/确认）按钮有明确用法说明', tip_found)

# ---- 需求 7：黑暗主题真的生效 -----------------------------------
from UI.style import apply_theme, THEME_DARK, THEME_LIGHT  # noqa: E402
try:
    dark_on = apply_theme(app, THEME_DARK)
    pump(app, 0.3)
    sheet = app.styleSheet()
    dark_ok = bool(dark_on) and ('#0' in sheet or '18, 18' in sheet or '20, 20' in sheet)
    check('需求7：切换黑暗主题后样式表真的变了', dark_ok,
          f'dark={dark_on} 样式表长度={len(sheet)}')
    apply_theme(app, THEME_LIGHT)
    pump(app, 0.2)
except Exception as exc:
    check(f'需求7：主题切换执行: {exc}', False)


# ======================================================================
# C. 运行时行为
# ======================================================================
section('C. 运行时行为')

# ---- 需求 11：不同船舶颜色不同 ----------------------------------
from Core.measurement.drawing import assign_track_colors, TRACK_PALETTE  # noqa: E402
ids = [1, 13, 25, 37, 49]
cmap = assign_track_colors(ids)
slots = [cmap[i] for i in ids]
check('需求11：同一帧内 5 条航迹拿到互不相同的颜色槽位',
      len(set(slots)) == len(ids), str(slots))
check('需求11：调色板容量足够', len(TRACK_PALETTE) >= len(ids))

# ---- 需求 4：尾迹是滑动窗口（超出只留最新） ---------------------
detector.set_draw_options(show_trails=True, max_trails=3, max_trail_points=4)
trails = detector.get_track_trails(max_trails=3, max_points=4)
check('需求4：get_track_trails 按 max_points 截断（滑动窗口）',
      all(len(v) <= 4 for v in trails.values()),
      str({k: len(v) for k, v in trails.items()}))

# ---- 需求 16：手动填了距离就不再提示"没有距离" -----------------
win.current_image_path = SAMPLE_IMG
win.distance_m = 0.0
win._extracted_params = {}
win.manual_override_checkbox.setChecked(True)
mw = win.manual_input_widgets.get('laser_distance')
if mw is not None:
    mw.setText('888.0')
win._manual_dirty_keys.add('laser_distance')
calls = []
win._detect_with_distance = lambda p, d, distance_source=None: calls.append((p, d, distance_source))
win._on_main_measure_clicked()
ok16 = bool(calls) and abs(calls[0][1] - 888.0) < 1e-6
check('需求16：手动距离被采用，不再报"没有距离"', ok16,
      f'calls={calls} 状态={win.status_label.text()!r}')
check('需求16：状态栏没有"没有距离"的报错',
      '没有距离' not in win.status_label.text(), win.status_label.text())
# 复原
win.manual_override_checkbox.setChecked(False)
win._extracted_params = {}

# ---- 需求 17 / 18：视频逐帧 OCR + 视频模式 ROI -------------------
ocr_calls = {'n': 0}
orig_recognize = detector._param_recognizer.recognize_from_image


def counting_recognize(img):
    ocr_calls['n'] += 1
    return orig_recognize(img)


detector._param_recognizer.recognize_from_image = counting_recognize

ocr_seen = []
try:
    win._on_ocr_params_only_signal_spy = None
except Exception:
    pass

win._on_file_dropped(SAMPLE_MP4)
pump(app, 1.0)
thread = getattr(win, 'video_thread', None)
check('需求17/18：视频线程已启动', thread is not None and thread.isRunning())

# 手动画一个 ROI（直接走线程接口，等价于界面拖拽后的下发）
if thread is not None:
    thread.set_manual_rois([(500, 380, 1200, 640)])
    check('需求18：ROI 已下发到视频线程', thread._manual_rois == [(500, 380, 1200, 640)],
          str(thread._manual_rois))

deadline = time.time() + 40
while time.time() < deadline:
    pump(app, 0.3)
    if ocr_calls['n'] >= 3:
        break
check('需求17：视频中 OCR 被反复触发（不只第一帧）', ocr_calls['n'] >= 3,
      f'OCR 调用 {ocr_calls["n"]} 次')

if thread is not None:
    deadline = time.time() + 40
    roi_res = []
    while time.time() < deadline:
        pump(app, 0.3)
        roi_res = getattr(thread, '_last_roi_results', None) or []
        if roi_res:
            break
    n_roi_ships = sum(len(r.get('ships') or []) for r in roi_res)
    check('需求18：视频模式在 ROI 内检出目标', n_roi_ships >= 1,
          f'ROI 结果 {len(roi_res)} 个，检出 {n_roi_ships} 艘')

# ---- 需求 4（续）：视频跑过之后，尾迹必须是滑动窗口 ---------------
#
# 注意：这里**必须等**尾迹出现再断言，不能"检测完就查"。
# 视频检测是 1 Hz，而且**第一帧**要额外付模型/分割/ORB 的一次性开销
# （实测 ~3.4 s），尾迹要等同一条船被**关联命中 2 次**才会出现 ——
# 也就是说最早也要等到第二次检测完成（实测 ~12 s）。
# 以前的写法把"OCR 调了几次"当前置条件，等 OCR 够了就断言，
# 于是 OCR 一变快（识别阈值修好、det 改成长边封顶之后），
# 断言就跑在尾迹出现之前，测试反而变红了 —— 与被测功能无关。
detector.set_draw_options(show_trails=True, max_trails=5, max_trail_points=6)
trails = detector.get_track_trails()
deadline = time.time() + 40
while time.time() < deadline and not trails:
    pump(app, 0.3)
    trails = detector.get_track_trails()
over = {k: len(v) for k, v in trails.items() if len(v) > 6}
point_counts = {k: len(v) for k, v in trails.items()}
check('需求4：尾迹点数不超过设定值（滑动窗口，超出只留最新）', not over,
      str(point_counts))
check('需求4：视频跑过后确实有航迹历史', len(trails) > 0,
      f'{len(trails)} 条航迹')

# ---- 需求 12：参考图画中画 + 角点只在检测框附近 ----------------
img = cv2.imread(SAMPLE_IMG)
ref_img = cv2.imread(os.path.join(SAMPLE_DIR, '413289060示例数据0.jpg'))
boxes = [(511, 411, 1178, 586)]
try:
    detector.set_attitude_reference_image(ref_img if ref_img is not None else img,
                                          distance=None)
    ok_ref = True
except Exception as exc:
    ok_ref = False
    print('  参考图设置失败:', exc)
check('需求12：参考图可载入检测器', ok_ref)

win._reference_image = ref_img if ref_img is not None else img
win._current_measure_image = img
win._update_reference_panel(img.copy(), {'valid': True})
label = win.frame_label
pip = getattr(label, '_pip_pixmap', None)
check('需求12：参考图以画中画形式叠在主画面上', pip is not None and not pip.isNull())

info = detector.get_attitude_match_points(img, roi_boxes=boxes)
cur_pts = info.get('current_points') or []
check('需求12：能检出角点', len(cur_pts) > 0,
      f"{info.get('num_matches')} 个匹配点，角点 {len(cur_pts)} 个，"
      f"reason={info.get('reason')}")
inside = all(any(bx1 - 5 <= px <= bx2 + 5 and by1 - 5 <= py <= by2 + 5
                  for (bx1, by1, bx2, by2) in boxes) for (px, py) in cur_pts)
check('需求12：角点只在检测框附近检出（OSD 文字不算角点）', inside,
      f'共 {len(cur_pts)} 个角点，全部落在检测框内={inside}')
win._reference_image = None

# ---- 需求 18（图片模式）：画框 → 框内检测，不影响自动检测 ---------
detector.set_manual_rois([])
_, auto_before, params = detector.detect_ships(img, 100.0)
detector.set_manual_rois([(480, 380, 1210, 620)])
res = detector.detect_in_rois(img, [(480, 380, 1210, 620)], params=params, distance_m=100.0)
roi_ships = (res[0].get('ships') if res else []) or []
_, auto_after, _ = detector.detect_ships(img, 100.0)
same = [tuple(s.bbox) for s in auto_before] == [tuple(s.bbox) for s in auto_after]
check('需求18：ROI 检出目标', len(roi_ships) >= 1, f'{len(roi_ships)} 艘')
check('需求18：ROI 检测不影响自动检测结果', same)
detector.clear_manual_rois()

# ---- 需求 14：上下边缘 ROI 精细分割 ------------------------------
from Core.segmentation.segmenter import ShipSegmenter  # noqa: E402
seg = ShipSegmenter()
bbox = (511, 411, 1178, 586)
r_off = seg.segment(img, bbox, edge_roi_expand_px=0)
r_on = seg.segment(img, bbox, edge_roi_expand_px=12)
check('需求14：开启边缘 ROI 后下边缘置信度不下降',
      float(r_on.bottom_confidence) >= float(r_off.bottom_confidence),
      f"bottom_conf {r_off.bottom_confidence} → {r_on.bottom_confidence}")
check('需求14：上下边缘都落在检测框上下边缘附近',
      abs(int(r_on.y_top) - bbox[1]) < 60 and
      abs(int(r_on.y_bottom) - bbox[3]) < 60,
      f"top={r_on.y_top} bottom={r_on.y_bottom}")
check('需求14：备注里记录了边缘 ROI 的贡献',
      '边缘ROI' in (r_on.notes or ''), r_on.notes[-60:])

try:
    win.stop_video()
except Exception:
    pass

# ======================================================================
print('\n=== 汇总 ===')
print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
for f in FAIL:
    print('  失败：' + f)
sys.exit(1 if FAIL else 0)
