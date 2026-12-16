# tools/verify_round24_acceptance.py
"""
第二十四轮（4 条需求）验收脚本：逐条核对，不做简化实现。

用户原话（2026-12-01）：

  1. 视频播放时，我暂停播放后，我拖动进度条，视频就自动播放了，
     但其实功能按键还是显示要点击播放，按理说我暂停播放后，
     拖动进度条，不应该自动播放的；
  2. 船舶检测结果显示信息格式类似如下：

         船舶 1    置信度：85%    高度：24.04 m    MMSI：413289060
         原始高度：21.39 m    测量高度：24.04 m    平滑高度：23.77 m
         改正量：+2.6497 m (+12.39%)    距离：1108 m    水线方法：光流法    水线置信度：36%

  3. 航迹条数，启动项目时默认显示 1 条，但可设置（现在默认是 10）；
  4. 设置中，不显示提示：（智测千帆——基于视觉感知的 XXXX，
     本页面所有设置 xxxx）等信息。

核验口径：

  A. 进度条：拖动前是暂停 → 释放后**仍然暂停**（不自动播放），
     按钮文案 / 状态栏与真实状态一致；拖动前在播放 → 释放后继续播放；
     并且暂停状态下跳转要**真的把目标帧画出来**（以前被"吃掉"，
     画面停在跳转前那一帧）。
  B. 卡片：严格按用户给的样例排版 —— 三行、每项「标签：数值」同行；
     不用表格 / colspan；渲染后不竖排、不横向溢出。
  C. 航迹条数：启动默认 1；仍可手动输入（1 ~ 100）；下拉里也有多个档位。
  D. 设置页：不再显示「智测千帆——……本页面所有设置……」这段提示。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round24_acceptance.py
"""
import os
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tools'))

PASS, FAIL = [], []

# QApplication 必须**全程持有引用** ——
# 一旦它被回收，底下所有控件（C++ 对象）会一起被销毁，
# 之后访问 QSlider 就会报 "wrapped C/C++ object has been deleted"。
_APP = None


def app():
    """全局唯一的 QApplication（离屏）"""
    global _APP
    if _APP is None:
        from PyQt5.QtWidgets import QApplication
        _APP = QApplication.instance() or QApplication(sys.argv[:1])
    return _APP


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as fh:
        return fh.read()


# ======================================================================
# A. 需求 1：暂停后拖动进度条不自动播放
# ======================================================================
section('A. 需求1：暂停状态下拖动进度条不再自动播放')


class _FakeThread:
    """够用的假视频线程"""

    def __init__(self, paused=False, total=1000):
        self.pause = paused
        self.total_frames = total
        self.fps = 25.0
        self.seeked = None
        self.is_running = True

    def seek_to_frame(self, f):
        self.seeked = f

    def toggle_pause(self):
        self.pause = not self.pause


def _make_stub_win(paused):
    from PyQt5.QtWidgets import QSlider, QLabel, QPushButton
    from PyQt5.QtCore import Qt
    from UI.mixins.media_ops import MediaOpsMixin
    from UI.mixins.common import VIDEO_SLIDER_RANGE

    app()

    class _Win(MediaOpsMixin):
        def __init__(self):
            self.video_slider = QSlider(Qt.Horizontal)
            self.video_slider.setMaximum(VIDEO_SLIDER_RANGE)
            self.pause_video_btn = QPushButton("暂停")
            self.status_label = QLabel("播放中...")
            self.open_img_btn = QPushButton("打开图片")
            self.open_video_btn = QPushButton("打开视频")
            self._slider_pressed = False
            self._slider_pause_before = False
            self.video_thread = _FakeThread(paused=paused)

    return _Win()


def _req1_ui():
    # ---- 场景 A：拖动前是**暂停** ----
    win = _make_stub_win(paused=True)
    win.video_slider.setValue(300)
    win._on_slider_pressed()
    check('需求1：按下进度条时先记住拖动前的状态（暂停）',
          win._slider_pause_before is True, str(win._slider_pause_before))
    check('需求1：按下进度条时视频先暂停',
          win.video_thread.pause is True, str(win.video_thread.pause))

    win._on_slider_released()
    check('需求1：拖动前是暂停 → 释放后**仍然暂停**（不自动播放）',
          win.video_thread.pause is True, str(win.video_thread.pause))
    check('需求1：释放后仍然按住了目标帧（确实跳转了）',
          win.video_thread.seeked == 300, str(win.video_thread.seeked))
    check('需求1：按钮文案与真实状态一致（暂停时显示「播放」）',
          win.pause_video_btn.text() == '播放', win.pause_video_btn.text())
    check('需求1：状态栏与真实状态一致（显示「已暂停」）',
          '已暂停' in win.status_label.text(), win.status_label.text())

    # ---- 场景 B：拖动前在**播放** ----
    win = _make_stub_win(paused=False)
    win.video_slider.setValue(700)
    win._on_slider_pressed()
    win._on_slider_released()
    check('需求1：拖动前在播放 → 释放后继续播放',
          win.video_thread.pause is False, str(win.video_thread.pause))
    check('需求1：播放时按钮文案是「暂停」',
          win.pause_video_btn.text() == '暂停', win.pause_video_btn.text())
    check('需求1：播放时状态栏是「播放中」',
          '播放中' in win.status_label.text(), win.status_label.text())

    # ---- 源码层面：不再有"释放时无条件恢复播放" ----
    src = read(os.path.join('UI', 'mixins', 'media_ops.py'))
    body = src.split('def _on_slider_released', 1)[1].split('\n    def ', 1)[0]
    check('需求1：释放逻辑不再无条件写死 pause = False',
          'pause = False' not in body, '')
    check('需求1：释放逻辑按拖动前的状态恢复',
          '_slider_pause_before' in body, '')
    check('需求1：暂停 / 播放状态由同一个函数同步到界面',
          'def _sync_pause_ui' in src
          and body.count('_sync_pause_ui(') == 1, '')

    # ---- 主窗口确实初始化了"拖动前状态"字段 ----
    mw = read(os.path.join('UI', 'main_window.py'))
    check('需求1：主窗口初始化了 _slider_pause_before',
          'self._slider_pause_before = False' in mw, '')

    # ---- 点击暂停按钮也走同一套同步逻辑 ----
    check('需求1：暂停按钮切换后同步界面状态',
          '_sync_pause_ui(' in src, '')


def _req1_thread():
    """暂停状态下跳转：要真的把目标帧画出来，而且**保持暂停**"""
    import cv2
    import numpy as np
    from unittest.mock import patch
    from UI.threads import video as video_mod

    qapp = app()

    frames = [np.full((120, 160, 3), i, np.uint8) for i in range(12)]

    class _FakeCap:
        def __init__(self):
            self.pos = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(len(frames))
            if prop == cv2.CAP_PROP_FPS:
                return 25.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return float(frames[0].shape[1])
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return float(frames[0].shape[0])
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.pos * 40.0
            return 0.0

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
                return True
            return False

        def read(self):
            if self.pos >= len(frames):
                return False, None
            f = frames[self.pos].copy()
            self.pos += 1
            return True, f

        def release(self):
            pass

    class _FakeParamRecognizer:
        def recognize_from_image(self, img):
            class _R:
                success = False
                params = {}
            return _R()

    class _FakeDetector:
        use_super_resolution = False
        use_image_enhancement = False
        use_optical_flow = False
        use_waterline_detection = True
        use_segmentation = True
        enhancement_methods = []
        sr_methods = []
        sr_scale = 2.0
        draw_options = {}
        _param_recognizer = _FakeParamRecognizer()

        def set_source_context(self, *a, **k):
            pass

        def detect_ships(self, frame, distance_m, manual_params=None,
                         distance_source=None, draw=True):
            if draw:
                raise AssertionError("视频线程不应重复绘图")
            return frame, [], {}

    cap = _FakeCap()
    th = video_mod.VideoProcessThread('fake.mp4', _FakeDetector(), {},
                                      detect_hz=0.05)
    th.pause = True
    th._should_seek = True
    th.target_frame = 5

    got = []
    errors = []
    th.frame_signal.connect(lambda frame, *a: got.append(frame))
    th.error_signal.connect(lambda msg: errors.append(msg))

    with patch.object(video_mod.cv2, 'VideoCapture', lambda p: cap):
        th.start()
        deadline = time.time() + 10.0
        while time.time() < deadline and not got and not errors:
            qapp.processEvents()
            time.sleep(0.02)
        for _ in range(20):
            qapp.processEvents()

        check('需求1：暂停状态下跳转没有报错', not errors, str(errors))
        check('需求1：暂停状态下跳转**真的把目标帧画出来了**',
              bool(got) and int(got[0][0, 0, 0]) == 5,
              f'收到 {len(got)} 帧'
              + (f'，首像素={int(got[0][0, 0, 0])}' if got else ''))
        check('需求1：跳转后**仍然保持暂停**（没有自动播放）',
              th.pause is True, str(th.pause))
        check('需求1：帧号停在跳转后的那一帧',
              th.frame_count == 6, str(th.frame_count))

        th.is_running = False
        th.wait(3000)

    # ---- 源码层面：暂停分支不再把跳转"吃掉" ----
    src = read(os.path.join('UI', 'threads', 'video.py'))
    check('需求1：暂停分支里有"跳转后读帧并渲染"的处理',
          'if seeked:' in src and '暂停状态下跳转' in src, '')


# ======================================================================
# B. 需求 2：检测结果卡片按用户样例排版
# ======================================================================
section('B. 需求2：检测结果卡片按样例（三行、每项「标签：数值」）')


def _sample_card_html():
    from UI.mixins.result_ops import ResultOpsMixin
    from UI.style import html_tokens
    from Core.measurement.types import ShipDetectionResult

    ship = ShipDetectionResult(
        bbox=(511, 411, 1178, 586), confidence=0.85, height=24.04,
        y_water=586, y_top=411, used_distance=1108.0, mmsi='413289060',
        raw_height=21.39, smoothed_height=23.77,
        edge_info={'waterline_method': 'optical_flow',
                   'waterline_confidence': 0.36},
        error_analysis={'correction_amount': 2.6497,
                        'correction_ratio': 12.39},
    )

    class _Stub:
        detector = None

    return ResultOpsMixin._ship_card_html(_Stub(), ship, 0, html_tokens(),
                                          title='船舶 1')


def _req2():
    from card_format import card_rows, row_items, row_labels

    html = _sample_card_html()

    check('需求2：卡片不用表格排版（Qt 富文本表格会把中文压成竖排）',
          '<table' not in html and '<td' not in html, '')
    check('需求2：卡片不用 colspan（跨列同样会竖排）',
          'colspan' not in html, '')

    rows = card_rows(html)
    check('需求2：卡片是四行（表头 + 明细两行 + 判据/透视一行）',
          len(rows) == 4, f'{len(rows)} 行')

    items = [row_items(r) for r in rows]

    check('需求2：第一行 = 船舶 1 / 置信度 / 高度 / MMSI',
          len(items) == 4
          and items[0] == ['船舶 1', '置信度：85%', '高度：24.04 m',
                           'MMSI：413289060'],
          str(items[0] if items else []))
    check('需求2：第二行 = 原始高度 / 测量高度 / 平滑高度',
          len(items) == 4
          and items[1] == ['原始高度：21.39 m', '测量高度：24.04 m',
                           '平滑高度：23.77 m'],
          str(items[1] if len(items) > 1 else []))
    check('需求2：第三行 = 改正量 / 距离 / 水线方法 / 水线置信度',
          len(items) == 4
          and items[2] == ['改正量：+2.6497 m (+12.39%)', '距离：1108 m',
                           '水线方法：光流法', '水线置信度：36%'],
          str(items[2] if len(items) > 2 else []))
    check('需求2：第四行 = 水线判据 / 透视偏差（第二十八轮新增）',
          len(items) == 4
          and row_labels(items[3]) == ['水线判据', '透视偏差'],
          str(items[3] if len(items) > 3 else []))

    check('需求2：每行的标签顺序正确',
          len(items) == 4
          and row_labels(items[0][1:]) == ['置信度', '高度', 'MMSI']
          and row_labels(items[1]) == ['原始高度', '测量高度', '平滑高度']
          and row_labels(items[2]) == ['改正量', '距离', '水线方法', '水线置信度'],
          '')

    # ---- 每一项都是「标签：数值」同行、整体不换行 ----
    check('需求2：除船号外每一项都是「标签：数值」同行',
          all('：' in x for row in items for x in row[1:]),
          str([x for row in items for x in row[1:] if '：' not in x]))
    check('需求2：每一项整体 nowrap（不会被拆成两行）',
          all("<span style='white-space: nowrap;'>" in r for r in rows), '')
    check('需求2：行与行之间有分隔线（三道）',
          html.count('border-bottom') == 3, f'{html.count("border-bottom")} 道')

    # ---- 数值口径 ----
    check('需求2：置信度按百分比显示', '85%' in html)
    check('需求2：MMSI 显示船号', '413289060' in html)
    check('需求2：改正量带符号、绝对值与百分比',
          '+2.6497 m' in html and '+12.39%' in html)
    check('需求2：水线方法显示中文名', '光流法' in html)
    check('需求2：水线置信度按百分比显示', '36%' in html)
    check('需求2：不再显示检测框像素坐标', '检测框 (' not in html)

    # ---- 真的渲染一次：不能竖排、不能横向溢出 ----
    from PyQt5.QtWidgets import QTextEdit
    app()

    def _doc_size(h, width):
        e = QTextEdit()
        e.setFixedWidth(width)
        e.setHtml(h)
        d = e.document()
        d.setTextWidth(width)
        return d.size().height(), d.idealWidth()

    wide_h, _ = _doc_size(html, 900)
    check('需求2：结果面板实际宽度下是四行（没有竖排）',
          0 < wide_h <= 5 * 26, f'{wide_h:.0f}px')

    narrow_h, narrow_w = _doc_size(html, 430)
    check('需求2：窄容器下会换行但不成倍暴涨',
          0 < narrow_h <= 8 * 26, f'{narrow_h:.0f}px')
    check('需求2：宽度不超过容器（不横向溢出）',
          narrow_w <= 431, f'理想宽度 {narrow_w:.0f}px / 容器 430px')

    # ---- 源码层面 ----
    src = read(os.path.join('UI', 'mixins', 'result_ops.py'))
    card_src = src.split('def _ship_card_html', 1)[1].split('\n    def ', 1)[0]
    check('需求2：卡片源码里不再拼装表格',
          '<table' not in card_src and '<td' not in card_src, '')


# ======================================================================
# C & D. 需求 3 / 4：航迹条数默认值、设置页提示（需要真实主窗口）
# ======================================================================
section('C&D. 需求3/4：航迹条数默认值、设置页提示（离屏真实主窗口）')


def _req34(win):
    # ---- 需求 3：航迹条数默认 1，且仍可设置 ----
    combo = getattr(win, 'trail_count_combo', None)
    check('需求3：存在「航迹条数」下拉框', combo is not None)
    if combo is not None:
        check('需求3：启动默认显示 1 条（第二十四轮由 10 改为 1）',
              combo.currentText() == '1', combo.currentText())
        check('需求3：仍可手动输入条数', combo.isEditable())
        from PyQt5.QtGui import QIntValidator
        v = combo.validator()
        check('需求3：输入被限制在 1 ~ 100 的整数',
              isinstance(v, QIntValidator)
              and v.bottom() == 1 and v.top() == 100,
              f'{type(v).__name__} {getattr(v, "bottom", lambda: "?")()}'
              f'~{getattr(v, "top", lambda: "?")()}')
        opts = [combo.itemText(i) for i in range(combo.count())]
        check('需求3：下拉里有多个可选档位',
              len(opts) >= 3 and '1' in opts, str(opts))
        check('需求3：下拉里有提示（说明默认 1、可以输入）',
              '1' in (combo.toolTip() or ''), repr(combo.toolTip()))

    src = read(os.path.join('UI', 'mixins', 'ui_builders.py'))
    check('需求3：源码里的兜底默认值也是 1（不是 10）',
          'count = 1' in src and 'count = 10' not in src, '')

    # ---- 需求 4：设置页不再显示「智测千帆——…本页面所有设置…」 ----
    panel = getattr(win, 'settings_panel', None)
    check('需求4：能拿到设置页面板', panel is not None)
    texts = []
    if panel is not None:
        from PyQt5.QtWidgets import QLabel
        for lb in panel.findChildren(QLabel):
            texts.append(lb.text())
    joined = '\n'.join(texts)
    check('需求4：设置页里不再显示「智测千帆」字样',
          '智测千帆' not in joined, joined[:200])
    check('需求4：设置页里不再显示「本页面所有设置」字样',
          '本页面所有设置' not in joined, joined[:200])
    check('需求4：设置页里不再出现「基于视觉感知的」字样',
          '基于视觉感知的' not in joined, joined[:200])

    psrc = read(os.path.join('UI', 'panels_settings.py'))
    # 只看**可执行代码**（去掉注释行）——
    # 注释里还留着"当初删掉的是哪句话"的说明，那是给人看的，不是界面文案
    code_lines = [ln for ln in psrc.splitlines()
                  if not ln.strip().startswith('#')]
    psrc_code = '\n'.join(code_lines)
    check('需求4：设置页源码里不再有那段提示文案',
          '智测千帆' not in psrc_code and '本页面所有设置' not in psrc_code, '')
    check('需求4：版权 / 版本信息仍保留在窗口标题栏',
          '智测千帆' in read(os.path.join('UI', 'main_window.py')), '')


# ======================================================================
def main():
    _req1_ui()
    _req1_thread()
    _req2()

    section('界面部分（离屏运行真实主窗口）')
    from UI.style import enable_high_dpi_scaling
    enable_high_dpi_scaling()
    qapp = app()

    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector
    from UI.main_window import create_main_window

    detector = ShipDetector(model_path=find_model_file('best.pt'))
    _, win = create_main_window(detector)
    win.resize(1500, 950)
    win.show()
    for _ in range(30):
        qapp.processEvents()

    _req34(win)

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
