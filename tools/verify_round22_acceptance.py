# tools/verify_round22_acceptance.py
"""
第二十二轮（12 条需求）验收脚本：逐条核对，不做简化实现。

  1  视频播放完成后不自动重播
  2  精度统计里「指标样本（可直接填写【参考真值】以计算绝对精度）」整块删除
  3  参考图全屏 ↔ 待测画面互换；画中画是可拖动浮窗（单击仍可全屏/互换）
  4  超限预警不再提示「等级按【绝对高度】判定…」「事件产生后默认是【待处理】…」
  5  检测结果不再提示 AIS 四步；「执行综合测量与高度计算」按钮加注
  6  超高事件检索：不相关 MMSI 查不到、勾选「只看待处理」有数据；
     「确认选中」→「处理选中」、「全部确认」→「全部处理」
  7  检测信息卡片按交付样例排版（船舶 1 / 置信度 / 高度 / MMSI / …）
  8  原始高度＝检测框像素高度；改正后高度＝精化上下边缘之差＋姿态改正
  9  角点检测范围限定在船舶检测框 ±N 像素内
 10  可视化待检画面可左右**和**上下拖动改变范围
 11  指标图表保留六张（三行两列）；参考提示一行给出改正前后**像素**参考值
 12  逐条修复、不简化：以上 11 条全部有可执行断言

用法：
    python tools/verify_round22_acceptance.py
"""
import os
import sys
import tempfile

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


def read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as fh:
        return fh.read()


# ===========================================================================
# 需求 1：视频播放完成后不自动重播
# ===========================================================================
section('需求1：视频播放完毕后不自动重播')


def _req1():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.threads.video import VideoProcessThread

    # ---- 造一段 8 帧的小视频 ----
    tmpdir = tempfile.mkdtemp(prefix='r22video_')
    path = os.path.join(tmpdir, 'tiny.mp4')
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30.0,
                             (160, 120))
    for i in range(8):
        frame = np.full((120, 160, 3), 30, np.uint8)
        cv2.putText(frame, f'F{i}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (220, 220, 220), 2)
        writer.write(frame)
    writer.release()

    class _StubRecognizer:
        def recognize_from_image(self, img):
            return {}

    class _StubDetector:
        use_super_resolution = False
        use_image_enhancement = False
        use_segmentation = False
        use_waterline_detection = False
        sr_method = 'bicubic'
        sr_methods = []
        sr_scale = 2.0
        enhancement_methods = []
        draw_options = {}
        _param_recognizer = _StubRecognizer()

        def detect_ships(self, *a, **kw):
            return None, [], {}

        def detect_in_rois(self, *a, **kw):
            return []

        def get_error_correction_details(self):
            return {}

        def set_source_context(self, *a, **kw):
            pass

        def set_erase_regions(self, *a, **kw):
            pass

    thread = VideoProcessThread(path, _StubDetector(), {}, detect_hz=1)
    frames = []
    finished = {'n': 0}
    thread.frame_signal.connect(lambda *a: frames.append(a[0]))
    thread.finished_signal.connect(lambda: finished.__setitem__('n',
                                                                finished['n'] + 1))
    thread.start()
    # 第二十七轮：播完之后线程**不退出**，停在"片尾待命"，
    # 所以这里等的是"播完信号"而不是"线程结束"。
    for _ in range(300):
        app.processEvents()
        if finished['n'] > 0:
            break
        import time as _t
        _t.sleep(0.02)
    import time as _t
    _t.sleep(0.3)
    app.processEvents()

    check('需求1：播完后标记了 playback_finished', thread.playback_finished is True)
    check('需求1：自然播完时发出了一次 finished_signal', finished['n'] == 1,
          str(finished['n']))
    # 8 帧的视频若自动重播，会收到 16 帧（末尾还会多补发一次最后一帧）
    check('需求1：帧数与视频实际帧数一致（没有从头再播一遍）',
          len(frames) == 9, f'收到 {len(frames)} 帧 / 视频 8 帧 + 末尾补发 1 帧')
    # 第二十七轮：播完后线程停在"片尾待命"，等待用户拖进度条
    check('需求1（第二十七轮）：播完后线程仍在运行（可拖进度条回看）',
          thread.isRunning())
    thread.stop()
    thread.wait(3000)
    check('需求1（第二十七轮）：调用 stop() 后线程能正常退出',
          not thread.isRunning())

    src = read(os.path.join('UI', 'threads', 'video.py'))
    check('需求1：读帧失败处是直接 break（不再重新打开视频）',
          'self.playback_finished = True' in src
          and '视频播放完毕 —— **不再自动从头重播**' in src)
    # 只有用户拖进度条时才会 seek，播放循环里没有"回到第 0 帧"的复位
    check('需求1：源码里没有"回到第 0 帧重新播放"的复位逻辑',
          'CAP_PROP_POS_FRAMES, 0' not in src
          and 'CAP_PROP_POS_FRAMES,0' not in src)
    check('需求1：播完保留最后一帧（不刷成黑屏）',
          'self.frame_signal.emit(self._last_display_frame' in src)

    media = read(os.path.join('UI', 'mixins', 'media_ops.py'))
    check('需求1：界面收到播完信号后提示"不自动重播"',
          '视频播放完毕（不自动重播' in media
          and 'finished_signal.connect(self._on_video_finished)' in media)


# ===========================================================================
# 需求 2：精度统计「指标样本」整块删除
# ===========================================================================
section('需求2：精度统计的「指标样本」整块功能已删除')


def _req2():
    from PyQt5.QtWidgets import QApplication, QLabel, QPushButton
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.panels_stats import AccuracyStatsPanel

    panel = AccuracyStatsPanel(db_manager=None)

    # 界面上不能还有「指标样本」标题的分组
    titles = []
    for box in panel.findChildren(QLabel):
        titles.append(box.text())
    for btn in panel.findChildren(QPushButton):
        titles.append(btn.text())
    check('需求2：界面上不再出现「指标样本（可直接填写【参考真值】…）」',
          not any('可直接填写【参考真值】' in t for t in titles),
          str([t for t in titles if '参考真值' in t][:3]))
    check('需求2：不再有「应用到选中航迹」批量按钮',
          not any('应用到选中航迹' in t for t in titles))
    check('需求2：不再有逐格填写真值的样本表控件',
          not hasattr(panel, 'sample_table')
          and not hasattr(panel, 'sample_view')
          and not hasattr(panel, 'sample_group'))

    src = read(os.path.join('UI', 'panels_stats.py'))
    code_lines = [ln for ln in src.splitlines()
                  if not ln.strip().startswith('#')]
    code = '\n'.join(code_lines)
    check('需求2：源码里不再有「应用到选中航迹」按钮',
          '应用到选中航迹' not in code)
    check('需求2：源码里不再有逐格编辑真值的表格控件',
          'sample_table' not in code and 'setEditTriggers' not in code)

    # 数据仍然入库、导出照旧可用（删的是"逐格填写"这块界面，不是数据）
    check('需求2：样本导出功能仍保留',
          hasattr(panel, 'export_csv') and '导出指标样本' in src)
    check('需求2：样本仍然写入数据库',
          'insert_metric_sample' in src)


# ===========================================================================
# 需求 3 / 10：画中画浮窗可拖动（左右 + 上下），单击仍可互换/全屏
# ===========================================================================
section('需求3&10：画中画是可拖动浮窗，单击仍可全屏/互换')


def _pip_press(label, pos):
    from PyQt5.QtCore import QPoint, QEvent, Qt
    from PyQt5.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.MouseButtonPress, pos, Qt.LeftButton,
                     Qt.LeftButton, Qt.NoModifier)
    label.mousePressEvent(ev)


def _pip_move(label, pos):
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.MouseMove, pos, Qt.LeftButton,
                     Qt.LeftButton, Qt.NoModifier)
    label.mouseMoveEvent(ev)


def _pip_release(label, pos):
    from PyQt5.QtCore import QEvent, Qt
    from PyQt5.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.MouseButtonRelease, pos, Qt.LeftButton,
                     Qt.NoButton, Qt.NoModifier)
    label.mouseReleaseEvent(ev)


def _req3():
    from PyQt5.QtCore import Qt, QPoint
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.dialogs import PiPDisplayLabel

    label = PiPDisplayLabel()
    label.resize(600, 400)
    pm = label.pixmap() or None
    label.set_pip_pixmap(pm if pm is not None else _dummy_pixmap(),
                         '姿态参考图')

    moved = []
    clicked = []
    label.pip_moved.connect(lambda x, y: moved.append((x, y)))
    label.pip_clicked.connect(lambda: clicked.append(1))

    rect = label._pip_rect()
    start = QPoint(rect.x() + rect.width() // 2, rect.y() + rect.height() // 2)

    # ---- 左键按下 → 往左下拖 ----
    _pip_press(label, start)
    _pip_move(label, QPoint(start.x() - 120, start.y() + 60))
    _pip_release(label, QPoint(start.x() - 120, start.y() + 60))

    off = label.pip_offset()
    check('需求3&10：拖动改变了画中画的位置（左移 + 下移）',
          off[0] != 0 and off[1] != 0, f'offset={off}')
    check('需求3&10：拖动过程中发出了 pip_moved 信号', len(moved) >= 1,
          str(moved[-1] if moved else None))
    check('需求3&10：拖动（位移大于阈值）不算单击', len(clicked) == 0)

    new_rect = label._pip_rect()
    check('需求3&10：画中画矩形确实跟着移动了',
          new_rect.x() != rect.x() and new_rect.y() != rect.y(),
          f'{rect.x()},{rect.y()} → {new_rect.x()},{new_rect.y()}')

    # 拖到边界外要被夹住（不能拖出画面外）
    _pip_press(label, QPoint(new_rect.x() + 5, new_rect.y() + 5))
    _pip_move(label, QPoint(-500, -500))
    _pip_release(label, QPoint(-500, -500))
    clamped = label._pip_rect()
    check('需求3&10：画中画拖不出画面范围外',
          clamped.x() >= 0 and clamped.y() >= 0
          and clamped.x() + clamped.width() <= label.width()
          and clamped.y() + clamped.height() <= label.height(),
          f'{clamped.x()},{clamped.y()} / {label.width()}x{label.height()}')

    # ---- 单击（位移很小）应触发 pip_clicked ----
    clicked.clear()
    r2 = label._pip_rect()
    p0 = QPoint(r2.x() + r2.width() // 2, r2.y() + r2.height() // 2)
    _pip_press(label, p0)
    _pip_release(label, QPoint(p0.x() + 1, p0.y() + 1))
    check('需求3&10：单击画中画仍会触发 pip_clicked（可全屏/互换）',
          len(clicked) == 1, f'{len(clicked)}')

    # ---- 互换逻辑存在 ----
    view_src = read(os.path.join('UI', 'mixins', 'view_ops.py'))
    check('需求3：提供参考图 ↔ 待测画面的互换方法',
          'def swap_reference_and_measure' in view_src)
    check('需求3：画中画被点击时直接切换全屏（不再弹菜单）',
          'def _on_reference_pip_clicked' in view_src
          and '全屏查看姿态参考图' not in view_src)
    check('需求3：全屏参考图后画中画里换成待测画面',
          "set_pip_pixmap(source, '待测画面')" in view_src)


def _dummy_pixmap():
    from PyQt5.QtGui import QPixmap
    pm = QPixmap(160, 120)
    pm.fill()
    return pm


# ===========================================================================
# 需求 4：超限预警不再显示等级判定/待处理说明
# ===========================================================================
section('需求4：超限预警不再显示等级判定与待处理说明')


def _req4():
    from PyQt5.QtWidgets import QApplication, QLabel
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.panels_alert import AlertPanel

    panel = AlertPanel(db_manager=None)

    texts = [lb.text() for lb in panel.findChildren(QLabel)]
    joined = '\n'.join(texts)
    check('需求4：界面上不再有「等级按【绝对高度】判定」提示',
          '等级按' not in joined and '绝对高度】判定' not in joined,
          joined[:120])
    check('需求4：界面上不再有「事件产生后默认是【待处理】」提示',
          '事件产生后' not in joined and '默认是' not in joined)
    check('需求4：没有 level_hint 之类的说明标签',
          not hasattr(panel, 'level_hint'))

    src = read(os.path.join('UI', 'panels_alert.py'))
    check('需求4：预警面板源码里也没有这两段提示文案',
          '等级按' not in src and '事件产生后' not in src)


# ===========================================================================
# 需求 5：检测结果去掉 AIS 提示；测量按钮加注
# ===========================================================================
section('需求5：检测结果去掉 AIS 流程提示，测量按钮加注')


def _req5():
    from PyQt5.QtWidgets import QApplication, QLabel, QPushButton
    app = QApplication.instance() or QApplication(sys.argv[:1])

    src = read(os.path.join('UI', 'mixins', 'ui_builders.py'))

    check('需求5：没有 ais_hint_label 这类流程提示标签',
          'ais_hint_label' not in src)
    check('需求5：「执行综合测量与高度计算」按钮标题带注',
          '（图片检测需点击该按钮）' in src)

    # 界面上不存在"浏览AIS数据 / 加载数据 / 输入MMSI / 确认目标"这类**提示文字**
    # （按钮本身还在 —— 用户要点「加载数据」导入 CSV，那是功能不是提示）
    for name in ('UI/mixins/result_ops.py', 'UI/main_window.py',
                 'UI/mixins/ui_builders.py'):
        text = read(os.path.join(*name.split('/')))
        for phrase in ('ais_hint', '浏览AIS数据', '浏览 AIS 数据'):
            check(f'需求5：{name} 里没有「{phrase}」提示',
                  phrase not in text)

    # 按钮标题（用构造出的控件不方便，这里核对源码里的标题字符串）
    import re
    m = re.search(r'QPushButton\(\s*"([^"]*综合测量[^"]*)"', src)
    check('需求5：按钮文案正是交付要求的写法',
          m is not None and '（图片检测需点击该按钮）' in m.group(1),
          m.group(1) if m else '未找到')

    # 检测结果区不再出现 AIS 提示
    res_src = read(os.path.join('UI', 'mixins', 'result_ops.py'))
    for phrase in ('输入MMSI', '输入 MMSI', '确认目标'):
        check(f'需求5：检测结果区没有「{phrase}」提示',
              phrase not in res_src)


# ===========================================================================
# 需求 6：超高事件检索 bug + 按钮改名
# ===========================================================================
section('需求6：超高事件检索修正 + 按钮改名')


def _req6():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.panels_alert import AlertPanel

    panel = AlertPanel(db_manager=None)

    check('需求6：「确认选中」已改名为「处理选中」',
          panel.ack_btn.text() == '处理选中', panel.ack_btn.text())
    check('需求6：「全部确认」已改名为「全部处理」',
          panel.ack_all_btn.text() == '全部处理', panel.ack_all_btn.text())

    rows = [
        {'session_id': 's1', 'event_time': '2026-01-01 10:00:00',
         'mmsi': '413289060', 'height_m': 31.2, 'frame_index': 1,
         'alert_level': '一级', 'source_type': 'image', 'acknowledged': 0},
        {'session_id': 's1', 'event_time': '2026-01-01 10:00:05',
         'mmsi': '413289060', 'height_m': 30.8, 'frame_index': 2,
         'alert_level': '二级', 'source_type': 'video', 'acknowledged': 1},
        {'session_id': 's1', 'event_time': '2026-01-01 10:00:09',
         'mmsi': '999999999', 'height_m': 29.5, 'frame_index': 3,
         'alert_level': '一级', 'source_type': 'image', 'acknowledged': 0},
    ]

    out = AlertPanel._filter_local(rows, {'mmsi': '413289060'})
    check('需求6：完整 MMSI 精确命中', len(out) == 2, str(len(out)))

    out = AlertPanel._filter_local(rows, {'mmsi': '4132'})
    check('需求6：不相关/不完整的 MMSI 查不到别人的数据',
          len(out) == 0, str([r['mmsi'] for r in out]))

    out = AlertPanel._filter_local(rows, {'mmsi': '4132890'})
    check('需求6：少一位的 MMSI 也查不到（不是前缀模糊匹配）',
          len(out) == 0, str([r['mmsi'] for r in out]))

    out = AlertPanel._filter_local(rows, {'acknowledged': 0})
    check('需求6：勾选「只看待处理」仍能查到待处理记录',
          len(out) == 2 and all(r['acknowledged'] == 0 for r in out),
          str([r['acknowledged'] for r in out]))
    check('需求6：「只看待处理」不会带出已处理记录',
          all(r['acknowledged'] == 0 for r in out))

    # 数据库侧同样是精确匹配
    mgr_src = read(os.path.join('Core', 'database', 'manager.py'))
    start = mgr_src.find('def query_over_height_events')
    body = mgr_src[start:start + 3000]
    check('需求6：数据库查询用 mmsi = ?（精确匹配，不是 LIKE）',
          'mmsi = ?' in body and 'LIKE' not in body.upper().replace('ALERT_LEVEL', ''))

    # 筛选条件确实带上了 acknowledged=0
    filters = panel._collect_filters()
    panel.filter_pending_only.setChecked(True)
    filters = panel._collect_filters()
    check('需求6：勾选「只看待处理」会带上 acknowledged=0',
          filters.get('acknowledged') == 0, str(filters))
    panel.filter_pending_only.setChecked(False)


# ===========================================================================
# 需求 7：检测信息卡片格式
# ===========================================================================
section('需求7：检测信息卡片按交付样例排版')


def _req7():
    from PyQt5.QtWidgets import QApplication, QTextEdit
    from PyQt5.QtCore import Qt
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.mixins.result_ops import ResultOpsMixin
    from Core.measurement.types import ShipDetectionResult

    ship = ShipDetectionResult(
        bbox=(511, 411, 1178, 586), confidence=0.87, height=21.72,
        y_water=586, y_top=411, used_distance=1076.0, mmsi='413289060',
        raw_height=21.65, smoothed_height=22.55,
        edge_info={'waterline_method': 'density_collapse',
                   'waterline_confidence': 0.55},
        error_analysis={'correction_amount': 0.0648,
                        'correction_ratio': 0.30},
    )

    class _Win(ResultOpsMixin):
        def __init__(self):
            self.ships_result_text = QTextEdit()
            self.detector = None

    win = _Win()
    html = win._ship_card_html(ship, 0, {
        'surface': '#fff', 'surface_alt': '#eee', 'border': '#ccc',
        'text': '#111', 'text2': '#222', 'text3': '#666',
        'accent': '#06c', 'accent_soft': '#eef',
        'danger': '#c00', 'danger_soft': '#fee', 'warning': '#e90',
    }, title='船舶 1')

    import re
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    from card_format import card_rows, row_items, row_labels

    rows = card_rows(html)
    items = [row_items(r) for r in rows]
    check('需求7：卡片是四行（表头 + 明细两行 + 判据/透视一行）',
          len(rows) == 4, f'{len(rows)} 行')
    check('需求7：表头一行是 船号 + 置信度 / 高度 / MMSI',
          len(items) == 4
          and items[0] and items[0][0] == '船舶 1'
          and row_labels(items[0][1:]) == ['置信度', '高度', 'MMSI'],
          str(items[0] if items else []))
    check('需求7：明细第一行是 原始高度 / 测量高度 / 平滑高度',
          len(items) == 4
          and row_labels(items[1]) == ['原始高度', '测量高度', '平滑高度'],
          str(items[1] if len(items) > 1 else []))
    check('需求7：明细第二行是 改正量 / 距离 / 水线方法 / 水线置信度',
          len(items) == 4
          and row_labels(items[2]) == ['改正量', '距离', '水线方法', '水线置信度'],
          str(items[2] if len(items) > 2 else []))
    check('需求7：第四行是 水线判据 / 透视偏差（第二十八轮新增）',
          len(items) == 4
          and row_labels(items[3]) == ['水线判据', '透视偏差'],
          str(items[3] if len(items) > 3 else []))
    check('需求7：卡片标题是「船舶 1」', '船舶 1' in html)
    check('需求7：卡片不再用表格排版（Qt 富文本表格会把中文压成竖排）',
          '<table' not in html and '<td' not in html and 'colspan' not in html, '')

    check('需求7：置信度按百分比显示', '87%' in html)
    check('需求7：高度带单位', '21.72 m' in html)
    check('需求7：MMSI 显示船号', '413289060' in html)
    check('需求7：原始高度 / 测量高度 / 平滑高度都在',
          '21.65 m' in html and '21.72 m' in html and '22.55 m' in html)
    check('需求7：距离显示米', '1076 m' in html)
    check('需求7：改正量带符号与百分比',
          '+0.0648 m' in html and '+0.30%' in html, )
    check('需求7：水线方法显示中文名', '密度塌陷法' in html)
    check('需求7：水线置信度按百分比显示', '55%' in html)
    check('需求7：不再显示检测框坐标', '检测框 (' not in html and '511' not in html)


# ===========================================================================
# 需求 8：原始高度 / 改正后高度的口径
# ===========================================================================
section('需求8：原始高度＝检测框像素高度，改正后＝精化边缘＋姿态改正')


def _req8():
    det_src = read(os.path.join('Core', 'measurement', 'detector.py'))

    check('需求8：改正前用检测框像素高度（bbox 下沿−上沿）',
          'pixel_height_bbox = int(bbox_y2 - bbox_y1)' in det_src
          and 'raw_height = model.metric_height(pixel_height_bbox)' in det_src)
    check('需求8：改正后起点是精化上下边缘之差',
          'pixel_height_final = y_water_final - y_top_final' in det_src
          and 'refined_height = model.metric_height(pixel_height_final)'
          in det_src)
    check('需求8：开启误差改正时才叠姿态改正量',
          'self.height_corrector.correct_height(' in det_src)
    check('需求8：关闭误差改正时仍给精化后的高度（不退回检测框）',
          'corrected_height = refined_height' in det_src)
    check('需求8：结果里同时保留改正前/改正后的像素高度',
          'raw_pixel_height=' in det_src and 'pixel_height=' in det_src)

    types_src = read(os.path.join('Core', 'measurement', 'types.py'))
    check('需求8：结果对象带 raw_height / raw_pixel_height 字段',
          'raw_height' in types_src and 'raw_pixel_height' in types_src
          and 'pixel_height' in types_src)

    # 针孔模型：H = h·d/f，纯像素口径换算
    from Core.measurement.geometry import PinholeHeightModel
    model = PinholeHeightModel({'f_y': 1000.0, 'used_distance': 500.0})
    check('需求8：测高模型可用（像素高度 × 距离 / 焦距）',
          hasattr(model, 'metric_height'))
    check('需求8：H = h·d/f 换算正确（100 px → 50 m）',
          abs(model.metric_height(100.0) - 50.0) < 1e-6,
          str(model.metric_height(100.0)))

    # 卡片上「原始高度」取的是 raw_height
    res_src = read(os.path.join('UI', 'mixins', 'result_ops.py'))
    check('需求8：卡片「原始高度」用 ship.raw_height',
          'raw_height_text = f"{ship.raw_height:.2f} m"' in res_src)
    check('需求8：卡片「测量高度」用 ship.height（改正后）',
          'height_text = f"{ship.height:.2f} m"' in res_src)


# ===========================================================================
# 需求 9：角点检测范围限定在检测框 ±N 像素
# ===========================================================================
section('需求9：角点检测限定在船舶检测框 ±N 像素内')


def _req9():
    from Core.correction.attitude import ShipAttitudeErrorCorrector

    corr = ShipAttitudeErrorCorrector()

    check('需求9：改正器有角点检测范围参数',
          hasattr(corr, 'roi_expand_px') and hasattr(corr, 'set_roi_expand_px'))
    corr.set_roi_expand_px(12)
    check('需求9：范围值可设置', float(corr.roi_expand_px) == 12.0,
          str(corr.roi_expand_px))

    h, w = 400, 600
    roi = (250, 150, 350, 300)          # x1, y1, x2, y2
    gray = np.full((h, w), 200, np.uint8)
    cv2.putText(gray, 'OSD TEXT 12345', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, 20, 2, cv2.LINE_AA)

    mask = corr._current_detection_mask((h, w), [roi], gray_cur=gray)
    ok = mask is not None and mask.shape == (h, w)
    check('需求9：能生成当前帧的角点检测掩码', ok)
    if not ok:
        return

    allowed = mask > 0
    x1, y1, x2, y2 = roi
    pad = int(corr.roi_expand_px)
    outside = allowed.copy()
    outside[max(0, y1 - pad):min(h, y2 + pad + 1),
            max(0, x1 - pad):min(w, x2 + pad + 1)] = False
    check('需求9：掩码严格限制在检测框 ±N 像素内',
          int(outside.sum()) == 0, f'越界像素 {int(outside.sum())}')

    # 文字区域不能成为角点
    text_area = allowed[20:60, 0:400]
    check('需求9：画面里的文字没有被放进检测掩码',
          int(text_area.sum()) == 0, f'文字区像素 {int(text_area.sum())}')

    src = read(os.path.join('Core', 'correction', 'attitude.py'))
    check('需求9：match_keypoints 走受限掩码',
          'cur_mask = self._current_detection_mask(' in src)
    # 角点检测的两个入口都必须带掩码，不允许"整帧 ORB 兜底"
    for fn_name in ('match_keypoints', 'compute_relative_pose'):
        start = src.find(f'def {fn_name}')
        body = src[start:start + 4000]
        end = body.find('\n    def ')
        if end > 0:
            body = body[:end]
        check(f'需求9：{fn_name} 内没有整帧 ORB 兜底',
              'detectAndCompute(gray_cur, None)' not in body
              and 'detectAndCompute(gray, None)' not in body)

    det_src = read(os.path.join('Core', 'measurement', 'detector.py'))
    check('需求9：检测器提供角点范围设置接口',
          'def set_corner_roi_expand_px' in det_src)

    ui_src = read(os.path.join('UI', 'mixins', 'ui_builders.py'))
    check('需求9：界面有「角点检测扩展」设置项',
          'corner_roi_expand_spin' in ui_src)
    feat_src = read(os.path.join('UI', 'mixins', 'features_ops.py'))
    check('需求9：角点范围与边缘 ROI 扩展保持同一数值',
          '_sync_corner_roi_expand' in feat_src
          and '_sync_seg_roi_expand' in feat_src)


# ===========================================================================
# 需求 10：待检画面可上下左右拖动
# ===========================================================================
section('需求10：可视化待检画面可上下左右拖动')


def _req10():
    from PyQt5.QtCore import Qt, QPoint
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.dialogs import PiPDisplayLabel

    label = PiPDisplayLabel()
    label.resize(600, 400)
    label.set_pip_pixmap(_dummy_pixmap(), '参考图')

    rect = label._pip_rect()
    start = QPoint(rect.x() + 10, rect.y() + 10)

    # 纯水平拖动
    _pip_press(label, start)
    _pip_move(label, QPoint(start.x() - 60, start.y()))
    _pip_release(label, QPoint(start.x() - 60, start.y()))
    dx = label.pip_offset()[0]
    check('需求10：可以左右拖动', dx < 0, f'dx={dx}')

    # 纯垂直拖动
    _pip_press(label, QPoint(start.x() - 60, start.y()))
    _pip_move(label, QPoint(start.x() - 60, start.y() + 45))
    _pip_release(label, QPoint(start.x() - 60, start.y() + 45))
    off = label.pip_offset()
    check('需求10：可以上下拖动', off[1] > 0, f'dy={off[1]}')

    src = read(os.path.join('UI', 'dialogs.py'))
    check('需求10：鼠标移动事件被接管（mouseMoveEvent 存在）',
          'def mouseMoveEvent' in src
          and '_set_pip_offset' in src)
    check('需求10：位置偏移对外可读（供界面其它地方使用）',
          'def pip_offset' in src)


# ===========================================================================
# 需求 11：六张图（三行）+ 参考提示一行给出像素参考值
# ===========================================================================
section('需求11：指标图表六张三行 + 参考提示同行给出像素参考值')


def _req11():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.panels_stats import AccuracyStatsPanel

    panel = AccuracyStatsPanel(db_manager=None)

    charts = getattr(panel, '_chart_widgets', [])
    check('需求11：保留四张图（第二十七轮去掉两张像素误差图）',
          len(charts) == 4, str(len(charts)))
    names = ['实时高度曲线', '像素数值曲线', '相对误差曲线（高度）',
             '绝对误差分布（高度）']
    for i, (attr, name) in enumerate(zip(
            ['canvas_live', 'canvas_pixel', 'canvas_error',
             'canvas_hist'],
            names)):
        check(f'需求11：{name} 存在', hasattr(panel, attr))

    # 排布：两列两行（面板宽度足够时排两列）
    panel.resize(1400, 900)
    panel.charts_box.resize(1200, 800)
    panel._apply_chart_columns()
    layout = panel.charts_layout
    positions = {}
    for i, w in enumerate(charts):
        pos = layout.getItemPosition(layout.indexOf(w))
        positions[i] = (pos[0], pos[1])   # (row, col)
    rows = sorted({r for r, _ in positions.values()})
    cols = sorted({c for _, c in positions.values()})
    check('需求11：四张图排成两行', len(rows) == 2, str(rows))
    check('需求11：每行两张（两列）', len(cols) == 2, str(cols))
    check('需求11：第一行是实时高度曲线 + 像素数值曲线',
          positions[0] == (rows[0], 0) and positions[1] == (rows[0], 1),
          str([positions[0], positions[1]]))

    # 参考提示：四个参考值在同一行
    # （第二十五轮起写法改成「N个样本：高度参考（改正后/改正前） | 像素参考（改正后/改正前）」）
    label = panel.ref_value_label
    text = label.text()
    check('需求11：提示里有改正后/改正前的**高度**参考值',
          '高度参考' in text and '改正后' in text and '改正前' in text, text)
    check('需求11：提示里还有改正后/改正前的**像素**参考值',
          '像素参考' in text and 'px' in text, text)
    check('需求11：四个参考值写在同一个标签里（同一行）',
          '\n' not in text, text)

    src = read(os.path.join('UI', 'panels_stats.py'))
    check('需求11：统计后确实算出两个像素参考值',
          'raw_pixel_reference = (sum(raw_pixels) / len(raw_pixels)' in src
          and 'pixel_reference' in src)
    check('需求11：像素参考值写回样本',
          'pixel_reference_height' in src
          and 'raw_pixel_reference_height' in src)


# ===========================================================================
# 需求 12：逐条核对 —— 覆盖度自检
# ===========================================================================
section('需求12：11 条需求均有可执行断言（覆盖度自检）')


def _req12():
    import inspect
    src = read(os.path.join('tools', 'verify_round22_acceptance.py'))
    fns = [name for name, obj in sorted(globals().items())
           if name.startswith('_req') and inspect.isfunction(obj)]
    check('需求12：12 条需求各有独立验收函数', len(fns) == 12, str(fns))
    check('需求12：脚本确实逐条核对（不是空壳）',
          src.count('check(') >= 40, f'断言 {src.count("check(")} 条')


def main():
    for fn in (_req1, _req2, _req3, _req4, _req5, _req6, _req7, _req8,
               _req9, _req10, _req11, _req12):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f'{fn.__name__} 执行异常', False, repr(exc))

    print('\n' + '=' * 60)
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    if FAIL:
        print('\n失败项：')
        for name in FAIL:
            print('  ✗ ' + name)
    else:
        print('全部通过 ✔')
    print('=' * 60)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
