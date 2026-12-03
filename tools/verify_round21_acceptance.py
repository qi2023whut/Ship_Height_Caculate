# tools/verify_round21_acceptance.py
"""
第二十一轮（6 条需求）验收脚本：逐条核对，不做简化实现。

  1  检测结果卡片：测量参数按语义**分组对齐**排版，字段不再自由散布
  2  检测结果卡片：最底部那行「检测框 (x1, y1) → (x2, y2)」整个删除
  3  AIS 距离提取：「目标在库中」与「距离:xxx m …」合并到同一行显示
  4  姿态参考图：点画中画可全屏查看参考图，此时待测画面退成画中画
  5  清除参考图片时，画中画必须一起消失（手动参考图 + 视频自动参考帧两条路）
  6  AIS 子模块补上「下一步做什么」的操作提示

用法：
    python tools/verify_round21_acceptance.py
"""
import os
import re
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def _make_ship():
    from Core.measurement.types import ShipDetectionResult
    ship = ShipDetectionResult(
        bbox=(538, 417, 1164, 586), confidence=0.87, height=12.34,
        y_water=586, y_top=417, used_distance=1500.0,
        mmsi='413289060', raw_height=11.82)
    ship.error_analysis = {'correction_amount': 0.1234, 'correction_ratio': 1.04}
    ship.smoothed_height = 12.30
    ship.segmentation_info = {'valid': True, 'delta_h_edge': 1.25,
                              'y_top': 417, 'y_bottom': 586, 'pixel_height': 169}
    ship.edge_info = {'waterline_method': 'optical_flow', 'waterline_confidence': 0.86}
    return ship


def _card_html(ship=None, title='船舶 1'):
    from UI.mixins.result_ops import ResultOpsMixin
    from UI.style import html_tokens

    class _Stub:
        pass

    ship = ship if ship is not None else _make_ship()
    return ResultOpsMixin._ship_card_html(_Stub(), ship, 0, html_tokens(), title=title)


# ======================================================================
# A. 需求 1：卡片参数分组对齐
# ======================================================================
section('A. 需求1：检测结果卡片按语义分组对齐排版')


def _req1():
    """第二十四轮起卡片改成 **表头一行 + 明细两行**、每项「标签：数值」同行

    · 表头一行：船号 | 置信度 | 高度 | MMSI
    · 明细第一行：原始高度 | 测量高度 | 平滑高度
    · 明细第二行：改正量 | 距离 | 水线方法 | 水线置信度

    每项整体 nowrap（不会被竖排），行与行之间用分隔线。
    """
    html = _card_html()

    check('需求1：卡片里没有 colspan（Qt 跨列会把中文挤成竖排）',
          'colspan' not in html, '')
    check('需求1：卡片不再用表格排版（Qt 富文本表格会把中文压成竖排）',
          '<table' not in html and '<td' not in html, '')

    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    from card_format import card_rows, row_items, row_labels

    rows = card_rows(html)
    check('需求1：卡片是四行（表头 + 明细两行 + 判据/透视一行）',
          len(rows) == 4, f'{len(rows)} 行')

    items = [row_items(r) for r in rows]
    check('需求1：表头一行是 船号 + 置信度 / 高度 / MMSI',
          len(items) == 4
          and items[0] and items[0][0] == '船舶 1'
          and row_labels(items[0][1:]) == ['置信度', '高度', 'MMSI'],
          str(items[0] if items else []))
    check('需求1：明细第一行是 原始高度 / 测量高度 / 平滑高度',
          len(items) == 4
          and row_labels(items[1]) == ['原始高度', '测量高度', '平滑高度'],
          str(items[1] if len(items) > 1 else []))
    check('需求1：明细第二行是 改正量 / 距离 / 水线方法 / 水线置信度',
          len(items) == 4
          and row_labels(items[2]) == ['改正量', '距离', '水线方法', '水线置信度'],
          str(items[2] if len(items) > 2 else []))
    check('需求1：第四行是 水线判据 / 透视偏差（第二十八轮新增）',
          len(items) == 4
          and row_labels(items[3]) == ['水线判据', '透视偏差'],
          str(items[3] if len(items) > 3 else []))

    expect = ['置信度', '高度', 'MMSI', '原始高度', '测量高度',
              '平滑高度', '改正量', '距离', '水线方法', '水线置信度']
    flat = [x.split('：')[0] for row in items for x in row if x]
    check('需求1：全部 10 个字段都在卡片里',
          all(f in flat for f in expect), str(flat))

    for f in expect:
        check(f'需求1：字段「{f}」仍然展示', f'{f}：' in html, '')

    # 渲染后不能竖排
    from PyQt5.QtWidgets import QApplication, QTextEdit
    app = QApplication.instance() or QApplication(sys.argv[:1])

    def _doc_size(h, width=430):
        e = QTextEdit()
        e.setFixedWidth(width)
        e.setHtml(h)
        d = e.document()
        d.setTextWidth(width)
        return d.size().height(), d.idealWidth()

    # 结果面板实际宽度约 900 px —— 三行必须只占三行左右
    wide_h, _ = _doc_size(html, width=900)
    check('需求1：结果面板实际宽度下没有竖排（高度正常）',
          0 < wide_h <= 12 * 26, f'{wide_h:.0f}px')

    # 窄容器（430 px）下最多折行，绝不能是"一个字一行"的竖排
    narrow_h, narrow_w = _doc_size(html, width=430)
    check('需求1：窄容器下也没有竖排（高度没有成倍暴涨）',
          0 < narrow_h <= 24 * 26, f'{narrow_h:.0f}px')
    check('需求1：宽度不超过容器（不横向溢出）',
          narrow_w <= 431, f'理想宽度 {narrow_w:.0f}px / 容器 430px')

    # 每一项都要整体 nowrap —— 否则"标签：数值"自己会竖排
    check('需求1：每一项都是「标签：数值」同行且整体不换行',
          all("<span style='white-space: nowrap;'>" in r for r in rows), '')

    # 行与行之间要有分隔线
    check('需求1：四行之间有分隔线（三道）',
          html.count('border-bottom') == 3, f'{html.count("border-bottom")} 道')



# ======================================================================
# B. 需求 2：删除检测框坐标行
# ======================================================================
section('B. 需求2：卡片底部不再显示检测框像素坐标')


def _req2():
    html = _card_html()

    check('需求2：卡片里没有「检测框 (」坐标文本',
          '检测框 (' not in html and '检测框（' not in html, '')
    check('需求2：卡片里没有坐标箭头',
          '→' not in html and '->' not in html, '')
    check('需求2：卡片里没有「像素坐标」字样',
          '像素坐标' not in html, '')

    src = open(os.path.join(ROOT, 'UI', 'mixins', 'result_ops.py'),
               encoding='utf-8').read()
    check('需求2：结果卡片源码里不再拼装坐标文本',
          not re.search(r'检测框\s*\(\s*[\{0-9]', src), '')

    # 卡片总高度不能因为少了一行而异常（仍然完整渲染）
    from PyQt5.QtWidgets import QApplication, QTextEdit
    app = QApplication.instance() or QApplication(sys.argv[:1])
    e = QTextEdit()
    e.setFixedWidth(430)
    e.setHtml(html)
    e.document().setTextWidth(430)
    h = e.document().size().height()
    check('需求2：删掉坐标行后卡片仍能正常渲染',
          0 < h < 400, f'{h:.0f}px')


# ======================================================================
# C. 需求 3：AIS 状态与结果同一行
# ======================================================================
section('C. 需求3：AIS 状态提示与距离结果合并到同一行')


def _req3(win):
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance()

    check('需求3：MMSI 状态提示存在', hasattr(win, 'ais_mmsi_status'), '')
    check('需求3：距离结果提示存在', hasattr(win, 'ais_result_label'), '')

    check('需求3：状态提示**不换行**（同一行显示）',
          win.ais_mmsi_status.wordWrap() is False, '')
    check('需求3：结果提示**不换行**（同一行显示）',
          win.ais_result_label.wordWrap() is False, '')

    # 两个标签在几何上确实同一行
    def _same_row(a, b):
        tops = []
        bots = []
        for w in (a, b):
            tl = w.mapTo(win, w.rect().topLeft())
            br = w.mapTo(win, w.rect().bottomRight())
            tops.append(tl.y())
            bots.append(br.y())
        lo, hi = max(tops), min(bots)
        min_h = min(b - t for t, b in zip(tops, bots))
        return (hi - lo) >= min_h * 0.6, tops

    same, ys = _same_row(win.ais_mmsi_status, win.ais_result_label)
    check('需求3：状态提示与结果提示几何上同一行', same, f'y={ys}')
    check('需求3：两个提示不重叠',
          win.ais_mmsi_status.geometry().intersects(
              win.ais_result_label.geometry()) is False, '')

    # 模拟一次成功同步：结果里同时出现"距离"和"计算方式"，但**一行**
    win.ais_mmsi_status.setText('✅ 目标在库中')
    win.ais_result_label.setText('✅ 距离: 1523.4 m · 通过时间比例线性插值计算距离成功')
    for _ in range(20):
        app.processEvents()
    check('需求3：结果文字里距离与计算方式都在',
          '1523.4' in win.ais_result_label.text()
          and '插值' in win.ais_result_label.text(),
          repr(win.ais_result_label.text()))
    check('需求3：结果文字里没有换行符',
          '\n' not in win.ais_result_label.text(), '')
    check('需求3：状态图标保留',
          '✅' in win.ais_mmsi_status.text(), repr(win.ais_mmsi_status.text()))

    # 结果标签是 ElidedLabel：放不下时从尾部截断，而不是把卡片撑宽
    check('需求3：结果提示是 ElidedLabel（放不下就截断，不会撑宽布局）',
          type(win.ais_result_label).__name__ == 'ElidedLabel',
          type(win.ais_result_label).__name__)
    win.ais_result_label.setText('✅ 距离: 1523.4 m · ' + '通过时间比例线性插值计算距离成功' * 3)
    for _ in range(20):
        app.processEvents()
    check('需求3：超长结果文字被截断而不是换行',
          '\n' not in win.ais_result_label.text()
          and win.ais_result_label.width() <= win.ais_result_label.parentWidget().width() + 1,
          repr(win.ais_result_label.text()[:40]))

    # 源码：结果提示里不能再用 \n 拆行
    src = open(os.path.join(ROOT, 'UI', 'mixins', 'ais_ops.py'),
               encoding='utf-8').read()
    check('需求3：源码里距离结果不再用换行拼接',
          '✅ 距离:' in src and '\\n' not in
          src[src.find('✅ 距离:'):src.find('✅ 距离:') + 200].replace('\\r', ''),
          '')


# ======================================================================
# D. 需求 4：姿态参考图全屏
# ======================================================================
section('D. 需求4：点姿态参考图画中画可全屏查看参考图')


def _req4(win, app):
    from PyQt5.QtCore import QEvent, QPoint, Qt
    from PyQt5.QtGui import QMouseEvent

    label = win.frame_label
    check('需求4：画中画有 pip_clicked 信号',
          hasattr(label, 'pip_clicked'), '')

    # 先摆一张主画面 + 一张参考图
    frame = np.full((720, 1280, 3), 60, np.uint8)
    frame[200:500, 400:800] = (30, 90, 200)
    ref = np.full((400, 600, 3), 90, np.uint8)
    win.show_frame(frame)
    win._reference_image = ref
    win._reference_frame_numpy = ref
    win._pip_caption = '参考图 · 角点 12 个'
    win.show_reference_frame(ref)
    for _ in range(10):
        app.processEvents()
    check('需求4：参考图进了画中画', label.has_pip(), '')

    # ---- 点画中画 → 发出信号（先把主窗口的模态菜单断开，避免离屏卡死）----
    got = []
    try:
        label.pip_clicked.disconnect(win._on_reference_pip_clicked)
    except Exception:
        pass
    label.pip_clicked.connect(lambda: got.append(1))
    rect = label._pip_rect()
    check('需求4：画中画有可点击区域', rect is not None, str(rect))
    if rect is not None:
        # 第二十二轮起画中画是**可拖动的浮窗**：按下 → 拖动 → 松开算"拖动"，
        # 按下 → 松开（没移动）才算"单击"。所以这里要发按下 + 松开两个事件。
        pos = QPoint(int(rect.center().x()), int(rect.center().y()))
        ev = QMouseEvent(QEvent.MouseButtonPress, pos,
                         Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
        app.sendEvent(label, ev)
        ev = QMouseEvent(QEvent.MouseButtonRelease, pos,
                         Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
        app.sendEvent(label, ev)
        check('需求4：点画中画发出 pip_clicked', bool(got), '')

    # ---- 参考图全屏：主画面变参考图，待测画面变画中画 ----
    win.enter_reference_fullscreen()
    for _ in range(30):
        app.processEvents()
    check('需求4：进入参考图全屏模式', win._fs_reference_mode is True, '')
    check('需求4：全屏时画中画是「待测画面」',
          label.has_pip() and '待测' in (label.pip_caption() or ''),
          repr(label.pip_caption()))
    geo = label._pixmap_geometry()
    check('需求4：全屏时主画面有内容（参考图）', geo is not None, str(geo))
    if geo:
        check('需求4：主画面已铺满（不再是上一张待测图的比例）',
              geo[2] > 0 and geo[3] > 0, str(geo))

    # ---- 退出：画中画恢复成参考图 ----
    win.exit_fullscreen()
    for _ in range(30):
        app.processEvents()
    check('需求4：退出参考图全屏后模式复位',
          win._fs_reference_mode is False, '')
    check('需求4：退出后画中画恢复为参考图',
          label.has_pip() and '参考' in (label.pip_caption() or ''),
          repr(label.pip_caption()))

    # 主窗口确实接了画中画点击
    src = open(os.path.join(ROOT, 'UI', 'mixins', 'ui_builders.py'),
               encoding='utf-8').read()
    check('需求4：主窗口接上了画中画点击信号',
          'pip_clicked.connect' in src, '')
    vo = open(os.path.join(ROOT, 'UI', 'mixins', 'view_ops.py'),
              encoding='utf-8').read()
    # 第二十三轮起：点击画中画**直接**切换全屏，不再弹"全屏查看姿态参考图"菜单
    check('需求4：提供了参考图全屏入口（单击直接切换，不再弹菜单）',
          'def enter_reference_fullscreen' in vo
          and '全屏查看姿态参考图' not in vo, '')


# ======================================================================
# E. 需求 5：清除参考图时画中画一起消失
# ======================================================================
section('E. 需求5：清除参考图片时画中画一起消失')


def _req5(win, app):
    label = win.frame_label
    ref = np.full((400, 600, 3), 90, np.uint8)

    # ---- 手动参考图 ----
    win._reference_image = ref
    win._reference_frame_numpy = ref
    win.show_reference_frame(ref)
    for _ in range(5):
        app.processEvents()
    check('需求5：设置参考图后画中画存在', label.has_pip(), '')

    win.current_image_path = None
    win._on_clear_attitude_reference()
    for _ in range(10):
        app.processEvents()
    check('需求5：清除手动参考图后画中画消失', not label.has_pip(), '')
    check('需求5：清除后界面不再持有参考图',
          win._reference_image is None and win._reference_frame_numpy is None, '')

    # ---- 视频链路的自动参考帧（曾经漏清，导致画中画留着、角点 0 个）----
    win._auto_reference_image = ref
    win._reference_image = ref
    win.show_reference_frame(ref)
    for _ in range(5):
        app.processEvents()
    check('需求5：自动参考帧也会画进画中画', label.has_pip(), '')

    win._on_clear_attitude_reference()
    for _ in range(10):
        app.processEvents()
    check('需求5：清除后自动参考帧也一起清掉',
          win._auto_reference_image is None, str(win._auto_reference_image))
    check('需求5：清除后画中画仍然消失', not label.has_pip(), '')

    # ---- 再刷一次参考面板，也不能把画中画画回来 ----
    win._update_reference_panel()
    for _ in range(5):
        app.processEvents()
    check('需求5：刷新参考面板不会把画中画画回来',
          not label.has_pip(), '')

    src = open(os.path.join(ROOT, 'UI', 'mixins', 'media_ops.py'),
               encoding='utf-8').read()
    check('需求5：清除逻辑里同时清了手动与自动两份参考图',
          'self._auto_reference_image = None' in src
          and 'self._reference_image = None' in src, '')


# ======================================================================
# F. 需求 6：AIS 操作提示
# ======================================================================
section('F. 需求6：AIS 子模块的下一步操作提示')


def _req6(win, app):
    """第二十二轮起 AIS 操作提示整条删除，改为在按钮标题里标注用途"""
    from PyQt5.QtWidgets import QLabel

    check('需求6：主窗口不再持有 AIS 提示行', not hasattr(win, 'ais_hint_label'), '')
    check('需求6：主窗口不再持有 AIS 提示行属性',
          not hasattr(win, 'ais_hint'), '')

    btn = win.main_measure_btn
    check('需求6：测量按钮标题带「（图片检测需点击该按钮）」标注',
          '（图片检测需点击该按钮）' in btn.text(), repr(btn.text()))
    check('需求6：测量按钮标题仍保留主文案',
          '执行综合测量与高度计算' in btn.text(), repr(btn.text()))

    # 界面上不得再出现"把 AIS 几个步骤串起来讲"的提示文案
    labels = win.findChildren(QLabel)
    offenders = []
    for lb in labels:
        t = lb.text() or ''
        if '①' in t or '②' in t:
            offenders.append(t)
        elif ('浏览' in t and 'MMSI' in t) or                 ('加载数据' in t and '确认目标' in t):
            offenders.append(t)
    check('需求6：界面上没有 AIS 四步操作提示文案', not offenders,
          str(offenders[:2]))

    # 源码里不应再有独立的提示行控件
    src = open(os.path.join(ROOT, 'UI', 'mixins', 'ais_ops.py'),
               encoding='utf-8').read()
    check('需求6：源码里没有 ais_hint_label 提示行',
          'ais_hint_label' not in src, '')


# ======================================================================
def main():
    _req1()
    _req2()

    section('界面部分（离屏运行真实主窗口）')
    from PyQt5.QtWidgets import QApplication
    from UI.style import enable_high_dpi_scaling
    enable_high_dpi_scaling()
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector
    from UI.main_window import create_main_window

    detector = ShipDetector(model_path=find_model_file('best.pt'))
    app, win = create_main_window(detector)
    win.resize(1500, 950)
    win.show()
    for _ in range(30):
        app.processEvents()

    _req3(win)
    _req4(win, app)
    _req5(win, app)
    _req6(win, app)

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
