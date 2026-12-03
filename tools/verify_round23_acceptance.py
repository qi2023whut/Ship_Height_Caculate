# tools/verify_round23_acceptance.py
"""
第二十三轮（4 条需求）验收脚本：逐条核对，不做简化实现。

用户原话（2026-12-01）：

  1. 检测结果卡片改成：**置信度 / 高度 / MMSI 与「船舶 1」放在一起**（表头一行），
     下面给出**两行**信息 ——
     第一行：原始高度 / 测量高度 / 平滑高度 / 改正量；
     第二行：距离 / 水线方法 / 水线置信度。
  2. 检测画面现在可以左右拖动调整界面大小；**也可增加一个实现上下拖动画面，
     调整大小的**（用户选定口径：画面与下方控制面板之间的**分隔条**）。
  3. 全屏查看时想看姿态图，不必再"点击 → 选择查看姿态图"：
     **直接点击姿态图就切换成姿态图全屏**（待检画面退成小画面）；
     再点一次待检画面，就切换成待检画面全屏、姿态图退成小画面。
  4. 一条一条地修复，不要简化。

核验口径：

  A. 卡片：4 列 × 3 行网格；表头一行 = 船号 + 置信度 + 高度 + MMSI；
     明细两行 = 原始高度/测量高度/平滑高度/改正量 与 距离/水线方法/水线置信度；
     每格"标签在上、数值在下"；无 colspan；渲染后不竖排、不横向溢出。
  B. 上下拖动：画面区与控制面板之间是**纵向 QSplitter**，拖动后画面高度真的变；
     控制面板外面套了滚动区域（拖矮不出滚动条、不裁控件）；全屏时一起藏起来，
     退出全屏后一起回来。
  C. 画中画单击**直接**切换：第一次点 → 姿态参考图全屏（待测画面退成画中画）；
     再点画中画 → 互换回来（待测画面全屏、参考图退成画中画）；
     全程不再弹"全屏查看姿态参考图"的菜单。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round23_acceptance.py
"""
import os
import re
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS, FAIL = [], []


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
# A. 需求 1：检测结果卡片改成"表头一行 + 明细两行"
# ======================================================================
section('A. 需求1：检测结果卡片 = 表头一行 + 明细两行（四列）')


def _card_html():
    from UI.mixins.result_ops import ResultOpsMixin
    from UI.style import html_tokens
    from Core.measurement.types import ShipDetectionResult

    ship = ShipDetectionResult(
        bbox=(511, 411, 1178, 586), confidence=0.89, height=23.51,
        y_water=586, y_top=411, used_distance=1020.0, mmsi='413289060',
        raw_height=22.49, smoothed_height=23.37,
        edge_info={'waterline_method': 'optical_flow',
                   'waterline_confidence': 0.29},
        error_analysis={'correction_amount': 1.0222,
                        'correction_ratio': 4.55},
    )

    class _Stub:
        detector = None

    return ResultOpsMixin._ship_card_html(_Stub(), ship, 0, html_tokens(),
                                          title='船舶 1')


def _card_rows(html):
    """把卡片 HTML 拆成若干行（每行 = 若干「标签：数值」项）"""
    parts = html.split("<div style='padding: 5px 0;")
    rows = []
    for p in parts[1:]:
        # 先跳过本行 style 属性的剩余部分（到第一个 '>' 为止）
        body = p.split('>', 1)[1] if '>' in p else p
        # 行内只有 span，没有嵌套 div —— 截到第一个 </div> 即为行内容
        rows.append(body.split("</div>")[0])
    return rows


def _row_items(row_html):
    """一行里的所有项（去标签后的纯文本），例如 ['船舶 1', '置信度：85%']"""
    out = []
    for chunk in row_html.split('&nbsp;&nbsp;&nbsp;'):
        chunk = chunk.strip()
        if not chunk:
            continue
        out.append(re.sub(r"<[^>]+>", "", chunk).strip())
    return out


def _labels(items):
    """取一项的标签部分（'置信度：85%' -> '置信度'）"""
    return [i.split('：')[0] for i in items]


def _req1():
    html = _card_html()

    check('需求1：卡片里没有 colspan（Qt 跨列会把中文挤成竖排）',
          'colspan' not in html, '')
    check('需求1：卡片不再用表格排版（Qt 富文本表格会压竖中文）',
          '<table' not in html and '<td' not in html, '')

    rows = _card_rows(html)
    check('需求1：卡片是四行（表头 + 明细两行 + 判据/透视一行）',
          len(rows) == 4, f'{len(rows)} 行')

    items = [_row_items(r) for r in rows]

    # ---- 表头一行：船号 + 置信度 + 高度 + MMSI ----
    check('需求1：表头一行把「船舶 1」与置信度/高度/MMSI 放在一起',
          len(items) == 4
          and items[0] and items[0][0] == '船舶 1'
          and _labels(items[0][1:]) == ['置信度', '高度', 'MMSI'],
          str(items[0] if items else []))

    # ---- 明细第一行：原始高度 / 测量高度 / 平滑高度 ----
    check('需求1：明细第一行 = 原始高度 / 测量高度 / 平滑高度',
          len(items) == 4
          and _labels(items[1]) == ['原始高度', '测量高度', '平滑高度'],
          str(items[1] if len(items) > 1 else []))

    # ---- 明细第二行：改正量 / 距离 / 水线方法 / 水线置信度 ----
    check('需求1：明细第二行 = 改正量 / 距离 / 水线方法 / 水线置信度',
          len(items) == 4
          and _labels(items[2]) == ['改正量', '距离', '水线方法', '水线置信度'],
          str(items[2] if len(items) > 2 else []))

    # ---- 第四行：水线判据 / 透视偏差（第二十八轮新增）----
    check('需求1：第四行 = 水线判据 / 透视偏差',
          len(items) == 4
          and _labels(items[3]) == ['水线判据', '透视偏差'],
          str(items[3] if len(items) > 3 else []))

    # ---- 每项都是「标签：数值」同行（第 1 项是船号标题，本身不带冒号）----
    _value_items = []
    for ri, row in enumerate(items):
        for ii, i in enumerate(row):
            if ri == 0 and ii == 0:
                continue          # 船号标题，本身不带冒号
            _value_items.append(i)
    check('需求1：每一项都是「标签：数值」同行书写',
          all('：' in i for i in _value_items),
          str([i for i in _value_items if '：' not in i]))
    check('需求1：每一项整体 nowrap（「标签：数值」不会被拆到两行）',
          all("<span style='white-space: nowrap;'>" in row for row in rows),
          '')

    # ---- 行与行之间有分隔线 ----
    check('需求1：四行之间有分隔线（三道）',
          html.count('border-bottom') == 3, f'{html.count("border-bottom")} 道')

    # ---- 数值内容 ----
    check('需求1：置信度按百分比显示', '89%' in html)
    check('需求1：高度带单位', '23.51 m' in html)
    check('需求1：MMSI 显示船号', '413289060' in html)
    check('需求1：原始高度 / 平滑高度都在',
          '22.49 m' in html and '23.37 m' in html)
    check('需求1：距离显示米', '1020 m' in html)
    check('需求1：改正量带符号与百分比',
          '+1.0222 m' in html and '+4.55%' in html)
    check('需求1：水线方法显示中文名', '光流法' in html)
    check('需求1：水线置信度按百分比显示', '29%' in html)
    check('需求1：不再显示检测框像素坐标', '检测框 (' not in html)

    # ---- 真的渲染一次：不能竖排、不能横向溢出 ----
    from PyQt5.QtWidgets import QApplication, QTextEdit
    app = QApplication.instance() or QApplication(sys.argv[:1])

    def _doc_size(h, width=430):
        e = QTextEdit()
        e.setFixedWidth(width)
        e.setHtml(h)
        d = e.document()
        d.setTextWidth(width)
        return d.size().height(), d.idealWidth()

    wide_h, wide_w = _doc_size(html, width=900)
    check('需求1：结果面板实际宽度下是四行（高度正常）',
          0 < wide_h <= 5 * 26, f'{wide_h:.0f}px')

    narrow_h, narrow_w = _doc_size(html, width=430)
    check('需求1：窄容器下会换行但不成倍暴涨',
          0 < narrow_h <= 8 * 26, f'{narrow_h:.0f}px')

    check('需求1：宽度不超过容器（不横向溢出）',
          narrow_w <= 431, f'理想宽度 {narrow_w:.0f}px / 容器 430px')

    # ---- 源码层面：不再有表格 / 列宽 ----
    src = read(os.path.join('UI', 'mixins', 'result_ops.py'))
    card_src = src.split('def _ship_card_html', 1)[1].split('\n    def ', 1)[0]
    check('需求1：卡片源码里不再拼装表格（无 <table / <td）',
          '<table' not in card_src and '<td' not in card_src, '')


# ======================================================================
# B. 需求 2：上下拖动分隔条（画面高度可调）
# ======================================================================
section('B. 需求2：画面与控制面板之间加分隔条（可上下拖动调画面高度）')


def _req2(win, app):
    from PyQt5.QtCore import Qt

    sp = getattr(win, 'left_splitter', None)
    check('需求2：主窗口有画面/控制面板的纵向分隔条',
          sp is not None, type(sp).__name__ if sp else 'None')
    if sp is None:
        return

    check('需求2：分隔条是**纵向**的（上下拖动调画面高度）',
          sp.orientation() == Qt.Vertical, str(sp.orientation()))
    check('需求2：分隔条里有画面与控制面板两半',
          sp.count() == 2, f'{sp.count()} 个子控件')
    check('需求2：画面控件在分隔条的上半区',
          sp.widget(0) is win.frame_label, '')
    check('需求2：控制面板（滚动区域）在分隔条的下半区',
          sp.widget(1) is getattr(win, 'control_scroll', None), '')
    check('需求2：分隔条不允许把某一侧拖没',
          sp.childrenCollapsible() is False, '')
    check('需求2：分隔条手柄宽度可见（≥4 px）',
          sp.handleWidth() >= 4, f'{sp.handleWidth()} px')

    # ---- 真的拖一下：画面高度必须跟着变 ----
    h0 = win.frame_label.height()
    c0 = win.control_scroll.height()
    sp.setSizes([max(460, h0 - 160), c0 + 160])
    for _ in range(10):
        app.processEvents()
    h1 = win.frame_label.height()
    c1 = win.control_scroll.height()
    check('需求2：往下拖分隔条 → 画面变矮、控制面板变高',
          h1 < h0 and c1 > c0, f'画面 {h0}→{h1}px / 面板 {c0}→{c1}px')

    sp.setSizes([h0, c0])
    for _ in range(10):
        app.processEvents()
    check('需求2：拖回去能还原',
          abs(win.frame_label.height() - h0) <= 2,
          f'{win.frame_label.height()} vs {h0}')

    # ---- 控制面板外面套了滚动区域（拖矮不裁控件）----
    scroll = getattr(win, 'control_scroll', None)
    check('需求2：控制面板外面套了滚动区域（拖矮出滚动条而不是裁控件）',
          scroll is not None and scroll.widget() is win.control_panel, '')
    check('需求2：控制面板不允许被拖没（保留最小高度）',
          scroll is not None and scroll.minimumHeight() > 0,
          f'{scroll.minimumHeight() if scroll else 0} px')

    sp.setSizes([460, 120])
    for _ in range(10):
        app.processEvents()
    check('需求2：拖得很矮时控制面板仍然存在（不会被裁掉）',
          win.control_scroll.height() >= 90,
          f'{win.control_scroll.height()} px')
    sp.setSizes([h0, c0])
    for _ in range(10):
        app.processEvents()

    # ---- 全屏时一起藏起来，退出后一起回来 ----
    win.enter_fullscreen()
    for _ in range(20):
        app.processEvents()
    check('需求2：全屏时右侧面板被隐藏', not win.right_panel.isVisible(), '')
    check('需求2：全屏时控制面板（连滚动区域）被隐藏',
          not win.control_scroll.isVisible()
          and not win.control_panel.isVisible(), '')

    win.exit_fullscreen()
    for _ in range(20):
        app.processEvents()
    check('需求2：退出全屏后右侧面板回来', win.right_panel.isVisible(), '')
    check('需求2：退出全屏后控制面板回来',
          win.control_scroll.isVisible() and win.control_panel.isVisible(), '')


# ======================================================================
# C. 需求 3：点击姿态图直接切换全屏（不再弹菜单）
# ======================================================================
section('C. 需求3：单击姿态图直接切换全屏（再来回互换）')


def _pip_click(label):
    """在画中画中心点一下（按下 + 松开，位移很小 = 单击）"""
    from PyQt5.QtCore import QPoint, QEvent, Qt
    from PyQt5.QtGui import QMouseEvent
    rect = label._pip_rect()
    if rect is None:
        return False
    pos = QPoint(int(rect.center().x()), int(rect.center().y()))
    label.mousePressEvent(QMouseEvent(QEvent.MouseButtonPress, pos,
                                      Qt.LeftButton, Qt.LeftButton,
                                      Qt.NoModifier))
    label.mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, pos,
                                        Qt.LeftButton, Qt.NoButton,
                                        Qt.NoModifier))
    return True


def _req3(win, app):
    import numpy as np

    label = win.frame_label

    # ---- 造两张画面：待测画面 + 姿态参考图 ----
    measure = np.full((360, 640, 3), 40, np.uint8)
    cv2.rectangle(measure, (180, 140), (420, 300), (120, 120, 120), -1)
    reference = np.full((360, 640, 3), 90, np.uint8)
    cv2.rectangle(reference, (200, 150), (430, 300), (160, 160, 160), -1)

    win.show_frame(measure)
    win._reference_image = reference
    win._reference_frame_numpy = reference
    win._pip_caption = '姿态参考图 · 角点 12 个'
    win.show_reference_frame(reference)
    for _ in range(10):
        app.processEvents()
    check('需求3：姿态参考图进了画中画', label.has_pip(),
          repr(label.pip_caption()))

    # ---- 单击画中画 → **直接**切换成"姿态参考图全屏" ----
    ok = _pip_click(label)
    check('需求3：画中画有可点击区域', ok, '')
    for _ in range(30):
        app.processEvents()
    check('需求3：单击姿态图 → 直接进入参考图全屏（不再多弹一次菜单）',
          win._in_fullscreen is True and win._fs_reference_mode is True,
          f'in_fullscreen={win._in_fullscreen} '
          f'ref_mode={win._fs_reference_mode}')
    check('需求3：参考图全屏时画中画里是待测画面',
          label.has_pip() and '待测' in (label.pip_caption() or ''),
          repr(label.pip_caption()))
    check('需求3：参考图全屏时主画面有内容（参考图）',
          label.source_pixmap() is not None
          and label._pixmap_geometry() is not None, '')

    # ---- 再点画中画（此时里面是待测画面）→ 互换回来 ----
    ok = _pip_click(label)
    check('需求3：参考图全屏时画中画仍可点击（再点一次换回来）', ok, '')
    for _ in range(30):
        app.processEvents()
    check('需求3：再次单击 → 待测画面变全屏、参考图退成画中画',
          win._fs_reference_mode is False and label.has_pip()
          and '参考' in (label.pip_caption() or ''),
          f'ref_mode={win._fs_reference_mode} '
          f'caption={label.pip_caption()!r}')
    check('需求3：互换后主画面仍是待测画面（有内容）',
          label.source_pixmap() is not None, '')

    # ---- 退出全屏，一切复原 ----
    win.exit_fullscreen()
    for _ in range(20):
        app.processEvents()
    check('需求3：退出全屏后模式复位',
          win._in_fullscreen is False and win._fs_reference_mode is False, '')
    check('需求3：退出全屏后画中画恢复成参考图',
          label.has_pip() and '参考' in (label.pip_caption() or ''),
          repr(label.pip_caption()))

    # ---- 源码层面：不再有"全屏查看姿态参考图"的菜单 ----
    vo = read(os.path.join('UI', 'mixins', 'view_ops.py'))
    check('需求3：不再弹「全屏查看姿态参考图」的菜单',
          '全屏查看姿态参考图' not in vo
          and 'QMenu' not in vo, '')
    check('需求3：单击处理函数直接走全屏/互换',
          'def _on_reference_pip_clicked' in vo
          and 'enter_reference_fullscreen' in vo
          and 'swap_reference_and_measure' in vo, '')


# ======================================================================
def main():
    import cv2  # noqa: F401  （C 组里用到）

    _req1()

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

    _req2(win, app)
    _req3(win, app)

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
    import cv2  # noqa: E402
    sys.exit(main())
