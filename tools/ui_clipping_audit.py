"""
界面截字体检：找出所有"文字被控件裁掉"的地方。

企业交付的标准：任何可见文字都不能因为容器太窄而被截断
（Qt 里 QLabel 默认直接裁掉，QLineEdit 会显示成一条竖线，
  QPushButton 会把文字挤成省略号 —— 用户只会觉得"这软件不专业"）。

**逐个标签页检查**（关键）
    早期版本只看"当前可见"的控件，而 QTabWidget 里没被选中的页
    其子控件 isVisible() 为 False —— 于是"手动参数修正""数据库管理"
    这些页里的栏目从来没被检查过，用户反馈被遮挡时体检却一片绿。
    现在按标签页逐个切过去检查，全窗口覆盖。

**表格列宽检查**（关键）
    列被压得比表头文字还窄时，Qt 会显示成 "…" 或直接裁掉，
    用户同样看不见。这一项按"表头文字实际宽度 vs 列实际宽度"比较。

用法：python tools/ui_clipping_audit.py [缩放%]
"""
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5.QtWidgets import (QApplication, QLabel, QPushButton,  # noqa: E402
                             QCheckBox, QGroupBox, QRadioButton,
                             QComboBox, QTabWidget, QTableWidget,
                             QAbstractItemView, QWidget, QScrollArea,
                             QStackedWidget, QLayout)

from UI.style import enable_high_dpi_scaling  # noqa: E402

enable_high_dpi_scaling()
app = QApplication(sys.argv[:1])

from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.measurement.detector import ShipDetector  # noqa: E402
from UI.main_window import create_main_window  # noqa: E402

target_scale = None
if len(sys.argv) > 1:
    try:
        target_scale = int(sys.argv[1]) / 100.0
    except ValueError:
        target_scale = None

detector = ShipDetector(model_path=find_model_file('best.pt'))
app, win = create_main_window(detector)
win.resize(1440, 900)
win.show()


def settle(max_rounds: int = 40) -> None:
    """等布局真正落定再量尺寸。

    固定刷几轮 ``processEvents`` 是不够的：机器一忙（同时跑别的验收脚本），
    Qt 的重排就可能还没做完，这时候量到的是"切换过程中的中间尺寸"，
    结论会时好时坏 —— 这类假阳性比漏报更糟，会让人不敢信体检结果。

    这里改成刷事件直到**几何尺寸连续两轮不再变化**为止。
    """
    last = None
    for _ in range(max_rounds):
        app.processEvents()
        try:
            win.layout().activate()
        except Exception:
            pass
        snap = tuple(w.geometry().getRect()
                     for w in win.findChildren(QWidget)
                     if w.isVisible())
        if snap == last:
            break
        last = snap
    for _ in range(3):
        app.processEvents()


if target_scale:
    # 缩放滑块现在在「设置」页里（顶栏那一处已移除）
    slider = getattr(getattr(win, 'settings_panel', None), 'scale_slider', None)
    if slider is None:
        print('[错误] 找不到设置页的界面缩放滑块')
        sys.exit(2)
    percent = int(round(target_scale * 100))
    if not (slider.slider.minimum() <= percent <= slider.slider.maximum()):
        # 缩放档位不存在时必须直接报错 —— 否则界面根本没换比例，
        # 体检却按 100% 的布局给出一片"全绿"的假结果。
        print(f'[错误] 界面没有 {percent}% 这一档，'
              f'可用范围：{slider.slider.minimum()}% ~ {slider.slider.maximum()}%')
        sys.exit(2)
    slider.setValue(percent)
    # 滑块的 setValue 只是设值，不会触发重建 —— 这里显式走一遍重建流程
    win._on_ui_scale_changed(percent / 100.0)
    # 换比例会重建整个界面并重排布局，要等尺寸落定
    win.resize(1440, 900)
    settle()

app.processEvents()
app.processEvents()

WATCH = (QLabel, QPushButton, QCheckBox, QGroupBox, QRadioButton, QComboBox)

# ---------------------------------------------------------------------------
# 找出所有标签页（递归），逐个切换过去检查
# ---------------------------------------------------------------------------
def all_tab_widgets(widget):
    """递归找出窗口里所有 QTabWidget"""
    found = []
    for child in widget.findChildren(QTabWidget):
        found.append(child)
        for sub in all_tab_widgets(child):
            found.append(sub)
    return found


def tab_pages(tabw):
    """返回 [(页标题, 页面控件)]"""
    out = []
    for i in range(tabw.count()):
        title = tabw.tabText(i)
        page = tabw.widget(i)
        if page is not None:
            out.append((title, page))
    return out


def label_of(obj):
    """给控件找一个能指代它所在页面的名字"""
    p = obj.parent()
    while p is not None:
        if isinstance(p, QGroupBox):
            return p.title()
        p = p.parent()
    return ''


problems = []      # (类别, 文本, 实际, 需要, 所在页)
overflow = []      # (卡片标题, 实际, 需要)
checked = 0
visited_pages = set()


def check_controls(page, page_name):
    """检查某个页面下所有可见的文字控件"""
    global checked
    for w in page.findChildren(object):
        if not isinstance(w, WATCH):
            continue
        if not w.isVisible():
            continue
        text = (w.text() if hasattr(w, 'text') else '') or ''
        if not text.strip():
            continue
        checked += 1
        # 自动换行的 QLabel：宽度不够不是问题（会折行），要看**高度**
        # 是否够放下折行后的全部文字 —— 高度不够文字会被整块裁掉。
        if isinstance(w, QLabel) and w.wordWrap():
            need_h = w.heightForWidth(max(1, w.width()))
            have_h = w.height()
            if have_h + 1 < need_h:
                problems.append(('换行裁切', f'{text[:28]} [{label_of(w)}]',
                                 have_h, need_h, page_name))
            continue
        need = w.sizeHint().width()
        have = w.width()
        # 1px 余量：正好等于会被裁掉半个字符
        if have + 1 < need:
            problems.append(('控件截断', f'{text[:28]} [{label_of(w)}]',
                             have, need, page_name))


def check_tables(page, page_name):
    """检查表格列宽：列宽明显小于内容文字宽度时会被省略号截断

    判据：
      * 需要宽度 = 文字宽度 + 单元格内边距（Qt 每侧 ~5px）
      * 差值 ≤ 10px 视为测量噪声，不报
      * 单元格里若带了 tooltip（完整内容），说明是有意省略（长路径），
        不算问题 —— 用户悬停就能看到全文
    """
    for table in page.findChildren(QTableWidget):
        if not table.isVisible():
            continue
        fm = table.fontMetrics()
        for c in range(table.columnCount()):
            if table.columnCount() > 0 and c >= table.columnCount():
                continue
            item = table.item(0, c)
            if item is None or not str(item.text() or '').strip():
                continue
            text = str(item.text())
            need_text = fm.horizontalAdvance(text) + 10
            have = table.columnWidth(c)
            if have + 10 >= need_text:
                continue
            if item.toolTip():
                # 有意省略：完整内容在 tooltip 里
                continue
            problems.append(('表格截断', f'第{c + 1}列 "{text}"',
                             have, need_text, page_name))


def check_group_overflow(page, page_name):
    for grp in page.findChildren(QGroupBox):
        if not grp.isVisible():
            continue
        lay = grp.layout()
        if lay is None:
            continue
        need = lay.minimumSize().width()
        have = grp.width()
        if have + 1 < need:
            overflow.append((f'{grp.title()[:24]} @ {page_name}', have, need))


# ---------------------------------------------------------------------------
# 控件越框检查：子控件的几何矩形超出父容器的可视矩形
# ---------------------------------------------------------------------------
def _desc(w):
    """给控件一个能读的名字"""
    txt = ''
    if hasattr(w, 'text'):
        try:
            txt = str(w.text())
        except Exception:
            txt = ''
    if not txt and hasattr(w, 'title'):
        try:
            txt = str(w.title())
        except Exception:
            txt = ''
    if not txt and hasattr(w, 'placeholderText'):
        try:
            txt = str(w.placeholderText())
        except Exception:
            txt = ''
    return txt[:26]


def check_child_overflow(page, page_name):
    """
    找出"伸出容器边框"的控件

    用户看到的"组件超出框"就是这种：控件被挤到卡片外面，
    或者在缩放到 125%/150% 时跑出可视区域。
    """
    for parent in [page] + page.findChildren(QWidget):
        if not isinstance(parent, QWidget) or not parent.isVisible():
            continue
        # 这些容器本身就是"会超出"的（滚动区、堆叠页），跳过
        if isinstance(parent, (QScrollArea, QStackedWidget, QTabWidget)):
            continue
        lay = parent.layout()
        if lay is None:
            continue
        pr = parent.rect()
        for i in range(lay.count()):
            item = lay.itemAt(i)
            w = item.widget()
            if w is None or not w.isVisible():
                continue
            if w.parent() is not parent:
                continue
            g = w.geometry()
            over = []
            if g.right() > pr.right() + 1:
                over.append(f'右 {g.right() - pr.right()}px')
            if g.bottom() > pr.bottom() + 1:
                over.append(f'下 {g.bottom() - pr.bottom()}px')
            if g.left() < pr.left() - 1:
                over.append(f'左 {pr.left() - g.left()}px')
            if g.top() < pr.top() - 1:
                over.append(f'上 {pr.top() - g.top()}px')
            if over:
                overflow.append(
                    (f'{type(w).__name__} "{_desc(w)}" @ {page_name}',
                     f'越界 {"、".join(over)}',
                     f'容器 {pr.width()}x{pr.height()}'))


# ---------------------------------------------------------------------------
# 最小宽度检查：控件"必须占"的宽度超过了容器给的宽度
# ---------------------------------------------------------------------------
def check_min_width(page, page_name):
    """
    找出 minimumSizeHint 宽度特别大的控件

    这类控件（最典型的是自动换行的 QLabel）会把父容器整个撑宽，
    撑不过去时内容就跑到框外面去了。
    """
    for w in page.findChildren(QWidget):
        if not w.isVisible():
            continue
        if isinstance(w, (QTableWidget, QAbstractItemView)):
            continue
        # 布局真正预留的最小宽度：显式设过最小宽度就用它，
        # 否则用 minimumSizeHint。
        # 注意 QSize(80, 0).isEmpty() 是 True，所以只能看宽度，不能用 isEmpty()。
        explicit = w.minimumSize()
        need = explicit.width() if explicit.width() > 0 \
            else w.minimumSizeHint().width()
        if need <= 300:
            continue
        parent = w.parent()
        if parent is None or not parent.isVisible():
            continue
        have = parent.width()
        if have + 1 < need:
            parent_desc = ''
            try:
                parent_desc = f'{type(parent).__name__}("{_desc(parent)}")'
            except Exception:
                parent_desc = type(parent).__name__
            # 把容器里最宽的几个子控件列出来 —— 只说"撑破了"没法定位，
            # 说出来才知道到底是哪一行把宽度顶上去的。
            wide = []
            try:
                lay = w.layout()
                if lay is not None:
                    for i in range(lay.count()):
                        item = lay.itemAt(i)
                        cw = item.minimumSize().width()
                        if cw > 0:
                            cwid = item.widget()
                            wide.append(f'{type(cwid).__name__}'
                                        f'"{_desc(cwid) if cwid is not None else ""}"'
                                        f':{cw}')
            except Exception:
                pass
            detail = ' | '.join(sorted(wide, key=lambda s: -int(s.rsplit(':', 1)[-1]))[:4])
            # 附上祖先链：只说"某个 QFrame 撑破了"没法定位，
            # 知道它挂在哪条链上才能找到真正该改的地方。
            chain = []
            node = w
            while node is not None and len(chain) < 6:
                chain.append(f'{type(node).__name__}'
                             f'("{_desc(node)}")w={node.width()}')
                node = node.parent()
            problems.append(('最小宽度撑破',
                             f'{type(w).__name__} "{_desc(w)}" '
                             f'@ {parent_desc}' + (f' [{detail}]' if detail else '')
                             + ' | 链: ' + ' <- '.join(chain),
                             have, need, page_name))


# 逐个标签页切过去检查
tabs = all_tab_widgets(win)
for tabw in tabs:
    original = tabw.currentIndex()
    for title, page in tab_pages(tabw):
        key = id(page)
        if key in visited_pages:
            continue
        visited_pages.add(key)
        tabw.setCurrentIndex(tabw.indexOf(page))
        # 切换标签页后布局要重新分配（分割器两侧宽度、滚动区视口宽度），
        # 尺寸没落定时量到的是中间状态，结论会时好时坏。
        settle()
        check_controls(page, title)
        check_tables(page, title)
        check_group_overflow(page, title)
        check_child_overflow(page, title)
        check_min_width(page, title)
    tabw.setCurrentIndex(original)
    # 切回原页同样要等布局落定，否则下面量到的是切换过程中的中间尺寸。
    settle()

# 主窗口本体（工具栏、状态栏等非标签页区域）
check_controls(win, '主窗口')
check_tables(win, '主窗口')
check_group_overflow(win, '主窗口')
check_child_overflow(win, '主窗口')
check_min_width(win, '主窗口')

app.processEvents()

print('=' * 72)
print(f'缩放 {int((target_scale or 1.0) * 100)}% — 遍历 {len(visited_pages)} 个页面，'
      f'检查 {checked} 个带文字的控件')
print('=' * 72)
if not problems:
    print('  ✓ 没有发现被截断的文字')
else:
    print(f'  ✗ {len(problems)} 处文字被截断：\n')
    for kind, text, have, need, page in problems:
        print(f'    {kind:<10} [{page}] {text}  实际 {have}px < 需要 {need}px '
              f'(差 {need - have}px)')

# ── 额外检查：卡片内容是否超出卡片本身 ───────────────────────
print('\n[卡片溢出检查]')
if overflow:
    for t, have, need in overflow:
        print(f'  ✗ "{t}" 内容需要 {need}px，卡片只有 {have}px')
else:
    print('  ✓ 没有卡片内容溢出')

# ── 交付约束检查（设置页不该再有"自检 / 运行环境"，AIS 不应自动加载）──
print('\n[交付约束检查]')
contract_fail = []

all_groups = [g.title() for g in win.findChildren(QGroupBox)]
for banned in ('自检', '运行环境'):
    if banned in all_groups:
        contract_fail.append(f'设置页仍存在「{banned}」卡片')

# 改正参数卡必须在（误差改正总开关 / 边缘 / 姿态 / 远景门限）
if '改正参数' not in all_groups:
    contract_fail.append('误差改正页缺少「改正参数」卡片')
elif getattr(win, 'far_reference_spin', None) is None:
    contract_fail.append('改正参数卡缺少「姿态改正远景门限」输入框')

# AIS 数据文件不应在启动时自动加载（路径必须是用户自己导入的）
try:
    ais_edit = getattr(win, 'ais_csv_edit', None)
    if ais_edit is not None:
        reader = getattr(win, '_ais_reader', None)
        if reader is not None:
            contract_fail.append('AIS 数据在启动时被自动加载了（应改为手动导入）')
except Exception as exc:
    contract_fail.append(f'AIS 状态检查失败：{exc}')

if contract_fail:
    for msg in contract_fail:
        print(f'  ✗ {msg}')
else:
    print('  ✓ 设置页无「自检 / 运行环境」，改正参数齐备，AIS 未自动加载')

sys.exit(1 if (problems or overflow or contract_fail) else 0)
