"""
界面布局体检：离屏渲染主窗口，打印关键控件的几何与文本省略情况。

用来回答两个问题：
    1. 参数卡里的中文标签是不是被挤没了？
    2. 选项卡栏是不是贴在窗口最底部、显得局促？

用法：python tools/ui_layout_probe.py [输出前缀]
"""
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from UI.style import enable_high_dpi_scaling  # noqa: E402

enable_high_dpi_scaling()
app = QApplication(sys.argv[:1])

from Core.measurement.detector import ShipDetector  # noqa: E402
from Core.utils.app_paths import find_model_file  # noqa: E402
from UI.main_window import create_main_window  # noqa: E402

prefix = sys.argv[1] if len(sys.argv) > 1 else 'tmp_layout'

model = find_model_file('best.pt')
if not model or not os.path.exists(model):
    print('找不到模型 best.pt')
    sys.exit(1)

detector = ShipDetector(model_path=model)
app, win = create_main_window(detector)
win.resize(1440, 900)
win.show()
app.processEvents()

print('=' * 70)
print(f'窗口几何: {win.width()}x{win.height()} (逻辑像素)')
print('=' * 70)

# ── 1. 参数卡里的标签有没有被挤没 ──────────────────────────────
print('\n[参数卡标签]')
clipped = []
for key, val in getattr(win, 'camera_params', {}).items():
    lab = val  # 值标签
    # 找同行的标签：遍历父布局里同一行同一列的控件
    parent = lab.parentWidget()
    row_lbl = None
    if parent is not None:
        lay = parent.layout()
        if lay is not None:
            for r in range(lay.rowCount()):
                for c in range(lay.columnCount()):
                    it = lay.itemAtPosition(r, c)
                    if it is not None and it.widget() is lab:
                        for cc in range(max(0, c - 2), c):
                            it2 = lay.itemAtPosition(r, cc)
                            if it2 is not None and it2.widget() is not None:
                                row_lbl = it2.widget()
    txt = row_lbl.text() if row_lbl is not None else '?'
    lbl_w = row_lbl.width() if row_lbl is not None else 0
    hint = row_lbl.sizeHint().width() if row_lbl is not None else 0
    bad = row_lbl is not None and lbl_w + 1 < hint
    if bad:
        clipped.append((txt, lbl_w, hint))
    print(f'  {txt:<18} 实际宽 {lbl_w:>4}  需要宽 {hint:>4}  '
          f'{"❌ 被截断" if bad else "✓"}')

if clipped:
    print(f'\n  ⚠ {len(clipped)} 个标签被截断：')
    for t, w, h in clipped:
        print(f'    "{t}" 给了 {w}px，需要 {h}px')

# ── 2. 选项卡栏的位置与尺寸 ───────────────────────────────────
tw = getattr(win, 'tab_widget', None)
if tw is not None:
    print(f'\n[选项卡栏] 位置 y={tw.y()} 高 {tw.height()} '
          f'（窗口高 {win.height()}）')
    print(f'  几何: {tw.geometry()}')
    print(f'  是否贴在底部: {tw.y() + tw.height() >= win.height() - 8}')
    print(f'  选项卡: {tw.count()} 个')
    for i in range(tw.count()):
        tb = tw.tabBar()
        print(f'    [{i}] {tw.tabText(i)}')

# ── 3. 侧栏宽度 ───────────────────────────────────────────────
for name in ('left_panel', 'left_scroll', 'control_panel'):
    w = getattr(win, name, None)
    if w is not None:
        print(f'\n[{name}] 宽 {w.width()} 高 {w.height()}')

# ── 4. 截图 ───────────────────────────────────────────────────
win.grab().save(f'{prefix}_full.png')
print(f'\n已保存 {prefix}_full.png')

# ── 5. 控件树几何（定位"黑区压住选项卡"这类问题） ────────────────
def dump(w, depth=0, max_depth=3):
    if depth > max_depth:
        return
    g = w.geometry()
    print('  ' * depth + f'{w.__class__.__name__:<22} '
          f'x={g.x():>5} y={g.y():>5} w={g.width():>5} h={g.height():>5} '
          f'vis={w.isVisible()}')
    for child in w.findChildren(object):
        pass
    for child in w.children():
        if child.__class__.__name__ in ('QLayout', 'QSpacerItem'):
            continue
        if hasattr(child, 'geometry') and hasattr(child, 'isHidden'):
            dump(child, depth + 1, max_depth)

print('\n[主窗口控件树]')
dump(win, 0, 3)

# ── 6. 所有选项卡/标签页的真实位置 ────────────────────────────
from PyQt5.QtWidgets import QTabWidget, QTabBar, QScrollArea, QLabel  # noqa: E402

print('\n[所有 QTabWidget / QTabBar]')
for tb in win.findChildren(QTabWidget):
    g = tb.geometry()
    par = tb.parentWidget()
    pg = par.geometry() if par else None
    print(f'  QTabWidget "{(tb.objectName() or tb.tabText(0))}" '
          f'x={g.x()} y={g.y()} w={g.width()} h={g.height()} '
          f'parent={par.__class__.__name__} '
          f'pgeom=({pg.x()},{pg.y()},{pg.width()},{pg.height()}) '
          f'visible={tb.isVisible()}')
    bar = tb.tabBar()
    bg = bar.geometry()
    print(f'      tabBar x={bg.x()} y={bg.y()} w={bg.width()} h={bg.height()} '
          f'visible={bar.isVisible()}')

print('\n[所有 QScrollArea]')
for sa in win.findChildren(QScrollArea):
    g = sa.geometry()
    par = sa.parentWidget()
    pg = par.geometry() if par else None
    print(f'  QScrollArea x={g.x()} y={g.y()} w={g.width()} h={g.height()} '
          f'parent={par.__class__.__name__} '
          f'pgeom=({pg.x()},{pg.y()},{pg.width()},{pg.height()}) '
          f'visible={sa.isVisible()}')

# ── 7. 关键控件的窗口绝对坐标 ─────────────────────────────────
print('\n[关键控件绝对坐标]')
for name in ('frame_label', 'tab_widget', 'ships_result_text',
             'error_panel', 'stats_panel'):
    w = getattr(win, name, None)
    if w is None:
        print(f'  {name:<18} （不存在）')
        continue
    top = w.mapToGlobal(w.rect().topLeft())
    g = w.geometry()
    print(f'  {name:<18} 绝对=({top.x()},{top.y()}) '
          f'相对=({g.x()},{g.y()},{g.width()},{g.height()}) '
          f'visible={w.isVisible()}')

print('\n[关键控件绝对坐标]')
for name in ('frame_label', 'tab_widget', 'ships_result_text',
             'error_panel', 'stats_panel'):
    w = getattr(win, name, None)
    if w is None:
        print(f'  {name:<18} （不存在）')
        continue
    top = w.mapToGlobal(w.rect().topLeft())
    g = w.geometry()
    print(f'  {name:<18} 绝对=({top.x()},{top.y()}) '
          f'相对=({g.x()},{g.y()},{g.width()},{g.height()}) '
          f'visible={w.isVisible()}')

app.quit()
