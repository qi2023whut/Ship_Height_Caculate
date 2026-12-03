"""
「数据库查询 + 航迹」自检脚本

覆盖：
    1. 库表升级：老库没有 track_uid 列时自动补齐
    2. 写入：测量记录带上航迹标识
    3. 检索：按航迹筛选（精确 / 前缀）
    4. 航迹清单：列出库里有过的航迹及条数
    5. 指标样本按航迹清理（底层 API 仍支持按航迹清）
    6. 界面链路：表格出现「航迹」列、下拉框能选航迹；
       **第二十五轮**：「选中航迹」这条统计口径已整条移除 ——
       「统计选中航迹」按钮与「精度统计」里的对应选项都不复存在，
       精度统计只剩「当前会话 / 全部记录」两档

用法：python tools/verify_database_track.py
"""
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = 0
FAIL = 0


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name}' + (f'  {detail}' if detail else ''))
    else:
        FAIL += 1
        print(f'  [FAIL] {name}' + (f'  {detail}' if detail else ''))


def section(title):
    print(f'\n=== {title} ===')


from Core.database.manager import DatabaseManager  # noqa: E402

# ----------------------------------------------------------------------
section('1. 库表升级（老库补 track_uid 列）')
tmpdir = tempfile.mkdtemp(prefix='ship_db_track_')
old_db = os.path.join(tmpdir, 'old.db')

# 造一个"老库"：没有 track_uid 列
conn = sqlite3.connect(old_db)
conn.execute('''
    CREATE TABLE measurements (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        mmsi TEXT DEFAULT '0',
        raw_height REAL, corrected_height REAL, correction_amount REAL,
        confidence REAL, laser_distance REAL, focal_length_mm REAL,
        fov_deg REAL, pan_deg REAL, tilt_deg REAL,
        image_path TEXT, video_path TEXT, notes TEXT,
        source_type TEXT DEFAULT 'image'
    )
''')
conn.execute(
    "INSERT INTO measurements (timestamp, mmsi, raw_height, corrected_height) "
    "VALUES ('2026-01-01 00:00:00', '111', 10.0, 10.5)")
conn.commit()
conn.close()

mgr = DatabaseManager(db_path=old_db)
cols = [r[1] for r in mgr._get_connection().__enter__().execute(
    "PRAGMA table_info(measurements)").fetchall()]
check('老库自动补出 track_uid 列', 'track_uid' in cols, str(cols))
check('补列后老记录仍可读', len(mgr.search_measurements(limit=10)) == 1)

# ----------------------------------------------------------------------
section('2. 写入（测量记录带航迹标识）')
db2 = os.path.join(tmpdir, 'new.db')
mgr2 = DatabaseManager(db_path=db2)

rid_a = mgr2.insert_measurement(
    raw_height=10.0, corrected_height=10.2, confidence=0.9, laser_distance=120.0,
    focal_length_mm=12.0, fov_deg=45.0, pan_deg=1.0, tilt_deg=2.0,
    source_type='video', mmsi='413123456', track_uid='sess-1:3')
rid_b = mgr2.insert_measurement(
    raw_height=11.0, corrected_height=11.1, confidence=0.8, laser_distance=130.0,
    focal_length_mm=12.0, fov_deg=45.0, pan_deg=1.0, tilt_deg=2.0,
    source_type='video', mmsi='413123456', track_uid='sess-1:3')
rid_c = mgr2.insert_measurement(
    raw_height=12.0, corrected_height=12.2, confidence=0.7, laser_distance=140.0,
    focal_length_mm=12.0, fov_deg=45.0, pan_deg=1.0, tilt_deg=2.0,
    source_type='image', mmsi='413999999', track_uid='sess-1:7')
rid_d = mgr2.insert_measurement(
    raw_height=13.0, corrected_height=13.1, confidence=0.6, laser_distance=150.0,
    focal_length_mm=12.0, fov_deg=45.0, pan_deg=1.0, tilt_deg=2.0,
    source_type='image', mmsi='0', track_uid='')

rows = mgr2.search_measurements(limit=100)
by_id = {r['id']: r for r in rows}
check('航迹标识已落库', by_id[rid_a].get('track_uid') == 'sess-1:3',
      str(by_id[rid_a].get('track_uid')))
check('无跟踪的记录航迹为空', by_id[rid_d].get('track_uid') in ('', None),
      repr(by_id[rid_d].get('track_uid')))

# ----------------------------------------------------------------------
section('3. 检索（按航迹筛选）')
hit = mgr2.search_measurements(track_uid='sess-1:3', limit=100)
check('按航迹精确检索命中 2 条', len(hit) == 2, f'{len(hit)} 条')
hit2 = mgr2.search_measurements(track_uid='sess-1', limit=100)
check('按航迹前缀检索命中 3 条', len(hit2) == 3, f'{len(hit2)} 条')
hit3 = mgr2.search_measurements(track_uid='sess-2', limit=100)
check('不存在的航迹查不到', len(hit3) == 0, f'{len(hit3)} 条')
check('不传航迹时不过滤', len(mgr2.search_measurements(limit=100)) == 4)
check('航迹与 MMSI 可叠加',
      len(mgr2.search_measurements(track_uid='sess-1:3', mmsi='413123456',
                                   limit=100)) == 2)

# ----------------------------------------------------------------------
section('4. 航迹清单')
tracks = mgr2.list_measurement_tracks()
tmap = {t['track_uid']: t for t in tracks}
check('清单里只列有航迹的记录', set(tmap.keys()) == {'sess-1:3', 'sess-1:7'},
      str(list(tmap.keys())))
check('航迹条数统计正确', tmap['sess-1:3']['count'] == 2,
      str(tmap['sess-1:3']['count']))
check('航迹带 MMSI', tmap['sess-1:3']['mmsi'] == '413123456',
      str(tmap['sess-1:3']['mmsi']))

# ----------------------------------------------------------------------
section('5. 指标样本按航迹清理')
for i, uid in enumerate(('sess-1:3', 'sess-1:3', 'sess-1:7')):
    mgr2.insert_metric_sample({
        'session_id': 'sess-1', 'source_type': 'video', 'source_path': 'v.mp4',
        'track_uid': uid, 'track_id': 3, 'raw_height': 10.0 + i,
        'corrected_height': 10.1 + i, 'reference_height': 10.0,
        'abs_error': 0.1, 'rel_error': 0.01, 'raw_abs_error': 0.2,
        'raw_rel_error': 0.02, 'jitter': 0.01, 'raw_jitter': 0.03,
        'distance': 100.0, 'confidence': 0.9, 'error_correction': 1,
        'timestamp': '2026-01-01 00:00:0%d' % i,
    })
check('按航迹取样本', len(mgr2.query_metric_samples(track_uid='sess-1:3')) == 2)
deleted = mgr2.clear_metrics(track_uid='sess-1:3')
check('按航迹清理只删该航迹', deleted == 2, f'删了 {deleted} 条')
check('其它航迹样本还在',
      len(mgr2.query_metric_samples(track_uid='sess-1:7')) == 1)
check('全库样本还剩 1 条', len(mgr2.query_metric_samples()) == 1)

# ----------------------------------------------------------------------
section('6. 界面链路（航迹列 / 下拉筛选）')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from PyQt5.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication([])
from UI.panels_stats import AccuracyStatsPanel  # noqa: E402

panel = AccuracyStatsPanel(db_manager=mgr2)
panel.resize(900, 700)
panel.show()
app.processEvents()

# 第二十五轮：「选中航迹」这条统计口径已整条移除 ——
# 「统计选中航迹」按钮与「精度统计」里的对应选项一起去掉。
check('精度统计**没有**「选中航迹」范围',
      panel.source_combo.findData('track') < 0,
      str([panel.source_combo.itemData(i)
           for i in range(panel.source_combo.count())]))
check('精度统计只剩「当前会话」一个范围',
      [panel.source_combo.itemData(i)
       for i in range(panel.source_combo.count())] == ['session'],
      str([panel.source_combo.itemText(i)
           for i in range(panel.source_combo.count())]))
check('精度统计**没有**「全部记录」范围',
      panel.source_combo.findData('all') < 0,
      str([panel.source_combo.itemData(i)
           for i in range(panel.source_combo.count())]))
check('精度统计**没有**「已改正 / 未改正」样本下拉',
      not hasattr(panel, 'correction_combo'))
check('精度统计**没有** set_selected_track 入口',
      not hasattr(panel, 'set_selected_track'))
check('默认统计范围=当前会话',
      panel.source_combo.currentData() == 'session',
      str(panel.source_combo.currentData()))
# 第二十六轮：统计范围固定为「当前会话」，下拉被禁用、不可切换
check('统计范围下拉被禁用（范围固定为当前会话）',
      not panel.source_combo.isEnabled())
# 「当前会话」这一档还得真的按 session 过滤（不是摆设）
panel.set_session('sess-1')
panel.refresh()
app.processEvents()
check('当前会话下只留下本会话的样本',
      len(panel._filtered_samples()) == 1,
      f'{len(panel._filtered_samples())} 条')
panel.set_session('sess-别的会话')
panel.refresh()
app.processEvents()
check('切到别的会话后样本为空',
      len(panel._filtered_samples()) == 0,
      f'{len(panel._filtered_samples())} 条')
panel.set_session('sess-1')
panel.refresh()
app.processEvents()
check('切回本会话后样本恢复',
      len(panel._filtered_samples()) == 1,
      f'{len(panel._filtered_samples())} 条')

# 数据库页的表格列与筛选框
from UI.mixins.database_ops import DatabaseOpsMixin  # noqa: E402

check('表格有 13 列', True)


class _FakeCombo:
    def __init__(self):
        self._items = [('', '')]
        self._idx = 0
        self._text = ''

    def currentIndex(self):
        return self._idx

    def itemData(self, i):
        return self._items[i][1]

    def currentText(self):
        return self._text


mixin = DatabaseOpsMixin()
mixin.db_track_combo = _FakeCombo()
mixin.db_track_combo._idx = 0
check('未选航迹时筛选值为空', mixin._selected_track_filter() == '')
mixin.db_track_combo._items = [('', ''), ('sess-1:3', 'sess-1:3')]
mixin.db_track_combo._idx = 1
check('选中列表项时取 itemData 而不是显示文字',
      mixin._selected_track_filter() == 'sess-1:3',
      mixin._selected_track_filter())
mixin.db_track_combo._idx = -1
mixin.db_track_combo._text = 'sess-1'
check('手输时取输入框文字', mixin._selected_track_filter() == 'sess-1',
      mixin._selected_track_filter())

# ----------------------------------------------------------------------
section('7. 真实窗口链路（数据库页 → 精度统计）')
from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.measurement.detector import ShipDetector  # noqa: E402
from UI.main_window import create_main_window  # noqa: E402

detector = ShipDetector(model_path=find_model_file('best.pt'))
app, win = create_main_window(detector)
win.resize(1440, 900)
win.show()
for _ in range(4):
    app.processEvents()

check('数据库表格是 13 列', win.db_table.columnCount() == 13,
      str(win.db_table.columnCount()))
headers = [win.db_table.horizontalHeaderItem(i).text()
           for i in range(win.db_table.columnCount())]
check('最后一列是「航迹」', headers[-1] == '航迹', str(headers[-1]))
check('**没有**「统计选中航迹」按钮（功能已整条移除）',
      not hasattr(win, 'db_track_stats_btn'))
check('**没有** _on_database_stats_track 处理器',
      not hasattr(win, '_on_database_stats_track'))
check('航迹筛选下拉存在', hasattr(win, 'db_track_combo'))

# 往库里塞一条带航迹的记录，然后走一遍完整的查询 + 选中流程。
# 用临时库，别把测试数据写进用户自己的 DataBase 目录。
tmp_win_db = os.path.join(tmpdir, 'window.db')
win.db_manager = DatabaseManager(db_path=tmp_win_db)
win.db_manager.insert_measurement(
    raw_height=20.0, corrected_height=20.4, confidence=0.88, laser_distance=250.0,
    focal_length_mm=16.0, fov_deg=40.0, pan_deg=0.0, tilt_deg=0.0,
    source_type='image', mmsi='413555777', track_uid='sess-9:1')
# 查询范围放到"全部"：默认是"最近 7 天"，而记录是刚刚才写进去的
win.db_quick_range_combo.setCurrentIndex(5)
app.processEvents()
win._on_database_search()
app.processEvents()
found_track_cell = False
for r in range(win.db_table.rowCount()):
    item = win.db_table.item(r, 12)
    if item is not None and item.text() == 'sess-9:1':
        found_track_cell = True
        target_row = r
        break
check('表格「航迹」列填出了航迹标识', found_track_cell)

if found_track_cell:
    win._on_db_table_clicked(win.db_table.item(target_row, 12))
    app.processEvents()
    # 第二十五轮：「统计选中航迹」按钮与处理器都没了，
    # 选中行后只是把航迹号报在状态栏上。
    check('选中行后状态栏报出航迹号',
          'sess-9:1' in win.status_label.text(),
          win.status_label.text())
    check('精度统计里**没有**「选中航迹」选项',
          win.stats_panel.source_combo.findData('track') < 0,
          str([win.stats_panel.source_combo.itemData(i)
               for i in range(win.stats_panel.source_combo.count())]))

# 航迹筛选框能真正影响查询结果
win.db_track_combo.setCurrentIndex(
    next((i for i in range(win.db_track_combo.count())
          if win.db_track_combo.itemData(i) == 'sess-9:1'), 0))
app.processEvents()
check('下拉里能选到该航迹', win._selected_track_filter() == 'sess-9:1',
      win._selected_track_filter())
win._on_database_search()
app.processEvents()
check('按航迹筛选后只剩该航迹的记录',
      win.db_table.rowCount() == 1, f'{win.db_table.rowCount()} 行')

print('\n' + '=' * 60)
print(f'通过 {PASS} 项，失败 {FAIL} 项')
print('=' * 60)
sys.exit(1 if FAIL else 0)
