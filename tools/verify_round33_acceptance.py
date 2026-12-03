# tools/verify_round33_acceptance.py
"""
第三十三轮验收脚本：超高事件记录的「检索 / 处理」全面核验，不做简化实现。

本轮需求（用户原话）：

  "现在把超高事件记录中的检索处理再做进一步优化，
   为什么我点击处理选中时，总有几条记录没有处理；
   然后检索的时候为什么还是有几条不对；
   修复；然后给出最后的git描述，把这几次的改动统一描述"

拆成两条主线 + 一条根因：

  需求A  **「点击处理选中时，总有几条记录没有处理」**
         实测到三个叠加原因：
           A1 事件表是 **单选模式**（QAbstractItemView.SingleSelection），
              用户按住 Ctrl 再点另一行，Qt 会把上一行的选择清掉 ——
              最后**永远只有一行**被处理，看起来就是"总有几条没处理"。
           A2 整个循环包在**一个 try** 里 —— 任何一行抛异常，
              后面所有行都不处理，而且只在控制台 print，界面上无任何提示。
           A3 没有主键的行（入库失败留下的内存副本）走的是
              **"按 event_time 找第一条"** 的回退匹配。
              event_time 只到**秒**，1 Hz 检测时同一秒可能有好几条事件，
              于是会处理到**别的记录**上（实测把 id=2 处理了，
              真正该处理的 id=1 纹丝不动）。

  需求B  **「检索的时候为什么还是有几条不对」**
         实测到两个原因：
           B1 「删除已处理」把记录从 SQLite 删掉了，但**内存缓冲里还留着
              一份副本**，刷新时又冒出来 —— 界面上看着像没删掉，
              而且冒出来的那行**没有主键**，正好又踩进 A3 的岔路。
           B2 来源列显示的是 'image' / 'video'，而筛选下拉写的是
              「图片 / 视频」—— 同一列两种说法，用户按"视频"筛完
              再在表里找 'video'，很容易以为筛错了。

  根因C  `insert_over_height_event` 把**所有白名单列**都塞进 INSERT，
         调用方少给一个键（哪怕只是忘了 acknowledged）就会显式写 NULL，
         直接违反 "NOT NULL DEFAULT" 约束 —— 整条记录**静默丢失**，
         只在控制台 print 一行，界面上看着"记录出来了"其实库里没有。

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round33_acceptance.py
"""
import os
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PyQt5.QtCore import Qt, QItemSelectionModel
from PyQt5.QtWidgets import QApplication, QMessageBox, QAbstractItemView

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print('\n=== ' + title + ' ===')


# 对话框一律不弹（自动化跑），但记录调用次数
WARN_CALLS = []
INFO_CALLS = []


def _install_mocks():
    app = QApplication.instance() or QApplication([])

    def _warn(parent, title, text, *a, **k):
        WARN_CALLS.append((title, text))
        return QMessageBox.Ok

    def _info(parent, title, text, *a, **k):
        INFO_CALLS.append((title, text))
        return QMessageBox.Ok

    def _question(parent, title, text, *a, **k):
        return QMessageBox.Yes

    QMessageBox.warning = staticmethod(_warn)
    QMessageBox.information = staticmethod(_info)
    QMessageBox.question = staticmethod(_question)
    return app


def mk_event(t, frame, h, lv, sess='sess1', mmsi='413289060',
             src='video', thr=30.0, lvthr=25.0, dist=1000.0, conf=0.9):
    """造一条事件（字段与 evaluator 的 to_row() 对齐）"""
    return dict(event_time=t, mmsi=mmsi, session_id=sess, track_uid=sess + ':1',
                height_m=h, threshold_m=thr, exceed_ratio=h / thr,
                level_threshold_m=lvthr, alert_level=lv, source_type=src,
                source_path='v.mp4', frame_index=frame, distance_m=dist,
                confidence=conf, acknowledged=0, ack_time='', notes='')


def row_ids(table):
    out = []
    for r in range(table.rowCount()):
        it = table.item(r, 0)
        if it is None:
            continue
        out.append((it.text(), int(it.data(Qt.UserRole) or 0),
                    str(it.data(Qt.UserRole + 1) or '')))
    return out


def ack_map(db):
    return {int(r['id']): int(r['acknowledged'] or 0)
            for r in db.query_over_height_events(limit=1000)}


# ==================================================================
# A. 「处理选中总有几条没处理」
# ==================================================================
def _req_A(app):
    from Core.database.manager import DatabaseManager
    from UI.panels_alert import AlertPanel

    section('需求A：点击「处理选中」是否把选中的行都处理掉')
    tmp = tempfile.mkdtemp(prefix='r33A_')
    db = DatabaseManager(db_path=os.path.join(tmp, 'a.db'))
    panel = AlertPanel(db_manager=db)
    table = panel.event_table

    # A0 多选模式
    check('A0 事件表支持 Ctrl 多选（ExtendedSelection）',
          table.selectionMode() == QAbstractItemView.ExtendedSelection,
          f'selectionMode={int(table.selectionMode())}')

    # 造 6 条事件，其中 2 条 event_time 完全相同（同秒不同帧）
    evs = [
        mk_event('2026-03-25 16:14:31', 10, 22.50, '一级'),
        mk_event('2026-03-25 16:14:31', 11, 22.50, '一级'),
        mk_event('2026-03-25 16:14:32', 40, 23.10, '一级'),
        mk_event('2026-03-25 16:14:40', 0, 31.20, '三级', sess='sess2',
                 mmsi='413999999', src='image', lvthr=30.0),
        mk_event('2026-03-25 16:14:50', 80, 30.50, '三级', lvthr=30.0),
        mk_event('2026-03-25 16:14:59', 120, 28.30, '二级', lvthr=28.0),
    ]
    for ev in evs:
        nid = db.insert_over_height_event(ev)
        if nid <= 0:
            check('A0 入库成功', False, 'insert 返回 0')
            return
    panel.refresh()
    check('A0 6 条事件全部入库并显示', table.rowCount() == 6,
          f'rowCount={table.rowCount()}')

    # A1 Ctrl 多选 3 行 → 3 行都应被处理
    sm = table.selectionModel()
    for r in (0, 1, 2):
        sm.select(table.model().index(r, 0),
                  QItemSelectionModel.Select | QItemSelectionModel.Rows)
    sel = sorted({i.row() for i in table.selectedIndexes()})
    check('A1 Ctrl 可同时选中 3 行', sel == [0, 1, 2], f'selected={sel}')

    selected_ids = [int(table.item(r, 0).data(Qt.UserRole) or 0) for r in sel]
    panel._on_acknowledge()
    amap = ack_map(db)
    missed = [i for i in selected_ids if amap.get(i) != 1]
    check('A1 选中的 3 条全部置为已处理', not missed,
          f'未处理={missed} 全表={amap}')

    # 未选中的行必须保持待处理
    others = [i for i in amap if i not in selected_ids]
    wrongly = [i for i in others if amap[i] != 0]
    check('A1 未选中的行没有被误处理', not wrongly, f'误处理={wrongly}')

    # A2 单行出错不影响其余行（逐行隔离）
    section('需求A：一行出错不能连累其它行')
    tmp2 = tempfile.mkdtemp(prefix='r33A2_')
    db2 = DatabaseManager(db_path=os.path.join(tmp2, 'a2.db'))
    panel2 = AlertPanel(db_manager=db2)
    for ev in evs:
        db2.insert_over_height_event(ev)
    panel2.refresh()
    t2 = panel2.event_table
    sm2 = t2.selectionModel()
    for r in range(t2.rowCount()):
        sm2.select(t2.model().index(r, 0),
                    QItemSelectionModel.Select | QItemSelectionModel.Rows)
    # 让其中一行的主键变成"库里不存在的 id" → 模拟那一行失败
    victim = t2.item(3, 0)
    victim_db_id = int(victim.data(Qt.UserRole) or 0)
    victim.setData(Qt.UserRole, 999999)
    WARN_CALLS.clear()
    panel2._on_acknowledge()
    amap2 = ack_map(db2)
    ok_rows = [i for i in amap2 if i != victim_db_id]
    missed2 = [i for i in ok_rows if amap2[i] != 1]
    check('A2 单行失败不影响其余行全部处理', not missed2, f'未处理={missed2}')
    check('A2 失败行有可见提示（弹窗）',
          any('没能处理' in (t or '') for _, t in WARN_CALLS),
          f'warnings={len(WARN_CALLS)}')
    check('A2 操作结果写进状态栏（_last_op_note）',
          '失败' in panel2._last_op_note, f'note={panel2._last_op_note!r}')

    # A3 同一秒的两条事件，不能互相串
    section('需求A：同一秒的两条事件不能互相串（根因 A3）')
    tmp3 = tempfile.mkdtemp(prefix='r33A3_')
    db3 = DatabaseManager(db_path=os.path.join(tmp3, 'a3.db'))
    panel3 = AlertPanel(db_manager=db3)
    same_time = [
        mk_event('2026-03-25 16:14:31', 10, 22.50, '一级'),
        mk_event('2026-03-25 16:14:31', 11, 26.50, '二级'),
    ]
    ida = db3.insert_over_height_event(same_time[0])
    idb = db3.insert_over_height_event(same_time[1])
    check('A3 两条同秒事件都能入库', ida > 0 and idb > 0 and ida != idb,
          f'ida={ida} idb={idb}')
    panel3.refresh()
    t3 = panel3.event_table
    # 造一条"内存里有、库里没有"的记录（帧号 99，库里没有对应行）
    orphan = mk_event('2026-03-25 16:14:31', 99, 22.50, '一级')
    panel3._events.append(dict(orphan))
    panel3.refresh()
    target = None
    for r in range(t3.rowCount()):
        it = t3.item(r, 0)
        if int(it.data(Qt.UserRole) or 0) == 0:
            target = r
    check('A3 未入库的记录出现在表里且没有主键', target is not None)
    if target is not None:
        t3.clearSelection()
        t3.selectRow(target)
        panel3._on_acknowledge()
        amap3 = ack_map(db3)
        # 帧号 99 在库里不存在 → 不能误伤任何一条真实记录
        touched = [i for i, v in amap3.items() if v == 1]
        check('A3 回退匹配没有处理到别的记录', not touched,
              f'被误处理={touched} 全表={amap3}')

    # A3b 事件键的任何一项对不上 → 宁可如实标注"未入库"，也不能误伤别条记录
    tmp3b = tempfile.mkdtemp(prefix='r33A3b_')
    db3b = DatabaseManager(db_path=os.path.join(tmp3b, 'a3b.db'))
    panel3b = AlertPanel(db_manager=db3b)
    db3b.insert_over_height_event(mk_event('2026-03-25 16:14:31', 10, 22.50, '一级'))
    panel3b.refresh()
    t3b = panel3b.event_table
    # 同船同刻同帧，但**高度不同** → 是另一条事件，不能被库里的那条顶替
    panel3b._events.append(mk_event('2026-03-25 16:14:31', 10, 26.50, '二级'))
    panel3b.refresh()
    target3b = None
    for r in range(t3b.rowCount()):
        if int(t3b.item(r, 0).data(Qt.UserRole) or 0) == 0:
            target3b = r
    check('A3b 未入库的同刻同帧记录出现在表里', target3b is not None)
    if target3b is not None:
        t3b.clearSelection()
        t3b.selectRow(target3b)
        panel3b._on_acknowledge()
        amap3b = ack_map(db3b)
        check('A3b 高度不同时不误伤库里的记录',
              amap3b.get(1) == 0, f'全表={amap3b}')
        check('A3b 该行如实标注为「未入库」',
              '未入库' in panel3b._last_op_note,
              f'note={panel3b._last_op_note!r}')


# ==================================================================
# B. 「检索还是有几条不对」
# ==================================================================
def _req_B(app):
    from Core.database.manager import DatabaseManager
    from UI.panels_alert import AlertPanel

    section('需求B：检索结果与数据库必须一致（记录不得复活）')
    tmp = tempfile.mkdtemp(prefix='r33B_')
    db = DatabaseManager(db_path=os.path.join(tmp, 'b.db'))
    panel = AlertPanel(db_manager=db)
    table = panel.event_table

    evs = [
        mk_event('2026-03-25 16:14:31', 10, 22.50, '一级'),
        mk_event('2026-03-25 16:14:31', 11, 22.50, '一级'),
        mk_event('2026-03-25 16:14:40', 0, 31.20, '三级', sess='sess2',
                 mmsi='413999999', src='image', lvthr=30.0),
    ]
    for ev in evs:
        panel.on_over_height(ev)          # 走面板的入库路径
    panel.refresh()
    check('B0 三条事件入库后显示 3 行', table.rowCount() == 3,
          f'rowCount={table.rowCount()}')
    check('B0 入库后内存缓冲清空（数据库是唯一事实来源）',
          len(panel._events) == 0, f'buffer={len(panel._events)}')

    # B1 删除选中 → 不复活
    table.clearSelection()
    table.selectRow(2)
    panel._on_delete_selected()
    check('B1 删除选中后表里只剩 2 行', table.rowCount() == 2,
          f'rowCount={table.rowCount()}')
    check('B1 删除选中后数据库只剩 2 条',
          db.count_over_height_events() == 2,
          f'count={db.count_over_height_events()}')
    check('B1 删除选中的行没有复活',
          all(int(i or 0) > 0 for _, i, _ in row_ids(table)),
          f'rows={row_ids(table)}')

    # B2 「删除已处理」→ 不复活
    panel._on_acknowledge_all()
    panel._on_clear()
    check('B2 删除已处理后表里 0 行', table.rowCount() == 0,
          f'rowCount={table.rowCount()}')
    check('B2 删除已处理后数据库 0 条',
          db.count_over_height_events() == 0,
          f'count={db.count_over_height_events()}')

    # B3 来源列中文，且与筛选下拉一致
    section('需求B：来源列与筛选下拉口径一致')
    tmp3 = tempfile.mkdtemp(prefix='r33B3_')
    db3 = DatabaseManager(db_path=os.path.join(tmp3, 'b3.db'))
    panel3 = AlertPanel(db_manager=db3)
    panel3.on_over_height(mk_event('2026-03-25 16:14:31', 10, 22.50, '一级',
                                    src='video'))
    panel3.on_over_height(mk_event('2026-03-25 16:14:40', 0, 31.20, '三级',
                                    sess='sess2', mmsi='413999999', src='image',
                                    lvthr=30.0))
    panel3.refresh()
    t3 = panel3.event_table
    srcs = sorted(t3.item(r, 6).text() for r in range(t3.rowCount()))
    check('B3 来源列显示「图片 / 视频」', srcs == sorted(['视频', '图片']),
          f'来源列={srcs}')
    # 按下拉里的口径筛
    idx = panel3.filter_source.findData('video')
    panel3.filter_source.setCurrentIndex(idx)
    panel3.refresh()
    check('B3 按「视频」筛选只剩 1 行', t3.rowCount() == 1,
          f'rowCount={t3.rowCount()}')

    # B4 统计数字与数据库真实计数一致
    section('需求B：统计数字必须用数据库真实计数')
    tmp4 = tempfile.mkdtemp(prefix='r33B4_')
    db4 = DatabaseManager(db_path=os.path.join(tmp4, 'b4.db'))
    panel4 = AlertPanel(db_manager=db4)
    for i in range(5):
        panel4.on_over_height(mk_event('2026-03-25 16:14:%02d' % (31 + i),
                                        i, 22.50, '一级'))
    panel4.on_over_height(mk_event('2026-03-25 16:14:40', 0, 31.20, '三级',
                                    sess='sess2', mmsi='413999999',
                                    src='image', lvthr=30.0))
    panel4.refresh()
    stat = panel4.stat_label.text()
    check('B4 统计含真实总数 6', '共 6 条' in stat, f'stat={stat!r}')
    check('B4 统计含真实待处理数 6', '待处理 6 条' in stat, f'stat={stat!r}')

    panel4.filter_pending_only.setChecked(True)
    panel4.refresh()
    stat2 = panel4.stat_label.text()
    check('B4 「只看待处理」后统计正确', '待处理 6 条' in stat2,
          f'stat={stat2!r}')

    # B5 MMSI 检索
    panel4.filter_pending_only.setChecked(False)
    panel4.filter_mmsi.setText('413999999')
    panel4.refresh()
    check('B5 MMSI 检索只剩 1 行', panel4.event_table.rowCount() == 1,
          f'rowCount={panel4.event_table.rowCount()}')
    check('B5 MMSI 检索后统计总数为 1',
          '共 1 条' in panel4.stat_label.text(),
          f'stat={panel4.stat_label.text()!r}')

    # B6 内存未入库记录与库记录不重复显示
    section('需求B：内存未入库记录与库记录不重复')
    tmp6 = tempfile.mkdtemp(prefix='r33B6_')
    db6 = DatabaseManager(db_path=os.path.join(tmp6, 'b6.db'))
    panel6 = AlertPanel(db_manager=db6)
    ev = mk_event('2026-03-25 16:14:31', 10, 22.50, '一级')
    db6.insert_over_height_event(ev)
    panel6.refresh()
    n_db = panel6.event_table.rowCount()
    # 再塞一份同键的"未入库"副本
    panel6._events.append(dict(ev))
    panel6.refresh()
    check('B6 同键副本不会重复显示', panel6.event_table.rowCount() == n_db,
          f'rowCount={panel6.event_table.rowCount()} vs {n_db}')

    # B7 limit 截断
    section('需求B：limit 截断后行数不超限')
    tmp7 = tempfile.mkdtemp(prefix='r33B7_')
    db7 = DatabaseManager(db_path=os.path.join(tmp7, 'b7.db'))
    panel7 = AlertPanel(db_manager=db7)
    for i in range(8):
        panel7.on_over_height(mk_event('2026-03-25 16:14:%02d' % (31 + i),
                                        i, 22.50, '一级'))
    panel7._events.append(mk_event('2026-03-25 16:15:00', 99, 22.50, '一级'))
    panel7.refresh()
    limit = panel7._collect_filters().get('limit')
    check('B7 查询带 limit 截断', limit is not None, f'limit={limit}')
    check('B7 显示行数不超过 limit',
          panel7.event_table.rowCount() <= int(limit or 999),
          f'rowCount={panel7.event_table.rowCount()} limit={limit}')


# ==================================================================
# C. 根因：入库不能静默丢记录
# ==================================================================
def _req_C(app):
    from Core.database.manager import DatabaseManager

    section('根因C：缺列时记录不能静默丢失')
    tmp = tempfile.mkdtemp(prefix='r33C_')
    db = DatabaseManager(db_path=os.path.join(tmp, 'c.db'))
    # 只给必须的几个键，**故意不给** acknowledged / ack_time / notes
    partial = dict(event_time='2026-03-25 16:14:31', mmsi='413289060',
                   session_id='sess1', track_uid='sess1:1', height_m=22.5,
                   threshold_m=30.0, exceed_ratio=0.75, level_threshold_m=25.0,
                   alert_level='一级', source_type='video', source_path='v.mp4',
                   frame_index=10, distance_m=1000.0, confidence=0.9)
    nid = db.insert_over_height_event(partial)
    check('C1 缺列也能入库并返回主键', nid > 0, f'id={nid}')
    check('C1 缺列时记录真的在库里',
          db.count_over_height_events() == 1,
          f'count={db.count_over_height_events()}')
    row = db.query_over_height_events(limit=10)
    check('C1 缺列时默认值被正确填上',
          bool(row) and int(row[0]['acknowledged'] or 0) == 0,
          f'row={row[0] if row else None}')

    # 显式传 None 的键也要能落库
    partial2 = dict(partial)
    partial2['acknowledged'] = None
    partial2['notes'] = None
    nid2 = db.insert_over_height_event(partial2)
    check('C2 显式 None 的列不会把整条记录写丢', nid2 > 0, f'id={nid2}')
    check('C2 库里两条都在', db.count_over_height_events() == 2,
          f'count={db.count_over_height_events()}')


def main():
    app = _install_mocks()
    print('第三十三轮验收：超高事件记录的检索 / 处理')
    _req_A(app)
    _req_B(app)
    _req_C(app)
    print(f'\n=== 汇总 ===')
    print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
    for f in FAIL:
        print('  FAIL: ' + f)
    return 0 if not FAIL else 1


if __name__ == '__main__':
    sys.exit(main())
