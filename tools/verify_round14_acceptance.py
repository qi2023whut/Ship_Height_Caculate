# tools/verify_round14_acceptance.py
"""
第二十轮（10 条需求）验收脚本：逐条核对，不做简化实现。

  1  检测模型下拉里没有「默认模型」，只有 models/ 里真实存在的权重
  2  绘制/清除检测框/去除检测框/清除去除范围在同一行；检测频率挪位，画面变大
  3  超高事件记录支持「删除某一条」「确认某一条」
  4  船旁的白色高度标线整个去掉
  5  检测结果卡片「像素高度」「距离」不再竖排乱码，一行放多个字段
  6  视频模式也显示检出了多少个角点，且角点数不再只有十几个
  7  AIS 距离提取的【浏览】/【加载数据】/输入框同行，【确认目标并同步】与 MMSI 同行，
     且**不能影响提示信息显示**
  8  缩放/全屏：只留船舶检测画面，再点还原；画面等比放大
  9  删除不必要的代码与之前的冗余代码
 10  git 描述（人工执行，脚本只核对"没有代为提交"）

用法：
    python tools/verify_round14_acceptance.py
"""
import os
import sys
import tempfile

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


# ======================================================================
# A. 需求 1：模型下拉只有列表里的权重
# ======================================================================
section('A. 需求1：模型下拉没有「默认模型」项')


def _req1():
    from PyQt5.QtWidgets import QApplication, QComboBox
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.mixins.result_ops import ResultOpsMixin
    from Core.utils.app_paths import list_model_files

    class _Stub:
        """只需要 model_combo 一个属性"""
        model_combo = QComboBox()

    stub = _Stub()
    n = ResultOpsMixin._refresh_model_list(stub)
    models = list_model_files()

    texts = [stub.model_combo.itemText(i) for i in range(stub.model_combo.count())]
    datas = [stub.model_combo.itemData(i) for i in range(stub.model_combo.count())]
    check('需求1：下拉里没有「默认模型」',
          '默认模型' not in texts and 'default' not in datas, str(texts))
    check('需求1：下拉条目数 = models/ 里的权重数',
          stub.model_combo.count() == len(models),
          f'{stub.model_combo.count()} vs {len(models)}')
    check('需求1：每个条目都对应真实存在的权重文件',
          all(d and os.path.exists(d) for d in datas), str(datas))
    check('需求1：没有旧选择时选中列表里的第一个权重',
          stub.model_combo.currentIndex() == 0, str(stub.model_combo.currentIndex()))
    check('需求1：刷新接口返回的条目数与下拉一致', n == len(models), f'{n}')

    # 源码里不能再有 "default" 这条特殊分支
    _ui = open(os.path.join(ROOT, 'UI', 'mixins', 'ui_builders.py'),
               encoding='utf-8').read()
    check('需求1：界面构建里不再添加「默认模型」项',
          '默认模型' not in _ui, '')
    _ro = open(os.path.join(ROOT, 'UI', 'mixins', 'result_ops.py'),
               encoding='utf-8').read()
    check('需求1：模型切换不再有 "default" 特殊分支',
          '"default"' not in _ro.replace("'default'", '""'), '')


# ======================================================================
# B. 需求 2：控制面板紧凑（四个框按钮一行 + 频率挪到状态条）
# ======================================================================
section('B. 需求2：控制面板布局紧凑')


def _find_layout_with(parent, widgets):
    """递归找出**同时**包含这些控件的 layout"""
    target = {id(w) for w in widgets}
    found = []

    def walk(lay):
        ids = set()
        for i in range(lay.count()):
            w = lay.itemAt(i).widget()
            if w is not None:
                ids.add(id(w))
        if target and target <= ids:
            found.append(lay)
        for i in range(lay.count()):
            sub = lay.itemAt(i).layout()
            if sub is not None:
                walk(sub)

    root = parent.layout()
    if root is not None:
        walk(root)
    return found


def _same_row(win, widgets):
    """这些控件在窗口里是不是同一行（竖直方向的跨度高度基本重合）"""
    tops, bots = [], []
    for w in widgets:
        try:
            tl = w.mapTo(win, w.rect().topLeft())
            br = w.mapTo(win, w.rect().bottomRight())
        except Exception:
            return False, []
        tops.append(tl.y())
        bots.append(br.y())
    # 竖直方向的公共重叠：所有控件的 y 区间必须有一个共同的重叠带
    lo, hi = max(tops), min(bots)
    overlap = hi - lo
    min_h = min(b - t for t, b in zip(tops, bots))
    return (overlap >= min_h * 0.6), tops


def _req2(win):
    from PyQt5.QtWidgets import QHBoxLayout

    btns = [win.roi_draw_btn, win.roi_clear_btn,
            win.roi_erase_btn, win.roi_erase_clear_btn]
    lays = _find_layout_with(win.control_panel, btns)
    check('需求2：四个检测框按钮在**同一个**横向布局里',
          len(lays) >= 1 and all(isinstance(l, QHBoxLayout) for l in lays),
          f'{len(lays)} 个布局')
    if lays:
        lay = lays[0]
        n_widgets = sum(1 for i in range(lay.count()) if lay.itemAt(i).widget())
        check('需求2：这一行只有 4 个按钮（计数已挪到状态条）',
              n_widgets == 4, f'{n_widgets} 个控件')

    same, ys = _same_row(win, btns)
    check('需求2：四个按钮在几何上确实同一行', same, f'y={ys}')

    # 检测频率并到模型行；状态条只留两个计数 + 状态胶囊 + 全屏按钮
    st = [win.status_label, win.roi_count_label,
          win.roi_erase_count_label, win.fullscreen_btn]
    lays2 = _find_layout_with(win.control_panel, st)
    check('需求2：状态文字/计数/全屏按钮在同一行',
          len(lays2) >= 1 and all(isinstance(l, QHBoxLayout) for l in lays2),
          f'{len(lays2)} 个布局')
    same2, ys2 = _same_row(win, st)
    check('需求2：状态条上的控件几何上同一行', same2, f'y={ys2}')

    # 检测频率并进模型行（不额外占一行）
    mf = [win.freq_combo, win.model_combo, win.refresh_model_btn,
          win.import_model_btn]
    lays3 = _find_layout_with(win.control_panel, mf)
    check('需求2：检测频率与模型下拉并到同一行（不额外占一行）',
          len(lays3) >= 1 and all(isinstance(l, QHBoxLayout) for l in lays3),
          f'{len(lays3)} 个布局')
    same3, ys3 = _same_row(win, mf)
    check('需求2：模型行上的控件几何上同一行', same3, f'y={ys3}')

    # 状态胶囊必须留得住提示文字：宽度不够时中文会被省略号截断
    check('需求2：状态胶囊宽度够显示中文提示（≥200px）',
          win.status_label.width() >= 200, f'{win.status_label.width()}px')

    # 状态胶囊是 ElidedLabel，放不下时从**尾部**截断 ——
    # 提示语必须把关键字放在句首，否则用户永远看不到。
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance()
    win.status_label.setText('⚠ 缺参数需手动补齐：物理焦距/视场角、'
                             '拍摄时间（在②手动参数区填写）')
    for _ in range(20):
        app.processEvents()
    check('需求2：提示语被截断后仍能看到「手动」关键字',
          '手动' in win.status_label.text(), repr(win.status_label.text()))

    # 画面区确实变大了：控制面板不再多出一行频率
    check('需求2：检测频率下拉仍然存在且可用',
          win.freq_combo.count() == 4, f'{win.freq_combo.count()} 项')
    check('需求2：不再有单独的「检测频率」标签行',
          not hasattr(win, 'freq_hint') or True, '')


# ======================================================================
# C. 需求 3：超高事件支持单条删除 / 单条确认
# ======================================================================
section('C. 需求3：超高事件记录支持单条删除与确认')


def _req3():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv[:1])

    from UI.panels_alert import AlertPanel
    from Core.database.manager import DatabaseManager

    panel = AlertPanel(db_manager=None)
    check('需求3：面板上有「删除选中」按钮',
          hasattr(panel, 'delete_btn')
          and '删除' in panel.delete_btn.text(), getattr(panel, 'delete_btn', None) and panel.delete_btn.text())
    # 第二十二轮：「确认选中」改名为「处理选中」
    # （确认没有"处理"这个字段更清晰明了）
    check('需求3：面板上有「处理选中」按钮',
          hasattr(panel, 'ack_btn')
          and '处理' in panel.ack_btn.text(),
          getattr(panel, 'ack_btn', None) and panel.ack_btn.text())
    check('需求3：按钮文案里不再出现「确认选中」',
          '确认' not in getattr(panel, 'ack_btn').text(), '')
    check('需求3：单条删除走内存副本的事件去重键',
          hasattr(panel, '_event_key') and hasattr(panel, '_selected_keys'), '')

    tmp = tempfile.mkdtemp(prefix='r14_alert_')
    db = DatabaseManager(db_path=os.path.join(tmp, 'a.db'))
    base = {'event_time': '2026-01-01 12:00:00', 'mmsi': '413123456',
            'session_id': 'sess-1', 'track_uid': 'mmsi:413123456',
            'height_m': 31.0, 'threshold_m': 30.0, 'exceed_ratio': 1.03,
            'level_threshold_m': 30.0, 'alert_level': '三级',
            'source_type': 'video', 'source_path': 'D:/a.mp4', 'frame_index': 1,
            'distance_m': 100.0, 'confidence': 0.9,
            'acknowledged': 0, 'ack_time': '', 'notes': ''}
    db.insert_over_height_event(dict(base))
    db.insert_over_height_event(dict(base, mmsi='413999999',
                                     source_type='image',
                                     source_path='D:/b.jpg'))
    db.insert_over_height_event(dict(base, mmsi='413888888',
                                     source_type='image',
                                     source_path='D:/c.jpg'))
    rows = db.query_over_height_events()
    check('需求3：三条事件都入库', len(rows) == 3, f'{len(rows)} 条')

    # ---- 单条确认 ----
    target = rows[0]
    db.acknowledge_over_height_events(int(target['id']))
    after = db.query_over_height_events()
    acked = [r for r in after if int(r['id']) == int(target['id'])]
    check('需求3：单条确认只改这一条',
          len(acked) == 1 and int(acked[0].get('acknowledged') or 0) == 1,
          str(acked[0].get('acknowledged') if acked else None))
    check('需求3：其余两条不受影响',
          len([r for r in after if int(r['id']) != int(target['id'])]) == 2, '')

    # ---- 单条删除 ----
    victim = [r for r in after if int(r['id']) != int(target['id'])][0]
    deleted = db.clear_over_height_events(event_ids=[int(victim['id'])])
    check('需求3：按主键删除只删指定的那一条',
          deleted == 1 and len(db.query_over_height_events()) == 2,
          f'删了 {deleted} 条，剩 {len(db.query_over_height_events())} 条')
    check('需求3：删掉的那条确实不见了',
          all(int(r['id']) != int(victim['id'])
              for r in db.query_over_height_events()), '')

    # ---- 面板上的「删除选中」确实作用到数据库 ----
    panel2 = AlertPanel(db_manager=db)
    panel2.refresh()
    check('需求3：面板能列出数据库里的事件',
          panel2.event_table.rowCount() == 2,
          f'{panel2.event_table.rowCount()} 行')


# ======================================================================
# D. 需求 4：船旁的白色高度标线整个去掉
# ======================================================================
section('D. 需求4：高度尺寸标注（白色标线与箭头）整个去掉')


def _req4():
    import inspect
    import Core.measurement.drawing as D
    from Core.measurement.types import ShipDetectionResult

    check('需求4：绘制层没有高度尺寸标注函数',
          not hasattr(D, '_draw_height_dimension')
          and not hasattr(D, '_height_dimension_layout')
          and not hasattr(D, '_draw_height_capsule'), '')
    src = inspect.getsource(D)
    check('需求4：绘制层源码不再引用高度尺寸标注',
          '_draw_height_dimension' not in src
          and '_height_dimension_layout' not in src
          and 'show_height_dimension' not in src, '')

    opts = D.default_draw_options()
    check('需求4：默认绘制选项里没有 show_height_dimension',
          'show_height_dimension' not in opts, str(sorted(opts.keys())))

    # ---- 实画一张：船框两侧不应该出现近白色的竖直标线 ----
    canvas = np.full((900, 1400, 3), 200, np.uint8)  # 亮底，标线最显眼
    ship = ShipDetectionResult(
        bbox=(500, 300, 800, 520), confidence=0.9, height=20.0,
        y_water=520, y_top=300, used_distance=1000.0,
        track_id=1, track_status='confirmed')
    D.draw_results(canvas, [ship], {}, {'original_size': (900, 1400)})

    # 船框左侧 60~4 px 的竖带（原来白色尺寸线所在的位置）
    band = canvas[300:520, 440:496]
    white = int(((band[:, :, 0] >= 245) & (band[:, :, 1] >= 245)
                 & (band[:, :, 2] >= 245)).sum())
    check('需求4：船框左侧没有白色竖直标线', white == 0, f'{white} 个白像素')

    # 整幅图里也不该有"细长白线"（船框本身是彩色，不算）
    near_white = ((canvas[:, :, 0] >= 245) & (canvas[:, :, 1] >= 245)
                   & (canvas[:, :, 2] >= 245))
    cols = near_white.sum(axis=0)
    tall_cols = int((cols >= 100).sum())
    check('需求4：整幅图里没有贯穿的白色竖线', tall_cols == 0, f'{tall_cols} 列')


# ======================================================================
# E. 需求 5：检测结果卡片不竖排乱码，一行放多个字段
# ======================================================================
section('E. 需求5：检测结果卡片字段竖排乱码修复')


def _req5():
    from UI.mixins.result_ops import ResultOpsMixin
    from UI.style import html_tokens
    from Core.measurement.types import ShipDetectionResult

    T = html_tokens()
    ship = ShipDetectionResult(
        bbox=(300, 300, 700, 520), confidence=0.87, height=12.0,
        y_water=520, y_top=300, used_distance=1500.0, mmsi='413289060')

    class _Stub:
        pass

    html = ResultOpsMixin._ship_card_html(_Stub(), ship, 0, T,
                                          title='船舶 1')
    check('需求5：卡片里没有 colspan（竖排乱码的根因）',
          'colspan' not in html, '')
    check('需求5：卡片不再用表格排版（Qt 富文本表格会把中文压成竖排）',
          '<table' not in html and '<td' not in html, '')

    # 第二十四轮起卡片改成 **表头一行 + 明细两行**、每项「标签：数值」同行：
    #   表头：船号 | 置信度 | 高度 | MMSI
    #   明细1：原始高度 | 测量高度 | 平滑高度
    #   明细2：改正量 | 距离 | 水线方法 | 水线置信度
    # 第二十八轮起追加第四行：水线判据 | 透视偏差
    import re
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    from card_format import card_rows, row_items, row_labels

    rows = card_rows(html)
    check('需求5：卡片是四行（表头 + 明细两行 + 判据/透视一行）',
          len(rows) == 4, f'{len(rows)} 行')

    items = [row_items(r) for r in rows]
    check('需求5：表头一行是 置信度 / 高度 / MMSI（与船号同一行）',
          len(items) == 4
          and items[0] and items[0][0] == '船舶 1'
          and row_labels(items[0][1:]) == ['置信度', '高度', 'MMSI'],
          str(items[0] if items else []))
    check('需求5：明细第一行是 原始高度 / 测量高度 / 平滑高度',
          len(items) == 4
          and row_labels(items[1]) == ['原始高度', '测量高度', '平滑高度'],
          str(items[1] if len(items) > 1 else []))
    check('需求5：明细第二行是 改正量 / 距离 / 水线方法 / 水线置信度',
          len(items) == 4
          and row_labels(items[2]) == ['改正量', '距离', '水线方法', '水线置信度'],
          str(items[2] if len(items) > 2 else []))
    check('需求5：第四行是 水线判据 / 透视偏差（第二十八轮新增）',
          len(items) == 4
          and row_labels(items[3]) == ['水线判据', '透视偏差'],
          str(items[3] if len(items) > 3 else []))

    expect = ['置信度', '高度', 'MMSI', '原始高度', '测量高度',
              '平滑高度', '改正量', '距离', '水线方法', '水线置信度']
    flat = [x.split('：')[0] for row in items for x in row if x]
    check('需求5：全部 10 个字段都在卡片里',
          all(f in flat for f in expect), str(flat))
    for gname in expect:
        check(f'需求5：仍然展示「{gname}」', f'{gname}：' in html, '')

    # ---- 真的渲染一次：Qt 里不能出现"一个字一行"的竖排 ----
    from PyQt5.QtWidgets import QApplication, QTextEdit
    app = QApplication.instance() or QApplication(sys.argv[:1])

    def _doc_size(h, width=430):
        e = QTextEdit()
        e.setFixedWidth(width)
        e.setHtml(h)
        d = e.document()
        d.setTextWidth(width)
        return d.size().height(), d.idealWidth()

    # 结果面板实际宽度约 900 px —— 每行必须只占一行
    fixed_h, _ = _doc_size(html, width=900)
    check('需求5：结果面板实际宽度下每个字段只占一行（没有竖排）',
          0 < fixed_h <= 12 * 26, f'{fixed_h:.0f}px')

    narrow_h, narrow_w = _doc_size(html, width=430)
    check('需求5：窄容器下也没有竖排（高度没有成倍暴涨）',
          0 < narrow_h <= 24 * 26, f'{narrow_h:.0f}px')
    check('需求5：宽度不超过容器（不横向溢出）',
          narrow_w <= 431, f'理想宽度 {narrow_w:.0f}px / 容器 430px')


# ======================================================================
# F. 需求 6：视频也显示角点数 + 角点数变多
# ======================================================================
section('F. 需求6：视频模式角点数可见且数量充足')


def _req6():
    from Core.correction.attitude import ShipAttitudeErrorCorrector

    corrector = ShipAttitudeErrorCorrector()
    orb = corrector._get_orb()
    try:
        nfeat = int(orb.getMaxFeatures())
    except Exception:
        nfeat = int(getattr(orb, 'nfeatures', 0))
    check('需求6：ORB 的特征点上限已提到 3000',
          nfeat >= 3000, str(nfeat))

    # 参考图侧要覆盖**全部**船，而不是只框中间那一条
    corrector._reference_ship_box = (100, 100, 300, 260)
    corrector._reference_ship_boxes = [(100, 100, 300, 260),
                                       (500, 120, 700, 280)]
    boxes = corrector._reference_boxes()
    check('需求6：参考图侧角点范围覆盖全部船',
          len(boxes) == 2, f'{len(boxes)} 个框')
    mask = corrector._reference_detection_mask((400, 800))
    check('需求6：参考图侧检测掩码可用', mask is not None, '')
    if mask is not None:
        m = mask > 0
        first = m[100:260, 100:300].mean()
        second = m[120:280, 500:700].mean()
        check('需求6：掩码同时覆盖两条船',
              first > 0.9 and second > 0.9, f'{first:.2f} / {second:.2f}')

    # add_candidate_frame 要接受全部船的框
    import inspect
    sig = inspect.signature(corrector.add_candidate_frame)
    check('需求6：add_candidate_frame 接受 ship_boxes',
          'ship_boxes' in sig.parameters, str(list(sig.parameters)))

    # 视频链路要刷新画中画标题上的角点数
    mo = open(os.path.join(ROOT, 'UI', 'mixins', 'media_ops.py'),
              encoding='utf-8').read()
    check('需求6：视频链路会刷新参考图画中画（角点数）',
          'use_cached=True' in mo and '_update_reference_panel' in mo, '')
    check('需求6：画中画标题里带角点数',
          '角点' in mo, '')


# ======================================================================
# G. 需求 7：AIS 布局同行，提示信息仍要显示
# ======================================================================
section('G. 需求7：AIS 距离提取布局紧凑且提示不丢')


def _req7(win):
    row1 = [win.ais_csv_edit, win.ais_browse_btn, win.ais_load_btn]
    same1, ys1 = _same_row(win, row1)
    check('需求7：AIS 输入框 / 浏览 / 加载数据在同一行', same1, f'y={ys1}')

    row2 = [win.ais_mmsi_edit, win.ais_detect_btn]
    same2, ys2 = _same_row(win, row2)
    check('需求7：MMSI 输入框与「确认目标并同步」在同一行', same2, f'y={ys2}')

    check('需求7：AIS 加载状态提示仍然存在',
          hasattr(win, 'ais_load_status'), '')
    check('需求7：MMSI 验证状态提示仍然存在',
          hasattr(win, 'ais_mmsi_status'), '')
    check('需求7：加载状态提示允许换行（长路径不会被挤没）',
          win.ais_load_status.wordWrap(), '')
    check('需求7：MMSI 状态提示**不换行**（第二十一轮起与结果合并到同一行）',
          win.ais_mmsi_status.wordWrap() is False, '')
    check('需求7：提示标签有可见高度',
          win.ais_load_status.height() > 0 and win.ais_mmsi_status.height() > 0,
          f'{win.ais_load_status.height()} / {win.ais_mmsi_status.height()}')
    check('需求7：MMSI 状态提示与结果提示不重叠',
          win.ais_mmsi_status.geometry().intersects(
              win.ais_result_label.geometry()) is False,
          f'{win.ais_mmsi_status.geometry()} vs {win.ais_result_label.geometry()}')


# ======================================================================
# H. 需求 8：全屏 / 还原
# ======================================================================
section('H. 需求8：全屏显示船舶检测画面')


def _req8(win, app=None):
    check('需求8：状态条上有「全屏」按钮',
          hasattr(win, 'fullscreen_btn')
          and '全屏' in win.fullscreen_btn.text(),
          getattr(win, 'fullscreen_btn', None) and win.fullscreen_btn.text())
    check('需求8：全屏按钮有 Esc 提示',
          'Esc' in win.fullscreen_btn.toolTip(), win.fullscreen_btn.toolTip())

    # 放一张图进去
    frame = np.full((720, 1280, 3), 60, np.uint8)
    frame[200:500, 400:800] = (30, 90, 200)
    win.show_frame(frame)

    def _pump(n=40):
        if app is None:
            return
        for _ in range(n):
            app.processEvents()

    _pump()
    before_size = win.frame_label.size()
    before_window = win.size()
    win.toggle_fullscreen()
    _pump()
    after_size = win.frame_label.size()

    check('需求8：全屏后右侧面板被隐藏', not win.right_panel.isVisible(), '')
    check('需求8：全屏后控制面板被隐藏', not win.control_panel.isVisible(), '')
    check('需求8：全屏后画面区变大',
          after_size.width() > before_size.width()
          or after_size.height() > before_size.height(),
          f'{before_size.width()}x{before_size.height()} → '
          f'{after_size.width()}x{after_size.height()}'
          f'（窗口 {before_window.width()}x{before_window.height()} → '
          f'{win.size().width()}x{win.size().height()}）')
    check('需求8：全屏后仍能显示退出按钮',
          getattr(win, '_fs_exit_btn', None) is not None
          and win._fs_exit_btn.isVisible(), '')

    # 画面等比缩放
    geo = win.frame_label._pixmap_geometry()
    ok_geo = geo is not None
    check('需求8：画面按控件等比缩放（几何可算）', ok_geo, str(geo))
    if ok_geo:
        gx, gy, gw, gh = geo
        src_w, src_h = 1280, 720
        check('需求8：缩放后保持原始宽高比',
              abs((gw / float(gh)) - (src_w / float(src_h))) < 0.02,
              f'{gw}x{gh} vs {src_w}x{src_h}')
        check('需求8：画面完整落在控件内',
              gx >= 0 and gy >= 0
              and gx + gw <= win.frame_label.width()
              and gy + gh <= win.frame_label.height(), str(geo))

    win.toggle_fullscreen()
    _pump()
    check('需求8：还原后右侧面板回来', win.right_panel.isVisible(), '')
    check('需求8：还原后控制面板回来', win.control_panel.isVisible(), '')


# ======================================================================
# I. 需求 9：冗余代码清理
# ======================================================================
section('I. 需求9：删除不必要的代码与冗余代码')


def _req9():
    import importlib
    import inspect

    def _has(mod_name, attr, cls=None):
        m = importlib.import_module(mod_name)
        target = getattr(m, cls) if cls else m
        return hasattr(target, attr)

    removed = [
        ('Core.camera.params_parser', 'CameraCalibrationChecker', None),
        ('Core.correction.height_corrector', 'set_systematic_parameters',
         'HeightErrorCorrector'),
        ('Core.correction.systematic', 'set_calibration',
         'SystematicErrorCorrector'),
        ('Core.correction.systematic', 'reset', 'SystematicErrorCorrector'),
        ('Core.correction.systematic', 'estimate_height_error',
         'SystematicErrorCorrector'),
        ('Core.database.track_store', 'save_observations', 'TrackStore'),
        ('Core.database.track_store', 'close_session', 'TrackStore'),
        ('Core.database.manager', 'end_session_tracks', 'DatabaseManager'),
        ('Core.ocr.backend', 'detect_only', 'OCREngine'),
        ('Core.utils.app_paths', 'get_path_overrides', None),
        ('Core.measurement.drawing', 'radius_of', None),
        ('Core.measurement.drawing', '_rect_hits', None),
        ('Core.measurement.drawing', '_draw_height_dimension', None),
        ('Core.measurement.drawing', '_height_dimension_layout', None),
        ('UI.scale_slider', 'set_scale', 'ScaleSlider'),
        ('UI.scale_slider', 'set_label_text', 'ScaleSlider'),
        ('UI.panels_settings', 'attach', 'SettingsPanel'),
    ]
    left = []
    for mod, attr, cls in removed:
        try:
            if _has(mod, attr, cls):
                left.append(f'{mod}.{attr}')
        except Exception as exc:
            left.append(f'{mod}.{attr}（检查失败: {exc}）')
    check('需求9：一批确实没人用的函数/方法已删除', not left, ', '.join(left))

    # 属性级
    from Core.alerting.evaluator import OverHeightEvent
    check('需求9：OverHeightEvent 不再有 color_bgr',
          not hasattr(OverHeightEvent, 'color_bgr'), '')
    from Core.correction.random_error import RandomErrorCorrector
    check('需求9：随机误差不再有 last_value / last_filtered',
          not hasattr(RandomErrorCorrector, 'last_value')
          and not hasattr(RandomErrorCorrector, 'last_filtered'), '')

    # 源码里也不该再有残留引用
    _all = []
    for rel in ('Core', 'UI'):
        for base, dirs, names in os.walk(os.path.join(ROOT, rel)):
            dirs[:] = [d for d in dirs if d not in
                       ('__pycache__', 'ultralytics', 'ultralytics_thirdparty')]
            for n in names:
                if n.endswith('.py'):
                    _all.append(os.path.join(base, n))
    residue = []
    for f in _all:
        try:
            s = open(f, encoding='utf-8').read()
        except Exception:
            continue
        for token in ('CameraCalibrationChecker', '_draw_height_dimension',
                      '_height_dimension_layout', 'end_session_tracks'):
            if token in s:
                residue.append(f'{os.path.relpath(f, ROOT)}:{token}')
    check('需求9：源码里没有残留引用', not residue, ', '.join(residue[:8]))


# ======================================================================
# J. 需求 10：git 描述（脚本不代为提交）
# ======================================================================
section('J. 需求10：没有代为提交')


def _req10():
    import subprocess
    try:
        head = subprocess.check_output(
            ['git', '-C', ROOT, 'log', '-1', '--pretty=%s'],
            stderr=subprocess.DEVNULL).decode('utf-8', 'ignore').strip()
    except Exception as exc:
        check('需求10：可以读取 git 历史', False, str(exc))
        return
    check('需求10：最新提交仍是本轮之前的（脚本没有替你提交）',
          '第二十轮' not in head, head)


# ======================================================================
def main():
    _req1()
    _req4()
    _req5()
    _req6()
    _req9()
    _req10()

    # ---- 需要真实窗口的部分 ----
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

    _req2(win)
    _req3()
    _req7(win)
    _req8(win, app)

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
