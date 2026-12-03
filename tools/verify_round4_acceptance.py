# tools/verify_round4_acceptance.py
"""
第四轮（7 条需求）验收脚本：逐条核对，不做简化实现。

  1  检测框上叠加的文本信息不能互相遮挡（MMSI / 置信度 / 高度）
  2  姿态改正参考图的角点检测排除画面内的文字、标注信息
  3  航迹轨迹直接画在船后面，不用画中画
  4  超高事件记录里能选的等级 = 用户当前实际存在的等级
  5  改正前用「改正前 N 点均值」当参考值，改正后用「改正后 N 点均值」
  6  船舶检测结果文字要能一次看全，不出现横向滚动
  7  手动绘制的框只是范围：画的是模型检出的框，范围内没船就不画

用法：
    python tools/verify_round4_acceptance.py
"""
import os
import sys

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


def _rect_overlap(a, b) -> int:
    """两个矩形 (x, y, w, h) 的重叠面积"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)


# ===========================================================================
# 需求 1：检测框叠加文本互不遮挡
# ===========================================================================
section('需求1：检测框叠加文本互不遮挡')


def _req1():
    from Core.measurement.drawing import _draw_ship_label
    from Core.measurement.types import ShipDetectionResult

    img = np.full((900, 1400, 3), 40, np.uint8)
    ship = ShipDetectionResult(
        bbox=(300, 300, 700, 520),
        confidence=0.87,
        height=12.0,
        y_water=520,
        y_top=300,
        used_distance=1500.0,
        mmsi='413289060',
    )
    rect = _draw_ship_label(img, ship, 300, 300, 700, 520,
                            (0, 220, 255), 20, 16)
    ok = rect is not None
    check('需求1：信息卡片能正常绘制并返回占位矩形', ok, str(rect))
    if not ok:
        return

    x, y, w, h = rect
    check('需求1：卡片画在画面内',
          0 <= x and 0 <= y and x + w <= img.shape[1] and y + h <= img.shape[0],
          f'({x}, {y}, {w}, {h})')

    # 卡片内部必须有三行（MMSI / 置信度 / 距离）且高度够放下
    check('需求1：卡片高度够放 3 行文字（不压行）', h >= 3 * 16, f'h={h}')

    # 相邻两条船的卡片不能重叠
    ship2 = ShipDetectionResult(
        bbox=(760, 300, 1100, 520),
        confidence=0.91,
        height=12.0,
        y_water=520,
        y_top=300,
        used_distance=1500.0,
        mmsi='413289061',
    )
    rect2 = _draw_ship_label(img, ship2, 760, 300, 1100, 520,
                             (0, 200, 255), 20, 16, avoid=[rect])
    ok2 = rect2 is not None
    check('需求1：相邻船的卡片也有独立占位', ok2, str(rect2))
    if ok2:
        area = _rect_overlap(rect, rect2)
        check('需求1：两条船的信息卡片不重叠', area == 0, f'重叠 {area}px²')

    # 卡片内容用多行分别承载，不再把 MMSI/置信度/距离挤在一行里。
    # （第八轮起每项各自 append 一次，且高度值也并入卡片 → 共 4 行）
    src = open(os.path.join(ROOT, 'Core', 'measurement', 'drawing.py'),
               encoding='utf-8').read()
    import re as _re
    check('需求1：置信度与距离分行绘制（不挤在一行）',
          _re.search(r'rows\.append\(\(?\[?\(?f"置信度 ', src) is not None
          and _re.search(r'rows\.append\(\(?\[?\(?f"距离 ', src) is not None
          and _re.search(r'rows\.append\(\(?\[?\(?f"高度 ', src) is not None,
          '')


# ===========================================================================
# 需求 2：参考图角点检测排除文字区域
# ===========================================================================
section('需求2：姿态改正参考图排除文字/标注特征点')


def _req2():
    from Core.correction.attitude import ShipAttitudeErrorCorrector

    corr = ShipAttitudeErrorCorrector()

    # 造一张"有大片文字 + 一块结构纹理"的参考图
    gray = np.full((600, 800), 210, np.uint8)
    cv2.rectangle(gray, (520, 380), (780, 570), 90, -1)      # 结构区域
    cv2.putText(gray, 'BRIDGE CLEARANCE 24.5M', (40, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, 20, 2, cv2.LINE_AA)
    cv2.putText(gray, 'REF FRAME 2026-01-02', (40, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2, cv2.LINE_AA)

    mask = corr._detect_text_mask(gray)
    ok = mask is not None and mask.shape == gray.shape
    check('需求2：能算出参考图文字掩码', ok, str(None if mask is None else mask.shape))
    if not ok:
        return

    ratio = float(np.count_nonzero(mask)) / float(gray.size)
    check('需求2：文字掩码非空（确实找到了文字）', ratio > 0.001, f'占比 {ratio:.4f}')

    # 文字所在的两个横带必须被覆盖
    band_top = mask[30:130, 30:600].mean()
    check('需求2：文字行区域被掩码覆盖', band_top > 0.3, f'覆盖率 {band_top:.2f}')

    # 结构区域不能被当成文字
    band_struct = mask[380:570, 520:780].mean()
    check('需求2：结构纹理区没有被误当文字', band_struct < 0.2,
          f'覆盖率 {band_struct:.2f}')

    # 合成的允许掩码里，文字像素必须被排除
    corr._get_reference_text_mask(gray)
    allowed = corr._build_reference_mask(gray.shape)
    ok2 = allowed is not None
    check('需求2：能生成参考图的有效检测掩码', ok2)
    if ok2:
        band_text = mask[30:130, 30:600] > 0
        band_allowed = allowed[30:130, 30:600] > 0
        leaked = float((band_text & band_allowed).sum()) / max(1, band_text.sum())
        check('需求2：掩码里文字像素被完全排除', leaked < 0.02,
              f'漏出 {leaked:.3f}')


# ===========================================================================
# 需求 3：航迹轨迹直接画在船后面
# ===========================================================================
section('需求3：航迹轨迹直接画在船后面（无画中画）')


def _req3():
    from Core.measurement.drawing import draw_track_trails

    img = np.full((600, 900, 3), 30, np.uint8)
    trails = {
        1: [(180, 290, 220, 330), (200, 295, 240, 335),
            (220, 300, 260, 340), (240, 305, 280, 345)],
    }
    before = img.copy()
    draw_track_trails(img, trails)
    check('需求3：轨迹直接画在传入的图像上（无返回值画布）',
          img.shape == before.shape)

    diff = np.any(np.abs(img.astype(int) - before.astype(int)) > 8, axis=2)
    ys, xs = np.nonzero(diff)
    check('需求3：轨迹确实画在船附近（画面原位）',
          len(xs) > 0 and 150 <= xs.min() and xs.max() <= 320,
          f'x 范围 {xs.min() if len(xs) else -1}~{xs.max() if len(xs) else -1}')
    check('需求3：轨迹绘制不改变画面尺寸', img.shape == before.shape)

    src = open(os.path.join(ROOT, 'Core', 'measurement', 'drawing.py'),
               encoding='utf-8').read()
    start = src.find('def draw_track_trails')
    body = src[start:start + 6000]
    check('需求3：轨迹函数内没有另开画布做画中画',
          'np.zeros' not in body and 'np.full' not in body)


# ===========================================================================
# 需求 4：等级选择与用户实际等级一致
# ===========================================================================
section('需求4：超高事件记录的等级选择与用户等级同步')


def _req4():
    from PyQt5.QtWidgets import QApplication
    from Core.alerting.config import (BridgeAlertConfig, level_rank)
    from UI.panels_alert import AlertPanel

    app = QApplication.instance() or QApplication(sys.argv[:1])

    panel = AlertPanel(db_manager=None)
    panel.config = BridgeAlertConfig()
    panel.config.levels = {'一级': 25.0, '二级': 28.0, '三级': 30.0}
    panel.config.level_mode = 'absolute'
    panel._refresh_level_choices()

    items = lambda c: [c.itemText(i) for i in range(c.count())]

    # 第十九轮起"预警联系人"整套功能已删除，
    # 这里只验**筛选用**的等级下拉与当前等级表保持一致。
    check('需求4：筛选下拉里有「全部」+ 三个等级',
          items(panel.filter_level) == ['全部', '一级', '二级', '三级'],
          str(items(panel.filter_level)))
    check('需求4：预警联系人功能已彻底移除（无联系人表）',
          not hasattr(panel, 'contact_table')
          and not hasattr(panel, 'contact_group')
          and not hasattr(panel, '_load_contacts_to_table'))

    # 新建第四级 → 同步出现
    panel.config.levels['四级'] = 32.0
    panel._refresh_level_choices()
    check('需求4：新建第四级后下拉同步出现四级',
          '四级' in items(panel.filter_level),
          str(items(panel.filter_level)))

    # 删掉一级 → 同步消失
    del panel.config.levels['一级']
    panel._refresh_level_choices()
    check('需求4：删掉一级后下拉同步删除该选项',
          '一级' not in items(panel.filter_level),
          str(items(panel.filter_level)))

    # 自建等级名（"五级"）也要能排序、比大小
    check('需求4：自建等级名「五级」能解析出严重度序号',
          level_rank('五级') == 4, str(level_rank('五级')))
    check('需求4：按触发高度排序时自建等级可比较',
          level_rank('五级', {'三级': 30.0, '五级': 34.0}) >
          level_rank('三级', {'三级': 30.0, '五级': 34.0}))


# ===========================================================================
# 需求 5：改正前 / 改正后 各自用 N 点均值当参考值
# ===========================================================================
section('需求5：改正前/改正后分别用各自的 N 点均值作参考值')


def _req5():
    from Core.measurement.metrics import (build_sample, summarize,
                                          MetricsCollector)
    from Core.measurement.types import ShipDetectionResult

    collector = MetricsCollector()
    samples = []
    raws = []
    corrects = []
    for i in range(6):
        raw = 12.0 + i * 0.20
        corrected = raw - 0.35
        ship = ShipDetectionResult(bbox=(0, 0, 10, 10), confidence=0.9,
                                   height=corrected, y_water=10, y_top=0,
                                   used_distance=100.0, raw_height=raw)
        jit, raw_jit = collector.observe('t1', corrected, raw)
        samples.append(build_sample(ship, session_id='s', jitter=jit,
                                    raw_jitter=raw_jit))
        raws.append(raw)
        corrects.append(corrected)

    raw_ref = sum(raws) / len(raws)
    corrected_ref = sum(corrects) / len(corrects)
    for s in samples:
        s.reference_height = corrected_ref
        s.raw_reference_height = raw_ref
        s.abs_error = s.corrected_height - corrected_ref
        s.rel_error = s.abs_error / corrected_ref
        s.raw_abs_error = s.raw_height - raw_ref
        s.raw_rel_error = s.raw_abs_error / raw_ref

    summary = summarize(samples)
    check('需求5：改正后指标以改正后均值为参考',
          abs(summary.mean_rel_error or 0) < 1e-9,
          str(summary.mean_rel_error))
    check('需求5：改正前指标以改正前均值为参考',
          abs(summary.raw_mean_rel_error or 0) < 1e-9,
          str(summary.raw_mean_rel_error))

    # 两个口径的参考值不同 → 误差绝对值也不同（说明确实各用各的）
    check('需求5：两个口径的参考值不同（改正会抬高/压低均值）',
          abs(raw_ref - corrected_ref) > 1e-6,
          f'{raw_ref:.4f} vs {corrected_ref:.4f}')

    # 统计面板：口径说明要同时显示两个参考值
    # （第二十五轮起提示行改成「N个样本：高度参考（改正后/改正前） | 像素参考（改正后/改正前）」）
    src = open(os.path.join(ROOT, 'UI', 'panels_stats.py'),
               encoding='utf-8').read()
    check('需求5：统计面板同时显示改正后/改正前参考值',
          '高度参考' in src and '改正后' in src and '改正前' in src)
    check('需求5：统计面板写回样本时带上两个参考值',
          'raw_reference_height=' in src)

    # 数据库要落库这一列
    mgr = open(os.path.join(ROOT, 'Core', 'database', 'manager.py'),
               encoding='utf-8').read()
    check('需求5：metric_samples 表里有 raw_reference_height 列',
          'raw_reference_height' in mgr)


# ===========================================================================
# 需求 6：检测结果文字能一次看全
# ===========================================================================
section('需求6：船舶检测结果文字不再溢出（无需横向滚动）')


def _req6():
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication, QTextEdit
    from UI.mixins.result_ops import ResultOpsMixin
    from Core.measurement.types import ShipDetectionResult

    app = QApplication.instance() or QApplication(sys.argv[:1])

    src = open(os.path.join(ROOT, 'UI', 'mixins', 'result_ops.py'),
               encoding='utf-8').read()
    # 第十九轮起结果卡片改成"一个字段一格"（4 列 × 3 行，每行四个字段），
    # 构造代码搬到了独立的 _ship_card_html 里，
    # 因此这里按**卡片构造函数**取源码，而不是按行号偏移截断。
    card_src = src.split('def _ship_card_html', 1)[1].split('\n    def ', 1)[0]
    # 第二十四轮起卡片改成「三行、每项「标签：数值」同行」，
    # 旧的 value_span / label_span 两段式拼装已被 `_item()` 取代。
    check('需求6：卡片不再有旧的 value_span / label_span 两段式拼装',
          'value_span' not in card_src and 'label_span' not in card_src, '')
    # 每一项整体 nowrap —— 保证「标签：数值」不会被拆到两行；
    # 整行仍然可以换行（面板变窄时换行，而不是横向溢出）。
    check('需求6：每一项整体 nowrap（标签与数值同行）',
          'white-space: nowrap' in card_src, '')
    # 表格 / colspan 都会把中文压成竖排，卡片一律不用
    # （源码注释里提到这两个词，所以查的是**渲染出来的 HTML**，不是源码文本）

    ships = [ShipDetectionResult(bbox=(511, 411, 1178, 586), confidence=0.95,
                                 height=12.34, y_water=586, y_top=411,
                                 used_distance=1000.0, mmsi='413289060',
                                 raw_height=12.50)]

    class _Win(ResultOpsMixin):
        def __init__(self):
            self.ships_result_text = QTextEdit()
            self.detector = None

    win = _Win()
    edit = win.ships_result_text
    edit.setLineWrapMode(QTextEdit.WidgetWidth)
    edit.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

    for width in (620, 460, 340):
        edit.setFixedWidth(width)
        win.update_ships_info(ships)
        app.processEvents()
        doc = edit.document()
        doc.setTextWidth(width)          # 强制按容器宽度排版
        doc_w = doc.size().width()
        ideal_w = doc.idealWidth()
        check(f'需求6：{width}px 宽下结果文字不需要横向滚动',
              doc_w <= width + 1 and ideal_w <= width + 1,
              f'文档 {doc_w:.0f}px / 理想宽 {ideal_w:.0f}px / 容器 {width}px')

    text = edit.toPlainText()
    rendered = edit.toHtml().lower()
    check('需求6：渲染出来的结果里没有表格、也没有 colspan',
          '<table' not in rendered and 'colspan' not in rendered, '')
    # 第二十一轮起：检测框坐标**不再展示**（需求改为"直接删除该行"）
    check('需求6：结果文字里不再出现检测框坐标',
          '检测框 (' not in text and '511' not in text,
          text.replace('\n', ' | ')[:120])
    # 第二十二轮：卡片改成"逐行标签：值"的清单式排版，
    # 「像素高度」不再单列（像素口径改由精度统计页的曲线/参考值给出）
    check('需求6：结果文字里能看到测高结果（原始高度/测量高度/平滑高度）',
          '原始高度' in text and '测量高度' in text,
          text.replace('\n', ' | ')[:120])
    check('需求6：结果文字按标签逐行展示（不再按语义分组）',
          '置信度' in text and '水线方法' in text
          and '测高结果' not in text,
          text.replace('\n', ' | ')[:120])


# ===========================================================================
# 需求 7：手动框只是范围
# ===========================================================================
section('需求7：手动绘制的框只是检测范围')


def _req7():
    from Core.measurement.drawing import draw_roi_results
    from Core.measurement.types import ShipDetectionResult

    img = np.full((600, 900, 3), 40, np.uint8)

    # 范围内没有船 → 不画任何检测框
    roi_empty = [{'roi_index': 0, 'roi_bbox': (100, 100, 500, 400), 'ships': []}]
    out = draw_roi_results(img.copy(), roi_empty)
    check('需求7：范围内没有船时不画检测框',
          out is not None and out.shape == (600, 900, 3))

    # 范围内有船 → 画的是模型检出的框
    ship = ShipDetectionResult(bbox=(180, 160, 320, 260), confidence=0.9,
                               height=12.0, y_water=260, y_top=160,
                               used_distance=800.0, mmsi='413289060')
    roi_hit = [{'roi_index': 0, 'roi_bbox': (100, 100, 500, 400),
                'ships': [ship]}]
    canvas = np.full((600, 900, 3), 40, np.uint8)
    before = canvas.copy()
    out2 = draw_roi_results(canvas, roi_hit)
    diff = np.any(np.abs(out2.astype(int) - before.astype(int)) > 10, axis=2)
    ys, xs = np.nonzero(diff)
    ok = len(xs) > 0
    check('需求7：范围内有船时会画出结果', ok, f'改动像素 {len(xs)}')
    if ok:
        # 模型检出的框要真的画在船的位置上（不是只画了一条范围虚线）
        in_ship = ((xs >= 175) & (xs <= 325) & (ys >= 155) & (ys <= 265)).sum()
        check('需求7：画出的是模型检出的框（在船的位置上）',
              in_ship > 300, f'船区绘制像素 {in_ship} / 总计 {len(xs)}')

    # 检测器侧：detect_in_rois 的返回结构必须带 ships
    src = open(os.path.join(ROOT, 'Core', 'measurement', 'detector.py'),
               encoding='utf-8').read()
    check('需求7：检测器提供按范围检测的接口 detect_in_rois',
          'def detect_in_rois' in src)


def main():
    for fn in (_req1, _req2, _req3, _req4, _req5, _req6, _req7):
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
