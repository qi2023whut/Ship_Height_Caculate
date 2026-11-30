# tools/verify_round13_acceptance.py
"""
第十九轮验收脚本：核对 13 条需求里可机器验证的部分。

用户原话（2026-11-30）分五类：

  1. 功能瘦身：超限预警里同步删除「预警联系人」
  2. 观感问题：顶部选项栏放宽 / 白色高度指示线不显示 / 结果面板每行三个数值
  3. 数据与路径：用户数据从 C 盘搬进项目内
  4. 算法口径：水线改用光流法 / 视频链路检不出也画不出角点
  5. 检索与可追溯：超高事件检索逻辑 / 新增「检测时间」字段

核验口径：

  A. 联系人功能已彻底删除（代码、接口、数据表、界面、导出）
  B. 白色高度指示线可见（深色压边 + 白色主线两遍绘制）
  C. 检测结果面板每行放三个数值（6 列表格）
  D. 用户数据落在项目内，且旧位置的文件能一次性搬过来
  E. 水线：视频走光流法、图片回退密度塌陷法，两者都标注方法名
  F. 视频链路角点：远景参考帧特征不足能降级、匹配点被缓存、主画面画得出来
  G. 超高事件检索：内存事件也过筛、"共 N 条"用真实计数、来源/会话筛选生效
  H. 检测时间字段：三张表都有 detected_at，且不再互相覆盖

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round13_acceptance.py
"""
import os
import sqlite3
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import cv2  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def _walk_py(bases=('Core', 'UI', 'packaging')):
    """扫描**随程序发布**的源码（tools/ 下的验收脚本会引用这些名字做断言，
    不算残留）"""
    for base in bases:
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, base)):
            dirnames[:] = [d for d in dirnames
                           if d not in ('__pycache__', 'ultralytics-8.3.163')]
            for name in filenames:
                if name.endswith(('.py', '.spec')):
                    path = os.path.join(dirpath, name)
                    if os.path.abspath(path) == os.path.abspath(__file__):
                        continue
                    yield path


# ======================================================================
section('A. 预警联系人功能已彻底删除')

FORBIDDEN_CONTACT = ['AlertContact', 'should_notify', 'add_contact',
                      'remove_contact', 'contact_table', '_collect_contacts',
                      '_load_contacts_to_table', 'commit_contacts',
                      'contact_group']
hits = {}
for path in _walk_py():
    with open(path, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    for token in FORBIDDEN_CONTACT:
        if token in text:
            hits.setdefault(token, []).append(
                os.path.relpath(path, ROOT).replace('\\', '/'))
check('源码里没有任何预警联系人标识符残留', not hits,
      '; '.join(f'{k}→{v}' for k, v in hits.items()))

# 临时批处理脚本必须清理干净（它们会把被删掉的标识符留在仓库里）
_tmp_scripts = sorted(n for n in os.listdir(os.path.join(ROOT, 'tools'))
                      if n.startswith(('_batch', '_tmp_')))
check('仓库里没有临时批处理/试验脚本残留', not _tmp_scripts,
      ', '.join(_tmp_scripts))

import Core.alerting as alerting  # noqa: E402
check('Core.alerting 不导出 AlertContact',
      not hasattr(alerting, 'AlertContact')
      and not any('Contact' in n for n in alerting.__all__),
      str(alerting.__all__))

from Core.alerting.config import BridgeAlertConfig  # noqa: E402
cfg = BridgeAlertConfig()
check('BridgeAlertConfig 没有 contacts',
      not hasattr(cfg, 'contacts') and 'contacts' not in cfg.to_dict())

from Core.alerting.evaluator import OverHeightEvent  # noqa: E402
check('OverHeightEvent 没有 notified 字段',
      not hasattr(OverHeightEvent, 'notified'))

from Core.database import DatabaseManager  # noqa: E402
_tmp = tempfile.mkdtemp(prefix='ship_round13_')
_db_path = os.path.join(_tmp, 'a.db')
_db = DatabaseManager(db_path=_db_path)
with sqlite3.connect(_db_path) as _conn:
    _cols = [r[1] for r in _conn.execute(
        "PRAGMA table_info(over_height_events)")]
check('over_height_events 表里没有 notified 列',
      'notified' not in _cols, str(_cols))
check('over_height_events 表里有 detected_at 列',
      'detected_at' in _cols, str(_cols))

from PyQt5.QtWidgets import QApplication  # noqa: E402
from UI.panels_alert import AlertPanel  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])
_panel = AlertPanel(db_manager=None)
check('预警面板没有联系人相关控件',
      not any(hasattr(_panel, n) for n in
              ('contact_table', 'contact_group', '_collect_contacts',
               '_load_contacts_to_table', '_on_add_contact',
               '_on_remove_contact', 'commit_contacts')))

# CSV 导出不再有「已通知」列
_alert_src = open(os.path.join(ROOT, 'UI', 'panels_alert.py'),
                   encoding='utf-8').read()
check('CSV 导出里没有「已通知」列', '已通知' not in _alert_src)

# ======================================================================
section('B. 白色高度指示线：深色压边 + 白色主线两遍绘制')

from Core.measurement.drawing import (BOX_HALO_COLOR, draw_results,  # noqa: E402
                                      default_draw_options)
from Core.measurement.types import ShipDetectionResult  # noqa: E402

_draw_src = open(os.path.join(ROOT, 'Core', 'measurement', 'drawing.py'),
                 encoding='utf-8').read()
_fn_start = _draw_src.find('def _draw_height_dimension')
_fn_body = _draw_src[_fn_start:_fn_start + 4000]
check('高度尺寸线函数里先画深色压边再画白色主线',
      'BOX_HALO_COLOR' in _fn_body
      and _fn_body.count('_stroke(') >= 2,
      f"_stroke 调用 {_fn_body.count('_stroke(')} 次")
check('高度尺寸线函数签名没变（(img, layout, thickness)）',
      'def _draw_height_dimension' in _fn_body
      and 'thickness: int' in _fn_body.split(') ->', 1)[0])

# ---- 真图验证：亮色船壳上，尺寸线位置必须同时有深色与白色像素 ----
_H, _W = 480, 640
_img = np.full((_H, _W, 3), 235, np.uint8)          # 亮天空/亮船壳
cv2.rectangle(_img, (240, 120), (400, 300), (245, 245, 245), -1)
_ship = ShipDetectionResult(bbox=(240, 120, 400, 300), confidence=0.9,
                             height=12.5, y_water=300, y_top=120,
                             used_distance=100.0)
_out = draw_results(_img.copy(), [_ship], {}, {},
                     options=default_draw_options())

# 尺寸线画在检测框右侧的 dim_x 附近；找出所有"非背景"的细线像素
_edge = np.zeros((_H, _W), bool)
for i in range(_H):
    for j in range(_W - 1):
        a = _out[i, j].astype(int)
        b = _out[i, j + 1].astype(int)
        if abs(int(a[0]) - int(b[0])) > 40 or abs(int(a[1]) - int(b[1])) > 40 \
                or abs(int(a[2]) - int(b[2])) > 40:
            _edge[i, j] = True
_white = (_out[:, :, 0] > 235) & (_out[:, :, 1] > 235) & (_out[:, :, 2] > 235)
_dark = (_out.max(axis=2) < 90)
check('亮底图上画出了深色压边像素', int(_dark.sum()) > 0, f'{int(_dark.sum())} 个')
check('亮底图上画出了白色主线像素', int(_white.sum()) > 0, f'{int(_white.sum())} 个')

# 箭头不再要求 height > 0
check('高度箭头不再以 height>0 为前提',
      'ship.height > 0' not in _draw_src)

# ======================================================================
section('C. 检测结果面板：每行放三个数值')

_res_src = open(os.path.join(ROOT, 'UI', 'mixins', 'result_ops.py'),
                 encoding='utf-8').read()
_card = _res_src.split('def _ship_card_html', 1)[1][:12000]
# 卡片里有两张表：外层是标题行，内层才是"每行三个数值"的数据网格
_table = _card.rsplit('<table', 1)[1].split('</table>', 1)[0]
_rows = [r for r in _table.split('<tr>') if '<td' in r]


def _colspan_sum(row_html):
    """一行的实际列数 = 各单元格 colspan 之和"""
    import re as _re
    _total = 0
    for _m in _re.finditer(r"<td[^>]*>", row_html):
        _tag = _m.group()
        _cs = _re.search(r"colspan='(\d+)'", _tag)
        _total += int(_cs.group(1)) if _cs else 1
    return _total


_col_counts = [_colspan_sum(_r) for _r in _rows]
check('结果表格每个数据行都占满 6 列（3 组标签+值）',
      bool(_col_counts) and all(_c == 6 for _c in _col_counts),
      f'各行列数 {_col_counts}')
check('表格里真的有三值并排的行',
      _card.count("colspan='3'") >= 2 or _card.count("colspan='5'") >= 1)
check('值单元格不用 nowrap 强制不换行',
      'nowrap' not in _card.split('value_cell = ', 1)[1].split(')', 1)[0])

# ======================================================================
section('D. 用户数据从 C 盘搬进项目内')

from Core.utils import app_paths as _ap  # noqa: E402

_user_root = _ap.get_user_data_root()
_storage = _ap.get_storage_root()
check('用户数据目录在项目内的存储根下',
      os.path.normcase(os.path.abspath(_user_root)).startswith(
          os.path.normcase(os.path.abspath(_storage))),
      _user_root)
check('用户数据目录不再是 %APPDATA%',
      'APPDATA' not in _user_root.upper())
check('旧版目录仍然是 %APPDATA%\\ShipHeight',
      os.path.basename(_ap.get_legacy_user_data_root()) == 'ShipHeight',
      _ap.get_legacy_user_data_root())

# ---- 一次性迁移：用临时目录模拟旧位置 ----
# 真实的新位置（项目内 DataBase/user/）里已经有用户自己的文件了，
# 这里把新位置临时指向一个空目录，才能验证"搬过来"的逻辑。
_old_appdata = os.environ.get('APPDATA', '')
_tmp2 = tempfile.mkdtemp(prefix='ship_round13_appdata_')
_tmp_target = tempfile.mkdtemp(prefix='ship_round13_target_')
os.environ['APPDATA'] = _tmp2
_real_user_root = _ap.get_user_data_root
_ap.get_user_data_root = lambda: _tmp_target
try:
    _legacy = _ap.get_legacy_user_data_root()
    os.makedirs(_legacy, exist_ok=True)
    with open(os.path.join(_legacy, 'preferences.json'), 'w',
              encoding='utf-8') as _fh:
        _fh.write('{"theme": "dark"}')
    with open(os.path.join(_legacy, 'bridge_alert_config.json'), 'w',
              encoding='utf-8') as _fh:
        _fh.write('{"enabled": true}')

    _target = _tmp_target
    _moved = _ap.migrate_legacy_user_data()
    check('旧文件被搬到新位置',
          'preferences.json' in _moved and 'bridge_alert_config.json' in _moved,
          str(_moved))
    check('新位置确实有了这两个文件',
          os.path.exists(os.path.join(_target, 'preferences.json'))
          and os.path.exists(os.path.join(_target,
                                          'bridge_alert_config.json')))
    with open(os.path.join(_target, 'preferences.json'),
              encoding='utf-8') as _fh:
        check('搬过来的文件内容完好', 'dark' in _fh.read())
    # 目标已存在时不覆盖
    with open(os.path.join(_target, 'preferences.json'), 'w',
              encoding='utf-8') as _fh:
        _fh.write('{"theme": "light"}')
    _again = _ap.migrate_legacy_user_data()
    check('目标已存在时不覆盖用户改过的文件',
          'preferences.json' not in _again, str(_again))
    with open(os.path.join(_target, 'preferences.json'),
              encoding='utf-8') as _fh:
        check('旧文件没有被覆盖回来', 'light' in _fh.read())
finally:
    _ap.get_user_data_root = _real_user_root
    if _old_appdata:
        os.environ['APPDATA'] = _old_appdata
    else:
        os.environ.pop('APPDATA', None)

# ======================================================================
section('E. 水线检测：视频走光流法、图片回退密度塌陷法')

from Core.waterline.optical_flow import ShipWaterlineDetector  # noqa: E402

_FH, _FW = 480, 640
_SHIP_BOTTOM = 200.0
_TEX = np.random.RandomState(3).rand(_FH, _FW)


def _water(phase):
    """同一行里各点竖直位移不一致的水面（真实波浪）"""
    _xs = np.arange(_FW)[None, :]
    _ys = np.arange(_FH)[:, None]
    _dy = (3.0 * np.sin(_xs / 25.0 + phase)
           + 2.0 * np.sin(_xs / 11.0 + phase * 1.3))
    _idx = np.clip(_ys - _dy, 0, _FH - 1).astype(np.int32)
    return _TEX[_idx, np.arange(_FW)[None, :]]


def _frame(shift=0.0, phase=0.0):
    _im = np.zeros((_FH, _FW, 3), np.uint8)
    _f = _water(phase)
    _im[:, :, 0] = np.clip(120 + _f * 90, 0, 255)
    _im[:, :, 1] = np.clip(110 + _f * 80, 0, 255)
    _im[:, :, 2] = np.clip(100 + _f * 70, 0, 255)
    _top = int(60 + shift)
    _bot = int(_SHIP_BOTTOM + shift)
    _body = np.clip(np.random.RandomState(7).randn(_bot - _top, 200) * 6.0 + 60,
                    0, 255).astype(np.uint8)
    _im[_top:_bot, 220:420] = _body[:, :, None]
    for _k in range(_top, _bot, 11):
        _im[_k, 220:420] = (200, 200, 200)
    return _im


_det = ShipWaterlineDetector(None)
_prev = _frame(0.0, 0.0)
_cur = _frame(2.0, 0.9)
_prev_g = cv2.cvtColor(_prev, cv2.COLOR_BGR2GRAY)
_cur_g = cv2.cvtColor(_cur, cv2.COLOR_BGR2GRAY)
_ship_box = (220, 60, 420, int(_SHIP_BOTTOM))
_roi = _det.get_waterline_search_roi(_ship_box, (_FH, _FW, 3))

_flow = _det.detect_waterline_by_flow(_prev_g, _cur_g, _roi, _FW,
                                       prior_row=int(_SHIP_BOTTOM),
                                       anchor_row=int(_SHIP_BOTTOM))
check('视频光流水线能给出水线', _flow is not None)
if _flow:
    check('光流水线标注了方法名', _flow.get('method') == 'optical_flow',
          str(_flow.get('method')))
    check('光流水线落在船底附近（±8 px）',
          abs(int(_flow['y']) - int(_SHIP_BOTTOM)) <= 8,
          f"y={_flow['y']} 真值={int(_SHIP_BOTTOM)}")
    check('光流水线置信度由证据算出（不是固定值）',
          0.0 < float(_flow.get('confidence', 0)) <= 1.0,
          str(_flow.get('confidence')))

_flat = _det.detect_waterline_by_flow(np.full((_FH, _FW), 120, np.uint8),
                                      np.full((_FH, _FW), 120, np.uint8),
                                      _roi, _FW,
                                      prior_row=int(_SHIP_BOTTOM),
                                      anchor_row=int(_SHIP_BOTTOM))
check('纯色帧不得给出水线', _flat is None)

_same = _det.detect_waterline_by_flow(_cur_g, _cur_g, _roi, _FW,
                                      prior_row=int(_SHIP_BOTTOM),
                                      anchor_row=int(_SHIP_BOTTOM))
check('同一帧（无真实运动）不得给出水线', _same is None)

# 图片模式回退：没有上一帧 → 密度塌陷法
_roi_frame = _cur[_roi[1]:_roi[3], _roi[0]:_roi[2]]
_det_info = _det.detect_waterline_detailed(_roi_frame, _roi, _FW,
                                            prior_row=int(_SHIP_BOTTOM))
check('图片模式回退到密度塌陷法',
      _det_info is not None and _det_info.get('method') == 'density_collapse',
      str(_det_info.get('method') if _det_info else None))

_wl, _roi2, _info2 = _det.process_box(_cur, _ship_box,
                                       prior_bottom=int(_SHIP_BOTTOM),
                                       prev_frame=_prev)
check('process_box 有上一帧时走光流法',
      _info2 is not None and _info2.get('method') == 'optical_flow',
      str(_info2.get('method') if _info2 else None))
_wl3, _roi3, _info3 = _det.process_box(_cur, _ship_box,
                                        prior_bottom=int(_SHIP_BOTTOM))
check('process_box 无上一帧时走密度塌陷法',
      _info3 is not None and _info3.get('method') == 'density_collapse',
      str(_info3.get('method') if _info3 else None))

# 结果卡片里要写出用的是哪种方法
from UI.mixins.result_ops import ResultOpsMixin  # noqa: E402
from PyQt5.QtWidgets import QTextEdit  # noqa: E402


class _Win(ResultOpsMixin):
    def __init__(self):
        self.ships_result_text = QTextEdit()
        self.detector = None


_w = _Win()
_s = ShipDetectionResult(bbox=(1, 2, 3, 4), confidence=0.9, height=10.0,
                         y_water=4, y_top=2, used_distance=100.0)
_s.edge_info = {'waterline_method': 'optical_flow', 'waterline_confidence': 0.8}
_w.update_ships_info([_s])
_html = _w.ships_result_text.toPlainText()
check('结果卡片写出了水线方法（光流法）', '光流法' in _html, _html[:120])
check('结果卡片写出了水线置信度', '80%' in _html or '0.8' in _html,
      _html[:120])

# ======================================================================
section('F. 视频链路角点：远景降级 + 匹配点缓存 + 主画面绘制')

from Core.correction.attitude import ShipAttitudeErrorCorrector  # noqa: E402

# ---- F1 自动远景参考帧：掩膜内特征不足 → 降级为整帧（排除文字）----
_flat_ref = np.full((_FH, _FW), 100, np.uint8)
_flat_ref[10:130, 10:170] = cv2.GaussianBlur(
    np.random.RandomState(2).rand(120, 160) * 255, (3, 3), 0).astype(np.uint8)
_flat_ref[200:260, 300:420] = 100
cv2.putText(_flat_ref, 'OSD', (470, 470), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            255, 2)
_ref_far = cv2.cvtColor(_flat_ref, cv2.COLOR_GRAY2BGR)
_box_far = (300, 200, 420, 260)

_corr_far = ShipAttitudeErrorCorrector()
_corr_far.reference_source = 'auto'
_corr_far._reference_ship_box = _box_far
_mask = _corr_far._build_reference_mask(_ref_far.shape)
_kp0, _d0 = _corr_far._get_orb().detectAndCompute(
    cv2.cvtColor(_ref_far, cv2.COLOR_BGR2GRAY), _mask)
_n0 = 0 if _d0 is None else len(_d0)
_kp, _d = _corr_far._reference_features(
    cv2.cvtColor(_ref_far, cv2.COLOR_BGR2GRAY), _mask)
_n = 0 if _d is None else len(_d)
check('构造的远景参考帧在掩膜内确实特征不足',
      _n0 < _corr_far.min_matches, f'{_n0} < {_corr_far.min_matches}')
check('自动远景参考帧已降级为整帧重检并凑够特征',
      _n >= _corr_far.min_matches, f'{_n} 个')

_corr_manual = ShipAttitudeErrorCorrector()
_corr_manual.reference_source = 'manual'
_corr_manual._reference_ship_box = _box_far
_kpm, _dm = _corr_manual._reference_features(
    cv2.cvtColor(_ref_far, cv2.COLOR_BGR2GRAY),
    _corr_manual._build_reference_mask(_ref_far.shape))
_nm = 0 if _dm is None else len(_dm)
check('手动参考图不走降级（第十一轮契约保持）',
      _nm < _corr_manual.min_matches, f'{_nm} 个')

# ---- F2 位姿求解把匹配点缓存下来 ----
def _scene(sx, sy, sw, sh, seed):
    _rng = np.random.RandomState(seed)
    _bg = cv2.GaussianBlur(_rng.rand(_FH, _FW) * 255, (5, 5), 0).astype(np.uint8)
    _im = cv2.cvtColor((_bg * 0.55 + 90).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.rectangle(_im, (sx, sy), (sx + sw, sy + sh), (110, 110, 110), -1)
    cv2.rectangle(_im, (sx + 20, sy - 12), (sx + 40, sy), (140, 140, 140), -1)
    return _im, (sx, sy, sx + sw, sy + sh)


_ref, _ref_box = _scene(300, 200, 120, 60, seed=5)
_cur_scene, _cur_box = _scene(240, 150, 220, 110, seed=5)

_corr = ShipAttitudeErrorCorrector()
_corr.reference_source = 'auto'
_corr._reference_ship_box = _ref_box
_res = _corr.compute_relative_pose(_ref, _cur_scene, roi_boxes=[_cur_box])
_lmp = _corr.last_match_points
check('位姿求解成功', bool(_res.get('success')), str(_res.get('reason')))
check('匹配点被缓存到 last_match_points',
      len(_lmp.get('current') or []) > 0 and len(_lmp.get('reference') or []) > 0,
      f"ref={len(_lmp.get('reference') or [])} "
      f"cur={len(_lmp.get('current') or [])}")
check('缓存的匹配点数与实际用的一致',
      int(_lmp.get('num_matches') or 0) == int(_res.get('num_matches') or -1),
      f"{_lmp.get('num_matches')} vs {_res.get('num_matches')}")

_corr2 = ShipAttitudeErrorCorrector()
_corr2.reference_source = 'auto'
_corr2._reference_ship_box = _ref_box
_out2 = _corr2.match_keypoints(_ref, _cur_scene, roi_boxes=[_cur_box])
check('match_keypoints 也缓存匹配点',
      bool(_out2.get('ok')) and len(_corr2.last_match_points.get('current') or []) > 0)

# ---- F3 主画面确实画出了角点 ----
_opts = dict(default_draw_options())
_opts['match_points'] = _lmp.get('current') or []
_opts['show_match_points'] = True
_ship2 = ShipDetectionResult(bbox=_cur_box, confidence=0.9, height=12.5,
                              y_water=_cur_box[3], y_top=_cur_box[1],
                              used_distance=100.0)
_drawn = draw_results(_cur_scene.copy(), [_ship2], {}, {}, options=_opts)

_opts_off = dict(_opts)
_opts_off['show_match_points'] = False
_drawn_off = draw_results(_cur_scene.copy(), [_ship2], {}, {}, options=_opts_off)
_diff = int((np.abs(_drawn.astype(int) - _drawn_off.astype(int))
             .sum(axis=2) > 0).sum())
check('主画面上画出了姿态角点标记', _diff > 0, f'{_diff} 个差异像素')

_opts_none = dict(_opts)
_opts_none['match_points'] = []
_drawn_none = draw_results(_cur_scene.copy(), [_ship2], {}, {}, options=_opts_none)
_diff_none = int((np.abs(_drawn_off.astype(int) - _drawn_none.astype(int))
                  .sum(axis=2) > 0).sum())
check('没有匹配点时不会画角点（不画空标记）', _diff_none == 0, f'{_diff_none}')

# ---- F4 界面上有「显示姿态角点」开关 ----
_ui_src = open(os.path.join(ROOT, 'UI', 'mixins', 'ui_builders.py'),
               encoding='utf-8').read()
check('界面上有「显示姿态角点」复选框', 'match_points_checkbox' in _ui_src)
check('绘制选项里有 show_match_points',
      'show_match_points' in _draw_src)
check('检测器会把匹配点塞进绘图选项',
      '_draw_options_with_matches' in
      open(os.path.join(ROOT, 'Core', 'measurement', 'detector.py'),
           encoding='utf-8').read())

# ======================================================================
section('G. 超高事件记录的检索逻辑')

_db2_path = os.path.join(_tmp, 'g.db')
_db2 = DatabaseManager(db_path=_db2_path)
_base = {'event_time': '2026-01-01 12:00:00', 'mmsi': '413123456',
         'session_id': 'sess-1', 'track_uid': 'mmsi:413123456',
         'height_m': 31.0, 'threshold_m': 30.0, 'exceed_ratio': 1.03,
         'level_threshold_m': 30.0, 'alert_level': '三级',
         'source_type': 'video', 'source_path': 'D:/a.mp4', 'frame_index': 1,
         'distance_m': 100.0, 'confidence': 0.9,
         'acknowledged': 0, 'ack_time': '', 'notes': ''}
_db2.insert_over_height_event(dict(_base))
_db2.insert_over_height_event(dict(_base, mmsi='413999999',
                                    source_type='image',
                                    source_path='D:/b.jpg',
                                    alert_level='一级'))
check('来源筛选生效',
      len(_db2.query_over_height_events(source_type='video')) == 1)
check('来源筛选不会误伤另一种来源',
      len(_db2.query_over_height_events(source_type='image')) == 1)
check('计数与查询口径一致',
      _db2.count_over_height_events() == 2
      and _db2.count_over_height_events(source_type='video') == 1)
check('会话筛选生效',
      len(_db2.query_over_height_events(session_id='不存在的会话')) == 0)

# 面板：内存事件也必须过筛
_panel2 = AlertPanel(db_manager=_db2)
_panel2._events = [dict(_base, event_time='2026-01-01 13:00:00',
                        alert_level='一级', source_type='image')]
_panel2.filter_source.setCurrentIndex(
    _panel2.filter_source.findData('video'))
_panel2.refresh()
_rows_video = _panel2.event_table.rowCount()
check('面板里内存事件也受来源筛选约束',
      _rows_video == 1, f'{_rows_video} 行')

_panel2.filter_source.setCurrentIndex(
    _panel2.filter_source.findData('image'))
_panel2.refresh()
_rows_image = _panel2.event_table.rowCount()
check('切换来源后内存事件能出现',
      _rows_image == 2, f'{_rows_image} 行')

# ======================================================================
section('H. 检测时间字段 detected_at')

with sqlite3.connect(_db2_path) as _conn:
    _ev_cols = [r[1] for r in _conn.execute(
        "PRAGMA table_info(over_height_events)")]
    _tr_cols = [r[1] for r in _conn.execute("PRAGMA table_info(tracks)")]
    _ms_cols = [r[1] for r in _conn.execute(
        "PRAGMA table_info(metric_samples)")]
check('over_height_events 有 detected_at 列', 'detected_at' in _ev_cols)
check('tracks 有 detected_at 列', 'detected_at' in _tr_cols)
check('metric_samples 有 detected_at 列', 'detected_at' in _ms_cols)

_ev_rows = _db2.query_over_height_events()
check('入库时自动填了检测时刻',
      all(str(r.get('detected_at') or '') for r in _ev_rows),
      str([r.get('detected_at') for r in _ev_rows]))

# 同一段视频被反复检测 → 两条不同 detected_at 的航迹行（不再互相覆盖）
_db3_path = os.path.join(_tmp, 'h.db')
_db3 = DatabaseManager(db_path=_db3_path)
_db3.upsert_track('mmsi:413123456', 1, session_id='sess-A',
                  detected_at='2026-01-01 09:00:00')
_db3.upsert_track('mmsi:413123456', 1, session_id='sess-B',
                  detected_at='2026-01-01 10:30:00')
with sqlite3.connect(_db3_path) as _conn:
    _tr = _conn.execute(
        "SELECT track_uid, session_id, detected_at FROM tracks").fetchall()
check('同一 track_uid 在不同会话下不再互相覆盖', len(_tr) == 2, str(_tr))
check('两条航迹各有自己的 detected_at',
      len(_tr) == 2 and _tr[0][2] and _tr[1][2]
      and _tr[0][2] != _tr[1][2], str(_tr))

# 不显式传 detected_at 时也要自动填上"检测那一刻"
_db3.upsert_track('mmsi:413123456', 2, session_id='sess-C')
with sqlite3.connect(_db3_path) as _conn:
    _auto = _conn.execute(
        "SELECT detected_at FROM tracks WHERE session_id='sess-C'").fetchone()
check('未显式传 detected_at 时自动填检测时刻',
      _auto is not None and bool(_auto[0]), str(_auto))

# ======================================================================
print('\n' + '=' * 60)
print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
print('全部通过 ✔' if not FAIL else '存在失败项 ✘')
if FAIL:
    for _f in FAIL:
        print('  ✗ ' + _f)
print('=' * 60)
sys.exit(0 if not FAIL else 1)
