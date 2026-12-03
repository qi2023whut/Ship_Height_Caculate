# tools/verify_round25_acceptance.py
"""
第二十五轮（4 条需求）验收脚本：逐条核对，不做简化实现。

  1  精度统计里不再有「选中航迹」这个统计范围（功能已整条移除）
  2  精度统计里不再有「全部样本 / 已改正 / 未改正」下拉 —— 直接就是全部样本
  3  蓝色参考值提示改成：
     N个样本：高度参考（改正后 x m / 改正前 y m） | 像素参考（改正后 a px / 改正前 b px）
  4  test_example_data 目录下那个遗留的 ship_measurements.db 已删除，
     程序用的数据库仍在项目内的 DataBase/data/

用法：
    python tools/verify_round25_acceptance.py
"""
import os
import re
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS, FAIL = [], []

#: QApplication 必须有模块级引用，否则 widget 会被回收
#: （"wrapped C/C++ object has been deleted"）。
_APP = None


def app():
    global _APP
    if _APP is None:
        from PyQt5.QtWidgets import QApplication
        _APP = QApplication.instance() or QApplication(sys.argv[:1])
    return _APP


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


# ===========================================================================
# 需求 1 + 2：精度统计的两个下拉
# ===========================================================================
section('需求1/2：精度统计只剩「当前会话 / 全部记录」，且没有改正口径下拉')


def _req12():
    from UI.panels_stats import AccuracyStatsPanel

    qapp = app()
    panel = AccuracyStatsPanel(db_manager=None)
    panel.resize(900, 700)
    panel.show()
    qapp.processEvents()

    items = [(panel.source_combo.itemText(i), panel.source_combo.itemData(i))
             for i in range(panel.source_combo.count())]
    # 第二十六轮：统计范围固定为「当前会话」，「全部记录」这一档已删除。
    check('需求1：统计范围下拉只剩「当前会话」',
          items == [('当前会话', 'session')],
          str(items))
    check('需求1：下拉里没有「选中航迹」',
          panel.source_combo.findData('track') < 0
          and panel.source_combo.findText('选中航迹') < 0)
    check('需求1：下拉里没有「全部记录」',
          panel.source_combo.findData('all') < 0
          and panel.source_combo.findText('全部记录') < 0)
    check('需求1：统计范围下拉已被禁用（范围固定，不可切换）',
          not panel.source_combo.isEnabled())
    check('需求1：面板不再有 set_selected_track 入口',
          not hasattr(panel, 'set_selected_track'))
    check('需求1：面板不再保存选中航迹标识',
          not hasattr(panel, '_selected_track_uid'))
    check('需求1：下拉提示里也不再提「选中航迹」',
          '选中航迹' not in panel.source_combo.toolTip(),
          panel.source_combo.toolTip())

    check('需求2：面板不再有「全部样本/已改正/未改正」下拉',
          not hasattr(panel, 'correction_combo'))
    check('需求2：源码里不再引用 correction_combo',
          'correction_combo' not in _read('UI/panels_stats.py'))

    # 「直接就是全部样本」：统计范围固定为当前会话后，
    # 当前会话内的样本**不被任何口径过滤**（改正/未改正都在里面）
    samples = [{'session_id': 's1', 'corrected_height': 10.0,
                'raw_height': 9.5, 'pixel_height': 100.0,
                'raw_pixel_height': 95.0, 'error_correction': 1},
               {'session_id': 's1', 'corrected_height': 11.0,
                'raw_height': 10.5, 'pixel_height': 110.0,
                'raw_pixel_height': 105.0, 'error_correction': 0},
               {'session_id': 's2', 'corrected_height': 12.0,
                'raw_height': 11.5, 'pixel_height': 120.0,
                'raw_pixel_height': 115.0, 'error_correction': 1}]
    panel._samples = samples
    panel.set_session('s1')
    got = panel._filtered_samples()
    check('需求2：当前会话内的样本不被任何口径过滤',
          len(got) == 2, f'{len(got)}/{len(samples)}')
    # 改正与未改正的样本**都在**里面（不再被下拉挡掉）
    check('需求2：改正与未改正的样本都在统计范围内',
          len(got) == 2
          and sorted(int(s.get('error_correction') or 0) for s in got) == [0, 1])
    # 别的会话的样本不得混入
    panel.set_session('s3')
    check('需求2：别的会话的样本不混入统计',
          len(panel._filtered_samples()) == 0,
          f'{len(panel._filtered_samples())} 条')
    panel.set_session('s1')


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8') as fh:
        return fh.read()


# ===========================================================================
# 需求 3：蓝色参考值提示的新写法
# ===========================================================================
section('需求3：参考值提示改成「N个样本｜高度参考 | 像素参考」')

#: 第二十八轮定稿的写法：
#:   XX个样本｜高度参考：改正后 23.519 m / 改正前 21.408 m，
#:   像素参考：改正后 170.04 px / 改正前 155.02 px
_LABEL_RE = re.compile(
    r'^(?P<n>\d+)个样本｜'
    r'高度参考：改正后 (?P<ch>[\d.]+) m / 改正前 (?P<rh>[\d.]+) m，'
    r'像素参考：改正后 (?P<cp>[\d.]+) px / 改正前 (?P<rp>[\d.]+) px$')


def _req3():
    from Core.database.manager import DatabaseManager
    from UI.panels_stats import AccuracyStatsPanel

    qapp = app()
    tmpdir = tempfile.mkdtemp(prefix='ship_r25_')
    db_path = os.path.join(tmpdir, 'stats.db')
    mgr = DatabaseManager(db_path=db_path)

    # 造 3 个样本：改正后 23.5 / 23.6 / 23.66，改正前 21.4 / 21.4 / 21.43
    corrected = [23.500, 23.600, 23.660]
    raw = [21.400, 21.400, 21.430]
    cpx = [170.00, 170.05, 170.10]
    rpx = [155.00, 155.02, 155.05]
    for i in range(3):
        mgr.insert_metric_sample({
            'session_id': 'sess-r25', 'source_type': 'video',
            'source_path': 'v.mp4', 'track_uid': 'sess-r25:1',
            'track_id': 1, 'raw_height': raw[i], 'corrected_height': corrected[i],
            'reference_height': 0.0, 'abs_error': None, 'rel_error': None,
            'raw_abs_error': None, 'raw_rel_error': None,
            'jitter': 0.01, 'raw_jitter': 0.02, 'distance': 100.0,
            'confidence': 0.9, 'error_correction': 1,
            'pixel_height': cpx[i], 'raw_pixel_height': rpx[i],
            'timestamp': '2026-01-01 00:00:0%d' % i,
        })

    panel = AccuracyStatsPanel(db_manager=mgr)
    panel.resize(900, 700)
    panel.show()
    qapp.processEvents()

    # 没统计过的时候是占位写法
    check('需求3：未统计时提示行是占位写法',
          panel.ref_value_label.text().startswith('--个样本｜')
          and '高度参考' in panel.ref_value_label.text()
          and '像素参考' in panel.ref_value_label.text(),
          panel.ref_value_label.text())

    # 第二十六轮：统计范围固定为「当前会话」——
    # 这里直接指定会话（不再切换下拉），口径取「全部测量取平均」
    panel.set_session('sess-r25')
    panel.refresh()
    panel.ref_mode_combo.setCurrentIndex(panel.ref_mode_combo.findData('all'))
    panel._on_run_statistics()
    qapp.processEvents()

    text = panel.ref_value_label.text()
    m = _LABEL_RE.match(text)
    check('需求3：提示行完全符合用户给的写法', m is not None, text)
    if not m:
        return

    check('需求3：样本数写对了', m.group('n') == '3', m.group('n'))
    exp_ch = sum(corrected) / len(corrected)
    exp_rh = sum(raw) / len(raw)
    exp_cp = sum(cpx) / len(cpx)
    exp_rp = sum(rpx) / len(rpx)
    check('需求3：改正后高度参考值对（3 位小数）',
          m.group('ch') == f'{exp_ch:.3f}', m.group('ch'))
    check('需求3：改正前高度参考值对（3 位小数）',
          m.group('rh') == f'{exp_rh:.3f}', m.group('rh'))
    check('需求3：改正后像素参考值对（2 位小数）',
          m.group('cp') == f'{exp_cp:.2f}', m.group('cp'))
    check('需求3：改正前像素参考值对（2 位小数）',
          m.group('rp') == f'{exp_rp:.2f}', m.group('rp'))

    # 提示行里必须同时出现「改正后」和「改正前」两套口径
    check('需求3：同一行里同时给出改正后/改正前两套口径',
          text.count('改正后') == 2 and text.count('改正前') == 2, text)
    check('需求3：提示行不再用旧写法「改正后参考值:」',
          '改正后参考值:' not in text and '参考像素值' not in text, text)

    # 「前 N 次」口径下，样本数写的是实际参与平均的条数
    panel.ref_mode_combo.setCurrentIndex(panel.ref_mode_combo.findData('first'))
    panel.ref_count_spin.setValue(2)
    panel._on_run_statistics()
    qapp.processEvents()
    text2 = panel.ref_value_label.text()
    m2 = _LABEL_RE.match(text2)
    check('需求3：「前 N 次」口径下提示行仍符合写法', m2 is not None, text2)
    if m2:
        check('需求3：「前 2 次」口径下样本数=2', m2.group('n') == '2',
              m2.group('n'))
        check('需求3：「前 2 次」的改正后参考值只取前两个',
              m2.group('ch') == f'{sum(corrected[:2]) / 2:.3f}',
              m2.group('ch'))


# ===========================================================================
# 需求 4：test_example_data 下不再有遗留数据库
# ===========================================================================
section('需求4：test_example_data 下不再有遗留的 ship_measurements.db')


def _req4():
    sample_dir = os.path.join(ROOT, 'test_example_data')
    stray = os.path.join(sample_dir, 'ship_measurements.db')
    check('需求4：test_example_data 下没有 ship_measurements.db',
          not os.path.exists(stray), stray)

    # 程序真正用的数据库仍在项目内
    from Core.utils.app_paths import get_database_path
    db_path = get_database_path()
    check('需求4：程序用的数据库仍在项目内的 DataBase 目录',
          os.path.exists(db_path)
          and 'DataBase' in db_path.replace('\\', '/'),
          db_path)

    # 样例目录里的其它素材（图片/视频/CSV）必须还在
    keep = [f for f in os.listdir(sample_dir)
            if f.lower().endswith(('.jpg', '.mp4', '.csv'))]
    check('需求4：样例图片/视频/CSV 都还在',
          len(keep) >= 3, f'{len(keep)} 个素材')

    # 源码里没有任何地方指向 test_example_data 下的数据库
    #（只认"目录名 + 斜杠 + 一直到 .db"这种真正指向文件的路径，
    #   注释里提到这个目录名不算）
    path_re = re.compile(r'test_example_data[\\/][^\s\'"]*\.db', re.I)
    hits = []
    for rel in ('UI', 'Core', 'tools', 'tests'):
        base = os.path.join(ROOT, rel)
        for dirpath, _dirs, files in os.walk(base):
            if '__pycache__' in dirpath:
                continue
            for fn in files:
                if not fn.endswith('.py'):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    with open(p, encoding='utf-8') as fh:
                        txt = fh.read()
                except Exception:
                    continue
                for hit in path_re.findall(txt):
                    hits.append(f'{os.path.relpath(p, ROOT)} → {hit}')
    check('需求4：没有任何源码指向 test_example_data 下的 .db',
          not hits, str(hits))


def main():
    for fn in (_req12, _req3, _req4):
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
