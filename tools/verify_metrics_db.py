# tools/verify_metrics_db.py
"""
测量精度指标样本表（metric_samples）自测脚本

独立运行，不依赖 pytest：

    export PYTHONIOENCODING=utf-8
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_metrics_db.py

所有测试都在临时目录下的临时 db 文件上进行，不会污染用户真实数据库。
"""
import os
import shutil
import sys
import tempfile
import traceback

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)


def _load_database_manager():
    """
    载入 DatabaseManager

    正常走 ``from Core.database.manager import DatabaseManager``；
    若仓库其它模块（例如 Core/measurement）当前有语法错误导致包级导入失败，
    则退回到"只挂载 Core.database.manager 自身"的最小导入路径，
    保证本脚本只依赖数据层本身。
    """
    try:
        from Core.database.manager import DatabaseManager
        return DatabaseManager
    except Exception as exc:  # pragma: no cover - 仅在仓库其它模块损坏时触发
        print(f"[提示] 包级导入失败（{exc}），改用最小导入路径")
        import types
        import importlib

        for name, rel in (('Core', 'Core'),
                          ('Core.utils', os.path.join('Core', 'utils')),
                          ('Core.database', os.path.join('Core', 'database'))):
            if name not in sys.modules:
                mod = types.ModuleType(name)
                mod.__path__ = [os.path.join(_ROOT, rel)]
                sys.modules[name] = mod
        module = importlib.import_module('Core.database.manager')
        return module.DatabaseManager


DatabaseManager = _load_database_manager()

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name, condition, detail=""):
    """记录一项检查结果"""
    global PASS_COUNT, FAIL_COUNT
    if condition:
        PASS_COUNT += 1
        print(f"[PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL_COUNT += 1
        print(f"[FAIL] {name}" + (f"  ({detail})" if detail else ""))


def make_samples(count, session="sess_A", tracks=4):
    """构造测试样本"""
    samples = []
    for i in range(count):
        track_uid = f"{session}:trk_{i % tracks}"
        raw = 30.0 + (i % 10) * 0.5
        corrected = raw + 0.2
        reference = raw + 0.1
        abs_err = abs(corrected - reference)
        rel_err = abs_err / reference if reference else 0.0
        samples.append({
            'session_id': session,
            'source_type': 'video' if i % 2 else 'image',
            'source_path': f"C:/data/img_{i}.jpg",
            'track_uid': track_uid,
            'track_id': i % tracks,
            'timestamp': f"2025-06-11 14:{30 + i // 60:02d}:{i % 60:02d}",
            'frame_index': i,
            'raw_height': raw,
            'corrected_height': corrected,
            'reference_height': reference,
            'distance': 1200.0 + i,
            'confidence': 0.8,
            'abs_error': abs_err,
            'rel_error': rel_err,
            'raw_abs_error': abs(raw - reference),
            'raw_rel_error': abs(raw - reference) / reference,
            'jitter': 0.01 * (i % 5),
            'raw_jitter': 0.02 * (i % 5),
            'e1_edge': 0.05,
            'e2_attitude': 0.10,
            'e_total': 0.16,
            'correction_ratio': 0.0067,
            'meters_per_pixel': 0.05,
            'pixel_height': 600,
            'error_correction': 1,
            'image_path': f"C:/data/img_{i}.jpg",
            'video_path': f"C:/data/vid_{i}.mp4",
            'notes': f"sample {i}",
        })
    return samples


def main():
    global FAIL_COUNT
    tmp_dir = tempfile.mkdtemp(prefix="ship_metrics_verify_")
    db_path = os.path.join(tmp_dir, "verify_metrics.db")
    print(f"临时数据库: {db_path}\n")

    try:
        # ---------------------------------------------------------
        # 1. 建表
        # ---------------------------------------------------------
        db = DatabaseManager(db_path=db_path)
        check("建表：DatabaseManager 直接 new 即可用", db is not None)

        import sqlite3
        with sqlite3.connect(db_path) as conn:
            names = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            idx_names = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'")}
        check("建表：metric_samples 表存在", "metric_samples" in names)
        check("建表：idx_metric_ts 索引存在", "idx_metric_ts" in idx_names)
        check("建表：idx_metric_sess 索引存在", "idx_metric_sess" in idx_names)
        check("建表：idx_metric_track 索引存在", "idx_metric_track" in idx_names)

        # 列名核对
        with sqlite3.connect(db_path) as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(metric_samples)")]
        expected_cols = [
            'id', 'session_id', 'detected_at', 'source_type', 'source_path',
            'track_uid',
            'track_id', 'timestamp', 'frame_index', 'raw_height',
            'corrected_height', 'reference_height', 'raw_reference_height',
            'distance', 'confidence',
            'abs_error', 'rel_error', 'raw_abs_error', 'raw_rel_error',
            'jitter', 'raw_jitter', 'e1_edge', 'e2_attitude',
            'e_total', 'correction_ratio', 'meters_per_pixel', 'pixel_height',
            # 第二十二轮：改正前/改正后的**像素口径**及其误差
            'raw_pixel_height', 'pixel_reference_height',
            'raw_pixel_reference_height', 'pixel_abs_error',
            'pixel_rel_error', 'raw_pixel_abs_error', 'raw_pixel_rel_error',
            'error_correction', 'image_path', 'video_path', 'notes',
        ]
        check("建表：列名与 schema 完全一致", cols == expected_cols,
              f"实际 {len(cols)} 列")

        # ---------------------------------------------------------
        # 2. 边界：空表时 summary 不抛异常且返回 None
        # ---------------------------------------------------------
        empty_sum = db.metric_summary()
        check("边界：空表 metric_summary 不抛异常", isinstance(empty_sum, dict))
        check("边界：空表 sample_count == 0",
              empty_sum.get('sample_count') == 0, str(empty_sum.get('sample_count')))
        check("边界：空表 with_reference_count == 0",
              empty_sum.get('with_reference_count') == 0)
        for key in ('mean_abs_error', 'mean_rel_error', 'rmse_abs_error',
                    'max_abs_error', 'max_rel_error', 'mean_jitter',
                    'mean_raw_jitter', 'mean_raw_height',
                    'mean_corrected_height', 'mean_confidence'):
            check(f"边界：空表 {key} 为 None",
                  empty_sum.get(key, 'MISSING') is None,
                  repr(empty_sum.get(key, 'MISSING')))
        check("边界：空表 query_metric_samples 返回空列表",
              db.query_metric_samples() == [])
        check("边界：空表 metric_group_by_track 返回空列表",
              db.metric_group_by_track() == [])

        # ---------------------------------------------------------
        # 3. 幂等性：重复建表不报错
        # ---------------------------------------------------------
        try:
            db2 = DatabaseManager(db_path=db_path)
            check("幂等：重复 new DatabaseManager 不报错", db2 is not None)
        except Exception as exc:
            check("幂等：重复 new DatabaseManager 不报错", False, str(exc))

        # ---------------------------------------------------------
        # 4. 批量写入 100 条（超过单批 30 行，会分块）
        # ---------------------------------------------------------
        samples = make_samples(100)
        try:
            written = db.insert_metric_samples(samples)
            check("批量写入：insert_metric_samples 返回 100", written == 100,
                  f"实际 {written}")
        except Exception as exc:
            check("批量写入：insert_metric_samples 返回 100", False, str(exc))
            traceback.print_exc()

        with sqlite3.connect(db_path) as conn:
            n = conn.execute("SELECT COUNT(*) FROM metric_samples").fetchone()[0]
        check("批量写入：库里确实 100 行", n == 100, f"实际 {n}")

        # ---------------------------------------------------------
        # 5. 查询
        # ---------------------------------------------------------
        all_rows = db.query_metric_samples()
        check("查询：limit=None 查回全部 100 条", len(all_rows) == 100,
              f"实际 {len(all_rows)}")
        check("查询：返回 dict 列表",
              isinstance(all_rows, list) and isinstance(all_rows[0], dict))
        check("查询：按 timestamp ASC 排序",
              all_rows == sorted(all_rows, key=lambda r: (r['timestamp'], r['id'])))

        limited = db.query_metric_samples(limit=10)
        check("查询：limit=10 只返回 10 条", len(limited) == 10,
              f"实际 {len(limited)}")

        by_sess = db.query_metric_samples(session_id="sess_A")
        check("查询：session_id 过滤", len(by_sess) == 100)
        by_sess_miss = db.query_metric_samples(session_id="nope")
        check("查询：session_id 不匹配返回空", len(by_sess_miss) == 0)

        by_src = db.query_metric_samples(source_type="video")
        check("查询：source_type 过滤", len(by_src) == 50 and
              all(r['source_type'] == 'video' for r in by_src),
              f"实际 {len(by_src)}")

        by_track = db.query_metric_samples(track_uid="sess_A:trk_0")
        check("查询：track_uid 过滤", len(by_track) == 25,
              f"实际 {len(by_track)}")

        since_rows = db.query_metric_samples(since="2025-06-11 14:31:00")
        check("查询：since 时间过滤", 0 < len(since_rows) < 100 and
              all(r['timestamp'] >= "2025-06-11 14:31:00" for r in since_rows),
              f"实际 {len(since_rows)}")

        # ---------------------------------------------------------
        # 6. 汇总
        # ---------------------------------------------------------
        summary = db.metric_summary()
        required_keys = ('sample_count', 'with_reference_count', 'mean_abs_error',
                         'mean_rel_error', 'rmse_abs_error', 'max_abs_error',
                         'max_rel_error', 'mean_jitter', 'mean_raw_jitter',
                         'mean_raw_height', 'mean_corrected_height',
                         'mean_confidence')
        missing = [k for k in required_keys if k not in summary]
        check("汇总：包含全部必需字段", not missing, f"缺少 {missing}")
        check("汇总：sample_count == 100", summary['sample_count'] == 100)
        check("汇总：with_reference_count == 100",
              summary['with_reference_count'] == 100)

        # 手工核算 mean_abs_error
        manual_mean_abs = sum(s['abs_error'] for s in samples) / len(samples)
        check("汇总：mean_abs_error 与手工计算一致",
              abs(summary['mean_abs_error'] - manual_mean_abs) < 1e-9,
              f"sql={summary['mean_abs_error']} 手工={manual_mean_abs}")

        manual_rmse = (sum(s['abs_error'] ** 2 for s in samples)
                       / len(samples)) ** 0.5
        check("汇总：rmse_abs_error 与手工计算一致",
              abs(summary['rmse_abs_error'] - manual_rmse) < 1e-9,
              f"sql={summary['rmse_abs_error']} 手工={manual_rmse}")
        check("汇总：rmse_abs_error >= mean_abs_error",
              summary['rmse_abs_error'] >= summary['mean_abs_error'])
        check("汇总：max_abs_error >= mean_abs_error",
              summary['max_abs_error'] >= summary['mean_abs_error'])
        check("汇总：mean_jitter 非空",
              summary['mean_jitter'] is not None)
        check("汇总：mean_confidence == 0.8",
              abs(summary['mean_confidence'] - 0.8) < 1e-9)

        sess_sum = db.metric_summary(session_id="sess_A")
        check("汇总：session_id 过滤生效", sess_sum['sample_count'] == 100)
        src_sum = db.metric_summary(source_type="image")
        check("汇总：source_type 过滤生效", src_sum['sample_count'] == 50)

        # ---------------------------------------------------------
        # 7. 按航迹分组
        # ---------------------------------------------------------
        groups = db.metric_group_by_track()
        check("分组：返回 4 条航迹", len(groups) == 4, f"实际 {len(groups)}")
        check("分组：字段齐全",
              all(k in groups[0] for k in
                  ('track_uid', 'sample_count', 'mean_corrected_height',
                   'mean_raw_height', 'mean_rel_error', 'mean_jitter',
                   'max_rel_error')),
              str(sorted(groups[0].keys())))
        check("分组：每条航迹 25 个样本",
              all(g['sample_count'] == 25 for g in groups))
        check("分组：session_id 过滤生效",
              len(db.metric_group_by_track(session_id="sess_A")) == 4)
        check("分组：session_id 不匹配返回空",
              db.metric_group_by_track(session_id="nope") == [])

        # ---------------------------------------------------------
        # 8. 未知键被忽略
        # ---------------------------------------------------------
        bad_sample = dict(samples[0])
        bad_sample['unknown_column'] = 'should be ignored'
        bad_sample['__proto__'] = 'x'
        bad_sample['raw_height; DROP TABLE metric_samples; --'] = 1
        try:
            row_id = db.insert_metric_sample(bad_sample)
            check("白名单：未知键被忽略且不报错", row_id > 0, f"id={row_id}")
        except Exception as exc:
            check("白名单：未知键被忽略且不报错", False, str(exc))
            traceback.print_exc()

        with sqlite3.connect(db_path) as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name='metric_samples'").fetchone()
            n2 = conn.execute("SELECT COUNT(*) FROM metric_samples").fetchone()[0]
        check("白名单：表未被破坏（无注入）", tbl is not None)
        check("白名单：单条插入成功（101 行）", n2 == 101, f"实际 {n2}")

        # 缺列的样本：可空列 NULL，NOT NULL 列走默认值
        minimal = {'track_uid': 'min_track'}
        mid = db.insert_metric_sample(minimal)
        row = db.query_metric_samples(track_uid='min_track')
        check("默认值：缺失可空列写 NULL",
              len(row) == 1 and row[0]['raw_height'] is None and
              row[0]['abs_error'] is None,
              str(row[0] if row else None))
        check("默认值：source_type 缺省为 image",
              len(row) == 1 and row[0]['source_type'] == 'image')
        check("默认值：session_id 缺省为空串",
              len(row) == 1 and row[0]['session_id'] == '')
        check("默认值：timestamp 缺省为空串",
              len(row) == 1 and row[0]['timestamp'] == '')
        check("默认值：track_id 缺省为 -1",
              len(row) == 1 and row[0]['track_id'] == -1)
        check("默认值：distance/confidence 缺省为 0.0",
              len(row) == 1 and row[0]['distance'] == 0.0 and
              row[0]['confidence'] == 0.0)
        check("默认值：error_correction 缺省为 0",
              len(row) == 1 and row[0]['error_correction'] == 0)

        # 清理这条 extra 行（session_id 缺省为 ''），避免影响后续统计断言
        db.clear_metrics(session_id='')

        # ---------------------------------------------------------
        # 9. 批量写入失败整批回滚
        # ---------------------------------------------------------
        before_n = len(db.query_metric_samples(limit=None))

        # 第 35 行塞一个 sqlite3 无法绑定的对象 -> 该块 INSERT 失败。
        # 由于分块大小是 30，前 30 行所在的第一块已经写入，
        # 整批回滚后表里不应多出任何一行。
        poison = make_samples(60, session="sess_poison")
        poison[35]['track_id'] = object()  # 不可绑定类型
        raised = False
        try:
            db.insert_metric_samples(poison)
        except Exception as exc:
            raised = True
            print(f"    （预期中的异常: {type(exc).__name__}: {exc}）")
        check("回滚：批量写入出错时抛出异常", raised)
        after_n = len(db.query_metric_samples(limit=None))
        check("回滚：出错后整批未落库（已回滚）", after_n == before_n,
              f"{before_n} -> {after_n}")
        check("回滚：出错批次无残留行",
              len(db.query_metric_samples(session_id="sess_poison")) == 0)

        # 正常批量写入仍然可用
        try:
            db.insert_metric_samples([
                {'track_uid': 'ok_1', 'timestamp': '2025-06-11 15:00:00'},
                {'track_uid': 'ok_2', 'timestamp': '2025-06-11 15:00:01'},
            ])
            check("回滚：出错后正常批量写入仍成功", True)
        except Exception as exc:
            check("回滚：出错后正常批量写入仍成功", False, str(exc))
        after_n2 = len(db.query_metric_samples(limit=None))
        check("回滚：正常批量写入增加 2 行", after_n2 == before_n + 2,
              f"{before_n} -> {after_n2}")

        # ---------------------------------------------------------
        # 10. 清理
        # ---------------------------------------------------------
        deleted = db.clear_metrics(session_id='sess_A')
        check("清理：clear_metrics 按会话删除返回条数", deleted >= 100,
              f"实际 {deleted}")
        left = db.query_metric_samples(session_id='sess_A')
        check("清理：该会话已清空", len(left) == 0, f"实际 {len(left)}")

        total_deleted = db.clear_metrics()
        check("清理：clear_metrics(None) 清空全部", total_deleted >= 0,
              f"实际 {total_deleted}")
        check("清理：全库为空",
              len(db.query_metric_samples()) == 0)

        # ---------------------------------------------------------
        # 11. 清空后再次统计仍不炸
        # ---------------------------------------------------------
        post = db.metric_summary()
        check("边界：清空后 metric_summary 仍正常",
              post.get('sample_count') == 0 and
              post.get('mean_abs_error') is None)

    except Exception:
        traceback.print_exc()
        FAIL_COUNT += 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"\n临时目录已清理: {tmp_dir}")

    print(f"\n通过 {PASS_COUNT} 项，失败 {FAIL_COUNT} 项")
    return 0 if FAIL_COUNT == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
