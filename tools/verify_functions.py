#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/verify_functions.py —— 功能正确性独立验证

与 ``tools/acceptance_test.py``（验收清单）不同，本脚本**独立复算**各模块的
物理/数学定义，不依赖既有测试的期望值：每一项都用闭式解或手算值做交叉验证，
用来回答"距离计算是否正确？AIS 是否正确？改正是否正确？"这类问题。

运行：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_functions.py
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import sqlite3
import datetime
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS, FAIL = 0, 0
FAILURES = []


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ''))
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  [FAIL] {name}  {detail}")


def close(a, b, rel=1e-6, abs_=1e-9):
    return abs(float(a) - float(b)) <= max(abs_, rel * max(abs(float(a)), abs(float(b))))


def section(title):
    print(f"\n=== {title} ===")


# =====================================================================
def verify_geometry():
    section("1. 测高几何（针孔模型 / 射线模型）")

    from Core.measurement.geometry import PinholeHeightModel

    # 1.1 平行投影 H = h·d/f
    params = {'f_y': 2000.0, 'c_y': 1080.0, 'tilt_deg': 0.0, 'used_distance': 500.0}
    m = PinholeHeightModel(params)
    h_px = 40.0
    expect = h_px * 500.0 / 2000.0
    check("平行投影 H=h·d/f", close(m.metric_height(h_px), expect), f"{m.metric_height(h_px)} vs {expect}")

    # 1.2 射线模型在无俯仰、且上下边缘对称时与平行投影一致（小视场）
    m2 = PinholeHeightModel({'f_y': 20000.0, 'c_y': 1080.0, 'tilt_deg': 0.0, 'used_distance': 500.0})
    y_top, y_water = 1040.0, 1080.0
    ray = m2.height_between(y_top, y_water).metric_height
    par = m2.metric_height(y_water - y_top)
    check("射线模型 ≈ 平行投影（小视场）", close(ray, par, rel=1e-3), f"{ray:.6f} vs {par:.6f}")

    # 1.3 射线模型与手算 tan 公式一致（带俯仰）
    tilt = math.radians(5.0)
    m3 = PinholeHeightModel({'f_y': 1500.0, 'c_y': 1000.0, 'tilt_deg': 5.0, 'used_distance': 800.0})
    yt, yw = 900.0, 1100.0
    manual = abs(800.0 * math.tan(tilt + math.atan((yt - 1000.0) / 1500.0))
                 - 800.0 * math.tan(tilt + math.atan((yw - 1000.0) / 1500.0)))
    got = m3.height_between(yt, yw).metric_height
    check("射线模型 = 手算 tan 公式", close(got, manual), f"{got:.6f} vs {manual:.6f}")

    # 1.4 距离线性性：距离翻倍，高度翻倍
    a = PinholeHeightModel({'f_y': 1000.0, 'c_y': 500.0, 'used_distance': 100.0})
    b = PinholeHeightModel({'f_y': 1000.0, 'c_y': 500.0, 'used_distance': 200.0})
    check("距离线性性", close(b.height_between(300, 400).metric_height,
                              2 * a.height_between(300, 400).metric_height))

    # 1.5 参数无效时不得给出高度
    bad = PinholeHeightModel({'f_y': 0, 'c_y': 100, 'used_distance': 100})
    check("参数无效 → 高度为 0 且 is_valid=False",
          (not bad.is_valid) and bad.height_between(10, 20).metric_height == 0.0)

    # 1.6 终式 H=(h+e1+e2)·d/f
    f = PinholeHeightModel.final_height(40.0, e1=1.0, e2=-2.0,
                                        distance=500.0, focal_px=1000.0)
    check("终式 H=(h+e1+e2)·d/f", close(f, 39.0 * 0.5), f"{f}")


# =====================================================================
def verify_ais():
    section("2. AIS 距离计算")

    from Core.distance.integrated_distance_calculator import haversine, dms_to_dd

    # 2.1 haversine 与闭式解比对
    #     赤道上 1° 经度对应弧长 R·Δλ；30°N 处还要乘 cosφ
    d_eq = haversine(0.0, 0.0, 0.0, 1.0)
    expect_eq = math.radians(1.0) * 6371000.0
    check("haversine 赤道 1° 经度 = R·Δλ",
          abs(d_eq - expect_eq) / expect_eq < 1e-6, f"{d_eq:.1f} vs {expect_eq:.1f}")
    d = haversine(30.0, 122.0, 30.0, 123.0)
    expect = math.radians(1.0) * 6371000.0 * math.cos(math.radians(30.0))
    check("haversine 30°N 1° 经度 = R·Δλ·cosφ",
          abs(d - expect) / expect < 1e-3, f"{d:.1f} m vs {expect:.1f} m")

    # 2.2 对称性 & 零距离
    check("haversine 对称", close(haversine(30, 122, 31, 123), haversine(31, 123, 30, 122)))
    check("haversine 同点为 0", abs(haversine(30, 122, 30, 122)) < 1e-6)

    # 2.3 度分秒转换
    dd = dms_to_dd(30, 13, 2.0)
    check("dms_to_dd", close(dd, 30 + 13 / 60 + 2.0 / 3600, rel=1e-9), f"{dd}")

    # 2.4 构造一条 AIS 轨迹，验证插值/外推/异常值剔除
    from Core.distance.integrated_distance_calculator import AISDataReader
    tmpdir = tempfile.mkdtemp()
    csv_path = os.path.join(tmpdir, 'ais.csv')
    base_t = 1700000000  # 秒
    rows = []
    # 一号船：沿正东匀速航行；插入一条 1000 m/s 的异常点
    for i in range(10):
        ts = base_t + i * 60
        lon = 122.0 + i * 0.001          # 均匀
        rows.append((ts * 1000, 413000001, 30.0, lon, 12.0, 3.0))
    rows.insert(5, ((base_t + 5 * 60) * 1000, 413000001, 30.0, 130.0, 12.0, 3.0))  # 异常点
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("timestamp,mmsi,latitude,longitude,cog,speed\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")

    reader = AISDataReader(csv_path)
    traj = reader.get_ship_trajectory('413000001')
    check("AIS 异常点被剔除（10 个有效点）", len(traj) == 10, f"实际 {len(traj)}")

    # 2.5 插值：t = base+300s（两点之间）→ 距离应介于两点之间
    dist, msg = reader.get_interpolated_distance_at_time('413000001', (base_t + 300) * 1000)
    d0, _ = reader.get_interpolated_distance_at_time('413000001', (base_t + 240) * 1000)
    d1, _ = reader.get_interpolated_distance_at_time('413000001', (base_t + 360) * 1000)
    lo, hi = min(d0, d1), max(d0, d1)
    check("AIS 线性插值：结果落在两点之间",
          (lo - 1e-6) <= dist <= (hi + 1e-6), f"{lo:.2f} ≤ {dist:.2f} ≤ {hi:.2f}")

    # 2.6 外推：超出末点 120 s 内
    dist_x, msg_x = reader.get_interpolated_distance_at_time('413000001', (base_t + 540 + 120) * 1000)
    check("AIS 外推（末点后 120 s 内可用）", dist_x is not None and dist_x > 0, f"{dist_x}, {msg_x}")

    # 2.7 超出窗口 → 返回 None
    dist_n, msg_n = reader.get_interpolated_distance_at_time('413000001', (base_t + 5000) * 1000)
    check("AIS 超出窗口返回 None", dist_n is None, f"{msg_n}")

    # 2.8 不存在的 MMSI
    dist_u, msg_u = reader.get_interpolated_distance_at_time('999999999', (base_t + 60) * 1000)
    check("AIS 未知 MMSI 返回 None", dist_u is None, f"{msg_u}")


# =====================================================================
def verify_tracker():
    section("3. 目标跟踪（卡尔曼 + 关联 + 高度平滑）")

    from Core.tracking.tracker import ShipTracker

    class Det:
        def __init__(self, x1, y1, x2, y2, conf=0.9):
            self.bbox = (x1, y1, x2, y2)
            self.confidence = conf

    # 3.1 匀速直线：编号必须稳定为 1，且速度估计正确
    tr = ShipTracker(min_hits=1)
    ids = set()
    for i in range(30):
        x = 100 + 15 * i
        dets = [Det(x, 200, x + 60, 260)]
        tracks = tr.update(dets, frame_index=i)
        ids.update(t.track_id for t in tracks)
    check("匀速目标：航迹编号稳定（唯一 1 个）", len(ids) == 1, f"ids={ids}")

    # 3.2 速度估计 ≈ 15 px/帧
    st = tr.active_tracks[0]
    vel_x = None
    for cand in (getattr(tr, '_kalman', {}) or {}):
        kf = tr._kalman[cand]
        vel_x = float(kf.state[4, 0])
        break
    check("卡尔曼速度估计接近真值 15 px/帧",
          vel_x is not None and abs(vel_x - 15) < 3, f"vx={vel_x}")

    # 3.3 恒定高度 100 m：平滑高度应收敛到 100（不能被重复 EMA 压低）
    tr2 = ShipTracker(min_hits=1)
    for i in range(25):
        x = 100 + 10 * i
        tr2.update([Det(x, 200, x + 60, 260)], frame_index=i)
        tr2.apply_heights({1: 100.0}, {1: 100.0})
    st2 = tr2.active_tracks[0]
    check("恒定高度 EMA 收敛到真值（无重复平滑）",
          close(st2.smoothed_height, 100.0, rel=1e-6), f"{st2.smoothed_height}")

    # 3.4 两个目标不得合并
    tr3 = ShipTracker(min_hits=1)
    for i in range(10):
        tr3.update([Det(100 + 10 * i, 100, 160 + 10 * i, 160),
                    Det(500 + 5 * i, 300, 560 + 5 * i, 360)], frame_index=i)
    check("双目标保持 2 条航迹", len(tr3.active_tracks) == 2, f"{len(tr3.active_tracks)}")

    # 3.5 reset 后编号不回收（避免数据库主键冲突）
    tr3.reset()
    tr3.update([Det(10, 10, 60, 60)], frame_index=0)
    check("reset 后航迹号不复用", tr3.active_tracks[0].track_id not in (1, 2),
          f"id={tr3.active_tracks[0].track_id}")

    # 3.6 退化输入（零面积框）不得产生航迹
    tr4 = ShipTracker(min_hits=1)
    tr4.update([Det(10, 10, 10, 10)], frame_index=0)
    check("零面积检测不产生航迹", len(tr4.active_tracks) == 0, f"{len(tr4.active_tracks)}")

    # 3.7 卡尔曼协方差必须保持对称正定（Joseph 更新）
    from Core.tracking.kalman import BBoxKalmanFilter
    kf = BBoxKalmanFilter((10, 10, 60, 60))
    for i in range(10):
        kf.predict()
        kf.update((10 + 5 * i, 12, 60 + 5 * i, 62))
    P = kf.get_state() if hasattr(kf, 'get_state') else None
    sym = abs(kf._P - kf._P.T).max()
    eigmin = float(min(__import__('numpy').linalg.eigvalsh(kf._P)))
    check("卡尔曼 P 对称", sym < 1e-9, f"|P-P^T|max={sym:.2e}")
    check("卡尔曼 P 正定", eigmin > 0, f"λmin={eigmin:.3e}")


# =====================================================================
def verify_corrections():
    section("4. 误差改正（只保留：边缘 + 姿态）")

    from Core.correction.height_corrector import HeightErrorCorrector
    from Core.measurement.geometry import PinholeHeightModel

    params = {
        'f_y': 1000.0, 'c_y': 500.0, 'tilt_deg': 0.0,
        'used_distance': 1000.0, 'params_identified': True,
    }
    bbox = (100, 200, 160, 300)

    # 4.1 默认只开启两项改正
    #     （相机倾角与镜头畸变已整体移除，代码里不再有这两个开关）
    corr = HeightErrorCorrector()
    check("默认仅开启 边缘+姿态 两项改正",
          corr.enable_edge and corr.enable_ship_attitude
          and not hasattr(corr, 'enable_camera_tilt')
          and not hasattr(corr, 'enable_lens_distortion'),
          f"edge={corr.enable_edge} att={corr.enable_ship_attitude} "
          f"has_tilt={hasattr(corr, 'enable_camera_tilt')} "
          f"has_dist={hasattr(corr, 'enable_lens_distortion')}")

    # 4.2 无姿态信息时高度不被改动（不再有拍脑袋的常数）
    res = corr.correct_height(100.0, dict(params), bbox)
    check("无姿态信息 → 高度不变（改正不臆造）",
          close(res['height'], 100.0, rel=1e-9), f"{res['height']}")

    # 4.3 边缘改正：e1 = 精化量 · d/f
    #     符号约定：edge_error_px 是"要加到像素高度上的修正量"
    #     （精化后像素高度 − 检测框像素高度）
    p = dict(params)
    p['edge_error_px'] = 10.0            # 精化后比检测框高 10 px
    p['edge_correction_applied'] = False
    res2 = corr.correct_height(100.0, p, bbox)
    expect = 100.0 + (10.0 * 1000.0 / 1000.0)
    check("边缘改正 e1 = 精化量·d/f（加法约定）", close(res2['height'], expect),
          f"{res2['height']} vs {expect}")

    # 4.3b 分割模块的 Δh_edge 与改正器的 e1_px 互为相反数
    from Core.correction.height_corrector import HeightErrorCorrector

    class _FakeSeg:
        delta_h_edge = 4.0        # 分割约定：框高 − 精化高 = +4
        delta_h_up = 1.0
        delta_h_down = 3.0
        method = 'test'
        pixel_height = 96
        y_top = 100
        y_bottom = 196
        top_confidence = 0.9
        bottom_confidence = 0.9

    p_seg = dict(params)
    p_seg['segmentation_result'] = _FakeSeg()
    p_seg['edge_correction_applied'] = False
    res_seg = corr.correct_height(100.0, p_seg, bbox)
    expect_seg = 100.0 + (-4.0 * 1000.0 / 1000.0)
    check("分割 Δh_edge → 改正量符号相反（避免双重改正）",
          close(res_seg['height'], expect_seg),
          f"{res_seg['height']} vs {expect_seg}")

    # 4.4 边缘量已计入高度时不得重复累加
    p2 = dict(params)
    p2['edge_error_px'] = 10.0
    p2['edge_correction_applied'] = True
    res3 = corr.correct_height(100.0, p2, bbox)
    check("已应用的边缘量不重复累加", close(res3['height'], 100.0, rel=1e-9),
          f"{res3['height']}")

    # 4.5 端到端等价：框测高 + 边缘改正 == 精化边缘直接测高（平行投影近似下）
    d, f = 1000.0, 1000.0
    bbox_h_px = 100.0
    refined_h_px = 90.0                 # 精化后少了 10 px
    raw_bbox = bbox_h_px * d / f
    raw_refined = refined_h_px * d / f
    corr2 = HeightErrorCorrector()
    p3 = dict(params)
    p3['edge_error_px'] = refined_h_px - bbox_h_px   # -10
    p3['edge_correction_applied'] = False
    out = corr2.correct_height(raw_bbox, p3, bbox)
    check("框测高+边缘改正 == 精化边缘测高",
          close(out['height'], raw_refined, rel=1e-9),
          f"{out['height']} vs {raw_refined}")

    # 4.6 姿态改正：绕 X 轴旋转 θ → 高度 /cosθ
    import numpy as np
    from Core.correction.attitude import ShipAttitudeErrorCorrector
    att = ShipAttitudeErrorCorrector()

    def rot_x(deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)

    h = 100.0
    for ang in (0.0, 20.0, 45.0):
        corr_h, cos_t, th = att.apply_attitude_correction(h, rot_x(ang))
        expect = h / math.cos(math.radians(ang))
        check(f"姿态改正 H/cosθ（θ={ang}°）", close(corr_h, expect, rel=1e-9),
              f"{corr_h:.6f} vs {expect:.6f}")

    # 4.7 无旋转矩阵 → 不改正
    corr_none, cos_none, _ = att.apply_attitude_correction(h, None)
    check("无姿态信息 → 不改正", close(corr_none, h, rel=1e-12) and cos_none == 1.0,
          f"{corr_none}, cosθ={cos_none}")

    # 4.8 无参考帧时 correct_ship_attitude 不应改动高度
    out3 = att.correct_ship_attitude(h, (100, 200, 160, 300), dict(params))
    check("无参考帧 → correct_ship_attitude 不改正",
          close(out3[0], h, rel=1e-12) and out3[1].get('applied') is False,
          f"{out3[0]}, applied={out3[1].get('applied')}")

    # -----------------------------------------------------------------
    # 4.9 新基线约定：改正前 = 检测框测高，改正后 = 精化 + 姿态
    #
    # 以前"改正前"直接取的是精化后的高度，于是两列永远相等 ——
    # 看上去像改正没起作用，实际是基线取错了。
    # -----------------------------------------------------------------
    corr3 = HeightErrorCorrector()
    corr3.enable_ship_attitude = False      # 排除姿态项，单独看边缘项
    p4 = dict(params)
    p4['edge_correction_applied'] = True
    p4['edge_error_px'] = -10.0             # 精化后比检测框矮 10 px
    p4['height_before_edge_m'] = 100.0      # 检测框直接测得
    p4['height_after_edge_m'] = 90.0        # 精化后边缘测得
    res4 = corr3.correct_height(100.0, p4, bbox)
    ea4 = res4['error_analysis']
    check("新基线：改正后 = 精化后高度", close(res4['height'], 90.0),
          f"{res4['height']}")
    check("新基线：e1 = 精化后 − 检测框", close(ea4['e1_edge'], -10.0),
          f"{ea4['e1_edge']}")
    check("新基线：改正前/改正后不再恒等",
          not close(res4['height'], ea4['raw_height'], rel=1e-12),
          f"raw={ea4['raw_height']} corrected={res4['height']}")
    check("新基线：改正量 = 改正后 − 改正前",
          close(ea4['correction_amount'], -10.0), f"{ea4['correction_amount']}")

    # 4.10 老调用方（不提供两个基线）行为不变：e1 = e1_px · d/f
    corr4 = HeightErrorCorrector()
    corr4.enable_ship_attitude = False
    p5 = dict(params)
    p5['edge_correction_applied'] = False
    p5['edge_error_px'] = 10.0
    res5 = corr4.correct_height(100.0, p5, bbox)
    check("旧调用方（无基线量）→ e1 = e1_px·d/f 不变",
          close(res5['height'], 110.0), f"{res5['height']}")

    # 4.11 姿态改正必须等到**远景**参考帧才生效
    att2 = ShipAttitudeErrorCorrector(require_far_reference=True,
                                       far_reference_threshold=3000.0)
    noise = (np.random.RandomState(7).rand(240, 320, 3) * 255).astype(np.uint8)
    att2.add_candidate_frame(noise, 800.0)          # 只有近景
    st = att2.reference_status()
    check("只有近景候选 → 不建立参考帧，改正延后",
          att2.reference_frame is None and st['status'] == 'waiting_far',
          f"status={st['status']}")
    att2.add_candidate_frame(noise, 5000.0)         # 远景出现
    st2 = att2.reference_status()
    check("出现远景候选 → 参考帧就绪（姿态改正开始）",
          att2.reference_frame is not None and st2['status'] == 'ready'
          and bool(st2['far_available']),
          f"status={st2['status']}")
    check("远景参考距离按计算距离选取",
          st2['reference_distance'] is not None
          and close(st2['reference_distance'], 5000.0),
          f"{st2['reference_distance']}")


# =====================================================================
def verify_database():
    section("5. 数据库")

    from Core.database import DatabaseManager, TrackStore

    tmp = tempfile.mkdtemp()
    db_path = os.path.join(tmp, 'nested', 'dir', 'ships.db')     # 目录尚不存在
    db = DatabaseManager(db_path=db_path)
    check("按实例路径自动建目录", os.path.exists(db_path))

    rid = db.insert_measurement(raw_height=10.0, corrected_height=11.5, confidence=0.9,
                                laser_distance=1000.0, focal_length_mm=25.0, fov_deg=1.0,
                                pan_deg=0.0, tilt_deg=0.0, image_path='a.jpg',
                                video_path=None, notes='测试', source_type='image',
                                mmsi='413000001')
    check("插入测量记录", rid is not None and rid > 0, f"id={rid}")
    rows = db.search_measurements()
    check("查询测量记录", len(rows) == 1 and close(rows[0]['corrected_height'], 11.5))
    check("测量记录含 mmsi 字段", rows[0].get('mmsi') == '413000001', f"{rows[0].get('mmsi')}")

    # 5.2 老库升级
    old = os.path.join(tmp, 'old.db')
    conn = sqlite3.connect(old)
    conn.execute("CREATE TABLE measurements (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                 "timestamp TEXT NOT NULL, raw_height REAL, corrected_height REAL)")
    conn.commit()
    conn.close()
    db2 = DatabaseManager(db_path=old)
    rid2 = db2.insert_measurement(1.0, 2.0, 0.5, 100.0, 25.0, 1.0, 0.0, 0.0,
                                  'x.jpg', None, None, 'image', '0')
    check("老库自动迁移后可写入", rid2 is not None, f"id={rid2}")

    # 5.3 纯时间戳 → 当天日期
    ts = db2._timestamp_to_ms('10:33:21')
    today = datetime.datetime.now().date()
    expect_ms = int(datetime.datetime.combine(today, datetime.time(10, 33, 21)).timestamp() * 1000)
    check("纯时间戳按当天解析", ts == expect_ms, f"{ts} vs {expect_ms}")

    # 5.4 会话删除：含 '_' 的会话号不能误删别的会话
    store = TrackStore(db=db, session_id='20250101_120000_abc')
    other = TrackStore(db=db, session_id='20250101_120000_abd')
    check("会话号可区分", store.session_id != other.session_id)
    db.insert_track_observation(track_uid='20250101_120000_abc:1', frame_index=0,
                                timestamp='2025-01-01 12:00:00', bbox=(1, 2, 3, 4),
                                confidence=0.9, height=10.0, raw_height=9.0,
                                distance=100.0, is_predicted=False)
    db.insert_track_observation(track_uid='20250101_120000_abd:1', frame_index=0,
                                timestamp='2025-01-01 12:00:00', bbox=(1, 2, 3, 4),
                                confidence=0.9, height=10.0, raw_height=9.0,
                                distance=100.0, is_predicted=False)
    deleted = db.delete_tracks_by_session('20250101_120000_abc')
    remaining = db.get_track_observations('20250101_120000_abd:1')
    check("按会话删除不误伤其它会话", len(remaining) == 1, f"deleted={deleted} 剩余={len(remaining)}")

    # 5.5 索引
    conn = sqlite3.connect(db_path)
    idx = {r[1] for r in conn.execute("PRAGMA index_list(measurements)")}
    conn.close()
    check("measurements.timestamp 有索引", 'idx_measurements_ts' in idx, f"{idx}")


# =====================================================================
def verify_enhancement_sr():
    section("6. 图像增强 / 超分辨率")

    import numpy as np
    from Core.enhancement.image_enhancement import ImageEnhancer

    img = (np.random.rand(120, 160, 3) * 255).astype('uint8')
    enh = ImageEnhancer()
    try:
        out = enh.enhance(img)
        arr = np.asarray(out.enhanced_img) if hasattr(out, 'enhanced_img') else np.asarray(out)
        ok = arr.shape == img.shape
    except Exception as exc:
        ok, arr = False, exc
    check("图像增强输出尺寸不变", bool(ok), str(arr)[:60])

    from Core.superresolution.super_resolution import SuperResolutionEnhancer
    try:
        sr = SuperResolutionEnhancer(method='bicubic')
        small = (np.random.rand(60, 80, 3) * 255).astype('uint8')
        res = sr.enhance(small, scale=2.0)
        arr = np.asarray(res.sr_image) if hasattr(res, 'sr_image') else np.asarray(res)
        check("超分重建输出尺寸为输入 2 倍",
              arr.shape[0] == 120 and arr.shape[1] == 160, str(arr.shape))
        check("超分重建像素范围合法", arr.min() >= 0 and arr.max() <= 255,
              f"[{arr.min()}, {arr.max()}]")
    except Exception as exc:
        check("超分重建输出尺寸为输入 2 倍", False, str(exc)[:160])


# =====================================================================
def verify_segmentation_and_ocr():
    section("7. 分割 / OCR 参数解析")

    import numpy as np

    try:
        from Core.segmentation import ShipSegmenter
        seg = ShipSegmenter()
        img = (np.random.rand(200, 200, 3) * 255).astype('uint8')
        res = seg.segment(img, (50, 60, 150, 160))
        check("分割不抛异常且返回结果", res is not None and hasattr(res, 'is_valid'))
        if res is not None and res.is_valid:
            check("分割上下边缘在检测框 ±10% 余量内",
                  60 - 10 <= res.y_top < 160 and 60 < res.y_bottom <= 160 + 10,
                  f"y_top={res.y_top} y_bottom={res.y_bottom}")
            check("边缘修正量符号自洽（h_true = h_bbox - Δ）",
                  close(res.delta_h_up + res.delta_h_down,
                        (res.y_top - 60) + (160 - res.y_bottom), rel=1e-6),
                  f"{res.delta_h_up}+{res.delta_h_down}")
    except Exception as exc:
        check("分割不抛异常且返回结果", False, str(exc)[:120])

    try:
        from Core.ocr.parser import OSDParamParser
        parser = OSDParamParser()
        txt = "焦距 25mm 水平视场 1.2 度 距离 1500 米"
        params = parser.parse(txt, img_shape=(1080, 1920))
        check("OCR 文本 → 参数字典", isinstance(params, dict) and len(params) > 0,
              str(params)[:120])
    except Exception as exc:
        check("OCR 文本 → 参数字典", False, str(exc)[:120])


# =====================================================================
def verify_ais_distance_integration():
    section("8. 距离来源集成（激光 / AIS）")

    from Core.database import DatabaseManager
    from Core.distance.integrated_distance_calculator import AISDataReader

    tmp = tempfile.mkdtemp()
    csv_path = os.path.join(tmp, 'ais.csv')
    base_t = 1700000000
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write("timestamp,mmsi,latitude,longitude,cog,speed\n")
        for i in range(10):
            f.write(f"{base_t + i*60},413000001,30.0,{122.0 + i*0.001},12.0,3.0\n")

    db = DatabaseManager(db_path=os.path.join(tmp, 'db.sqlite'))
    reader = AISDataReader(csv_path)
    db.set_ais_reader(reader)
    from Core.database.manager import DistanceSource
    db.set_distance_source(DistanceSource.AIS)

    # 8.1 AIS 距离应随相机位置产生合理的距离量级
    stamp = datetime.datetime.fromtimestamp(base_t + 300).strftime('%Y-%m-%d %H:%M:%S')
    d = db.get_distance({'mmsi': '413000001', 'timestamp': stamp})
    check("AIS 距离可解算且为正", d > 0, f"{d:.1f} m")

    # 8.2 无 MMSI → 0（不报错）
    d0 = db.get_distance({'mmsi': '0', 'timestamp': stamp, 'source_type': 'ais'})
    check("无 MMSI → 距离 0", d0 == 0.0, f"{d0}")


# =====================================================================
def verify_fixes_regression():
    """本轮工程审查发现并修复的缺陷的回归验证（防止以后改回去）"""
    section("9. 缺陷修复回归（OCR/分割/SFT/增强/超分）")

    import numpy as np
    import cv2

    # ---------- 9.1 OCR：视场角不能被"俯仰角/温度/距离"顶替 ----------
    from Core.ocr.parser import OSDParamParser
    parser = OSDParamParser()
    check("OCR 不把俯仰角当视场角",
          parser.extract_fov_deg("俯仰角:1.0 水平角度:12.5") is None,
          str(parser.extract_fov_deg("俯仰角:1.0 水平角度:12.5")))
    check("OCR 不把温度当视场角",
          parser.extract_fov_deg("距离:1200m 温度:25.5") is None,
          str(parser.extract_fov_deg("距离:1200m 温度:25.5")))
    check("OCR 不把距离当视场角",
          parser.extract_fov_deg("焦距12mm 温度25.5 距离850m") is None,
          str(parser.extract_fov_deg("焦距12mm 温度25.5 距离850m")))
    check("OCR 能识别明确的视场角",
          close(parser.extract_fov_deg("视场角度：13.72°") or 0, 13.72),
          str(parser.extract_fov_deg("视场角度：13.72°")))

    # ---------- 9.2 OCR：焦距兜底不能截断小数 ----------
    check("OCR 焦距兜底保留小数(307.840mm)",
          close(parser.extract_focal_length("307.840mm") or 0, 307.84),
          str(parser.extract_focal_length("307.840mm")))

    # ---------- 9.3 OCR：变倍兜底不能把云台角当变倍 ----------
    zr, zc, zm = parser.extract_zoom_info("云台:-0.640/1.0")
    check("OCR 变倍兜底排除云台角", zr is None, f"{zr}/{zc}/{zm}")

    # ---------- 9.4 分割：窄舱室顶边不能丢 ----------
    from Core.segmentation.contour import refine_edges_from_mask

    def _ship(y_top, y_bot, cabin_top=None, hw=40, hc=0, img=400):
        m = np.zeros((img, img), dtype=np.uint8)
        cx = img // 2
        m[y_top:y_bot + 1, cx - hw:cx + hw] = 1
        if cabin_top is not None:
            m[cabin_top:y_top + 1, cx - hc:cx + hc] = 1
        return m

    y_top, y_bot, _, _ = refine_edges_from_mask(
        _ship(150, 190), (150, 130, 250, 210))
    check("分割：纯船体上下边缘误差 ≤3 px",
          abs(y_top - 150) <= 3 and abs(y_bot - 190) <= 3,
          f"y_top={y_top} y_bottom={y_bot}")

    y_top, y_bot, _, _ = refine_edges_from_mask(
        _ship(150, 190, cabin_top=120, hw=40, hc=20), (150, 100, 250, 210))
    check("分割：带舱室的船能找到舱室顶边(误差 ≤8 px)",
          abs(y_top - 120) <= 8 and abs(y_bot - 190) <= 3,
          f"y_top={y_top} y_bottom={y_bot}")

    y_top, y_bot, _, _ = refine_edges_from_mask(
        _ship(150, 190, cabin_top=100, hw=40, hc=3), (150, 80, 250, 210))
    check("分割：桅杆(极窄)不被当作船顶",
          abs(y_top - 150) <= 3, f"y_top={y_top}")

    # ---------- 9.5 SFT：广播、归一化、性能 ----------
    from Core.segmentation.sft import SpatialFeatureTransform
    sft = SpatialFeatureTransform()
    try:
        out3 = sft.apply(np.random.rand(60, 80, 3).astype(np.float32))
        ok3 = out3.shape == (60, 80, 3)
    except Exception as exc:
        ok3 = False
    check("SFT 支持 3 通道输入(广播不报错)", bool(ok3))
    const_out = sft.apply(np.full((64, 64), 0.5, dtype=np.float32))
    check("SFT 常量场保持常量(归一化正确)",
          close(float(const_out.mean()), 0.5, abs_=1e-3),
          f"mean={float(const_out.mean()):.4f}")

    import time
    big = np.random.rand(1080, 1920).astype(np.float32)
    t0 = time.time()
    sft.apply(big)
    dt = time.time() - t0
    check("SFT 1080p 耗时 < 15 s", dt < 15.0, f"{dt:.1f} s")

    # ---------- 9.6 增强：auto_contrast 不能裁图 ----------
    from Core.enhancement.image_enhancement import ContrastEnhancer, ImageDehazer
    ce = ContrastEnhancer()
    cimg = (np.random.rand(120, 160, 3) * 40 + 10).astype(np.uint8)
    cout = ce.apply_auto_contrast(cimg)
    check("auto_contrast 保持图像尺寸", cout.shape == cimg.shape,
          f"{cimg.shape} -> {cout.shape}")
    gimg = (np.random.rand(120, 160) * 40 + 10).astype(np.uint8)
    gout = ce.apply_auto_contrast(gimg)
    check("auto_contrast(灰度) 保持尺寸且提升对比度",
          gout.shape == gimg.shape and float(gout.std()) > float(gimg.std()),
          f"std {float(gimg.std()):.1f} -> {float(gout.std()):.1f}")

    # ---------- 9.7 去雾：大气光不能跨图泄漏、不能出 NaN ----------
    dh = ImageDehazer()
    h1 = dh.dehaze(cimg)
    h2 = dh.dehaze(cimg)
    check("去雾对同一图两次结果一致(无跨图状态)",
          np.array_equal(h1, h2))
    check("去雾不产生 NaN",
          not bool(np.isnan(h1.astype(np.float64)).any()))
    check("全黑图去雾不产生 NaN",
          not bool(np.isnan(dh.dehaze(np.zeros((60, 60, 3), np.uint8))
                            .astype(np.float64)).any()))

    # ---------- 9.8 超分：INTER_AREA 放大不能等于最近邻 ----------
    from Core.superresolution.super_resolution import (
        SuperResolutionEnhancer, DeepLearningSREnhancer)
    sre = SuperResolutionEnhancer()
    small = (np.random.rand(60, 80, 3) * 255).astype(np.uint8)
    area, area_method = sre._inter_area_upscale(small, 2.0)
    near = cv2.resize(small, (160, 120), interpolation=cv2.INTER_NEAREST)
    check("超分 INTER_AREA 放大不再是最近邻",
          not np.array_equal(area, near))
    check("超分方法名如实反映实际插值",
          area_method == 'bicubic',
          f'实际算法={area_method}')
    check("超分 enhance 上报的方法名与实际一致",
          sre.enhance(small, 2.0, method='inter_area').method == 'bicubic')
    q_bic = sre.enhance(small, 2.0, method='bicubic').quality_score
    q_lan = sre.enhance(small, 2.0, method='lanczos').quality_score
    check("超分质量评分非恒零且能区分算法",
          q_bic > 0 and abs(q_bic - q_lan) > 1e-6,
          f"bicubic={q_bic:.4f} lanczos={q_lan:.4f}")
    try:
        dl = DeepLearningSREnhancer()
        dlr = dl.enhance(small, 2.0)
        ok_dl = dlr.method == 'bicubic' and dlr.sr_image.shape[:2] == (120, 160)
    except Exception as exc:
        ok_dl = False
    check("深度学习超分降级路径可用且如实报告方法", bool(ok_dl))

    # ---------- 9.9 增强映射：检测链路与显示链路一致 ----------
    from Core.enhancement.image_enhancement import build_enhancement_methods
    m1 = build_enhancement_methods(['dehaze', 'denoise', 'auto_contrast'])
    m2 = build_enhancement_methods(['dehaze', 'denoise', 'auto_contrast'])
    check("增强映射统一(去重且顺序稳定)",
          m1 == m2 and len(m1) == 3, str([x.value for x in m1]))

    # ---------- 9.10 参数校验范围与 OCR 解析范围一致 ----------
    from Core.camera.params_parser import CameraParameterValidator
    ok_params = {
        'W_img': 1920, 'H_img': 1080, 'f_mm': 1500.0, 'f_y': 4000.0,
        'c_x': 960.0, 'c_y': 540.0, 'fov_w_deg': 25.0, 'zoom_ratio': 150.0,
    }
    ok_params['K'] = np.array([[4000.0, 0, 960.0], [0, 4000.0, 540.0], [0, 0, 1.0]])
    valid, errs = CameraParameterValidator.validate_intrinsic_params(ok_params)
    check("长焦焦距 1500mm 通过校验(与 OCR 范围一致)", bool(valid), str(errs))
    valid2, errs2 = CameraParameterValidator.validate_extrinsic_params(
        {'pan_deg': 329.28, 'tilt_deg': -3.4})
    check("云台水平角 329° 通过校验(与 OCR 范围一致)", bool(valid2), str(errs2))


# =====================================================================
def verify_fixes_regression2():
    """第二轮工程审查修复的回归验证（姿态闸门 / 分割缓存 / 中文路径 / GrabCut ROI）"""
    section("10. 第二轮回归（姿态闸门 / 分割缓存 / 中文路径 / GrabCut）")

    import numpy as np
    import cv2

    # ---------- 10.1 姿态闸门：噪声位姿不得改高度 ----------
    from Core.correction.attitude import ShipAttitudeErrorCorrector
    corr = ShipAttitudeErrorCorrector()
    # 一个"绕 X 轴转 60°"的旋转矩阵：物理上不可能是平台姿态变化
    ang = np.deg2rad(60.0)
    R_big = np.array([[1, 0, 0],
                      [0, np.cos(ang), -np.sin(ang)],
                      [0, np.sin(ang), np.cos(ang)]], dtype=np.float64)
    ok, reason = corr._check_pose_credibility(
        {'num_matches': 200, 'inlier_ratio': 0.8}, R_big)
    check("姿态闸门拒绝过大倾角(60°)", (not ok) and '倾角' in reason, reason)

    ok2, reason2 = corr._check_pose_credibility(
        {'num_matches': 5, 'inlier_ratio': 0.9}, np.eye(3))
    check("姿态闸门拒绝匹配点过少", (not ok2) and '匹配点' in reason2, reason2)

    ok3, reason3 = corr._check_pose_credibility(
        {'num_matches': 200, 'inlier_ratio': 0.1}, np.eye(3))
    check("姿态闸门拒绝内点率过低", (not ok3) and '内点率' in reason3, reason3)

    ang2 = np.deg2rad(2.0)
    R_small = np.array([[1, 0, 0],
                        [0, np.cos(ang2), -np.sin(ang2)],
                        [0, np.sin(ang2), np.cos(ang2)]], dtype=np.float64)
    ok4, reason4 = corr._check_pose_credibility(
        {'num_matches': 200, 'inlier_ratio': 0.6}, R_small)
    check("姿态闸门接受可信的小角度位姿", ok4, reason4)

    # 恒等旋转 → 不改正（cosθ=1）
    h, c, t = corr.apply_attitude_correction(100.0, np.eye(3))
    check("姿态改正在 R=I 时恒等", close(h, 100.0) and close(c, 1.0, abs_=1e-9),
          f"h={h} cos={c}")
    # 小角度 → H/cosθ
    h2, c2, t2 = corr.apply_attitude_correction(100.0, R_small)
    check("姿态改正按 1/cosθ 放大", close(h2, 100.0 / c2, rel=1e-9) and c2 < 1.0,
          f"h={h2:.4f} cos={c2:.6f} theta={t2:.2f}°")

    # ---------- 10.2 中文路径读写 ----------
    from Core.utils.image_io import imread_unicode, imwrite_unicode
    import tempfile, os
    tmpdir = tempfile.mkdtemp()
    cn_path = os.path.join(tmpdir, '测试图片_中文名.png')
    sample = (np.random.rand(40, 60, 3) * 255).astype(np.uint8)
    wrote = imwrite_unicode(cn_path, sample)
    read_back = imread_unicode(cn_path)
    check("中文路径写出成功", bool(wrote))
    check("中文路径读回尺寸一致",
          read_back is not None and read_back.shape == sample.shape,
          str(None if read_back is None else read_back.shape))
    try:
        os.remove(cn_path)
        os.rmdir(tmpdir)
    except Exception:
        pass

    # ---------- 10.3 GrabCut 在 ROI 上做（结果与整幅一致、但更快） ----------
    from Core.segmentation.segmenter import ShipSegmenter
    seg = ShipSegmenter()
    canvas = np.zeros((300, 400, 3), np.uint8)
    canvas[140:200, 150:280] = (60, 60, 60)      # 船体
    canvas[120:145, 190:235] = (90, 90, 90)      # 舱室
    bbox = (140, 110, 290, 210)
    t0 = time.time()
    res = seg.segment(canvas, bbox)
    dt = time.time() - t0
    check("GrabCut 在 ROI 上完成分割", res is not None and getattr(res, 'is_valid', False),
          f"{dt:.2f}s method={getattr(res, 'method', '?')}")
    if getattr(res, 'is_valid', False):
        check("ROI 分割给出的上下边缘在合理范围",
              100 <= res.y_top <= 150 and 190 <= res.y_bottom <= 215,
              f"y_top={res.y_top} y_bottom={res.y_bottom}")

    # ---------- 10.4 分割缓存：命中时不再重跑分割 ----------
    from Core.measurement.detector import ShipDetector
    # 只测缓存逻辑，不需要真的加载模型 → 用 __new__ 造一个"裸"实例
    det = ShipDetector.__new__(ShipDetector)
    det.seg_cache_frames = 10
    det._frame_index = 0
    det._seg_cache = {}
    det._seg_cache[7] = {
        'frame': det._frame_index, 'top_off': -5.0, 'bot_off': 80.0,
        'top_conf': 0.8, 'bot_conf': 0.8, 'd_up': -5.0, 'd_down': 0.0,
        'method': 'grabcut_edge', 'bw': 100, 'bh': 90,
    }
    cached = det._get_cached_segmentation(7, (10, 100, 110, 190))
    check("分割缓存命中并按当前检测框重新定位",
          cached is not None and cached.y_top == 95 and cached.y_bottom == 180,
          str(None if cached is None else (cached.y_top, cached.y_bottom)))
    miss = det._get_cached_segmentation(7, (10, 100, 400, 190))
    check("目标尺度变化过大时缓存失效", miss is None)

    # ---------- 10.5 增强链路统一映射（检测/显示一致） ----------
    from Core.enhancement.image_enhancement import build_enhancement_methods
    methods = build_enhancement_methods(['denoise'])
    check("denoise 统一为双边滤波",
          len(methods) == 1 and methods[0].value == 'denoise_bilateral',
          str([m.value for m in methods]))
    check("auto_contrast 在检测链路同样生效",
          len(build_enhancement_methods(['auto_contrast'])) == 1)


# =====================================================================
def verify_trails():
    """11. 目标跟踪尾迹：同一条船的过去几个位置必须能画出来"""
    section("11. 目标跟踪尾迹（过去几个时刻的轨迹）")

    import numpy as np
    from Core.tracking.tracker import ShipTracker
    from Core.measurement.detector import ShipDetector
    from Core.measurement.drawing import draw_match_points, default_draw_options

    def _detector(tracker):
        """造一个只带跟踪器的最小检测器（不加载 YOLO，保证自检快速）"""
        det = object.__new__(ShipDetector)
        det.tracker = tracker
        det.draw_options = default_draw_options()
        det.use_tracking = True
        det._erase_regions = []
        return det

    def _det(bbox):
        return {'bbox': bbox, 'confidence': 0.9, 'height': 10.0,
                'raw_height': 10.0, 'distance': 500.0}

    # 11.0 active_tracks 是**属性**。写成 active_tracks() 会抛 TypeError，
    #      而调用处那个 except 会把它吞掉 → 表现为"尾迹永远是空的"，
    #      界面上没有任何报错线索（这正是用户反馈"轨迹没显示"的根因）。
    check("active_tracks 是属性而不是方法",
          isinstance(ShipTracker.__dict__.get('active_tracks'), property))

    # 11.1 只检测过一次 → 画不出尾迹（一次观测说明不了"是同一条船"）
    tr = ShipTracker()
    tr.update([_det((100, 100, 200, 200))], frame_index=0)
    det = _detector(tr)
    check("只有一次观测时不画尾迹",
          det.get_track_trails() == {},
          str(det.get_track_trails()))

    # 11.2 同一艘船连续两次被检测到 → 尾迹有 2 个点
    tr = ShipTracker()
    tr.update([_det((100, 100, 200, 200))], frame_index=0)
    tr.update([_det((104, 104, 204, 204))], frame_index=1)
    det = _detector(tr)
    trails = det.get_track_trails()
    ok = (len(trails) == 1 and len(list(trails.values())[0]) == 2)
    check("同一艘船两次观测后画出 2 点尾迹", ok, str(trails))

    # 11.3 尾迹里不能出现卡尔曼预测出来的点（会让人误以为船真去过那里）
    tr = ShipTracker()
    tr.update([_det((100, 100, 200, 200))], frame_index=0)
    tr.update([_det((104, 104, 204, 204))], frame_index=1)
    # 制造一次"失检"：跟踪器会补一个预测观测
    tr.update([], frame_index=2)
    det = _detector(tr)
    trails = det.get_track_trails()
    pts = list(trails.values())[0] if trails else []
    check("尾迹只含真实检测点（不含卡尔曼预测）", len(pts) == 2, str(pts))

    # 11.4 尾迹点数受 max_trail_points 限制
    tr = ShipTracker()
    for i in range(6):
        tr.update([_det((100 + i * 4, 100 + i * 4, 200 + i * 4, 200 + i * 4))],
                  frame_index=i)
    det = _detector(tr)
    det.set_draw_options(max_trail_points=3)
    trails = det.get_track_trails()
    pts = list(trails.values())[0] if trails else []
    check("尾迹点数受 max_trail_points 限制", len(pts) == 3, str(len(pts)))

    # 11.5 尾迹条数受 max_trails 限制
    tr = ShipTracker()
    for i in range(4):
        tr.update([_det((100 + i * 4, 100, 200 + i * 4, 200)),
                   _det((600, 100, 700, 200))], frame_index=i)
    det2 = _detector(tr)
    default_trails = det2.get_track_trails()
    det2.set_draw_options(max_trails=1)
    limited = det2.get_track_trails()
    check("尾迹条数受 max_trails 限制",
          len(limited) == 1 and len(limited) <= len(default_trails),
          f"默认 {len(default_trails)} 条 → 限 1 条得 {len(limited)} 条")

    # 11.6 trail_min_hits 调高 → 尾迹消失（保证"确定是同一条船"这一判据可控）
    tr = ShipTracker()
    tr.update([_det((100, 100, 200, 200))], frame_index=0)
    tr.update([_det((104, 104, 204, 204))], frame_index=1)
    det3 = _detector(tr)
    det3.set_draw_options(trail_min_hits=5)
    check("trail_min_hits 提高后不再画尾迹", det3.get_track_trails() == {})

    # 11.7 匹配点可视化：在图上就地画出对应点（返回画出的点数）
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    before = img.copy()
    drawn = draw_match_points(img, [(10, 20), (30, 40)], caption='匹配点')
    check("匹配点可视化会改变画面", not np.array_equal(img, before))
    check("匹配点可视化返回画出的点数", drawn == 2, str(drawn))
    check("匹配点可视化不改变画面尺寸", img.shape == before.shape, str(img.shape))
    # 空点集不报错、也不画任何东西
    empty = np.zeros((50, 50, 3), dtype=np.uint8)
    check("匹配点为空时安全返回",
          draw_match_points(empty, [], caption='x') == 0)


# =====================================================================
def verify_attitude_reference():
    """12. 姿态改正的参考帧：视频取首个远景帧，图片由用户指定"""
    section("12. 姿态改正参考帧（远景锁定 / 手动参考图 / 无参考提示）")

    import numpy as np
    from Core.correction.attitude import ShipAttitudeErrorCorrector

    def _scene(seed=0):
        """造一张有足够纹理、ORB 能提取特征点的图"""
        rng = np.random.default_rng(seed)
        img = np.zeros((320, 480, 3), dtype=np.uint8)
        for _ in range(90):
            x, y = int(rng.integers(0, 460)), int(rng.integers(0, 290))
            img[y:y + 12, x:x + 12] = rng.integers(0, 255, size=(12, 12, 3),
                                                  dtype=np.uint8)
        return img

    far = _scene(1)
    near = _scene(1)          # 同一场景 → 特征点一致，能匹配上

    # 12.1 自动模式：距离不足 3 km 的帧**不能**成为参考帧
    c = ShipAttitudeErrorCorrector()
    c.set_auto_reference(True)
    c.add_candidate_frame(near, 1200.0)
    st = c.reference_status()
    check("近景帧不会被当作参考帧",
          not st['has_reference'] and st['status'] != 'ready',
          str(st['status']))
    check("近景时提示等待远景参考帧",
          st['status'] in ('waiting_far', 'no_candidate'), st['status'])

    # 12.2 自动模式：**第一个**超过 3 km 的帧被锁定为参考帧
    c.add_candidate_frame(far, 3500.0)
    st = c.reference_status()
    check("首个远景帧被锁定为参考帧",
          st['has_reference'] and st['far_available'] and st['status'] == 'ready',
          str(st['status']))
    check("参考帧距离记录为 3500 m",
          abs(float(st['reference_distance']) - 3500.0) < 1e-6,
          str(st['reference_distance']))

    # 12.3 锁定之后不再被更近的帧替换（"第一个时刻"必须真的是第一个）
    c.add_candidate_frame(near, 800.0)
    st2 = c.reference_status()
    check("锁定后不因更近的帧而改变",
          abs(float(st2['reference_distance']) - 3500.0) < 1e-6,
          str(st2['reference_distance']))

    # 12.4 图片模式（关掉自动选帧）→ 明确提示"无参考图片，不进行姿态改正"
    c2 = ShipAttitudeErrorCorrector()
    c2.set_auto_reference(False)
    st = c2.reference_status()
    check("图片模式无参考图时提示无参考图片",
          st['status'] == 'no_reference' and '无参考图片' in st['message'],
          st['message'])

    # 12.5 用户手动指定参考图 → 姿态改正可用
    c3 = ShipAttitudeErrorCorrector()
    c3.set_auto_reference(False)
    st = c3.set_reference_image(far, distance=3000.0)
    check("手动指定参考图后状态为 ready",
          st['has_reference'] and st['status'] == 'ready' and st['manual'],
          str(st))
    check("手动参考图来源标记为 manual", st['source'] == 'manual', st['source'])

    # 12.6 清除参考图 → 回到"无参考图片"
    st = c3.clear_reference_image()
    check("清除参考图后回到无参考图片",
          not st['has_reference'] and st['status'] == 'no_reference',
          str(st['status']))

    # 12.7 特征点不足的参考图 → 明确报错，不静默接受
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    c4 = ShipAttitudeErrorCorrector()
    try:
        c4.set_reference_image(blank)
        ok = False
        detail = '没有抛异常'
    except ValueError as exc:
        ok = True
        detail = str(exc)[:60]
    check("特征点不足的参考图被拒绝", ok, detail)

    # 12.8 匹配点可视化接口：给出参考点、当前点与匹配对
    c5 = ShipAttitudeErrorCorrector()
    c5.set_reference_image(far)
    res = c5.match_keypoints(far, near)
    check("匹配点接口返回匹配对",
          res['ok'] and res['num_matches'] > 0
          and len(res['reference_points']) == len(res['matched_pairs']),
          f"ok={res['ok']} n={res['num_matches']} reason={res['reason']}")

    # 12.9 有参考图时：姿态改正给出结论，且不再是"无参考图片"
    K = np.array([[500.0, 0, 240.0], [0, 500.0, 160.0], [0, 0, 1.0]])
    c6 = ShipAttitudeErrorCorrector()
    c6.set_auto_reference(False)
    c6.set_reference_image(far)
    height, analysis = c6.correct_ship_attitude(
        100.0, (10, 10, 110, 110), {'current_frame': near, 'K': K})
    check("有参考图时姿态改正给出结论",
          'note' in analysis and analysis.get('no_reference') is not True,
          str(analysis.get('note')))
    check("有参考图时改正量有明确取值",
          'total_correction' in analysis
          and isinstance(analysis['total_correction'], float),
          str(analysis.get('total_correction')))

    # 12.10 没有参考图时：明确标记 no_reference，且改正量恒为 0
    c7 = ShipAttitudeErrorCorrector()
    c7.set_auto_reference(False)
    height2, analysis2 = c7.correct_ship_attitude(
        100.0, (10, 10, 110, 110), {'current_frame': near, 'K': K})
    check("无参考图时标记 no_reference",
          analysis2.get('no_reference') is True, str(analysis2.get('note')))
    check("无参考图时提示不进行姿态改正",
          '无参考图片' in str(analysis2.get('note')), str(analysis2.get('note')))
    check("无参考图时高度保持原值（不硬改）",
          abs(height2 - 100.0) < 1e-6 and
          abs(float(analysis2.get('total_correction', 1.0))) < 1e-9,
          f"h={height2} corr={analysis2.get('total_correction')}")


# =====================================================================
def verify_distance_priority():
    """13. 测距距离优先级：AIS → OCR → 无距离"""
    section("13. 测距距离优先级（AIS → OCR → 没有距离）")

    import numpy as np
    from Core.measurement.detector import ShipDetector

    def _detector():
        det = object.__new__(ShipDetector)
        det.laser_distance_source = 'fixed'
        det.laser_distance = 0.0
        det.fixed_laser_distance = 0.0
        return det

    img = np.zeros((60, 80, 3), dtype=np.uint8)

    # 13.1 显式距离（AIS 同步）优先于 OCR
    det = _detector()
    dist, src = det._resolve_distance(img, {'laser_distance': 850.0}, 1001.7,
                                      {'laser_distance': 850.0},
                                      distance_source='ais')
    check("AIS 距离优先于 OCR 距离",
          abs(dist - 1001.7) < 1e-6 and src == 'ais', f"{dist} {src}")

    # 13.2 没有 AIS 时用 OCR（图像下方区域的激光测距）
    det = _detector()
    dist, src = det._resolve_distance(img, {}, None,
                                      {'laser_distance': 850.0})
    check("无 AIS 时回退到 OCR 距离",
          abs(dist - 850.0) < 1e-6 and src == 'ocr', f"{dist} {src}")

    # 13.3 本次调用里 OCR 读到的距离也能用
    det = _detector()
    dist, src = det._resolve_distance(img, {'laser_distance': 777.0}, None, None)
    check("本次 OCR 读到的距离被采用",
          abs(dist - 777.0) < 1e-6 and src == 'ocr', f"{dist} {src}")

    # 13.4 都没有 → 距离 0，来源 none（上层提示"没有距离，无法计算高度"）
    det = _detector()
    dist, src = det._resolve_distance(img, {}, None, None)
    check("完全没有距离时返回 0 且来源为 none",
          dist == 0 and src == 'none', f"{dist} {src}")

    # 13.5 OCR 读到 0 视为"没有距离"，不能短路掉后续兜底
    det = _detector()
    dist, src = det._resolve_distance(img, {'laser_distance': 0.0}, None,
                                      {'laser_distance': 0.0,
                                       'fixed_laser_distance': 600.0})
    check("OCR 的 0 不被当作有效距离",
          abs(dist - 600.0) < 1e-6 and src == 'manual', f"{dist} {src}")

    # 13.6 非法值（None / 负数 / NaN）同样视为没有距离
    det = _detector()
    dist, src = det._resolve_distance(img, {'laser_distance': float('nan')},
                                      None, None)
    check("非法距离值被忽略", dist == 0 and src == 'none', f"{dist} {src}")

    # 13.7 显式距离但没给来源 → 标记为 manual（界面显示"手动"）
    det = _detector()
    dist, src = det._resolve_distance(img, {}, 500.0, None)
    check("显式距离未给来源时标记为 manual",
          abs(dist - 500.0) < 1e-6 and src == 'manual', f"{dist} {src}")

    # 13.8 检测器在"没有距离"时必须给出明确文案，而不是算出一个假高度
    import inspect
    from Core.measurement.detector import ShipDetector as _SD
    src_text = inspect.getsource(_SD._process_detection)
    check("没有距离时给出明确提示",
          '没有距离，无法计算高度' in src_text and "'no_distance'" in src_text,
          "缺少 no_distance 分支")


# =====================================================================

def main():
    print("=" * 68)
    print("功能正确性独立验证")
    print("=" * 68)

    for fn in (verify_geometry, verify_ais, verify_tracker, verify_corrections,
               verify_database, verify_enhancement_sr, verify_segmentation_and_ocr,
               verify_ais_distance_integration, verify_fixes_regression,
               verify_fixes_regression2,
               verify_trails, verify_attitude_reference, verify_distance_priority):
        try:
            fn()
        except Exception as exc:
            import traceback
            global FAIL
            FAIL += 1
            FAILURES.append(fn.__name__)
            print(f"  [FAIL] {fn.__name__} 抛出异常: {exc}")
            traceback.print_exc()

    print("\n" + "=" * 68)
    print(f"结果：{PASS} 通过 / {FAIL} 失败")
    if FAILURES:
        print("失败项：")
        for f in FAILURES:
            print("  -", f)
    print("=" * 68)
    return 1 if FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
