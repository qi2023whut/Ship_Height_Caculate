# tools/verify_measurement.py
"""
核心流程自检脚本

覆盖：
1. 新包全部可导入
2. 针孔模型测高公式（步骤 E）与终式（步骤 F3）
3. 坐标系转换（步骤 E1）
4. 跟踪 + 匈牙利匹配 + 数据库持久化
5. 分割边缘定位精度
6. 姿态改正（ORB 匹配 → 本质矩阵 → R,t → 单应矩阵）
7. 误差改正 e1/e2/e3 的贯通
"""
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name + (f'  [{detail}]' if detail else ''))


def section(title):
    print(f'\n=== {title} ===')


# ----------------------------------------------------------------------
section('1. 包导入')
try:
    # 这一组是**包导入冒烟测试**：只要能 import 成功即可，名字本身不必被用到
    from Core.measurement import (ShipDetector, ShipDetectionResult, PinholeHeightModel,  # noqa: F401
                                 HeightMeasurement, wcs_to_ccs, ccs_to_ics,
                                 ics_to_pcs, pcs_to_ics, draw_results)
    from Core.tracking import ShipTracker, TrackState, TrackStatus  # noqa: F401
    from Core.segmentation import ShipSegmenter, SegmentationResult  # noqa: F401
    from Core.correction import (HeightErrorCorrector, ShipAttitudeErrorCorrector,  # noqa: F401
                                 RandomErrorCorrector)
    from Core.database import DatabaseManager, DistanceSource, TrackStore  # noqa: F401
    from Core.measurement.detector import ShipDetector as DirectShipDetector
    from Core.correction.height_corrector import HeightErrorCorrector as DirectCorrector
    check('全部包导入成功', True)
    check('Core.measurement.detector.ShipDetector 与包导出一致', DirectShipDetector is ShipDetector)
    check('Core.correction.height_corrector 与包导出一致', DirectCorrector is HeightErrorCorrector)

    # Core 根目录不再保留扁平模块（实现只在子包中）
    import importlib
    flat = ['Core.detector', 'Core.error_correction', 'Core.database_manager',
            'Core.params_parser', 'Core.optical_flow', 'Core.image_enhancement',
            'Core.super_resolution', 'Core.hardware_interface',
            'Core.integrated_distance_calculator', 'Core.image_param_recognizer',
            'Core.ocr.image_param_recognizer']
    gone = []
    for name in flat:
        try:
            importlib.import_module(name)
        except ImportError:
            gone.append(name)
    check('Core 根目录无扁平模块残留', len(gone) == len(flat), f'{len(gone)}/{len(flat)} 已移除')
except Exception:
    traceback.print_exc()
    check('包导入', False)
    sys.exit(1)


# ----------------------------------------------------------------------
section('2. 针孔模型测高（步骤 E）')
params = {'f_y': 1000.0, 'c_x': 640.0, 'c_y': 512.0, 'tilt_deg': 0.0, 'used_distance': 500.0}
model = PinholeHeightModel(params)
h = model.metric_height(100)          # 100 px @ 500 m, f=1000 px → 50 m
check('H = h·d/f', abs(h - 50.0) < 1e-6, f'{h:.4f} m')

m = model.height_between(400, 500)     # 100 px 高的船
check('height_between 像素高=100', abs(m.pixel_height - 100) < 1e-9)
check('height_between 米制高≈50', abs(m.metric_height - 50.0) < 1e-6, f'{m.metric_height:.4f} m')

# 有俯仰角时，逐点射线模型应与平行近似接近
tilt_params = dict(params, tilt_deg=5.0)
tm = PinholeHeightModel(tilt_params)
tm_res = tm.height_between(400, 500)
check('带俯仰角仍能测高', tm_res.valid and tm_res.metric_height > 0,
      f"{tm_res.metric_height:.3f} m")

# 终式 F3
H = PinholeHeightModel.final_height(100, e1=2.0, e2=-1.0,
                                    distance=500.0, focal_px=1000.0)
check('终式 H=(h+e1+e2)d/f', abs(H - (100 + 2.0 - 1.0) * 0.5) < 1e-6,
      f'{H:.4f} m')
check('终式 f=0 时安全返回 0',
      PinholeHeightModel.final_height(100, distance=500.0, focal_px=0.0) == 0.0)

# 姿态角 θ = arcsin(h/d)
ang = PinholeHeightModel.attitude_angle(100, 1000.0)
check('姿态角 arcsin(h/d)', abs(ang - np.arcsin(0.1)) < 1e-9, f'{ang:.6f} rad')


# ----------------------------------------------------------------------
section('3. 坐标系转换（步骤 E1）')
K = np.array([[1000.0, 0, 640.0], [0, 1000.0, 512.0], [0, 0, 1.0]])
# CCS (0,0,10) → 图像坐标 (0,0) → 像素坐标 (640,512)
ics = ccs_to_ics(np.array([0.0, 0.0, 10.0]), 1000.0, (640.0, 512.0))
pcs = ics_to_pcs(ics, 1000.0, (640.0, 512.0))
check('CCS→ICS→PCS 往返', np.allclose(pcs, [640.0, 512.0]), str(pcs))
back = pcs_to_ics(pcs, 1000.0, (640.0, 512.0))
check('PCS→ICS 往返', np.allclose(back, [0.0, 0.0]), str(back))
w = wcs_to_ccs(np.array([1.0, 2.0, 3.0]))
check('WCS→CCS（单位外参）', np.allclose(w, [1.0, 2.0, 3.0]))


# ----------------------------------------------------------------------
section('4. 目标跟踪 + 数据库持久化')
import tempfile
import cv2

tmp_db = os.path.join(tempfile.gettempdir(), 'ship_verify_track.db')
if os.path.exists(tmp_db):
    os.remove(tmp_db)

db = DatabaseManager(db_path=tmp_db)
store = TrackStore(db=db, session_id='verify_session')
tracker = ShipTracker(min_hits=2, track_store=store)

# 同一目标连续 6 帧（每帧只有一个检测框，位置缓慢平移）
ids = []
for i in range(6):
    x = 100 + i * 5
    det = {'bbox': (x, 200, x + 120, 280), 'confidence': 0.9,
           'height': 12.0 + i * 0.1, 'raw_height': 12.5, 'distance': 500.0}
    ids.append(tracker.update_with_ids([det], frame_index=i)[0])
check('单目标跨帧保持同一航迹号', len(set(ids)) == 1 and ids[0] >= 1, str(ids))

# 第二条船（右侧远处）应当拿到不同的航迹号
ids2 = tracker.update_with_ids([
    {'bbox': (130, 200, 250, 280), 'confidence': 0.9, 'height': 12.5, 'raw_height': 12.5,
     'distance': 500.0},
    {'bbox': (600, 210, 700, 270), 'confidence': 0.8, 'height': 8.0, 'raw_height': 8.2,
     'distance': 900.0},
], frame_index=6)
check('第二帧航迹号不变', ids2[0] == ids[0], str(ids2))
check('不同目标得到不同航迹号', ids2[1] != ids2[0], str(ids2))

tr = tracker.get_track(ids[0])
check('航迹累计命中数正确', tr is not None and tr.hits == 7, f"hits={tr.hits if tr else None}")
check('航迹状态为 confirmed', tracker.track_status(ids[0]) == 'confirmed',
      tracker.track_status(ids[0]))
check('EMA 平滑高度存在', tr is not None and tr.smoothed_height > 0,
      f"{tr.smoothed_height:.3f}" if tr else '')

tracks = db.get_tracks()
check('数据库 tracks 表有记录', len(tracks) >= 1, f'{len(tracks)} 行')

uid = store.track_uid(ids[0])
obs = db.get_track_observations(uid)
check('数据库 track_observations 表有记录', len(obs) >= 1, f'{len(obs)} 行')

# 幂等性：重复写同一帧
before = len(db.get_track_observations(uid))
store.save_track(tr, '2026-01-01T00:00:00')
after = len(db.get_track_observations(uid))
check('重复写库保持幂等', after == before, f'{before} -> {after}')


# ----------------------------------------------------------------------
section('5. 分割边缘定位（步骤 F1）')
seg = ShipSegmenter()
_hint = seg.method_hint
# 路径必须与实际可用性一致：有可加载的分割权重走神经网络，否则走 GrabCut 兜底。
# （仓库现在带 models/yolo11n-seg.pt，所以"无权重"这个前提已不成立，
#   这里校验的是"路径自洽"，而不是硬编码某个方法名。）
check('分割器路径自洽（有权重走神经网络，无权重走 GrabCut 兜底）',
      (_hint == 'grabcut_edge') if not seg.is_available
      else _hint.endswith('_sft') or _hint.startswith('yolo'),
      f'{_hint} / is_available={seg.is_available}')

cases = [
    # (真实上边缘, 真实下边缘)；检测框取 (150, true_top, 280, true_bot)
    (220, 320),
    (265, 305),
    (360, 400),
    (340, 380),
]
worst = 0
for seed in range(3):
    rng = np.random.default_rng(seed)
    for true_top, true_bot in cases:
        img = np.full((480, 640, 3), 120, dtype=np.uint8)
        img += rng.integers(-12, 12, img.shape, dtype=np.int16).astype(np.uint8)
        cv2.rectangle(img, (150, true_top), (280, true_bot), (40, 40, 90), -1)
        cv2.rectangle(img, (150, true_top), (280, true_top + 3), (20, 20, 40), -1)
        bbox = (150, true_top, 280, true_bot)
        res = seg.segment(img, bbox)
        if res.y_top is None or res.y_bottom is None:
            worst = 999
            continue
        worst = max(worst, abs(res.y_top - true_top), abs(res.y_bottom - true_bot))
check('分割边缘定位偏差 ≤ 4 px', worst <= 4, f'最大偏差 {worst} px')

# 分割彻底失败时必须**回退检测框**，不能凭空造一组边缘。
# 用纯随机噪声图：GrabCut 的前景模型一定被污染、掩膜退化。
_rng = np.random.default_rng(7)
_noise = (_rng.random((200, 200, 3)) * 255).astype(np.uint8)
_fb = seg.segment(_noise, (50, 60, 150, 160))
check('分割失败时回退检测框边缘（不编造边缘）',
      _fb.method == 'bbox_fallback'
      and _fb.y_top == 60 and _fb.y_bottom == 160
      and _fb.top_confidence == 0.0 and _fb.bottom_confidence == 0.0,
      f'method={_fb.method} y=({_fb.y_top},{_fb.y_bottom})')

# 掩膜与检测框不是同一艘船时必须被丢弃（不能把像素高度从 402 错缩到 84）
_mask = np.zeros((600, 1200), np.uint8)
_mask[300:384, 800:1200] = 255          # 另一条小艇
_plaus, _reason = ShipSegmenter._check_mask_plausibility(_mask, (845, 217, 1879, 619))
check('掩膜与检测框不是同一艘船时丢弃该实例', not _plaus, _reason)


# ----------------------------------------------------------------------
section('6. 姿态改正 F2（ORB → 本质矩阵 → R,t → 单应）')
att = ShipAttitudeErrorCorrector()
img_a = np.zeros((480, 640, 3), dtype=np.uint8)
for _ in range(60):
    p = tuple(np.random.randint(40, 600, 2).tolist())
    cv2.circle(img_a, p, 4, (255, 255, 255), -1)
img_b = np.roll(img_a, 12, axis=1)      # 水平平移 12 px
pose = att.compute_relative_pose(img_a, img_b)
check('ORB 匹配到足够特征点', pose['num_matches'] >= 10, f"matches={pose['num_matches']}")
check('本质矩阵求解成功', bool(pose.get('success')), str(pose.get('reason')))
check('解出旋转矩阵 R', pose.get('R') is not None and np.asarray(pose['R']).shape == (3, 3))
_t = pose.get('t')
check('解出平移向量 t', _t is not None and np.asarray(_t).reshape(-1).shape == (3,),
      str(None if _t is None else np.asarray(_t).reshape(-1)))
check('单应矩阵 H 合法', pose.get('H') is None or np.asarray(pose['H']).shape == (3, 3))
check('内点比例有效', 0.0 <= float(pose.get('inlier_ratio', 0)) <= 1.0,
      f"inlier={pose.get('inlier_ratio')}")

warped, H = att.correct_perspective(img_a, img_b)
check('透视纠正输出图像', warped is not None and warped.shape == img_b.shape)


# ----------------------------------------------------------------------
section('7. 误差改正 e1 / e2 / e3 贯通')
corr = HeightErrorCorrector()
p = {'used_distance': 500.0, 'f_y': 1000.0, 'c_x': 640.0, 'c_y': 512.0,
     'tilt_deg': 0.0, 'valid': True}
out = corr.correct_height(50.0, p, (100, 200, 300, 400))
ea = out['error_analysis']
for key in ('e1_edge', 'e2_attitude', 'e_total',
            'e1_edge_px', 'meters_per_pixel', 'final_formula'):
    check(f'error_analysis 含 {key}', key in ea, str(ea.get(key)))
check('终式说明正确', ea.get('final_formula') == 'H = (h + e1 + e2) * d / f')

# e1：边缘精化量（约定：加到像素高度上的修正量），看高度是否按 e1·d/f 变化
p2 = dict(p, edge_error_px=10.0)
out2 = corr.correct_height(50.0, p2, (100, 200, 300, 400))
e1 = out2['error_analysis']['e1_edge']
check('e1 = 精化量·d/f', abs(e1 - (10.0 * 0.5)) < 1e-6, f'e1={e1:.6f} m')
check('改正后高度 = 原始 + e1', abs(out2['height'] - (50.0 + e1)) < 1e-6,
      f"h={out2['height']:.6f}")


# ----------------------------------------------------------------------
section('8. 结果绘制')
res = ShipDetectionResult(bbox=(50, 60, 200, 300), confidence=0.88, height=12.5,
                           y_water=300, y_top=60, used_distance=500.0,
                           raw_height=12.0, track_id=3, track_status='confirmed',
                           segmentation_info={'valid': True, 'y_top': 58, 'y_bottom': 302,
                                              'top_confidence': 0.8, 'bottom_confidence': 0.7})
canvas = np.zeros((400, 600, 3), dtype=np.uint8)
out_img = draw_results(canvas, [res], p, {'original_size': (400, 600)})
check('绘制函数返回同尺寸图像', out_img.shape == canvas.shape)
check('绘制确实画了东西', out_img.sum() > 0)


# ----------------------------------------------------------------------
print('\n' + '=' * 60)
print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
if FAIL:
    print('失败项:')
    for f in FAIL:
        print('  -', f)
    sys.exit(1)
print('全部通过')
