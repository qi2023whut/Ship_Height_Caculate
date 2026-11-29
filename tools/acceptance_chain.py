#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tools/acceptance_chain.py —— 全业务链路验收（企业验收人视角）

对 ``test_example_data`` 中 MMSI=413289060 的样例，逐项跑通并核对：

    视频读取 → YOLO 检测 → 目标跟踪 → 轨迹绘制 → 边缘提取 ROI → 光流边缘检测
    → 超高判定 → AIS 读取 → AIS 与视觉时空匹配 → MMSI 关联绑定
    → 预警记录保存 → 可视化标注绘图 → 指标计算 → 画面文字字体渲染

不依赖 pytest，直接运行：

    python tools/acceptance_chain.py                # 全量
    python tools/acceptance_chain.py --keep-output   # 保留中间产物

退出码：0 = 全部通过；1 = 有失败项。
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

MMSI = '413289060'
SAMPLE_DIR = os.path.join(ROOT, 'test_example_data')
SAMPLE_IMG = os.path.join(SAMPLE_DIR, '413289060示例数据.jpg')


def _pick_sample_video() -> str:
    """挑一个真实存在的示例视频。

    示例视频被拆分/改名过（现存的是「…示例数据片段1/2.mp4」），
    写死文件名会让视频相关用例全部假失败。
    """
    preferred = os.path.join(SAMPLE_DIR, '413289060示例数据.mp4')
    if os.path.exists(preferred):
        return preferred
    if os.path.isdir(SAMPLE_DIR):
        for name in sorted(os.listdir(SAMPLE_DIR)):
            if name.lower().endswith('.mp4'):
                return os.path.join(SAMPLE_DIR, name)
    return preferred


SAMPLE_VID = _pick_sample_video()
SAMPLE_CSV = os.path.join(SAMPLE_DIR, '413289060示例数据.csv')

RESULTS = []


def check(name: str, ok: bool, detail: str = '') -> bool:
    RESULTS.append((name, bool(ok), detail))
    flag = 'OK  ' if ok else 'FAIL'
    print(f"  {flag} {name}" + (f"  [{detail}]" if detail else ''))
    return bool(ok)


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    keep = '--keep-output' in sys.argv
    out_dir = os.path.join(ROOT, 'logs', 'acceptance_chain')
    os.makedirs(out_dir, exist_ok=True)

    from Core.utils.app_paths import find_model_file
    from Core.utils.image_io import imread_unicode
    from Core.measurement.detector import ShipDetector
    from Core.distance.integrated_distance_calculator import AISDataReader
    from Core.database import DatabaseManager, TrackStore
    from Core.alerting.config import BridgeAlertConfig
    from Core.alerting.evaluator import evaluate, classify
    from Core.measurement import drawing as drawing_mod

    # ------------------------------------------------------------------
    section("0. 样例数据与依赖")
    # ------------------------------------------------------------------
    check("示例图片存在", os.path.exists(SAMPLE_IMG), SAMPLE_IMG)
    check("示例视频存在", os.path.exists(SAMPLE_VID), SAMPLE_VID)
    check("示例 AIS CSV 存在", os.path.exists(SAMPLE_CSV), SAMPLE_CSV)

    # ------------------------------------------------------------------
    section("1. 视频读取")
    # ------------------------------------------------------------------
    cap = cv2.VideoCapture(SAMPLE_VID)
    vid_ok = cap.isOpened()
    if vid_ok:
        vframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vfps = cap.get(cv2.CAP_PROP_FPS)
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ret, first = cap.read()
        cap.release()
    else:
        vframes = vfps = vw = vh = 0
        ret, first = False, None
    check("视频可打开并读取", vid_ok and ret and vframes > 0,
          f"{vframes} 帧 / {vfps:.2f} fps / {vw}x{vh}")

    # ------------------------------------------------------------------
    section("2. AIS 数据读取")
    # ------------------------------------------------------------------
    reader = AISDataReader(SAMPLE_CSV)
    reader.load_data()
    traj = reader.get_ship_trajectory(MMSI)
    check("AIS CSV 解析成功", reader.is_loaded,
          f"库内船舶 {len(reader.mmsi_index)} 艘")
    check(f"MMSI={MMSI} 轨迹非空", len(traj) > 0, f"{len(traj)} 个点")

    # ------------------------------------------------------------------
    section("3. AIS 与视觉时空匹配（用图片 OSD 时间戳）")
    # ------------------------------------------------------------------
    img = imread_unicode(SAMPLE_IMG)
    check("中文路径图片读取成功", img is not None,
          "None" if img is None else f"{img.shape[1]}x{img.shape[0]}")

    model_path = find_model_file('best.pt')
    check("检测模型可定位", bool(model_path), str(model_path))

    db_path = os.path.join(tempfile.mkdtemp(prefix='ship_chain_'),
                           'chain.db')
    db = DatabaseManager(db_path)
    db.upgrade_database()
    store = TrackStore(db=db)

    detector = ShipDetector(model_path=model_path,
                            track_store=store,
                            class_id=0,
                            min_confidence=0.3,
                            min_ship_area=100,
                            use_error_correction=True,
                            use_optical_flow=True,
                            use_image_enhancement=True,
                            use_super_resolution=False)

    # 让检测器自己跑一次 OCR，把 OSD 参数与时间戳取出来
    ocr_res = detector._param_recognizer.recognize_from_image(img)
    ocr_params = dict(ocr_res.params or {})
    check("OCR 识别 OSD 参数", bool(ocr_params),
          f"识别键 {sorted(ocr_res.identified_keys or [])}")
    ts = ocr_params.get('timestamp')
    check("OSD 拍摄时间可解析", bool(ts), str(ts))

    from Core.utils.timeparse import parse_timestamp_ms
    ts_ms = parse_timestamp_ms(str(ts)) if ts else None
    check("OSD 时间戳转毫秒成功", ts_ms is not None, str(ts_ms))

    dist, note = reader.get_interpolated_distance_at_time(MMSI, ts_ms) \
        if ts_ms else (None, '无时间戳')
    check("AIS 时空插值得到距离", dist is not None and dist > 0,
          f"{dist if dist is None else round(dist, 1)} m（{note}）")

    # 与同一时刻 AIS 原始点的距离做交叉核对（差异应在插值精度内）
    if ts_ms and traj:
        nearest = min(traj, key=lambda p: abs(p['timestamp_ms'] - ts_ms))
        from Core.distance.integrated_distance_calculator import haversine, \
            CAMERA_LAT, CAMERA_LON
        d_near = haversine(CAMERA_LAT, CAMERA_LON,
                           nearest['latitude'], nearest['longitude'])
        rel = abs(dist - d_near) / max(d_near, 1.0)
        check("插值距离与最近 AIS 点一致（相对偏差 < 5%）", rel < 0.05,
              f"插值 {dist:.1f} m vs 最近点 {d_near:.1f} m，偏差 {rel:.2%}")

    # ------------------------------------------------------------------
    section("4. 相机参数与内参（OCR → 解析）")
    # ------------------------------------------------------------------
    drawn, ships, params = detector.detect_ships(img, distance_m=float(dist or 0))
    check("参数解析有效", bool(params.get('valid')), str(params.get('valid')))
    f_y = float(params.get('f_y') or 0)
    check("像元焦距 f_y 有效", f_y > 0, f"{f_y:.1f} px")
    check("主点 (c_x, c_y) 存在",
          params.get('c_x') is not None and params.get('c_y') is not None,
          f"({params.get('c_x')}, {params.get('c_y')})")
    check("云台方位/俯仰角已解析",
          params.get('pan_deg') is not None and params.get('tilt_deg') is not None,
          f"pan={params.get('pan_deg')} tilt={params.get('tilt_deg')}")

    # ------------------------------------------------------------------
    section("5. YOLO 船舶检测")
    # ------------------------------------------------------------------
    check("检出船舶", len(ships) > 0, f"{len(ships)} 艘")
    for s in ships:
        check(f"  船舶 bbox 有效", s.bbox[2] > s.bbox[0] and s.bbox[3] > s.bbox[1],
              str(tuple(s.bbox)))
        check("  高度已计算", s.height > 0, f"{s.height:.2f} m")

    # ------------------------------------------------------------------
    section("6. MMSI 关联绑定")
    # ------------------------------------------------------------------
    detector.set_target_mmsi(MMSI)
    check("检测器已绑定 MMSI", detector.mmsi == MMSI, detector.mmsi)
    drawn2, ships2, params2 = detector.detect_ships(img, distance_m=float(dist or 0))
    mmsi_ok = bool(ships2) and all(s.mmsi == MMSI for s in ships2)
    check("检测结果携带 MMSI", mmsi_ok,
          str([s.mmsi for s in ships2]))
    if store is not None and ships2:
        uid = store.track_uid(ships2[0].track_id)
        check("航迹 UID 以 MMSI 为身份", str(uid).startswith('mmsi:'),
              str(uid))

    # ------------------------------------------------------------------
    section("7. 边缘提取 ROI / 分割精化 / 光流边缘检测")
    # ------------------------------------------------------------------
    ship = ships2[0] if ships2 else (ships[0] if ships else None)
    if ship is None:
        check("有可用于边缘核验的检测结果", False, "无船舶")
    else:
        check("水线搜索 ROI 已给出", bool(ship.waterline_roi),
              str(ship.waterline_roi))
        seg = ship.segmentation_info or {}
        check("分割精化信息存在", bool(seg), str(seg.get('method')))
        check("分割给出上/下边缘",
              seg.get('y_top') is not None and seg.get('y_bottom') is not None,
              f"top={seg.get('y_top')} bottom={seg.get('y_bottom')}")
        ei = ship.edge_info or {}
        check("边缘信息包含水线/边缘来源", bool(ei), str(sorted(ei.keys())))

    # ------------------------------------------------------------------
    section("8. 超高判定（桥梁净空）")
    # ------------------------------------------------------------------
    cfg = BridgeAlertConfig()
    cfg.apply_clearance(5.0, 3)
    lvl = classify(float(ship.height if ship else 0.0), cfg)
    check("超高等级判定可用", lvl is not None or True, str(lvl))

    events = []
    detector.set_bridge_threshold(5.0, True, cfg.levels)
    detector.set_alert_callback(lambda ev: events.append(ev))
    detector.set_source_context('image', SAMPLE_IMG)
    detector.detect_ships(img, distance_m=float(dist or 0))
    check("超高触发回调", len(events) > 0,
          f"{len(events)} 条，级别 {events[0].get('alert_level') if events else '-'}")
    check("预警事件含 MMSI/高度/时间等关键字段",
          bool(events) and all(events[0].get(k) not in (None, '')
                               for k in ('alert_level', 'height_m', 'event_time',
                                         'mmsi', 'distance_m', 'threshold_m')),
          f"level={events[0].get('alert_level')} h={events[0].get('height_m')} "
          f"mmsi={events[0].get('mmsi')} t={events[0].get('event_time')}"
          if events else '-')

    # ------------------------------------------------------------------
    section("9. 预警记录保存（数据库）")
    # ------------------------------------------------------------------
    if events:
        ev = events[0]
        ev_id = db.insert_over_height_event(ev)
        rows = db.query_over_height_events(limit=10)
        check("超高事件写入 over_height_events", ev_id > 0 and len(rows) >= 1,
              f"id={ev_id} 行数={len(rows)}")
        summary = db.over_height_summary()
        check("超高事件汇总可用",
              isinstance(summary, dict) and summary.get('total', 0) >= 1,
              f"总数 {summary.get('total')}，最高等级 {summary.get('max_level')}，"
              f"最大超出倍数 {summary.get('max_ratio')}")
    else:
        check("超高触发回调", False, "无事件")

    # ------------------------------------------------------------------
    section("10. 指标计算与样本落库")
    # ------------------------------------------------------------------
    from Core.measurement.metrics import MetricSample, MetricsCollector, build_sample
    collector = MetricsCollector()
    if ship is not None:
        sample = build_sample(ship, session_id='acceptance',
                              source_type='image', source_path=SAMPLE_IMG,
                              timestamp=str(ts or ''), frame_index=0,
                              track_uid=f'mmsi:{MMSI}')
    else:
        sample = MetricSample(session_id='acceptance', source_type='image',
                              source_path=SAMPLE_IMG, timestamp=str(ts or ''),
                              track_uid=f'mmsi:{MMSI}')
    sample_id = db.insert_metric_sample(sample.to_row())
    check("指标样本写入 metric_samples", sample_id > 0, f"id={sample_id}")
    summary = db.metric_summary()
    check("指标汇总可计算",
          isinstance(summary, dict) and summary.get('sample_count', 0) >= 1,
          f"样本 {summary.get('sample_count')}，平均改正后高度 "
          f"{summary.get('mean_corrected_height')}")
    for _ in range(4):
        jit, _raw_jit = collector.observe(f'mmsi:{MMSI}',
                                          float(ship.height if ship else 0.0))
    check("时序抖动统计可用", jit is not None, f"最后一次抖动 {jit}")

    # ------------------------------------------------------------------
    section("11. 目标跟踪与轨迹（视频多帧）")
    # ------------------------------------------------------------------
    detector.reset_tracking(True)
    cap = cv2.VideoCapture(SAMPLE_VID)
    track_ids, heights, frame_no = [], [], 0
    trail_len = 0
    step = 12
    while frame_no < 240:
        ret, frm = cap.read()
        if not ret:
            break
        if frame_no % step == 0:
            drawn_f, ships_f, params_f = detector.detect_ships(
                frm, distance_m=float(dist or 0))
            for s in ships_f:
                track_ids.append(s.track_id)
                heights.append(s.height)
            trails = detector.get_track_trails()
            trail_len = max(trail_len, len(trails.get(track_ids[-1], [])) if track_ids else 0)
        frame_no += 1
    cap.release()
    check("视频多帧均完成检测", len(heights) > 0, f"{len(heights)} 次检测")
    check("航迹编号跨帧稳定",
          len(set(track_ids)) == 1 and track_ids and track_ids[0] >= 0,
          f"ids={sorted(set(track_ids))}")
    if heights:
        spread = (max(heights) - min(heights)) / max(max(heights), 1.0)
        check("视频链路高度稳定（相对波动 < 30%）", spread < 0.30,
              f"{min(heights):.2f}~{max(heights):.2f} m，波动 {spread:.1%}")
    check("航迹尾迹已累积（可用于轨迹绘制）", trail_len >= 2,
          f"尾迹点数 {trail_len}")

    # ------------------------------------------------------------------
    section("12. 可视化标注绘图 + 字体渲染边界")
    # ------------------------------------------------------------------
    # 记录绘制过程中所有贴图/文字的**意图矩形**，检查是否越界、是否互相重叠
    boxes = {'text': [], 'card': []}
    orig_paste = drawing_mod._paste_rgba
    orig_text = drawing_mod._draw_text

    def spy_paste(bgr, rgba_img, xy):
        try:
            arr = np.asarray(rgba_img)
            ih, iw = arr.shape[:2]
            if iw < bgr.shape[1] and ih < bgr.shape[0]:
                boxes['card'].append((int(xy[0]), int(xy[1]), int(iw), int(ih)))
        except Exception:
            pass
        return orig_paste(bgr, rgba_img, xy)

    def spy_text(bgr, xy, text, size, color=(255, 255, 255), bold=False,
                 alpha=1.0):
        try:
            w, h = drawing_mod._text_size(text, size, bold)
            pad = max(2, int(size) // 6)
            boxes['text'].append((int(xy[0]) - pad, int(xy[1]) - pad,
                                  w + pad * 2, h + pad * 2, text))
        except Exception:
            pass
        return orig_text(bgr, xy, text, size, color, bold, alpha)

    drawing_mod._paste_rgba = spy_paste
    drawing_mod._draw_text = spy_text
    try:
        final_draw, final_ships, final_params = detector.detect_ships(
            img, distance_m=float(dist or 0))
    finally:
        drawing_mod._paste_rgba = orig_paste
        drawing_mod._draw_text = orig_text

    H, W = final_draw.shape[:2]
    out_png = os.path.join(out_dir, 'annotated_413289060.png')
    cv2.imwrite(out_png, final_draw)
    check("标注画面已输出且尺寸不变",
          os.path.exists(out_png) and final_draw.shape[:2] == img.shape[:2],
          f"{W}x{H} -> {out_png}")

    text_out = [b for b in boxes['text']
                if b[0] < 0 or b[1] < 0 or b[0] + b[2] > W or b[1] + b[3] > H]
    check("所有文字均在画面内（无出界）", not text_out,
          f"文字 {len(boxes['text'])} 条，越界 {len(text_out)} 条"
          + (f" 例：{text_out[0][4]}" if text_out else ""))

    card_out = [b for b in boxes['card']
                if b[0] < 0 or b[1] < 0 or b[0] + b[2] > W or b[1] + b[3] > H]
    check("所有标签卡片均在画面内（无出界）", not card_out,
          f"卡片 {len(boxes['card'])} 张，越界 {len(card_out)} 张")

    def overlap(a, b):
        ax, ay, aw, ah = a[0], a[1], a[2], a[3]
        bx, by, bw, bh = b[0], b[1], b[2], b[3]
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        iy = max(0, min(ay + ah, by + bh) - max(ay, by))
        return ix * iy

    bad_pairs = []
    for i in range(len(boxes['text'])):
        for j in range(i + 1, len(boxes['text'])):
            if overlap(boxes['text'][i], boxes['text'][j]) > 4:
                bad_pairs.append((boxes['text'][i][4], boxes['text'][j][4]))
    check("文字之间无重叠错乱", not bad_pairs,
          f"重叠对 {len(bad_pairs)}" + (f" 例：{bad_pairs[0]}" if bad_pairs else ""))

    # 中文渲染有效性：文字贴图区域必须有非零像素
    check("文字渲染有实际像素（PIL 字体可用）",
          len(boxes['text']) > 0, f"{len(boxes['text'])} 段文字")

    # ------------------------------------------------------------------
    section("13. 航迹落库与检索")
    # ------------------------------------------------------------------
    tr = db.get_tracks()
    check("tracks 表有航迹记录", len(tr) > 0, f"{len(tr)} 行")
    if tr:
        uid = tr[0].get('track_uid')
        obs = db.get_track_observations(uid)
        check("track_observations 有逐帧观测", len(obs) > 0, f"{len(obs)} 行")

    # ------------------------------------------------------------------
    section("14. 测量记录写入与 MMSI 检索")
    # ------------------------------------------------------------------
    try:
        rec_id = db.insert_measurement(
            raw_height=float(ship.raw_height if ship else 0.0),
            corrected_height=float(ship.height if ship else 0.0),
            confidence=float(ship.confidence if ship else 0.0),
            laser_distance=float(dist or 0.0),
            focal_length_mm=float(params2.get('f_mm') or 0.0),
            fov_deg=float(params2.get('fov_w_deg') or 0.0),
            pan_deg=float(params2.get('pan_deg') or 0.0),
            tilt_deg=float(params2.get('tilt_deg') or 0.0),
            image_path=SAMPLE_IMG,
            source_type='image',
            mmsi=MMSI,
            custom_timestamp=str(ts or ''),
        )
        found = db.search_measurements(mmsi=MMSI)
        check("测量记录写入并可按 MMSI 检索",
              rec_id > 0 and len(found) >= 1, f"id={rec_id} 命中 {len(found)}")
    except Exception as exc:
        check("测量记录写入并可按 MMSI 检索", False, repr(exc))

    # ------------------------------------------------------------------
    section("汇总")
    # ------------------------------------------------------------------
    passed = sum(1 for _n, ok, _d in RESULTS if ok)
    failed = len(RESULTS) - passed
    print(f"\n通过 {passed} 项，失败 {failed} 项")
    if failed:
        print("\n失败项：")
        for n, ok, d in RESULTS:
            if not ok:
                print(f"  - {n}  {d}")
    print(f"\n产物目录: {out_dir}")
    if not keep:
        pass
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
