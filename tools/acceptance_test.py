# tools/acceptance_test.py
"""
企业级验收测试套件（独立运行，不依赖 pytest）

用法：
    python tools/acceptance_test.py            # 全部用例
    python tools/acceptance_test.py OCR        # 只跑名称含 OCR 的用例
    python tools/acceptance_test.py --no-ui    # 跳过 UI 用例

覆盖范围（对应交底书 A~F 步骤 + 工程规范）：
    A 项目结构与代码组织      B OCR 解析单元     C OCR 真实引擎集成
    D 目标检测与测高          E 多目标跟踪       F 数据库与航迹
    G 距离源 / AIS / 硬件     H 几何与终式      I UI 冒烟
    J 工程规范（编译/依赖/打包）
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import tempfile
import traceback
from contextlib import redirect_stdout
from datetime import datetime

# 让脚本可以直接从仓库根目录运行
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Windows 控制台默认 GBK，这里统一切到 UTF-8，避免中文/符号输出报错
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PASSED = 0
FAILED = 0
FAILED_ITEMS = []
_SECTION = ""


# ----------------------------------------------------------------------
# 迷你测试框架
# ----------------------------------------------------------------------
def section(title: str) -> None:
    global _SECTION
    _SECTION = title
    print("\n" + "=" * 68)
    print(f"  {title}")
    print("=" * 68)


def check(name: str, fn) -> bool:
    """执行一条用例；返回 True 表示通过"""
    global PASSED, FAILED
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            detail = fn()
        PASSED += 1
        extra = f"  [{detail}]" if detail else ""
        print(f"  PASS  {name}{extra}")
        return True
    except AssertionError as exc:
        FAILED += 1
        FAILED_ITEMS.append((_SECTION, name, str(exc)))
        print(f"  FAIL  {name}\n          -> {exc}")
        return False
    except Exception as exc:  # noqa: BLE001
        FAILED += 1
        FAILED_ITEMS.append((_SECTION, name, f"{type(exc).__name__}: {exc}"))
        print(f"  ERROR {name}\n          -> {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=3)
        return False


def expect(cond, msg):
    if not cond:
        raise AssertionError(msg)


# ----------------------------------------------------------------------
# 公共资源
# ----------------------------------------------------------------------
def sample_image() -> str:
    return os.path.join(ROOT, "test_example_data", "413289060示例数据.jpg")


def sample_video() -> str:
    """
    挑一个真实存在的示例视频。

    示例视频被拆分/改名过（现存的是「…示例数据片段1/2.mp4」），
    写死文件名会让所有视频相关用例假失败。
    """
    base = os.path.join(ROOT, "test_example_data")
    preferred = os.path.join(base, "413289060示例数据.mp4")
    if os.path.exists(preferred):
        return preferred
    if os.path.isdir(base):
        for name in sorted(os.listdir(base)):
            if name.lower().endswith(".mp4"):
                return os.path.join(base, name)
    return preferred


def sample_ais_csv() -> str:
    return os.path.join(ROOT, "test_example_data", "413289060示例数据.csv")


def trained_weights() -> str:
    """优先取 models/ 目录下的自训练权重（best.pt 优先），其次回退到预训练权重"""
    from Core.utils.app_paths import list_model_files
    models = list_model_files()
    if models:
        return models[0][1]
    return ""


# ----------------------------------------------------------------------
# A. 项目结构与代码组织
# ----------------------------------------------------------------------
def run_structure():
    section("A. 项目结构与代码组织")

    def a1_no_flat_modules():
        import glob
        # Core 根目录只允许保留包入口 __init__.py
        flat = [p for p in glob.glob(os.path.join(ROOT, "Core", "*.py"))
                if os.path.basename(p) != "__init__.py"]
        expect(not flat, f"Core 根目录仍存在扁平模块: {[os.path.basename(p) for p in flat]}")
        return f"{len(flat)} 个扁平模块"

    def a2_subpackages_importable():
        import importlib
        pkgs = ["Core.ocr", "Core.camera", "Core.measurement", "Core.correction",
                "Core.database", "Core.tracking", "Core.hardware", "Core.distance",
                "Core.enhancement", "Core.segmentation", "Core.superresolution",
                "Core.waterline", "Core.utils", "Core.main"]
        for name in pkgs:
            importlib.import_module(name)
        expect(len(pkgs) == 14, "子包数量不符")
        return f"{len(pkgs)} 个子包"

    def a3_ocr_concentrated():
        """OCR 相关代码必须集中在 Core/ocr，且全项目只有一处实现"""
        ocr_dir = os.path.join(ROOT, "Core", "ocr")
        expect(os.path.isdir(ocr_dir), "缺少 Core/ocr 目录")
        files = sorted(f for f in os.listdir(ocr_dir) if f.endswith(".py"))
        for required in ("types.py", "paths.py", "backend.py", "parser.py", "recognizer.py", "__init__.py"):
            expect(required in files, f"Core/ocr 缺少 {required}")
        # 旧的单体文件不应残留
        expect(not os.path.exists(os.path.join(ocr_dir, "image_param_recognizer.py")),
               "旧的单体 OCR 文件仍在")
        # 其它目录不得再出现 OCR 解析实现
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, "Core")):
            if os.path.basename(dirpath) == "ocr" or "__pycache__" in dirpath:
                continue
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                with open(p, encoding="utf-8", errors="ignore") as fh:
                    text = fh.read()
                expect("class OSDParamParser" not in text,
                       f"OSDParamParser 在 {p} 中重复实现")
                expect("class OCREngine" not in text,
                       f"OCREngine 在 {p} 中重复实现")
        return f"{len(files)} 个模块"

    def a4_no_stale_deps():
        """不得再有 qt_material 依赖与占位 shim"""
        hits = []
        for dirpath, dirnames, filenames in os.walk(ROOT):
            # 跳过缓存、版本库、工具目录（.claude 下是 git worktree 副本，不是产品源码）
            dirnames[:] = [d for d in dirnames
                           if d not in ("__pycache__", "ultralytics-8.3.163", "packaging")
                           and not d.startswith(".")]
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                if os.path.abspath(p) == os.path.abspath(__file__):
                    continue    # 本文件包含这些词作为测试样本
                with open(p, encoding="utf-8", errors="ignore") as fh:
                    text = fh.read()
                # 只检测真实的代码引用（注释里的说明文字不算）
                code_lines = [ln for ln in text.splitlines()
                              if not ln.strip().startswith("#")]
                code = "\n".join(code_lines)
                if "qt_material" in code or "make_compat_shims" in code:
                    hits.append(os.path.relpath(p, ROOT))
        expect(not hits, f"仍有遗留依赖/脚本: {hits}")
        return "无遗留"

    def a5_requirements_split():
        req_dir = os.path.join(ROOT, "requirements")
        expect(os.path.isdir(req_dir), "缺少 requirements/ 目录")
        files = sorted(os.listdir(req_dir))
        expect(len(files) >= 2, "requirements 未按用途拆分")
        return ", ".join(files)

    def a6_no_misleading_ocr_comment():
        """注释中不得再出现 '本项目不使用OCR' 之类的不实描述"""
        bad_words = ("本项目不使用OCR", "项目不使用OCR", "不使用 OCR 识别", "暂未使用OCR")
        hits = []
        for base in ("Core", "UI", "tools", "training", "tests"):
            for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, base)):
                dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                for fn in filenames:
                    if not fn.endswith((".py", ".md")):
                        continue
                    p = os.path.join(dirpath, fn)
                    with open(p, encoding="utf-8", errors="ignore") as fh:
                        text = fh.read()
                    if os.path.abspath(p) == os.path.abspath(__file__):
                        continue    # 本文件包含这些词作为测试样本
                    for w in bad_words:
                        if w in text:
                            hits.append(f"{os.path.relpath(p, ROOT)}: {w}")
        expect(not hits, f"存在不实注释: {hits}")
        return "注释准确"

    check("A1 Core 根目录无扁平模块", a1_no_flat_modules)
    check("A2 全部子包可导入", a2_subpackages_importable)
    check("A3 OCR 实现集中于 Core/ocr 且无重复", a3_ocr_concentrated)
    check("A4 无 qt_material / 占位 shim 残留", a4_no_stale_deps)
    check("A5 requirements 按用途拆分", a5_requirements_split)
    check("A6 注释无 '不使用OCR' 之类不实描述", a6_no_misleading_ocr_comment)


# ----------------------------------------------------------------------
# B. OCR 解析单元测试（纯正则，不依赖引擎）
# ----------------------------------------------------------------------
def run_ocr_unit():
    section("B. OCR 文本解析单元测试（纯正则）")

    def b1_parser_standalone():
        from Core.ocr.parser import OSDParamParser
        expect("rapidocr" not in sys.modules and "paddleocr" not in sys.modules,
               "解析器不应引入 OCR 引擎依赖")
        return OSDParamParser.__name__

    def b2_timestamp():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        ts = p.extract_timestamp("2026-03-25 16:14:31")
        expect(ts == "2026-03-25 16:14:31", f"时间戳解析错误: {ts}")
        return ts

    def b3_focal_keyword_first():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        v = p.extract_focal_length("焦距:307.840 mm")
        expect(v is not None and abs(v - 307.84) < 1e-6, f"焦距解析错误: {v}")
        return f"f={v}mm"

    def b4_pan_tilt_pair():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        pan, tilt = p.extract_ptz_pair("云台:-0.640/1.0")
        expect(pan is not None and abs(pan + 0.64) < 1e-6, f"水平角错误: {pan}")
        expect(tilt is not None and abs(tilt - 1.0) < 1e-6, f"俯仰角错误: {tilt}")
        return f"pan={pan} tilt={tilt}"

    def b5_zoom_not_mistaken_for_ptz():
        """放大倍数 7.73/10.00 不能被当成云台角"""
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        text = "放大倍数:7.73/10.00 x 1.0 云台:-0.640/1.0"
        pan, tilt = p.extract_ptz_pair(text)
        expect(pan is not None and abs(pan + 0.64) < 1e-6, f"水平角被变倍串扰: {pan}")
        expect(tilt is not None and abs(tilt - 1.0) < 1e-6, f"俯仰角被变倍串扰: {tilt}")
        zr, zc, zm = p.extract_zoom_info(text)
        expect(abs(zc - 7.73) < 1e-6 and abs(zm - 10.0) < 1e-6, f"变倍解析错误: {zc}/{zm}")
        return f"pan={pan} zoom={zc}/{zm}"

    def b6_fov():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        v = p.extract_fov_deg("视场角度:13.72")
        expect(v is not None and abs(v - 13.72) < 1e-6, f"视场角错误: {v}")
        return f"fov={v}°"

    def b7_laser_distance():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        v = p.extract_laser_distance("激光测距:1200m")
        expect(v is not None and abs(v - 1200) < 1e-6, f"距离错误: {v}")
        v2 = p.extract_laser_distance("激光测距:1.5km")
        expect(v2 is not None and abs(v2 - 1500) < 1e-6, f"km 换算错误: {v2}")
        return f"{v}m / {v2}m"

    def b8_normalize():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        out = p.normalize_text("云台：－０．６４０／１．０　　焦距：３０７．８４０ｍｍ")
        expect("：" not in out, "全角冒号未归一化")
        expect("mm" in out, "单位未归一化")
        return "归一化正常"

    def b9_parse_full():
        from Core.ocr.parser import OSDParamParser
        p = OSDParamParser()
        text = ("2026-03-25 16:14:31\n焦距:307.840 mm\n视场角度:13.72\n"
                "云台:-0.640/1.0\n放大倍数:2.50/83.33 x 1.0")
        res = p.parse(text, img_shape=(720, 1280))
        for key in ("timestamp", "f_mm", "fov_deg", "pan_deg", "tilt_deg", "zoom_ratio"):
            expect(res.get(key) is not None, f"缺少参数 {key}")
        expect(res["W_img"] == 1280 and res["H_img"] == 720, "图像尺寸未写入结果")
        return f"{len(res['identified_params'])} 项参数"

    check("B1 解析器无引擎依赖", b1_parser_standalone)
    check("B2 时间戳解析", b2_timestamp)
    check("B3 焦距按关键字优先解析", b3_focal_keyword_first)
    check("B4 云台复合角解析", b4_pan_tilt_pair)
    check("B5 变倍不串扰云台角", b5_zoom_not_mistaken_for_ptz)
    check("B6 视场角解析", b6_fov)
    check("B7 激光距离解析(m/km)", b7_laser_distance)
    check("B8 文本归一化", b8_normalize)
    check("B9 整段 OSD 解析", b9_parse_full)


# ----------------------------------------------------------------------
# C. OCR 真实引擎集成
# ----------------------------------------------------------------------
def run_ocr_integration():
    section("C. OCR 真实引擎集成（离线样例图）")

    engine_box = {}

    def c1_engine_init():
        from Core.ocr.backend import OCREngine
        eng = OCREngine()
        eng.warmup()
        name = getattr(eng, "actual_backend", None)
        name = getattr(name, "value", name)
        expect(name not in (None, "", "none"),
               f"OCR 引擎未初始化成功 (backend={name})")
        engine_box["eng"] = eng
        return f"backend={name}"

    def c2_real_image_params():
        import cv2
        from Core.ocr.recognizer import ImageParamRecognizer
        rec = ImageParamRecognizer(debug=True)
        img = cv2.imread(sample_image())
        expect(img is not None, "样例图片无法读取")
        result = rec.recognize_from_image(img)
        engine_box["result"] = result
        expect(result is not None, "OCR 无返回")
        expect(len(result.identified_keys) >= 4,
               f"识别到的参数太少: {result.identified_keys}")
        return f"{len(result.identified_keys)} 项: {','.join(result.identified_keys)}"

    def c3_params_valid():
        result = engine_box.get("result")
        expect(result is not None, "缺少 C2 结果")
        p = result.params
        if p.get("timestamp"):
            expect(len(p["timestamp"]) >= 8, f"时间戳格式异常: {p['timestamp']}")
        if p.get("f_mm") is not None:
            expect(1.0 <= p["f_mm"] <= 2000.0, f"焦距超出合理范围: {p['f_mm']}")
        if p.get("fov_deg") is not None:
            expect(0.1 <= p["fov_deg"] <= 180.0, f"视场角超出合理范围: {p['fov_deg']}")
        if p.get("pan_deg") is not None:
            expect(-360.0 <= p["pan_deg"] <= 360.0, f"水平角超范围: {p['pan_deg']}")
        if p.get("tilt_deg") is not None:
            expect(-90.0 <= p["tilt_deg"] <= 90.0, f"俯仰角超范围: {p['tilt_deg']}")
        return f"timestamp={p.get('timestamp')} f={p.get('f_mm')} fov={p.get('fov_deg')}"

    def c4_debug_images():
        result = engine_box.get("result")
        expect(result is not None, "缺少 C2 结果")
        expect(len(result.debug_images) > 0, "没有产出调试图")
        return f"{len(result.debug_images)} 张调试图"

    check("C1 OCR 引擎初始化(离线)", c1_engine_init)
    check("C2 样例图 OCR 提取参数", c2_real_image_params)
    check("C3 OCR 参数数值合理性", c3_params_valid)
    check("C4 调试图输出", c4_debug_images)


# ----------------------------------------------------------------------
# D. 目标检测与测高
# ----------------------------------------------------------------------
def run_detection():
    section("D. 目标检测与高度计算")

    det_box = {}

    def d1_load_model():
        from Core.measurement.detector import ShipDetector
        w = trained_weights()
        expect(bool(w), "找不到模型权重")
        det = ShipDetector(model_path=w, min_confidence=0.25)
        det_box["det"] = det
        return os.path.basename(w)

    def d2_detect():
        import cv2
        det = det_box["det"]
        img = cv2.imread(sample_image())
        expect(img is not None, "样例图片无法读取")
        out, ships, params = det.detect_ships(img, distance_m=1500.0)
        det_box["ships"] = ships
        det_box["params"] = params
        expect(len(ships) >= 1, "未检测到船舶")
        return f"{len(ships)} 个目标"

    def d3_height_positive():
        ships = det_box.get("ships") or []
        expect(ships, "缺少检测结果")
        for s in ships:
            expect(s.height > 0, f"高度非正: {s.height}")
        return ", ".join(f"#{i+1} {s.height:.2f}m" for i, s in enumerate(ships))

    def d4_error_analysis():
        ships = det_box.get("ships") or []
        expect(ships, "缺少检测结果")
        s = ships[0]
        ea = getattr(s, "error_analysis", None)
        expect(ea, "缺少 error_analysis")
        for key in ("e1_edge", "e2_attitude", "e_total", "final_formula"):
            expect(key in ea, f"error_analysis 缺少 {key}")
        expect("d / f" in ea["final_formula"], f"终式表述异常: {ea['final_formula']}")
        return ea["final_formula"]

    def d5_manual_params_override():
        """手动参数应覆盖 OCR/默认值，且 FOV 可反算内参"""
        det = det_box["det"]
        params = det._merge_manual_params({"W_img": 1920, "H_img": 1080},
                                          {"fov_w_deg": 13.0})
        expect(params.get("f_y"), "未由 FOV 反算出内参")
        expect(params["K"].shape == (3, 3), "内参矩阵形状错误")
        return f"f_y={params['f_y']:.1f}"

    check("D1 加载训练权重", d1_load_model)
    check("D2 样例图检测", d2_detect)
    check("D3 高度计算为正", d3_height_positive)
    check("D4 误差改正 e1/e2/e3 贯通", d4_error_analysis)
    check("D5 手动参数覆盖与 FOV 反算", d5_manual_params_override)


# ----------------------------------------------------------------------
# E. 多目标跟踪
# ----------------------------------------------------------------------
def run_tracking():
    section("E. 多目标跟踪（Kalman + 匈牙利匹配）")

    def e1_single_target_identity():
        from Core.tracking.tracker import ShipTracker
        tr = ShipTracker(min_hits=2)
        for i in range(5):
            tr.update([{"bbox": (100 + i * 3, 200 + i * 2, 400 + i * 3, 600 + i * 2),
                        "confidence": 0.9, "height": 50.0}], frame_index=i)
        tracks = tr.active_tracks
        expect(len(tracks) == 1, f"应只有 1 条航迹，实际 {len(tracks)}")
        status = getattr(tracks[0].status, "value", tracks[0].status)
        expect(str(status).upper() == "CONFIRMED", f"状态应为 CONFIRMED: {tracks[0].status}")
        expect(tracks[0].track_id == 1, "航迹编号异常")
        return f"id={tracks[0].track_id} status={tracks[0].status}"

    def e2_hungarian_id_switch():
        """两个目标交换位置时，编号不应互换（数据关联正确）"""
        from Core.tracking.tracker import ShipTracker
        tr = ShipTracker(min_hits=1, iou_threshold=0.2)
        a = (100, 100, 200, 300)
        b = (400, 100, 500, 300)
        tr.update([{"bbox": a, "confidence": .9, "height": 10},
                   {"bbox": b, "confidence": .9, "height": 20}], frame_index=0)
        ids = sorted(t.track_id for t in tr.active_tracks)
        expect(len(ids) == 2, f"应有 2 条航迹: {ids}")
        # 交换位置
        tr.update([{"bbox": b, "confidence": .9, "height": 20},
                   {"bbox": a, "confidence": .9, "height": 10}], frame_index=1)
        tracks = {t.track_id: t for t in tr.active_tracks}
        by_box = {}
        for t in tracks.values():
            by_box[int(t.bbox[0])] = t
        left = by_box.get(100)
        right = by_box.get(400)
        expect(left is not None and right is not None, "跟踪丢失目标")
        expect(left.height == 10 and right.height == 20,
               f"目标身份互换: left={left.height} right={right.height}")
        return f"id{left.track_id}↔左, id{right.track_id}↔右"

    def e3_kalman_prediction():
        from Core.tracking.kalman import BBoxKalmanFilter
        box = (100, 100, 200, 300)
        kf = BBoxKalmanFilter(box)
        for _ in range(10):
            kf.predict()          # 帧间预测（跟踪器的调用顺序）
            kf.update(box)
            box = (box[0] + 5, box[1] + 5, box[2] + 5, box[3] + 5)
        pred = kf.predict()
        expect(pred is not None, "卡尔曼预测无输出")
        expect(abs(float(pred[0]) - (box[0] + 5)) <= 6,
               f"匀速运动下预测偏差过大: 观测 {box[0]}, 预测 {pred[0]}")
        return f"pred_x={float(pred[0]):.1f} (观测 {box[0]})"

    def e4_height_ema():
        """
        高度 EMA 时序平滑

        约定：EMA **只在 apply_heights() 里做一次**（跟踪与测高分两阶段，
        高度是测高之后才有的）。若在 update() 里也做一次，恒定高度会被
        重复平滑成真值的 0.714 倍（系统性偏低约 29%）。
        """
        from Core.tracking.tracker import ShipTracker
        tr = ShipTracker(min_hits=1, height_ema_alpha=0.6)
        tr.update([{"bbox": (0, 0, 10, 10), "confidence": .9}], frame_index=0)
        tr.apply_heights({1: 100.0}, {1: 100.0})
        tr.update([{"bbox": (0, 0, 10, 10), "confidence": .9}], frame_index=1)
        tr.apply_heights({1: 200.0}, {1: 200.0})
        track = tr.active_tracks[0]
        h = track.smoothed_height
        expect(100.0 < h < 200.0, f"EMA 未生效: {h}")
        expect(abs(h - (100 * 0.4 + 200 * 0.6)) < 1e-6, f"EMA 系数不符: {h}")
        expect(track.height == 200.0, f"原始高度应保留最新测量值: {track.height}")

        # 恒定高度不得被平滑出偏差（回归检查）
        tr2 = ShipTracker(min_hits=1, height_ema_alpha=0.6)
        for i in range(20):
            tr2.update([{"bbox": (0, 0, 10, 10), "confidence": .9}], frame_index=i)
            tr2.apply_heights({1: 100.0}, {1: 100.0})
        expect(abs(tr2.active_tracks[0].smoothed_height - 100.0) < 1e-6,
               f"恒定高度被平滑出偏差: {tr2.active_tracks[0].smoothed_height}")
        return f"EMA={h:.1f} 最新={track.height:.1f}"

    def e5_mahalanobis_gating():
        from Core.tracking.tracker import ShipTracker
        tr = ShipTracker(min_hits=1, use_mahalanobis=True)
        tr.update([{"bbox": (0, 0, 50, 50), "confidence": .9, "height": 10}], frame_index=0)
        # 极端跳变应被门控掉（不更新历史框）
        tr.update([{"bbox": (900, 900, 950, 950), "confidence": .9, "height": 10}], frame_index=1)
        tracks = tr.active_tracks
        expect(len(tracks) >= 1, "航迹被完全丢弃")
        return f"tracks={len(tracks)}"

    check("E1 单目标航迹保持与确认", e1_single_target_identity)
    check("E2 匈牙利匹配保持目标身份", e2_hungarian_id_switch)
    check("E3 卡尔曼速度预测", e3_kalman_prediction)
    check("E4 高度 EMA 平滑(λ=0.6)", e4_height_ema)
    check("E5 马氏距离门控", e5_mahalanobis_gating)


# ----------------------------------------------------------------------
# F. 数据库与航迹
# ----------------------------------------------------------------------
def run_database():
    section("F. 数据库与航迹落库")

    db_box = {}

    def f1_insert_query():
        from Core.database import DatabaseManager
        tmp = os.path.join(tempfile.mkdtemp(prefix="ship_acc_"), "acc.db")
        db = DatabaseManager(db_path=tmp)
        db_box["db"] = db
        db_box["path"] = tmp
        rid = db.insert_measurement(raw_height=70.0, corrected_height=71.5, confidence=0.9,
                                    laser_distance=1500.0, focal_length_mm=307.84,
                                    fov_deg=13.72, pan_deg=-0.64, tilt_deg=1.0,
                                    image_path="a.jpg", source_type="image",
                                    mmsi="413341950", custom_timestamp="2026-03-25 16:14:31")
        expect(rid > 0, "插入未返回主键")
        rows = db.search_measurements(start_time="2026-03-25 00:00:00",
                                      end_time="2026-03-26 00:00:00")
        expect(len(rows) == 1, f"查询结果数不对: {len(rows)}")
        expect(abs(float(rows[0]["corrected_height"]) - 71.5) < 1e-6, "改正高度字段不符")
        return f"id={rid}"

    def f2_filters():
        db = db_box["db"]
        db.insert_measurement(raw_height=10.0, corrected_height=11.0, confidence=0.5,
                              laser_distance=100.0, focal_length_mm=50.0, fov_deg=30.0,
                              pan_deg=0.0, tilt_deg=0.0, source_type="video")
        rows = db.search_measurements(source_type="video")
        expect(len(rows) == 1 and rows[0]["source_type"] == "video", "来源筛选失败")
        rows = db.search_measurements(min_height=50.0)
        expect(len(rows) == 1, f"高度筛选失败: {len(rows)}")
        rows = db.search_measurements(max_height=20.0)
        expect(len(rows) == 1, f"最大高度筛选失败: {len(rows)}")
        return "时间/高度/来源筛选均正常"

    def f3_delete():
        db = db_box["db"]
        before = len(db.get_all_measurements(limit=100))
        db.insert_measurement(raw_height=1.0, corrected_height=1.0, confidence=0.1,
                              laser_distance=1.0, focal_length_mm=1.0, fov_deg=1.0,
                              pan_deg=0.0, tilt_deg=0.0)
        mid = len(db.get_all_measurements(limit=100))
        expect(mid == before + 1, "插入未生效")
        db.delete_measurements_by_time_range("2000-01-01 00:00:00", "2000-01-02 00:00:00")
        expect(len(db.get_all_measurements(limit=100)) == mid, "按时间范围删除误删数据")
        return "删除范围正确"

    def f4_track_crud():
        db = db_box["db"]
        uid = "acc_session:7"
        db.upsert_track(track_uid=uid, track_id=7, session_id="acc_session",
                        status="confirmed", timestamp="2026-03-25 16:14:31",
                        first_seen="2026-03-25 16:14:30", frame_count=3,
                        detection_count=3, avg_height=42.0, avg_raw_height=41.0,
                        avg_confidence=0.9, avg_distance=1500.0)
        db.insert_track_observation(track_uid=uid, frame_index=1,
                                    timestamp="2026-03-25 16:14:32",
                                    bbox=(1, 2, 3, 4), confidence=0.9,
                                    height=42.0, distance=1500.0)
        obs = db.get_track_observations(track_uid=uid)
        expect(len(obs) >= 1, f"航迹观测未落库: {len(obs)}")
        tr = db.get_track(uid)
        expect(tr is not None, "航迹查询为空")
        n = db.delete_tracks_by_session("acc_session")
        expect(n >= 1, f"航迹会话删除失败: {n}")
        return f"uid={uid} obs={len(obs)}"

    def f5_distance_sources():
        db = db_box["db"]
        from Core.database.manager import DistanceSource
        db.set_distance_source(DistanceSource.MANUAL)
        expect(abs(db.get_distance({"laser_distance": 1234.0}) - 1234.0) < 1e-6, "手动距离源失败")
        db.set_distance_source("ocr")
        expect(abs(db.get_distance({"laser_distance": 800.0}) - 800.0) < 1e-6, "OCR 距离源失败")
        db.set_distance_source("ais")
        expect(db.get_distance({}) == 0.0, "未注入 AIS 时应返回 0")
        db.set_distance_source("manual")
        return "manual/ocr/ais 切换正常"

    def f6_ais_reader():
        db = db_box["db"]
        from Core.distance.integrated_distance_calculator import AISDataReader
        reader = AISDataReader(sample_ais_csv())
        db.set_ais_reader(reader)
        db.set_distance_source("ais")
        reader.load_data()
        rows = reader.mmsi_index
        expect(len(rows) > 0, "AIS CSV 未加载出轨迹")
        valid = [m for m in rows.keys() if m and m != "0"]
        expect(valid, "AIS CSV 中没有有效 MMSI")
        mmsi = sorted(valid)[0]
        ts = rows[mmsi][0]["timestamp_ms"]
        from Core.database.manager import DatabaseManager  # noqa: F401
        ts_str = rows[mmsi][0]["datetime_str"]
        dist = db.get_distance({"mmsi": mmsi, "timestamp": ts_str})
        expect(dist > 0, f"AIS 距离计算失败: {dist}")
        db.set_distance_source("manual")
        return f"MMSI {mmsi} 距离 {dist:.0f}m"

    def f7_csv_export():
        db = db_box["db"]
        rows = db.get_all_measurements(limit=1000)
        expect(rows, "没有数据可导出")
        path = os.path.join(os.path.dirname(db_box["path"]), "export.csv")
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        expect(os.path.getsize(path) > 0, "导出 CSV 为空")
        return f"{len(rows)} 行"

    check("F1 测量记录写入与查询", f1_insert_query)
    check("F2 多条件筛选", f2_filters)
    check("F3 按时间范围删除", f3_delete)
    check("F4 航迹与观测落库", f4_track_crud)
    check("F5 距离数据源切换", f5_distance_sources)
    check("F6 AIS 读取器注入与测距", f6_ais_reader)
    check("F7 CSV 导出", f7_csv_export)


# ----------------------------------------------------------------------
# G. 硬件接口（模拟模式）
# ----------------------------------------------------------------------
def run_hardware():
    section("G. 硬件接口（模拟模式）")

    def g1_laser():
        from Core.hardware.hardware_interface import (HardwareManager, HardwareType)
        hm = HardwareManager()
        hm.enable_hardware(HardwareType.LASER_RANGEFINDER, True)
        ok = hm.connect_hardware(HardwareType.LASER_RANGEFINDER, interface_type="simulated")
        expect(ok, "模拟激光测距连接失败")
        d = hm.get_laser_distance()
        expect(d is not None and d > 0, f"模拟距离无效: {d}")
        hm.disconnect_all()
        return f"距离={d:.1f}m"

    def g2_ptz():
        from Core.hardware.hardware_interface import (HardwareManager, HardwareType)
        hm = HardwareManager()
        hm.enable_hardware(HardwareType.PTZ_CONTROLLER, True)
        hm.connect_hardware(HardwareType.PTZ_CONTROLLER, interface_type="simulated")
        pan, tilt = hm.get_ptz_angles()
        expect(pan is not None and tilt is not None, f"云台角无效: {pan},{tilt}")
        hm.disconnect_all()
        return f"pan={pan:.2f} tilt={tilt:.2f}"

    def g3_camera():
        from Core.hardware.hardware_interface import (HardwareManager, HardwareType)
        hm = HardwareManager()
        hm.enable_hardware(HardwareType.CAMERA, True)
        hm.connect_hardware(HardwareType.CAMERA, interface_type="simulated")
        params = hm.get_camera_params()
        expect(isinstance(params, dict) and params, f"相机参数为空: {params}")
        hm.disconnect_all()
        return f"{len(params)} 项参数"

    def g4_detector_serial_source():
        """检测器的 serial/network 距离源应真正走硬件接口"""
        from Core.measurement.detector import ShipDetector
        from Core.hardware.hardware_interface import (HardwareType, get_hardware_manager)
        det = ShipDetector(model_path=trained_weights(), min_confidence=0.3)
        det.set_laser_distance_source("serial")
        hm = get_hardware_manager()      # 与检测器使用同一个全局实例
        hm.enable_hardware(HardwareType.LASER_RANGEFINDER, True)
        hm.connect_hardware(HardwareType.LASER_RANGEFINDER, interface_type="simulated")
        try:
            value = det.get_laser_distance(None, {})
            expect(value is not None and value > 0, f"serial 距离源无效: {value}")
        finally:
            hm.disconnect_all()
        return f"serial={value:.1f}m"

    def g5_status_report():
        from Core.hardware.hardware_interface import HardwareManager
        hm = HardwareManager()
        status = hm.get_hardware_status()
        expect(isinstance(status, dict) and status, "硬件状态为空")
        return f"{len(status)} 类硬件"

    check("G1 模拟激光测距", g1_laser)
    check("G2 模拟云台角度", g2_ptz)
    check("G3 模拟相机参数", g3_camera)
    check("G4 检测器 serial 距离源接通硬件", g4_detector_serial_source)
    check("G5 硬件状态查询", g5_status_report)


# ----------------------------------------------------------------------
# H. 几何与终式
# ----------------------------------------------------------------------
def run_geometry():
    section("H. 几何模型与终式")

    def h1_pinhole_height():
        from Core.measurement.geometry import PinholeHeightModel
        m = PinholeHeightModel({"f_y": 8000.0, "c_y": 540.0, "used_distance": 1500.0})
        expect(m.is_valid, "针孔模型参数无效")
        # H = h · d / f
        expect(abs(m.metric_height(100.0) - 100.0 * 1500.0 / 8000.0) < 1e-6, "测高公式不符")
        expect(abs(m.metric_height(100.0) - 18.75) < 1e-6, "测高数值错误")
        return f"100px -> {m.metric_height(100.0):.2f}m"

    def h2_coordinate_roundtrip():
        from Core.measurement.geometry import wcs_to_ccs, ccs_to_ics, ics_to_pcs, pcs_to_ics
        p = np.array([10.0, 20.0, 30.0])
        pp = (960.0, 540.0)
        ccs = wcs_to_ccs(p)
        ics = ccs_to_ics(ccs, focal_px=8000.0, principal_point=pp)
        pcs = ics_to_pcs(ics, focal_px=8000.0, principal_point=pp)
        back = pcs_to_ics(pcs, focal_px=8000.0, principal_point=pp)
        expect(np.allclose(ics, back, atol=1e-6), f"坐标系往返不一致: {ics} vs {back}")
        return "WCS↔ICS↔PCS 往返一致"

    def h3_final_formula():
        from Core.measurement.geometry import PinholeHeightModel
        raw = PinholeHeightModel.final_height(100.0, distance=1500.0, focal_px=8000.0)
        expect(abs(raw - 18.75) < 1e-6, f"终式原始值错误: {raw}")
        corrected = PinholeHeightModel.final_height(100.0, e1=1.0, e2=2.0,
                                                    distance=1500.0, focal_px=8000.0)
        expect(abs(corrected - (103.0 * 1500.0 / 8000.0)) < 1e-6, f"终式计算错误: {corrected}")
        expect(corrected > raw, "改正后高度未增加")
        expect(PinholeHeightModel.final_height(100.0, distance=1500.0, focal_px=0) == 0.0,
               "焦距无效时应返回 0")
        return f"raw={raw:.2f}m 终式={corrected:.2f}m"

    def h4_height_between():
        from Core.measurement.geometry import PinholeHeightModel
        m = PinholeHeightModel({"f_y": 8000.0, "c_y": 540.0, "used_distance": 1500.0,
                                "tilt_deg": 0.0})
        res = m.height_between(300, 500, use_ray_model=False)
        expect(res.valid, "测高结果无效")
        expect(abs(res.pixel_height - 200.0) < 1e-6, "像素高度错误")
        expect(abs(res.metric_height - 37.5) < 1e-6, f"米制高度错误: {res.metric_height}")
        return f"{res.pixel_height:.0f}px -> {res.metric_height:.2f}m ({res.note})"

    def h5_corrector_pipeline():
        from Core.correction.height_corrector import HeightErrorCorrector
        hc = HeightErrorCorrector()
        res = hc.correct_height(raw_height=50.0,
                                params={"used_distance": 1000.0, "f_y": 1000.0},
                                bbox=(100, 100, 300, 400))
        expect(isinstance(res, dict), "correct_height 未返回字典")
        expect("error_analysis" in res, "缺少 error_analysis")
        ea = res["error_analysis"]
        for key in ("e1_edge", "e2_attitude", "e_total"):
            expect(key in ea, f"error_analysis 缺少 {key}")
        expect("d / f" in ea["final_formula"], "终式表述异常")
        return f"e_total={ea['e_total']:.3f}m"

    check("H1 针孔测高 H=h·d/f", h1_pinhole_height)
    check("H2 四坐标系往返一致", h2_coordinate_roundtrip)
    check("H3 终式 H=(h+e1+e2+e3)·d/f", h3_final_formula)
    check("H4 上下边缘测高", h4_height_between)
    check("H5 误差改正链路", h5_corrector_pipeline)


# ----------------------------------------------------------------------
# I. UI 冒烟
# ----------------------------------------------------------------------
def run_ui():
    section("I. UI 冒烟（离屏）")

    def i1_stylesheet_tokens():
        from UI.style import get_stylesheet, LIGHT
        css = get_stylesheet()
        for key in ("accent", "surface", "separator", "text"):
            expect(LIGHT[key].lower() in css.lower(), f"样式表缺少令牌 {key}")
        expect("007AFF" in css.upper(), "缺少 macOS 系统蓝")
        return f"{len(css)} 字符"

    def i2_main_window_build():
        from UI.style import apply_app_font, get_stylesheet
        app = app_box["app"]
        apply_app_font(app)
        app.setStyleSheet(get_stylesheet(dark=False))
        from UI.main_window import ShipHeightMainWindow

        class FakeDetector:
            min_confidence = 0.3

            def load_model(self, *a, **k):
                return True

        win = ShipHeightMainWindow(FakeDetector())
        app_box["win"] = win
        expect(win.tab_widget.count() >= 5, f"选项卡数量异常: {win.tab_widget.count()}")

        # OpenCV 的并行线程数必须与 Core/utils/cv_runtime.py 的配置一致。
        #
        # 旧断言是"必须 <= 1"：当时怀疑 OpenCV 与 PyTorch 各带一份
        # Intel OpenMP 运行时并存，会在第一次创建并行区时 abort（0xC0000409）。
        # 该原生崩溃后来定位到 matplotlib 的 tight_layout（见
        # tools/repro_matplotlib_crash.py），与 OpenCV 线程数无关，
        # 因此线程数已放开到 min(4, 核数)，可用 SHIPHEIGHT_CV_THREADS 覆盖。
        import os
        import cv2
        from Core.utils.cv_runtime import DEFAULT_MAX_THREADS, ENV_KEY
        _cv_threads = cv2.getNumThreads()
        _expect_threads = DEFAULT_MAX_THREADS
        _raw = os.environ.get(ENV_KEY, '').strip()
        if _raw:
            try:
                _expect_threads = max(1, int(_raw))
            except ValueError:
                pass
        expect(_cv_threads == _expect_threads,
               f"OpenCV 并行线程数与配置不符（当前 {_cv_threads}，"
               f"应为 {_expect_threads}）")
        return f"{win.tab_widget.count()} 个选项卡, OpenCV线程={_cv_threads}"

    def i3_tabs_switchable():
        win = app_box.get("win")
        expect(win is not None, "缺少 I2 窗口")
        for i in range(win.tab_widget.count()):
            win.tab_widget.setCurrentIndex(i)
            app_box["app"].processEvents()
        win.tab_widget.setCurrentIndex(0)
        return "切换正常"

    def i4_no_inline_styles():
        """界面代码不应再有硬编码的内联颜色（应统一走 UI/style.py 的设计令牌）"""
        import glob
        import re as _re
        color_re = _re.compile(r"#[0-9A-Fa-f]{3,8}|rgba?\(")
        hits = []
        for p in glob.glob(os.path.join(ROOT, "UI", "**", "*.py"), recursive=True):
            if os.path.basename(p) == "style.py":
                continue
            with open(p, encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
            for m in _re.finditer(r"setStyleSheet\((.*?)\)\s*$", text, _re.M | _re.S):
                body = m.group(1)
                if color_re.search(body):
                    line = text[:m.start()].count("\n") + 1
                    hits.append(f"{os.path.relpath(p, ROOT)}:{line}")
        expect(not hits, f"仍有硬编码内联样式: {hits}")
        return "已统一到 UI/style.py"

    def i5_render_snapshot():
        win = app_box.get("win")
        app = app_box.get("app")
        expect(win is not None, "缺少 I2 窗口")
        win.resize(1600, 950)
        win.show()
        app.processEvents()
        path = os.path.join(tempfile.gettempdir(), "shipheight_acceptance_ui.png")
        win.grab().save(path)
        expect(os.path.exists(path) and os.path.getsize(path) > 5000, "界面渲染截图异常")
        return os.path.basename(path)

    app_box = {}

    def i0_app_ready():
        """先建好 QApplication（QPixmap 必须在应用存在后才能创建）"""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication
        app_box["app"] = QApplication.instance() or QApplication(sys.argv)
        return "QApplication 就绪"

    def i6_image_end_to_end():
        """端到端：导入样例图 → OCR → YOLO → 测高 → 结果面板刷新"""
        from Core.measurement.detector import ShipDetector
        win = app_box.get("win")
        app = app_box["app"]
        expect(win is not None, "缺少主窗口")
        # 换成真实检测器（带训练权重）
        win.detector = ShipDetector(model_path=trained_weights(), min_confidence=0.25)
        win._detect_image(sample_image())
        thread = getattr(win, "_extract_thread", None)
        expect(thread is not None, "未启动图片提取线程")
        deadline = __import__("time").time() + 120
        while thread.isRunning() and __import__("time").time() < deadline:
            app.processEvents()
            __import__("time").sleep(0.05)
        app.processEvents()
        expect(not thread.isRunning(), "图片提取线程超时未结束")
        # 框一：OSD 参数
        focal = win.camera_params["物理焦距"].text()
        expect(focal not in ("--", ""), f"未显示物理焦距: {focal}")
        expect(win.img_timestamp_label.text() not in ("--", ""),
               f"未显示拍摄时间: {win.img_timestamp_label.text()}")
        # Phase-2（带距离）：完整检测 → 刷新船舶结果面板
        win.current_image_path = sample_image()
        win._detect_with_distance(sample_image(), 1500.0)
        text = win.ships_result_text.toPlainText()
        expect("等待检测" not in text, "船舶结果未刷新")
        expect("错误：" not in text, f"检测出错: {text[:200]}")
        expect("m" in text, f"结果里没有高度信息: {text[:200]}")
        return f"焦距={focal} 时间={win.img_timestamp_label.text()} 结果行数={len(text.splitlines())}"

    check("I0 QApplication 初始化", i0_app_ready)
    check("I1 样式表包含 macOS 设计令牌", i1_stylesheet_tokens)
    check("I2 主窗口构建", i2_main_window_build)
    check("I3 选项卡切换", i3_tabs_switchable)
    check("I4 界面无内联硬编码样式", i4_no_inline_styles)
    check("I5 界面渲染快照", i5_render_snapshot)
    check("I6 图片端到端（OCR→检测→测高→面板刷新）", i6_image_end_to_end)

    def i7_video_stream():
        """视频流：线程启动 → 出帧 → 正常停止"""
        import time as _time
        from UI.threads.video import VideoProcessThread
        win = app_box.get("win")
        app = app_box["app"]
        expect(win is not None, "缺少主窗口")
        frames = []
        errors = []
        thread = VideoProcessThread(sample_video(), win.detector,
                                    win.enable_features, {}, 1)
        thread.frame_signal.connect(lambda f, p, s, d, isd: frames.append((f, p, s)))
        thread.error_signal.connect(errors.append)
        thread.start()
        deadline = _time.time() + 60
        while _time.time() < deadline and len(frames) < 5 and not errors:
            app.processEvents()
            _time.sleep(0.05)
        try:
            thread.stop()
            thread.wait(5000)
        except Exception:
            pass
        expect(not errors, f"视频处理报错: {errors[:1]}")
        expect(len(frames) > 0, "视频没有回传任何帧")
        expect(frames[0][0] is not None, "回传帧为空")
        return f"{len(frames)} 帧"

    check("I7 视频流处理（出帧/无异常）", i7_video_stream)

    def i8_model_list_from_models_dir():
        """模型下拉框应列出 models/ 目录下的权重"""
        from Core.utils.app_paths import list_model_files
        win = app_box.get("win")
        expect(win is not None, "缺少主窗口")
        files = list_model_files()
        expect(files, "models/ 目录下没有可用权重")
        items = [win.model_combo.itemData(i) for i in range(win.model_combo.count())]
        for name, path in files:
            expect(path in items, f"下拉框缺少模型 {name}")
        expect(win.model_combo.itemData(0) != "default",
               "下拉里不应再出现「默认模型」项")
        return ", ".join(n for n, _ in files)

    def i9_ocr_missing_prompts_manual():
        """OCR 识别不到核心参数时，应提示手动输入并启用输入框"""
        import numpy as np
        import cv2 as _cv2
        win = app_box.get("win")
        app = app_box["app"]
        expect(win is not None, "缺少主窗口")
        blank = os.path.join(tempfile.mkdtemp(prefix="ship_blank_"), "blank.jpg")
        _cv2.imwrite(blank, np.zeros((720, 1280, 3), dtype=np.uint8))
        win._detect_image(blank)
        thread = getattr(win, "_extract_thread", None)
        expect(thread is not None, "未启动图片提取线程")
        deadline = __import__("time").time() + 120
        while thread.isRunning() and __import__("time").time() < deadline:
            app.processEvents()
            __import__("time").sleep(0.05)
        app.processEvents()
        status = win.camera_params["参数状态"].text()
        expect(status == "需手动输入", f"参数状态应为「需手动输入」，实际 {status!r}")
        expect(win.manual_override_checkbox.isChecked(), "未自动开启手动输入通道")
        expect(win.manual_input_widgets["f_mm"].isEnabled(), "手动输入框未启用")
        expect("手动" in win.status_label.text(), f"状态栏未提示手动输入: {win.status_label.text()!r}")
        return f"状态={status}"

    def i10_manual_overrides_ocr():
        """手动输入的参数应覆盖 OCR 结果"""
        win = app_box.get("win")
        expect(win is not None, "缺少主窗口")
        win.manual_override_checkbox.setChecked(True)
        win.manual_input_widgets["f_mm"].setText("50")
        win.manual_input_widgets["fov_w_deg"].setText("6.0")
        win._on_manual_param_changed()
        expect(abs(win.manual_params.get("f_mm", 0) - 50.0) < 1e-6,
               f"手动焦距未生效: {win.manual_params}")
        merged = win.detector._merge_manual_params(
            {"W_img": 1920, "H_img": 1080, "c_x": 960, "c_y": 540},
            {"f_mm": 50.0, "fov_w_deg": 6.0})
        expect(abs(merged["f_mm"] - 50.0) < 1e-6, "手动参数未覆盖")
        expect(merged["f_x"] > 0, "内参未重算")
        return f"f_mm={merged['f_mm']} f_x={merged['f_x']:.0f}"

    def i11_record_csv_tolerates_missing_params():
        """OCR 只认出部分参数时，记录 CSV 仍要能写出来（不能因 None 抛 TypeError）"""
        from UI.panels import MeasurementHistoryPanel
        panel = MeasurementHistoryPanel()
        out_dir = tempfile.mkdtemp(prefix="ship_rec_")

        class _Ship:
            height = 21.56
            raw_height = None      # 未做误差改正
            confidence = 0.87
            used_distance = None   # 没有距离源

        record = {
            "full_timestamp": "2026-03-25 16:14:31",
            "ships_info": [_Ship()],
            # OCR 只认出焦距，其余键存在但值为 None
            "params": {"f_mm": 30.0, "fov_w_deg": None,
                       "pan_deg": None, "tilt_deg": None},
        }

        # _append_to_file 写到 logs 目录，这里把它指到临时目录
        import UI.panels as panels_mod
        orig_dir = panels_mod.get_logs_dir
        panels_mod.get_logs_dir = lambda: out_dir
        try:
            panel._append_to_file(record)
        finally:
            panels_mod.get_logs_dir = orig_dir

        csv_files = [f for f in os.listdir(out_dir) if f.endswith(".csv")]
        expect(csv_files, "记录 CSV 未生成")
        csv_path = os.path.join(out_dir, csv_files[0])
        with open(csv_path, encoding="utf-8-sig") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        expect(len(lines) >= 2, f"记录 CSV 缺少数据行: {lines}")
        expect("None" not in lines[-1], f"记录 CSV 写入了 None: {lines[-1]}")
        return f"{len(lines) - 1} 行"

    check("I8 模型下拉来自 models/ 目录", i8_model_list_from_models_dir)
    check("I9 OCR 缺参时提示手动输入", i9_ocr_missing_prompts_manual)
    check("I10 手动参数覆盖 OCR", i10_manual_overrides_ocr)
    check("I11 记录CSV对缺省/None参数容错", i11_record_csv_tolerates_missing_params)


# ----------------------------------------------------------------------
# J. 工程规范
# ----------------------------------------------------------------------
def run_engineering():
    section("J. 工程规范")

    def j1_compile():
        import compileall
        ok = compileall.compile_dir(ROOT, maxlevels=3, quiet=2,
                                    rx=__import__("re").compile(
                                        r"(ultralytics-8\.3\.163|packaging|\.git)"))
        expect(ok, "存在语法错误")
        return "全部模块可编译"

    def j2_requirements():
        req = os.path.join(ROOT, "requirements")
        files = os.listdir(req)
        expect(any("train" in f for f in files), "缺少训练依赖清单")
        expect(any("build" in f or "runtime" in f or "app" in f for f in files),
               "缺少运行/打包依赖清单")
        return ", ".join(sorted(files))

    def j3_packaging_spec():
        spec_dir = os.path.join(ROOT, "packaging")
        expect(os.path.isdir(spec_dir), "缺少 packaging 目录")
        files = os.listdir(spec_dir)
        expect(len(files) > 0, "packaging 为空")
        return ", ".join(files[:6])

    def j4_model_present():
        w = trained_weights()
        expect(bool(w), "缺少模型权重")
        return os.path.basename(w)

    def j5_verify_tool():
        import subprocess
        script = os.path.join(ROOT, "tools", "verify_measurement.py")
        expect(os.path.exists(script), "缺少验证脚本")
        proc = subprocess.run([sys.executable, script], capture_output=True, text=True,
                              cwd=ROOT, encoding="utf-8", errors="replace", timeout=600)
        expect(proc.returncode == 0, f"验证脚本失败: {proc.stdout[-500:]}")
        tail = [ln for ln in proc.stdout.splitlines() if "通过" in ln and "失败" in ln]
        return tail[-1].strip() if tail else "执行通过"

    check("J1 全项目编译", j1_compile)
    check("J2 依赖清单齐全", j2_requirements)
    check("J3 打包配置存在", j3_packaging_spec)
    check("J4 模型权重就位", j4_model_present)
    check("J5 测量链路自检脚本通过", j5_verify_tool)


# ----------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="船舶测高系统验收测试")
    parser.add_argument("filter", nargs="?", default="", help="只运行名称包含该关键字的用例")
    parser.add_argument("--no-ui", action="store_true", help="跳过 UI 用例")
    args = parser.parse_args()

    print("=" * 68)
    print("  智测千帆 · 船舶水上高度测量系统   企业验收测试")
    print("=" * 68)
    print(f"  开始时间: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  仓库根目录: {ROOT}")

    groups = [
        ("A", run_structure),
        ("B", run_ocr_unit),
        ("C", run_ocr_integration),
        ("D", run_detection),
        ("E", run_tracking),
        ("F", run_database),
        ("G", run_hardware),
        ("H", run_geometry),
        ("I", run_ui),
        ("J", run_engineering),
    ]
    for key, fn in groups:
        if args.filter and args.filter.upper() not in key:
            continue
        if args.no_ui and key == "I":
            print("\n[跳过 UI 用例]")
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            global FAILED
            FAILED += 1
            FAILED_ITEMS.append((key, "分组执行", f"{type(exc).__name__}: {exc}"))
            print(f"  分组 {key} 异常: {exc}")
            traceback.print_exc(limit=3)

    print("\n" + "=" * 68)
    print(f"  通过 {PASSED} 项，失败 {FAILED} 项")
    if FAILED_ITEMS:
        print("  失败明细:")
        for sec, name, msg in FAILED_ITEMS:
            print(f"    - [{sec}] {name}: {msg}")
    else:
        print("  全部通过 ✔")
    print("=" * 68)
    return 1 if FAILED else 0


if __name__ == "__main__":
    import numpy as np  # noqa: E402  (供 E/H 组使用)

    sys.exit(main())
