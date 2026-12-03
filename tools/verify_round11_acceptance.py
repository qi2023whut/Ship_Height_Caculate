# tools/verify_round11_acceptance.py
"""
第十一轮验收脚本：逐条核对，不做简化实现。

本轮 4 条需求（用户原话，2026-11-29）：

  1  应该是两个ROI呀？一个是在检测框上方上下扩展一定范围，
     用于精细化图像分割；一个适用于检测框下方上下扩展一定范围，
     这样可以减少水线检测的区域，提升精度
  2  轨迹显示还是用点表示吧
  3  姿态改正中，载入参考图时，为什么视频，或者图片都没有正确检测角点？
     注意检测角点的范围是在检测框周围，可以上下左右各扩展一些像素
     用于角点检测和姿态改正，如果还是全局检测，会很冗余，
     还会受图片或者视频中某些文字的影响，导致错误
  4  角点间的匹配可以用KNN、或者暴力匹配等方式，
     总之要确保功能正确，同时要性能好

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round11_acceptance.py
"""
import inspect
import os
import sys
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


SAMPLE_DIR = os.path.join(ROOT, 'test_example_data')
SAMPLE_IMG = os.path.join(SAMPLE_DIR, '413289060示例数据.jpg')
SAMPLE_REF = os.path.join(SAMPLE_DIR, '413289060示例数据0.jpg')

# 样例图里两条船的**真值**（用项目自带权重实测得到）：
#   待测图（近景）：船在画面中部偏左，框大
#   参考图（远景）：同一条船更小更靠右
TRUE_CUR_BOX = (512, 412, 1178, 587)
TRUE_REF_BOX = (844, 452, 1123, 555)


def load_image(path):
    """cv2.imread 在中文路径下会失败，统一走 imdecode。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


# ===========================================================================
# 需求 1：两个 ROI（ROI-A 上沿用于分割精化，ROI-B 下沿用于水线检测）
# ===========================================================================
section('需求1：两个 ROI（上沿分割 ROI-A + 下沿水线 ROI-B）')


def _req1():
    from Core.segmentation.segmenter import ShipSegmenter
    from Core.waterline.optical_flow import ShipWaterlineDetector

    # ---- 1.1 ROI-A：分割的边缘精化只在检测框的**上沿** ----
    bands = tuple(ShipSegmenter.EDGE_ROI_BANDS)
    check('需求1：分割的边缘精化 ROI 只作用于检测框上沿（ROI-A）',
          bands == ('top',), f'EDGE_ROI_BANDS={bands}')

    src = inspect.getsource(ShipSegmenter._refine_edges_in_rois)
    guarded = ("'top' in want" in src and "'bottom' in want" in src)
    check('需求1：上沿/下沿两个分支都受 ROI 名单控制（可分别开关）',
          guarded, '')

    # ---- 1.2 ROI-B：水线搜索区域锚在检测框**下沿** ----
    det = ShipWaterlineDetector(None)
    up = int(det.waterline_roi_up_offset)
    down = int(det.waterline_roi_down_offset)
    height = int(det.waterline_roi_height)
    roi = det.get_waterline_search_roi(TRUE_CUR_BOX, (1080, 1920, 3))
    check('需求1：水线搜索 ROI 锚在检测框下沿（上下各扩展一段）',
          roi is not None and roi[1] == TRUE_CUR_BOX[3] - up
          and roi[3] == TRUE_CUR_BOX[3] + down,
          f'ROI y[{roi[1]},{roi[3]}] / 框底 {TRUE_CUR_BOX[3]}')

    # ---- 1.3 ROI-B 的高度就是配置的搜索高度（区域小 → 精度高） ----
    check('需求1：水线搜索区域高度受控（不是全图搜索）',
          roi[3] - roi[1] == height and height < 100,
          f'ROI 高 {roi[3] - roi[1]} px / 设定 {height} px / 全图 1080 px')

    # ---- 1.4 ROI-B 在检测框**下方**，ROI-A 在检测框**上方** ----
    box_top, box_bottom = TRUE_CUR_BOX[1], TRUE_CUR_BOX[3]
    check('需求1：ROI-B 位于检测框下沿（含框底，上下扩展）',
          roi[1] < box_bottom <= roi[3] and roi[1] >= box_top,
          f'ROI y[{roi[1]},{roi[3]}] / 框 y[{box_top},{box_bottom}]')
    roi_a_y1 = box_top - ShipSegmenter.EDGE_ROI_EXPAND_PX
    roi_a_y2 = box_top + ShipSegmenter.EDGE_ROI_EXPAND_PX
    check('需求1：ROI-A 位于检测框上沿（上下扩展，用于精细化分割）',
          roi_a_y1 == box_top - 12 and roi_a_y2 == box_top + 12
          and roi_a_y2 <= roi[1],
          f'ROI-A y[{roi_a_y1},{roi_a_y2}] / ROI-B 上沿 {roi[1]}')

    # ---- 1.5 实测：ROI-A 只作用于上沿，下沿归水线 ROI 管 ----
    img = load_image(SAMPLE_IMG)
    seg = ShipSegmenter()
    exp_px = int(ShipSegmenter.EDGE_ROI_EXPAND_PX)
    plain = seg.segment(img, TRUE_CUR_BOX, edge_roi_expand_px=None)
    top_only = seg.segment(img, TRUE_CUR_BOX, edge_roi_expand_px=exp_px,
                            edge_roi_bands=('top',))
    bot_only = seg.segment(img, TRUE_CUR_BOX, edge_roi_expand_px=exp_px,
                            edge_roi_bands=('bottom',))
    note_top = getattr(top_only, 'notes', '') or ''
    note_bot = getattr(bot_only, 'notes', '') or ''
    check('需求1：ROI-A 只在上沿留下精化备注，下沿不受影响',
          ('上ROI' in note_top) and ('下ROI' not in note_top)
          and int(top_only.y_bottom) == int(plain.y_bottom),
          f'上沿备注 {note_top.split("|")[-1].strip()} / '
          f'下沿 {int(plain.y_bottom)}→{int(top_only.y_bottom)}')
    check('需求1：下沿带可以单独打开 —— 两个 ROI 相互独立、各管一头',
          ('下ROI' in note_bot) and ('上ROI' not in note_bot)
          and int(bot_only.y_top) == int(plain.y_top),
          f'下沿备注 {note_bot.split("|")[-1].strip()} / '
          f'上沿 {int(plain.y_top)}→{int(bot_only.y_top)}')

    # ---- 1.6 实测：水线搜索区域确实变小（相对整幅画面） ----
    frame_area = 1080 * 1920
    roi_area = (roi[2] - roi[0]) * (roi[3] - roi[1])
    check('需求1：水线搜索区域只占画面很小一部分（减少区域提升精度）',
          roi_area / frame_area < 0.02,
          f'ROI 面积 {roi_area} / 画面 {frame_area} = '
          f'{roi_area / frame_area * 100:.2f}%')


# ===========================================================================
# 需求 2：轨迹用点表示
# ===========================================================================
section('需求2：轨迹用点表示')


def _req2():
    from Core.measurement import drawing as D

    src = inspect.getsource(D.draw_track_trails)

    # ---- 2.1 实现层面：画点（circle）+ 连点折线（polylines），无色带填充 ----
    check('需求2：尾迹按"点"绘制（每个检测点画一个圆点）',
          'cv2.circle' in src, '')
    check('需求2：点之间用折线连成航迹',
          'cv2.polylines' in src, '')
    check('需求2：不再做带宽渐变的色带填充（无填充多边形）',
          'fillPoly' not in src and 'addWeighted' not in src, '')

    # ---- 2.2 实测：一次检测 = 一个点 ----
    img = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(img, {7: [(300, 200, 600, 380)]}, 1.0, 1.0,
                        max_trails=5, max_points=10, thickness=5,
                        color_map=D.assign_trail_colors([7]), wake_offset=0)
    painted = img.max(axis=2) > 30
    ys, xs = np.nonzero(painted)
    w = int(xs.max() - xs.min()) + 1
    h = int(ys.max() - ys.min()) + 1
    check('需求2：单个检测框只画出一个小点（不是长条）',
          len(xs) > 0 and w <= 9 and h <= 9,
          f'点斑 {w}×{h} px / {int(painted.sum())} 像素')

    # ---- 2.3 实测：三次检测 = 三个点，点在各自船尾顶点 ----
    rects = [(300, 200, 600, 380), (320, 200, 620, 380), (340, 200, 640, 380)]
    img2 = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(img2, {7: rects}, 1.0, 1.0, max_trails=5,
                        max_points=10, thickness=5,
                        color_map=D.assign_trail_colors([7]), wake_offset=0)
    p2 = img2.max(axis=2) > 30
    hit = all(p2[ay - 4:ay + 5, ax - 4:ax + 5].any()
              for ax, ay in [(300, 380), (320, 380), (340, 380)])
    check('需求2：每个检测框的船尾顶点上都画了点', hit, '')
    # 采样范围取"画出来的那一段"（300~340），两端之外本来就没有像素
    col_heights = [len(np.nonzero(p2[:, x])[0]) for x in range(300, 341, 4)]
    check('需求2：沿线每个位置都只有点那么宽（不随年龄张开）',
          max(col_heights) <= 9 and min(col_heights) >= 3,
          f'沿线列高 {col_heights}')


# ===========================================================================
# 需求 3：姿态改正的角点检测范围（检测框上下左右各扩展若干像素）
# ===========================================================================
section('需求3：姿态改正角点限定在检测框（四向扩展）范围内')


def _req3():
    from Core.correction.attitude import ShipAttitudeErrorCorrector
    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector

    img = load_image(SAMPLE_IMG)
    ref = load_image(SAMPLE_REF)

    # ---- 3.1 掩码在上下左右各扩展 expand_px ----
    c = ShipAttitudeErrorCorrector()
    exp = float(c.roi_expand_px)
    mask = c._build_roi_mask((1080, 1920), [TRUE_CUR_BOX], exp,
                              c.roi_min_side_px)
    ys, xs = np.nonzero(mask > 0)
    check('需求3：角点检测区域在检测框**上下左右各**扩展指定像素',
          xs.min() == TRUE_CUR_BOX[0] - exp
          and xs.max() == TRUE_CUR_BOX[2] + exp
          and ys.min() == TRUE_CUR_BOX[1] - exp
          and ys.max() == TRUE_CUR_BOX[3] + exp,
          f'掩码 x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}] / '
          f'框 {TRUE_CUR_BOX} / 扩展 {exp:.0f} px')

    # ---- 3.2 参考图侧也限定：检测器自动在参考图上检出船 ----
    det = ShipDetector(model_path=find_model_file('best.pt'))
    ref_boxes = det._detect_ship_boxes_in_image(ref)
    check('需求3：检测器能在参考图上检出船（角点范围有依据）',
          len(ref_boxes) >= 1, f'参考图检出 {ref_boxes}')
    ok_box = False
    if ref_boxes:
        b = ref_boxes[0]
        ok_box = (abs(b[0] - TRUE_REF_BOX[0]) <= 6 and abs(b[1] - TRUE_REF_BOX[1]) <= 6
                  and abs(b[2] - TRUE_REF_BOX[2]) <= 6 and abs(b[3] - TRUE_REF_BOX[3]) <= 6)
    check('需求3：参考图里检出的船与真值一致', ok_box,
          f'检出 {ref_boxes[0] if ref_boxes else None} / 真值 {TRUE_REF_BOX}')

    # ---- 3.3 载入参考图 → 立刻能检出角点 ----
    det.enable_error_correction(True)
    det.set_attitude_reference_image(ref, distance=3000.0)
    info = det.get_attitude_match_points(img, roi_boxes=[TRUE_CUR_BOX])
    check('需求3：载入参考图后能检出角点（匹配点 > 0）',
          bool(info.get('ok')) and int(info.get('num_matches') or 0) > 0,
          f"reason={info.get('reason')} n={info.get('num_matches')}")

    cur_pts = info.get('current_points') or []
    ref_pts = info.get('reference_points') or []

    # ---- 3.4 当前帧的角点全在"检测框四向扩展"的范围内 ----
    inside_cur = all(TRUE_CUR_BOX[0] - exp <= p[0] <= TRUE_CUR_BOX[2] + exp
                     and TRUE_CUR_BOX[1] - exp <= p[1] <= TRUE_CUR_BOX[3] + exp
                     for p in cur_pts)
    check('需求3：待测图角点全部落在检测框的四向扩展范围内',
          bool(cur_pts) and inside_cur,
          f'{len(cur_pts)} 个角点，全部在范围内={inside_cur}')

    # ---- 3.5 参考图侧的角点全在"参考图船体框四向扩展"的范围内 ----
    inside_ref = all(TRUE_REF_BOX[0] - exp <= p[0] <= TRUE_REF_BOX[2] + exp
                     and TRUE_REF_BOX[1] - exp <= p[1] <= TRUE_REF_BOX[3] + exp
                     for p in ref_pts)
    check('需求3：参考图角点全部落在参考图船体框的四向扩展范围内',
          bool(ref_pts) and inside_ref,
          f'{len(ref_pts)} 个角点，全部在范围内={inside_ref}')

    # ---- 3.6 参考图上的 OSD 文字不再被当成角点 ----
    #
    # 早先的毛病：参考图侧全图检测 → 匹配点落在画面顶部的 OSD 文字带上
    # （实测参考点曾横跨 x 35~1760、y 38~169 的整条文字带）。
    text_band = sum(1 for p in ref_pts if p[1] < 250)
    check('需求3：参考图角点不再落在画面顶部的 OSD 文字带上',
          len(ref_pts) > 0 and text_band == 0,
          f'文字带内角点 {text_band} / 共 {len(ref_pts)}')

    # ---- 3.7 全局检测（对照组）确实会被文字污染 ----
    c2 = ShipAttitudeErrorCorrector()
    c2.set_reference_image(ref)
    info_all = c2.match_keypoints(ref, img, roi_boxes=None)
    rp = info_all.get('reference_points') or []
    band_all = sum(1 for p in rp if p[1] < 250)
    check('需求3：对照 —— 不限定检测范围时参考点会被 OSD 文字带污染',
          band_all > 0,
          f'全局匹配 {info_all.get("num_matches")} 点，其中文字带内 {band_all} 点')

    # ---- 3.8 视频路径：远景帧锁定时带上该帧的船框 ----
    c3 = ShipAttitudeErrorCorrector()
    c3.add_candidate_frame(ref, 5000.0, ship_box=TRUE_REF_BOX)
    check('需求3：视频路径锁定的远景帧记住了该帧的船体框',
          c3._reference_ship_box == tuple(TRUE_REF_BOX),
          f'{c3._reference_ship_box}')
    i3 = c3.match_keypoints(ref, img, roi_boxes=[TRUE_CUR_BOX])
    check('需求3：视频路径同样能检出正确的角点',
          int(i3.get('num_matches') or 0) > 0,
          f"reason={i3.get('reason')} n={i3.get('num_matches')}")


# ===========================================================================
# 需求 4：角点匹配（KNN + 暴力匹配），正确且性能好
# ===========================================================================
section('需求4：角点匹配用 KNN / 暴力匹配（正确 + 性能）')


def _req4():
    from Core.correction.attitude import ShipAttitudeErrorCorrector

    img = load_image(SAMPLE_IMG)
    ref = load_image(SAMPLE_REF)

    c = ShipAttitudeErrorCorrector()
    c.set_reference_image(ref, ship_box=TRUE_REF_BOX)

    # ---- 4.1 实现层面：暴力（crossCheck）与 KNN（比率测试）都用上了 ----
    src = inspect.getsource(ShipAttitudeErrorCorrector._match_orb_features)
    check('需求4：角点匹配同时用了暴力匹配与 KNN 比率测试',
          'BFMatcher' in src and 'crossCheck=True' in src
          and 'crossCheck=False' in src and 'knnMatch' in src, '')
    check('需求4：匹配结果经过几何一致性校验（RANSAC 相似变换）',
          '_verify_matches_geometry' in src and 'estimateAffinePartial2D'
          in inspect.getsource(ShipAttitudeErrorCorrector._verify_matches_geometry),
          '')

    # ---- 4.2 功能正确：匹配点数够用，且都落在船上 ----
    info = c.match_keypoints(ref, img, roi_boxes=[TRUE_CUR_BOX])
    n = int(info.get('num_matches') or 0)
    check('需求4：匹配点数满足下限（≥ max(8, min_matches//2)）',
          bool(info.get('ok')) and n >= max(8, c.min_matches // 2),
          f"n={n} reason={info.get('reason')}")

    cur_pts = info.get('current_points') or []
    ref_pts = info.get('reference_points') or []
    exp = float(c.roi_expand_px)
    ok = all(TRUE_CUR_BOX[0] - exp <= p[0] <= TRUE_CUR_BOX[2] + exp
             and TRUE_CUR_BOX[1] - exp <= p[1] <= TRUE_CUR_BOX[3] + exp
             for p in cur_pts) and all(
        TRUE_REF_BOX[0] - exp <= p[0] <= TRUE_REF_BOX[2] + exp
        and TRUE_REF_BOX[1] - exp <= p[1] <= TRUE_REF_BOX[3] + exp
        for p in ref_pts)
    check('需求4：匹配上的点全部落在两侧船体区域内（不是文字）',
          bool(cur_pts) and bool(ref_pts) and ok,
          f'待测 {len(cur_pts)} 点 / 参考 {len(ref_pts)} 点')

    # ---- 4.3 比率测试真的在起作用（不是只做交叉检验） ----
    #
    # 早先的实现把 crossCheck 的结果**无条件**收下，比率测试因为
    # "crossCheck=True 的 matcher 不支持 knnMatch"被异常吞掉 ——
    # 比率测试从来没有真正执行过。这里直接验证：加了比率测试与
    # 几何校验之后，匹配数一定**少于**纯交叉检验的匹配数。
    gray_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    gray_cur = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = c._get_orb()
    cur_mask = c._build_roi_mask(gray_cur.shape, [TRUE_CUR_BOX],
                                  c.roi_expand_px, c.roi_min_side_px)
    ref_mask = c._build_reference_mask(gray_ref.shape)
    kp_ref, d_ref = orb.detectAndCompute(gray_ref, ref_mask)
    kp_cur, d_cur = orb.detectAndCompute(gray_cur, cur_mask)
    bf_cross = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    raw = bf_cross.match(d_ref, d_cur)
    check('需求4：纯暴力交叉检验的匹配数远多于最终结果（说明过滤真的生效）',
          len(raw) > n * 3,
          f'交叉检验 {len(raw)} 对 → 过滤后 {n} 对')

    # ---- 4.4 几何校验能剔除离群匹配 ----
    #
    # 构造 8 个服从相似变换的真对应 + 20 个随机离群点，
    # 几何校验必须只保留真对应。
    rng = np.random.default_rng(7)
    src_pts = rng.uniform(0, 500, size=(8, 2)).astype(np.float32)
    M = cv2.getRotationMatrix2D((250, 250), 12.0, 0.6)
    dst_pts = (src_pts @ M[:, :2].T + M[:, 2]).astype(np.float32)
    # 离群点：源、目标是**各自独立**的随机点（否则恒等变换就能拟合它们）
    out_src = rng.uniform(0, 500, size=(20, 2)).astype(np.float32)
    out_dst = rng.uniform(0, 500, size=(20, 2)).astype(np.float32)
    all_src = np.vstack([src_pts, out_src])
    all_dst = np.vstack([dst_pts, out_dst])
    inl = ShipAttitudeErrorCorrector._verify_matches_geometry(all_src, all_dst,
                                                                ransac_px=4.0)
    kept = int(np.count_nonzero(inl)) if inl is not None else -1
    check('需求4：几何校验剔除了离群匹配（只保留服从同一刚体变换的点）',
          inl is not None and kept >= 6 and kept <= 12
          and bool(np.all(inl[:8])) and not bool(np.any(inl[8:])),
          f'28 对候选 → 保留 {kept} 对内点（真对应 8 对全部保留）')

    # ---- 4.5 性能：参考图特征有缓存，第二次匹配不再重算 ORB ----
    c2 = ShipAttitudeErrorCorrector()
    c2.set_reference_image(ref, ship_box=TRUE_REF_BOX)
    t0 = time.time()
    c2.match_keypoints(ref, img, roi_boxes=[TRUE_CUR_BOX])
    t_first = time.time() - t0
    kp_before = c2._ref_kp
    key_before = c2._ref_feat_key
    t0 = time.time()
    c2.match_keypoints(ref, img, roi_boxes=[TRUE_CUR_BOX])
    t_second = time.time() - t0
    # 缓存的**确定性**证据是"第二次匹配用的还是同一批参考图特征点"
    # （对象同一个、特征键不变）—— 这与计时无关，永远成立。
    # 计时只作为"没有重算 ORB"的辅助证据，因此留一点余量：
    # 机器负载高时第一次可能反而更慢，纯粹比较 t_second <= t_first 会误报。
    check('需求4：参考图特征缓存生效（第二次匹配复用同一批特征点）',
          c2._ref_kp is kp_before and c2._ref_feat_key == key_before
          and t_second <= t_first * 1.5 + 0.05,
          f'首次 {t_first * 1000:.0f} ms → 二次 {t_second * 1000:.0f} ms，'
          f'参考特征点 {0 if kp_before is None else len(kp_before)} 个（缓存）')

    # ---- 4.6 限定范围：特征点确实全在 ROI 内（框外的一律不检） ----
    #
    # 注意：ORB 走的是完整金字塔（掩码只筛掉框外的候选），
    # 所以限定范围**不保证**更快；真正的性能收益来自参考图特征缓存（4.5）。
    # 这里断言的是限定范围的**功能**效果：检出的特征点一个都不在 ROI 外。
    kp_roi, _d_roi = orb.detectAndCompute(gray_cur, cur_mask)
    if len(kp_roi):
        xs_k = np.array([p.pt[0] for p in kp_roi])
        ys_k = np.array([p.pt[1] for p in kp_roi])
        inside = bool(np.all((xs_k >= TRUE_CUR_BOX[0] - exp)
                              & (xs_k <= TRUE_CUR_BOX[2] + exp)
                              & (ys_k >= TRUE_CUR_BOX[1] - exp)
                              & (ys_k <= TRUE_CUR_BOX[3] + exp)))
    else:
        inside = False
    check('需求4：限定范围后检出的特征点全部落在 ROI 内（框外一个都不检）',
          inside, f'{len(kp_roi)} 个特征点全部在 ROI 内')

    # ---- 4.7 单帧匹配的绝对耗时在可接受范围（< 1 s） ----
    t0 = time.time()
    c.match_keypoints(ref, img, roi_boxes=[TRUE_CUR_BOX])
    t_one = time.time() - t0
    check('需求4：单次匹配耗时可接受（< 1 s）',
          t_one < 1.0, f'{t_one * 1000:.0f} ms')


# ===========================================================================
def main():
    _req1()
    _req2()
    _req3()
    _req4()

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
