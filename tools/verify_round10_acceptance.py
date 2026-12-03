# tools/verify_round10_acceptance.py
"""
第十轮验收脚本：逐条核对，不做简化实现。

本轮 4 条需求：

  1  尾迹改画成"车通道样式的袋状轨迹"（近端收窄、远端张开的带）
  2  水线检测是否正确 —— 重写为"船体结构密度塌陷法"，
     并把搜索 ROI 锚定到分割出的船底（先分割、再找水线）
  3  高度必须是"改正后"的：分割顶点 → 分割底部；
     用了水线检测则是分割顶点 → 水线
  4  ROI 区域要合适，确保水线正确

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round10_acceptance.py
"""
import inspect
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
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


SAMPLE_DIR = os.path.join(ROOT, 'test_example_data')
SAMPLE_IMG = os.path.join(SAMPLE_DIR, '413289060示例数据.jpg')


def load_image(path):
    """cv2.imread 在中文路径下会失败，统一走 imdecode。"""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


# ===========================================================================
# 公共夹具：真实样例图 + 真实权重 + 真实分割 + 真实水线检测
# ===========================================================================
_STATE = {}


def build_state():
    """跑一次真实检测，把结果缓存下来给各条需求用。"""
    if _STATE:
        return _STATE
    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector
    from Core.segmentation.segmenter import ShipSegmenter

    img = load_image(SAMPLE_IMG)
    detector = ShipDetector(model_path=find_model_file('best.pt'))
    detector.use_segmentation = True
    detector.use_optical_flow = True
    _out, ships, params = detector.detect_ships(img, 100.0)
    if not ships:
        raise SystemExit('样例图没有检出目标，后续断言无法进行')

    ship = ships[0]
    bx1, by1, bx2, by2 = [int(v) for v in ship.bbox]

    # 独立复算分割（不走检测器的缓存路径）
    seg = ShipSegmenter()
    seg_result = seg.segment(img, ship.bbox, edge_roi_expand_px=12)

    _STATE.update(dict(img=img, detector=detector, ship=ship, params=params,
                       bbox=(bx1, by1, bx2, by2), seg_result=seg_result))
    return _STATE


# ===========================================================================
# 需求 1：轨迹的表示形式
#
# 第十轮做的是"车通道样式的袋状轨迹"（近端收窄、远端张开的色带）。
# **第十一轮按用户要求回退成"点表示"**：一次检测 = 一个点，点画在
# 历次检测框的船尾顶点上，点之间用一条细折线串起来。
# 因此本条的断言按"点表示"重写（袋状的"半宽单调增长"等断言已删除）。
# ===========================================================================
section('需求1：轨迹用点表示（第十一轮回退袋状色带）')


def _req1():
    from Core.measurement import drawing as D

    # ---- 1.1 一次检测 = 一个点（单框时只画出一个点状斑块）----
    one = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(one, {7: [(300, 200, 600, 380)]}, 1.0, 1.0,
                        max_trails=5, max_points=10, thickness=5,
                        color_map=D.assign_trail_colors([7]), wake_offset=0)
    p1 = one.max(axis=2) > 30
    ys1, xs1 = np.nonzero(p1)
    h1 = (int(xs1.max() - xs1.min()) + 1) if len(xs1) else 0
    w1 = (int(ys1.max() - ys1.min()) + 1) if len(ys1) else 0
    check('需求1：一次检测画出一个点（点状斑块，不是长条色带）',
          len(xs1) > 0 and h1 <= 9 and w1 <= 9,
          f'斑块 {w1}×{h1} px，{int(p1.sum())} 个像素')

    # ---- 1.2 尾迹是"点"而不是"带宽渐变的带" ----
    # 三个历史框向右平移，路径水平；垂直于路径方向的列高应当很小
    # （就是点的直径），而且**旧端与新端一样宽**（不再随年龄张开）。
    rects = [(300, 200, 600, 380), (320, 200, 620, 380), (340, 200, 640, 380)]
    img = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(img, {7: rects}, 1.0, 1.0, max_trails=5,
                        max_points=10, thickness=5,
                        color_map=D.assign_trail_colors([7]), wake_offset=0)
    painted = img.max(axis=2) > 30
    col_old = np.nonzero(painted[:, 305])[0]
    col_new = np.nonzero(painted[:, 335])[0]
    heights = [len(np.nonzero(painted[:, x])[0])
               for x in range(295, 350, 5)]
    check('需求1：尾迹是"点"（垂直于路径方向只有点那么宽，不是宽带）',
          len(col_old) >= 3 and len(col_new) >= 3 and max(heights) <= 9,
          f'旧端列高 {len(col_old)}，新端列高 {len(col_new)}，'
          f'沿线最大列高 {max(heights)}')

    # ---- 1.3 旧端与新端一样宽（没有"袋口张开"） ----
    check('需求1：点表示不再随年龄张开（旧端列高 = 新端列高）',
          abs(len(col_old) - len(col_new)) <= 2,
          f'旧端 {len(col_old)} px vs 新端 {len(col_new)} px')

    # ---- 1.4 点落在每个历史框的船尾顶点上 ----
    hit = all(painted[max(0, ay - 4):ay + 5, max(0, ax - 4):ax + 5].any()
              for ax, ay in [(300, 380), (320, 380), (340, 380)])
    check('需求1：每个检测框的船尾顶点上都画了点', hit, '')

    # ---- 1.5 颜色：第二十七轮起尾迹与检测框**同色** ----
    tid = 7
    tmap = D.assign_track_colors([tid])
    trail_color = D._ship_color(tmap[tid])
    box_color = D._ship_color(D.assign_track_colors([tid])[tid])
    ys, xs = np.nonzero(painted)
    px = img[ys, xs].astype(np.float64)
    bright = px[np.argmax(px.max(axis=1))]

    def _chroma(c):
        arr = np.asarray(c, dtype=np.float64)
        s = float(arr.sum())
        return (arr / s) if s > 0 else np.zeros(3)

    gap_trail = float(np.abs(_chroma(bright) - _chroma(trail_color)).max())
    gap_box = float(np.abs(_chroma(bright) - _chroma(box_color)).max())
    check('需求1：尾迹与检测框同色（第二十七轮新口径）',
          gap_trail < 0.08 and gap_box < 0.08,
          f'实测 {bright.astype(int).tolist()}，尾迹色 {list(trail_color)}'
          f'（差 {gap_trail:.3f}），框色 {list(box_color)}（差 {gap_box:.3f}）')

    # ---- 1.6 滑动窗口仍生效：超出 N 的最早点位被丢弃 ----
    boxes = [(300 - 20 * i, 200 - 6 * i, 600 - 20 * i, 380 - 6 * i)
             for i in range(10)]
    img2 = np.full((600, 900, 3), 0, np.uint8)
    D.draw_track_trails(img2, {tid: boxes}, 1.0, 1.0, max_trails=5,
                        max_points=3, thickness=6, color_map=tmap, wake_offset=0)
    ys2, xs2 = np.nonzero(img2.max(axis=2) > 30)
    oldest_drawn = int(np.count_nonzero(xs2 > 500))
    check('需求1：滑动窗口仍生效（超出 N 的最早点位被丢弃）',
          oldest_drawn == 0 and int(xs2.max()) < 500,
          f'最旧点位残留 {oldest_drawn} px，最大 x={int(xs2.max())}')

    # ---- 1.7 不画方向箭头 / 残影框 / 采样圆环 ----
    src = inspect.getsource(D.draw_track_trails).lower()
    check('需求1：尾迹里没有方向箭头 / 残影框 / 采样圆环',
          'arrow' not in src and 'rounded_rectangle' not in src
          and 'ellipse' not in src, '')


# ===========================================================================
# 需求 2：水线检测是否正确
# ===========================================================================
section('需求2：水线检测正确性（结构密度塌陷法 + 先验锚定 ROI）')


def _req2():
    st = build_state()
    ship = st['ship']
    bx1, by1, bx2, by2 = st['bbox']
    img = st['img']

    seg_bottom = int(st['seg_result'].y_bottom)
    seg_top = int(st['seg_result'].y_top)
    y_water = int(ship.y_water)

    # ---- 2.1 检出的水线与分割出的船底一致（互相印证） ----
    check('需求2：水线检出行与分割掩膜底边相差 ≤ 6 px（两者互相印证）',
          abs(y_water - seg_bottom) <= 6,
          f'水线 {y_water} / 分割底边 {seg_bottom} / 差 {abs(y_water - seg_bottom)} px')

    # ---- 2.2 检出行不再是"边缘密度峰值行"（旧算法所在） ----
    # 独立复算：同样的预处理 + 同样的行投影，找峰值行
    roi_x1, roi_y1, roi_x2, roi_y2 = ship.waterline_roi
    roi = img[roi_y1:roi_y2, roi_x1:roi_x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    blurred = cv2.GaussianBlur(clahe.apply(gray), (5, 5), 0)
    edges = cv2.Canny(blurred, 20, 80)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    counts = np.sum(edges > 0, axis=1).astype(np.float64)
    smooth = np.convolve(counts, np.ones(3) / 3.0, mode='same')
    peak_row = roi_y1 + int(np.argmax(smooth))
    check('需求2：水线检出行不再是边缘密度峰值行（旧 argmax 算法的落点）',
          abs(y_water - peak_row) >= 5,
          f'新算法 {y_water} vs 峰值行 {peak_row}（差 {abs(y_water - peak_row)} px）')

    # ---- 2.3 新算法的落点就在"密度塌陷"处（独立复算核对） ----
    peak_val = float(smooth.max())
    strong = smooth >= 0.5 * peak_val
    level = float(np.median(smooth[strong]))
    cross = None
    for r in range(int(np.argmax(smooth)) + 1, len(smooth)):
        if smooth[r] < 0.5 * level:
            cross = r
            break
    check('需求2：独立复算的"结构密度塌陷行"与检出水线一致（≤ 3 px）',
          cross is not None and abs(roi_y1 + cross - y_water) <= 3,
          f'复算塌陷行 {roi_y1 + cross if cross is not None else None} / '
          f'检出水线 {y_water}')

    # ---- 2.4 高度比旧算法更长（旧算法截在船体中段） ----
    old_px = peak_row - seg_top
    new_px = y_water - seg_top
    check('需求2：水线修正后像素高度比旧算法更长（不再截在船体中段）',
          new_px > old_px,
          f'分割顶 {seg_top}：旧 {old_px} px → 新 {new_px} px')

    # ---- 2.5 置信度是"算出来"的，不是写死的常数 ----
    conf = float((ship.edge_info or {}).get('waterline_confidence', 0.0))
    check('需求2：水线置信度由检测证据算出（不是固定的 0.8）',
          0.0 < conf < 1.0 and abs(conf - 0.8) > 1e-6,
          f'置信度 {conf:.3f}')

    # 同一个提取器，在**有分割先验**与**没有先验**时，置信度应当不同。
    #
    # 第十一轮：先验（分割底边）不再用来"锚定 ROI"，只用于置信度与
    # 验收闸门；ROI 恒定锚在检测框底边（ROI-B）。所以这里比较的是
    # prior_bottom 有无，而不是 anchor_bottom 有无。
    from Core.waterline.optical_flow import ShipEdgeExtractor
    ex = ShipEdgeExtractor(use_optical_flow=False)
    ex.set_shared_model(st['detector'].model)
    _l, _r, info_no_prior = ex.waterline_detector.process_box(
        img, st['bbox'], prior_bottom=None)
    _l2, _r2, info_prior = ex.waterline_detector.process_box(
        img, st['bbox'], prior_bottom=seg_bottom)
    conf_prior = float(info_prior['confidence']) if info_prior else 0.0
    conf_none = float(info_no_prior['confidence']) if info_no_prior else 0.0
    check('需求2：置信度随证据变化（有先验时更高，无先验时更低）',
          conf_prior > conf_none > 0.0,
          f'有先验 {conf_prior:.3f} / 无先验 {conf_none:.3f}')

    # ---- 2.6 没有先验时也能定位到真实船底（不依赖分割） ----
    y_no_prior = int(info_no_prior['y']) if info_no_prior else -1
    check('需求2：没有分割先验时，水线检测仍能定位到船底（± 6 px）',
          abs(y_no_prior - seg_bottom) <= 6,
          f'无先验检出 {y_no_prior} / 分割底边 {seg_bottom}')

    # ---- 2.7 空白图不得给出水线 ----
    blank = np.full_like(img, 200)
    _l3, _r3, info_blank = ex.waterline_detector.process_box(
        blank, st['bbox'], anchor_bottom=seg_bottom)
    check('需求2：没有船体结构时（纯色图）不给出水线',
          info_blank is None, '')

    # ---- 2.8 检测链路的顺序：先分割、再找水线 ----
    src = inspect.getsource(type(st['detector']).__module__ and
                            __import__('Core.measurement.detector',
                                       fromlist=['ShipDetector']).ShipDetector
                            ._process_detection)
    i_seg = src.find('self.segmenter.segment(')
    i_wl = src.find('extract_refined_edges(')
    check('需求2：检测链路先分割、后找水线（水线 ROI 才能锚在真实船底上）',
          0 < i_seg < i_wl,
          f'segment@{i_seg} < extract_refined_edges@{i_wl}')


# ===========================================================================
# 需求 3：高度必须是"改正后"的
# ===========================================================================
section('需求3：高度取改正后的（分割顶点 → 分割底部 / 水线）')


def _req3():
    st = build_state()
    ship = st['ship']
    bx1, by1, bx2, by2 = st['bbox']

    # ---- 3.1 测高用的像素高度 = 精化后的上下边缘 ----
    px_final = int(ship.y_water) - int(ship.y_top)
    px_bbox = by2 - by1          # 检测框的**高度**（不是宽度）
    check('需求3：测高像素高度取自精化边缘（分割顶点 → 水线），不是检测框',
          px_final == int(ship.y_water) - int(ship.y_top)
          and px_final != px_bbox,
          f'精化 {px_final} px vs 检测框 {px_bbox} px')

    # ---- 3.2 上报的高度与精化像素高度成正比（不是检测框高度） ----
    expect = float(ship.raw_height) * px_final / max(1, px_bbox)
    check('需求3：上报高度按"精化像素高度 / 检测框像素高度"放大（改正生效）',
          abs(float(ship.height) - expect) < 0.05,
          f'上报 {ship.height} m / 期望 {expect:.3f} m / 改正前 {ship.raw_height} m')

    # ---- 3.3 改正前 / 改正后两列不再恒等 ----
    check('需求3：改正前（检测框）与改正后（精化边缘）两列不相等',
          abs(float(ship.height) - float(ship.raw_height)) > 1e-6,
          f'改正前 {ship.raw_height} m / 改正后 {ship.height} m')

    # ---- 3.4 关掉误差改正时，高度仍应是精化高度 ----
    from Core.utils.app_paths import find_model_file
    from Core.measurement.detector import ShipDetector
    det2 = ShipDetector(model_path=find_model_file('best.pt'),
                        use_error_correction=False)
    det2.use_segmentation = True
    det2.use_optical_flow = True
    _o2, ships2, _p2 = det2.detect_ships(st['img'], 100.0)
    s2 = ships2[0]
    px2 = int(s2.y_water) - int(s2.y_top)
    expect2 = float(s2.raw_height) * px2 / max(1, px_bbox)
    check('需求3：关闭误差改正后，高度仍是精化高度（不再退回检测框高度）',
          abs(float(s2.height) - expect2) < 0.05
          and abs(float(s2.height) - float(s2.raw_height)) > 1e-6,
          f'上报 {s2.height} m / 期望 {expect2:.3f} m / 改正前 {s2.raw_height} m')

    # ---- 3.5 边缘来源标注正确 ----
    seg_info = ship.segmentation_info or {}
    check('需求3：下边缘来源标注为水线检测，上边缘标注为分割',
          seg_info.get('bottom_source') == 'waterline'
          and str(seg_info.get('top_source', '')).startswith('segmentation'),
          f'上 {seg_info.get("top_source")} / 下 {seg_info.get("bottom_source")}')

    # ---- 3.6 没有水线时，高度退化为"分割顶点 → 分割底部" ----
    det3 = ShipDetector(model_path=find_model_file('best.pt'))
    det3.use_segmentation = True
    det3.use_waterline_detection = False
    _o3, ships3, _p3 = det3.detect_ships(st['img'], 100.0)
    s3 = ships3[0]
    seg_bottom = int(st['seg_result'].y_bottom)
    check('需求3：不启用水线检测时，下边缘取分割底部',
          int(s3.y_water) == seg_bottom,
          f'水线 {s3.y_water} / 分割底边 {seg_bottom}')
    check('需求3：不启用水线检测时，高度 = 分割顶点 → 分割底部',
          int(s3.y_top) == int(st['seg_result'].y_top),
          f'上边缘 {s3.y_top} / 分割顶 {st["seg_result"].y_top}')


# ===========================================================================
# 需求 4：ROI 区域要合适
#
# **第二十七轮（需求4）改写本组断言**（旧口径被新需求取代）：
#
# 旧口径（第十一轮）：ROI 锚在检测框底边，向上至少留 30 px、向下留 10 px 以上，
#                     扩展量是写死的 30 / 15。
# 新口径（第二十七轮）："水线检测的范围不要太大，就按照我设置的边缘 ROI 扩展中的
#                     数值进行优化下边缘的提取；而且只在检测框的底边上下扩展该
#                     数值，然后在这个区域内进行" ——
#                     扩展量 = 界面上的「边缘 ROI 扩展」，**上下对称**，
#                     检测只在这个窄带内进行。
# 因此"向上至少 30 px"这条断言**不再成立**（默认扩展量是 12 px），
# 改为断言"上下对称且等于用户设定的扩展量"。
# ===========================================================================
section('需求4：水线搜索 ROI 合适（第二十七轮：按「边缘ROI扩展」对称扩展）')


def _req4():
    st = build_state()
    ship = st['ship']
    seg_bottom = int(st['seg_result'].y_bottom)
    roi = ship.waterline_roi
    bx1, by1, bx2, by2 = st['bbox']
    rx1, ry1, rx2, ry2 = roi

    # ---- 4.1 ROI 覆盖分割出的船底 ----
    check('需求4：水线搜索 ROI 覆盖分割出的船底（底边落在 ROI 内）',
          ry1 <= seg_bottom <= ry2,
          f'ROI y[{ry1},{ry2}] / 船底 {seg_bottom}')

    # ---- 4.2 ROI 上下**对称**扩展（第二十七轮新口径） ----
    up_px = by2 - ry1
    down_px = ry2 - by2
    check('需求4：ROI 以检测框底边为中心上下对称扩展',
          up_px == down_px and up_px >= 8,
          f'向上 {up_px} px / 向下 {down_px} px')

    # ---- 4.3 扩展量就是「边缘 ROI 扩展」的数值 ----
    expand = int(st['detector'].seg_edge_roi_expand_px)
    check('需求4：ROI 扩展量 = 界面「边缘 ROI 扩展」的数值',
          up_px == expand and down_px == expand,
          f'ROI 扩展 {up_px}/{down_px} px / 边缘 ROI 扩展 {expand} px')

    # ---- 4.4 ROI 水平方向覆盖整条船宽 ----
    check('需求4：ROI 水平方向覆盖检测框的船体宽度',
          rx1 <= bx1 and rx2 >= bx2,
          f'ROI x[{rx1},{rx2}] / 框 x[{bx1},{bx2}]')

    # ---- 4.5 ROI 锚在检测框底边（ROI-B） ----
    from Core.waterline.optical_flow import ShipWaterlineDetector
    det = ShipWaterlineDetector(st['detector'].model)
    up = int(det.waterline_roi_up_offset)
    down = int(det.waterline_roi_down_offset)
    check('需求4：ROI 锚在检测框底边（上下各扩展一段，ROI-B）',
          ry1 == by2 - up and ry2 == by2 + down,
          f'ROI y[{ry1},{ry2}] / 框底 {by2} / 期望 [{by2 - up},{by2 + down}]')

    # ---- 4.6 默认 ROI 就是"检测框底边上下扩展"（先验不改变 ROI） ----
    roi_def = det.get_waterline_search_roi(st['bbox'], st['img'].shape)
    check('需求4：默认 ROI 以检测框底边为锚（向上 up、向下 down）',
          roi_def is not None and roi_def[3] - roi_def[1] == up + down
          and roi_def[3] - by2 == down,
          f'ROI y[{roi_def[1]},{roi_def[3]}] / 框底 {by2}')

    # ---- 4.7 扩展量可由 set_roi_expand 改写（并同步上下） ----
    det.set_roi_expand(30)
    roi30 = det.get_waterline_search_roi(st['bbox'], st['img'].shape)
    check('需求4：扩展量可改写，且上下同步变化',
          roi30[1] == by2 - 30 and roi30[3] == by2 + 30
          and det.waterline_roi_height == 60,
          f'ROI y[{roi30[1]},{roi30[3]}] / 高 {det.waterline_roi_height}')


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
