# tools/verify_round9_acceptance.py
"""
第九轮验收脚本：逐条核对，不做简化实现。

  1  检测框信息卡右侧的绿色状态组件 / 绿色标记无需显示
  2  检测框的线条不需要太粗
  3  轨迹从检测框的一个**顶点**（船舶尾）开始绘制，而不是从中点绘制
  4  轨迹线不用检测框相同的颜色，改用鲜艳颜色（紫 / 黄 …）加以区分

真实链路：样例视频 `test_example_data/413289060示例数据片段1.mp4` 跑一遍
检测器 + 绘制层，确认尾迹在真实画面上**真的画出来了**（第 3 条曾经
"看不到"，所以必须用真实视频而不是造点来验）。

用法：
    python tools/verify_round9_acceptance.py
"""
import inspect
import os
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def _sat(c):
    """BGR 颜色的 HSV 饱和度 0~255"""
    import cv2
    hsv = cv2.cvtColor(np.uint8([[list(c)]]), cv2.COLOR_BGR2HSV)
    return int(hsv[0][0][1])


def _close(px, color, tol=26):
    return (np.abs(np.asarray(px, dtype=np.int16)
                    - np.asarray(color, dtype=np.int16)).max() <= tol)


# ===========================================================================
# 需求 1：绿色状态组件移除
# ===========================================================================
section('需求1：信息卡右侧的绿色状态组件 / 绿色标记不再显示')


def _req1():
    from Core.measurement import drawing as D
    from Core.measurement.types import ShipDetectionResult

    src = inspect.getsource(D._draw_ship_label)

    # ---- 1.1 源码层面：状态胶囊整块拿掉 ----
    check('需求1：卡片绘制里不再有状态字典 / 状态胶囊',
          not any(k in src for k in ('status_map', 'status_cn', 'status_color',
                                     'chip_w', 'chip_h')), '')
    check('需求1：绘制层里不再有"确认/暂定/丢失/已移除"状态文案',
          not any(k in src for k in ('确认', '暂定', '丢失', '已移除')), '')

    # ---- 1.2 渲染层面：卡片内容与 track_status 无关 ----
    #       （旧实现会按状态画一个彩色胶囊，位置在卡片右上角）
    def _render(status):
        ship = ShipDetectionResult(
            bbox=(300, 300, 700, 520), confidence=0.87, height=6.0,
            y_water=520, y_top=300, used_distance=1500.0,
            track_id=7, track_status=status, mmsi='413289060')
        img = np.full((1080, 1920, 3), 120, np.uint8)
        rect = D._draw_ship_label(img, ship, 300, 300, 700, 520,
                                  (0, 0, 255), 34, 27)
        return img, rect

    base_img, base_rect = _render('')
    same = True
    for st in ('confirmed', 'tentative', 'lost', 'removed'):
        img_i, rect_i = _render(st)
        if rect_i != base_rect:
            same = False
            break
        if not np.array_equal(img_i[base_rect[1]:base_rect[1] + base_rect[3],
                                    base_rect[0]:base_rect[0] + base_rect[2]],
                              base_img[base_rect[1]:base_rect[1] + base_rect[3],
                                       base_rect[0]:base_rect[0] + base_rect[2]]):
            same = False
            break
    check('需求1：四种 track_status 下卡片像素完全一致（不再有状态标记）',
          same, '')

    # ---- 1.3 卡片右上角不再有高饱和绿色像素（原来的绿色胶囊位置）----
    x, y, w, h = base_rect
    roi = base_img[y:y + h, x + w - 90:x + w - 2]
    greenish = 0
    for px in roi.reshape(-1, 3):
        b, g, r = int(px[0]), int(px[1]), int(px[2])
        if g > 110 and g - r > 40 and g - b > 40:
            greenish += 1
    check('需求1：卡片右上角没有残留的绿色标记像素',
          greenish == 0, f'绿色像素 {greenish} 个')

    # ---- 1.4 回归：卡片本体该有的内容还在 ----
    src_rows = src
    check('需求1：卡片仍然显示 MMSI / 高度 / 置信度 / 距离',
          all(k in src_rows for k in ('MMSI', '高度', '置信度', '距离')), '')
    check('需求1：卡片仍然有身份色条与半透明底板',
          'glass' in src_rows.lower() or '_glass_card' in src_rows, '')


# ===========================================================================
# 需求 2：检测框线条不需要太粗
# ===========================================================================
section('需求2：检测框线条变细')


def _req2():
    from Core.measurement import drawing as D

    color = (0, 0, 255)
    img = np.full((600, 800, 3), 90, np.uint8)
    D.draw_box_with_halo(img, (200, 150), (600, 450), color, 1, 8)

    # ---- 2.1 彩色主框只有 1 px 厚 ----
    col = img[:, 400]                       # 竖直穿过上边 / 下边
    rows = [y for y in range(600)
            if _close(col[y], color, 30)]
    check('需求2：检测框彩色主线厚度为 1 px（不是 2~3 px 粗杠）',
          len(rows) == 2, f'命中行 {rows}')

    # ---- 2.2 深色压边（halo）画在框**外侧**，不占主框宽度 ----
    #      压边像素 = 比背景暗的行；断言它与主框行**完全不重叠**
    dark_rows = [y for y in range(600) if int(col[y].max()) < 82]
    outside = all(y < rows[0] for y in dark_rows if y < rows[0]) and \
        all(y > rows[-1] for y in dark_rows if y > rows[-1])
    check('需求2：深色压边画在框外侧，与主框行不重叠（主框仍是 1 px）',
          bool(dark_rows) and outside
          and not (set(dark_rows) & set(rows))
          and any(y < rows[0] for y in dark_rows)
          and any(y > rows[-1] for y in dark_rows),
          f'压边行 {dark_rows} / 主框行 {rows}')

    # ---- 2.3 四角括号长度封顶（大框上不再是一大截粗拐角）----
    img2 = np.full((1200, 1200, 3), 90, np.uint8)
    D.draw_bracket_corners(img2, (100, 100), (1100, 1100), color,
                            thickness=1, length=400, r=10)
    top = img2[100, :]
    xs = [x for x in range(1200) if _close(top[x], color, 30)]
    arms = [x for x in xs if x < 200 or x > 1000]
    left_arm = max([x for x in arms if x < 200]) - 100
    right_arm = 1100 - min([x for x in arms if x > 1000])
    check('需求2：大检测框的四角括号长度封顶在 28 px 内',
          left_arm <= 28 and right_arm <= 28,
          f'左臂 {left_arm} px，右臂 {right_arm} px')

    # ---- 2.4 一整圈的彩色像素量：细框不该"糊"成一片 ----
    img3 = np.full((800, 800, 3), 90, np.uint8)
    D.draw_box_with_halo(img3, (200, 200), (600, 600), color, 1, 8)
    D.draw_bracket_corners(img3, (200, 200), (600, 600), color,
                            thickness=1, length=400, r=8)
    n_color = int(np.count_nonzero(
        np.abs(img3.astype(np.int16) - np.asarray(color, np.int16)).max(axis=2)
        <= 30))
    # 细框一圈 ≈ 2*(400+400)=1600 px，再加四个角标 ≈ 4*28*2=224 px
    check('需求2：整框的彩色像素量符合"细线"预期（未被加粗）',
          n_color < 1600 + 4 * 28 * 2 + 120,
          f'彩色像素 {n_color} 个')

    # ---- 2.5 调用点用的线宽基准 ----
    dsrc = inspect.getsource(D.draw_results)
    check('需求2：检测框绘制用 1 px 基准线宽（base_f_thick 不放大）',
          'draw_box_with_halo(img, (x1_s, y1_s), (x2_s, y2_s),\n'
          '                           main_color, max(1, base_f_thick), radius)'
          in dsrc, '')


# ===========================================================================
# 需求 3：轨迹从检测框顶点（船尾）开始绘制
# ===========================================================================
section('需求3：轨迹从检测框顶点（船尾）起笔，不从中点')


def _req3():
    from Core.measurement import drawing as D

    # ---- 3.1 锚点表：全部落在四个顶点上 ----
    a = D._trail_anchor((100, 200, 300, 380), (1, 0))     # 向右
    b = D._trail_anchor((100, 200, 300, 380), (-1, 0))    # 向左
    c = D._trail_anchor((100, 200, 300, 380), None)       # 方向未知
    d = D._trail_anchor((100, 200, 300, 380), (0, -1))    # 向上
    e = D._trail_anchor((100, 200, 300, 380), (0, 1))     # 向下
    check('需求3：向右航行 → 锚点在左下顶点（船尾）',
          (a[0], a[1]) == (100.0, 380.0), f'{a}')
    check('需求3：向左航行 → 锚点在右下顶点（船尾）',
          (b[0], b[1]) == (300.0, 380.0), f'{b}')
    check('需求3：方向未知 → 锚点在左下顶点（默认船尾）',
          (c[0], c[1]) == (100.0, 380.0), f'{c}')
    check('需求3：向上航行 → 锚点在左下顶点（船尾在下）',
          (d[0], d[1]) == (100.0, 380.0), f'{d}')
    check('需求3：向下航行 → 锚点在左上顶点（船尾在上）',
          (e[0], e[1]) == (100.0, 200.0), f'{e}')

    # ---- 3.2 锚点永远不是底边中点 ----
    verts = {(100.0, 380.0), (300.0, 380.0), (100.0, 200.0), (300.0, 200.0)}
    mids = [(200.0, 380.0), (200.0, 200.0), (100.0, 290.0), (300.0, 290.0)]
    ok = True
    for dirv in [(1, 0), (-1, 0), (0, 1), (0, -1), (3, 1), (-2, 5), None,
                 (0, 0), (1e-9, 1e-9)]:
        p = D._trail_anchor((100, 200, 300, 380), dirv)
        if p not in verts:
            ok = False
        if p in mids:
            ok = False
    check('需求3：任意方向下锚点都取顶点，绝不取中点', ok, '')

    # ---- 3.3 画出来的轨迹真的从顶点起笔 ----
    #       一艘向右航行的船：三个历史框向右平移，尾迹应贴在**左下顶点**，
    #       而底边中点（450, 380）不该被画上。
    rects = [(300, 200, 600, 380), (320, 200, 620, 380), (340, 200, 640, 380)]
    img = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(img, {7: rects}, 1.0, 1.0, max_trails=5,
                        max_points=10, thickness=5,
                        color_map=D.assign_trail_colors([7]), wake_offset=0)
    painted = img.max(axis=2) > 30

    def _hit(px, py, rad=10):
        return bool(painted[max(0, py - rad):py + rad + 1,
                            max(0, px - rad):px + rad + 1].any())

    check('需求3：尾迹画在船尾顶点上（左下顶点有像素）',
          _hit(300, 380), '')
    check('需求3：尾迹不从底边中点起笔（中点处无像素）',
          not _hit(450, 380), '')

    # ---- 3.4 尾迹不越过船尾顶点往框中部延伸 ----
    ys, xs = np.nonzero(painted)
    xs = set(int(v) for v in xs)
    check('需求3：尾迹横向不越出船尾顶点（不会拖到检测框中段）',
          min(xs) >= 300 - 6 and max(xs) <= 340 + 6,
          f'x 范围 {min(xs)}~{max(xs)}（锚点 300~340）')

    # ---- 3.5 不再额外下沉（wake_offset = 0）----
    check('需求3：尾迹默认不再下沉（wake_offset 默认 0）',
          inspect.signature(D.draw_track_trails).parameters['wake_offset']
          .default == 0, '')
    for fn in (D.draw_results, D.draw_roi_results):
        check(f'需求3：{fn.__name__} 调用尾迹时 wake_offset=0',
              'wake_offset=0' in inspect.getsource(fn), '')

    # ---- 3.6 方向稳定：整条尾迹用同一个方向（不锯齿）----
    noisy = [(300 + (i % 2) * 3, 200, 600 + (i % 2) * 3, 380) for i in range(6)]
    img2 = np.full((500, 800, 3), 0, np.uint8)
    D.draw_track_trails(img2, {7: noisy}, 1.0, 1.0, max_trails=5,
                        max_points=10, thickness=5,
                        color_map=D.assign_trail_colors([7]), wake_offset=0)
    p2 = img2.max(axis=2) > 30
    ys2, xs2 = np.nonzero(p2)
    # 锚点只可能在左下或右下；若在同一帧里左右跳变，x 会出现中间值
    check('需求3：尾迹锚点在整条航迹上保持同一侧（不左右跳变）',
          all(min(abs(int(x) - 300), abs(int(x) - 603)) <= 6
              for x in xs2),
          f'x 范围 {int(xs2.min())}~{int(xs2.max())}')

    # ---- 3.7 真实链路：真实视频上尾迹必须真的可见 ----
    #       用**应用真实节奏**跑：视频默认 1 Hz 检测（30 fps → 每 30 帧一次），
    #       跑够 30 次检测才有 30 秒航迹，尾迹长度才和用户看到的差不多。
    video = os.path.join(ROOT, 'test_example_data', '413289060示例数据片段1.mp4')
    if not os.path.exists(video):
        check('需求3：真实样例视频存在（真实链路验证）', False, video)
        return
    import cv2
    from Core.measurement.detector import ShipDetector

    det = ShipDetector(model_path=os.path.join(ROOT, 'models', 'best.pt'))
    det.reset_tracking(True)
    det.set_draw_options(max_trail_points=30, max_trails=5, show_trails=True)
    cap = cv2.VideoCapture(video)
    frame_no = 0
    last = None
    while frame_no < 900:
        ret, frm = cap.read()
        if not ret:
            break
        if frame_no % 30 == 0:
            last = frm.copy()
            det.detect_ships(frm, distance_m=1000.0)
        frame_no += 1
    cap.release()

    trails = det.get_track_trails()
    check('需求3：真实视频跑出航迹历史点', bool(trails), f'{len(trails)} 条')
    if not trails or last is None:
        return

    # 尾迹的**空间长度**：太短就等于没画出来
    spans = []
    for k, boxes in trails.items():
        xs = [b[0] for b in boxes]
        ys = [b[3] for b in boxes]
        spans.append(max(max(xs) - min(xs), max(ys) - min(ys)))
    check('需求3：真实视频里尾迹有实际长度（不是缩成一点）',
          max(spans) >= 20, f'各航迹尾迹跨度 {spans} px')

    # 关键：两次渲染必须用**同一份检测结果**。
    #
    # 原实现是"再检测一次拿另一份 ships" —— 跟踪器会继续推进，检测框随之变化，
    # 差集里混进了**框线像素**，于是"尾迹配色 / 尾迹饱和度"两条断言量到的不再是
    # 尾迹本身。第十一轮尾迹改回**点表示**后，尾迹像素比"袋状带"少一个数量级，
    # 框线像素在差集里的占比随之变大，两条断言就此失真（实测高饱和占比 237/1341）。
    # 现改为：同一帧、同一份 ships/params，只切换 trails 参数，差集**就是**尾迹。
    import copy
    base, ships, params = det.detect_ships(last, distance_m=1000.0)
    opts = D.default_draw_options()
    img_trail = D.draw_results(base.copy(), copy.deepcopy(ships), params,
                               {'original_size': last.shape[:2]},
                               trails=trails, options=opts)
    img_plain = D.draw_results(base.copy(), copy.deepcopy(ships), params,
                               {'original_size': last.shape[:2]},
                               trails={}, options=opts)
    diff = np.abs(img_trail.astype(np.int16) - img_plain.astype(np.int16)).max(axis=2)
    changed = diff > 12
    n_changed = int(np.count_nonzero(changed))
    # 尾迹是"点表示"（一次检测 = 一个点）：30 个点 × 点半径 2 px ≈ 390 px
    # + 点间折线，故下限取 150 px —— 仍足以证明尾迹真的画到了画面上。
    check('需求3：真实视频渲染出的画面上确实画出了尾迹像素',
          n_changed > 150, f'与无尾迹画面相比变化 {n_changed} px')

    # 尾迹像素必须是**鲜艳**的（高饱和），这才叫"看得见的鲜艳轨迹"
    if n_changed:
        cp = img_trail[changed].astype(np.int16)
        sats = [_sat(tuple(int(v) for v in p)) for p in cp[::7]]
        vivid = sum(1 for s in sats if s >= 120)
        check('需求3：真实视频里的尾迹是高饱和的鲜艳色',
              vivid >= len(sats) * 0.6,
              f'高饱和像素占比 {vivid}/{len(sats)}')
        # 尾迹主色应落在尾迹调色板附近
        hits = 0
        for c in D.TRAIL_PALETTE:
            hits += int(np.count_nonzero(
                (np.abs(cp - np.asarray(c, np.int16)).max(axis=1) <= 60)))
        check('需求3：真实视频里的尾迹配色属于尾迹调色板',
              hits > n_changed * 0.3, f'命中 {hits}/{n_changed}')

    # 尾迹必须落在某个检测框的顶点附近
    if ships:
        sx1, sy1, sx2, sy2 = ships[0].bbox
        corners = [(sx1, sy1), (sx2, sy1), (sx1, sy2), (sx2, sy2)]
        near = 0
        for (cxp, cyp) in corners:
            y0 = max(0, int(cyp) - 12)
            y1 = min(img_trail.shape[0], int(cyp) + 13)
            x0 = max(0, int(cxp) - 12)
            x1 = min(img_trail.shape[1], int(cxp) + 13)
            near += int(np.count_nonzero(
                (img_trail[y0:y1, x0:x1].astype(np.int16)
                 - np.asarray(D.TRAIL_PALETTE[0], np.int16)).max(axis=2)
                <= 40))
        check('需求3：真实视频里尾迹落在检测框顶点附近（船尾角）',
              near > 0, f'顶点附近尾迹像素 {near}')


# ===========================================================================
# 需求 4：轨迹线用鲜艳颜色，与检测框颜色区分
# ===========================================================================
section('需求4：轨迹线改用鲜艳的独立配色')


def _req4():
    from Core.measurement import drawing as D

    # ---- 4.1 独立的尾迹调色板 ----
    check('需求4：存在独立的尾迹调色板 TRAIL_PALETTE',
          hasattr(D, 'TRAIL_PALETTE') and len(D.TRAIL_PALETTE) >= 8,
          f'{len(getattr(D, "TRAIL_PALETTE", ()))} 色')
    check('需求4：尾迹调色板与检测框调色板 TRACK_PALETTE 完全不重叠',
          not (set(D.TRAIL_PALETTE) & set(D.TRACK_PALETTE)), '')

    # ---- 4.2 鲜艳：整体饱和度明显高于检测框配色 ----
    sats_trail = [_sat(c) for c in D.TRAIL_PALETTE]
    sats_box = [_sat(c) for c in D.TRACK_PALETTE]
    mean_t = sum(sats_trail) / len(sats_trail)
    mean_b = sum(sats_box) / len(sats_box)
    check('需求4：尾迹配色整体饱和度显著高于检测框配色（鲜艳）',
          min(sats_trail) >= 150 and mean_t > mean_b + 50,
          f'尾迹 S {min(sats_trail)}~{max(sats_trail)}（均值 {mean_t:.0f}），'
          f'检测框 S {min(sats_box)}~{max(sats_box)}（均值 {mean_b:.0f}）')

    # ---- 4.3 真的有紫 / 黄 ----
    def _is_purple(c):
        b, g, r = c
        return r > 150 and b > 120 and g < r - 50

    def _is_yellow(c):
        b, g, r = c
        return r > 180 and g > 150 and b < 120

    check('需求4：尾迹配色里包含紫色',
          any(_is_purple(c) for c in D.TRAIL_PALETTE), '')
    check('需求4：尾迹配色里包含黄色',
          any(_is_yellow(c) for c in D.TRAIL_PALETTE), '')

    # ---- 4.4 分配函数 ----
    cmap = D.assign_trail_colors([1, 2, 3])
    check('需求4：assign_trail_colors 为不同航迹分配不同槽位',
          len(set(cmap.values())) == 3, str(cmap))
    check('需求4：assign_trail_colors 与 assign_track_colors 是两套独立函数',
          hasattr(D, 'assign_trail_colors') and hasattr(D, 'assign_track_colors')
          and D.assign_trail_colors is not D.assign_track_colors, '')

    # ---- 4.5 画出来的尾迹用的是尾迹配色，且与检测框颜色不同 ----
    tid = 7
    box_slot = D.assign_track_colors([tid])[tid]
    box_color = D._ship_color(box_slot)
    trail_slot = D.assign_trail_colors([tid])[tid]
    trail_color = D.TRAIL_PALETTE[trail_slot % len(D.TRAIL_PALETTE)]

    img = np.full((600, 900, 3), 0, np.uint8)
    D.draw_track_trails(img, {tid: [(100, 300, 400, 480),
                                    (120, 290, 420, 470),
                                    (140, 280, 440, 460)]},
                        1.0, 1.0, max_trails=5, max_points=10,
                        thickness=6, color_map=D.assign_trail_colors([tid]),
                        wake_offset=0)
    ys, xs = np.nonzero(img.max(axis=2) > 30)
    if len(xs) == 0:
        check('需求4：尾迹线颜色与检测框颜色明确区分', False, '没画出来')
        return
    px = img[ys, xs].astype(np.float64)
    bright = px[np.argmax(px.max(axis=1))]

    def _chroma(c):
        arr = np.asarray(c, dtype=np.float64)
        s = float(arr.sum())
        return (arr / s) if s > 0 else np.zeros(3)

    gap = float(np.abs(_chroma(bright) - _chroma(trail_color)).max())
    gap_box = float(np.abs(_chroma(bright) - _chroma(box_color)).max())
    check('需求4：尾迹线颜色来自尾迹调色板（与检测框颜色明确区分）',
          gap < 0.08 and gap_box > 0.12,
          f'尾迹实测 {bright.astype(int).tolist()}，'
          f'尾迹色 {list(trail_color)}（差 {gap:.3f}），'
          f'框色 {list(box_color)}（差 {gap_box:.3f}）')

    # ---- 4.6 绘制层确实用尾迹调色板 ----
    for fn in (D.draw_results, D.draw_roi_results):
        s = inspect.getsource(fn)
        check(f'需求4：{fn.__name__} 用 assign_trail_colors 给尾迹上色',
              'assign_trail_colors' in s and 'color_map=trail_color_map' in s,
              '')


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
