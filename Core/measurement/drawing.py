# Core/measurement/drawing.py
"""
检测结果绘制（标注视图层）

把绘制逻辑从检测器里拆出来，让检测器只关心算法。
所有函数都是模块级函数，无状态。

**设计规范**

这一层是用户真正盯着看的东西，按"测量仪器 + macOS 视觉语言"来做：

1. **文字用 PIL 渲染，不用 OpenCV 的 Hershey 字体**
   Hershey 字体**根本不支持中文**（画出来是乱码方块），而且是 1970 年代的点阵风格，
   和界面其它部分的字体完全对不上。PIL + 微软雅黑可以渲染中英文混排、
   带抗锯齿、字重可控，和 Qt 界面里的字体是同一套字形，观感统一。

2. **标签是"玻璃卡片"，不是实心色块**
   实心高饱和色块（大面积 HSV 彩虹色）在实景照片上非常刺眼、也盖住了船体。
   改成半透明深色圆角卡片 + 左侧 3px 身份色条 + 白色文字，
   信息层级清楚，画面本身仍然可读。

3. **颜色是受控调色板，不是 HSV 彩虹**
   原来的 ``_ship_color`` 用色相环取色，相邻航迹的颜色经常撞在一起，
   而且明度不一致（有的深、有的浅）。改成固定的 macOS 语义色板，
   相邻航迹色相拉开、明度一致，且对色觉障碍友好。

4. **高度用工程标注的方式画**
   垂直尺寸线 + 两端箭头 + 上下延伸线 + 数值标签 ——
   这是机械制图里标尺寸的做法，一眼就能看出"量的是哪一段"。

5. **航迹尾迹只画最近若干条**
   全部画出来会变成一团乱麻。默认只保留最近 ``max_trails`` 条航迹、
   每条 ``max_points`` 个历史点，并且越旧越淡。
"""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .types import ShipDetectionResult

# ----------------------------------------------------------------------
# 调色板与字体
# ----------------------------------------------------------------------
#: 航迹配色（低饱和工程色板）
#:
#: 原先用的是 macOS 系统色（RGB 0,122,255 / 255,159,10 …），
#: 那些颜色**饱和度极高**，压在海面实景上非常刺眼，而且几条船并排时
#: 整幅画面像被霓虹灯刷过一样 —— 这正是"颜色太鲜亮"的来源。
#:
#: 现在统一降到中等饱和度（RGB 空间 S ≈ 40%~55%）、明度接近，
#: 相邻航迹的色相仍然拉开，保证能互相区分，但整体看起来是"仪器"而不是"广告"。
#: 数值按 **BGR** 书写（OpenCV 的通道顺序）。
TRACK_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (190, 110, 38),    # 蓝   RGB(38,110,190)
    (28, 122, 198),    # 橙   RGB(198,122,28)
    (78, 145, 46),     # 绿   RGB(46,145,78)
    (66, 76, 198),     # 红   RGB(198,76,66)
    (186, 92, 140),    # 紫   RGB(140,92,186)
    (44, 158, 178),    # 赭黄 RGB(178,158,44)
    (148, 138, 44),    # 青   RGB(44,138,148)
    (150, 112, 196),   # 粉   RGB(196,112,150)
    (136, 130, 128),   # 灰   RGB(128,130,136)
    (108, 126, 36),    # 深绿 RGB(36,126,108)
    (128, 108, 36),    # 深青 RGB(36,108,128)
    (168, 84, 118),    # 深紫 RGB(118,84,168)
)

#: 尾迹专用调色板 —— **鲜艳**，与检测框调色板完全分开
#:
#: 交付要求："轨迹线不用检测框相同的颜色了，可以用一些比较鲜艳的颜色，
#: 比如紫色、黄色等等，可以区分"。
#:
#: 所以尾迹不再跟随检测框的颜色，而是另用一张**高饱和**的表：
#: 紫 / 黄 / 品红 / 青 / 橙 / 亮绿…… 一眼就能和那条细检测框区分开，
#: 同时不同船的尾迹之间也互相区分得开。
#: 数值按 **BGR** 书写。
TRAIL_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (255, 64, 176),    # 紫   RGB(176,64,255)
    (0, 208, 255),     # 黄   RGB(255,208,0)
    (255, 40, 120),    # 品红 RGB(120,40,255)
    (255, 224, 0),     # 青   RGB(0,224,255)
    (0, 96, 255),      # 橙红 RGB(255,96,0)
    (0, 255, 140),     # 亮绿 RGB(140,255,0)
    (180, 0, 255),     # 蓝紫 RGB(255,0,180)
    (60, 255, 255),    # 柠檬 RGB(255,255,60)
)

#: 分割精化边缘（上下边缘线）—— 橙，低饱和
EDGE_COLOR: Tuple[int, int, int] = (30, 140, 235)
#: 精化后的水线 —— 红，低饱和
WATERLINE_COLOR: Tuple[int, int, int] = (215, 65, 58)
#: 水线搜索 ROI —— 蓝，低饱和
ROI_COLOR: Tuple[int, int, int] = (200, 120, 40)
#: 检测框的深色压边（把背景压下去，保证任何底色上都读得出框）
BOX_HALO_COLOR: Tuple[int, int, int] = (26, 26, 30)

#: 字体文件候选（Windows 优先，其次 Linux/macOS 常见字体）
_FONT_CANDIDATES = (
    ("C:/Windows/Fonts/msyh.ttc", 0),          # 微软雅黑 Regular
    ("C:/Windows/Fonts/msyhbd.ttc", 0),        # 微软雅黑 Bold
    ("C:/Windows/Fonts/simhei.ttf", 0),        # 黑体
    ("/System/Library/Fonts/PingFang.ttc", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
)

_FONT_CACHE: Dict[Tuple[int, bool], object] = {}
_FONT_PATH: Optional[str] = None
_FONT_PATH_BOLD: Optional[str] = None
_FONT_SEARCHED = False


def _resolve_fonts() -> Tuple[Optional[str], Optional[str]]:
    """定位常规/粗体字体文件"""
    global _FONT_PATH, _FONT_PATH_BOLD, _FONT_SEARCHED
    if _FONT_SEARCHED:
        return _FONT_PATH, _FONT_PATH_BOLD
    _FONT_SEARCHED = True
    import os
    regular = bold = None
    for path, _idx in _FONT_CANDIDATES:
        if not os.path.exists(path):
            continue
        if "bd" in os.path.basename(path).lower() and bold is None:
            bold = path
        elif regular is None:
            regular = path
    # 找不到粗体时用常规字体顶上（QFont/PIL 都能合成粗体，但没必要）
    _FONT_PATH = regular or bold
    _FONT_PATH_BOLD = bold or regular or _FONT_PATH
    return _FONT_PATH, _FONT_PATH_BOLD


def _get_font(size: int, bold: bool = False):
    """
    取得（并缓存）一个 PIL 字体对象

    找不到任何系统字体时退回 PIL 自带的位图字体 —— 宁可字小一号，
    也不能让所有标注**静默消失**（原来这里返回 None，调用方直接跳过，
    结果整张图上什么文字都没有，还查不出原因）。
    """
    key = (int(size), bool(bold))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    font = None
    try:
        from PIL import ImageFont
        regular, bold_path = _resolve_fonts()
        path = bold_path if bold else regular
        if path:
            # truetype 字号单位是像素；微软雅黑这类 TTC 需要指定索引
            font = ImageFont.truetype(path, max(8, int(size)), index=0)
        if font is None:
            font = ImageFont.load_default()
    except Exception:
        font = None
    _FONT_CACHE[key] = font
    return font


def _text_size(text: str, size: int, bold: bool = False) -> Tuple[int, int]:
    """测量文本尺寸（像素），返回 (宽, 高)"""
    font = _get_font(size, bold)
    if font is None:
        # 退化：用 OpenCV 估算（只影响无 PIL 环境的极端情况）
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                    size / 30.0, 1)
        return int(w), int(h)
    try:
        bbox = font.getbbox(text)
        return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
    except Exception:
        return len(text) * size // 2, size


def _draw_text(bgr: np.ndarray,
               xy: Tuple[int, int],
               text: str,
               size: int,
               color: Tuple[int, int, int] = (255, 255, 255),
               bold: bool = False,
               alpha: float = 1.0) -> None:
    """
    在 BGR 图像上绘制一行文字（抗锯齿、支持中文）

    :param bgr: 目标图像（原地修改）
    :param xy: 左上角坐标
    :param text: 文本
    :param size: 字号（像素）
    :param color: BGR 颜色
    :param bold: 是否粗体
    :param alpha: 不透明度（0~1）
    """
    if not text:
        return
    font = _get_font(size, bold)
    if font is None:
        # 无 PIL：退回 OpenCV（中文会变成方块，但不至于整段信息丢失）
        cv2.putText(bgr, text, xy, cv2.FONT_HERSHEY_SIMPLEX,
                    size / 30.0, color, 1, cv2.LINE_AA)
        return

    try:
        from PIL import Image, ImageDraw
    except Exception:
        return

    w, h = _text_size(text, size, bold)
    if w <= 0 or h <= 0:
        return
    # 留一点余量，避免字形被裁掉（getbbox 不含 ascender/descender 的全部留白）
    pad = max(2, size // 6)
    img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.text((pad - 0, pad - 0), text, font=font,
              fill=(int(color[2]), int(color[1]), int(color[0]),
                    int(255 * max(0.0, min(1.0, alpha)))))
    _paste_rgba(bgr, img, (xy[0] - pad, xy[1] - pad))


def _draw_text_block(bgr: np.ndarray,
                     x: int, y: int,
                     text: str,
                     size: int,
                     color: Tuple[int, int, int] = (235, 235, 240),
                     bold: bool = True) -> Optional[Tuple[int, int, int, int]]:
    """画一块**不透明**的文字底板 + 文字

    交付反馈："MMSI、置信度、高度等存在部分字体会被框遮挡" ——
    底板必须完全不透明，底下的检测框线/尺寸线才不会透上来，
    压在字上。

    :return: 底板占用的矩形 ``(x, y, w, h)``，供后面的标注避让。
    """
    if not text:
        return None
    tw, th = _text_size(text, size, bold)
    if tw <= 0 or th <= 0:
        return None
    pad = max(4, size // 4)
    x = max(0, int(x))
    y = max(0, int(y))
    H, W = bgr.shape[:2]
    x2 = min(W, x + tw + pad * 2)
    y2 = min(H, y + th + pad * 2)
    if x2 <= x or y2 <= y:
        return None
    # 不透明深色底
    bgr[y:y2, x:x2] = (24, 24, 28)
    _draw_text(bgr, (x + pad, y + pad), text, size, color, bold=bold)
    return x, y, x2 - x, y2 - y


def _paste_rgba(bgr: np.ndarray, rgba_img, xy: Tuple[int, int]) -> None:
    """把 RGBA 的 PIL 图按 alpha 混合贴到 BGR 图像上"""
    arr = np.asarray(rgba_img)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return
    ih, iw = arr.shape[:2]
    x, y = int(xy[0]), int(xy[1])
    H, W = bgr.shape[:2]
    # 裁剪到目标范围
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    dx1, dy1 = min(W, x + iw), min(H, y + ih)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sub = arr[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
    alpha = sub[:, :, 3:4].astype(np.float32) / 255.0
    if alpha.max() <= 0:
        return
    rgb = sub[:, :, :3].astype(np.float32)[:, :, ::-1]  # RGB -> BGR
    region = bgr[dy0:dy1, dx0:dx1].astype(np.float32)
    bgr[dy0:dy1, dx0:dx1] = (rgb * alpha + region * (1.0 - alpha)).astype(np.uint8)


# ----------------------------------------------------------------------
# 基础图元
# ----------------------------------------------------------------------
def draw_arrow(img: np.ndarray, start_point, end_point, color, thickness: int = 2) -> None:
    """绘制带箭头的线段"""
    cv2.arrowedLine(img, start_point, end_point, color, thickness, tipLength=0.3)


def _rounded_rect_points(x1: int, y1: int, x2: int, y2: int,
                         radius: int) -> np.ndarray:
    """生成圆角矩形的轮廓点（用于 polyline 抗锯齿描边）"""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    w, h = x2 - x1, y2 - y1
    r = max(0, min(int(radius), w // 2, h // 2))
    if r <= 0:
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                        dtype=np.int32).reshape(-1, 1, 2)

    # 用足够密的点拟合圆角，描边才不会出现折线感。
    # 四个圆角的圆心与角度区间必须严格对应，写错一个圆心就会画成"缺角"。
    steps = max(4, r // 2)
    corners = (
        ((x1 + r, y1 + r), np.pi, 1.5 * np.pi),   # 左上
        ((x2 - r, y1 + r), 1.5 * np.pi, 2 * np.pi),  # 右上
        ((x2 - r, y2 - r), 0.0, 0.5 * np.pi),     # 右下
        ((x1 + r, y2 - r), 0.5 * np.pi, np.pi),   # 左下
    )
    pts = []
    for (cx, cy), start, end in corners:
        for i in range(steps + 1):
            a = start + (end - start) * i / steps
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(pts, dtype=np.int32).reshape(-1, 1, 2)


def draw_rounded_rectangle(img: np.ndarray,
                           pt1, pt2,
                           color, thickness: int,
                           r: int) -> None:
    """绘制圆角矩形（抗锯齿）"""
    pts = _rounded_rect_points(pt1[0], pt1[1], pt2[0], pt2[1], r)
    if thickness <= 0:
        cv2.fillPoly(img, [pts], color)
    else:
        cv2.polylines(img, [pts], True, color, int(thickness), cv2.LINE_AA)


def draw_box_with_halo(img: np.ndarray,
                       pt1, pt2,
                       color, thickness: int,
                       r: int) -> None:
    """
    画一个"看得清"但**不笨重**的检测框

    直接在船体上画一圈细线，两种情况下都会糊掉：

    * 船体本身是深色 → 亮色细线还行，但 1~2 px 太弱；
    * 船体是浅色（白船壳）→ 同色系细线直接消失。

    所以这里先描一圈**深色描边（halo）**把背景压下去，再画彩色主框，
    任何底色上都能读出来。描边本身也是抗锯齿的。

    **halo 画在框的外侧**（比主框外扩 1 px），而不是垫在主框底下：
    垫在底下时，halo 会把主框的宽度"顶"成两倍粗（1080p 下 1 px 主框
    看上去是一条 3 px 的黑杠），用户反馈"检测框的线条不需要太粗"。
    现在主框始终是 1 px 的细线，深色压边只是**贴着框外的一圈发丝线**，
    边界清楚、但不笨重。
    """
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    if x2 <= x1 or y2 <= y1:
        return
    t = max(1, int(thickness))
    # 深色 halo：画在框**外侧**一圈，把底色压下去，但不吃主框的宽度
    draw_rounded_rectangle(img, (x1 - 1, y1 - 1), (x2 + 1, y2 + 1),
                           BOX_HALO_COLOR, t, r + 1)
    # 彩色主框（保持细）
    draw_rounded_rectangle(img, (x1, y1), (x2, y2), color, t, r)


def draw_bracket_corners(img: np.ndarray,
                         pt1, pt2,
                         color, thickness: int = 2,
                         length: int = 14,
                         r: int = 8) -> None:
    """
    画 macOS 风格的"四角括号"

    只在检测框的四个角画一小段折线，中间留空 ——
    既保留了"框住目标"的信息，又不会在细长的桅杆上画出一条大横线，
    视觉上比整圈描边干净得多（macOS 辅助功能、开发者工具都是这种画法）。

    **角部长度要克制**：早先按边的 24% 取，遇上大船就是一条几百像素的
    粗拐角，看着比主框还笨重（用户反馈"检测框的线条不需要太粗"）。
    现在按边长比例取值并**封顶 28 px**，大框小框都是一小撮干净的角标。
    """
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    w = x2 - x1
    h = y2 - y1
    if w <= 2 or h <= 2:
        return
    # 角部长度：不超过边长的一半，也不超过 28 px（免得大框上像粗拐角）
    cap = 28
    lx = max(4, min(int(length), w // 2, cap))
    ly = max(4, min(int(length), h // 2, cap))
    t = max(1, int(thickness))

    # 四条"半框"：左上、右上、右下、左下
    corners = (
        # (起点, 终点)
        ((x1 + lx, y1), (x1, y1)),          # 左上：水平段
        ((x1, y1 + ly), (x1, y1)),          # 左上：垂直段
        ((x2 - lx, y1), (x2, y1)),          # 右上：水平段
        ((x2, y1 + ly), (x2, y1)),          # 右上：垂直段
        ((x2 - lx, y2), (x2, y2)),          # 右下：水平段
        ((x2, y2 - ly), (x2, y2)),          # 右下：垂直段
        ((x1 + lx, y2), (x1, y2)),          # 左下：水平段
        ((x1, y2 - ly), (x1, y2)),          # 左下：垂直段
    )
    for p1, p2 in corners:
        cv2.line(img, p1, p2, color, t, cv2.LINE_AA)


def draw_dotted_line(img: np.ndarray, pt1, pt2, color, thickness: int = 1, gap: int = 10) -> None:
    """绘制虚线（点线）"""
    x1, y1 = pt1
    x2, y2 = pt2
    dist = float(np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2))
    if dist <= 0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist

    pos = 0.0
    while pos < dist:
        end = min(pos + gap, dist)
        cv2.line(img,
                 (int(x1 + dx * pos), int(y1 + dy * pos)),
                 (int(x1 + dx * end), int(y1 + dy * end)),
                 color, thickness, cv2.LINE_AA)
        pos += gap * 2


def draw_dotted_rect(img: np.ndarray, pt1, pt2, color, thickness: int = 1, gap: int = 10) -> None:
    """绘制虚线矩形"""
    x1, y1 = pt1
    x2, y2 = pt2
    draw_dotted_line(img, (x1, y1), (x2, y1), color, thickness, gap)
    draw_dotted_line(img, (x2, y1), (x2, y2), color, thickness, gap)
    draw_dotted_line(img, (x2, y2), (x1, y2), color, thickness, gap)
    draw_dotted_line(img, (x1, y2), (x1, y1), color, thickness, gap)


def _ship_color(index: int) -> tuple:
    """
    为每艘船生成颜色（受控调色板）

    :param index: 航迹编号或列表下标
    :return: BGR 颜色元组
    """
    if index < 0:
        index = 0
    return TRACK_PALETTE[index % len(TRACK_PALETTE)]


def _trail_anchor(rect: Tuple[float, float, float, float],
                  direction: Optional[Tuple[float, float]] = None
                  ) -> Tuple[float, float]:
    """航迹点的锚点：检测框的**顶点**（船尾那一角）

    交付要求："轨迹应该从检测框的一个顶点开始绘制（船舶尾），而不是从中点绘制"。

    早先取的是**底边中点**，于是尾迹从船肚子底下冒出来，既看不出是哪一端
    是船尾，贴在船尾下方时也常常被船体本身盖住。现在锚点一律落在
    检测框的**四个顶点之一**，且是**船尾那一角**：

    ==================  ===================
    运动方向            锚点（船尾顶点）
    ==================  ===================
    向右                左下角（尾部在左）
    向左                右下角（尾部在右）
    向上（远离）          左下角（尾部在下）
    向下（靠近）          左上角（尾部在上）
    方向未知              左下角（默认）
    ==================  ===================

    :param direction: 船的运动方向（图像坐标，向右为正 x、向下为正 y）
    :return: 锚点坐标 ``(x, y)``
    """
    x1, y1, x2, y2 = [float(v) for v in rect]
    if direction is None:
        return x1, float(y2)
    try:
        dx, dy = float(direction[0]), float(direction[1])
    except (TypeError, ValueError, IndexError):
        return x1, float(y2)
    if (dx * dx + dy * dy) ** 0.5 < 1e-6:
        return x1, float(y2)

    if abs(dx) >= abs(dy):
        # 横向航行：船尾在行进方向的反侧 → 取那一端的**底角**
        return (x1, float(y2)) if dx > 0 else (x2, float(y2))
    # 纵向航行：船头船尾分不出左右，但**上/下**分得出 ——
    # 往上走（远离相机）时船尾在下方，往下走（靠近相机）时船尾在上方。
    return (x1, float(y2)) if dy < 0 else (x1, float(y1))


def assign_trail_colors(track_ids: Sequence[int]) -> Dict[int, int]:
    """给每条航迹分配一个**尾迹专用**的鲜艳颜色槽位

    尾迹不再用检测框的颜色（交付要求："轨迹线不用检测框相同的颜色了，
    可以用一些比较鲜艳的颜色，比如紫色、黄色等等，可以区分"），
    这里另用一张 :data:`TRAIL_PALETTE`。

    与 :func:`assign_track_colors` 同样的策略：**每一帧里重新分配**，
    同一帧里不同航迹的尾迹颜色两两不同，帧与帧之间保持稳定。

    :param track_ids: 航迹号列表
    :return: ``{track_id: 调色板槽位}``
    """
    used: set = set()
    out: Dict[int, int] = {}
    n = len(TRAIL_PALETTE)
    for tid in track_ids:
        key = int(tid)
        if key in out:
            continue
        slot = (key if key >= 0 else 0) % n
        for _ in range(n):
            if slot not in used:
                break
            slot = (slot + 1) % n
        used.add(slot)
        out[key] = slot
    return out


def assign_track_colors(track_ids: Sequence[int]) -> Dict[int, int]:
    """给每个航迹号分配一个**互不重复**的调色板槽位

    交付要求："不同船舶，标记颜色不同"。

    直接用 ``track_id % 12`` 取色是不够的：航迹号是**全局递增**的
    （切视频也不重置，否则数据库里同号航迹会互相覆盖），
    所以跑久了之后同时在场的两条船完全可能拿到同一个槽位 ——
    航迹 1 和航迹 13 都是橙色，用户根本分不出哪条框是哪艘船。

    这里在**每一帧里**重新分配：优先按航迹号取槽位，撞上了就往后找
    一个还没被占用的槽位。同一帧里颜色两两不同，帧与帧之间也保持稳定
    （槽位跟着航迹号走，只有真的撞车时才顺延）。
    """
    used: set = set()
    out: Dict[int, int] = {}
    n = len(TRACK_PALETTE)
    for tid in track_ids:
        key = int(tid)
        if key in out:
            continue
        slot = (key if key >= 0 else 0) % n
        for _ in range(n):
            if slot not in used:
                break
            slot = (slot + 1) % n
        used.add(slot)
        out[key] = slot
    return out


# ----------------------------------------------------------------------
# 航迹尾迹
# ----------------------------------------------------------------------
def draw_track_trails(img: np.ndarray,
                      trails: Optional[Dict[int, Sequence[Tuple[int, int, int, int]]]],
                      scale_x: float = 1.0,
                      scale_y: float = 1.0,
                      max_trails: int = 5,
                      max_points: int = 40,
                      thickness: int = 2,
                      color_map: Optional[Dict[int, int]] = None,
                      wake_offset: int = 0) -> None:
    """
    从检测框的**船尾顶点**出发，绘制历史航迹尾迹（**点表示**）

    交付要求：

    * "轨迹应该从检测框的一个顶点开始绘制（船舶尾），而不是从中点绘制"
      —— 锚点取检测框的**顶点**（见 :func:`_trail_anchor`），而不是底边中点；
    * "轨迹线不用检测框相同的颜色了，可以用一些比较鲜艳的颜色，
      比如紫色、黄色等等，可以区分"
      —— 尾迹另用 :data:`TRAIL_PALETTE`（鲜艳），与检测框颜色区分；
    * "轨迹显示还是用点表示吧"（第十一轮）
      —— 第十轮做过的"袋状 / 车通道式"色带**回退**：尾迹重新用**点**表示，
      一次检测 = 一个点，画在历次检测框的船尾顶点上；点之间用一条细折线
      串起来（只是把点连成航迹，不做带宽渐变的色块）。
    * **不画**残影框、方向标记、采样圆环 —— 那些都是"多余的"。

    :param img: 目标图像（原地修改）
    :param trails: ``{track_id: [(x1,y1,x2,y2), ...]}``，按时间顺序（旧 → 新）
    :param scale_x: 横坐标缩放（原图 → 显示图）
    :param scale_y: 纵坐标缩放
    :param max_trails: 最多画多少条航迹（取 track_id 最大的）
    :param max_points: 每条航迹最多画多少个历史点
    :param thickness: 线的粗细（同时决定点的大小）
    :param color_map: 航迹号 → **尾迹调色板**槽位（:func:`assign_trail_colors`）
    :param wake_offset: 额外的下移量（显示像素）。默认 0 —— 尾迹就从
        检测框的顶点出发，不额外下沉
    """
    if not trails or img is None:
        return

    # 只保留最近的若干条航迹
    items = sorted(trails.items(), key=lambda kv: kv[0], reverse=True)
    items = items[:max(1, int(max_trails))]
    if not items:
        return

    for track_id, boxes in items:
        if not boxes:
            continue
        boxes = list(boxes)[-int(max_points):]
        rects = []
        centres = []
        for box in boxes:
            x1, y1, x2, y2 = box
            rx1, ry1 = float(x1 * scale_x), float(y1 * scale_y)
            rx2, ry2 = float(x2 * scale_x), float(y2 * scale_y)
            rects.append((rx1, ry1, rx2, ry2))
            centres.append(((rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5))

        # ---- 整条航迹用**同一个**运动方向 ----
        #
        # 早先按"每一步的位移"取方向：船在原地时每步只有 1~2 px 的抖动，
        # 正负号随机，锚点就在左下角 / 右下角之间来回跳，尾迹画成锯齿。
        # 现在用**净位移**（最老点 → 最新点）定一次方向，整条尾迹的锚点
        # 全部落在同一侧的顶点上；净位移为 0（船没动）时退回最近一次
        # 有效方向，再不行就用默认方向。
        net_dx = centres[-1][0] - centres[0][0]
        net_dy = centres[-1][1] - centres[0][1]
        last_dir: Optional[Tuple[float, float]] = None
        best_step = 0.0
        best_dir: Optional[Tuple[float, float]] = None
        for i in range(len(centres) - 1):
            dx = centres[i + 1][0] - centres[i][0]
            dy = centres[i + 1][1] - centres[i][1]
            step = (dx * dx + dy * dy) ** 0.5
            if step >= 1e-6:
                last_dir = (dx, dy)
            if step > best_step:
                best_step = step
                best_dir = (dx, dy)
        if (net_dx * net_dx + net_dy * net_dy) ** 0.5 >= 1e-6:
            direction: Tuple[float, float] = (net_dx, net_dy)
        elif last_dir is not None:
            direction = last_dir
        elif best_dir is not None:
            direction = best_dir
        else:
            direction = (1.0, 0.0)

        pts: List[Tuple[float, float]] = []
        for (rx1, ry1, rx2, ry2) in rects:
            # 锚点 = 检测框的**船尾顶点**
            ax, ay = _trail_anchor((rx1, ry1, rx2, ry2), direction)
            pts.append((ax, ay + float(wake_offset)))
        if not pts:
            continue

        color = TRAIL_PALETTE[_color_slot(track_id, color_map)
                              % len(TRAIL_PALETTE)]
        bgr = (int(color[0]), int(color[1]), int(color[2]))

        # ---- 点表示：一次检测一个点 + 一条把点串起来的细折线 ----
        #
        # 第十一轮："轨迹显示还是用点表示吧" —— 第十轮做的袋状色带回退。
        # 点画在历次检测框的**船尾顶点**上（锚点），点的大小随 thickness 走，
        # 折线只负责把点连成航迹，不再做带宽渐变的填充。
        line_w = max(3, int(thickness))
        dot_r = max(2, int(thickness) // 2)

        ipoints = np.array([[int(round(px)), int(round(py))]
                            for (px, py) in pts], dtype=np.int32)
        if len(ipoints) >= 2:
            cv2.polylines(img, [ipoints], False, bgr, line_w, cv2.LINE_AA)
        for (px, py) in ipoints:
            cv2.circle(img, (int(px), int(py)), dot_r, bgr, -1, cv2.LINE_AA)


def radius_of(thickness: int) -> int:
    """由线宽推一个合适的圆角半径（供残影框使用）"""
    try:
        t = int(thickness)
    except Exception:
        t = 2
    return max(3, t * 2)


def _color_slot(track_id: int,
                color_map: Optional[Dict[int, int]]) -> int:
    """取航迹对应的调色板槽位（有配色表就用表里的，否则按航迹号推）"""
    if color_map:
        try:
            return int(color_map.get(int(track_id), int(track_id)))
        except (TypeError, ValueError):
            pass
    return int(track_id)


# ----------------------------------------------------------------------
# 姿态改正的匹配点可视化
# ----------------------------------------------------------------------
#: 匹配特征点颜色（BGR）：低饱和翠绿，与检测框的橙/蓝区分开
MATCH_POINT_COLOR: Tuple[int, int, int] = (120, 210, 150)


def draw_match_points(img: np.ndarray,
                      points: Sequence[Tuple[float, float]],
                      color: Tuple[int, int, int] = MATCH_POINT_COLOR,
                      radius: int = 5,
                      thickness: int = 2,
                      caption: str = '') -> int:
    """
    在图上标出参与姿态改正匹配的特征点

    图片模式下用户要直观确认"参考图与待测图是不是真的匹配上了"，
    所以把 ORB 匹配上的点画出来：图上有几个绿点、点分布是否合理，
    一眼就能看出匹配靠不靠谱。

    :param img: 目标图像（原地修改）
    :param points: 特征点坐标 ``[(x, y), ...]``（原图像素坐标）
    :param color: 点的颜色（BGR）
    :param radius: 点半径（像素）
    :param thickness: 圆环线宽
    :param caption: 左上角说明文字（例如"参考图 · 匹配 128 点"）
    :return: 实际画出的点数
    """
    if img is None or not points:
        return 0
    try:
        h, w = img.shape[:2]
        scale = max(0.6, min(w, h) / 1000.0)
        r = max(3, int(round(radius * scale)))
        th = max(1, int(round(thickness * scale)))

        drawn = 0
        for pt in points:
            try:
                x = int(round(float(pt[0])))
                y = int(round(float(pt[1])))
            except (TypeError, ValueError, IndexError):
                continue
            if x < -r or y < -r or x > w + r or y > h + r:
                continue
            cv2.circle(img, (x, y), r, color, th, cv2.LINE_AA)
            drawn += 1

        if caption:
            fs = max(11, int(round(13 * scale)))
            _draw_text(img, (max(4, int(12 * scale)), max(4, int(12 * scale))),
                       caption, fs, (235, 235, 240), bold=True)
        return drawn
    except Exception:
        return 0


# ----------------------------------------------------------------------
# 标签卡片
# ----------------------------------------------------------------------
def _glass_card(width: int, height: int,
                accent: Tuple[int, int, int],
                radius: int = 8,
                bar_width: int = 3,
                alpha: int = 205) -> object:
    """
    生成一张信息卡片（深色圆角矩形 + 左侧身份色条）

    - 底色**半透明**（205）：交付需求"可增加半透明底色，提升在船体、
      水面背景下的可读性"。早先完全不透明的做法有个副作用 ——
      卡片压在船体上时把船身涂成一块死黑，细节全没了；
      半透明既压得住底图的杂乱纹理，又不至于完全挡住船体。
    - 卡片现在**整体位于检测框外侧**（框内不可能有卡片），
      因此"框线透上来压住字"的问题不再存在 —— 半透明是安全的。
    - 额外描一圈**亮色边框**：卡片压在船体/水面上时也能看清边界。
    """
    from PIL import Image, ImageDraw
    img = Image.new("RGBA", (max(1, width), max(1, height)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, width - 1, height - 1),
                           radius=radius, fill=(20, 20, 24, alpha))
    # 细边框（半透明白），保证在任何底色上都有边界
    draw.rounded_rectangle((0, 0, width - 1, height - 1),
                           radius=radius, outline=(255, 255, 255, 90), width=1)
    # 左侧身份色条（只画左侧一段，保持圆角）
    draw.rounded_rectangle((0, 0, bar_width + radius, height - 1),
                           radius=radius,
                           fill=(int(accent[2]), int(accent[1]), int(accent[0]), 255))
    # 色条右侧再补一段方角，保证与卡片主体齐平
    draw.rectangle((bar_width, 0, bar_width + radius, height - 1),
                   fill=(int(accent[2]), int(accent[1]), int(accent[0]), 255))
    return img


def _draw_label_card(img: np.ndarray,
                     x: int, y: int,
                     lines: List[Tuple[str, int, bool, Tuple[int, int, int]]],
                     accent: Tuple[int, int, int],
                     pad: int = 9,
                     line_gap: int = 5,
                     radius: int = 8) -> Tuple[int, int]:
    """
    绘制一张标签卡片

    :param lines: ``[(文本, 字号, 是否粗体, BGR颜色), ...]``
    :return: 卡片尺寸 (宽, 高)
    """
    if not lines:
        return 0, 0
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return 0, 0

    sizes = []
    for text, size, bold, _c in lines:
        w, h = _text_size(text, size, bold)
        sizes.append((w, h))
    content_w = max(s[0] for s in sizes)
    content_h = sum(s[1] for s in sizes) + line_gap * (len(lines) - 1)

    card_w = content_w + pad * 2 + 4
    card_h = content_h + pad * 2
    card = _glass_card(card_w, card_h, accent, radius=radius)

    draw = ImageDraw.Draw(card)
    cur_y = pad
    for (text, size, bold, color), (_w, h) in zip(lines, sizes):
        font = _get_font(size, bold)
        if font is None:
            cur_y += h + line_gap
            continue
        draw.text((pad + 4, cur_y), text, font=font,
                  fill=(int(color[2]), int(color[1]), int(color[0]), 255))
        cur_y += h + line_gap

    _paste_rgba(img, card, (int(x), int(y)))
    return card_w, card_h


# ----------------------------------------------------------------------
# 主绘制
# ----------------------------------------------------------------------
def draw_results(img: np.ndarray,
                 ships_info: List[ShipDetectionResult],
                 params: Dict,
                 size_info: Dict,
                 trails: Optional[Dict[int, Sequence[Tuple[int, int, int, int]]]] = None,
                 options: Optional[Dict] = None) -> np.ndarray:
    """
    绘制检测结果

    **绘制严格分成两个阶段**（交付反馈："MMSI、置信度、高度等存在部分字体
    会被框遮挡"）：

    * **阶段一 · 几何**：分割叠加、精化边缘、检测框、航迹尾迹、尺寸线、
      水线 —— 全是"线"，一次性画完；
    * **阶段二 · 文字**：水线文字、信息卡片（MMSI / 高度 / 置信度 / 距离，
      整块落在检测框**外侧**，每项独占一行）—— 互相避让。

    以前是"逐条船画完再画下一条"，于是**后一条船的尺寸线会横穿前一条船
    已经画好的信息卡片**，卡片上的字被线压掉一截 —— 这就是"字被框遮挡"。
    现在所有几何都在所有文字之前画完，线永远压不到字。

    交付反馈："yolo检测框信息下方不再显示分割等信息" ——
    分割改进量徽标（dh 上下箭头）已整体移除，检测框下方不再有任何文字。

    :param img: 待绘制的显示图像
    :param ships_info: 检测结果列表
    :param params: 相机参数
    :param size_info: 尺寸信息（含 original_size）
    :param trails: 航迹尾迹 ``{track_id: [(x1,y1,x2,y2), ...]}``
    :param options: 绘制选项（见 :func:`default_draw_options`）
    :return: 绘制后的图像（原地修改并返回）
    """
    opts = default_draw_options()
    if options:
        opts.update(options)

    h_img, w_img = img.shape[:2]
    h_orig, w_orig = size_info.get('original_size', (h_img, w_img))
    scale_x = w_img / w_orig if w_orig > 0 else 1.0
    scale_y = h_img / h_orig if h_orig > 0 else 1.0

    # 自适应字号与粗细（按显示图的短边算，保证大图小图观感一致）
    ref = max(640, min(w_img, h_img))
    base_f_scale = max(0.6, ref / 1000.0)
    base_f_thick = max(1, int(round(ref / 1400.0)))
    fs_body = max(18, int(round(34 * base_f_scale)))
    fs_small = max(15, int(round(27 * base_f_scale)))
    radius = max(4, int(round(9 * base_f_scale)))

    # ---- 配色：同一帧里每条船必须拿到**不同**的颜色 ----
    all_track_ids: List[int] = []
    for idx, ship in enumerate(ships_info):
        tid = int(getattr(ship, 'track_id', -1) or -1)
        all_track_ids.append(tid if tid >= 0 else idx)
    if trails:
        all_track_ids.extend(int(k) for k in trails.keys())
    color_map = assign_track_colors(all_track_ids)

    boxes_scaled: List[Tuple[int, int, int, int]] = []
    seg_edges: List[Tuple[Optional[int], Optional[int]]] = []
    main_colors: List[Tuple[int, int, int]] = []

    # ==================================================================
    # 阶段一 · 几何（线）：全部先画，后面画文字时不会被任何线压住
    # ==================================================================

    # ---- 1.1 分割掩膜叠加 + 精化后的上下边缘 ----
    for idx, ship in enumerate(ships_info):
        x1, y1, x2, y2 = ship.bbox
        x1_s, y1_s = int(x1 * scale_x), int(y1 * scale_y)
        x2_s, y2_s = int(x2 * scale_x), int(y2 * scale_y)
        boxes_scaled.append((x1_s, y1_s, x2_s, y2_s))

        tid = int(getattr(ship, 'track_id', -1) or -1)
        color_index = color_map.get(tid if tid >= 0 else idx,
                                    tid if tid >= 0 else idx)
        main_colors.append(_ship_color(color_index))

        seg = ship.segmentation_info
        if opts.get('show_segmentation', True):
            draw_segmentation_overlay(img, getattr(ship, 'segmentation_mask', None),
                                      scale_x, scale_y)

        seg_top = seg_bottom = None
        if seg and seg.get('valid'):
            if seg.get('y_top') is not None:
                seg_top = int(seg['y_top'] * scale_y)
            if seg.get('y_bottom') is not None:
                seg_bottom = int(seg['y_bottom'] * scale_y)
        seg_edges.append((seg_top, seg_bottom))

        edge_color = EDGE_COLOR           # 橙：分割精化边缘
        if seg_top is not None:
            cv2.line(img, (x1_s, seg_top), (x2_s, seg_top),
                     edge_color, max(1, base_f_thick), cv2.LINE_AA)
        if seg_bottom is not None:
            cv2.line(img, (x1_s, seg_bottom), (x2_s, seg_bottom),
                     edge_color, max(1, base_f_thick), cv2.LINE_AA)

    # ---- 1.2 检测框（深色描边压底 + 身份色圆角框 + 四角括号）----
    for idx, ship in enumerate(ships_info):
        x1_s, y1_s, x2_s, y2_s = boxes_scaled[idx]
        main_color = main_colors[idx]
        draw_box_with_halo(img, (x1_s, y1_s), (x2_s, y2_s),
                           main_color, max(1, base_f_thick), radius)
        draw_bracket_corners(
            img, (x1_s, y1_s), (x2_s, y2_s),
            main_color,
            thickness=max(1, base_f_thick),
            length=max(12, int(min(x2_s - x1_s, y2_s - y1_s) * 0.24)),
            r=radius)

    # ---- 1.3 航迹尾迹（从检测框的船尾顶点出发的鲜艳曲线）----
    #
    # 交付要求："应该从检测框的一个顶点开始绘制（船舶尾）而不是从中点绘制"，
    # "轨迹线不用检测框相同的颜色了，可以用一些比较鲜艳的颜色"。
    # 所以：锚点 = 检测框顶点（不额外下沉），配色 = 独立的尾迹鲜艳调色板。
    show_trails = bool(opts.get('show_trails', True)) and bool(trails)
    if show_trails:
        trail_color_map = assign_trail_colors(
            [int(k) for k in (trails or {}).keys()])
        draw_track_trails(
            img, trails, scale_x, scale_y,
            max_trails=int(opts.get('max_trails', 5)),
            max_points=int(opts.get('max_trail_points', 10)),
            thickness=max(5, base_f_thick * 3),
            color_map=trail_color_map,
            wake_offset=0,
        )

    # ---- 1.4 水线搜索 ROI（蓝色虚线框）----
    for idx, ship in enumerate(ships_info):
        if not ship.waterline_roi:
            continue
        rx1, ry1, rx2, ry2 = ship.waterline_roi
        rx1_s, ry1_s = int(rx1 * scale_x), int(ry1 * scale_y)
        rx2_s, ry2_s = int(rx2 * scale_x), int(ry2 * scale_y)
        draw_dotted_rect(img, (rx1_s, ry1_s), (rx2_s, ry2_s),
                         ROI_COLOR, max(1, base_f_thick), gap=14)

    # ---- 1.5 预计算文字占位（尺寸线窄条 / 水线文字）----
    box_rects = [(bx1, by1, bx2 - bx1, by2 - by1)
                 for (bx1, by1, bx2, by2) in boxes_scaled]
    dim_layouts: List[Optional[Dict]] = []
    callout_layouts: List[Optional[Dict]] = []
    for idx, ship in enumerate(ships_info):
        x1_s, y1_s, x2_s, y2_s = boxes_scaled[idx]
        seg_top, seg_bottom = seg_edges[idx]
        foreign_boxes = [r for j, r in enumerate(box_rects) if j != idx]
        # 尺寸线只表达**像素上下沿**，与有没有测距无关：
        # 没测出高度时也应该画出来，否则用户看不到"量的是哪一段"。
        if opts.get('show_height_dimension', True):
            dim_layouts.append(_height_dimension_layout(
                img, x1_s, y1_s, x2_s, y2_s, seg_top, seg_bottom,
                base_f_thick, avoid=foreign_boxes))
        else:
            dim_layouts.append(None)
        callout_layouts.append(_waterline_callout_layout(
            img, x1_s, y1_s, x2_s, y2_s, ship, scale_y, fs_small,
            avoid=foreign_boxes))

    # ---- 1.6 尺寸线 + 水线（几何部分）----
    dim_bands: List[Tuple[int, int, int, int]] = []
    for idx, ship in enumerate(ships_info):
        x1_s, y1_s, x2_s, y2_s = boxes_scaled[idx]
        layout = dim_layouts[idx]
        if layout is not None:
            band = _draw_height_dimension(img, layout, base_f_thick)
            if band:
                dim_bands.append(band)
        layout = callout_layouts[idx]
        if layout is not None:
            wy_s = layout['wy_s']
            water_color = WATERLINE_COLOR
            cv2.line(img, (x1_s - 20, wy_s), (x2_s + 20, wy_s),
                     water_color, max(1, base_f_thick), cv2.LINE_AA)
            draw_arrow(img, (x2_s + 20, wy_s), (x2_s + 24, wy_s),
                       water_color, max(1, base_f_thick))

    # ---- 1.7 姿态角点（当前帧侧）---------------------------------
    #
    # 交付反馈"视频检测时没有在检测视频中将角点检测出来并显示"：
    # 以前只在参考图（画中画）上标了参考侧的点，主画面上一个点都没有。
    # 这里把最近一次姿态改正**真正用到**的当前侧匹配点画到主画面上，
    # 与参考图上的点一一对应（同一批匹配）。
    #
    # 放在几何阶段（阶段一）：点属于"标记"，必须先画，
    # 后面的文字阶段会主动避开这些标记。
    if opts.get('show_match_points', True):
        match_pts = opts.get('match_points') or []
        scaled_pts = []
        for pt in match_pts:
            try:
                scaled_pts.append((float(pt[0]) * scale_x,
                                   float(pt[1]) * scale_y))
            except (TypeError, ValueError, IndexError):
                continue
        if scaled_pts:
            draw_match_points(img, scaled_pts,
                              caption=f'姿态角点 {len(scaled_pts)} 个')

    # ==================================================================
    # 阶段二 · 文字：互相避让，永远不会被线压住
    # ==================================================================
    # 绘制顺序：水线文字 → 信息卡片。
    # 后画的必须避开先画的，因此卡片能拿到水线文字的占位。
    chip_rects: List[Tuple[int, int, int, int]] = []

    # ---- 2.1 水线文字（不透明底块）----
    for idx, ship in enumerate(ships_info):
        x1_s, y1_s, x2_s, y2_s = boxes_scaled[idx]
        layout = callout_layouts[idx]
        if layout is None:
            continue
        foreign_boxes = [r for j, r in enumerate(box_rects) if j != idx]
        # 重新算一次位置：这次把已经画好的水线文字也算进避让清单，
        # 保证水线文字之间不会互相压住。
        layout = _waterline_callout_layout(
            img, x1_s, y1_s, x2_s, y2_s, ship, scale_y, fs_small,
            avoid=foreign_boxes + chip_rects)
        rect = _draw_text_block(img, layout['tx'], layout['ty'],
                                layout['text'], fs_small,
                                (235, 235, 240))
        if rect:
            chip_rects.append(rect)

    # ---- 2.2 信息卡片（MMSI / 高度 / 置信度 / 距离，整块在框外）----
    placed_label_rects: List[Tuple[int, int, int, int]] = []
    for idx, ship in enumerate(ships_info):
        x1_s, y1_s, x2_s, y2_s = boxes_scaled[idx]
        main_color = main_colors[idx]
        foreign_boxes = [r for j, r in enumerate(box_rects) if j != idx]
        if opts.get('show_labels', True):
            label_rect = _draw_ship_label(
                img, ship, x1_s, y1_s, x2_s, y2_s,
                main_color, fs_body, fs_small,
                avoid=(chip_rects + foreign_boxes + dim_bands
                       + placed_label_rects))
            if label_rect:
                placed_label_rects.append(label_rect)

    return img


def _height_dimension_layout(img: np.ndarray,
                             x1: int, y1: int, x2: int, y2: int,
                             seg_top: Optional[int], seg_bottom: Optional[int],
                             thickness: int,
                             avoid: Optional[List[Tuple[int, int, int, int]]] = None
                             ) -> Optional[Dict]:
    """
    计算高度尺寸标注的**版式**（不绘制）

    垂直尺寸线画在检测框**左侧**，上下两端带箭头和延伸线 ——
    一眼能看出"量的是哪一段、多长"。

    交付需求"将文字布置在检测框外侧分行展示"：**数值不再单独挂在
    尺寸线上做胶囊**，而是并入框外的信息卡片（高度单独占一行）。
    以前"尺寸线上的胶囊"和"框边的信息卡片"是两处独立的文字，
    字号一大就互相撞、互相遮；合并成一张卡之后，一个地方只有一个
    文字块，不存在两处打架的问题。

    尺寸线本体仍然保留（工程制图风格的量高标记），它只是**线**，
    不带任何文字，所以永远不会被文字遮住。

    **也不会压到别的船上**：两艘船挨得很近时，尺寸线正好落在另一艘
    的检测框里。``avoid`` 里传入**其它船的检测框**，左右两侧都撞上时
    挑重叠面积小的那一侧。

    :param avoid: 需要避开的矩形（其它船的检测框）
    :return: 版式字典（``band`` 是尺寸线占用的窄条，供卡片避让）
    """
    top = seg_top if seg_top is not None else y1
    bottom = seg_bottom if seg_bottom is not None else y2
    if bottom - top < 6:
        return None

    W = img.shape[1]
    H = img.shape[0]

    # 尺寸线离框边的距离：够画延伸线与箭头，又不至于离得太远
    offset = 18
    half = 7          # 尺寸线占用的半宽（延伸线 + 箭头）

    def _place_left():
        dim_x = x1 - offset
        return {'dim_x': dim_x, 'ext_from': x1 - 3, 'ext_to': dim_x - half - 1}

    def _place_right():
        dim_x = x2 + offset
        return {'dim_x': dim_x, 'ext_from': x2 + 3, 'ext_to': dim_x + half + 1}

    def _place_inside():
        # 两侧都放不下（目标贴着画面边缘）：尺寸线收进框内
        dim_x = x1 + 12
        return {'dim_x': dim_x, 'ext_from': x1 + 2, 'ext_to': dim_x - half - 1}

    left_ok = (x1 - offset - half >= 2)
    right_ok = (x2 + offset + half <= W - 2)

    candidates = []
    if left_ok:
        candidates.append(_place_left())
    if right_ok:
        candidates.append(_place_right())
    candidates.append(_place_inside())

    def _band_of(cand) -> Tuple[int, int, int, int]:
        return (int(cand['dim_x']) - half, int(top), half * 2,
                int(bottom - top))

    chosen = None
    best = None
    for cand in candidates:
        hit = _overlap_area(_band_of(cand), avoid)
        if hit == 0:
            chosen = cand
            break
        if best is None or hit < best[0]:
            best = (hit, cand)
    if chosen is None:
        chosen = best[1] if best else candidates[-1]

    dim_x = int(chosen['dim_x'])
    dim_x = max(2, min(dim_x, W - 3))
    return {
        'top': int(top),
        'bottom': int(bottom),
        'dim_x': dim_x,
        'ext_from': int(chosen['ext_from']),
        'ext_to': int(chosen['ext_to']),
        'band': (dim_x - half, int(top), half * 2, int(bottom - top)),
    }


def _draw_height_dimension(img: np.ndarray,
                           layout: Optional[Dict],
                           thickness: int
                           ) -> Optional[Tuple[int, int, int, int]]:
    """
    按 :func:`_height_dimension_layout` 算好的版式绘制高度尺寸线

    只画**几何**（延伸线 + 尺寸线 + 两端箭头），不带文字 ——
    高度数值由框外的信息卡片单独一行承担。

    :return: 尺寸线占用的窄条 ``(x, y, w, h)``，供信息卡片避让。
    """
    if not layout:
        return None

    top = layout['top']
    bottom = layout['bottom']
    dim_x = layout['dim_x']
    dim_color = (255, 255, 255)

    ext_from = layout['ext_from']
    ext_to = layout['ext_to']
    dim_top = top + 8
    dim_bottom = bottom - 8
    arrow_len = max(8, min(16, (bottom - top) // 6))

    def _stroke(color, grow: int) -> None:
        t_ext = max(1, thickness - 1) + grow
        t_main = max(2, thickness) + grow
        # 延伸线（从被测段拉到尺寸线）
        cv2.line(img, (ext_from, top), (ext_to, top),
                 color, t_ext, cv2.LINE_AA)
        cv2.line(img, (ext_from, bottom), (ext_to, bottom),
                 color, t_ext, cv2.LINE_AA)
        # 尺寸线本体
        cv2.line(img, (dim_x, dim_top), (dim_x, dim_bottom),
                 color, t_main, cv2.LINE_AA)
        # 两端箭头（朝外）
        draw_arrow(img, (dim_x, dim_top), (dim_x, dim_top - arrow_len),
                   color, t_main)
        draw_arrow(img, (dim_x, dim_bottom), (dim_x, dim_bottom + arrow_len),
                   color, t_main)

    # 纯白细线在**亮船壳 / 亮天空**上等于隐形（交付反馈"白色的高度
    # 指示线不显示了"）。这里与检测框用同一套办法：先用深色 halo 粗
    # 画一遍把底色压下去，再用白色细画一遍，任何底色上都读得出来。
    _stroke(BOX_HALO_COLOR, 2)
    _stroke(dim_color, 0)
    return layout.get('band')



def _waterline_callout_layout(img: np.ndarray,
                              x1: int, y1: int, x2: int, y2: int,
                              ship: ShipDetectionResult,
                              scale_y: float, fs: int,
                              avoid: Optional[List[Tuple[int, int, int, int]]] = None
                              ) -> Optional[Dict]:
    """
    计算水线 callout 文字的**版式**（不绘制）

    水线文字画在检测框右侧，和信息卡片的位置高度重叠 ——
    同样先算占位，再让卡片避开它。

    **文字绝不落在检测框里面**：右边放不下就改放左边；左右都放不下
    就贴到框的上方/下方；实在没地方才收进框内右上角。
    （交付反馈"底部的分割等信息不再显示"：这条水线文字原先被 clamp
    到画布右边界时会直接压在框上，等于把框内的信息盖掉了。）

    **也不压到别的船上**：``avoid`` 里传入其它船的检测框 ——
    两艘船并排时，前一艘的水线文字正好横穿后一艘的船体。
    """
    edge = getattr(ship, 'edge_info', None) or {}
    if 'water_edge' not in edge:
        return None
    try:
        wy, w_conf = edge['water_edge']
        w_conf = float(w_conf)
    except (TypeError, ValueError):
        return None
    if w_conf <= 0.3:
        return None

    W = img.shape[1]
    H = img.shape[0]
    wy_s = int(wy * scale_y)
    text = f"水线 y={wy_s}"
    tw, th = _text_size(text, fs, True)
    ty = max(2, min(wy_s - fs // 2 - 2, H - th - 2))

    # 候选位置：框右侧 → 框左侧 → 框上方 → 框下方 → 框内右上角
    cands = []
    if x2 + 26 + tw <= W - 2:
        cands.append((x2 + 26, ty))
    if x1 - 26 - tw >= 2:
        cands.append((x1 - 26 - tw, ty))
    if y1 - th - 4 >= 2:
        cands.append((max(2, min(x2 - tw, W - tw - 2)), y1 - th - 4))
    if y2 + 4 + th <= H - 2:
        cands.append((max(2, min(x2 - tw, W - tw - 2)), y2 + 4))
    cands.append((max(2, min(x2 - tw - 4, W - tw - 2)),
                  max(2, min(y1 + 4, H - th - 2))))

    # 先选完全不压别的船的位置；都撞上时取重叠面积最小的
    tx = ty = None
    best = None
    for cx, cy in cands:
        if cx < 2 or cy < 2 or cx + tw > W - 2 or cy + th > H - 2:
            continue
        hit = _overlap_area((cx, cy, tw, th), avoid)
        if hit == 0:
            tx, ty = cx, cy
            break
        if best is None or hit < best[0]:
            best = (hit, cx, cy)
    if tx is None:
        if best is not None:
            tx, ty = best[1], best[2]
        else:
            tx, ty = cands[-1]

    return {
        'wy_s': wy_s,
        'text': text,
        'tx': tx,
        'ty': ty,
        'rect': (tx, ty, tw, th),
    }


def _rect_hits(rect: Tuple[int, int, int, int],
               avoid: Optional[List[Tuple[int, int, int, int]]]) -> bool:
    """判断一个矩形是否和 ``avoid`` 里的任何一个矩形压到了（面积 > 4px）"""
    if not avoid:
        return False
    bx, by, bw, bh = rect
    for ax, ay, aw, ah in avoid:
        ix = max(0, min(bx + bw, ax + aw) - max(bx, ax))
        iy = max(0, min(by + bh, ay + ah) - max(by, ay))
        if ix * iy > 4:
            return True
    return False


def _overlap_area(rect: Tuple[int, int, int, int],
                  avoid: Optional[List[Tuple[int, int, int, int]]]) -> int:
    """
    矩形与 ``avoid`` 中所有矩形的**重叠面积之和**

    摆位择优用：先找重叠面积为 0 的位置；实在找不到，就取重叠面积最小的，
    宁可只压住一小条边，也不要整张卡片盖在别的文字上。
    """
    if not avoid:
        return 0
    bx, by, bw, bh = rect
    total = 0
    for ax, ay, aw, ah in avoid:
        ix = max(0, min(bx + bw, ax + aw) - max(bx, ax))
        iy = max(0, min(by + bh, ay + ah) - max(by, ay))
        total += ix * iy
    return total


def _draw_ship_label(img: np.ndarray,
                     ship: ShipDetectionResult,
                     x1: int, y1: int, x2: int, y2: int,
                     color: Tuple[int, int, int],
                     fs_body: int, fs_small: int,
                     avoid: Optional[List[Tuple[int, int, int, int]]] = None
                     ) -> Optional[Tuple[int, int, int, int]]:
    """
    绘制船舶信息卡片（**MMSI / 高度 / 置信度 / 距离**）

    交付需求："将文字布置在检测框外侧分行展示，字体放大，各项信息互不遮挡"。

    版式（**每一项独占一行**，卡片整体落在检测框**外侧**）：

    ```
    ┌ MMSI 413289060          ┐
    │ 高度 6.00 m             │
    │ 置信度 87%              │
    │ 距离 1500 m             │
    └─────────────────────────┘
    ```

    * 以前是"框边一张卡片 + 尺寸线上一个数值胶囊"两处独立文字，
      字号一大就互相撞、互相遮（"高度和 MMSI 重叠看不清"）。
      现在高度值并入卡片**单独一行**，画面上一艘船只有**一个文字块**，
      结构上就不存在两处打架。
    * 卡片**必须整个落在检测框外面**（与自己的框零重叠）。
      摆位候选：框右侧 → 框左侧 → 框上方 → 框下方，
      各自再配两个错开高度的位置；先要"完全不压别人"的位置，
      一个都没有时取重叠面积最小的。
    * 卡片**不画指向检测框的箭头**（交付要求）：带箭头的引线本身
      就像一个小检测框，画面上会出现"框套框"，用户分不清哪个才是
      真正的检测结果。卡片左侧的身份色条已经说明了归属关系。
    * 底色半透明（见 :func:`_glass_card`），压在船体/水面上也读得清。

    :return: 卡片占用的矩形 ``(x, y, w, h)``，供后面的徽标避让使用。
    """
    from PIL import Image, ImageDraw

    # ---- 标题行：MMSI（数据库统一用 MMSI 当身份标识），无 MMSI 时退回报航迹号 ----
    mmsi = str(getattr(ship, 'mmsi', '') or '').strip()
    # 手动范围内的船：显示**局部**航迹号。它的 track_id 是全局唯一号
    # （带 1 万位的偏移量），拿来做人看的标识毫无意义。
    disp_tid = getattr(ship, 'roi_track_id', None)
    if disp_tid is None or int(disp_tid) < 0:
        disp_tid = ship.track_id
    if mmsi:
        head = f"MMSI {mmsi}"
    elif disp_tid is not None and int(disp_tid) >= 0:
        head = f"船舶 #{int(disp_tid)}"
    else:
        head = "船舶"

    fs_head = max(13, int(round(fs_body * 0.92)))
    fs_note = max(11, int(fs_small))

    # ---- 数据行：高度 / 置信度 / 距离，**各占一行** ----
    rows: List[Tuple[str, int, bool, Tuple[int, int, int]]] = []
    height_m = float(getattr(ship, 'height', 0.0) or 0.0)
    if height_m > 0:
        rows.append((f"高度 {height_m:.2f} m", fs_note, True, (242, 242, 248)))
    rows.append((f"置信度 {ship.confidence:.0%}", fs_note, False,
                  (176, 176, 186)))
    distance_m = float(getattr(ship, 'used_distance', 0.0) or 0.0)
    if distance_m > 0:
        rows.append((f"距离 {distance_m:.0f} m", fs_note, False,
                     (176, 176, 186)))

    # ---- 量尺寸 ----
    pad = 8
    line_gap = 4
    head_w, head_h = _text_size(head, fs_head, True)

    row_sizes = [_text_size(t, s, b) for t, s, b, _c in rows]
    content_w = max([head_w] + [w for (w, _h) in row_sizes])
    head_block_h = head_h
    rows_h = sum(h for (_w, h) in row_sizes) + line_gap * max(0, len(rows) - 1)

    card_w = content_w + pad * 2 + 4
    card_h = head_block_h + line_gap + rows_h + pad * 2

    # ---- 摆位：卡片整体必须在检测框**外侧** ----
    #
    # **不画箭头**：交付反馈"显示信息不要用箭头指向了，很容易误认为成检测框"。
    # 箭头从卡片指向检测框时，那根带箭头的线段本身就像一个小检测框，
    # 画面上于是出现"框套框"，用户分不清哪个才是真正的检测结果。
    # 卡片左侧的身份色条已经足以说明"这条信息属于哪艘船"。
    H, W = img.shape[:2]
    gap = 10
    own_box = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

    box_cy = (y1 + y2) // 2
    side_y = box_cy - card_h // 2
    side_y = max(2, min(side_y, H - card_h - 2))

    candidates = [
        # 框右侧：卡片竖直居中
        (x2 + gap, side_y),
        # 框左侧
        (x1 - gap - card_w, side_y),
        # 框上方
        (x1, y1 - gap - card_h),
        # 框下方
        (x1, y2 + gap),
    ]
    # 侧边/上下错开的位置：两张船卡片都往框右侧摆时会正面撞上，
    # 错开高度比硬挤在一起更不容易互相遮挡。
    candidates += [
        (x2 + gap, max(2, min(y1 - gap - card_h, H - card_h - 2))),
        (x2 + gap, max(2, min(y2 + gap, H - card_h - 2))),
        (x1 - gap - card_w, max(2, min(y1 - gap - card_h, H - card_h - 2))),
        (x1 - gap - card_w, max(2, min(y2 + gap, H - card_h - 2))),
        (max(2, x2 - card_w), y1 - gap - card_h),
        (max(2, x2 - card_w), y2 + gap),
    ]

    # ---- 摆位择优 ----
    #
    # 先要"完全不压别人"（重叠面积 0）的位置；一个都没有时，
    # 取**重叠面积最小**的那个 —— 宁可只压住一小条边，
    # 也不要整张卡片盖在别的文字上。
    # 另外，硬约束：**不能压到自己的检测框**（框外侧展示）。
    card_x = card_y = 0
    placed = False
    best = None          # (重叠面积, x, y)
    for cx, cy in candidates:
        if cx < 2 or cy < 2 or cx + card_w > W - 2 or cy + card_h > H - 2:
            continue
        if _overlap_area((cx, cy, card_w, card_h), [own_box]) > 0:
            continue          # 压到自己 → 不算"框外侧"
        overlap = _overlap_area((cx, cy, card_w, card_h), avoid)
        if overlap == 0:
            best = (0, cx, cy)
            break
        if best is None or overlap < best[0]:
            best = (overlap, cx, cy)

    if best is not None:
        card_x, card_y = best[1], best[2]
        placed = True

    if not placed:
        # 画面实在放不下（框几乎占满画面）→ 卡片缩进框内顶部
        card_x = max(2, min(x1 + 4, W - card_w - 2))
        card_y = max(2, min(y1 + 4, H - card_h - 2))

    # ---- 画卡片 ----
    card = _glass_card(card_w, card_h, color, radius=7)
    draw = ImageDraw.Draw(card)
    cur_y = pad
    # 标题
    font = _get_font(fs_head, True)
    if font is not None:
        draw.text((pad + 4, cur_y), head, font=font,
                  fill=(245, 245, 250, 255))
    cur_y = max(cur_y + head_block_h + line_gap, pad)

    for (text, size, bold, color_), (_w, h) in zip(rows, row_sizes):
        font = _get_font(size, bold)
        if font is None:
            cur_y += h + line_gap
            continue
        draw.text((pad + 4, cur_y), text, font=font,
                  fill=(int(color_[2]), int(color_[1]), int(color_[0]), 255))
        cur_y += h + line_gap

    _paste_rgba(img, card, (int(card_x), int(card_y)))
    return int(card_x), int(card_y), int(card_w), int(card_h)


def draw_roi_results(img: np.ndarray,
                     roi_results: Optional[List[Dict]],
                     params: Optional[Dict] = None,
                     size_info: Optional[Dict] = None,
                     options: Optional[Dict] = None) -> np.ndarray:
    """
    绘制手动框选范围内的检测结果

    **语义（交付需求）**：

    * 用户画的那个矩形**只是"限定检测范围"**，不是检测结果本身；
    * **范围本身不画在画面上**（交付反馈："绘制检测框时，不在画面中显示
      （我只是给一个范围，不要显示在画面中）"）—— 范围只是限定模型
      去哪一块找船的**隐形条件**，画出来会和检测框混淆；
    * 真正画出来的框是**模型在这个范围内检出的船**，样式与自动检测
      完全一致（圆角描边框 + 四角括号 + 信息卡片 + 高度尺寸标注）；
    * 范围内**没有船**时，一个检测框都不画；
    * 视频模式下，范围内的船同样有**动态跟踪轨迹**（拖在船尾下方）。

    绘制顺序与自动检测一致：**先画几何（框、尾迹、尺寸线），再画文字**，
    保证文字永远不会被线压住。

    :param img: 显示图（BGR，原地修改并返回）
    :param roi_results: :meth:`ShipDetector.detect_in_rois` 的返回值
    :param params: 相机参数（暂未使用，保留给后续扩展）
    :param size_info: 尺寸信息（含 original_size），用于坐标缩放
    :param options: 绘制选项（尾迹点数等，见 :func:`default_draw_options`）
    :return: 绘制后的图像
    """
    opts = default_draw_options()
    if options:
        opts.update(options)

    if img is None or not roi_results:
        return img

    h_img, w_img = img.shape[:2]
    size_info = size_info or {}
    h_orig, w_orig = size_info.get('original_size', (h_img, w_img))
    scale_x = w_img / w_orig if w_orig > 0 else 1.0
    scale_y = h_img / h_orig if h_orig > 0 else 1.0

    ref = max(640, min(w_img, h_img))
    base_f_scale = max(0.6, ref / 1000.0)
    # 字号与自动检测标注保持同一基准（画面在界面里会被缩到 1/3 左右）
    fs_body = max(18, int(round(34 * base_f_scale)))
    fs_small = max(15, int(round(27 * base_f_scale)))
    thickness = max(1, int(round(ref / 1400.0)))
    radius = max(4, int(round(9 * base_f_scale)))

    # ---- 1. 收集范围内的船 ----
    entries: List[Tuple[object, Tuple[int, int, int, int]]] = []
    for roi in roi_results:
        for ship in (roi.get('ships') or []):
            try:
                x1, y1, x2, y2 = [int(v) for v in ship.bbox]
            except Exception:
                continue
            entries.append((ship, (int(x1 * scale_x), int(y1 * scale_y),
                                    int(x2 * scale_x), int(y2 * scale_y))))
    if not entries:
        # 范围内没有船 → **一个检测框都不画**（范围本身也不画）
        return img

    track_ids: List[int] = []
    for idx, (ship, _box) in enumerate(entries):
        tid = int(getattr(ship, 'track_id', -1) or -1)
        track_ids.append(tid if tid >= 0 else idx)
    color_map = assign_track_colors(track_ids)

    def _color_of(idx: int) -> Tuple[int, int, int]:
        return _ship_color(color_map.get(track_ids[idx], track_ids[idx]))

    # ---- 2. 检测框（与自动检测同样的样式）----
    for idx, (_ship, (x1_s, y1_s, x2_s, y2_s)) in enumerate(entries):
        main_color = _color_of(idx)
        draw_box_with_halo(img, (x1_s, y1_s), (x2_s, y2_s),
                           main_color, max(1, thickness), radius)
        draw_bracket_corners(
            img, (x1_s, y1_s), (x2_s, y2_s),
            main_color,
            thickness=max(1, thickness),
            length=max(12, int(min(x2_s - x1_s, y2_s - y1_s) * 0.24)),
            r=radius)

    # ---- 3. 航迹尾迹（从检测框船尾顶点出发的鲜艳曲线，与自动检测一致）----
    for roi in roi_results:
        trails = roi.get('trails') or {}
        if not trails:
            continue
        trail_color_map = assign_trail_colors([int(k) for k in trails.keys()])
        draw_track_trails(img, trails, scale_x, scale_y,
                          max_trails=max(1, len(trails)),
                          max_points=int(opts.get('max_trail_points', 10)),
                          thickness=max(4, thickness * 3),
                          color_map=trail_color_map,
                          wake_offset=0)

    # ---- 4. 高度尺寸标注（几何部分：尺寸线）----
    dim_layouts: List[Optional[Dict]] = []
    roi_box_rects = [(bx1, by1, bx2 - bx1, by2 - by1)
                     for (_sh, (bx1, by1, bx2, by2)) in entries]
    for idx, (ship, (x1_s, y1_s, x2_s, y2_s)) in enumerate(entries):
        seg = getattr(ship, 'segmentation_info', None) or {}
        seg_top = seg_bottom = None
        if seg.get('valid'):
            if seg.get('y_top') is not None:
                seg_top = int(seg['y_top'] * scale_y)
            if seg.get('y_bottom') is not None:
                seg_bottom = int(seg['y_bottom'] * scale_y)
        dim_layouts.append(_height_dimension_layout(
            img, x1_s, y1_s, x2_s, y2_s, seg_top, seg_bottom, thickness,
            avoid=[r for j, r in enumerate(roi_box_rects) if j != idx]))

    dim_bands: List[Tuple[int, int, int, int]] = []
    for idx, (ship, (x1_s, y1_s, x2_s, y2_s)) in enumerate(entries):
        layout = dim_layouts[idx]
        if layout is not None and opts.get('show_height_dimension', True):
            band = _draw_height_dimension(img, layout, thickness)
            if band:
                dim_bands.append(band)

    # ---- 4.5 姿态角点（当前帧侧）---------------------------------
    #
    # 交付反馈"视频检测时没有在检测视频中将角点检测出来并显示"：
    # 以前参考图画中画上标了参考侧的点，主画面上却一个点都没有。
    # 这里把最近一次姿态改正**真正用到**的当前侧匹配点画到主画面上，
    # 与参考图上的点一一对应（同一批匹配）。
    if opts.get('show_match_points', True):
        match_pts = opts.get('match_points') or []
        scaled_pts = []
        for pt in match_pts:
            try:
                scaled_pts.append((float(pt[0]) * scale_x,
                                   float(pt[1]) * scale_y))
            except (TypeError, ValueError, IndexError):
                continue
        if scaled_pts:
            draw_match_points(img, scaled_pts,
                              caption=f'姿态角点 {len(scaled_pts)} 个')

    # ---- 5. 文字阶段：信息卡片（整块在框外，每项独占一行）----
    placed: List[Tuple[int, int, int, int]] = []
    for idx, (ship, (x1_s, y1_s, x2_s, y2_s)) in enumerate(entries):
        main_color = _color_of(idx)
        foreign_boxes = [r for j, r in enumerate(roi_box_rects) if j != idx]
        rect = _draw_ship_label(img, ship, x1_s, y1_s, x2_s, y2_s,
                                main_color, fs_body, fs_small,
                                avoid=dim_bands + foreign_boxes + placed)
        if rect:
            placed.append(rect)

    return img


def default_draw_options() -> Dict:
    """默认绘制选项"""
    return {
        'show_labels': True,
        'show_trails': True,
        'show_height_dimension': True,
        'show_segmentation': True,
        'show_match_points': True,
        'max_trails': 5,
        # 滑动窗口长度：每条航迹最多画多少个历史点，超出的只保留最新的。
        # 默认 30 —— 尾迹的**长度**取决于这个点数除以检测频率：
        # 1 Hz 检测时 30 个点 ≈ 30 秒航迹；点数太少（比如 5 个点），
        # 船走得又慢时，尾迹只有几个像素长，等于看不见。
        'max_trail_points': 30,
        'trail_min_hits': 2,         # 画航迹所需的最少真实命中次数
    }


# ----------------------------------------------------------------------
# 分割可视化
# ----------------------------------------------------------------------
#: 分割掩膜叠加色（BGR）：低饱和青蓝
SEG_OVERLAY_COLOR: Tuple[int, int, int] = (205, 130, 72)


def draw_segmentation_overlay(img: np.ndarray,
                               mask: Optional[np.ndarray],
                               scale_x: float = 1.0,
                               scale_y: float = 1.0,
                               alpha: float = 0.42,
                               color: Tuple[int, int, int] = SEG_OVERLAY_COLOR
                               ) -> bool:
    """
    把实例分割掩膜以半透明色块叠加到显示图上

    用途：让使用者**直观看到**分割到底把船的哪一块认出来了 ——
    上边缘是不是真的贴到了桅杆顶，而不是检测框的边角。

    :param img: 显示图（BGR，原地修改）
    :param mask: 分割掩膜（原图坐标下的 0/255 数组）；None 或空则跳过
    :param scale_x: 显示图/原图 的横向比例
    :param scale_y: 显示图/原图 的纵向比例
    :param alpha: 叠加不透明度（0~1）
    :param color: 叠加色（BGR）
    :return: 是否真的画上了
    """
    if img is None or mask is None:
        return False
    try:
        m = np.asarray(mask)
        if m.ndim != 2 or m.size == 0:
            return False
        H, W = img.shape[:2]
        mh, mw = m.shape[:2]

        # 掩膜是原图坐标；显示图可能是缩放过的 → 先缩放到显示尺寸
        if (mh, mw) != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

        sel = m > 0
        if not sel.any():
            return False

        # 直接在 BGR 上做 alpha 混合（比走 PIL 更快，掩膜是整块区域）
        #
        # alpha 从 0.20 提到 0.42：早先的 20% 叠色在明亮天空和浅色船壳上
        # 几乎看不出来，用户反馈"分割情况看不清楚"。42% 能明显改变
        # 像素颜色，又不至于把船体纹理完全盖住。
        region = img[sel].astype(np.float32)
        tint = np.array(color, dtype=np.float32)
        img[sel] = (tint * alpha + region * (1.0 - alpha)).astype(np.uint8)

        # 再描一圈**高亮轮廓**：填色说明"这块被认出来了"，轮廓说明
        # "边界在哪"。两者一起才看得出分割贴合桅杆顶还是只框了个方块。
        edge_mask = cv2.morphologyEx(m, cv2.MORPH_GRADIENT,
                                     np.ones((3, 3), np.uint8))
        edge_sel = edge_mask > 0
        if edge_sel.any():
            edge_color = tuple(int(min(255, c * 1.45)) for c in color)
            img[edge_sel] = edge_color
        return True
    except Exception:
        return False
