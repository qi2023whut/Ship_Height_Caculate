# Core/utils/fov.py
"""
视场角几何换算（无第三方依赖，纯 math）

为什么单独抽出来：
    "焦距 ↔ 视场角 ↔ 像素焦距"这条换算链同时被两条链路使用：

        Core/ocr/parser.py        从 OSD 文本里读出视场角，并要知道它是
                                  水平 / 垂直 / 对角哪一种
        Core/camera/params_parser.py
                                  用视场角换算像素焦距 f

    两条链路必须用**同一套公式**，否则 OCR 报的轴向与相机侧的理解一旦
    不一致，像素焦距就会差一个像幅比（16:9 → 1.78 倍），测高结果同样
    差这么多倍。放在这里，由两处共同 import，从根上杜绝两份实现跑偏。

坐标与口径约定
--------------
    像元为方形（f_x == f_y），于是

        f = (W_img / 2) / tan(fov_h / 2)          fov_h = **水平**视场角
        tan(fov_v / 2) = tan(fov_h / 2) / aspect
        tan(fov_d / 2) = tan(fov_h / 2) · sqrt(1 + 1/aspect²)

    其中 aspect = W_img / H_img。

    针孔关系：W_sensor = 2 · f_mm · tan(fov_h / 2)
"""
from __future__ import annotations

import math
from typing import Optional

#: 视场角轴向
FOV_AXIS_HORIZONTAL = 'h'
FOV_AXIS_VERTICAL = 'v'
FOV_AXIS_DIAGONAL = 'd'

#: 传感器宽度缺省值（毫米）。
#:
#: 仅在"只识别到物理焦距、没识别到视场角"时用于反推像素焦距。
#: 这是**假设值**（约 1/1.8 英寸靶面宽 7.18mm），**不是标定结果**：
#: 若与实机不符，像素焦距与测高结果会按同一比例偏差。
#: 用到该假设的参数会被打上 ``sensor_width_assumed`` 标记，界面需提示。
DEFAULT_SENSOR_WIDTH_MM = 7.18

#: 合理传感器宽度范围（毫米），用于"物理焦距 × 视场角"一致性自检
SENSOR_WIDTH_MIN_MM = 2.0
SENSOR_WIDTH_MAX_MM = 50.0


def convert_fov_to_horizontal(fov_deg: Optional[float],
                              axis: str = FOV_AXIS_HORIZONTAL,
                              aspect: float = 1.0) -> Optional[float]:
    """
    把任意轴向的视场角换算成**水平**视场角

    :param fov_deg: 视场角（度）；None / 非法值返回 None
    :param axis: 轴向，'h' 水平 / 'v' 垂直 / 'd' 对角；其它值按水平处理
    :param aspect: 像幅比 W_img / H_img
    :return: 水平视场角（度）
    """
    if fov_deg is None:
        return None
    try:
        value = float(fov_deg)
    except (TypeError, ValueError):
        return None
    if not (value > 0):
        return None

    try:
        a = float(aspect)
    except (TypeError, ValueError):
        a = 1.0
    if not (a > 0):
        a = 1.0

    ax = str(axis or FOV_AXIS_HORIZONTAL).strip().lower()
    half = math.radians(value) / 2.0

    if ax == FOV_AXIS_VERTICAL:
        # tan(h/2) = aspect · tan(v/2)
        return math.degrees(2.0 * math.atan(a * math.tan(half)))
    if ax == FOV_AXIS_DIAGONAL:
        # tan(h/2) = tan(d/2) · aspect / sqrt(aspect² + 1)
        return math.degrees(2.0 * math.atan(math.tan(half) * a / math.sqrt(a * a + 1.0)))
    return value


def implied_sensor_width_mm(focal_mm: Optional[float],
                            fov_h_deg: Optional[float]) -> Optional[float]:
    """
    由"物理焦距 + 水平视场角"反推传感器宽度（毫米）

    针孔关系：W_sensor = 2 · f_mm · tan(fov_h / 2)

    该值用于**一致性自检**：若反推出的传感器宽度明显超出物理可能范围，
    说明 OSD 上的焦距与视场角互相矛盾（常见于 OSD 报的是等效焦距、
    或视场角其实是垂直/对视角），此时不能盲目采信任一个。

    注意：这不是"参数非法"，而是一个**提示**：像元焦距只由视场角决定，
    高度只受视场角影响；焦距用于反推传感器宽度与自检。

    :param focal_mm: 物理焦距（毫米）
    :param fov_h_deg: 水平视场角（度）
    :return: 传感器宽度（毫米）；参数不足时返回 None
    """
    if focal_mm is None or fov_h_deg is None:
        return None
    try:
        f = float(focal_mm)
        fov = float(fov_h_deg)
    except (TypeError, ValueError):
        return None
    if f <= 0 or fov <= 0:
        return None
    return 2.0 * f * math.tan(math.radians(fov) / 2.0)
