# Core/ocr/parser.py
"""
OSD 文本解析

把 OCR 识别出来的原始文本，解析成结构化参数：
拍摄时间、激光距离、物理焦距、水平角/俯仰角、视场角、变倍。

本模块**不含任何 OCR 依赖**（纯正则），因此可以脱离引擎单独做单元测试。
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from ..utils.fov import (
    FOV_AXIS_DIAGONAL,
    FOV_AXIS_HORIZONTAL,
    FOV_AXIS_VERTICAL,
    convert_fov_to_horizontal,
)

#: 归一化时使用的全角→半角 / 常见误识别纠正表
TEXT_REPLACEMENTS = {
    "：": ":", "？": ":", "，": ",", "。": ".", "（": "(", "）": ")",
    "；": ":", ";": ":", "｜": "/", "|": "/", "／": "/",
    "米": "m", "毫米": "mm", "×": "x", "*": "x",
    "焦矩": "焦距", "俯角": "俯仰角",
    # "水平角度" 归一化成 "水平角"（**不**改成"视场角度"）：
    # 它既可能是云台的方位角（外参，必须保住），也可能是"视场角度"的
    # OCR 误读（视场角，靠数值范围与上下文区分）。
    # 早期版本直接改写成"视场角度"，结果把云台方位角吃掉了。
    "水平角度": "水平角",
    "视角高度": "视场角度", "视角角度": "视场角度",
    "视扬角": "视场角", "视角广度": "视场角度", "视角范围": "视场角度",
    "焦距位置": "焦距",
}

#: 提取俯仰角时要排除的干扰词（这些词后面的数字不是俯仰角）
TILT_NEGATIVE_KEYWORDS = (
    "焦距", "FOV", "W", "H", "放大", "Zoom", "倍", "秒", "野",
    "幅", "度", "米", "层", "x",
)


#: 全角 ASCII（！～）→ 半角，OCR 常把数字/单位识别成全角
_FULLWIDTH_TABLE = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}
_FULLWIDTH_TABLE[0x3000] = 0x0020  # 全角空格


class OSDParamParser:
    """
    OSD 文本解析器

    全部方法都是无状态的纯函数式实现，可直接实例化使用：

        parser = OSDParamParser()
        params = parser.parse(text, img_shape=(720, 1280))
    """

    # ------------------------------------------------------------------
    # 归一化
    # ------------------------------------------------------------------
    def normalize_text(self, text: str) -> str:
        """把 OCR 文本规整成便于正则匹配的形态"""
        if not text:
            return ""

        s = text
        # 全角 ASCII → 半角（数字、单位、标点）
        s = s.translate(_FULLWIDTH_TABLE)
        for old, new in TEXT_REPLACEMENTS.items():
            s = s.replace(old, new)

        # 关键词后紧跟标点的情况统一成冒号
        s = re.sub(r'云台[^\w\s\d\.\-\/]+', '云台:', s)
        # 中文与数字/字母之间不应有空格
        s = re.sub(r'(?<=[一-龥])\s+(?=[一-龥A-Za-z0-9])', '', s)
        s = re.sub(r'(?<=[A-Za-z0-9])\s+(?=[一-龥])', '', s)
        # 小数点被空格拆开
        s = re.sub(r'(?<=\d)\s+\.(?=\d)', '.', s)
        s = re.sub(r'(?<=\d)\.\s+(?=\d)', '.', s)
        # OCR 把 0 认成 . ：8.0.960 -> 80.960
        s = re.sub(r'(\d)\.(\d)\.', r'\1\2.', s)
        # “云台”后的孤立单数字是伪影
        s = re.sub(r'云台[:：\s\?？]*\d(?:\s*\n|\s*：|\s*:)', '云台:', s)
        s = re.sub(r'(?<=\d)\s+°', '°', s)
        s = re.sub(r"[ \t]+", " ", s)
        s = re.sub(r"\n+", "\n", s)
        return s.strip()

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def parse(self, text: str, img_shape: Optional[Tuple[int, int]] = None,
              region_texts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """
        解析 OSD 文本

        :param text: 合并后的 OCR 文本
        :param img_shape: (H, W)，给出后结果里会带 W_img / H_img
        :param region_texts: 各 ROI 的原始文本（激光距离优先从底部 ROI 取）
        :return: 参数字典
        """
        normalized = self.normalize_text(text)

        params: Dict[str, Any] = {
            "laser_distance": None,
            "f_mm": None,
            "pan_deg": None,
            "tilt_deg": None,
            "fov_deg": None,
            "fov_axis": None,
            "fov_h_deg": None,
            "fov_v_deg": None,
            "fov_d_deg": None,
            "zoom_ratio": None,
            "zoom_current": None,
            "zoom_max": None,
            "timestamp": None,
            "params_identified": False,
            "identified_params": {},
            "ocr_raw_text": text,
            "ocr_normalized_text": normalized,
        }
        identified: Dict[str, Any] = params["identified_params"]

        timestamp = self.extract_timestamp(normalized)
        if timestamp is not None:
            params["timestamp"] = timestamp
            identified["timestamp"] = timestamp

        focal_mm = self.extract_focal_length(normalized)
        if focal_mm is not None:
            params["f_mm"] = focal_mm
            identified["f_mm"] = focal_mm

        pan_deg = self.extract_pan_deg(normalized)
        if pan_deg is not None:
            params["pan_deg"] = pan_deg
            identified["pan_deg"] = pan_deg

        tilt_deg = self.extract_tilt_deg(normalized)
        if tilt_deg is not None:
            params["tilt_deg"] = tilt_deg
            identified["tilt_deg"] = tilt_deg

        zoom_ratio, zoom_current, zoom_max = self.extract_zoom_info(normalized)
        if zoom_ratio is not None:
            params["zoom_ratio"] = zoom_ratio
            identified["zoom_ratio"] = zoom_ratio
        if zoom_current is not None:
            params["zoom_current"] = zoom_current
            identified["zoom_current"] = zoom_current
        if zoom_max is not None:
            params["zoom_max"] = zoom_max
            identified["zoom_max"] = zoom_max

        # 视场角：先识别**轴向**，再把原始读数连同轴向一起报出去。
        # 换算成水平视场角由相机侧（Core/camera/params_parser.py）统一做，
        # 全项目只有那一处做换算，避免两边口径跑偏。
        axis_fov = self.extract_fov_by_axis(normalized)
        fov_axis = None
        for axis in (FOV_AXIS_HORIZONTAL, FOV_AXIS_VERTICAL, FOV_AXIS_DIAGONAL):
            if axis in axis_fov:
                fov_axis = axis
                break

        if fov_axis is not None:
            fov_deg = axis_fov[fov_axis]
        else:
            # 轴向未知：按**水平**处理（历史行为），数值本身仍受范围校验
            fov_deg = self.extract_fov_deg(normalized)

        if fov_deg is not None:
            params["fov_deg"] = fov_deg
            identified["fov_deg"] = fov_deg
        params["fov_axis"] = fov_axis
        for axis, value in axis_fov.items():
            params[f"fov_{axis}_deg"] = value
        if fov_axis is not None:
            identified["fov_axis"] = fov_axis

        # 激光距离：优先底部 ROI，其次全图（要求带单位）
        laser_distance = None
        if region_texts and "center_bottom" in region_texts:
            laser_distance = self.extract_laser_distance(
                self.normalize_text(region_texts["center_bottom"]))
        if laser_distance is None:
            laser_distance = self.extract_laser_distance(normalized, strict_unit=True)
        if laser_distance is not None:
            params["laser_distance"] = laser_distance
            identified["laser_distance"] = laser_distance

        params["params_identified"] = len(identified) > 0

        if img_shape is not None:
            H, W = img_shape
            params["W_img"] = W
            params["H_img"] = H

        return params

    # ------------------------------------------------------------------
    # 各项参数提取
    # ------------------------------------------------------------------
    def extract_timestamp(self, text: str) -> Optional[str]:
        """提取拍摄时间，返回 'YYYY-MM-DD HH:MM:SS' 或 'HH:MM:SS'"""
        if not text:
            return None

        def clean_numeric(s: str) -> str:
            if not s:
                return "00"
            # OCR 易错字符：O/0, I/L/1, Z/2, S/5
            c = s.upper().replace('O', '0').replace('I', '1') \
                .replace('L', '1').replace('Z', '2').replace('S', '5').strip()
            return "".join(filter(str.isdigit, c)) or "0"

        patterns = [
            # YYYY-MM-DD HH:MM:SS
            r"([2zZ0][\dOo]{3})[-\./_—一 ]\s*([\dOo]{1,2})[-\./_—一 ]\s*([\dOo]{1,2})\s*([0-2][\dOo])\s*[:\.．/ ]\s*([\dOo]{1,2})\s*[:\.．/ ]\s*([\dOo]{1,2})",
            # YYYY-MM-DD HH:MM
            r"([2zZ0][\dOo]{3})[-\./_—一 ]\s*([\dOo]{1,2})[-\./_—一 ]\s*([\dOo]{1,2})\s*([0-2][\dOo])\s*[:\.．/ ]\s*([\dOo]{1,2})",
            # YYYYMMDDHHMMSS
            r"([2zZ0]\d{3})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])([01]\d|2[0-3])([0-5]\d)([0-5]\d)",
            # 独立的 时:分:秒
            r"([0-2][\dOo])\s*[:\.．/]\s*([\dOo]{1,2})\s*[:\.．/]\s*([\dOo]{1,2})",
        ]

        for pattern in patterns:
            m = re.search(pattern, text)
            if not m:
                continue
            groups = m.groups()
            if len(groups) >= 5:
                try:
                    year = clean_numeric(groups[0])
                    month = clean_numeric(groups[1])
                    day = clean_numeric(groups[2])
                    hour = clean_numeric(groups[3])
                    minute = clean_numeric(groups[4])
                    second = clean_numeric(groups[5]) if len(groups) > 5 else "00"
                    return f"{year}-{int(month):02d}-{int(day):02d} {int(hour):02d}:{int(minute):02d}:{int(second):02d}"
                except Exception:
                    continue
            if len(groups) == 3:
                try:
                    return f"{int(clean_numeric(groups[0])):02d}:{int(clean_numeric(groups[1])):02d}:{int(clean_numeric(groups[2])):02d}"
                except Exception:
                    continue

        # 宽松兜底
        fallback = re.search(
            r"([2zZ][\dOo][2-3][\dOo])[^\d]{1,5}([\dOo]{1,2})[^\d]{1,5}([\dOo]{1,2})[^\d]{1,10}"
            r"([0-2][\dOo])[^\d]{1,5}([\dOo]{1,2})[^\d]{1,5}([\dOo]{1,2})", text)
        if fallback:
            try:
                g = [clean_numeric(x) for x in fallback.groups()]
                return f"{g[0]}-{int(g[1]):02d}-{int(g[2]):02d} {int(g[3]):02d}:{int(g[4]):02d}:{int(g[5]):02d}"
            except Exception:
                pass
        return None

    def extract_laser_distance(self, text: str, strict_unit: bool = False) -> Optional[float]:
        """提取激光测距距离（米），支持 km→m"""
        if not text:
            return None

        clean_text = text.replace("O", "0").replace("o", "0") \
            .replace("l", "1").replace("I", "1")
        clean_text = re.sub(r'([0-9])\?+\b', r'\1', clean_text)

        patterns = [
            # 关键字 + 数字 + 单位
            r"(?:激光测距|测距|距离)[:：\s]*([0-9]{1,5}(?:[\.·,][0-9]+)?)\s*[^0-9m]*\s*(?:km|m|米|rn|nn|n|M)\b",
            # 纯数字 + 单位
            r"([0-9]{1,5}(?:\s*[0-9]{1,5})?(?:[\.·,][0-9]+)?)\s*[^0-9m]*\s*(?:km|m|米|rn|nn|n|M)\b",
        ]

        matches = []
        for i, pattern in enumerate(patterns):
            if strict_unit and i == 1:
                continue
            for m in re.finditer(pattern, clean_text, flags=re.IGNORECASE):
                try:
                    # 排除带负号的数字（大概率是俯仰角）
                    if clean_text[max(0, m.start() - 1):m.start()] == "-":
                        continue
                    val_str = m.group(1).replace(" ", "").replace(",", ".").replace("·", ".")
                    value = float(val_str)
                    if 0.1 <= value <= 20000.0:
                        if "km" in m.group(0).lower():
                            value *= 1000.0
                        matches.append(value)
                except Exception:
                    continue

        if not matches:
            return None
        # 多个候选时优先取 >100 m 的最大值（船距通常较远，避免被 12.5m 之类误导）
        large = [v for v in matches if v > 100]
        return max(large) if large else max(matches)

    def extract_focal_length(self, text: str) -> Optional[float]:
        """提取物理焦距（mm）"""
        if not text:
            return None
        if "%" in text:
            text = text.replace("%", " ")   # 避免把 100% 当成焦距

        # 先按带关键字的模式取（"焦距:307.840 mm"），避免被 "307.840" 里的 "840 mm" 截胡
        keyword_patterns = [
            r"(?:焦距|focal)[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*mm",
            r"f\s*[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*mm",
        ]
        for pattern in keyword_patterns:
            for value_str in re.findall(pattern, text, flags=re.IGNORECASE):
                try:
                    value = float(value_str)
                    if 1.0 <= value <= 2000.0:
                        return value
                except Exception:
                    continue

        # 没有关键字时退回"裸数字+mm"
        #
        # 关键：正则必须能匹配**小数**。
        # 原正则 r"([0-9]{2,4})\s*mm" 会从 "307.840mm" 里匹配出 "840"，
        # 把焦距解析成 840mm（真实 307.84mm，误差 2.7 倍 → 高度差 2.7 倍）。
        candidates = []
        for value_str in re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*mm", text, flags=re.IGNORECASE):
            try:
                value = float(value_str)
                if 1.0 <= value <= 2000.0:
                    candidates.append(value)
            except Exception:
                continue
        if not candidates:
            return None
        # 取"最像焦距"的那个：长焦热像常见 5~500mm，
        # 若有多个候选，优先落在该区间里最大的一个
        plausible = [c for c in candidates if 5.0 <= c <= 500.0]
        if plausible:
            return max(plausible)
        return max(candidates)

    def extract_pan_deg(self, text: str) -> Optional[float]:
        """提取云台水平角（度）"""
        if not text:
            return None

        # 优先："云台/水平角" 后面的 "水平/俯仰" 复合写法
        pan, _ = self.extract_ptz_pair(text)
        if pan is not None:
            return pan

        patterns = [
            # 关键字 + 数值
            r"(?:云台|水平角|pan|方位)[:：\s\?？]*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?",
            # 宽松模式
            r"(?:云台|水平角|pan|方位).*?([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?",
        ]
        for pattern in patterns:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                try:
                    val_str = m.group(1).replace(" ", "").replace(",", ".").replace("．", ".") \
                        .replace("—", "-").replace("~", "-")
                    value = float(val_str)
                    if -360.0 <= value <= 360.0:
                        return value
                except Exception:
                    continue
        return None

    def extract_ptz_pair(self, text: str) -> Tuple[Optional[float], Optional[float]]:
        """
        解析云台复合角 "水平/俯仰"（如 ``云台:-0.640/1.0``）

        :return: (水平角, 俯仰角)，识别不到时为 (None, None)

        说明：只在“云台/水平角/pan/方位”关键字之后查找，
        避免把 "放大倍数 7.73/10.00" 误当成云台角。
        """
        if not text:
            return None, None
        keyword = r"(?:云台|水平角|水平角度|pan|方位)"
        pair = (r"\s*([+-]?\s*[0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?\s*[\/|／]\s*"
                r"([+-]?\s*[0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?")
        for m in re.finditer(keyword + r"[:：\s\?？]*", text, flags=re.IGNORECASE):
            segment = text[m.end(): m.end() + 48]
            pm = re.match(pair, segment)
            if pm:
                try:
                    pan = float(pm.group(1).replace(" ", ""))
                    tilt = float(pm.group(2).replace(" ", ""))
                except Exception:
                    continue
                if -360.0 <= pan <= 360.0 and -90.0 <= tilt <= 90.0:
                    return pan, tilt
        return None, None

    def extract_tilt_deg(self, text: str) -> Optional[float]:
        """提取云台俯仰角（度）"""
        if not text:
            return None

        # 优先："云台/水平角" 后面的 "水平/俯仰" 复合写法
        _, tilt = self.extract_ptz_pair(text)
        if tilt is not None:
            return tilt

        patterns = [
            # 复合结构里的第二个数
            r"(?:云台|水平角|pan|方位)[:：\s\?？]*[+-]?\s*[0-9.]+\s*(?:°|o|0)?\s*[\/|／|\||l|I|7]\s*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)",
            # 关键字 + 数值
            r"(?:俯仰|俯角|tilt|pitch|垂直)[:：\s;]*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)\s*(?:°|o|0)?",
            # 水平角在前、俯仰角在后
            r"(?:水平|pan)[\s\S]*?[+-]?[0-9.]+[\s\S]*?(?:俯仰|俯角|tilt|pitch)[:：\s\?？]*([+-]?\s*[0-9]+(?:\s*[\.．,]\s*[0-9]+)?)",
        ]

        for p in patterns:
            m = re.search(p, text, flags=re.IGNORECASE)
            if m:
                try:
                    val_str = m.group(1).replace('°', '').strip()
                    val = float(val_str)
                    if -90.0 <= val <= 90.0:
                        return val
                except Exception:
                    continue

        # 从复合行里挑最后一个"不像干扰词"的数
        line_m = re.search(r"(?:云台|水平角|pan|方位).*?([0-9. \+\-\/°o0°]+)", text, flags=re.IGNORECASE)
        if line_m:
            numbers_part = line_m.group(1)
            num_strs = re.findall(r"[+-]?[0-9]+\.[0-9]{1,4}", numbers_part)
            if not num_strs:
                num_strs = re.findall(r"[+-]?[0-9]+", numbers_part)
            if len(num_strs) >= 2:
                valid = []
                for s in num_strs:
                    pos = numbers_part.find(s)
                    prefix = numbers_part[max(0, pos - 8):pos].upper()
                    if not any(nk.upper() in prefix for nk in TILT_NEGATIVE_KEYWORDS):
                        valid.append(float(s))
                if valid:
                    last_val = valid[-1]
                    # 排除 10.00x 这类误匹配
                    if abs(last_val - 10.0) < 0.001 and len(valid) > 1:
                        return valid[-2]
                    return last_val

        # 兜底：找 "/" 后面的数字
        for m in re.finditer(r"[\/|7]\s*([+-]?[0-9]+(?:\.[0-9]+)?)", text):
            try:
                val = float(m.group(1))
                context = text[max(0, m.start() - 10):m.start()].upper()
                if not any(nk.upper() in context for nk in TILT_NEGATIVE_KEYWORDS):
                    if -90.0 <= val <= 90.0 and val != 10.0:
                        return val
            except Exception:
                continue
        return None

    # 会被误当成"视场角"的其它量：这些数字必须排除
    _FOV_NEGATIVE_CONTEXT = (
        '俯仰', '水平角', '垂直角', '方位', '温度', '距离', '海拔', '云台',
        '偏航', '横滚', '倾斜', '湿度', '气压', '倾角',
    )

    # 视场角**轴向**关键字 → 正则。
    #
    # OSD 上的视场角可能是水平 / 垂直 / 对角三种，数值含义完全不同：
    # 像素焦距 f = W_img / (2·tan(fov_h/2)) 只认**水平**视场角，
    # 把垂直视场角当水平用，像素焦距会差一个像幅比（16:9 → 1.78 倍），
    # 测高结果同样差这么多倍。因此必须在通用规则之前先把轴向识别出来。
    _FOV_AXIS_PATTERNS = (
        (FOV_AXIS_HORIZONTAL,
         r"(?:水平|横向)[\s]*(?:视场角度|视场角|视角角度|视角|视场)[\s]*[:：\s;]*"
         r"([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?"),
        (FOV_AXIS_VERTICAL,
         r"(?:垂直|纵向)[\s]*(?:视场角度|视场角|视角角度|视角|视场)[\s]*[:：\s;]*"
         r"([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?"),
        (FOV_AXIS_DIAGONAL,
         r"(?:对角|斜)[\s]*(?:视场角度|视场角|视角角度|视角|视场)[\s]*[:：\s;]*"
         r"([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?"),
    )

    #: "水平角" —— 可能是云台方位角，也可能是"视场角度"的 OCR 误读。
    #: 数值 ≤90° 时才可能是视场角（云台方位角通常 >90° 或带符号）。
    _FOV_HORIZONTAL_ANGLE_PATTERN = (
        r"水平角[\s]*[:：\s;]*([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?"
    )

    def extract_fov_by_axis(self, text: str) -> Dict[str, float]:
        """
        按轴向提取视场角

        :param text: 归一化后的文本
        :return: {'h': 水平视场角, 'v': 垂直视场角, 'd': 对角视场角}（只含识别到的项）
        """
        out: Dict[str, float] = {}
        if not text:
            return out
        for axis, pattern in self._FOV_AXIS_PATTERNS:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                value = self._parse_fov_value(m.group(1))
                if value is not None:
                    out[axis] = value
        return out

    def _mask_axis_fov(self, text: str) -> str:
        """
        把带轴向的视场角片段挖空

        否则通用视场角规则会把"垂直视场角"里的"视场角"再当成
        未知轴向的视场角解析一遍，丢掉轴向信息。
        """
        masked = text
        for _axis, pattern in self._FOV_AXIS_PATTERNS:
            masked = re.sub(pattern,
                            lambda m: ' ' * len(m.group(0)),
                            masked,
                            flags=re.IGNORECASE)
        return masked

    def extract_fov_deg(self, text: str, aspect: Optional[float] = None) -> Optional[float]:
        """
        提取视场角（度）

        只接受**带明确视场语义**的写法（视场角 / 视场角度 / 视角 / FOV …）。
        早期版本的宽松正则会把"俯仰角:1.0"、"温度:25.5"里的数字当成视场角，
        而视场角在测高链路里优先级最高（f_y = W_img / (2·tan(fov/2))），
        抓错一次高度就差几十倍 —— 因此这里必须做严格的负向上下文屏蔽。

        :param text: 归一化后的文本
        :param aspect: 像幅比 W_img / H_img；给出后才能把**垂直 / 对角**
            视场角换算成水平视场角（像元焦距只认水平视场角）
        :return: 视场角（度）；带轴向且无法换算时返回该轴的原始读数
        """
        if not text:
            return None

        # 带轴向的视场角优先：水平 > 垂直 > 对角
        axis_fov = self.extract_fov_by_axis(text)
        if axis_fov:
            if FOV_AXIS_HORIZONTAL in axis_fov:
                return axis_fov[FOV_AXIS_HORIZONTAL]
            for axis in (FOV_AXIS_VERTICAL, FOV_AXIS_DIAGONAL):
                if axis in axis_fov:
                    if aspect:
                        return convert_fov_to_horizontal(axis_fov[axis], axis, aspect)
                    return axis_fov[axis]

        # 带轴向的片段先挖空，避免被通用规则重复解析
        text = self._mask_axis_fov(text)

        # 明确的视场语义（优先）
        strict = [
            r"(?:视场角度|视场[角]?|视角[度]?|视角角度|视场范围|[fF][oO][vV])\s*[:：\s;]*"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?",
        ]
        for pattern in strict:
            m = re.search(pattern, text, flags=re.IGNORECASE)
            if m:
                value = self._parse_fov_value(m.group(1))
                if value is not None:
                    return value

        # 退化情况 A："水平角" 可能是"视场角度"的 OCR 误读。
        # 只有数值 ≤90° 才可能是视场角；>90° 一定是云台方位角。
        # （归一化把"水平角度"改写成了"水平角"，两种可能共用同一个词）
        m = re.search(self._FOV_HORIZONTAL_ANGLE_PATTERN, text, flags=re.IGNORECASE)
        if m:
            value = self._parse_fov_value(m.group(1))
            if value is not None and value <= 90.0:
                return value

        # 退化情况：只有"角度/度"这类模糊字样时，必须排除被否定的上下文
        loose = [
            r"(?:视|角|视场|野|幅|宽|度|范|围|角度)[^\n0-9\?°]*?[:：\s;]+"
            r"([0-9]+(?:\.[0-9]+)?)\s*(?:°|o|0)?",
            r"(?:视|角|视场|野|幅|宽|度|范|围|角度)[^\n0-9\?°]*?"
            r"([0-9]+\.[0-9]{1,3})\s*(?:°|o|0)?",
        ]
        for pattern in loose:
            for m in re.finditer(pattern, text, flags=re.IGNORECASE):
                # 上下文窗口：关键字之前 12 个字符 + 关键字本身 + 数字。
                # 必须把**关键字本身**算进去：像"温度25.5"里，匹配从"度"开始，
                # 只看关键字之前的窗口会漏掉"温"字。
                window = text[max(0, m.start() - 12):m.end(1)]
                if any(neg in window for neg in self._FOV_NEGATIVE_CONTEXT):
                    continue
                value = self._parse_fov_value(m.group(1))
                if value is not None:
                    return value
        return None

    @staticmethod
    def _parse_fov_value(raw: str) -> Optional[float]:
        """校验视场角取值：太小没有意义，太大不是长焦相机"""
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if 0.05 <= value <= 120.0:
            return value
        return None

    def extract_zoom_info(self, text: str):
        """提取变倍信息，返回 (倍率, 当前值, 最大值)"""
        zoom_ratio = None
        zoom_current = None
        zoom_max = None
        if not text:
            return zoom_ratio, zoom_current, zoom_max

        # "7.73/10.00 x 1.0" 形式
        zoom_pattern = r"([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)(?:\s*[x×]\s*([0-9]+(?:\.[0-9]+)?))?"
        m = re.search(r"(?:放大|倍数|变倍|zoom)[:：\s]*" + zoom_pattern, text, flags=re.IGNORECASE)
        if not m:
            # 无关键字的兜底：必须排除"云台/俯仰/水平角"等上下文，
            # 否则 "云台:-0.640/1.0" 会被解析成 0.64 倍 / 1.0 倍
            for cand in re.finditer(zoom_pattern, text):
                prefix = text[max(0, cand.start() - 12):cand.start()]
                if any(neg in prefix for neg in ('云台', '俯仰', '水平角', '垂直角', '方位', '倾角')):
                    continue
                m = cand
                break
        if m:
            try:
                zoom_current = float(m.group(1))
                zoom_max = float(m.group(2))
                zoom_ratio = float(m.group(3)) if m.group(3) else 1.0
                return zoom_ratio, zoom_current, zoom_max
            except Exception:
                pass

        patterns = [
            r"(?:放大|倍数|倍|zoom)[:：\s]*([0-9]+(?:\.[0-9]+)?)\s*(?:x|倍)",
            r"\b([0-9]+(?:\.[0-9]+)?)\s*x\b",
            r"x\s*([0-9]+(?:\.[0-9]+)?)",
        ]
        candidates = []
        for pattern in patterns:
            for value_str in re.findall(pattern, text, flags=re.IGNORECASE):
                try:
                    value = float(value_str)
                    if 0.1 <= value <= 200.0:
                        candidates.append(value)
                except Exception:
                    continue
        if candidates:
            zoom_ratio = candidates[0]
            zoom_current = zoom_ratio
        return zoom_ratio, zoom_current, zoom_max
