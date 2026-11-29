# Core/utils/timeparse.py
"""
时间戳解析

全项目只有这一处知道"OSD 上拍回来的时间字符串长什么样"。
UI、AIS 插值、数据库查询都从这里解析，避免同一个格式在五处各写一遍、
改一处漏一处。
"""
import re
from datetime import datetime
from typing import Optional

#: 支持的时间格式（按优先级排列）
#:
#: * 带分隔符的：``2024-03-25 10:00:00`` / ``2024/03/25 10:00:00``
#: * 紧凑的：``20240325 100000`` / ``20240325100000``
#: * 带毫秒的与 ISO8601 的 ``2024-03-25T10:00:00``
#: * 只到分钟的：``2024-03-25 10:00``
#: * 只到日期的：``2024-03-25``
TIMESTAMP_FORMATS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
    "%Y/%m/%d %H:%M",
    "%Y-%m-%d %H:%M",
    "%Y%m%d %H:%M:%S",
    "%Y%m%d %H%M%S",
    "%Y%m%d %H:%M",
    "%Y%m%d %H%M",
    "%Y%m%d%H%M%S",
    "%Y-%m-%d",
    "%Y/%m/%d",
)

#: 纯时间（"10:33:21"）——必须补上当天日期
TIME_ONLY_FORMATS = ("%H:%M:%S", "%H:%M")

#: 日期与时间之间缺空格的写法，例如 "2024-03-2510:00:00"
_MISSING_SPACE_RE = re.compile(
    r"^(\d{4}[-./]\d{1,2}[-./]\d{1,2})(\d{1,2}:\d{1,2})")


def normalize_timestamp_text(text: str) -> str:
    """
    规整时间字符串

    处理两类实际出现过的脏数据：

    1. 日期与时间之间**缺少空格**（``"2024-03-2510:00:00"``）→ 补上空格；
    2. ISO8601 的 ``T`` 分隔符 → 换成空格（虽然 ``TIMESTAMP_FORMATS`` 里也留了
       带 ``T`` 的格式，但统一成空格后格式表更短、更好维护）。

    :param text: 原始字符串
    :return: 规整后的字符串
    """
    s = str(text).strip()
    if not s:
        return s
    s = s.replace('T', ' ')
    match = _MISSING_SPACE_RE.match(s)
    if match:
        s = match.group(1) + " " + s[len(match.group(1)):]
    return s


def parse_timestamp(text, allow_time_only: bool = True) -> Optional[datetime]:
    """
    把时间字符串解析成 :class:`datetime`

    :param text: 时间字符串（也接受 :class:`datetime` 与数值时间戳）
    :param allow_time_only: 纯时间（``"10:33:21"``）是否补上**当天日期**
    :return: 解析结果；无法解析时返回 None
    """
    if text is None:
        return None
    if isinstance(text, datetime):
        return text

    s = normalize_timestamp_text(text)
    if not s:
        return None

    for fmt in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except (ValueError, OSError, OverflowError):
            continue

    if allow_time_only:
        for fmt in TIME_ONLY_FORMATS:
            try:
                parsed = datetime.strptime(s, fmt)
            except (ValueError, OSError, OverflowError):
                continue
            today = datetime.now()
            return today.replace(hour=parsed.hour, minute=parsed.minute,
                                 second=parsed.second, microsecond=0)

    return None


def parse_timestamp_ms(text, allow_time_only: bool = True) -> Optional[int]:
    """
    把时间字符串解析成**毫秒**时间戳

    数值输入的约定与 AIS CSV 一致：

    * 小于 ``1e11`` 的按**秒**处理（秒级时间戳约 1.7e9）；
    * 大于等于 ``1e11`` 的按**毫秒**处理。

    :param text: 时间字符串 / 数值 / :class:`datetime`
    :param allow_time_only: 纯时间是否补当天日期
    :return: 毫秒时间戳；无法解析时返回 None
    """
    if text is None:
        return None
    if isinstance(text, (int, float)):
        value = float(text)
        return int(value * 1000.0) if value < 1e11 else int(value)

    dt = parse_timestamp(text, allow_time_only=allow_time_only)
    if dt is None:
        return None
    try:
        return int(dt.timestamp() * 1000.0)
    except (OSError, OverflowError, ValueError):
        return None
