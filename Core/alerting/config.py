# Core/alerting/config.py
"""
桥梁净空（超高）预警配置

需求是"针对**某一座桥的通航净空**设一套预警等级"：

    桥梁净空 30 m  →  25 m 报一级、28 m 报二级、30 m 报三级

所以每个等级用的是**绝对高度阈值（米）**，不是"超阈多少倍"。
按比例分级在净空 30 m 的桥上算出来是 36 m / 45 m 这种数字，
和现场实际要盯的高度对不上，值班人员也没法照着念。

配置文件（``bridge_alert_config.json``）存在用户数据目录，改一次长期有效。
邮件相关参数也在同一份配置里（发件邮箱 / 授权码 / 收件人）。
"""
import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from ..utils.app_paths import get_user_data_root

#: 等级名 → 严重度顺序（越大越严重）
LEVEL_ORDER: List[str] = ['一级', '二级', '三级', '四级']

#: 各级别对应的语义色（BGR，给 OpenCV 用；UI 侧用 style.py 的令牌）
LEVEL_COLORS_BGR: Dict[str, tuple] = {
    '一级': (255, 189, 46),    # 橙黄
    '二级': (255, 149, 0),     # 橙
    '三级': (255, 69, 58),     # 红
    '四级': (255, 45, 85),     # 深红
}

#: 自建等级（名字不在 LEVEL_ORDER 里）按严重度取色的调色板
LEVEL_COLOR_PALETTE: List[tuple] = [
    (255, 189, 46), (255, 149, 0), (255, 110, 60),
    (255, 69, 58), (220, 45, 85), (180, 60, 200),
]

#: 中文数字 → 阿拉伯数字（用于从自建等级名里解析序数）
_CN_DIGITS: Dict[str, int] = {
    '一': 1, '二': 2, '三': 3, '四': 4, '五': 5,
    '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}

#: 默认桥梁净空（米）
DEFAULT_CLEARANCE_M = 30.0

#: 默认等级在净空中所占的比例（→ 净空 30 m 时正好是 25 / 28 / 30 m）
DEFAULT_LEVEL_RATIOS: List[float] = [0.833, 0.933, 1.0]


def default_level_thresholds(clearance_m: float = DEFAULT_CLEARANCE_M,
                             count: int = 3) -> Dict[str, float]:
    """
    按净空生成默认等级阈值（绝对高度，米）

    净空 30 m、三级时 → ``{'一级': 25.0, '二级': 28.0, '三级': 30.0}``

    :param clearance_m: 桥梁通航净空（米）
    :param count: 等级数量（3 或 4）
    """
    try:
        clearance = float(clearance_m)
    except (TypeError, ValueError):
        clearance = DEFAULT_CLEARANCE_M
    if clearance <= 0:
        clearance = DEFAULT_CLEARANCE_M

    n = max(1, min(int(count), len(LEVEL_ORDER)))
    if n == 1:
        ratios = [1.0]
    elif n == 2:
        ratios = [0.9, 1.0]
    elif n == 3:
        ratios = DEFAULT_LEVEL_RATIOS[:]
    else:
        ratios = [0.8, 0.9, 0.95, 1.0]

    return {LEVEL_ORDER[i]: round(clearance * ratios[i], 1) for i in range(n)}


def _parse_ordinal(name: str) -> Optional[int]:
    """
    从等级名里解析出序数（1 起的），解析不出来返回 None

    自建等级的等级名五花八门，但现场习惯上仍然是"一级/二级/…/五级"
    或者"等级5"这种带序数的写法。能解析出序数就能比较严重度，
    解析不出来（比如叫"特级"）就退回到触发高度排序。

    :param name: 等级名
    :return: 序数（1 起的）；解析不出来返回 None
    """
    text = str(name or '').strip()
    if not text:
        return None

    m = re.search(r'([一二三四五六七八九十]+)\s*级', text)
    if m:
        token = m.group(1)
        if len(token) == 1:
            return _CN_DIGITS.get(token)
        # 十位以上的写法（十一、二十…）
        if '十' in token:
            head, _, tail = token.partition('十')
            tens = _CN_DIGITS.get(head, 1) if head else 1
            ones = _CN_DIGITS.get(tail, 0) if tail else 0
            return tens * 10 + ones
        return None

    m = re.search(r'(?:等级|级别|档位|level)\s*(\d+)', text, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except (TypeError, ValueError):
            return None
    return None


def level_rank(level: str, levels: Optional[Dict[str, float]] = None) -> int:
    """
    等级严重度序号（越大越严重）；完全无法判断时返回 -1

    严重度的判定顺序：
    1. 给出了 ``levels``（用户当前配置的等级与触发高度）→ 按触发高度排序，
       触发高度越高越严重（这也是界面上一致采用的排序）；
    2. 内置等级名 → 按 ``LEVEL_ORDER``；
    3. 自建等级名 → 从名字里解析序数（"五级" 与 "四级" 可比大小）；
    4. 都不行 → -1。

    :param level: 等级名
    :param levels: ``{等级名: 触发高度}``；None 表示只用内置顺序
    """
    text = str(level or '').strip()
    if not text:
        return -1

    if levels:
        try:
            ordered = sorted(levels.keys(),
                             key=lambda n: float(levels[n]))
        except (TypeError, ValueError, KeyError):
            ordered = []
        if text in ordered:
            return ordered.index(text)

    if text in LEVEL_ORDER:
        return LEVEL_ORDER.index(text)

    ordinal = _parse_ordinal(text)
    if ordinal is not None and ordinal >= 1:
        return ordinal - 1
    return -1


def level_color_bgr(level: str,
                    levels: Optional[Dict[str, float]] = None) -> tuple:
    """
    等级对应的 BGR 色（画框用）

    内置等级用固定色；自建等级按严重度从调色板里取一个，
    保证"用户建了几级就有几种能区分的颜色"。

    :param level: 等级名
    :param levels: ``{等级名: 触发高度}``；None 表示只用内置顺序
    """
    text = str(level or '').strip()
    if text in LEVEL_COLORS_BGR:
        return LEVEL_COLORS_BGR[text]
    rank = level_rank(text, levels)
    if rank < 0:
        return LEVEL_COLOR_PALETTE[0]
    return LEVEL_COLOR_PALETTE[rank % len(LEVEL_COLOR_PALETTE)]


@dataclass
class EmailSettings:
    """
    邮件通知参数

    :param enabled: 是否发邮件
    :param smtp_host: SMTP 服务器（QQ 邮箱是 ``smtp.qq.com``）
    :param smtp_port: SMTP 端口（SSL 走 465，明文+STARTTLS 走 587）
    :param use_ssl: 是否用 SSL（隐式 TLS，端口 465）
    :param verify_ssl: 是否校验服务器 TLS 证书（自签证书的内网服务器才需要关掉）
    :param sender: 发件邮箱地址
    :param password: **授权码**（QQ 邮箱要的是"客户端授权码"，不是登录密码）
    :param recipients: 收件人邮箱列表
    :param subject_prefix: 邮件标题前缀
    """
    enabled: bool = False
    smtp_host: str = 'smtp.qq.com'
    smtp_port: int = 465
    use_ssl: bool = True
    verify_ssl: bool = True
    sender: str = ''
    password: str = ''
    recipients: List[str] = field(default_factory=list)
    subject_prefix: str = '【船舶超高预警】'

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'EmailSettings':
        data = data if isinstance(data, dict) else {}
        recipients = data.get('recipients') or []
        if isinstance(recipients, str):
            recipients = [recipients]
        clean = []
        for item in recipients:
            text = str(item or '').strip()
            if text and text not in clean:
                clean.append(text)
        try:
            port = int(data.get('smtp_port', 465))
        except (TypeError, ValueError):
            port = 465
        return cls(
            enabled=bool(data.get('enabled', False)),
            smtp_host=str(data.get('smtp_host', 'smtp.qq.com') or 'smtp.qq.com'),
            smtp_port=port,
            use_ssl=bool(data.get('use_ssl', True)),
            verify_ssl=bool(data.get('verify_ssl', True)),
            sender=str(data.get('sender', '') or ''),
            password=str(data.get('password', '') or ''),
            recipients=clean,
            subject_prefix=str(data.get('subject_prefix', '【船舶超高预警】')
                               or '【船舶超高预警】'),
        )

    def is_ready(self) -> bool:
        """参数是否齐全（可以真的发出去）"""
        return bool(self.sender and self.password and self.recipients)

    def missing(self) -> List[str]:
        """列出还缺哪些参数（界面提示用）"""
        out = []
        if not self.sender:
            out.append('发件邮箱')
        if not self.password:
            out.append('邮箱授权码')
        if not self.recipients:
            out.append('收件人')
        return out


@dataclass
class AlertContact:
    """
    预警联系人

    :param name: 姓名
    :param phone: 电话
    :param email: 邮箱
    :param min_level: 关注的最低等级（达到该等级才通知此人）
    """
    name: str = ''
    phone: str = ''
    email: str = ''
    min_level: str = '一级'

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'AlertContact':
        return cls(
            name=str(data.get('name', '') or ''),
            phone=str(data.get('phone', '') or ''),
            email=str(data.get('email', '') or ''),
            min_level=str(data.get('min_level', '一级') or '一级'),
        )

    def should_notify(self, level: str,
                      levels: Optional[Dict[str, float]] = None) -> bool:
        """
        该联系人是否需要收到这个等级的预警

        :param level: 本次事件的等级名
        :param levels: 当前配置的 ``{等级名: 触发高度}``；
            给了就用它排严重度，自建等级也能正确比较
        """
        mine = level_rank(self.min_level, levels)
        theirs = level_rank(level, levels)
        if mine < 0 or theirs < 0:
            return False
        return theirs >= mine

    def contacts(self) -> List[str]:
        """返回可用的联系方式（电话优先，其次邮箱）"""
        out = []
        if self.phone.strip():
            out.append(self.phone.strip())
        if self.email.strip():
            out.append(self.email.strip())
        return out


@dataclass
class BridgeAlertConfig:
    """
    桥梁超高预警配置

    :param enabled: 是否启用预警
    :param threshold_m: 桥梁通航净空（米）—— 最高等级通常就等于它
    :param levels: 等级定义 ``{等级名: 绝对触发高度(米)}``，按等级递增
    :param level_mode: ``absolute``（绝对高度，米）/ ``ratio``（旧版倍数，读取时迁移）
    :param contacts: 联系人列表
    :param email: 邮件通知参数
    """
    enabled: bool = True
    threshold_m: float = DEFAULT_CLEARANCE_M
    levels: Dict[str, float] = field(
        default_factory=lambda: default_level_thresholds(DEFAULT_CLEARANCE_M))
    level_mode: str = 'absolute'
    contacts: List[AlertContact] = field(default_factory=list)
    email: EmailSettings = field(default_factory=EmailSettings)

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    @staticmethod
    def config_path() -> str:
        """配置文件路径（用户数据目录）"""
        return os.path.join(get_user_data_root(), 'bridge_alert_config.json')

    def to_dict(self) -> Dict:
        return {
            'enabled': bool(self.enabled),
            'threshold_m': float(self.threshold_m),
            'levels': {str(k): float(v) for k, v in self.levels.items()},
            'level_mode': 'absolute',
            'contacts': [c.to_dict() for c in self.contacts],
            'email': self.email.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'BridgeAlertConfig':
        data = data if isinstance(data, dict) else {}

        threshold = float(data.get('threshold_m', DEFAULT_CLEARANCE_M) or
                         DEFAULT_CLEARANCE_M)

        raw_levels = data.get('levels')
        levels: Dict[str, float] = {}
        if isinstance(raw_levels, dict) and raw_levels:
            for key, value in raw_levels.items():
                try:
                    levels[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue

        # 旧版配置用的是"超阈倍数"，这里换算成绝对高度（米）
        mode = str(data.get('level_mode', '') or '')
        if mode != 'absolute':
            converted = {}
            for name, ratio in levels.items():
                converted[name] = round(float(ratio) * threshold, 2)
            levels = converted
            mode = 'absolute'

        if not levels:
            levels = default_level_thresholds(threshold)

        contacts = [AlertContact.from_dict(c) for c in (data.get('contacts') or [])
                    if isinstance(c, dict)]

        return cls(
            enabled=bool(data.get('enabled', True)),
            threshold_m=threshold,
            levels=levels,
            level_mode=mode,
            contacts=contacts,
            email=EmailSettings.from_dict(data.get('email') or {}),
        )

    @classmethod
    def load(cls, path: Optional[str] = None) -> 'BridgeAlertConfig':
        """
        从磁盘读取配置；文件不存在或损坏时返回默认配置（不抛异常）

        企业交付的标准：配置文件坏了不能让整个程序起不来。
        """
        path = path or cls.config_path()
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as fh:
                    return cls.from_dict(json.load(fh))
        except Exception as exc:
            print(f"[预警] 读取配置失败，改用默认配置: {exc}")
        return cls()

    def save(self, path: Optional[str] = None) -> bool:
        """保存配置到磁盘；失败返回 False"""
        path = path or self.config_path()
        try:
            folder = os.path.dirname(path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            with open(path, 'w', encoding='utf-8') as fh:
                json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)
            return True
        except Exception as exc:
            print(f"[预警] 保存配置失败: {exc}")
            return False

    # ------------------------------------------------------------------
    def sorted_levels(self) -> List[str]:
        """
        按严重程度从低到高返回等级名

        严重度＝触发高度：触发高度越高越严重。
        高度相同再按内置顺序（'一级' < '二级' < …）和名字排。

        界面上的所有等级下拉框都用这个列表，
        所以用户建了几级、删了几级，下拉框里就是哪几级。
        """
        def key(name: str):
            try:
                thr = float(self.levels[name])
            except (KeyError, TypeError, ValueError):
                thr = 0.0
            builtin = LEVEL_ORDER.index(name) if name in LEVEL_ORDER else 99
            return (thr, builtin, str(name))

        return sorted(self.levels.keys(), key=key)

    def level_rank(self, level: str) -> int:
        """按本配置的等级表排严重度（越大越严重）"""
        return level_rank(level, self.levels)

    def first_level(self) -> str:
        """最轻的一档等级名（界面上的默认选项）"""
        names = self.sorted_levels()
        return names[0] if names else ''

    def level_thresholds(self) -> List[tuple]:
        """返回 ``[(等级名, 触发高度(米)), ...]``，按触发高度升序"""
        return sorted(((name, float(self.levels[name]))
                       for name in self.sorted_levels()),
                      key=lambda item: item[1])

    def add_contact(self, contact: AlertContact) -> None:
        self.contacts.append(contact)

    def remove_contact(self, index: int) -> bool:
        if 0 <= index < len(self.contacts):
            del self.contacts[index]
            return True
        return False

    def apply_clearance(self, clearance_m: float, level_count: int = 3) -> None:
        """
        按新的净空重算各等级阈值（保留等级的相对档位）

        净空从 30 m 改成 20 m 时，各级按同样比例缩放，
        免得改了净空还要手工把三个阈值一个个重填。
        """
        try:
            clearance = float(clearance_m)
        except (TypeError, ValueError):
            return
        if clearance <= 0:
            return
        self.threshold_m = clearance
        old = self.level_thresholds()
        if not old:
            self.levels = default_level_thresholds(clearance, level_count)
            return
        top = max(t for _n, t in old)
        scale = clearance / top if top > 0 else 1.0
        self.levels = {name: round(value * scale, 1) for name, value in old}
