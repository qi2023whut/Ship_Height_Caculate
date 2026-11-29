# Core/alerting/evaluator.py
"""
超高判定与事件生成

判定规则（**绝对高度**分级）：
    每个等级配一个触发高度（米），例如净空 30 m 的桥配
    一级 25 m / 二级 28 m / 三级 30 m。
    测得高度 ≥ 某等级的触发高度 → 取**满足条件的最高（最严重）等级**。

    例：测得 28.4 m → 一级(25)✓ 二级(28)✓ 三级(30)✗ → "二级"

**只记录时刻信息，不存图片**：视频里逐帧截图会迅速吃光内存，
所以这里只留时间戳、MMSI、高度、来源文件路径这些轻量字段。
"""
import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .config import (BridgeAlertConfig, level_color_bgr, level_rank)


@dataclass
class OverHeightEvent:
    """
    一次超高事件

    :param event_time: 事件时刻（字符串，带到秒）
    :param height_m: 实测高度（米）
    :param threshold_m: 当时的桥梁净空（米）
    :param exceed_ratio: 相对净空的比例 = height / threshold
    :param level_threshold_m: 触发的那个等级的**绝对**触发高度（米）
    :param alert_level: 预警等级
    :param mmsi: 船舶 MMSI（没有则空串）
    :param session_id: 会话号
    :param track_uid: 航迹唯一标识
    :param source_type: 数据来源：image / video
    :param source_path: 来源文件路径（**只是路径字符串，不存图片**）
    :param frame_index: 帧号
    :param distance_m: 测距距离（米）
    :param confidence: 检测置信度
    :param notified: 已通知的联系人姓名列表
    """
    event_time: str = ''
    height_m: float = 0.0
    threshold_m: float = 0.0
    exceed_ratio: float = 0.0
    level_threshold_m: float = 0.0
    #: 预警等级名（取值来自用户配置的等级表，不写死）
    alert_level: str = ''
    mmsi: str = ''
    session_id: str = ''
    track_uid: str = ''
    source_type: str = 'image'
    source_path: str = ''
    frame_index: int = 0
    distance_m: float = 0.0
    confidence: float = 0.0
    notified: List[str] = field(default_factory=list)

    @property
    def color_bgr(self) -> tuple:
        """该等级对应的 BGR 色（画图用）"""
        return level_color_bgr(self.alert_level)

    def message(self) -> str:
        """一句话描述（界面横幅 / 通知正文）"""
        who = self.mmsi if self.mmsi else '未知船'
        return (f'【{self.alert_level}】船舶 {who} 实测水上高度 '
                f'{self.height_m:.2f} m，触发高度 {self.level_threshold_m:.2f} m'
                f'（桥梁净空 {self.threshold_m:.2f} m）')

    def to_row(self) -> Dict:
        """转成可直接写库的字典（键名与数据库列一致）"""
        return {
            'event_time': self.event_time,
            'mmsi': str(self.mmsi or ''),
            'session_id': str(self.session_id or ''),
            'track_uid': str(self.track_uid or ''),
            'height_m': float(self.height_m),
            'threshold_m': float(self.threshold_m),
            'exceed_ratio': float(self.exceed_ratio),
            'level_threshold_m': float(self.level_threshold_m),
            'alert_level': self.alert_level,
            'source_type': self.source_type,
            'source_path': str(self.source_path or ''),
            'frame_index': int(self.frame_index),
            'distance_m': float(self.distance_m),
            'confidence': float(self.confidence),
            'notified': '、'.join(self.notified),
            'acknowledged': 0,
            'ack_time': '',
            'notes': '',
        }


def now_string() -> str:
    """当前时刻（秒精度）"""
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def classify(height_m: float, config: BridgeAlertConfig) -> Optional[str]:
    """
    按**绝对高度**判定预警等级

    :param height_m: 实测高度（米）
    :param config: 预警配置
    :return: 等级名；低于最低等级的触发高度返回 None
    """
    try:
        height = float(height_m)
    except (TypeError, ValueError):
        return None
    if height <= 0:
        return None

    best = None
    for name, need in config.level_thresholds():
        if need <= 0:
            continue
        if height + 1e-9 >= need:
            if best is None or level_rank(name, config.levels) > \
                    level_rank(best, config.levels):
                best = name
    return best


def evaluate(height_m: float,
             config: BridgeAlertConfig,
             *,
             mmsi: str = '',
             session_id: str = '',
             track_uid: str = '',
             source_type: str = 'image',
             source_path: str = '',
             frame_index: int = 0,
             distance_m: float = 0.0,
             confidence: float = 0.0,
             timestamp: Optional[str] = None) -> Optional[OverHeightEvent]:
    """
    判定一次测量是否超高，是则生成事件

    :param height_m: 实测高度（米）
    :param config: 预警配置
    :return: 事件对象；未触发返回 None
    """
    if not config.enabled:
        return None
    level = classify(float(height_m or 0.0), config)
    if level is None:
        return None

    threshold = float(config.threshold_m)
    notified = [c.name for c in config.contacts
                if c.name and c.should_notify(level, config.levels)]
    level_threshold = float(config.levels.get(level, 0.0) or 0.0)

    return OverHeightEvent(
        event_time=timestamp or now_string(),
        height_m=round(float(height_m), 2),
        threshold_m=threshold,
        exceed_ratio=round(float(height_m) / threshold, 3) if threshold > 0 else 0.0,
        level_threshold_m=level_threshold,
        alert_level=level,
        mmsi=str(mmsi or ''),
        session_id=str(session_id or ''),
        track_uid=str(track_uid or ''),
        source_type=str(source_type or 'image'),
        source_path=str(source_path or ''),
        frame_index=int(frame_index or 0),
        distance_m=float(distance_m or 0.0),
        confidence=float(confidence or 0.0),
        notified=notified,
    )


def summarize_events(events: List[OverHeightEvent]) -> Dict:
    """
    汇总一批事件（用于界面上的统计条）

    :param events: 事件列表
    :return: ``{总数, 各级别数量, 最高等级, 最大超出倍数}``
    """
    out = {
        'total': len(events),
        'by_level': {},
        'max_level': '',
        'max_ratio': 0.0,
    }
    for ev in events:
        out['by_level'][ev.alert_level] = out['by_level'].get(ev.alert_level, 0) + 1
        if not out['max_level'] or \
                level_rank(ev.alert_level) > level_rank(out['max_level']):
            out['max_level'] = ev.alert_level
        out['max_ratio'] = max(out['max_ratio'], float(ev.exceed_ratio or 0.0))
    return out
