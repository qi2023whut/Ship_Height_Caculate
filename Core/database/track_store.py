# Core/database/track_store.py
"""
航迹持久化

把跟踪器的航迹状态写进数据库：
- tracks 表：一条航迹一行的汇总（平均高度、平均置信度、平均距离…）
- track_observations 表：逐帧的原始观测

会话（session）概念：
一次视频处理或一次图片序列 = 一个会话，会话内 track_id 唯一。
track_uid = "<session_id>:<track_id>"，全局唯一，避免不同会话的编号撞车。

**MMSI 优先**：一旦确认了目标船的 MMSI（用户填了 AIS 船号），
track_uid 改用 "mmsi:<MMSI>"。这样同一艘船在换视频、换会话之后
数据库里的 ID 仍然是同一个 —— 不会再出现"每换一段数据 ID 就变一次"。
没有 MMSI 时才退回会话内编号。

注意：track_uid 相同**不代表**同一行记录 —— 数据库的唯一键是
``(track_uid, session_id)``，所以同一条船被反复检测时，每次检测各留一行，
配合 ``detected_at``（本次检测发生的时刻）可以逐条区分。
"""
import datetime
import uuid
from typing import Optional

from .manager import DatabaseManager


class TrackStore:
    """
    航迹存储

    :param db: 已有的 DatabaseManager；None 表示自动创建
    :param session_id: 会话标识；None 表示自动生成
    """

    def __init__(self, db: Optional[DatabaseManager] = None,
                 session_id: Optional[str] = None):
        self._db = db if db is not None else DatabaseManager()
        self._session_id = session_id or self._new_session_id()
        self._image_path: Optional[str] = None
        self._video_path: Optional[str] = None
        self._target_mmsi: str = ''

    # ------------------------------------------------------------------
    @staticmethod
    def _new_session_id() -> str:
        """生成会话标识"""
        return datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]

    @property
    def session_id(self) -> str:
        """当前会话标识"""
        return self._session_id

    @property
    def db(self) -> DatabaseManager:
        """底层数据库管理器"""
        return self._db

    # ------------------------------------------------------------------
    def begin_session(self,
                      session_id: Optional[str] = None,
                      image_path: Optional[str] = None,
                      video_path: Optional[str] = None) -> str:
        """
        开始一个新会话（切换视频/图片序列时调用）

        :param session_id: 指定会话标识，None 表示自动生成
        :param image_path: 关联的图片路径
        :param video_path: 关联的视频路径
        :return: 会话标识
        """
        if session_id:
            self._session_id = session_id
        else:
            self._session_id = self._new_session_id()
        self._image_path = image_path
        self._video_path = video_path
        return self._session_id

    # ------------------------------------------------------------------
    @property
    def target_mmsi(self) -> str:
        """当前追踪目标的 MMSI（没有则空串）"""
        return self._target_mmsi

    def set_target_mmsi(self, mmsi: Optional[str]) -> None:
        """
        设置当前追踪目标的 MMSI

        设置后航迹的唯一标识改用 MMSI，跨会话保持稳定。

        :param mmsi: MMSI 字符串；None / 空 / '0' 视为未设置
        """
        value = str(mmsi or '').strip()
        if value in ('', '0', 'None', 'null'):
            value = ''
        if value == self._target_mmsi:
            return
        self._target_mmsi = value
        if value:
            print(f"[跟踪] 目标船号已锁定为 MMSI {value}（航迹 ID 不再随会话变化）")
        else:
            print("[跟踪] 已清除目标船号，航迹 ID 退回会话内编号")

    def track_uid(self, track_id: int) -> str:
        """
        航迹的唯一标识

        有 MMSI → "mmsi:<MMSI>"（跨会话稳定）；
        没有 → "<session_id>:<track_id>"（会话内唯一）。
        """
        if self._target_mmsi:
            return f"mmsi:{self._target_mmsi}"
        return f"{self._session_id}:{int(track_id)}"

    # ------------------------------------------------------------------
    def save_track(self, track, timestamp: str) -> None:
        """
        保存一条航迹的当前状态（同时写入本帧观测）

        :param track: TrackState 对象
        :param timestamp: 时间戳
        """
        uid = self.track_uid(track.track_id)
        self._db.upsert_track(
            track_uid=uid,
            track_id=int(track.track_id),
            session_id=self._session_id,
            status=getattr(track.status, 'value', str(track.status)),
            timestamp=timestamp,
            first_seen=self._first_seen(track),
            frame_count=int(getattr(track, 'age', 0) or 0),
            detection_count=int(getattr(track, 'hits', 0) or 0),
            avg_height=float(getattr(track, 'smoothed_height', 0.0) or 0.0),
            avg_raw_height=float(getattr(track, 'raw_height', 0.0) or 0.0),
            avg_confidence=float(getattr(track, 'confidence', 0.0) or 0.0),
            avg_distance=float(getattr(track, 'distance', 0.0) or 0.0),
            mmsi=self._target_mmsi or None,
            image_path=self._image_path,
            video_path=self._video_path,
        )
        self._db.insert_track_observation(
            track_uid=uid,
            frame_index=int(getattr(track, 'frame_index', 0) or 0),
            timestamp=timestamp,
            bbox=tuple(getattr(track, 'bbox', (0, 0, 0, 0))),
            confidence=float(getattr(track, 'confidence', 0.0) or 0.0),
            height=float(getattr(track, 'height', 0.0) or 0.0),
            raw_height=float(getattr(track, 'raw_height', 0.0) or 0.0),
            distance=float(getattr(track, 'distance', 0.0) or 0.0),
            is_predicted=bool(getattr(track, 'status', None) == 'lost'),
            session_id=self._session_id,
        )

    def save_observations(self, track, timestamp: str) -> None:
        """
        把航迹的整段历史观测写入数据库

        用于"一段视频处理完后一次性补录"的场景。

        :param track: TrackState 对象
        :param timestamp: 时间戳
        """
        uid = self.track_uid(track.track_id)
        history = list(getattr(track, 'history', []) or [])
        if not history:
            self.save_track(track, timestamp)
            return

        for obs in history:
            self._db.insert_track_observation(
                track_uid=uid,
                frame_index=int(getattr(obs, 'frame_index', 0) or 0),
                timestamp=getattr(obs, 'timestamp', '') or timestamp,
                bbox=tuple(getattr(obs, 'bbox', (0, 0, 0, 0))),
                confidence=float(getattr(obs, 'confidence', 0.0) or 0.0),
                height=float(getattr(obs, 'height', 0.0) or 0.0),
                raw_height=float(getattr(obs, 'raw_height', 0.0) or 0.0),
                distance=float(getattr(obs, 'distance', 0.0) or 0.0),
                is_predicted=bool(getattr(obs, 'is_predicted', False)),
                session_id=self._session_id,
            )

    # ------------------------------------------------------------------
    @staticmethod
    def _first_seen(track) -> str:
        """取航迹最早一次观测的时间"""
        history = list(getattr(track, 'history', []) or [])
        for obs in history:
            ts = getattr(obs, 'timestamp', '')
            if ts:
                return ts
        return datetime.datetime.now().isoformat(timespec='seconds')

    def close_session(self, status: str = 'ended') -> int:
        """
        结束当前会话，把所有航迹标记为结束

        :param status: 结束状态标记
        :return: 受影响的航迹数
        """
        try:
            return self._db.end_session_tracks(self._session_id, status)
        except Exception:
            return 0
