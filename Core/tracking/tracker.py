# Core/tracking/tracker.py
"""
多目标跟踪器

把逐帧独立的检测框变成"同一条船"的连续航迹：
1. 卡尔曼预测每条航迹的下一位置
2. 匈牙利算法做数据关联，把检测框指派给航迹
3. 命中的航迹用检测框修正，未命中的新建航迹
4. 连续多帧未命中的航迹被清除
5. 高度做 EMA 时序平滑（λ=0.6~0.8，对应交底书的时序滤波系数）
"""
import datetime
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .association import associate, bbox_iou
from .kalman import BBoxKalmanFilter
from .types import TrackObservation, TrackState, TrackStatus


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """
    同时兼容 dataclass 属性访问和字典访问

    检测器的 ShipDetectionResult 与数据库的字典记录都会流经这里。
    """
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class ShipTracker:
    """
    船舶多目标跟踪器

    使用示例：
        tracker = ShipTracker()
        for frame_idx, detections in enumerate(frames):
            tracks = tracker.update(detections, frame_index=frame_idx)
            for tr in tracks:
                print(tr.track_id, tr.bbox, tr.smoothed_height)
    """

    def __init__(self,
                 iou_threshold: float = 0.3,
                 max_age: int = 30,
                 min_hits: int = 3,
                 height_ema_alpha: float = 0.6,
                 track_store: Optional[Any] = None,
                 mahalanobis_threshold: Optional[float] = 9.4877,
                 use_mahalanobis: bool = True,
                 center_weight: float = 0.5,
                 auto_persist: bool = True):
        """
        :param iou_threshold: 数据关联的 IoU 门限
        :param max_age: 连续多少帧未命中后清除航迹
        :param min_hits: 命中多少次后航迹置为 CONFIRMED
        :param height_ema_alpha: 高度 EMA 系数（0.6~0.8），越大越跟随最新值
        :param track_store: 可选的 TrackStore，用于把航迹写库
        :param mahalanobis_threshold: 马氏距离卡方门限
        :param use_mahalanobis: 是否启用马氏距离门控
        :param center_weight: 中心距在关联代价中的权重
        :param auto_persist: 是否在每次 update() 结束时自动落库。
            单独使用跟踪器时保持 True（每次更新写一次）；
            检测器里设为 False —— 它要在**测高之后**再写一次，
            否则每帧每条船会写两遍库（写两遍的时间、算两遍的平均值）。
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.height_ema_alpha = height_ema_alpha
        self.mahalanobis_threshold = mahalanobis_threshold
        self.use_mahalanobis = use_mahalanobis
        self.center_weight = center_weight
        self.auto_persist = auto_persist

        self._track_store = track_store
        self._tracks: Dict[int, TrackState] = {}
        self._kalman: Dict[int, BBoxKalmanFilter] = {}
        self._next_track_id = 1
        self._lock = threading.RLock()

        # 最近一帧的关联结果：检测下标 → 航迹编号
        # 让调用方（检测器）能把航迹号写回各自的检测结果
        self._last_match_map: Dict[int, int] = {}

    # ------------------------------------------------------------------
    @property
    def active_tracks(self) -> List[TrackState]:
        """当前所有尚未被清除的航迹"""
        with self._lock:
            return list(self._tracks.values())

    def get_track(self, track_id: int) -> Optional[TrackState]:
        """按编号取航迹"""
        with self._lock:
            return self._tracks.get(track_id)

    def reset(self) -> None:
        """
        清空所有航迹（切换视频/图片序列时调用）

        注意：**不重置航迹号**。航迹号是递增的全局标识，
        若重置后从 1 重新开始，数据库里 ``track_uid = "<会话>:<航迹号>"``
        会与上一个视频的同号航迹冲突（同一条记录被覆盖），故只清航迹、不重置编号。
        """
        with self._lock:
            self._tracks.clear()
            self._kalman.clear()

    # ------------------------------------------------------------------
    def update(self,
               detections: Sequence[Any],
               frame_index: int = 0,
               timestamp: Optional[str] = None) -> List[TrackState]:
        """
        用一帧检测结果更新航迹

        :param detections: 检测结果序列。元素需含 bbox / confidence / height，
                           可选 raw_height、distance。兼容对象和字典两种形式。
        :param frame_index: 帧序号
        :param timestamp: 时间戳（None 则自动取当前时间）
        :return: 当前所有航迹（含 LOST 状态）
        """
        if timestamp is None:
            timestamp = datetime.datetime.now().isoformat(timespec='seconds')

        dets = list(detections or [])
        det_boxes: List[Tuple[int, int, int, int]] = []
        for det in dets:
            bbox = _get(det, 'bbox', (0, 0, 0, 0))
            try:
                box = tuple(int(v) for v in bbox)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                box = (0, 0, 0, 0)
            # 非法框（零面积）直接丢弃：否则会凭空造出一条 1x1 像素的航迹
            if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
                box = (0, 0, 0, 0)
            det_boxes.append(box)  # type: ignore[arg-type]

        with self._lock:
            # 1. 预测所有航迹
            track_list = list(self._tracks.values())
            for tr in track_list:
                kf = self._kalman.get(tr.track_id)
                if kf is not None:
                    tr.bbox = kf.predict()

            # 2. 数据关联
            matches, unmatched_tracks, unmatched_dets = associate(
                track_list, det_boxes,
                iou_threshold=self.iou_threshold,
                mahalanobis_threshold=self.mahalanobis_threshold,
                use_mahalanobis=self.use_mahalanobis,
                center_weight=self.center_weight,
                kalman_map=self._kalman,
            )

            # 3. 处理命中的航迹
            match_map: Dict[int, int] = {}
            for t_idx, d_idx in matches:
                match_map[d_idx] = track_list[t_idx].track_id
                tr = track_list[t_idx]
                det = dets[d_idx]
                bbox = det_boxes[d_idx]

                kf = self._kalman.get(tr.track_id)
                if kf is not None:
                    kf.update(bbox)
                    tr.bbox = kf.bbox
                else:
                    tr.bbox = bbox

                tr.confidence = float(_get(det, 'confidence', 0.0) or 0.0)
                tr.raw_height = float(_get(det, 'raw_height', 0.0) or 0.0)
                tr.height = float(_get(det, 'height', 0.0) or 0.0)
                dist = _get(det, 'distance', None)
                if dist is None:
                    dist = _get(det, 'used_distance', 0.0)
                tr.distance = float(dist or 0.0)

                tr.hits += 1
                tr.age += 1
                was_lost = tr.status == TrackStatus.LOST
                tr.time_since_update = 0
                tr.frame_index = frame_index
                # 只有累计命中数达标才确认；不能因为"曾经丢失过"就绕过 min_hits
                # （否则单帧噪声在丢失一帧后会立刻变成一条已确认的航迹）
                if tr.hits >= self.min_hits:
                    tr.status = TrackStatus.CONFIRMED
                elif was_lost:
                    tr.status = TrackStatus.TENTATIVE

                # 高度 EMA 时序平滑**只在 apply_heights() 里做一次**：
                # 这里若也做一次，等于把同一个测量值平滑了两遍，
                # 稳态结果只剩真实值的 0.714 倍（系统性偏低约 29%）。
                if was_lost:
                    # 重新匹配上时，旧的平滑值可能已经过时，先清零由 apply_heights 重新起算
                    tr.smoothed_height = 0.0

                tr.append_observation(TrackObservation(
                    frame_index=frame_index,
                    timestamp=timestamp,
                    bbox=tr.bbox,
                    confidence=tr.confidence,
                    height=tr.height,
                    raw_height=tr.raw_height,
                    distance=tr.distance,
                    is_predicted=False,
                ))

            # 4. 未命中的航迹：靠预测维持，超过 max_age 则清除
            removed: List[int] = []
            for t_idx in unmatched_tracks:
                tr = track_list[t_idx]
                tr.age += 1
                tr.time_since_update += 1
                tr.status = TrackStatus.LOST
                # 关键：帧号要跟着当前帧走。
                # 观测表按 (track_uid, frame_index) 唯一，若这里不更新，
                # 丢失期间的每一帧都会写进同一行，把最后一次**真实检测**的记录覆盖掉。
                tr.frame_index = frame_index
                tr.append_observation(TrackObservation(
                    frame_index=frame_index,
                    timestamp=timestamp,
                    bbox=tr.bbox,
                    confidence=tr.confidence,
                    height=tr.smoothed_height,
                    raw_height=tr.raw_height,
                    distance=tr.distance,
                    is_predicted=True,
                ))
                if tr.time_since_update > self.max_age:
                    tr.status = TrackStatus.REMOVED
                    removed.append(tr.track_id)

            for tid in removed:
                self._tracks.pop(tid, None)
                self._kalman.pop(tid, None)

            # 5. 未匹配的检测：新建航迹
            for d_idx in unmatched_dets:
                det = dets[d_idx]
                bbox = det_boxes[d_idx]
                if bbox == (0, 0, 0, 0):
                    continue      # 非法框不建航迹
                tid = self._next_track_id
                self._next_track_id += 1

                tr = TrackState(
                    track_id=tid,
                    bbox=bbox,
                    confidence=float(_get(det, 'confidence', 0.0) or 0.0),
                    height=float(_get(det, 'height', 0.0) or 0.0),
                    raw_height=float(_get(det, 'raw_height', 0.0) or 0.0),
                    distance=float(_get(det, 'distance', 0.0) or 0.0),
                    frame_index=frame_index,
                    status=TrackStatus.TENTATIVE,
                    hits=1,
                    age=1,
                    time_since_update=0,
                    smoothed_height=float(_get(det, 'height', 0.0) or 0.0),
                )
                tr.append_observation(TrackObservation(
                    frame_index=frame_index,
                    timestamp=timestamp,
                    bbox=bbox,
                    confidence=tr.confidence,
                    height=tr.height,
                    raw_height=tr.raw_height,
                    distance=tr.distance,
                    is_predicted=False,
                ))

                self._tracks[tid] = tr
                self._kalman[tid] = BBoxKalmanFilter(bbox)
                match_map[d_idx] = tid

            self._last_match_map = match_map

            result = list(self._tracks.values())

        # 6. 持久化
        #
        # 以前这一段在 update() 里把航迹写库一次，检测器测高之后又写一遍 ——
        # 每帧每条船的写入量是**两倍**（2 次 upsert + 2 次 observation upsert
        # + 2 次回读 SELECT），而且第一遍写的是**测高前**的旧高度，随后被覆盖。
        #
        # 现在：默认（auto_persist=True）只写一次 —— 单独用跟踪器时行为不变；
        # 检测器把 auto_persist 设成 False，改为在**测高之后**统一写一次
        # （见检测器的 _sync_track_heights），写进去的高度才是最终值。

        if self.auto_persist and self._track_store is not None:
            self.flush_to_store(timestamp)

        return result

    # ------------------------------------------------------------------
    def update_with_ids(self,
                        detections: Sequence[Any],
                        frame_index: int = 0,
                        timestamp: Optional[str] = None) -> List[int]:
        """
        更新航迹，并返回每个检测框对应的航迹编号

        比 update() 多返回一份"检测下标 → 航迹编号"的映射，
        调用方据此把 track_id 写回各自的检测结果，实现跨帧的连续跟踪。

        :param detections: 检测结果序列
        :param frame_index: 帧序号
        :param timestamp: 时间戳
        :return: 与 detections 等长的列表，元素为航迹编号（-1 表示未关联成功）
        """
        tracks = self.update(detections, frame_index=frame_index, timestamp=timestamp)

        # 新建航迹的编号从 update() 里已经并入 _last_match_map，
        # 但对角线越界的检测要兜底成 -1。
        ids: List[int] = []
        for i in range(len(detections or [])):
            ids.append(int(self._last_match_map.get(i, -1)))

        # 兜底：若某检测没能拿到编号，用当前航迹里 IoU 最高的补上
        # 注意必须互斥：同一条航迹不能同时补给两个检测框，
        # 否则两条船会共用一个航迹号，高度会互相覆盖。
        if any(tid < 0 for tid in ids):
            used_ids = {tid for tid in ids if tid >= 0}
            for i, det in enumerate(detections or []):
                if ids[i] >= 0:
                    continue
                bbox = _get(det, 'bbox', None)
                if bbox is None:
                    continue
                best_id, best_iou = -1, 0.0
                for tr in tracks:
                    if tr.track_id in used_ids:
                        continue
                    iou = bbox_iou(bbox, tr.bbox)
                    if iou > best_iou:
                        best_id, best_iou = tr.track_id, iou
                if best_id >= 0 and best_iou >= self.iou_threshold:
                    ids[i] = best_id
                    used_ids.add(best_id)

        return ids

    # ------------------------------------------------------------------
    def apply_heights(self,
                      heights: Dict[int, float],
                      raw_heights: Optional[Dict[int, float]] = None,
                      distances: Optional[Dict[int, float]] = None) -> None:
        """
        回写测得的高度并做 EMA 时序平滑

        跟踪与测高是两个阶段：跟踪先关联出航迹号，测高再拿到高度。
        本方法在测高之后调用，把高度写回对应航迹。

        :param heights: {track_id: 高度(米)}
        :param raw_heights: {track_id: 未改正高度(米)}
        :param distances: {track_id: 距离(米)}；不传则保留航迹原有距离
        """
        with self._lock:
            for tid, height in (heights or {}).items():
                tr = self._tracks.get(tid)
                if tr is None:
                    continue
                # ── 无效高度不覆盖上一次的有效值（第二十六轮修）──────
                #
                # 某一帧距离/AIS 短暂丢失时，测高结果会是 0（"算不出来"），
                # 以前这里直接写进 tr.height，EMA 于是被 0 拉下去，
                # 时序曲线上出现一个**掉到 0 的单点崩溃**（B 组症状）。
                #
                # 现在：非正高度视为"本次没测出来"，
                # 保留上一次的有效高度，并且**不参与 EMA**。
                try:
                    h = float(height)
                except (TypeError, ValueError):
                    continue
                if h > 0:
                    tr.height = h
                elif tr.height <= 0:
                    # 从来没有过有效高度：保持 0（首次就失败）
                    tr.height = 0.0
                # 有历史有效高度时，tr.height 保持不变（本次视为漏测）
                if raw_heights and tid in raw_heights:
                    try:
                        raw_h = float(raw_heights[tid])
                    except (TypeError, ValueError):
                        raw_h = 0.0
                    if raw_h > 0:
                        tr.raw_height = raw_h
                if distances and tid in distances:
                    tr.distance = float(distances[tid])

                # EMA 平滑（本模块唯一的平滑入口）
                if tr.height <= 0:
                    pass                      # 本次没测出来 → 不更新平滑值
                elif tr.smoothed_height <= 0:
                    tr.smoothed_height = tr.height
                else:
                    a = self.height_ema_alpha
                    tr.smoothed_height = a * tr.height + (1.0 - a) * tr.smoothed_height

                # 同步最后一条观测，避免库里存的是上一帧的高度
                if tr.history:
                    last = tr.history[-1]
                    last.height = tr.height
                    last.raw_height = tr.raw_height
                    last.distance = tr.distance
                    last.confidence = tr.confidence
                    last.is_predicted = False

    # ------------------------------------------------------------------
    def flush_to_store(self, timestamp: Optional[str] = None) -> int:
        """
        把当前所有航迹写入数据库

        必须在 :meth:`apply_heights` 之后调用：航迹在 ``update()`` 阶段还没有高度，
        提前写库会把 avg_height / distance 全部存成 0。

        :param timestamp: 时间戳（None 则取当前时间）
        :return: 成功写入的航迹数
        """
        if self._track_store is None:
            return 0
        if timestamp is None:
            timestamp = datetime.datetime.now().isoformat(timespec='seconds')
        saved = 0
        try:
            for tr in self.active_tracks:
                self._track_store.save_track(tr, timestamp)
                saved += 1
        except Exception as exc:
            print(f"[跟踪] 航迹写库失败: {exc}")
        return saved

    # ------------------------------------------------------------------
    def track_status(self, track_id: int) -> str:
        """
        取航迹状态字符串

        :param track_id: 航迹编号
        :return: 'tentative' / 'confirmed' / 'lost' / 'removed'
        """
        tr = self.get_track(track_id)
        if tr is None:
            return ''
        status = tr.status
        return getattr(status, 'value', str(status))


