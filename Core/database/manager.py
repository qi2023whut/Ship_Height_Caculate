# Core/database/manager.py
"""
数据库管理器

职责：
1. 管理测量记录表（measurements）——单帧的一次测高结果
2. 管理航迹表（tracks）与观测表（track_observations）——目标跟踪的持久化

跟踪相关表的用途：
把"同一条船"的连续帧结果归到一条航迹上，
使得高度可以做时序统计（平均高度、平均置信度、平均距离），
也便于事后回溯"这条船在视频里的完整轨迹"。
"""
import csv
import math
import tempfile
import os
import sqlite3
import threading
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..utils.app_paths import (
    get_data_dir, get_database_path, resolve_database_path,
)
from ..utils.timeparse import parse_timestamp_ms


class DistanceSource(Enum):
    """距离数据来源枚举"""
    MANUAL = "manual"  # 手动输入
    OCR = "ocr"        # OCR扫描
    AIS = "ais"        # AIS数据计算


# 数据库文件路径（默认值）
#
# 注意：这里的 DB_FILE 只是**默认值**，不是最终生效路径。
# 设置页允许改数据库位置，真正生效的路径由 ``DatabaseManager()`` 在
# **构造时**重新解析（见 :func:`Core.utils.app_paths.get_database_path`），
# 这样改了设置之后不需要重启进程，新建的管理器就会连到新库。
DB_DIR = get_data_dir()
DB_FILE = get_database_path()


class DatabaseManager:
    def __init__(self, db_path: Optional[str] = None):
        """
        初始化数据库管理器

        :param db_path: 数据库文件路径；``None`` 表示用**当前生效的默认路径**
                        （设置页里改过数据库位置后，这里会自动跟着变）
        """
        self.db_path = os.path.abspath(db_path) if db_path else get_database_path()
        # 每个线程一条长连接（见 _get_connection 的说明）
        self._local = threading.local()
        self._ensure_dir_exists()
        self._init_db()
        # 新增：初始化距离数据源
        self.distance_source = DistanceSource.MANUAL  # 默认为手动输入
        self._ais_reader = None   # 可选的 AIS 读取器（set_ais_reader 注入）
        self._distance_methods = {
            DistanceSource.MANUAL: self._get_manual_distance,
            DistanceSource.OCR: self._get_ocr_distance,
            DistanceSource.AIS: self._get_ais_distance
        }

    def switch_path(self, db_path: str) -> bool:
        """
        切换到另一个数据库文件

        用于设置页改了数据库位置之后**立即生效**，不用重启程序。
        切换后表结构会重新初始化（目标库不存在时自动建表）。

        传入的可以是**文件路径**，也可以是**目录**：
        目录时用该目录下的 ``ship_measurements.db``（与
        ``Core.utils.app_paths.get_database_path`` 的口径一致，
        免得同一个输入框在两处被解释成不同的东西）。

        :param db_path: 新的数据库文件路径（或目录）
        :return: 是否切换成功
        """
        if not db_path:
            return False
        try:
            target = resolve_database_path(db_path)
            if target == self.db_path:
                return True
            # 用独立连接验证新库，失败时不能让正在写入的线程看到无效路径。
            candidate = DatabaseManager(target)
            try:
                candidate.upgrade_database()
                with candidate._get_connection() as conn:
                    conn.execute('SELECT id, timestamp, corrected_height FROM measurements LIMIT 0')
                    conn.execute('BEGIN IMMEDIATE')
            finally:
                candidate._close_connection()
            self._close_connection()
            self.db_path = target
            return True
        except Exception as exc:
            print(f"[数据库] 切换数据库文件失败: {exc}")
            return False

    def _ensure_dir_exists(self):
        """
        确保数据库所在目录存在

        注意：这里必须按 **本实例的 db_path** 建目录。
        原实现检查的是模块级全局 DB_DIR，
        于是 ``DatabaseManager(db_path='C:/tmp/x.db')`` 会因为 C:/tmp 不存在而
        直接抛 sqlite3.OperationalError: unable to open database file。
        """
        directory = os.path.dirname(os.path.abspath(self.db_path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)

    def _get_connection(self):
        # Each caller retains its own connection; backup_to uses a separate
        # read-only connection so it cannot reuse an active write transaction.
        """
        获取数据库连接（**按线程复用同一条长连接**）

        为什么必须复用：
        以前每个 DB 操作都 ``sqlite3.connect()`` 新建一条、用完就扔。
        在 WAL 模式下，**关闭一条连接时如果它是最后一个连接，
        SQLite 会顺手做一次 WAL checkpoint**（把 WAL 里的页写回主库并 fsync），
        实测在 Windows 上这一下就是 **~10 ms** ——
        比写入本身（0.05 ms）贵 200 倍。
        测量记录是逐条写的（每艘船一次事务），于是写库成了 GUI 主线程上的卡顿源。

        现在改成：每个线程持有一条长连接（``threading.local``），
        写路径从 ~11 ms/条 降到 ~0.15 ms/条。
        """
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            if getattr(self._local, "path", None) == self.db_path:
                # 防御：连接可能已被外部关闭（比如有人直接 conn.close()），
                # 这时重建一条，而不是让调用方吃到
                # "Cannot operate on a closed database"。
                try:
                    conn.execute("SELECT 1").fetchone()
                    return conn
                except sqlite3.ProgrammingError:
                    self._local.conn = None
                    self._local.path = None
            else:
                # 换了数据库文件 → 关掉旧连接
                self._close_connection()

        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row  # 允许通过列名访问
        conn.execute("PRAGMA foreign_keys = ON")
        # ---- WAL：读写不互斥，且提交不再每次 fsync ----
        #
        # 默认的 rollback journal + synchronous=FULL 意味着
        # **每一次 commit 都要 fsync 一次磁盘**（Windows 上 1~5 ms）。
        # WAL：写者不阻塞读者（GUI 可以边写边查）；
        #      synchronous=NORMAL：提交不再 fsync（掉电可能丢最后几条，
        #      对"测量流水"这种可接受少量丢失的场景是划算的）。
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        self._local.conn = conn
        self._local.path = self.db_path
        return conn

    def backup_to(self, path: str,
                  cancelled: Optional[Callable[[], bool]] = None) -> str:
        """Atomically snapshot SQLite, including committed WAL data."""
        source = os.path.realpath(self.db_path)
        if not path or not str(path).strip():
            raise ValueError('请选择备份文件')
        target = os.path.realpath(os.path.abspath(os.fspath(path)))
        protected = [source + suffix for suffix in ('', '-wal', '-shm', '-journal')]
        if any(os.path.normcase(target) == os.path.normcase(item) or
               (os.path.exists(target) and os.path.exists(item) and
                os.path.samefile(target, item)) for item in protected):
            raise ValueError('备份不能覆盖正在使用的数据库或其日志文件')
        if any(os.path.exists(target + suffix) for suffix in ('-wal', '-shm', '-journal')):
            raise ValueError('目标数据库存在活动日志，请选择新的备份文件')

        def check_cancelled(*_):
            if cancelled is not None and cancelled():
                raise InterruptedError('数据库备份已取消')

        check_cancelled()
        folder = os.path.dirname(target)
        os.makedirs(folder, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.ship-backup-', suffix='.db', dir=folder)
        os.close(fd)
        reader = writer = None
        try:
            reader = sqlite3.connect(Path(source).as_uri() + '?mode=ro', uri=True)
            writer = sqlite3.connect(temporary)
            reader.backup(writer, pages=256, progress=check_cancelled, sleep=0.01)
            check_cancelled()
            if writer.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise sqlite3.DatabaseError('备份文件完整性检查失败')
            writer.close()
            writer = None
            reader.close()
            reader = None
            check_cancelled()
            os.replace(temporary, target)
            return target
        finally:
            if writer is not None:
                writer.close()
            if reader is not None:
                reader.close()
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _close_connection(self) -> None:
        """关闭本线程持有的连接（切库 / 退出时用）"""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        self._local.conn = None
        self._local.path = None

    def _init_db(self):
        """初始化数据库表结构"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # 创建测量记录表
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    mmsi TEXT DEFAULT '0',
                    raw_height REAL,
                    corrected_height REAL,
                    correction_amount REAL,
                    confidence REAL,
                    laser_distance REAL,
                    focal_length_mm REAL,
                    fov_deg REAL,
                    pan_deg REAL,
                    tilt_deg REAL,
                    image_path TEXT,
                    video_path TEXT,
                    notes TEXT,
                    source_type TEXT DEFAULT 'image',
                    track_uid TEXT DEFAULT ''
                )
            ''')

            # 创建航迹表（目标跟踪）
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_uid TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    detected_at TEXT NOT NULL DEFAULT '',
                    track_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'tentative',
                    first_seen TEXT NOT NULL DEFAULT '',
                    last_seen TEXT NOT NULL DEFAULT '',
                    frame_count INTEGER NOT NULL DEFAULT 0,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    avg_height REAL NOT NULL DEFAULT 0.0,
                    avg_raw_height REAL NOT NULL DEFAULT 0.0,
                    avg_confidence REAL NOT NULL DEFAULT 0.0,
                    avg_distance REAL NOT NULL DEFAULT 0.0,
                    mmsi TEXT,
                    image_path TEXT,
                    video_path TEXT,
                    notes TEXT,
                    UNIQUE(track_uid, session_id)
                )
            ''')

            # 创建航迹观测表（逐帧记录）
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS track_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_uid TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    frame_index INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT NOT NULL DEFAULT '',
                    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    height REAL NOT NULL DEFAULT 0.0,
                    raw_height REAL NOT NULL DEFAULT 0.0,
                    distance REAL NOT NULL DEFAULT 0.0,
                    is_predicted INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(track_uid, session_id, frame_index)
                )
            ''')

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_track_obs_uid "
                           "ON track_observations(track_uid)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_tracks_session "
                           "ON tracks(session_id)")

            # 创建测量精度指标样本表（供 UI「精度统计」使用）
            #
            # 用 CREATE TABLE IF NOT EXISTS：老库里这张表不存在时会被正常建出，
            # 已存在时保持原样，因此不需要额外的迁移逻辑。
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS metric_samples (
                    id                INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id        TEXT    NOT NULL DEFAULT '',
                    detected_at       TEXT    NOT NULL DEFAULT '',
                    source_type       TEXT    NOT NULL DEFAULT 'image',
                    source_path       TEXT    NOT NULL DEFAULT '',
                    track_uid         TEXT    NOT NULL DEFAULT '',
                    track_id          INTEGER NOT NULL DEFAULT -1,
                    timestamp         TEXT    NOT NULL DEFAULT '',
                    frame_index       INTEGER NOT NULL DEFAULT 0,
                    raw_height        REAL,
                    corrected_height  REAL,
                    reference_height  REAL,
                    raw_reference_height REAL,
                    distance          REAL NOT NULL DEFAULT 0.0,
                    confidence        REAL NOT NULL DEFAULT 0.0,
                    abs_error         REAL,
                    rel_error         REAL,
                    raw_abs_error     REAL,
                    raw_rel_error     REAL,
                    jitter            REAL,
                    raw_jitter        REAL,
                    e1_edge           REAL,
                    e2_attitude       REAL,
                    e_total           REAL,
                    correction_ratio  REAL,
                    meters_per_pixel  REAL,
                    pixel_height      REAL,
                    raw_pixel_height  REAL,
                    pixel_reference_height REAL,
                    raw_pixel_reference_height REAL,
                    pixel_abs_error   REAL,
                    pixel_rel_error   REAL,
                    raw_pixel_abs_error REAL,
                    raw_pixel_rel_error REAL,
                    error_correction  INTEGER NOT NULL DEFAULT 0,
                    image_path        TEXT,
                    video_path        TEXT,
                    notes             TEXT
                )
            ''')

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metric_ts "
                           "ON metric_samples(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metric_sess "
                           "ON metric_samples(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metric_track "
                           "ON metric_samples(track_uid)")

            # 创建桥梁超高预警事件表
            #
            # 只记录"那一刻发生了什么"的轻量信息（时间、MMSI、高度、等级、来源文件路径），
            # **不存图片快照** —— 视频逐帧截图会迅速吃光内存，
            # 需要回看时按 source_path + frame_index 回到原视频里翻更省事。
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS over_height_events (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time    TEXT    NOT NULL DEFAULT '',
                    detected_at   TEXT    NOT NULL DEFAULT '',
                    mmsi          TEXT    NOT NULL DEFAULT '',
                    session_id    TEXT    NOT NULL DEFAULT '',
                    track_uid     TEXT    NOT NULL DEFAULT '',
                    height_m      REAL    NOT NULL DEFAULT 0.0,
                    threshold_m   REAL    NOT NULL DEFAULT 0.0,
                    exceed_ratio  REAL    NOT NULL DEFAULT 0.0,
                    level_threshold_m REAL NOT NULL DEFAULT 0.0,
                    alert_level   TEXT    NOT NULL DEFAULT '一级',
                    source_type   TEXT    NOT NULL DEFAULT 'image',
                    source_path   TEXT    NOT NULL DEFAULT '',
                    frame_index   INTEGER NOT NULL DEFAULT 0,
                    distance_m    REAL    NOT NULL DEFAULT 0.0,
                    confidence    REAL    NOT NULL DEFAULT 0.0,
                    acknowledged  INTEGER NOT NULL DEFAULT 0,
                    ack_time      TEXT    NOT NULL DEFAULT '',
                    notes         TEXT    NOT NULL DEFAULT ''
                )
            ''')

            cursor.execute("CREATE INDEX IF NOT EXISTS idx_overheight_ts "
                           "ON over_height_events(event_time)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_overheight_mmsi "
                           "ON over_height_events(mmsi)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_overheight_level "
                           "ON over_height_events(alert_level)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_overheight_session "
                           "ON over_height_events(session_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_overheight_ack "
                           "ON over_height_events(acknowledged)")

            # 2. 检查并升级旧数据库结构
            #
            # 迁移必须在这里（每次建表后）做，而不是只在 upgrade_database() 里做：
            # UI 与测试都是直接 new DatabaseManager()，不会调用 upgrade_database()，
            # 于是老库缺列时 insert_measurement 会一直抛
            # "table measurements has no column named mmsi"，测量记录全部写不进去。
            self._migrate_schema(cursor)

            conn.commit()

    # ------------------------------------------------------------------
    @staticmethod
    def _migrate_schema(cursor) -> List[str]:
        """
        幂等地补齐历史数据库缺失的列 / 索引

        每一步都单独容错：老库可能缺任意一列，
        迁移失败只记录并继续，不能让程序起不来。

        :param cursor: 数据库游标
        :return: 本次实际执行的变更说明
        """
        changes: List[str] = []
        try:
            return DatabaseManager._migrate_schema_impl(cursor, changes)
        except Exception as exc:
            print(f"数据库迁移告警（已跳过）: {exc}")
            return changes

    @staticmethod
    def _migrate_schema_impl(cursor, changes: List[str]) -> List[str]:

        # 3.1 measurements 表补列
        cursor.execute("PRAGMA table_info(measurements)")
        columns = [info[1] for info in cursor.fetchall()]
        if columns:
            if 'source_type' not in columns:
                cursor.execute("ALTER TABLE measurements ADD COLUMN source_type TEXT DEFAULT 'image'")
                changes.append("measurements.source_type")
                if 'video_path' in columns:
                    cursor.execute("""
                        UPDATE measurements
                        SET source_type = 'video'
                        WHERE video_path IS NOT NULL AND video_path != ''
                    """)
            if 'mmsi' not in columns:
                cursor.execute("ALTER TABLE measurements ADD COLUMN mmsi TEXT DEFAULT '0'")
                changes.append("measurements.mmsi")
            # 其余写入用到的列一律补齐（老库可能缺任意一列，
            # 缺列会让 insert_measurement 直接抛 "no such column"，
            # 表现为测量记录静默丢失）
            for col, col_type in (
                ('correction_amount', 'REAL'),
                ('confidence', 'REAL'),
                ('laser_distance', 'REAL'),
                ('focal_length_mm', 'REAL'),
                ('fov_deg', 'REAL'),
                ('pan_deg', 'REAL'),
                ('tilt_deg', 'REAL'),
                ('image_path', 'TEXT'),
                ('video_path', 'TEXT'),
                ('notes', 'TEXT'),
                # 航迹标识：让「数据库查询」能按航迹筛选，
                # 并把某条记录和它的整条航迹关联起来（"选中航迹"）。
                ('track_uid', 'TEXT'),
            ):
                if col not in columns:
                    cursor.execute(f"ALTER TABLE measurements ADD COLUMN {col} {col_type}")
                    changes.append(f"measurements.{col}")

        # 3.2 查询索引（每次查询都按 timestamp 过滤/排序，没索引就是全表扫）
        cursor.execute("PRAGMA index_list(measurements)")
        idx_names = {row[1] for row in cursor.fetchall()}
        if 'idx_measurements_ts' not in idx_names:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_measurements_ts "
                           "ON measurements(timestamp)")
            changes.append("idx_measurements_ts")

        if 'idx_measurements_track' not in idx_names:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_measurements_track "
                           "ON measurements(track_uid)")
            changes.append("idx_measurements_track")

        # 3.2.1 MMSI 查询索引
        #
        # 「数据库查询」页按 MMSI 过滤走的是 `mmsi LIKE ?`，
        # 没有索引就是**全表扫描**；表里存着 params_json / debug_info
        # 这些大字段，扫一遍的代价随记录数线性增长。
        if 'idx_measurements_mmsi' not in idx_names:
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_measurements_mmsi "
                           "ON measurements(mmsi)")
            changes.append("idx_measurements_mmsi")

        # 3.3 track_observations 补 session_id 列（便于按会话精确删除）
        cursor.execute("PRAGMA table_info(track_observations)")
        obs_columns = [info[1] for info in cursor.fetchall()]
        if obs_columns and 'session_id' not in obs_columns:
            cursor.execute("ALTER TABLE track_observations "
                           "ADD COLUMN session_id TEXT DEFAULT ''")
            changes.append("track_observations.session_id")
            # 用已有的 track_uid 回填会话号
            cursor.execute("""
                UPDATE track_observations
                SET session_id = substr(track_uid, 1,
                    CASE WHEN instr(track_uid, ':') > 0
                         THEN instr(track_uid, ':') - 1 ELSE length(track_uid) END)
                WHERE session_id = '' AND instr(track_uid, ':') > 0
            """)

        # 3.4 over_height_events 补 level_threshold_m 列
        # （等级改成"绝对高度触发"后，需要记下当时是撞上了哪一档）
        cursor.execute("PRAGMA table_info(over_height_events)")
        event_columns = [info[1] for info in cursor.fetchall()]
        if event_columns and 'level_threshold_m' not in event_columns:
            cursor.execute("ALTER TABLE over_height_events "
                           "ADD COLUMN level_threshold_m REAL DEFAULT 0.0")
            changes.append("over_height_events.level_threshold_m")

        # 3.5 over_height_events：删掉废弃的 notified 列，并补 detected_at 列
        changes.extend(DatabaseManager._migrate_over_height_events(cursor))

        # 3.6 tracks：唯一键改成 (track_uid, session_id)，并补 detected_at 列
        changes.extend(DatabaseManager._migrate_tracks(cursor))

        # 3.7 track_observations：唯一键加上 session_id
        changes.extend(DatabaseManager._migrate_track_observations(cursor))

        # 3.8 metric_samples：补 detected_at 列
        cursor.execute("PRAGMA table_info(metric_samples)")
        metric_columns = [info[1] for info in cursor.fetchall()]
        if metric_columns and 'detected_at' not in metric_columns:
            cursor.execute("ALTER TABLE metric_samples "
                           "ADD COLUMN detected_at TEXT NOT NULL DEFAULT ''")
            # 老样本没有"检测时刻"，用样本自身的时间戳兜底
            cursor.execute("UPDATE metric_samples SET detected_at = timestamp "
                           "WHERE detected_at = '' AND timestamp <> ''")
            changes.append("metric_samples.detected_at")

        # 3.9 metric_samples：补像素口径的列（第二十二轮）
        #
        # 像素口径与米制口径**分开记**：改正前 = 检测框像素高度，
        # 改正后 = 精化后上下边缘之差的像素高度，另各带一套参考值与误差。
        cursor.execute("PRAGMA table_info(metric_samples)")
        metric_columns = [info[1] for info in cursor.fetchall()]
        if metric_columns:
            for col, col_type in (
                ('raw_pixel_height', 'REAL'),
                ('pixel_reference_height', 'REAL'),
                ('raw_pixel_reference_height', 'REAL'),
                ('pixel_abs_error', 'REAL'),
                ('pixel_rel_error', 'REAL'),
                ('raw_pixel_abs_error', 'REAL'),
                ('raw_pixel_rel_error', 'REAL'),
            ):
                if col not in metric_columns:
                    cursor.execute(f"ALTER TABLE metric_samples "
                                   f"ADD COLUMN {col} {col_type}")
                    changes.append(f"metric_samples.{col}")

        if changes:
            print(f"数据库升级：{'、'.join(changes)}")
        return changes

    # ------------------------------------------------------------------
    @staticmethod
    def _rebuild_table(cursor, table: str, create_sql: str,
                       copy: List[Tuple[str, str]],
                       indexes: Tuple[str, ...] = ()) -> None:
        """
        按新表结构重建一张表（用于改唯一键 / 删列 / 加列）

        流程：旧表改名 → 建新表 → 按 copy 搬数据 → 删旧表 → 重建索引。
        ``copy`` 里的取值表达式在**旧表**上求值，因此可以用别的列做兜底。

        :param cursor: 已打开的游标
        :param table: 表名
        :param create_sql: 新表的 CREATE TABLE 语句
        :param copy: ``(新列名, 取值表达式)`` 列表
        :param indexes: 重建后要重新创建的索引语句
        """
        # 单条索引语句直接传字符串时，Python 会把它当成可迭代的字符串，
        # 这里统一包成元组，避免逐字符执行。
        if isinstance(indexes, str):
            indexes = (indexes,)
        old = f"{table}_old_rebuild"
        cursor.execute(f"ALTER TABLE {table} RENAME TO {old}")
        cursor.execute(create_sql)
        cols = ', '.join(c for c, _ in copy)
        exprs = ', '.join(e for _, e in copy)
        cursor.execute(f"INSERT INTO {table} ({cols}) SELECT {exprs} FROM {old}")
        cursor.execute(f"DROP TABLE {old}")
        for stmt in indexes:
            cursor.execute(stmt)

    @staticmethod
    def _migrate_over_height_events(cursor) -> List[str]:
        """重建 over_height_events：删掉 notified 列、补 detected_at 列"""
        changes: List[str] = []
        cursor.execute("PRAGMA table_info(over_height_events)")
        cols = [info[1] for info in cursor.fetchall()]
        if not cols:
            return changes
        has_notified = 'notified' in cols
        has_detected = 'detected_at' in cols
        if not has_notified and has_detected:
            return changes

        target = ('id', 'event_time', 'detected_at', 'mmsi', 'session_id', 'track_uid',
                  'height_m', 'threshold_m', 'exceed_ratio', 'level_threshold_m',
                  'alert_level', 'source_type', 'source_path', 'frame_index',
                  'distance_m', 'confidence', 'acknowledged', 'ack_time', 'notes')
        copy: List[Tuple[str, str]] = []
        for col in target:
            if col == 'detected_at':
                if has_detected:
                    copy.append((col, "CASE WHEN detected_at IS NULL OR "
                                      "detected_at='' THEN event_time "
                                      "ELSE detected_at END"))
                else:
                    # 老数据没有"检测时刻"，用事件时间兜底
                    copy.append((col, "event_time"))
                continue
            if col in cols:
                copy.append((col, col))

        create_sql = """CREATE TABLE over_height_events (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_time    TEXT    NOT NULL DEFAULT '',
                    detected_at   TEXT    NOT NULL DEFAULT '',
                    mmsi          TEXT    NOT NULL DEFAULT '',
                    session_id    TEXT    NOT NULL DEFAULT '',
                    track_uid     TEXT    NOT NULL DEFAULT '',
                    height_m      REAL    NOT NULL DEFAULT 0.0,
                    threshold_m   REAL    NOT NULL DEFAULT 0.0,
                    exceed_ratio  REAL    NOT NULL DEFAULT 0.0,
                    level_threshold_m REAL NOT NULL DEFAULT 0.0,
                    alert_level   TEXT    NOT NULL DEFAULT '一级',
                    source_type   TEXT    NOT NULL DEFAULT 'image',
                    source_path   TEXT    NOT NULL DEFAULT '',
                    frame_index   INTEGER NOT NULL DEFAULT 0,
                    distance_m    REAL    NOT NULL DEFAULT 0.0,
                    confidence    REAL    NOT NULL DEFAULT 0.0,
                    acknowledged  INTEGER NOT NULL DEFAULT 0,
                    ack_time      TEXT    NOT NULL DEFAULT '',
                    notes         TEXT    NOT NULL DEFAULT ''
                )"""
        DatabaseManager._rebuild_table(
            cursor, 'over_height_events', create_sql, copy,
            ('CREATE INDEX IF NOT EXISTS idx_overheight_ts '
             'ON over_height_events(event_time)',
             'CREATE INDEX IF NOT EXISTS idx_overheight_mmsi '
             'ON over_height_events(mmsi)',
             'CREATE INDEX IF NOT EXISTS idx_overheight_level '
             'ON over_height_events(alert_level)',
             'CREATE INDEX IF NOT EXISTS idx_overheight_session '
             'ON over_height_events(session_id)',
             'CREATE INDEX IF NOT EXISTS idx_overheight_ack '
             'ON over_height_events(acknowledged)'))
        if has_notified:
            changes.append('over_height_events.notified(已删除)')
        changes.append('over_height_events.detected_at')
        return changes

    @staticmethod
    def _migrate_tracks(cursor) -> List[str]:
        """重建 tracks：唯一键改成 (track_uid, session_id)，补 detected_at 列"""
        changes: List[str] = []
        cursor.execute("PRAGMA table_info(tracks)")
        cols = [info[1] for info in cursor.fetchall()]
        if not cols:
            return changes

        # 老表是 track_uid 单列 UNIQUE —— 同一个 MMSI 在第二次检测时会覆盖第一次
        old_single_unique = False
        cursor.execute("PRAGMA index_list(tracks)")
        for row in cursor.fetchall():
            if not row[2]:
                continue
            cursor.execute(f"PRAGMA index_info('{row[1]}')")
            if [r[2] for r in cursor.fetchall()] == ['track_uid']:
                old_single_unique = True
        has_detected = 'detected_at' in cols
        if not old_single_unique and has_detected:
            return changes

        target = ('id', 'track_uid', 'session_id', 'detected_at', 'track_id', 'status',
                  'first_seen', 'last_seen', 'frame_count', 'detection_count',
                  'avg_height', 'avg_raw_height', 'avg_confidence', 'avg_distance',
                  'mmsi', 'image_path', 'video_path', 'notes')
        copy: List[Tuple[str, str]] = []
        for col in target:
            if col == 'detected_at':
                if has_detected:
                    copy.append((col, "COALESCE(NULLIF(detected_at,''), first_seen)"))
                else:
                    copy.append((col, "first_seen"))
                continue
            if col in cols:
                copy.append((col, col))

        create_sql = """CREATE TABLE tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_uid TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    detected_at TEXT NOT NULL DEFAULT '',
                    track_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'tentative',
                    first_seen TEXT NOT NULL DEFAULT '',
                    last_seen TEXT NOT NULL DEFAULT '',
                    frame_count INTEGER NOT NULL DEFAULT 0,
                    detection_count INTEGER NOT NULL DEFAULT 0,
                    avg_height REAL NOT NULL DEFAULT 0.0,
                    avg_raw_height REAL NOT NULL DEFAULT 0.0,
                    avg_confidence REAL NOT NULL DEFAULT 0.0,
                    avg_distance REAL NOT NULL DEFAULT 0.0,
                    mmsi TEXT,
                    image_path TEXT,
                    video_path TEXT,
                    notes TEXT,
                    UNIQUE(track_uid, session_id)
                )"""
        DatabaseManager._rebuild_table(
            cursor, 'tracks', create_sql, copy,
            ('CREATE INDEX IF NOT EXISTS idx_tracks_session '
             'ON tracks(session_id)',))
        if old_single_unique:
            changes.append('tracks.track_uid(唯一键改为 track_uid+session_id)')
        changes.append('tracks.detected_at')
        return changes

    @staticmethod
    def _migrate_track_observations(cursor) -> List[str]:
        """重建 track_observations：唯一键改成 (track_uid, session_id, frame_index)"""
        changes: List[str] = []
        cursor.execute("PRAGMA table_info(track_observations)")
        cols = [info[1] for info in cursor.fetchall()]
        if not cols:
            return changes

        old_unique = False
        cursor.execute("PRAGMA index_list(track_observations)")
        for row in cursor.fetchall():
            if not row[2]:
                continue
            cursor.execute(f"PRAGMA index_info('{row[1]}')")
            if [r[2] for r in cursor.fetchall()] == ['track_uid', 'frame_index']:
                old_unique = True
        if not old_unique and 'session_id' in cols:
            return changes

        target = ('id', 'track_uid', 'session_id', 'frame_index', 'timestamp',
                  'x1', 'y1', 'x2', 'y2', 'confidence', 'height', 'raw_height',
                  'distance', 'is_predicted')
        copy: List[Tuple[str, str]] = []
        for col in target:
            if col in cols:
                copy.append((col, col))

        create_sql = """CREATE TABLE track_observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_uid TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT '',
                    frame_index INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT NOT NULL DEFAULT '',
                    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    height REAL NOT NULL DEFAULT 0.0,
                    raw_height REAL NOT NULL DEFAULT 0.0,
                    distance REAL NOT NULL DEFAULT 0.0,
                    is_predicted INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(track_uid, session_id, frame_index)
                )"""
        DatabaseManager._rebuild_table(
            cursor, 'track_observations', create_sql, copy,
            ('CREATE INDEX IF NOT EXISTS idx_track_obs_uid '
             'ON track_observations(track_uid)',))
        changes.append('track_observations(唯一键加上 session_id)')
        return changes

    #3.22 12 19新添加
    def upgrade_database(self):
        """
        升级数据库表结构。
        检查是否存在 source_type 字段，如果不存在则添加。
        """
        print("正在检查数据库版本...")

        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            # 1. 检查 source_type 字段是否存在
            cursor.execute("PRAGMA table_info(measurements)")
            columns = [info[1] for info in cursor.fetchall()]

            if 'source_type' not in columns:
                print("检测到旧版数据库结构，正在升级...")

                # 2. 添加新字段
                # SQLite 的 ALTER TABLE 只能添加列到末尾
                cursor.execute("ALTER TABLE measurements ADD COLUMN source_type TEXT DEFAULT 'image'")

                print("数据库升级成功：已添加 source_type 列。")

                # 3. (可选) 如果旧数据主要是图片，这里不需要额外操作，因为 DEFAULT 已设为 'image'
                # 如果旧数据混杂，可能需要编写 SQL 语句根据特定条件更新旧数据
                # 例如：如果有 video_path 但没有 image_path，则更新为 video
                cursor.execute("""
                    UPDATE measurements
                    SET source_type = 'video'
                    WHERE video_path IS NOT NULL AND video_path != ''
                """)
            else:
                print("数据库结构已是最新。")

            # 检查 mmsi 字段是否存在
            if 'mmsi' not in columns:
                cursor.execute("ALTER TABLE measurements ADD COLUMN mmsi TEXT DEFAULT '0'")
                print("数据库升级成功：已添加 mmsi 列。")

            # 2. metric_samples：删除已废弃的 e3_tilt 列
            #
            # e3（相机倾角 / 镜头畸变改正）已整体移除 —— 两者的实现都依赖
            # 写死的经验常数，没有标定依据。老库里还留着这一列，
            # 这里顺手删掉，免得界面/脚本里出现一个永远为 NULL 的字段。
            cursor.execute("PRAGMA table_info(metric_samples)")
            metric_columns = [info[1] for info in cursor.fetchall()]

            # 3. metric_samples：改正前的参考值单独一列
            #
            # 精度统计的口径是"改正前用改正前的 N 点平均值、改正后用改正后的
            # N 点平均值"，两个参考值不同，必须分开存。
            if 'raw_reference_height' not in metric_columns:
                cursor.execute("ALTER TABLE metric_samples "
                               "ADD COLUMN raw_reference_height REAL")
                print("数据库升级成功：已添加 metric_samples.raw_reference_height 列。")

            if 'e3_tilt' in metric_columns:
                try:
                    cursor.execute("ALTER TABLE metric_samples DROP COLUMN e3_tilt")
                    print("数据库升级成功：已删除 metric_samples.e3_tilt 列。")
                except Exception as exc:
                    # 老版本 SQLite 不支持 DROP COLUMN → 重建表
                    print(f"DROP COLUMN 不可用（{exc}），改为重建 metric_samples 表。")
                    self._rebuild_metric_samples_without_e3(cursor)

            conn.commit()

        except Exception as e:
            print(f"数据库升级出错: {e}")
            conn.rollback()
            raise
        finally:
            self._close_connection()

    def _rebuild_metric_samples_without_e3(self, cursor) -> None:
        """
        重建 ``metric_samples`` 表，删掉废弃的 ``e3_tilt`` 列

        仅在 SQLite 版本不支持 ``ALTER TABLE ... DROP COLUMN`` 时才会走到
        （Python 3.11 自带的 SQLite 一般都支持，这里是兜底路径）。

        :param cursor: 已打开的游标
        """
        cursor.execute("PRAGMA table_info(metric_samples)")
        old_cols = [info[1] for info in cursor.fetchall()]
        keep = [c for c in old_cols if c != 'e3_tilt']
        if not keep:
            return
        cols_sql = ", ".join(keep)
        cursor.execute("ALTER TABLE metric_samples RENAME TO metric_samples_old")
        cursor.execute(f'''
            CREATE TABLE metric_samples (
                {cols_sql}
            )
        ''')
        cursor.execute(
            f"INSERT INTO metric_samples ({cols_sql}) "
            f"SELECT {cols_sql} FROM metric_samples_old")
        cursor.execute("DROP TABLE metric_samples_old")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_metric_ts "
                       "ON metric_samples(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_metric_sess "
                       "ON metric_samples(session_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_metric_track "
                       "ON metric_samples(track_uid)")

    def insert_measurement(self,
                           raw_height: float,           # 原始高度值
                           corrected_height: float,     # 校正后高度值
                           confidence: float,           # 测量置信度
                           laser_distance: float,       # 距离 (激光或AIS)
                           focal_length_mm: float,      # 镜头焦距(毫米)
                           fov_deg: float,              # 视场角(度)
                           pan_deg: float,              # 水平旋转角度(度)
                           tilt_deg: float,             # 垂直倾斜角度(度)
                           image_path: str = None,      # 图像路径(可选)
                           video_path: str = None,      # 视频路径(可选)
                           notes: str = None,           # 备注信息(可选)
                           source_type: str = 'image',
                           mmsi: str = '0',
                           track_uid: str = '',
                           custom_timestamp: str = None) -> int:    # 新增参数：OSD时间戳
        """
        插入一条测量记录到数据库中

        :param track_uid: 航迹标识（"<会话号>:<航迹号>"），用于把这条记录
            关联到整条航迹；没有跟踪结果时留空即可。
        """
        # 计算高度校正值
        correction_amount = corrected_height - raw_height

        # 获取时间戳：优先使用传入的OSD日期，否则使用系统时间
        if custom_timestamp and len(custom_timestamp.strip()) > 5:
            # 简单校验，如果长度太短(如"--")则回退
            timestamp = custom_timestamp.strip()
        else:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._get_connection() as conn:
            cursor = conn.cursor()

            # 严格匹配 50-67 行定义的字段 (id自增，共16个字段)
            # timestamp, mmsi, raw_height, corrected_height, correction_amount, confidence,
            # laser_distance, focal_length_mm, fov_deg, pan_deg, tilt_deg,
            # image_path, video_path, notes, source_type

            cursor.execute('''
                INSERT INTO measurements
                (timestamp, mmsi, raw_height, corrected_height, correction_amount, confidence,
                 laser_distance, focal_length_mm, fov_deg, pan_deg, tilt_deg,
                 image_path, video_path, notes, source_type, track_uid)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, str(mmsi), raw_height, corrected_height, correction_amount, confidence,
                  laser_distance, focal_length_mm, fov_deg, pan_deg, tilt_deg,
                  image_path, video_path, notes, source_type, str(track_uid or '')))

            conn.commit()
            return cursor.lastrowid

    #3.22 12 24修改
    def search_measurements(self,
                            start_time: str = None,
                            end_time: str = None,
                            min_height: float = None,
                            max_height: float = None,
                            source_type: str = None,  # 新增参数
                            mmsi: str = None,
                            track_uid: str = None,
                            limit: int = 100) -> List[Dict]:
        """
        搜索测量记录

        :param start_time: 开始时间 (格式: "YYYY-MM-DD HH:MM:SS")
        :param end_time: 结束时间
        :param min_height: 最小高度
        :param max_height: 最大高度
        :param source_type: 数据来源筛选（image/video）；None 表示不过滤
        :param mmsi: 按 MMSI 检索（支持前缀匹配）；None 或空串表示不过滤
        :param track_uid: 按航迹筛选（支持前缀匹配）；None 或空串表示不过滤
        :param limit: 返回记录数量限制
        :return: 记录列表
        """
        return list(self.iter_measurements(start_time, end_time, min_height, max_height,
                                           source_type, mmsi, track_uid, limit))

    def iter_measurements(self, start_time=None, end_time=None, min_height=None,
                          max_height=None, source_type=None, mmsi=None,
                          track_uid=None, limit=-1) -> Iterator[Dict]:
        """逐条读取查询结果，导出默认遍历完整快照。"""
        query = "SELECT * FROM measurements WHERE 1=1"
        params = []

        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)

        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time)

        if min_height is not None:
            query += " AND corrected_height >= ?"
            params.append(min_height)

        if max_height is not None:
            query += " AND corrected_height <= ?"
            params.append(max_height)

        # 新增：数据来源筛选
        if source_type is not None:
            query += " AND source_type = ?"
            params.append(source_type)

        # 新增：MMSI 检索（统一身份标识，支持前缀匹配）
        if mmsi is not None and str(mmsi).strip():
            query += " AND mmsi LIKE ?"
            params.append(f"{str(mmsi).strip()}%")

        # 按航迹筛选（一条航迹 = 同一目标船的连续多帧）
        if track_uid is not None and str(track_uid).strip():
            query += " AND track_uid LIKE ?"
            params.append(f"{str(track_uid).strip()}%")

        query += " ORDER BY timestamp DESC, id DESC LIMIT ?"
        params.append(limit)
        cursor = self._get_connection().execute(query, params)
        try:
            for row in cursor:
                yield dict(row)
        finally:
            cursor.close()

    def export_measurements_csv(self, path: str, **filters) -> int:
        """流式导出，成功后替换目标文件，空查询及写入失败时保留原文件。"""
        columns = (
            ('id', 'ID'), ('source_type', '来源'), ('timestamp', '时间'),
            ('mmsi', 'MMSI'), ('track_uid', '航迹'), ('raw_height', '原始高度(m)'),
            ('corrected_height', '改正高度(m)'), ('correction_amount', '改正量(m)'),
            ('confidence', '置信度'), ('laser_distance', '距离(m)'),
            ('focal_length_mm', '焦距(mm)'), ('pan_deg', '水平角(度)'),
            ('tilt_deg', '俯仰角(度)'), ('image_path', '图片路径'),
            ('video_path', '视频路径'), ('fov_deg', '视场角(度)'), ('notes', '备注'),
        )
        if os.path.exists(path) and os.path.samefile(path, self.db_path):
            raise ValueError("导出路径不能覆盖当前数据库")
        count, temp = 0, None
        try:
            with tempfile.NamedTemporaryFile(
                    mode='w', encoding='utf-8-sig', newline='', delete=False,
                    dir=os.path.dirname(os.path.abspath(path))) as fh:
                temp = fh.name
                writer = csv.writer(fh)
                writer.writerow([title for _, title in columns])
                for row in self.iter_measurements(**filters):
                    writer.writerow([row.get(key) for key, _ in columns])
                    count += 1
            if count:
                os.replace(temp, path)
                temp = None
            return count
        finally:
            if temp and os.path.exists(temp):
                os.unlink(temp)

    def list_measurement_tracks(self, limit: int = 200) -> List[Dict[str, Any]]:
        """
        列出测量记录里出现过的航迹（用于「数据库查询」的航迹筛选）

        :return: [{'track_uid': ..., 'count': ..., 'last_time': ...,
            'mmsi': ...}, ...]，按最近出现时间倒序
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT track_uid,
                           COUNT(*) AS "count",
                           MAX(timestamp) AS last_time,
                           MAX(mmsi) AS mmsi
                    FROM measurements
                    WHERE track_uid IS NOT NULL AND track_uid != ''
                    GROUP BY track_uid
                    ORDER BY last_time DESC
                    LIMIT ?
                ''', (int(limit),))
                rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:
            print(f"[数据库] 读取航迹列表失败: {exc}")
            return []

    #3.22 12 14新添加
    def delete_measurements_by_time_range(self, start_time: str, end_time: str) -> int:
        """
        批量删除指定时间范围内的测量记录

        :param start_time: 开始时间 (格式: "YYYY-MM-DD HH:MM:SS")
        :param end_time: 结束时间 (格式: "YYYY-MM-DD HH:MM:SS")
        :return: 删除的记录数
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # 执行SQL删除语句
            cursor.execute(
                "DELETE FROM measurements WHERE timestamp BETWEEN ? AND ?",
                (start_time, end_time)
            )
            deleted_count = cursor.rowcount
            conn.commit()
            return deleted_count

    def _get_manual_distance(self, params: Dict) -> float:
        """
        从手动参数获取距离
        :param params: 参数字典
        :return: 距离值
        """
        value = params.get('laser_distance')
        return float(value) if value is not None else 0.0

    def _get_ocr_distance(self, params: Dict) -> float:
        """
        从 OCR 识别结果中取激光测距距离

        OCR 识别器（Core/ocr）会把 OSD 上的"激光测距:1200m"解析进
        ``params['laser_distance']``，这里直接取用。

        :param params: 参数字典
        :return: 距离值（米）；没有识别到时返回 0.0
        """
        for key in ('laser_distance', 'ocr_laser_distance'):
            value = params.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return 0.0

    def _get_ais_distance(self, params: Dict) -> float:
        """
        从 AIS 轨迹计算距离

        需要两样东西：
        1. AIS 读取器（``set_ais_reader`` 注入，或由调用方直接传 reader）
        2. params 中的 ``mmsi`` 与 ``timestamp``

        :param params: 参数字典
        :return: 距离值（米）；条件不足或查不到时返回 0.0
        """
        reader = params.get('ais_reader') or self._ais_reader
        if reader is None:
            return 0.0

        mmsi = params.get('mmsi')
        if not mmsi or str(mmsi) in ('0', 'None'):
            return 0.0

        timestamp = params.get('timestamp')
        try:
            target_ms = self._timestamp_to_ms(timestamp)
        except (ValueError, OSError, OverflowError) as exc:
            print(f"[AIS] 时间戳解析失败: {exc}")
            return 0.0
        if target_ms is None:
            return 0.0

        try:
            distance, message = reader.get_interpolated_distance_at_time(mmsi, target_ms)
        except Exception as exc:
            print(f"[AIS] 计算距离失败: {exc}")
            return 0.0

        if distance is None:
            print(f"[AIS] {message}")
            return 0.0
        print(f"[AIS] 距离 {distance:.1f} m（{message}）")
        return float(distance)

    @staticmethod
    def _timestamp_to_ms(timestamp) -> Optional[int]:
        """把 'YYYY-MM-DD HH:MM:SS' 之类的时间戳转成毫秒时间戳"""
        if timestamp is None:
            return None
        if isinstance(timestamp, (int, float)):
            return int(timestamp)
        return parse_timestamp_ms(timestamp)

    def set_ais_reader(self, reader) -> None:
        """
        注入 AIS 读取器（``Core.distance.integrated_distance_calculator.AISDataReader``）

        :param reader: AISDataReader 实例，None 表示解除绑定
        """
        self._ais_reader = reader
        print("[AIS] 已绑定 AIS 数据源" if reader else "[AIS] 已解除 AIS 数据源")

    def get_distance(self, params: Dict) -> float:
        """
        根据当前设置的距离数据源获取距离
        :param params: 参数字典
        :return: 距离值
        """
        distance_method = self._distance_methods.get(self.distance_source)
        if distance_method:
            return distance_method(params)
        return 0.0

    def set_distance_source(self, source):
        """
        设置距离数据源

        :param source: DistanceSource 枚举，或其字符串值（'manual'/'ocr'/'ais'）
        """
        if isinstance(source, DistanceSource):
            self.distance_source = source
        else:
            try:
                self.distance_source = DistanceSource(str(source).lower())
            except ValueError:
                print(f"无效的距离数据源: {source}")
                return
        print(f"距离数据源已设置为: {self.distance_source.value}")

    def get_all_measurements(self, limit: int = 100) -> List[Dict]:
        """获取所有测量记录"""
        return self.search_measurements(limit=limit)

    def delete_measurement(self, record_id: int) -> bool:
        """删除指定ID的记录"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM measurements WHERE id = ?", (record_id,))
            conn.commit()
            return cursor.rowcount > 0

    # ==================================================================
    # 目标跟踪：航迹持久化
    # ==================================================================

    def upsert_track(self,
                     track_uid: str,
                     track_id: int,
                     session_id: str = '',
                     status: str = 'tentative',
                     timestamp: Optional[str] = None,
                     first_seen: Optional[str] = None,
                     detected_at: Optional[str] = None,
                     frame_count: int = 0,
                     detection_count: int = 0,
                     avg_height: float = 0.0,
                     avg_raw_height: float = 0.0,
                     avg_confidence: float = 0.0,
                     avg_distance: float = 0.0,
                     mmsi: Optional[str] = None,
                     image_path: Optional[str] = None,
                     video_path: Optional[str] = None,
                     notes: Optional[str] = None) -> int:
        """
        新增或更新一条航迹（按 track_uid 去重）

        :param track_uid: 航迹标识，格式 "<session_id>:<track_id>" 或 "mmsi:<MMSI>"
        :param timestamp: 最近一次出现的时间
        :param first_seen: 首次出现的时间（更新时保留原值）
        :param detected_at: **本次检测发生**的时刻（写入记录的那一刻，
            与船舶画面上的时间无关）；同一会话内重复写入时保留首次的值
        :return: tracks 表的自增 id
        """
        ts = timestamp or datetime.now().isoformat(timespec='seconds')
        fs = first_seen or ts
        det = detected_at or datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        with self._get_connection() as conn:
            cursor = conn.cursor()
            # RETURNING id（SQLite ≥ 3.35）：upsert 完直接把 id 带回来，
            # 省掉一次额外的 SELECT —— 每条航迹写库原本是
            # "1 次写 + 1 次回读 SELECT + 2 次建连接"，现在只要 1 次写。
            sql = '''
                INSERT INTO tracks
                    (track_uid, session_id, detected_at, track_id, status,
                     first_seen, last_seen,
                     frame_count, detection_count, avg_height, avg_raw_height,
                     avg_confidence, avg_distance, mmsi, image_path, video_path, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_uid, session_id) DO UPDATE SET
                    status = excluded.status,
                    last_seen = excluded.last_seen,
                    frame_count = excluded.frame_count,
                    detection_count = excluded.detection_count,
                    avg_height = excluded.avg_height,
                    avg_raw_height = excluded.avg_raw_height,
                    avg_confidence = excluded.avg_confidence,
                    avg_distance = excluded.avg_distance,
                    mmsi = COALESCE(excluded.mmsi, tracks.mmsi),
                    image_path = COALESCE(excluded.image_path, tracks.image_path),
                    video_path = COALESCE(excluded.video_path, tracks.video_path),
                    notes = COALESCE(excluded.notes, tracks.notes)
                RETURNING id
            '''
            params = (track_uid, session_id, det, track_id, status, fs, ts,
                      frame_count, detection_count, avg_height, avg_raw_height,
                      avg_confidence, avg_distance, mmsi, image_path, video_path, notes)
            try:
                cursor.execute(sql, params)
                row = cursor.fetchone()
                conn.commit()
                if row is not None:
                    return int(row[0])
            except sqlite3.OperationalError:
                # 老版本 SQLite 不支持 RETURNING → 退回"写完再查"
                conn.rollback()
                cursor.execute('''
                    INSERT INTO tracks
                        (track_uid, session_id, detected_at, track_id, status,
                         first_seen, last_seen,
                         frame_count, detection_count, avg_height, avg_raw_height,
                         avg_confidence, avg_distance, mmsi, image_path, video_path, notes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(track_uid, session_id) DO UPDATE SET
                        status = excluded.status,
                        last_seen = excluded.last_seen,
                        frame_count = excluded.frame_count,
                        detection_count = excluded.detection_count,
                        avg_height = excluded.avg_height,
                        avg_raw_height = excluded.avg_raw_height,
                        avg_confidence = excluded.avg_confidence,
                        avg_distance = excluded.avg_distance,
                        mmsi = COALESCE(excluded.mmsi, tracks.mmsi),
                        image_path = COALESCE(excluded.image_path, tracks.image_path),
                        video_path = COALESCE(excluded.video_path, tracks.video_path),
                        notes = COALESCE(excluded.notes, tracks.notes)
                ''', params)
                conn.commit()
                cursor.execute(
                    "SELECT id FROM tracks WHERE track_uid = ? AND session_id = ?",
                    (track_uid, session_id))
                row = cursor.fetchone()
                return int(row['id']) if row else 0

    def insert_track_observation(self,
                                 track_uid: str,
                                 frame_index: int,
                                 timestamp: str,
                                 bbox,
                                 confidence: float = 0.0,
                                 height: float = 0.0,
                                 raw_height: float = 0.0,
                                 distance: float = 0.0,
                                 is_predicted: bool = False,
                                 session_id: str = '') -> int:
        """
        写入一条航迹观测（同一航迹、同一会话、同一帧只保留一条，重复写入则更新）

        :param bbox: (x1, y1, x2, y2)
        :return: track_observations 表的自增 id
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO track_observations
                    (track_uid, session_id, frame_index, timestamp,
                     x1, y1, x2, y2,
                     confidence, height, raw_height, distance, is_predicted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_uid, session_id, frame_index) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    x1 = excluded.x1, y1 = excluded.y1,
                    x2 = excluded.x2, y2 = excluded.y2,
                    confidence = excluded.confidence,
                    height = excluded.height,
                    raw_height = excluded.raw_height,
                    distance = excluded.distance,
                    is_predicted = excluded.is_predicted
            ''', (track_uid, str(session_id or ''), int(frame_index), timestamp,
                  x1, y1, x2, y2,
                  float(confidence), float(height), float(raw_height),
                  float(distance), 1 if is_predicted else 0))
            conn.commit()
            cursor.execute(
                "SELECT id FROM track_observations "
                "WHERE track_uid = ? AND session_id = ? AND frame_index = ?",
                (track_uid, str(session_id or ''), int(frame_index)))
            row = cursor.fetchone()
            return int(row['id']) if row else 0

    def get_track(self, track_uid: str,
                  session_id: Optional[str] = None) -> Optional[Dict]:
        """
        按 track_uid 取单条航迹

        同一个 track_uid（尤其是 ``mmsi:<MMSI>``）在不同会话下会有多行，
        这里默认取**最近写入**的一行；给了 session_id 则精确匹配该会话。
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if session_id is not None:
                cursor.execute(
                    "SELECT * FROM tracks WHERE track_uid = ? AND session_id = ? "
                    "ORDER BY id DESC LIMIT 1", (track_uid, session_id))
            else:
                cursor.execute(
                    "SELECT * FROM tracks WHERE track_uid = ? "
                    "ORDER BY id DESC LIMIT 1", (track_uid,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_tracks(self, session_id: Optional[str] = None,
                   limit: int = 200) -> List[Dict]:
        """取航迹列表（可按会话过滤）"""
        query = "SELECT * FROM tracks"
        params: List = []
        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(session_id)
        query += " ORDER BY last_seen DESC, id DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_track_observations(self, track_uid: str) -> List[Dict]:
        """取某条航迹的全部观测（按帧序）"""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM track_observations WHERE track_uid = ? ORDER BY frame_index ASC",
                (track_uid,))
            return [dict(row) for row in cursor.fetchall()]

    def delete_tracks_by_session(self, session_id: str) -> int:
        """
        删除某次会话的全部航迹及观测

        注意：``track_uid`` 的前缀匹配原本用 LIKE，而会话号里含有 '_'
        （形如 ``20250611_143022_a1b2c3``），在 LIKE 里 '_' 是**单字符通配符**，
        会误删形状相同的其它会话。这里改用 ESCAPE 转义，并把
        ``session_id`` 作为独立列精确匹配。
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            escaped = (str(session_id).replace('\\', '\\\\')
                       .replace('%', '\\%').replace('_', '\\_'))
            cursor.execute(
                "DELETE FROM track_observations "
                "WHERE track_uid LIKE ? ESCAPE '\\'",
                (f"{escaped}:%",))
            deleted = cursor.rowcount
            cursor.execute("DELETE FROM tracks WHERE session_id = ?", (session_id,))
            conn.commit()
            return deleted + cursor.rowcount

    # ==================================================================
    # 测量精度指标样本：供 UI「精度统计」功能使用
    # ==================================================================

    # metric_samples 的列白名单（顺序即批量 INSERT 的列顺序）
    #
    # 写入时只允许使用这里出现过的列：调用方传入的未知键会被直接忽略，
    # 既避免 SQL 注入，也避免"表里有列但不在白名单里"的混乱。
    _METRIC_COLUMNS = (
        'session_id', 'detected_at', 'source_type', 'source_path', 'track_uid', 'track_id',
        'timestamp', 'frame_index',
        'raw_height', 'corrected_height', 'reference_height',
        'raw_reference_height',
        'distance', 'confidence',
        'abs_error', 'rel_error', 'raw_abs_error', 'raw_rel_error',
        'jitter', 'raw_jitter',
        'e1_edge', 'e2_attitude', 'e_total',
        'correction_ratio', 'meters_per_pixel', 'pixel_height',
        'raw_pixel_height', 'pixel_reference_height',
        'raw_pixel_reference_height',
        'pixel_abs_error', 'pixel_rel_error',
        'raw_pixel_abs_error', 'raw_pixel_rel_error',
        'error_correction',
        'image_path', 'video_path', 'notes',
    )

    # NOT NULL 且有默认值的列：缺失时用这些安全默认值
    _METRIC_DEFAULTS = {
        'session_id': '',
        'detected_at': '',
        'source_type': 'image',
        'source_path': '',
        'track_uid': '',
        'track_id': -1,
        'timestamp': '',
        'frame_index': 0,
        'distance': 0.0,
        'confidence': 0.0,
        'error_correction': 0,
    }

    # 单次批量 INSERT 的最大行数
    #
    # sqlite3 的 SQL 变量数量上限是 999（SQLITE_MAX_VARIABLE_NUMBER），
    # 而 metric_samples 现在有 37 个可写列，999 // 37 = 27；这里取更保守的 20，
    # 保证 20 * 37 = 740 个变量，留足余量。
    _METRIC_BATCH_SIZE = 20

    @classmethod
    def _metric_row(cls, sample: Dict[str, Any]) -> List[Any]:
        """
        把一个样本字典规整成与 ``_METRIC_COLUMNS`` 一一对应的参数列表

        未知键直接忽略；缺失的可空列写 NULL；
        缺失的 NOT NULL 列用 ``_METRIC_DEFAULTS`` 里的安全默认值。

        :param sample: 样本字典
        :return: 与 _METRIC_COLUMNS 顺序一致的参数列表
        """
        row: List[Any] = []
        for col in cls._METRIC_COLUMNS:
            if col in sample and sample[col] is not None:
                row.append(sample[col])
            elif col in cls._METRIC_DEFAULTS:
                row.append(cls._METRIC_DEFAULTS[col])
            else:
                row.append(None)
        return row

    def insert_metric_sample(self, sample: Dict[str, Any]) -> int:
        """
        插入一条测量精度指标样本

        只写入 schema 中定义过的列，传入的未知键会被忽略。

        **注意**：``abs_error`` / ``rel_error`` 存的是**带符号**的误差
        （测量值 − 参考真值）。这样系统偏差（bias）可以由它直接求均值得到；
        而"平均绝对误差 MAE"= ``AVG(ABS(abs_error))``，两者不要混淆。

        :param sample: 样本字典（键名见 _METRIC_COLUMNS）
        :return: 新记录的自增 id；写入失败返回 0
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                placeholders = ', '.join(['?'] * len(self._METRIC_COLUMNS))
                cursor.execute(
                    f"INSERT INTO metric_samples ({', '.join(self._METRIC_COLUMNS)}) "
                    f"VALUES ({placeholders})",
                    self._metric_row(sample))
                conn.commit()
                return int(cursor.lastrowid or 0)
        except Exception as exc:
            print(f"[指标样本] 写入失败（已跳过）: {exc}")
            return 0

    def update_metric_sample(self, sample_id: int, sample: Dict[str, Any]) -> bool:
        """
        更新一条已存在的指标样本

        用于"补录/修改参考真值"这类场景：此时样本的行是既有的，
        再 INSERT 一条会产生重复记录，必须走 UPDATE。

        :param sample_id: 目标行的自增 id
        :param sample: 样本字典（键名见 _METRIC_COLUMNS，未知键忽略）
        :return: 是否成功更新
        """
        if not sample_id:
            return False
        try:
            row = self._metric_row(sample)
            assignments = ', '.join(
                f"{col} = ?" for col in self._METRIC_COLUMNS)
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"UPDATE metric_samples SET {assignments} WHERE id = ?",
                    list(row) + [int(sample_id)])
                conn.commit()
                return cursor.rowcount > 0
        except Exception as exc:
            print(f"[指标样本] 更新失败（已跳过）: {exc}")
            return False

    def insert_metric_samples(self, samples: List[Dict[str, Any]]) -> int:
        """
        批量插入测量精度指标样本（单条 INSERT 多 VALUES）

        为避免逐行 INSERT 的性能问题，内部按 ``_METRIC_BATCH_SIZE`` 分块，
        每块一条 INSERT 语句。任意一块出错则整批回滚并抛出异常，
        以便调用方知道数据并不完整。

        :param samples: 样本字典列表
        :return: 实际写入的条数
        :raises Exception: 写入失败（整批已回滚）
        """
        if not samples:
            return 0

        columns = ', '.join(self._METRIC_COLUMNS)
        placeholder_row = '(' + ', '.join(['?'] * len(self._METRIC_COLUMNS)) + ')'

        with self._get_connection() as conn:
            try:
                cursor = conn.cursor()
                for start in range(0, len(samples), self._METRIC_BATCH_SIZE):
                    chunk = samples[start:start + self._METRIC_BATCH_SIZE]
                    values = ','.join([placeholder_row] * len(chunk))
                    flat: List[Any] = []
                    for item in chunk:
                        flat.extend(self._metric_row(item))
                    cursor.execute(
                        f"INSERT INTO metric_samples ({columns}) VALUES {values}", flat)
                conn.commit()
                return len(samples)
            except Exception as exc:
                conn.rollback()
                print(f"[指标样本] 批量写入失败（已整批回滚）: {exc}")
                raise

    def query_metric_samples(self,
                             session_id: Optional[str] = None,
                             source_type: Optional[str] = None,
                             track_uid: Optional[str] = None,
                             since: Optional[str] = None,
                             limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        查询测量精度指标样本

        :param session_id: 会话号，None 表示不过滤
        :param source_type: 数据来源（image/video），None 表示不过滤
        :param track_uid: 航迹标识，None 表示不过滤
        :param since: 时间下界（timestamp >= since），None 表示不过滤
        :param limit: 返回条数上限；None 表示**不限制**（统计场景必须拿全量）
        :return: 样本字典列表（按 timestamp ASC, id ASC 排序）
        """
        query = "SELECT * FROM metric_samples WHERE 1=1"
        params: List[Any] = []

        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if source_type is not None:
            query += " AND source_type = ?"
            params.append(source_type)
        if track_uid is not None:
            query += " AND track_uid = ?"
            params.append(track_uid)
        if since is not None:
            query += " AND timestamp >= ?"
            params.append(since)

        query += " ORDER BY timestamp ASC, id ASC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def metric_summary(self,
                       session_id: Optional[str] = None,
                       source_type: Optional[str] = None) -> Dict[str, Any]:
        """
        汇总测量精度指标（一条 SQL 完成全部聚合）

        没有可用样本时，所有 mean_/rmse_/max_ 指标为 ``None``（而不是 0.0），
        以便 UI 能区分"误差为 0"与"没有数据"。

        :param session_id: 会话号，None 表示统计全部会话
        :param source_type: 数据来源（image/video），None 表示全部
        :return: 聚合指标字典
        """
        query = """
            SELECT
                COUNT(*)                                   AS sample_count,
                COUNT(reference_height)                    AS with_reference_count,
                AVG(ABS(abs_error))                        AS mean_abs_error,
                AVG(abs_error)                             AS bias,
                AVG(ABS(rel_error))                        AS mean_rel_error,
                AVG(abs_error * abs_error)                 AS _mean_sq_abs_error,
                MAX(ABS(abs_error))                        AS max_abs_error,
                MAX(ABS(rel_error))                        AS max_rel_error,
                AVG(ABS(raw_abs_error))                    AS mean_raw_abs_error,
                AVG(ABS(raw_rel_error))                    AS mean_raw_rel_error,
                MAX(ABS(raw_abs_error))                    AS max_raw_abs_error,
                AVG(ABS(jitter))                           AS mean_jitter,
                AVG(ABS(raw_jitter))                       AS mean_raw_jitter,
                AVG(raw_height)                            AS mean_raw_height,
                AVG(corrected_height)                      AS mean_corrected_height,
                AVG(confidence)                            AS mean_confidence,
                AVG(distance)                              AS mean_distance
            FROM metric_samples WHERE 1=1
        """
        params: List[Any] = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if source_type is not None:
            query += " AND source_type = ?"
            params.append(source_type)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            row = cursor.fetchone()

        raw: Dict[str, Any] = dict(row) if row else {}
        # 没有样本时 sqlite3 的 AVG 返回 NULL，这里统一保持 None
        for key, value in list(raw.items()):
            if value is None and key not in ('sample_count', 'with_reference_count'):
                raw[key] = None

        # RMSE = sqrt(AVG(abs_error^2))（SQLite 没有开方函数）
        mean_sq = raw.pop('_mean_sq_abs_error', None)
        raw['rmse_abs_error'] = math.sqrt(mean_sq) if mean_sq is not None else None
        return raw

    def clear_metrics(self, session_id: Optional[str] = None,
                      track_uid: Optional[str] = None) -> int:
        """
        删除指标样本

        :param session_id: 会话号；None 表示不限会话
        :param track_uid: 航迹标识；None 表示不限航迹
        :return: 删除的条数
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                query = "DELETE FROM metric_samples WHERE 1=1"
                params: List[Any] = []
                if session_id is not None:
                    query += " AND session_id = ?"
                    params.append(session_id)
                if track_uid is not None:
                    query += " AND track_uid = ?"
                    params.append(track_uid)
                if session_id is None and track_uid is None:
                    query = "DELETE FROM metric_samples"
                cursor.execute(query, params)
                deleted = cursor.rowcount
                conn.commit()
                return int(deleted)
        except Exception as exc:
            print(f"[指标样本] 清理失败（已跳过）: {exc}")
            return 0

    def metric_group_by_track(self,
                               session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        按航迹聚合指标样本

        每条航迹给出：样本数、平均改正后高度、平均原始高度、
        平均相对误差、平均抖动、最大相对误差。

        :param session_id: 会话号，None 表示聚合全部会话
        :return: 聚合结果字典列表
        """
        query = """
            SELECT
                track_uid,
                COUNT(*)                    AS sample_count,
                AVG(corrected_height)       AS mean_corrected_height,
                AVG(raw_height)             AS mean_raw_height,
                AVG(rel_error)              AS mean_rel_error,
                AVG(jitter)                 AS mean_jitter,
                MAX(rel_error)              AS max_rel_error,
                MAX(abs_error)              AS max_abs_error,
                AVG(confidence)             AS mean_confidence
            FROM metric_samples
        """
        params: List[Any] = []
        if session_id is not None:
            query += " WHERE session_id = ?"
            params.append(session_id)
        query += " GROUP BY track_uid ORDER BY track_uid ASC"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    # ==================================================================
    # 桥梁超高预警事件
    # ==================================================================

    #: over_height_events 的可写列（白名单，防止调用方塞进未知列）
    _OVER_HEIGHT_COLUMNS: Tuple[str, ...] = (
        'event_time', 'detected_at', 'mmsi', 'session_id', 'track_uid',
        'height_m', 'threshold_m', 'exceed_ratio', 'level_threshold_m',
        'alert_level', 'source_type', 'source_path', 'frame_index', 'distance_m',
        'confidence', 'acknowledged', 'ack_time', 'notes',
    )

    def insert_over_height_event(self, event: Dict[str, Any]) -> int:
        """
        写入一条超高预警事件

        :param event: 事件字典（键名见 ``_OVER_HEIGHT_COLUMNS``）
        :return: 新记录的自增 id；失败返回 0
        """
        try:
            cols = self._OVER_HEIGHT_COLUMNS
            row = dict(event)
            # detected_at = 写入记录的那一刻（不是船舶画面上的时间）
            if not row.get('detected_at'):
                row['detected_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            # 只写有值的列：DEFAULT 只在"不写这一列"时生效，
            # 显式写 NULL 会违反 NOT NULL 约束、让整条记录写不进去
            present = [c for c in cols if row.get(c) is not None]
            values = [row.get(c) for c in present]
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    f"INSERT INTO over_height_events ({', '.join(present)}) "
                    f"VALUES ({', '.join(['?'] * len(present))})", values)
                conn.commit()
                return int(cursor.lastrowid or 0)
        except Exception as exc:
            print(f"[超高事件] 写入失败（已跳过）: {exc}")
            return 0

    def find_over_height_event_id(self,
                                  session_id: str = '',
                                  event_time: str = '',
                                  mmsi: str = '',
                                  height_m: Optional[float] = None,
                                  frame_index: Optional[int] = None,
                                  ) -> int:
        """
        按**完整事件键**找一条超高事件的主键

        不能只按 ``event_time`` 找：它只到秒，而链路是 1 Hz 检测 ——
        同一秒可能有多条事件，只按时间匹配会处理到**别的记录**上。

        :param session_id: 会话号；留空表示不参与匹配
        :param event_time: 事件时刻；留空表示不参与匹配
        :param mmsi: 船号；留空表示不参与匹配
        :param height_m: 实测高度（米）；None 表示不参与匹配
        :param frame_index: 帧号；None 表示不参与匹配
        :return: 命中的主键；没有命中返回 0
        """
        ids = self.find_over_height_event_ids(
            session_id=session_id, event_time=event_time, mmsi=mmsi,
            height_m=height_m, frame_index=frame_index, limit=1)
        return ids[0] if ids else 0

    def find_over_height_event_ids(self,
                                  session_id: str = '',
                                  event_time: str = '',
                                  mmsi: str = '',
                                  height_m: Optional[float] = None,
                                  frame_index: Optional[int] = None,
                                  limit: int = 2,
                                  ) -> List[int]:
        """
        按事件键列出**所有**候选主键（``find_over_height_event_id`` 的多值版）

        界面侧用它做**冲突诊断** —— 某行没入库时，看看库里同船同刻有几条。

        :param limit: 最多返回几条候选
        :return: 主键列表（按 id 倒序）
        """
        query = "SELECT id FROM over_height_events WHERE 1=1"
        params: List[Any] = []
        if session_id:
            query += " AND session_id = ?"
            params.append(str(session_id))
        if event_time:
            query += " AND event_time = ?"
            params.append(str(event_time))
        if mmsi:
            query += " AND mmsi = ?"
            params.append(str(mmsi))
        if height_m is not None:
            query += " AND ABS(height_m - ?) < 0.005"
            params.append(float(height_m))
        if frame_index is not None:
            query += " AND frame_index = ?"
            params.append(int(frame_index))
        if not params:
            return []
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, params)
                rows = cursor.fetchall()
            return [int(r[0] or 0) for r in rows if r and r[0]]
        except Exception as exc:
            print(f"[超高事件] 按事件键查找失败: {exc}")
            return []

    def query_over_height_events(self,
                                 mmsi: Optional[str] = None,
                                 alert_level: Optional[str] = None,
                                 session_id: Optional[str] = None,
                                 source_type: Optional[str] = None,
                                 since: Optional[str] = None,
                                 acknowledged: Optional[int] = None,
                                 limit: Optional[int] = 500) -> List[Dict[str, Any]]:
        """
        查询超高预警事件（默认按时间倒序，最新的在前）

        :param mmsi: 只查某个 MMSI（**精确匹配**）；None 表示不过滤
        :param alert_level: 只查某个等级；None 表示不过滤
        :param session_id: 只查某个会话；None 表示不过滤
        :param source_type: 只查某个来源（image / video）；None 表示不过滤
        :param since: 时间下界（event_time >= since）；None 表示不过滤
        :param acknowledged: 是否已复位；None 表示不过滤
        :param limit: 返回条数上限；None 表示不限制
        :return: 事件字典列表
        """
        query = "SELECT * FROM over_height_events WHERE 1=1"
        params: List[Any] = []

        if mmsi is not None and str(mmsi).strip():
            query += " AND mmsi = ?"
            params.append(str(mmsi).strip())
        if alert_level is not None and str(alert_level).strip():
            query += " AND alert_level = ?"
            params.append(str(alert_level).strip())
        if session_id is not None and str(session_id).strip():
            query += " AND session_id = ?"
            params.append(str(session_id).strip())
        if source_type is not None and str(source_type).strip():
            query += " AND source_type = ?"
            params.append(str(source_type).strip())
        if since is not None and str(since).strip():
            query += " AND event_time >= ?"
            params.append(str(since).strip())
        if acknowledged is not None:
            query += " AND acknowledged = ?"
            params.append(int(acknowledged))

        query += " ORDER BY event_time DESC, id DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(int(limit))

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def count_over_height_events(self,
                                 mmsi: Optional[str] = None,
                                 alert_level: Optional[str] = None,
                                 session_id: Optional[str] = None,
                                 source_type: Optional[str] = None,
                                 since: Optional[str] = None,
                                 acknowledged: Optional[int] = None) -> int:
        """
        统计符合筛选条件的超高事件条数

        批量复位前要先告诉用户"会复位几条"，所以这里单独做一条 COUNT，
        不必把整表事件都读进内存。
        """
        query = "SELECT COUNT(*) FROM over_height_events WHERE 1=1"
        params: List[Any] = []
        if mmsi is not None and str(mmsi).strip():
            query += " AND mmsi = ?"
            params.append(str(mmsi).strip())
        if alert_level is not None and str(alert_level).strip():
            query += " AND alert_level = ?"
            params.append(str(alert_level).strip())
        if session_id is not None and str(session_id).strip():
            query += " AND session_id = ?"
            params.append(str(session_id).strip())
        if source_type is not None and str(source_type).strip():
            query += " AND source_type = ?"
            params.append(str(source_type).strip())
        if since is not None and str(since).strip():
            query += " AND event_time >= ?"
            params.append(str(since).strip())
        if acknowledged is not None:
            query += " AND acknowledged = ?"
            params.append(int(acknowledged))
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            row = cursor.fetchone()
        return int(row[0] or 0) if row else 0

    def acknowledge_over_height_events(self,
                                       event_id: Optional[int] = None,
                                       ack_time: str = '',
                                       mmsi: Optional[str] = None,
                                       alert_level: Optional[str] = None,
                                       session_id: Optional[str] = None,
                                       source_type: Optional[str] = None,
                                       since: Optional[str] = None,
                                       only_unacknowledged: bool = True) -> int:
        """
        复位（确认）超高事件

        :param event_id: 指定事件 id；None 表示按下面的筛选条件**批量**复位
        :param ack_time: 复位时刻；留空则取当前时间
        :param mmsi: 批量复位时的 MMSI 筛选（精确匹配）
        :param alert_level: 批量复位时的等级筛选
        :param session_id: 批量复位时的会话筛选
        :param source_type: 批量复位时的来源筛选（image / video）
        :param since: 批量复位时的时间下界（event_time >= since）
        :param only_unacknowledged: 批量复位时只处理尚未复位的事件
        :return: 受影响的事件数
        """
        if not ack_time:
            ack_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                if event_id is not None:
                    cursor.execute(
                        "UPDATE over_height_events SET acknowledged = 1, ack_time = ? "
                        "WHERE id = ?", (ack_time, int(event_id)))
                else:
                    # 批量复位必须**带上筛选条件**：界面上"全部复位"的语义是
                    # "复位当前筛选结果里的全部"，如果直接 UPDATE 全表，
                    # 别的 MMSI / 别的时段的事件也会被一起复位掉。
                    query = ("UPDATE over_height_events "
                             "SET acknowledged = 1, ack_time = ? WHERE 1=1")
                    params: List[Any] = [ack_time]
                    if only_unacknowledged:
                        query += " AND acknowledged = 0"
                    if mmsi is not None and str(mmsi).strip():
                        query += " AND mmsi = ?"
                        params.append(str(mmsi).strip())
                    if alert_level is not None and str(alert_level).strip():
                        query += " AND alert_level = ?"
                        params.append(str(alert_level).strip())
                    if session_id is not None and str(session_id).strip():
                        query += " AND session_id = ?"
                        params.append(str(session_id).strip())
                    if source_type is not None and str(source_type).strip():
                        query += " AND source_type = ?"
                        params.append(str(source_type).strip())
                    if since is not None and str(since).strip():
                        query += " AND event_time >= ?"
                        params.append(str(since).strip())
                    cursor.execute(query, params)
                updated = cursor.rowcount
                conn.commit()
                return int(updated)
        except Exception as exc:
            print(f"[超高事件] 复位失败（已跳过）: {exc}")
            return 0

    def clear_over_height_events(self,
                                 acknowledged_only: bool = True,
                                 mmsi: Optional[str] = None,
                                 alert_level: Optional[str] = None,
                                 session_id: Optional[str] = None,
                                 source_type: Optional[str] = None,
                                 since: Optional[str] = None,
                                 event_ids: Optional[Sequence[int]] = None
                                 ) -> int:
        """
        删除超高事件记录

        :param acknowledged_only: True 表示只删已复位的；False 表示全删
        :param mmsi / alert_level / session_id / since: 删除时的筛选条件
        :param event_ids: 指定要删除的记录主键。给了就**只删这几条**，
            忽略其它筛选条件（用于"删除选中"这一条一条的操作）。
        :return: 删除的条数
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                # 按主键精确删除：界面上的「删除选中」走这条路
                if event_ids is not None:
                    ids = [int(i) for i in event_ids if int(i) > 0]
                    if not ids:
                        return 0
                    placeholders = ','.join('?' * len(ids))
                    cursor.execute(
                        "DELETE FROM over_height_events "
                        f"WHERE id IN ({placeholders})", ids)
                    deleted = cursor.rowcount
                    conn.commit()
                    return int(deleted)
                query = "DELETE FROM over_height_events WHERE 1=1"
                params: List[Any] = []
                if acknowledged_only:
                    query += " AND acknowledged = 1"
                if mmsi is not None and str(mmsi).strip():
                    query += " AND mmsi = ?"
                    params.append(str(mmsi).strip())
                if alert_level is not None and str(alert_level).strip():
                    query += " AND alert_level = ?"
                    params.append(str(alert_level).strip())
                if session_id is not None and str(session_id).strip():
                    query += " AND session_id = ?"
                    params.append(str(session_id).strip())
                if source_type is not None and str(source_type).strip():
                    query += " AND source_type = ?"
                    params.append(str(source_type).strip())
                if since is not None and str(since).strip():
                    query += " AND event_time >= ?"
                    params.append(str(since).strip())
                cursor.execute(query, params)
                deleted = cursor.rowcount
                conn.commit()
                return int(deleted)
        except Exception as exc:
            print(f"[超高事件] 清理失败（已跳过）: {exc}")
            return 0

    def over_height_summary(self) -> Dict[str, Any]:
        """
        汇总超高事件（一条 SQL 完成聚合）

        :return: ``{总数, 未确认数, 最高等级, 最大超出倍数, 各级别数量}``
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT COUNT(*) AS total, "
                "SUM(CASE WHEN acknowledged = 0 THEN 1 ELSE 0 END) AS pending, "
                "MAX(exceed_ratio) AS max_ratio FROM over_height_events")
            row = cursor.fetchone()
            cursor.execute(
                "SELECT alert_level, COUNT(*) AS n FROM over_height_events "
                "GROUP BY alert_level")
            by_level = {r['alert_level']: int(r['n']) for r in cursor.fetchall()}

        raw = dict(row) if row else {}
        total = int(raw.get('total') or 0)
        pending = int(raw.get('pending') or 0)

        # 最高等级按严重度排序取，而不是靠数据库的字符串比较
        from ..alerting.config import level_rank
        max_level = ''
        for lvl in by_level:
            if not max_level or level_rank(lvl) > level_rank(max_level):
                max_level = lvl

        return {
            'total': total,
            'pending': pending,
            'by_level': by_level,
            'max_level': max_level,
            'max_ratio': float(raw.get('max_ratio') or 0.0),
        }
