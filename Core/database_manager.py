import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from enum import Enum
from .app_paths import get_data_dir, get_database_path

class DistanceSource(Enum):
    """距离数据来源枚举"""
    MANUAL = "manual"  # 手动输入
    OCR = "ocr"        # OCR扫描
    AIS = "ais"        # AIS数据计算


# 数据库文件路径
DB_DIR = get_data_dir()
DB_FILE = get_database_path()


class DatabaseManager:
    def __init__(self, db_path: str = DB_FILE):
        """初始化数据库管理器"""
        self.db_path = db_path
        self._ensure_dir_exists()
        self._init_db()
        # 新增：初始化距离数据源
        self.distance_source = DistanceSource.MANUAL  # 默认为手动输入
        self._distance_methods = {
            DistanceSource.MANUAL: self._get_manual_distance,
            DistanceSource.OCR: self._get_ocr_distance,
            DistanceSource.AIS: self._get_ais_distance
        }

    def _ensure_dir_exists(self):
        """确保数据库目录存在"""
        if not os.path.exists(DB_DIR):
            os.makedirs(DB_DIR)

    def _get_connection(self):
        """获取数据库连接"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # 允许通过列名访问
        return conn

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
                    source_type TEXT DEFAULT 'image'
                )
            ''')

            # 2. 检查并升级旧数据库（添加 source_type 列）
            # 获取表信息
            cursor.execute("PRAGMA table_info(measurements)")
            columns = [info[1] for info in cursor.fetchall()]

            # 如果 source_type 列不存在，则添加
            if 'source_type' not in columns:
                print("检测到旧版数据库结构，正在升级...")
                try:
                    cursor.execute("ALTER TABLE measurements ADD COLUMN source_type TEXT DEFAULT 'image'")
                    print("数据库升级成功：已添加 source_type 列。")
                    conn.commit()
                except Exception as e:
                    print(f"数据库升级失败: {e}")
            else:
                print("数据库结构已是最新。")

            conn.commit()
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

            conn.commit()

        except Exception as e:
            print(f"数据库升级出错: {e}")
            conn.rollback()
        finally:
            conn.close()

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
                           custom_timestamp: str = None) -> int:    # 新增参数：OSD时间戳
        """
        插入一条测量记录到数据库中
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
                 image_path, video_path, notes, source_type)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, str(mmsi), raw_height, corrected_height, correction_amount, confidence,
                  laser_distance, focal_length_mm, fov_deg, pan_deg, tilt_deg, 
                  image_path, video_path, notes, source_type))

            conn.commit()
            return cursor.lastrowid

    #3.22 12 24修改
    def search_measurements(self,
                            start_time: str = None,
                            end_time: str = None,
                            min_height: float = None,
                            max_height: float = None,
                            source_type: str = None,  # 新增参数
                            limit: int = 100) -> List[Dict]:
        """
        搜索测量记录

        :param start_time: 开始时间 (格式: "YYYY-MM-DD HH:MM:SS")
        :param end_time: 结束时间
        :param min_height: 最小高度
        :param max_height: 最大高度
        :param limit: 返回记录数量限制
        :return: 记录列表
        """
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

        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()

            # 将行转换为字典列表
            results = []
            for row in rows:
                results.append(dict(row))
            return results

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
        return params.get('laser_distance', 0.0)

    def _get_ocr_distance(self, params: Dict) -> float:
        """
        从OCR扫描获取距离（预留接口）
        :param params: 参数字典
        :return: 距离值
        """
        # TODO: 实现OCR扫描获取距离的逻辑
        # 这里可以调用OCR模块扫描屏幕或图像，提取距离信息
        # 示例：
        # ocr_distance = self._ocr_module.scan_distance()
        # return ocr_distance if ocr_distance else 0.0
        return 0.0  # 暂时返回0，待实现

    def _get_ais_distance(self, params: Dict) -> float:
        """
        从AIS数据计算距离（预留接口）
        :param params: 参数字典
        :return: 距离值
        """
        # TODO: 实现从AIS数据计算距离的逻辑
        # 这里可以调用AIS模块，根据船舶位置和观测点位置计算距离
        # 示例：
        # ais_distance = self._ais_module.calculate_distance(params.get('mmsi'))
        # return ais_distance if ais_distance else 0.0
        return 0.0  # 暂时返回0，待实现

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

    def set_distance_source(self, source: DistanceSource):
        """
        设置距离数据源
        :param source: 距离数据源类型
        """
        if source in DistanceSource:
            self.distance_source = source
            print(f"距离数据源已设置为: {source.value}")
        else:
            print(f"无效的距离数据源: {source}")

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
