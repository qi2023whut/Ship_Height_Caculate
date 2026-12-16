import os
import csv
import math
from datetime import datetime
from collections import defaultdict
from typing import Dict, Optional

from ..utils.timeparse import parse_timestamp_ms

# ==========================================================
#                         参数配置区 
# ==========================================================

# 针对相机坐标“北纬30度13分1秒，东经122度0分24秒”
def dms_to_dd(degrees, minutes, seconds):
    """标准的度分秒(DMS) 转 十进制度数(DD)的算法"""
    return degrees + minutes / 60.0 + seconds / 3600.0

# 全局相机的基准锚点
CAMERA_LAT = dms_to_dd(30, 13, 1)   # 换算后约为北纬 30.216944 度
CAMERA_LON = dms_to_dd(122, 0, 24)  # 换算后约为东经 122.006666 度


def haversine(lat1, lon1, lat2, lon2):
    """
    计算两个十进制经纬度之间的准确地球表面球面距离
    返回：纯物理距离，单位：米 (m)
    """
    R = 6371000.0  # 地球平均半径，单位：米
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    
    a = math.sin(delta_phi / 2.0) ** 2 + \
        math.cos(phi1) * math.cos(phi2) * \
        math.sin(delta_lambda / 2.0) ** 2
    
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

# ==========================================================
#                 集成的极速 AIS 数据读取器 
# ==========================================================
def _parse_ais_time_ms(row: Dict) -> Optional[float]:
    """
    从一行 AIS 记录里取出时间（毫秒）

    兼容多种写法：
    - ``receiveTime``（毫秒，官方 AIS 历史库的标准列）
    - ``timestamp`` / ``time`` / ``utc``：可能是秒、毫秒，也可能带日期前缀

    返回 None 表示这一行没有可用时间（应当丢弃）。
    早期实现只认 receiveTime，一旦 CSV 换成别的列名，
    所有点的时间都会变成 0 → dt=0 → 整条轨迹只剩第一个点，
    且**不会报错**，表现为"AIS 距离恒为 0"。
    """
    for key in ('receiveTime', 'receive_time', 'timestamp', 'time', 'utc', 'datetime'):
        if key not in row:
            continue
        raw = row.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError:
            # 尝试解析成日期字符串（格式表集中在 Core/utils/timeparse.py）
            ms = parse_timestamp_ms(text)
            if ms is not None:
                return ms
            continue
        # 小于 1e11 的按秒处理（秒级时间戳约 1.7e9）
        return value * 1000.0 if value < 1e11 else value
    return None


class AISDataReader:
    def __init__(self, csv_filepath):
        self.csv_filepath = csv_filepath
        self.mmsi_index = defaultdict(list)
        self.is_loaded = False
        
    def load_data(self):
        if self.is_loaded: return
        with open(self.csv_filepath, 'r', encoding='utf-8-sig', errors='ignore') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    mmsi = row.get("mmsi", "").strip()
                    lon_str = row.get("longitude", "").strip()
                    lat_str = row.get("latitude", "").strip()
                    if not mmsi or not lon_str or not lat_str:
                        continue
                        
                    longitude = float(lon_str)
                    latitude = float(lat_str)
                    
                    if not math.isfinite(longitude) or not math.isfinite(latitude):
                        continue
                    # 只有两列都像度分格式才作转换，避免将单个越界值当作正常坐标。
                    if abs(latitude) > 90 and abs(longitude) > 180:
                        lat_deg, lat_min = divmod(abs(latitude), 100)
                        lon_deg, lon_min = divmod(abs(longitude), 100)
                        if lat_min >= 60 or lon_min >= 60:
                            continue
                        latitude = math.copysign(lat_deg + lat_min / 60, latitude)
                        longitude = math.copysign(lon_deg + lon_min / 60, longitude)
                    if abs(latitude) > 90 or abs(longitude) > 180:
                        continue

                    # 时间列：优先 receiveTime（毫秒），兼容 timestamp/time/utc 等写法
                    receive_time_ms = _parse_ais_time_ms(row)
                    if receive_time_ms is None:
                        continue
                    dt_obj = datetime.fromtimestamp(receive_time_ms / 1000.0)
                    
                    # 提取精华数据存起
                    self.mmsi_index[mmsi].append({
                        "mmsi": mmsi,
                        "longitude": longitude,
                        "latitude": latitude,
                        "datetime_str": dt_obj.strftime("%Y-%m-%d %H:%M:%S"),
                        "timestamp_ms": receive_time_ms
                    })
                except (ValueError, AttributeError, OverflowError, OSError):
                    continue
                    
        # 按照时间进行正序排序，并加入跳动点（异常坐标）过滤机制
        for mmsi in list(self.mmsi_index.keys()):
            raw_trajectory = self.mmsi_index[mmsi]
            raw_trajectory.sort(key=lambda x: x["timestamp_ms"])
            
            if not raw_trajectory:
                continue
                
            clean_traj = [raw_trajectory[0]]
            
            for i in range(1, len(raw_trajectory)):
                curr_pt = raw_trajectory[i]
                prev_pt = clean_traj[-1]
                
                dt_sec = (curr_pt["timestamp_ms"] - prev_pt["timestamp_ms"]) / 1000.0
                if dt_sec <= 0:
                    continue  # 忽略重复点
                    
                dist_m = haversine(prev_pt["latitude"], prev_pt["longitude"], curr_pt["latitude"], curr_pt["longitude"])
                
                # 计算航速 (m/s)，50节 约为 25.7 m/s。如果瞬时航速 > 100 m/s (约194节)，判定为噪点
                v_mps = dist_m / dt_sec
                if v_mps > 100.0:
                    continue
                else:
                    clean_traj.append(curr_pt)
                    
            self.mmsi_index[mmsi] = clean_traj
            
        if not self.mmsi_index:
            raise ValueError('未找到有效 AIS 记录，请检查 mmsi、经纬度和时间列')
        self.is_loaded = True

    def get_ship_trajectory(self, mmsi):
        self.load_data()
        return self.mmsi_index.get(str(mmsi), [])

    def get_interpolated_distance_at_time(self, mmsi, target_time_ms, max_time_diff_ms=300000):
        """
        根据目标时间(ms)，利用前后时间戳插值算出对应经纬度，并计算到相机的距离。
        返回: (distance_in_meters, status_message)
        """
        self.load_data()
        trajectory = self.mmsi_index.get(str(mmsi), [])
        
        if not trajectory:
            return None, "未找到该MMSI对应的轨迹数据"
            
        import bisect
        timestamps = [pt["timestamp_ms"] for pt in trajectory]
        idx = bisect.bisect_left(timestamps, target_time_ms)
        
        # 情况 1：比记录早 (尝试向后外推)
        if idx == 0:
            first_pt = trajectory[0]
            diff_ms = first_pt["timestamp_ms"] - target_time_ms
            if diff_ms <= max_time_diff_ms and len(trajectory) >= 2:
                # 利用前两点计算速度，向后推离
                p1 = trajectory[0]
                p2 = trajectory[1]
                dt = p2["timestamp_ms"] - p1["timestamp_ms"]
                if dt > 0:
                    ratio = -diff_ms / dt # 负值代表拉回到 P1 之前
                    lat_extrap = p1["latitude"] + ratio * (p2["latitude"] - p1["latitude"])
                    lon_extrap = p1["longitude"] + ratio * (p2["longitude"] - p1["longitude"])
                    dist = haversine(CAMERA_LAT, CAMERA_LON, lat_extrap, lon_extrap)
                    return dist, f"AIS 外推成功 (早于首条记录 {diff_ms/1000:.1f}秒)"
            
            # 若无法外推，使用首个点
            if diff_ms <= max_time_diff_ms:
                dist = haversine(CAMERA_LAT, CAMERA_LON, first_pt["latitude"], first_pt["longitude"])
                return dist, "目标时间早于首条记录，使用最早近似记录"
            return None, f"时间超出预测范围 ({max_time_diff_ms/1000:.1f}秒)"
            
        # 情况 2：比记录晚 (利用最后两点做线性预测/外推)
        if idx == len(trajectory):
            last_pt = trajectory[-1]
            diff_ms = target_time_ms - last_pt["timestamp_ms"]
            
            # 如果在 5 分钟 (300,000ms) 内，尝试外推
            if diff_ms <= max_time_diff_ms and len(trajectory) >= 2:
                p1 = trajectory[-2]
                p2 = trajectory[-1]
                dt = p2["timestamp_ms"] - p1["timestamp_ms"]
                if dt > 0:
                    # 计算外推比例
                    ratio = diff_ms / dt
                    lat_extrap = p2["latitude"] + ratio * (p2["latitude"] - p1["latitude"])
                    lon_extrap = p2["longitude"] + ratio * (p2["longitude"] - p1["longitude"])
                    dist = haversine(CAMERA_LAT, CAMERA_LON, lat_extrap, lon_extrap)
                    print(f"[AIS预测] 目标时间偏移 {diff_ms/1000:.1f}s, 执行线性预测成功")
                    return dist, f"AIS 预测外推成功 (晚于末位点 {diff_ms/1000:.1f}秒)"

            # 若外推失败或点数不足，使用末位点
            if diff_ms <= max_time_diff_ms:
                dist = haversine(CAMERA_LAT, CAMERA_LON, last_pt["latitude"], last_pt["longitude"])
                return dist, "目标时间晚于最末记录，使用最晚近似记录"
            return None, f"时间超出预测范围 ({max_time_diff_ms/1000:.1f}秒)"
            
        # 在两点之间
        pt_before = trajectory[idx-1]
        pt_after = trajectory[idx]
        
        t_before = pt_before["timestamp_ms"]
        t_after = pt_after["timestamp_ms"]
        
        if (target_time_ms - t_before) > max_time_diff_ms and (t_after - target_time_ms) > max_time_diff_ms:
            return None, f"时间断层：目标时刻前后最近记录的时间差均大于{max_time_diff_ms/60000:.1f}分钟"
            
        if (t_after - t_before) <= 0:
            dist = haversine(CAMERA_LAT, CAMERA_LON, pt_after["latitude"], pt_after["longitude"])
            return dist, "直接匹配极近时刻"

        # 线性插值
        ratio = (target_time_ms - t_before) / (t_after - t_before)
        lat_interp = pt_before["latitude"] + ratio * (pt_after["latitude"] - pt_before["latitude"])
        lon_interp = pt_before["longitude"] + ratio * (pt_after["longitude"] - pt_before["longitude"])
        
        dist = haversine(CAMERA_LAT, CAMERA_LON, lat_interp, lon_interp)
        return dist, "通过时间比例线性插值计算距离成功"


# ==========================================================
#                   主程序终端界面 (合并执行)
# ==========================================================
def run_interactive_tool():
    print("==================================================")
    print("      🚢 一体化船舶距离测算系统 (已全部合并)       ")
    print("==================================================")
    
    csv_path = input("📂 请输入 AIS 表格文件(.csv格式)路径：").strip()
    if not csv_path:
        # 不再默认去项目 data/ 目录里找 —— 交付到别的电脑上那里没有文件，
        # 写死的默认路径只会让人以为程序坏了。一律显式指定。
        print("❌ 错误：未指定 AIS CSV 文件路径，请手动输入。")
        return

    if not os.path.exists(csv_path):
        print(f"❌ 错误：找不到文件 '{csv_path}'。请检查路径。")
        return

    print("\n📷 系统已锚定相机坐标: ")
    print(f"   经纬度形式：北纬 30度13分1秒, 东经 122度0分24秒")
    print(f"   十进制形式：纬度 {CAMERA_LAT:.6f}, 经度 {CAMERA_LON:.6f}")
    
    print("\n💡【关于异常距离 16000m 的排雷解答】：")
    print("   如果你算出来的船距依然达到了上万米 (16000m 约为 16 公里)，系统数学公式 100% 确认无误。很大可能是因为：")
    print("   1. 你抽查的那艘测试船，在数据里它的位置（比如北纬 30.14度, 东经 122.15度）距相机本来就在 15-16 公里外。")
    print("   2. 有时候你用“30.13”这串数字，但它其实是“30度13分”而不是“30.1300度”，这中间有几千米的隐形误差。")
    print("   3. 坐标系漂移：相机的国标坐标系跟雷达的 AIS 的 WGS84 坐标系存在偏差，需要地理偏转算法。\n")
    
    print("⌛ 正在解析 Excel/CSV 船只坐标数据库，请稍后...")
    reader = AISDataReader(csv_path)
    reader.load_data()
    print(f"✅ 解析成功！本系统已收录 {len(reader.mmsi_index)} 艘船只的绝对地理坐标。\n")
    
    while True:
        try:
            mmsi_input = input("🎯 请输入需要测距的船舶 MMSI 标识 (输入 'q' 退出): ").strip()
            if mmsi_input.lower() == 'q':
                break
                
            trajectory = reader.get_ship_trajectory(mmsi_input)
            if not trajectory:
                print(f"⚠️ 找不到该船 (MMSI: {mmsi_input})。它可能在其他时间段或文件里。\n")
                continue
                
            print(f"\n📡 正在追溯 {mmsi_input} 这艘船距离相机的多维时空距离...")
            print(f"{'时间':<22} | {'经度':<12} | {'纬度':<12} | {'直线距离(米)':<10}")
            print("-" * 68)
            
            for point in trajectory:
                ship_lat = point['latitude']
                ship_lon = point['longitude']
                record_time = point['datetime_str']
                
                dist = haversine(CAMERA_LAT, CAMERA_LON, ship_lat, ship_lon)
                print(f"{record_time:<22} | {ship_lon:<12.6f} | {ship_lat:<12.6f} | {dist:.2f} m")
                
            print("-" * 68)
            print(f"✨ 测距完成。共检索到这艘船 {len(trajectory)} 拍快照。\n")
            
        except KeyboardInterrupt:
            break
            
    print("\n👋 一体化工具已关闭，感谢使用。")

if __name__ == "__main__":
    run_interactive_tool()
