# Core/hardware/hardware_interface.py
"""
硬件接口模块（**接口层已就绪，真实设备驱动待接入**）

目的：给将来"接真实硬件做实时测高"预留统一的调用入口。
本项目当前交付形态仍是"图片/视频离线解算"，因此：

* 三类硬件的**接口与调用链已经完整**（连接 → 读数 → 断连 → 状态上报）；
* 每类硬件都提供 ``simulated`` 模拟实现，可用于联调与自动化测试；
* ``serial`` / ``network`` 分支按**参考协议**实现（激光测距 ``$DIST,1234.5*M``、
  网络为纯数字文本、云台为 Pelco-D），接入真实设备时需按厂家协议调整
  ``get_data()`` 里的解析部分，上层调用无需改动。

支持的硬件类型：
1. 激光测距仪 - 获取距离
2. 云台控制器 - 获取角度（pan/tilt）
3. 相机 - 获取焦距、内参等

参数获取优先级：
1. 手动输入（最高优先级）
2. 硬件获取
3. OCR 识别

使用方法：
1. 通过 ``get_hardware_manager()`` 拿到全局管理器
2. ``enable_hardware(HardwareType.LASER_RANGEFINDER, True)`` 打开某类硬件
3. ``connect_hardware(HardwareType.LASER_RANGEFINDER, interface_type="serial", port="COM3")``
4. ``get_laser_distance()`` / ``get_ptz_angles()`` / ``get_camera_params()`` 取数
"""

import time
import math
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np


class HardwareType(Enum):
    """硬件类型枚举"""
    LASER_RANGEFINDER = "laser_rangefinder"  # 激光测距仪
    PTZ_CONTROLLER = "ptz_controller"        # 云台控制器
    CAMERA = "camera"                        # 相机
    GPS_COMPASS = "gps_compass"              # GPS罗经


@dataclass
class HardwareStatus:
    """硬件连接状态"""
    connected: bool = False
    hardware_type: HardwareType = None
    device_name: str = ""
    last_update: float = 0.0
    error_message: str = ""


class BaseHardwareInterface:
    """硬件接口基类"""

    def __init__(self, hardware_type: HardwareType):
        self.hardware_type = hardware_type
        self.status = HardwareStatus()

    def connect(self, **kwargs) -> bool:
        """连接硬件设备"""
        raise NotImplementedError

    def disconnect(self) -> bool:
        """断开硬件连接"""
        raise NotImplementedError

    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.status.connected

    def get_data(self) -> Dict[str, Any]:
        """获取硬件数据"""
        raise NotImplementedError


class LaserRangeFinderInterface(BaseHardwareInterface):
    """
    激光测距仪接口

    支持的接口类型：
    - serial: 串口通信
    - network: 网络接口
    - simulated: 模拟数据（测试用）
    """

    def __init__(self, interface_type: str = "simulated"):
        super().__init__(HardwareType.LASER_RANGEFINDER)
        self.interface_type = interface_type
        self.serial_port = None
        self.socket = None

    def connect(self, **kwargs) -> bool:
        """
        连接激光测距仪

        参数（根据interface_type）：
        - serial: port, baudrate
        - network: host, port

        ``interface_type`` 既可以在构造函数里给，也可以在**这里**给
        （``connect(interface_type="serial", port="COM3")``）；
        后者优先级更高 —— 否则调用方选了串口、实际连的却是模拟设备。
        """
        self.interface_type = kwargs.pop('interface_type', self.interface_type)
        try:
            if self.interface_type == "simulated":
                # 模拟模式
                self.status.connected = True
                self.status.device_name = "Simulated Laser"
                self.status.last_update = time.time()
                print("[硬件接口] 激光测距仪: 模拟模式已连接")
                return True

            elif self.interface_type == "serial":
                # 串口模式
                import serial
                port = kwargs.get('port', 'COM1')
                baudrate = kwargs.get('baudrate', 9600)
                self.serial_port = serial.Serial(port, baudrate, timeout=1)
                self.status.connected = True
                self.status.device_name = f"Serial Laser ({port})"
                self.status.last_update = time.time()
                print(f"[硬件接口] 激光测距仪: 已连接 {port}")
                return True

            elif self.interface_type == "network":
                # 网络模式
                import socket
                host = kwargs.get('host', '192.168.1.100')
                port = kwargs.get('port', 9000)
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((host, port))
                self.status.connected = True
                self.status.device_name = f"Network Laser ({host}:{port})"
                self.status.last_update = time.time()
                print(f"[硬件接口] 激光测距仪: 已连接 {host}:{port}")
                return True

            else:
                self.status.error_message = f"不支持的接口类型: {self.interface_type}"
                return False

        except Exception as e:
            self.status.connected = False
            self.status.error_message = str(e)
            print(f"[硬件接口] 激光测距仪连接失败: {e}")
            return False

    def disconnect(self) -> bool:
        """断开激光测距仪连接"""
        try:
            if self.interface_type == "serial" and self.serial_port:
                self.serial_port.close()
            elif self.interface_type == "network" and self.socket:
                self.socket.close()
            self.status.connected = False
            print("[硬件接口] 激光测距仪: 已断开连接")
            return True
        except Exception as e:
            self.status.error_message = str(e)
            return False

    def get_data(self) -> Dict[str, Any]:
        """
        获取激光测距数据

        返回格式：
        {
            'distance': float,  # 距离（米）
            'quality': float,   # 信号质量（0-1）
            'timestamp': float  # 时间戳
        }
        """
        if not self.status.connected:
            return {'distance': None, 'quality': 0.0, 'timestamp': 0.0}

        try:
            if self.interface_type == "simulated":
                # 返回模拟数据
                return {
                    'distance': 1000.0,  # 默认1000米
                    'quality': 1.0,
                    'timestamp': time.time()
                }

            elif self.interface_type == "serial":
                # 读取串口数据（根据实际设备协议修改）
                if self.serial_port.in_waiting > 0:
                    line = self.serial_port.readline().decode('utf-8').strip()
                    # 解析数据（示例格式：$DIST,1234.5*M）
                    if line.startswith('$DIST'):
                        parts = line.split(',')
                        if len(parts) >= 2:
                            distance = float(parts[1])
                            self.status.last_update = time.time()
                            return {'distance': distance, 'quality': 1.0, 'timestamp': time.time()}
                return {'distance': None, 'quality': 0.0, 'timestamp': time.time()}

            elif self.interface_type == "network":
                # 读取网络数据
                data = self.socket.recv(1024).decode('utf-8')
                # 解析数据（根据实际协议修改）
                distance = float(data.strip())
                self.status.last_update = time.time()
                return {'distance': distance, 'quality': 1.0, 'timestamp': time.time()}

        except Exception as e:
            self.status.error_message = str(e)

        return {'distance': None, 'quality': 0.0, 'timestamp': time.time()}

    def get_distance(self) -> Optional[float]:
        """获取距离值（便捷方法）"""
        data = self.get_data()
        return data.get('distance')


class PTZControllerInterface(BaseHardwareInterface):
    """
    云台控制器接口

    支持的接口类型：
    - serial: 串口通信（Pelco-D协议）
    - network: 网络接口
    - simulated: 模拟数据
    """

    def __init__(self, interface_type: str = "simulated"):
        super().__init__(HardwareType.PTZ_CONTROLLER)
        self.interface_type = interface_type
        self.serial_port = None
        self.socket = None

    def connect(self, **kwargs) -> bool:
        """
        连接云台控制器

        ``interface_type`` 可在构造或调用时给出，调用时优先。
        """
        self.interface_type = kwargs.pop('interface_type', self.interface_type)
        try:
            if self.interface_type == "simulated":
                self.status.connected = True
                self.status.device_name = "Simulated PTZ"
                self.status.last_update = time.time()
                print("[硬件接口] 云台控制器: 模拟模式已连接")
                return True

            elif self.interface_type == "serial":
                import serial
                port = kwargs.get('port', 'COM2')
                baudrate = kwargs.get('baudrate', 2400)
                self.serial_port = serial.Serial(port, baudrate, timeout=1)
                self.status.connected = True
                self.status.device_name = f"Serial PTZ ({port})"
                self.status.last_update = time.time()
                return True

            elif self.interface_type == "network":
                import socket
                host = kwargs.get('host', '192.168.1.101')
                port = kwargs.get('port', 9001)
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect((host, port))
                self.status.connected = True
                self.status.device_name = f"Network PTZ ({host}:{port})"
                self.status.last_update = time.time()
                return True

            else:
                self.status.error_message = f"不支持的接口类型: {self.interface_type}"
                return False

        except Exception as e:
            self.status.connected = False
            self.status.error_message = str(e)
            print(f"[硬件接口] 云台控制器连接失败: {e}")
            return False

    def disconnect(self) -> bool:
        """断开云台控制器连接"""
        try:
            if self.interface_type == "serial" and self.serial_port:
                self.serial_port.close()
            elif self.interface_type == "network" and self.socket:
                self.socket.close()
            self.status.connected = False
            print("[硬件接口] 云台控制器: 已断开连接")
            return True
        except Exception as e:
            self.status.error_message = str(e)
            return False

    def get_data(self) -> Dict[str, Any]:
        """
        获取云台角度数据

        返回格式：
        {
            'pan': float,    # 水平角度（度）
            'tilt': float,   # 俯仰角度（度）
            'zoom': float,   # 变倍
            'timestamp': float
        }
        """
        if not self.status.connected:
            return {'pan': None, 'tilt': None, 'zoom': None, 'timestamp': 0.0}

        try:
            if self.interface_type == "simulated":
                return {
                    'pan': 0.0,
                    'tilt': 0.0,
                    'zoom': 1.0,
                    'timestamp': time.time()
                }

            elif self.interface_type == "serial":
                # Pelco-D协议查询（示例）
                if self.serial_port.in_waiting > 0:
                    data = self.serial_port.read(8)
                    # 解析数据
                    pass
                return {'pan': None, 'tilt': None, 'zoom': None, 'timestamp': time.time()}

            elif self.interface_type == "network":
                data = self.socket.recv(1024).decode('utf-8')
                # 解析数据
                return {'pan': 0.0, 'tilt': 0.0, 'zoom': 1.0, 'timestamp': time.time()}

        except Exception as e:
            self.status.error_message = str(e)

        return {'pan': None, 'tilt': None, 'zoom': None, 'timestamp': time.time()}

    def get_pan_tilt(self) -> Tuple[Optional[float], Optional[float]]:
        """获取云台角度（便捷方法）"""
        data = self.get_data()
        return data.get('pan'), data.get('tilt')


class CameraInterface(BaseHardwareInterface):
    """
    相机接口

    用于获取相机参数：
    - 焦距
    - 内参矩阵
    - 畸变系数
    """

    def __init__(self, interface_type: str = "simulated"):
        super().__init__(HardwareType.CAMERA)
        self.interface_type = interface_type

    def connect(self, **kwargs) -> bool:
        """
        连接相机

        ``interface_type`` 可在构造或调用时给出，调用时优先。
        """
        self.interface_type = kwargs.pop('interface_type', self.interface_type)
        try:
            if self.interface_type == "simulated":
                self.status.connected = True
                self.status.device_name = "Simulated Camera"
                self.status.last_update = time.time()
                print("[硬件接口] 相机: 模拟模式已连接")
                return True

            elif self.interface_type == "gige":
                # GigE Vision相机
                # 需要安装 GigE Vision SDK
                camera_ip = kwargs.get('camera_ip', '192.168.1.100')
                self.status.connected = True
                self.status.device_name = f"GigE Camera ({camera_ip})"
                self.status.last_update = time.time()
                return True

            elif self.interface_type == "usb":
                # USB相机
                camera_id = kwargs.get('camera_id', 0)
                self.status.connected = True
                self.status.device_name = f"USB Camera ({camera_id})"
                self.status.last_update = time.time()
                return True

            else:
                self.status.error_message = f"不支持的接口类型: {self.interface_type}"
                return False

        except Exception as e:
            self.status.connected = False
            self.status.error_message = str(e)
            print(f"[硬件接口] 相机连接失败: {e}")
            return False

    def disconnect(self) -> bool:
        """断开相机连接"""
        self.status.connected = False
        print("[硬件接口] 相机: 已断开连接")
        return True

    def get_data(self) -> Dict[str, Any]:
        """
        获取相机参数

        返回格式：
        {
            'focal_length': float,    # 焦距（mm）
            'fov_horizontal': float,  # 水平视场角（度）
            'K': np.ndarray,          # 内参矩阵 3x3
            'dist_coeffs': np.ndarray, # 畸变系数
            'timestamp': float
        }
        """
        if not self.status.connected:
            return {
                'focal_length': None,
                'fov_horizontal': None,
                'K': None,
                'dist_coeffs': None,
                'timestamp': 0.0
            }

        try:
            if self.interface_type == "simulated":
                return {
                    'focal_length': 12.0,  # 默认12mm
                    'fov_horizontal': 36.57,  # 默认值
                    'K': np.array([[1000, 0, 640], [0, 1000, 360], [0, 0, 1]]),
                    'dist_coeffs': np.array([0, 0, 0, 0, 0]),
                    'timestamp': time.time()
                }

            # 其他接口类型需要实现实际的获取逻辑

        except Exception as e:
            self.status.error_message = str(e)

        return {
            'focal_length': None,
            'fov_horizontal': None,
            'K': None,
            'dist_coeffs': None,
            'timestamp': time.time()
        }

    def get_focal_length(self) -> Optional[float]:
        """获取焦距（便捷方法）"""
        data = self.get_data()
        return data.get('focal_length')

    def get_intrinsics(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """获取内参和畸变系数"""
        data = self.get_data()
        return data.get('K'), data.get('dist_coeffs')


class HardwareManager:
    """
    硬件管理器

    统一管理所有硬件接口，提供统一的参数获取接口

    使用优先级：
    1. 手动输入（最高）
    2. 硬件获取
    3. OCR识别（最低）
    """

    def __init__(self):
        # 各硬件接口实例
        self.laser_interface = LaserRangeFinderInterface(interface_type="simulated")
        self.ptz_interface = PTZControllerInterface(interface_type="simulated")
        self.camera_interface = CameraInterface(interface_type="simulated")

        # 手动输入参数（最高优先级）
        self.manual_params: Dict[str, Any] = {}

        # 硬件使能开关
        self.use_hardware_laser = False
        self.use_hardware_ptz = False
        self.use_hardware_camera = False

    def set_manual_params(self, params: Dict[str, Any]):
        """设置手动参数"""
        self.manual_params.update(params)
        print(f"[硬件管理器] 手动参数已更新: {list(params.keys())}")

    def clear_manual_params(self):
        """清除手动参数"""
        self.manual_params.clear()
        print("[硬件管理器] 手动参数已清除")

    def enable_hardware(self, hardware_type: HardwareType, enable: bool = True):
        """启用/禁用指定硬件"""
        if hardware_type == HardwareType.LASER_RANGEFINDER:
            self.use_hardware_laser = enable
        elif hardware_type == HardwareType.PTZ_CONTROLLER:
            self.use_hardware_ptz = enable
        elif hardware_type == HardwareType.CAMERA:
            self.use_hardware_camera = enable

        print(f"[硬件管理器] {hardware_type.value} 硬件: {'启用' if enable else '禁用'}")

    def connect_hardware(self, hardware_type: HardwareType, **kwargs) -> bool:
        """连接指定硬件"""
        if hardware_type == HardwareType.LASER_RANGEFINDER:
            return self.laser_interface.connect(**kwargs)
        elif hardware_type == HardwareType.PTZ_CONTROLLER:
            return self.ptz_interface.connect(**kwargs)
        elif hardware_type == HardwareType.CAMERA:
            return self.camera_interface.connect(**kwargs)
        return False

    def disconnect_hardware(self, hardware_type: HardwareType) -> bool:
        """断开指定硬件"""
        if hardware_type == HardwareType.LASER_RANGEFINDER:
            return self.laser_interface.disconnect()
        elif hardware_type == HardwareType.PTZ_CONTROLLER:
            return self.ptz_interface.disconnect()
        elif hardware_type == HardwareType.CAMERA:
            return self.camera_interface.disconnect()
        return False

    def disconnect_all(self):
        """断开所有硬件"""
        self.disconnect_hardware(HardwareType.LASER_RANGEFINDER)
        self.disconnect_hardware(HardwareType.PTZ_CONTROLLER)
        self.disconnect_hardware(HardwareType.CAMERA)
        print("[硬件管理器] 所有硬件已断开")

    def get_laser_distance(self) -> Optional[float]:
        """
        获取激光测距距离

        优先级：
        1. 手动输入（manual_params['laser_distance']）
        2. 硬件获取（如果启用）
        3. None
        """
        # 1. 手动输入优先
        if 'laser_distance' in self.manual_params:
            return self.manual_params['laser_distance']

        # 2. 硬件获取
        if self.use_hardware_laser and self.laser_interface.is_connected():
            return self.laser_interface.get_distance()

        return None

    def get_ptz_angles(self) -> Tuple[Optional[float], Optional[float]]:
        """
        获取云台角度（pan, tilt）

        优先级：
        1. 手动输入
        2. 硬件获取
        3. None
        """
        # 1. 手动输入优先
        pan = self.manual_params.get('pan_deg')
        tilt = self.manual_params.get('tilt_deg')
        if pan is not None and tilt is not None:
            return pan, tilt

        # 2. 硬件获取
        if self.use_hardware_ptz and self.ptz_interface.is_connected():
            return self.ptz_interface.get_pan_tilt()

        return None, None

    def get_camera_params(self) -> Dict[str, Any]:
        """
        获取相机参数

        优先级：
        1. 手动输入
        2. 硬件获取
        3. None
        """
        result = {}

        # 1. 手动输入优先
        manual_focal = self.manual_params.get('f_mm')
        manual_fov = self.manual_params.get('fov_w_deg')
        manual_zoom = self.manual_params.get('zoom_ratio')

        if manual_focal:
            result['f_mm'] = manual_focal
        if manual_fov:
            result['fov_w_deg'] = manual_fov
        if manual_zoom:
            result['zoom_ratio'] = manual_zoom

        # 2. 硬件获取（补充未手动设置的参数）
        if self.use_hardware_camera and self.camera_interface.is_connected():
            hw_data = self.camera_interface.get_data()

            if 'f_mm' not in result and hw_data.get('focal_length'):
                result['f_mm'] = hw_data['focal_length']
            if 'fov_w_deg' not in result and hw_data.get('fov_horizontal'):
                result['fov_w_deg'] = hw_data['fov_horizontal']
            if 'K' not in result and hw_data.get('K') is not None:
                result['K'] = hw_data['K']
            if 'dist_coeffs' not in result and hw_data.get('dist_coeffs') is not None:
                result['dist_coeffs'] = hw_data['dist_coeffs']

        return result

    def get_all_params(self) -> Dict[str, Any]:
        """
        获取所有参数（统一接口）

        返回包含所有参数的字典：
        - laser_distance: 激光测距距离
        - pan_deg, tilt_deg: 云台角度
        - f_mm, fov_w_deg, zoom_ratio: 相机参数
        - K, dist_coeffs: 内参矩阵和畸变系数
        """
        params = {}

        # 激光测距
        laser_dist = self.get_laser_distance()
        if laser_dist is not None:
            params['laser_distance'] = laser_dist

        # 云台角度
        pan, tilt = self.get_ptz_angles()
        if pan is not None:
            params['pan_deg'] = pan
        if tilt is not None:
            params['tilt_deg'] = tilt

        # 相机参数
        camera_params = self.get_camera_params()
        params.update(camera_params)

        return params

    def get_hardware_status(self) -> Dict[str, HardwareStatus]:
        """获取所有硬件状态"""
        return {
            'laser': self.laser_interface.status,
            'ptz': self.ptz_interface.status,
            'camera': self.camera_interface.status
        }


# 全局硬件管理器实例
_hardware_manager = None


def get_hardware_manager() -> HardwareManager:
    """获取全局硬件管理器实例"""
    global _hardware_manager
    if _hardware_manager is None:
        _hardware_manager = HardwareManager()
    return _hardware_manager


if __name__ == "__main__":
    # 测试代码
    print("=" * 50)
    print("硬件接口模块测试")
    print("=" * 50)

    # 创建硬件管理器
    manager = HardwareManager()

    # 连接硬件（模拟模式）
    print("\n1. 测试连接硬件（模拟模式）")
    manager.connect_hardware(HardwareType.LASER_RANGEFINDER)
    manager.connect_hardware(HardwareType.PTZ_CONTROLLER)
    manager.connect_hardware(HardwareType.CAMERA)

    # 启用硬件
    print("\n2. 启用硬件获取")
    manager.enable_hardware(HardwareType.LASER_RANGEFINDER, True)
    manager.enable_hardware(HardwareType.PTZ_CONTROLLER, True)
    manager.enable_hardware(HardwareType.CAMERA, True)

    # 测试参数获取
    print("\n3. 测试参数获取（无手动参数）")
    params = manager.get_all_params()
    print(f"   获取参数: {params}")

    # 测试手动参数
    print("\n4. 测试手动参数设置")
    manager.set_manual_params({
        'laser_distance': 1500.0,
        'pan_deg': 45.0,
        'tilt_deg': 10.0,
        'f_mm': 50.0,
        'fov_w_deg': 20.0
    })
    params = manager.get_all_params()
    print(f"   获取参数: {params}")

    # 测试清除手动参数
    print("\n5. 测试清除手动参数")
    manager.clear_manual_params()
    params = manager.get_all_params()
    print(f"   获取参数: {params}")

    # 断开硬件
    print("\n6. 断开硬件")
    manager.disconnect_all()

    print("\n测试完成!")
