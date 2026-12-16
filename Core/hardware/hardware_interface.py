# Core/hardware/hardware_interface.py
"""
硬件接口模块（**接口层已就绪，真实设备驱动按参考协议实现**）

目的：给"接真实硬件做实时测高"提供统一的调用入口。
本项目当前交付形态仍是"图片/视频离线解算"，因此：

* 三类硬件的**调用链是完整的**（连接 → 读数 → 断连 → 状态上报）；
* 每类硬件都提供 ``simulated`` 模拟实现，用于联调与自动化测试
  （**模拟数据是固定的占位值，不是实测值**，调用方据此提示用户）；
* ``serial`` / ``network`` 分支按**参考协议**实现：
  - 激光测距（串口）：``$DIST,1234.5*M``，一行一帧；网络：纯数字文本；
  - 云台（串口 / 网络）：设备端上报 ``pan,tilt,zoom`` 逗号分隔的文本
    （**Pelco-D 本身没有位置反馈命令**，角度必须由设备端主动上报）；
  - 相机：``usb`` 用 OpenCV 打开设备（普通 USB 相机**不提供焦距/内参**，
    仍需在"参数输入"里手填）；GigE 使用可选的 Basler pypylon。
接入真实设备时若厂家协议不同，只需改 ``get_data()`` 里的解析部分。
支持的硬件类型：激光测距仪（距离）、云台控制器（pan/tilt）、相机（图像源）。
距离取值优先级：AIS → 手动 → OCR → 硬件测距（由检测器侧统一调度）。
使用方法：``get_hardware_manager()`` → ``enable_hardware()`` → ``connect_hardware()``
→ ``get_laser_distance()`` / ``get_ptz_angles()`` / ``get_camera_params()``。
"""

import socket
import time
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import numpy as np

#: 网络接口的 socket 超时（秒）。
#:
#: 必须有超时：socket 默认是**阻塞**的，对端不发数据时 ``recv()``
#: 会永久挂起调用线程；而 ``HardwareManager.get_all_params()``
#: 是串行调激光 + 云台 + 相机的，一次挂起整条测量链路。
#: 0.2 s 足够读完一个设备上报的一行文本，又不至于让界面卡住。
SOCKET_TIMEOUT_SEC = 0.2

#: socket 连接超时（秒）：连不可达地址时不要等系统默认的两分钟
SOCKET_CONNECT_TIMEOUT_SEC = 2.0


class HardwareType(Enum):
    """硬件类型枚举"""
    LASER_RANGEFINDER = "laser_rangefinder"  # 激光测距仪
    PTZ_CONTROLLER = "ptz_controller"        # 云台控制器
    CAMERA = "camera"                        # 相机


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
        if self.status.connected:
            self.disconnect()
        self.status.error_message = ''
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
                host = kwargs.get('host', '192.168.1.100')
                port = kwargs.get('port', 9000)
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                # 连接也要超时：连不可达地址时系统默认要等两分钟
                self.socket.settimeout(SOCKET_CONNECT_TIMEOUT_SEC)
                self.socket.connect((host, port))
                # 读超时（见 SOCKET_TIMEOUT_SEC 的说明）
                self.socket.settimeout(SOCKET_TIMEOUT_SEC)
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
            self.disconnect()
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
            'distance': float,   # 距离（米）
            'quality': float,    # 信号质量（0-1）
            'timestamp': float,  # 时间戳
            'simulated': bool    # True 表示这是**模拟占位值**，不是实测
        }
        """
        if not self.status.connected:
            return {'distance': None, 'quality': 0.0, 'timestamp': 0.0,
                    'simulated': False}

        try:
            if self.interface_type == "simulated":
                # 模拟模式：返回**固定的占位距离**，只为打通链路做联调。
                # 它不是实测值，simulated 标志会一路传到调用方，
                # 免得被当成真实测距结果写进测量记录。
                return {
                    'distance': 1000.0,  # 固定占位值 1000 m
                    'quality': 1.0,
                    'timestamp': time.time(),
                    'simulated': True,
                }

            elif self.interface_type == "serial":
                # 读取串口数据（参考协议：$DIST,1234.5*M，一行一帧）
                if self.serial_port.in_waiting > 0:
                    line = self.serial_port.readline().decode('utf-8').strip()
                    # 解析数据（示例格式：$DIST,1234.5*M）
                    if line.startswith('$DIST,'):
                        parts = line.split(',')
                        if len(parts) >= 2:
                            distance = float(parts[1].partition('*')[0])
                            if not np.isfinite(distance) or distance <= 0:
                                raise ValueError('串口距离无效')
                            self.status.last_update = time.time()
                            return {'distance': distance, 'quality': 1.0,
                                    'timestamp': time.time(), 'simulated': False}
                return {'distance': None, 'quality': 0.0, 'timestamp': time.time(),
                        'simulated': False}

            elif self.interface_type == "network":
                # 读取网络数据（参考协议：纯数字文本）
                #
                # socket 必须有超时：没有超时的话，
                # 对端不发数据时 recv() 会**永久阻塞**调用线程 ——
                # 而 HardwareManager.get_all_params() 是串行调激光+云台+相机的，
                # 一次挂起整条测量链路。
                self.socket.settimeout(SOCKET_TIMEOUT_SEC)
                try:
                    data = self.socket.recv(1024).decode('utf-8')
                except (socket.timeout, TimeoutError):
                    return {'distance': None, 'quality': 0.0,
                            'timestamp': time.time(), 'simulated': False}
                if not data:
                    self.disconnect()
                    raise ConnectionError('测距仪已断开')
                distance = float(data.strip().splitlines()[-1])
                if not np.isfinite(distance) or distance <= 0:
                    raise ValueError('网络距离无效')
                self.status.last_update = time.time()
                return {'distance': distance, 'quality': 1.0,
                        'timestamp': time.time(), 'simulated': False}

        except Exception as e:
            self.status.error_message = str(e)

        return {'distance': None, 'quality': 0.0, 'timestamp': time.time(),
                'simulated': False}

    def get_distance(self) -> Optional[float]:
        """获取距离值（便捷方法）"""
        data = self.get_data()
        return data.get('distance')


class PTZControllerInterface(BaseHardwareInterface):
    """
    云台控制器接口

    支持的接口类型：
    - serial: 串口通信（读取设备上报的 ``pan,tilt,zoom`` 文本）
    - network: 网络接口（同上）
    - simulated: 模拟数据（固定占位值，非实测）

    注意：Pelco-D 协议**没有位置反馈命令**，角度拿不到"读"回来的办法，
    必须由设备端主动上报。因此这里不做 Pelco-D 帧解析，
    只按"上报文本"协议读取；厂家协议不同时改 ``_parse_report()`` 即可。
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
        if self.status.connected:
            self.disconnect()
        self.status.error_message = ''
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
                host = kwargs.get('host', '192.168.1.101')
                port = kwargs.get('port', 9001)
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                # 连接也要超时：连不可达地址时系统默认要等两分钟
                self.socket.settimeout(SOCKET_CONNECT_TIMEOUT_SEC)
                self.socket.connect((host, port))
                # 读超时（见 SOCKET_TIMEOUT_SEC 的说明）
                self.socket.settimeout(SOCKET_TIMEOUT_SEC)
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
            self.disconnect()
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
            'pan': float,     # 水平角度（度）
            'tilt': float,    # 俯仰角度（度）
            'zoom': float,    # 变倍
            'timestamp': float,
            'simulated': bool # True 表示模拟占位值
        }

        真实设备的取数方式：读取设备端**主动上报**的文本，
        格式为 ``pan,tilt,zoom``（逗号分隔，角度单位为度）。
        读不到或格式不对时返回 None 并写明原因 —— 不返回 0 之类的假值。
        """
        if not self.status.connected:
            return {'pan': None, 'tilt': None, 'zoom': None, 'timestamp': 0.0,
                    'simulated': False}

        try:
            if self.interface_type == "simulated":
                return {
                    'pan': 0.0,
                    'tilt': 0.0,
                    'zoom': 1.0,
                    'timestamp': time.time(),
                    'simulated': True,
                }

            elif self.interface_type == "serial":
                text = ''
                if self.serial_port.in_waiting > 0:
                    text = self.serial_port.readline().decode('utf-8',
                                                             errors='ignore').strip()
                return self._parse_report(text)

            elif self.interface_type == "network":
                # 同上：必须有超时，否则对端不发数据就永久阻塞
                self.socket.settimeout(SOCKET_TIMEOUT_SEC)
                try:
                    text = self.socket.recv(1024).decode('utf-8',
                                                        errors='ignore').strip()
                except (socket.timeout, TimeoutError):
                    text = ''
                return self._parse_report(text.splitlines()[-1] if text else '')

        except Exception as e:
            self.status.error_message = str(e)

        return {'pan': None, 'tilt': None, 'zoom': None, 'timestamp': time.time(),
                'simulated': False}

    def _parse_report(self, text: str) -> Dict[str, Any]:
        """解析设备上报的 ``pan,tilt,zoom`` 文本；解析不了就如实返回 None"""
        empty = {'pan': None, 'tilt': None, 'zoom': None,
                 'timestamp': time.time(), 'simulated': False}
        if not text:
            self.status.error_message = (
                "未收到云台角度上报（设备需主动上报 pan,tilt,zoom）")
            return empty
        parts = [p.strip() for p in text.replace(';', ',').split(',')]
        if len(parts) < 2:
            self.status.error_message = (
                f"云台上报格式无法识别: {text!r}（应为 pan,tilt,zoom）")
            return empty
        try:
            pan = float(parts[0])
            tilt = float(parts[1])
            zoom = float(parts[2]) if len(parts) > 2 and parts[2] else None
            if not (np.isfinite(pan) and np.isfinite(tilt)) or (
                    zoom is not None and (not np.isfinite(zoom) or zoom <= 0)):
                raise ValueError('云台数据无效')
        except ValueError:
            self.status.error_message = (
                f"云台上报包含非数值: {text!r}（应为 pan,tilt,zoom）")
            return empty
        self.status.last_update = time.time()
        self.status.error_message = ''
        return {'pan': pan, 'tilt': tilt, 'zoom': zoom,
                'timestamp': time.time(), 'simulated': False}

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

    现状：
    - ``simulated``：返回固定的占位内参，仅用于联调；
    - ``usb``：用 OpenCV **真实打开**设备，但普通 USB 相机**不提供焦距/内参**，
      所以 ``get_data()`` 拿不到内参，需要在"参数输入"里手填；
    - GigE 支持 pypylon 可识别的 Basler 相机，按设备 IP 连接。
    """

    def __init__(self, interface_type: str = "simulated"):
        super().__init__(HardwareType.CAMERA)
        self.interface_type = interface_type
        self.capture = None

    def connect(self, **kwargs) -> bool:
        """
        连接相机

        ``interface_type`` 可在构造或调用时给出，调用时优先。
        """
        if self.status.connected:
            self.disconnect()
        self.status.error_message = ''
        self.interface_type = kwargs.pop('interface_type', self.interface_type)
        try:
            if self.interface_type == "simulated":
                self.status.connected = True
                self.status.device_name = "Simulated Camera"
                self.status.last_update = time.time()
                self.status.error_message = ''
                print("[硬件接口] 相机: 模拟模式已连接")
                return True

            elif self.interface_type == "gige":
                from ipaddress import IPv4Address
                camera_ip = str(IPv4Address(kwargs.get('camera_ip', '192.168.1.100')))
                try:
                    from pypylon import pylon
                except ImportError as exc:
                    raise RuntimeError("请安装 pypylon 和 Basler 相机驱动") from exc
                factory = pylon.TlFactory.GetInstance()
                info = pylon.DeviceInfo()
                info.SetDeviceClass('BaslerGigE')
                info.SetIpAddress(camera_ip)
                camera = pylon.InstantCamera(factory.CreateFirstDevice(info))
                camera.Open()
                self.capture = camera
                self.status.connected = True
                self.status.device_name = f"Basler GigE ({camera_ip})"
                self.status.last_update = time.time()
                return True

            elif self.interface_type == "usb":
                import cv2
                camera_id = kwargs.get('camera_id', 0)
                cap = cv2.VideoCapture(camera_id)
                if not cap.isOpened():
                    cap.release()
                    self.status.connected = False
                    self.status.device_name = ""
                    self.status.error_message = (
                        f"USB 相机({camera_id}) 打开失败："
                        "设备不存在、被占用或权限不足")
                    print(f"[硬件接口] 相机: {self.status.error_message}")
                    return False
                self.capture = cap
                self.status.connected = True
                self.status.device_name = f"USB Camera ({camera_id})"
                self.status.last_update = time.time()
                self.status.error_message = ''
                print(f"[硬件接口] 相机: 已打开 USB 相机 {camera_id}")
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
        if self.capture is not None:
            try:
                if self.interface_type == 'gige':
                    self.capture.Close()
                else:
                    self.capture.release()
            except Exception:
                pass
            self.capture = None
        self.status.connected = False
        print("[硬件接口] 相机: 已断开连接")
        return True

    def capture_frame(self) -> np.ndarray:
        """采集一张 BGR 原图，独立于 SDK 缓冲区。"""
        if not self.status.connected or self.capture is None:
            raise RuntimeError("请连接 USB 或 Basler GigE 实体相机")
        try:
            if self.interface_type == 'gige':
                from pypylon import pylon
                with self.capture.GrabOne(2500) as result:
                    if not result.GrabSucceeded():
                        raise RuntimeError(result.GetErrorDescription())
                    converter = pylon.ImageFormatConverter()
                    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
                    frame = converter.Convert(result).GetArray().copy()
            else:
                ok, frame = self.capture.read()
                if not ok or frame is None or not frame.size:
                    raise RuntimeError("USB 相机未返回有效图像")
            self.status.last_update = time.time()
            self.status.error_message = ''
            return frame
        except Exception as exc:
            self.status.error_message = str(exc)
            raise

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

        只有 ``simulated`` 能给出内参；真实 USB 相机不提供这些信息，
        返回 None 并在 ``status.error_message`` 里说明原因。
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

            if self.interface_type == "usb":
                self.status.error_message = (
                    "USB 相机不提供焦距/内参，请在「参数输入」中手动填写")
                return {
                    'focal_length': None,
                    'fov_horizontal': None,
                    'K': None,
                    'dist_coeffs': None,
                    'timestamp': time.time()
                }

        except Exception as e:
            self.status.error_message = str(e)

        return {
            'focal_length': None,
            'fov_horizontal': None,
            'K': None,
            'dist_coeffs': None,
            'timestamp': time.time()
        }


class HardwareManager:
    """
    硬件管理器

    统一管理所有硬件接口，提供统一的参数获取接口。

    距离的优先级（AIS → 手动 → OCR → 硬件）在**检测器侧**统一调度
    （``Core/measurement/detector.py`` 的 ``laser_distance_source``），
    本管理器只负责"硬件读数"这一件事，不再维护一份手动参数。
    """

    def __init__(self):
        # 各硬件接口实例
        self.laser_interface = LaserRangeFinderInterface(interface_type="simulated")
        self.ptz_interface = PTZControllerInterface(interface_type="simulated")
        self.camera_interface = CameraInterface(interface_type="simulated")

        # 硬件使能开关
        self.use_hardware_laser = False
        self.use_hardware_ptz = False
        self.use_hardware_camera = False

    def enable_hardware(self, hardware_type: HardwareType, enable: bool = True):
        """启用/禁用指定硬件"""
        if not enable:
            self.disconnect_hardware(hardware_type)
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

    def laser_source_label(self) -> str:
        """当前激光距离来源的文字说明（区分实测与模拟）"""
        iface = self.laser_interface
        if iface.interface_type == 'simulated':
            return '模拟激光测距仪（固定占位值，非实测）'
        if iface.interface_type == 'serial':
            port = getattr(iface.serial_port, 'port', '') if iface.serial_port else ''
            return f'串口激光测距仪({port})'
        if iface.interface_type == 'network':
            return f'网络激光测距仪({iface.status.device_name})'
        return '未知来源'

    def get_laser_distance(self) -> Optional[float]:
        """
        获取激光测距距离（仅在硬件已启用且已连接时返回，否则 None）
        """
        if self.use_hardware_laser and self.laser_interface.is_connected():
            return self.laser_interface.get_distance()

        return None

    def get_ptz_angles(self) -> Tuple[Optional[float], Optional[float]]:
        """
        获取云台角度（pan, tilt）

        硬件没启用、没连上、或设备没上报角度时返回 (None, None)。
        """
        if self.use_hardware_ptz and self.ptz_interface.is_connected():
            return self.ptz_interface.get_pan_tilt()

        return None, None

    def get_camera_params(self) -> Dict[str, Any]:
        """
        获取相机参数（焦距 / 视场角 / 内参 / 畸变）

        硬件没启用或没连上时返回空字典。
        只有"模拟相机"能给出内参；真实 USB 相机拿不到内参（返回空）。
        """
        result = {}

        if self.use_hardware_camera and self.camera_interface.is_connected():
            hw_data = self.camera_interface.get_data()

            if hw_data.get('focal_length'):
                result['f_mm'] = hw_data['focal_length']
            if hw_data.get('fov_horizontal'):
                result['fov_w_deg'] = hw_data['fov_horizontal']
            if hw_data.get('K') is not None:
                result['K'] = hw_data['K']
            if hw_data.get('dist_coeffs') is not None:
                result['dist_coeffs'] = hw_data['dist_coeffs']

        return result

    def read_measurement_params(self, include_distance: bool = False) -> Dict[str, Any]:
        """仅读取已连接的真实设备，联调占位值不得混入正式测量。"""
        params = {}
        ptz = self.ptz_interface
        if self.use_hardware_ptz and ptz.is_connected() and ptz.interface_type != 'simulated':
            report = ptz.get_data()
            for key, name in [('pan', 'pan_deg'), ('tilt', 'tilt_deg'), ('zoom', 'zoom_ratio')]:
                if report.get(key) is not None:
                    params[name] = report[key]
        if include_distance and self.laser_interface.interface_type != 'simulated':
            distance = self.get_laser_distance()
            if distance:
                params['laser_distance'] = distance
                params['laser_distance_source'] = self.laser_interface.interface_type
        return params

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
    print("\n3. 测试参数获取（模拟模式）")
    params = manager.get_all_params()
    print(f"   获取参数: {params}")
    print(f"   距离来源: {manager.laser_source_label()}")

    # 断开硬件
    print("\n4. 断开硬件")
    manager.disconnect_all()

    print("\n测试完成!")
