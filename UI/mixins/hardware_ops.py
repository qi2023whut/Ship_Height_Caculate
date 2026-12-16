# UI/mixins/hardware_ops.py
"""
硬件对接（mixin）

激光测距仪 / 云台控制器 / 相机的连接与接口切换。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403


class HardwareOpsMixin:
    """硬件对接：激光测距仪 / 云台 / 相机"""

    def _on_hardware_enable_changed(self, state):
        """硬件使能开关变化"""
        self.use_hardware = (state == 2)  # 2 = Qt.Checked

        # 启用/禁用各硬件复选框
        self.hardware_laser_checkbox.setEnabled(self.use_hardware)
        self.hardware_ptz_checkbox.setEnabled(self.use_hardware)
        self.hardware_camera_checkbox.setEnabled(self.use_hardware)

        # 显示/隐藏配置参数区域
        if self.use_hardware:
            self.hardware_config_widget.show()
            self.hardware_connect_btn.setEnabled(True)
        else:
            self.hardware_config_widget.hide()
            self.hardware_connect_btn.setEnabled(False)
            # 禁用硬件时断开连接
            self._disconnect_hardware()

    def _on_hardware_checkbox_changed(self):
        """硬件复选框变化 - 选择要使用的硬件"""
        if not self.use_hardware:
            return

        # 只更新硬件管理器的使能状态，不自动连接
        # 用户需要点击"连接硬件"按钮才真正连接
        self.hardware_manager.enable_hardware(HardwareType.LASER_RANGEFINDER, self.hardware_laser_checkbox.isChecked() and self.use_hardware)
        self.hardware_manager.enable_hardware(HardwareType.PTZ_CONTROLLER, self.hardware_ptz_checkbox.isChecked() and self.use_hardware)
        self.hardware_manager.enable_hardware(HardwareType.CAMERA, self.hardware_camera_checkbox.isChecked() and self.use_hardware)

        self._sync_hardware_controls()

    def _sync_hardware_controls(self):
        manager = self.hardware_manager
        laser = manager.laser_interface
        enabled = (self.use_hardware and manager.use_hardware_laser
                   and laser.is_connected() and laser.interface_type != 'simulated')
        self._apply_laser_distance_source(enabled, '网络' if laser.interface_type == 'network' else '串口')
        camera = manager.camera_interface
        self.hardware_capture_btn.setEnabled(
            self.use_hardware and manager.use_hardware_camera
            and camera.is_connected() and camera.interface_type in ('usb', 'gige'))

    def _capture_camera_image(self):
        """把采集原图交给拖放入口，沿用 OCR、手动修正和测量流程。"""
        from Core.utils.image_io import imwrite_unicode
        from Core.utils.app_paths import get_data_dir
        if self.video_thread and self.video_thread.isRunning():
            self.status_label.setText("请先停止视频再采集相机图片")
            return
        try:
            frame = self.hardware_manager.camera_interface.capture_frame()
            now = datetime.now()
            params = self.hardware_manager.read_measurement_params(include_distance=True)
            params['timestamp'] = now.strftime('%Y-%m-%d %H:%M:%S')
            folder = os.path.join(get_data_dir(), 'captures')
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, now.strftime('camera_%Y%m%d_%H%M%S_%f.png'))
            if not imwrite_unicode(path, frame):
                raise OSError('采集原图保存失败')
            self._on_file_dropped(path)
            self._capture_params = params
        except Exception as exc:
            self.status_label.setText(f"相机采集失败：{exc}")

    def _connect_hardware(self):
        """连接硬件设备（使用配置参数）"""
        # 更新各硬件的启用状态并连接
        laser_enabled = self.hardware_laser_checkbox.isChecked()
        ptz_enabled = self.hardware_ptz_checkbox.isChecked()
        camera_enabled = self.hardware_camera_checkbox.isChecked()

        if not (laser_enabled or ptz_enabled or camera_enabled):
            self.status_label.setText("请先勾选需要连接的设备")
            return
        for enabled, combo, edit in (
            (laser_enabled, self.hardware_laser_interface_combo, self.hardware_laser_netport_edit),
            (ptz_enabled, self.hardware_ptz_interface_combo, self.hardware_ptz_netport_edit),
        ):
            if enabled and combo.currentText() == '网络' and edit.text():
                value = edit.text().strip()
                if not value.isascii() or not value.isdecimal() or len(value) > 5 or not 1 <= int(value) <= 65535:
                    self.status_label.setText("网络端口必须为 1 至 65535 的整数")
                    return

        self.hardware_manager.enable_hardware(HardwareType.LASER_RANGEFINDER, laser_enabled)
        self.hardware_manager.enable_hardware(HardwareType.PTZ_CONTROLLER, ptz_enabled)
        self.hardware_manager.enable_hardware(HardwareType.CAMERA, camera_enabled)

        # 连接失败的原因要如实告诉用户（接口不支持、端口打不开……），
        # 不能只在后台打印一行然后界面照样显示"已连接"。
        failures = []

        # 读取激光测距仪配置
        laser_interface = self.hardware_laser_interface_combo.currentText()
        if laser_enabled:
            if laser_interface == "串口":
                laser_port = self.hardware_laser_port_edit.text() or "COM1"
                laser_baudrate = int(self.hardware_laser_baudrate_combo.currentText())
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.LASER_RANGEFINDER,
                    interface_type="serial",
                    port=laser_port,
                    baudrate=laser_baudrate
                )
            elif laser_interface == "网络":
                laser_host = self.hardware_laser_ip_edit.text() or "192.168.1.100"
                laser_port = int(self.hardware_laser_netport_edit.text() or "9000")
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.LASER_RANGEFINDER,
                    interface_type="network",
                    host=laser_host,
                    port=laser_port
                )
            else:  # 模拟
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.LASER_RANGEFINDER, interface_type="simulated")
            if not ok:
                failures.append(f"激光测距仪({laser_interface}): "
                                f"{self.hardware_manager.laser_interface.status.error_message}")

        # 读取云台控制器配置
        ptz_interface = self.hardware_ptz_interface_combo.currentText()
        if ptz_enabled:
            if ptz_interface == "串口":
                ptz_port = self.hardware_ptz_port_edit.text() or "COM2"
                ptz_baudrate = int(self.hardware_ptz_baudrate_combo.currentText())
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.PTZ_CONTROLLER,
                    interface_type="serial",
                    port=ptz_port,
                    baudrate=ptz_baudrate
                )
            elif ptz_interface == "网络":
                ptz_host = self.hardware_ptz_ip_edit.text() or "192.168.1.101"
                ptz_port = int(self.hardware_ptz_netport_edit.text() or "9001")
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.PTZ_CONTROLLER,
                    interface_type="network",
                    host=ptz_host,
                    port=ptz_port
                )
            else:  # 模拟
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.PTZ_CONTROLLER, interface_type="simulated")
            if not ok:
                failures.append(f"云台控制器({ptz_interface}): "
                                f"{self.hardware_manager.ptz_interface.status.error_message}")

        # 读取相机配置
        camera_interface = self.hardware_camera_interface_combo.currentText()
        if camera_enabled:
            if camera_interface == "GigE":
                camera_ip = self.hardware_camera_ip_edit.text() or "192.168.1.100"
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.CAMERA,
                    interface_type="gige",
                    camera_ip=camera_ip
                )
            elif camera_interface == "USB":
                camera_id = int(self.hardware_camera_id_combo.currentText())
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.CAMERA,
                    interface_type="usb",
                    camera_id=camera_id
                )
            else:  # 模拟
                ok = self.hardware_manager.connect_hardware(
                    HardwareType.CAMERA, interface_type="simulated")
            if not ok:
                failures.append(f"相机({camera_interface}): "
                                f"{self.hardware_manager.camera_interface.status.error_message}")

        self._sync_hardware_controls()

        if failures:
            self.status_label.setText("⚠ 硬件连接失败：" + "；".join(failures))
        elif any(on and kind == '模拟' for on, kind in (
                (laser_enabled, laser_interface), (ptz_enabled, ptz_interface),
                (camera_enabled, camera_interface))):
            values = self.hardware_manager.get_all_params() if all(
                not on or kind == '模拟' for on, kind in (
                    (laser_enabled, laser_interface), (ptz_enabled, ptz_interface),
                    (camera_enabled, camera_interface))) else {}
            summary = ' '.join(f'{k}={v}' for k, v in values.items() if np.isscalar(v))
            self.status_label.setText(f"⚠ 模拟设备仅供联调，读数不参与测量。{summary}")
        else:
            self.status_label.setText("✅ 硬件连接成功")

    def _apply_laser_distance_source(self, laser_enabled: bool,
                                     laser_interface: str = "") -> None:
        """把硬件激光测距的启用状态同步给检测器（距离链的第 4 档）"""
        detector = getattr(self, 'detector', None)
        if detector is None or not hasattr(detector, 'set_laser_distance_source'):
            return
        try:
            if laser_enabled:
                iface = str(laser_interface).strip()
                if iface == "网络":
                    source = 'network'
                elif iface == "串口":
                    source = 'serial'
                else:
                    # 模拟：不区分传输方式，但检测器会标注"模拟占位值"
                    source = 'hardware'
                detector.set_laser_distance_source(source)
            else:
                detector.set_laser_distance_source('ocr')
        except Exception as exc:
            print(f"[UI] 设置激光距离来源失败: {exc}")

    def _disconnect_hardware(self):
        """断开硬件设备"""
        self.hardware_manager.disconnect_all()
        # 断开后硬件不再提供距离，检测器要回到 OCR 档
        self._sync_hardware_controls()
        print("[UI] 硬件已断开")

    def _on_laser_interface_changed(self, interface_type):
        """激光接口类型变化"""
        if self.sender() is self.hardware_laser_interface_combo and self.hardware_manager.laser_interface.is_connected():
            self.hardware_manager.disconnect_hardware(HardwareType.LASER_RANGEFINDER)
            self._sync_hardware_controls()
        if interface_type == "串口":
            self.hardware_laser_port_edit.show()
            self.hardware_laser_baudrate_combo.show()
            self.hardware_laser_ip_edit.hide()
            self.hardware_laser_netport_edit.hide()
        elif interface_type == "网络":
            self.hardware_laser_port_edit.hide()
            self.hardware_laser_baudrate_combo.hide()
            self.hardware_laser_ip_edit.show()
            self.hardware_laser_netport_edit.show()
        else:  # 模拟
            self.hardware_laser_port_edit.hide()
            self.hardware_laser_baudrate_combo.hide()
            self.hardware_laser_ip_edit.hide()
            self.hardware_laser_netport_edit.hide()

    def _on_ptz_interface_changed(self, interface_type):
        """云台接口类型变化"""
        if self.sender() is self.hardware_ptz_interface_combo and self.hardware_manager.ptz_interface.is_connected():
            self.hardware_manager.disconnect_hardware(HardwareType.PTZ_CONTROLLER)
            self._sync_hardware_controls()
        if interface_type == "串口":
            self.hardware_ptz_port_edit.show()
            self.hardware_ptz_baudrate_combo.show()
            self.hardware_ptz_ip_edit.hide()
            self.hardware_ptz_netport_edit.hide()
        elif interface_type == "网络":
            self.hardware_ptz_port_edit.hide()
            self.hardware_ptz_baudrate_combo.hide()
            self.hardware_ptz_ip_edit.show()
            self.hardware_ptz_netport_edit.show()
        else:  # 模拟
            self.hardware_ptz_port_edit.hide()
            self.hardware_ptz_baudrate_combo.hide()
            self.hardware_ptz_ip_edit.hide()
            self.hardware_ptz_netport_edit.hide()

    def _on_camera_interface_changed(self, interface_type):
        """相机接口类型变化"""
        if self.sender() is self.hardware_camera_interface_combo and self.hardware_manager.camera_interface.is_connected():
            self.hardware_manager.disconnect_hardware(HardwareType.CAMERA)
            self._sync_hardware_controls()
        if interface_type == "GigE":
            self.hardware_camera_ip_edit.show()
            self.hardware_camera_id_combo.hide()
        elif interface_type == "USB":
            self.hardware_camera_ip_edit.hide()
            self.hardware_camera_id_combo.show()
        else:  # 模拟
            self.hardware_camera_ip_edit.hide()
            self.hardware_camera_id_combo.hide()

    def _on_hardware_connect_clicked(self):
        """连接按钮点击事件"""
        self._connect_hardware()
