"""验收回归。所有数据、偏好、截图写入 pytest 临时目录。"""
import os
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QMessageBox

from Core.database import TrackStore
from Core.distance.integrated_distance_calculator import AISDataReader
from Core.hardware import hardware_interface as hw
from Core.measurement.detector import ShipDetector
from Core.utils import app_paths
from UI.main_window import ShipHeightMainWindow
from UI.prefs import AppPreferences
from UI.threads.video import VideoProcessThread
from tools import run_acceptance_battery as battery

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / 'test_example_data' / '413289060示例数据.jpg'


@pytest.fixture
def window(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app_paths, 'get_storage_root', lambda: str(tmp_path))
    monkeypatch.setattr(app_paths, '_PATH_OVERRIDES', {})
    monkeypatch.setattr(hw, '_hardware_manager', hw.HardwareManager())
    for name in ('information', 'warning', 'critical'):
        monkeypatch.setattr(QMessageBox, name, Mock())
    detector = Mock(track_store=TrackStore(), mmsi='', segmentation_model_path=None)
    detector._param_recognizer.recognize_from_image.return_value = SimpleNamespace(
        success=False, message='no OSD')
    win = ShipHeightMainWindow(detector, prefs=AppPreferences())
    try:
        yield win
    finally:
        win.video_thread = None
        win.close()
        win.db_manager._close_connection()
        app.processEvents()


def test_real_models_select_ship_and_restore():
    detector = ShipDetector.__new__(ShipDetector)
    import threading
    detector._lock = threading.RLock()
    detector._configured_class_id = 0
    for filename, expected in [('yolo11n.pt', 8), ('best.pt', 0)]:
        detector.load_model(str(ROOT / 'models' / filename))
        assert detector.class_id == expected
    with pytest.raises(ValueError):
        detector._ship_class(SimpleNamespace(names={0: 'person', 1: 'truck'}), 0)


def test_restore_settings_updates_actual_models_and_hz(window):
    path = str(ROOT / 'models' / 'yolo11n.pt')
    window.prefs.update(last_model=path, detect_hz=5)
    window._apply_preferences_to_ui()
    window.detector.load_model.assert_called_with(path)
    window.detector.set_detection_hz.assert_called_with(5)
    window.video_thread = VideoProcessThread('dummy', window.detector, {})
    panel = window.settings_panel
    panel.freq_combo.setCurrentIndex(panel.freq_combo.findData(10))
    panel.save_prefs_btn.click()
    assert window.video_thread.detect_hz == 10
    assert window.video_thread._ocr_interval_sec == .1
    assert window.freq_combo.currentData() == 10


def test_preview_no_implicit_measurement_and_repeat(window):
    window.detector._param_recognizer.recognize_from_image.return_value = SimpleNamespace(
        success=True, identified_keys=[], params={'laser_distance': 400., 'fov_deg': 10.})
    window._on_file_dropped(str(IMAGE))
    assert window._extract_thread.wait(5000)
    QApplication.processEvents()
    window.detector.detect_ships.assert_not_called()
    assert window.main_measure_btn.isEnabled()
    assert window._extracted_params['fov_w_deg'] == 10.
    window._detect_with_distance = Mock()
    window.main_measure_btn.click()
    window._detect_with_distance.assert_called_with(str(IMAGE), 400., distance_source='ocr')
    window.manual_override_checkbox.setChecked(True)
    edit = window.manual_input_widgets['laser_distance']
    for val in ('410', '415'):
        edit.setText(val)
        edit.textEdited.emit(val)
        window.main_measure_btn.click()
        window._detect_with_distance.assert_called_with(str(IMAGE), float(val), distance_source='manual')
        assert window.distance_m == 0
    edit.setText('inf')
    window.main_measure_btn.click()
    assert window._detect_with_distance.call_count == 3


def test_ais_invalidation_and_failed_import(window, tmp_path):
    window._ais_reader = Mock(is_loaded=True, mmsi_index={'123456789': []})
    window._ais_reader.get_interpolated_distance_at_time.return_value = (555., 'ok')
    window.img_timestamp_label.setText('2024-01-01 09:01:02')
    window.ais_mmsi_edit.setText('123456789')
    assert window.distance_m == 555
    window.ais_mmsi_edit.clear()
    assert not window.distance_m and not window._ais_tracking_active
    window.ais_mmsi_edit.setText('123456789')
    assert window.distance_m == 555
    path = tmp_path / 'invalid.csv'
    path.write_text('mmsi,latitude,longitude,time\n123456789,nan,12,1704000000\n')
    with pytest.raises(ValueError):
        AISDataReader(str(path)).load_data()
    window.ais_csv_edit.setText(str(path))
    window._ais_load_data()
    assert window._ais_reader is None and window.distance_m == 0
    assert '失败' in window.ais_load_status.text()


def test_switch_reset_and_failed_db_paths(window, tmp_path, monkeypatch):
    db = window.detector.track_store.db
    assert window.db_manager is db
    old = db.db_path
    target = tmp_path / '测量.v2'
    target.mkdir()
    panel = window.settings_panel
    panel.db_path_edit.setText(str(target))
    panel.apply_paths_btn.click()
    assert Path(db.db_path) == target / 'ship_measurements.db'
    assert app_paths.get_database_path() == db.db_path
    db.insert_measurement(1, 2, .9, 100, 12, 36, 0, 0)
    bad = tmp_path / 'damaged.db'
    bad.write_bytes(b'bad sqlite database' * 40)
    panel.db_path_edit.setText(str(bad))
    panel.apply_paths_btn.click()
    assert QMessageBox.warning.called
    assert len(db.search_measurements()) == 1
    assert AppPreferences.load().db_path == str(target)
    assert app_paths.get_database_path() == db.db_path
    with monkeypatch.context() as patch:
        patch.setattr(window.prefs, 'save', lambda: False)
        panel._on_reset_paths()
        assert len(db.search_measurements()) == 1
    panel._on_reset_paths()
    assert db.db_path == old == app_paths.get_database_path()
    assert not db.search_measurements()
    assert not AppPreferences.load().db_path


def test_database_reuse_click_uses_record(window):
    window.distance_m = 999
    window.current_db_record = dict(id=1, source_type='image', image_path=str(IMAGE),
        timestamp='2024-01-01 11:00:00', laser_distance=200., focal_length_mm=35.,
        fov_deg=12., pan_deg=4., tilt_deg=1., raw_height=7., corrected_height=8.)
    window._on_database_locate()
    assert not QMessageBox.critical.called
    window._detect_with_distance = Mock()
    window.main_measure_btn.click()
    window._detect_with_distance.assert_called_once_with(str(IMAGE), 200., distance_source='manual')


def test_usb_capture_button_and_release(window, monkeypatch):
    cap = Mock()
    cap.read.return_value = (True, np.full((48, 96, 3), 50, np.uint8))
    monkeypatch.setattr('cv2.VideoCapture', lambda index: cap)
    window.hardware_enable_checkbox.setChecked(True)
    window.hardware_camera_checkbox.setChecked(True)
    window.hardware_connect_btn.click()
    assert window.hardware_capture_btn.isEnabled()
    window.hardware_capture_btn.click()
    assert window._extract_thread.wait(5000)
    QApplication.processEvents()
    assert Path(window.current_image_path).is_file()
    assert window._current_measure_image.shape == (48, 96, 3)
    assert window._extracted_params['timestamp']
    window.hardware_camera_checkbox.setChecked(False)
    cap.release.assert_called_once()
    assert not window.hardware_capture_btn.isEnabled()


def test_laser_and_ptz_loopback(window):
    window.hardware_enable_checkbox.setChecked(True)
    window.hardware_laser_checkbox.setChecked(True)
    window.hardware_ptz_checkbox.setChecked(True)
    window.hardware_laser_interface_combo.setCurrentText('网络')
    window.hardware_ptz_interface_combo.setCurrentText('网络')
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen()
        server.settimeout(3)
        for kind in ('laser', 'ptz'):
            getattr(window, f'hardware_{kind}_ip_edit').setText('127.0.0.1')
            getattr(window, f'hardware_{kind}_netport_edit').setText(str(server.getsockname()[1]))
        window.hardware_connect_btn.click()
        with server.accept()[0] as laser, server.accept()[0] as ptz:
            laser.sendall(b'123.5\n')
            ptz.sendall(b'90,-1.25,3.5\n')
            window.current_image_path = str(IMAGE)
            window._extracted_params = {'fov_w_deg': 8.}
            window.detector.detect_ships.return_value = (
                np.zeros((10, 10, 3), np.uint8), [], {'valid': True})
            window.main_measure_btn.click()
            args, kwargs = window.detector.detect_ships.call_args
            assert args[1] == 123.5
            assert kwargs['distance_source'] == 'network'
            assert kwargs['manual_params']['tilt_deg'] == -1.25
            assert kwargs['manual_params']['zoom_ratio'] == 3.5
    window.hardware_enable_checkbox.setChecked(False)
    assert not window.hardware_manager.laser_interface.is_connected()


def test_simulated_laser_does_not_produce_real_measurement(window):
    window.hardware_enable_checkbox.setChecked(True)
    window.hardware_laser_checkbox.setChecked(True)
    window.hardware_laser_interface_combo.setCurrentText('模拟')
    window.hardware_connect_btn.click()
    window.current_image_path = str(IMAGE)
    window._extracted_params = {}
    window.main_measure_btn.click()
    window.detector.detect_ships.assert_not_called()
    window.detector.set_laser_distance_source.assert_called_with('ocr')


@pytest.mark.parametrize('text, expected', [(b'$DIST,342.5*M\n', 342.5), (b'$DIST,inf*M\n', None)])
def test_serial_format(text, expected):
    laser = hw.LaserRangeFinderInterface('serial')
    laser.status.connected = True
    laser.serial_port = Mock(in_waiting=len(text))
    laser.serial_port.readline.return_value = text
    assert laser.get_distance() == expected


@pytest.mark.parametrize('rc,stdout', [(1, b''), (0, b''), (0, b'FAIL test'), (1, b'PASS test')])
def test_battery_fails_closed(monkeypatch, rc, stdout):
    monkeypatch.setattr(battery, 'COUNTED_SUITES', ['example.py'])
    monkeypatch.setattr(battery, 'STATIC_SUITES', [])
    monkeypatch.setattr(battery.subprocess, 'run', Mock(return_value=SimpleNamespace(
        returncode=rc, stdout=stdout)))
    assert battery.main([]) == 1


def test_battery_unmatched_filter():
    with pytest.raises(SystemExit) as exc:
        battery.main(['--only', 'missing-suite-xyz'])
    assert exc.value.code != 0


def test_real_image_click_to_sqlite(window):
    store = window.detector.track_store
    detector = ShipDetector(str(ROOT / 'models' / 'best.pt'), track_store=store,
                            min_confidence=.25, use_segmentation=True)
    window.detector = detector
    window.alert_panel.attach_detector(detector)
    window._on_file_dropped(str(IMAGE))
    assert window._extract_thread.wait(90000)
    QApplication.processEvents()
    assert not window.db_manager.search_measurements()
    assert detector._frame_index == 0
    assert window._extracted_params['timestamp']
    assert window._extracted_params['fov_w_deg'] > 0
    window.manual_override_checkbox.setChecked(True)
    edit = window.manual_input_widgets['laser_distance']
    for distance in (1500., 1550.):
        edit.setText(str(distance))
        edit.textEdited.emit(edit.text())
        window.main_measure_btn.click()
        assert window._last_ships_info, window.status_label.text()
        assert window._last_ships_info[0].used_distance == distance
        assert window._last_ships_info[0].height > 0
    rows = window.db_manager.search_measurements()
    assert {r['laser_distance'] for r in rows} == {1500., 1550.}
    assert all(r['image_path'] == str(IMAGE) and r['corrected_height'] > 0 for r in rows)
    assert detector._frame_index == 2

def test_video_lost_ocr_and_manual_time_anchor(window):
    thread = VideoProcessThread('sample.mp4', window.detector, {})
    thread._cached_ocr_params = {'laser_distance': 900.0}
    frame = np.zeros((40, 80, 3), np.uint8)
    for _ in range(3):
        thread._trigger_async_ocr(frame)
        thread._ocr_worker.join(2)
    assert thread._cached_ocr_params['laser_distance'] is None
    thread.ais_reader = Mock()
    thread.target_mmsi = '413289060'
    thread.ais_reader.get_interpolated_distance_at_time.return_value = (888., 'ok')
    thread.update_manual_params({'timestamp': '2024-01-02 11:22:33'})
    window.detector.detect_ships.return_value = (frame, [], {})
    for offset in [1000, 2000]:
        thread._detect_with_debug(frame, offset)
    calls = thread.ais_reader.get_interpolated_distance_at_time.call_args_list
    assert calls[1].args[1] - calls[0].args[1] == 1000
    assert window.detector.detect_ships.call_args.kwargs['distance_source'] == 'ais'


def test_method_selection_matches_detector(window):
    window.sr_bicubic_checkbox.click()
    window.sr_lanczos_checkbox.click()
    assert window.enable_features['sr_methods'] == ['lanczos']
    assert not window.sr_bicubic_checkbox.isChecked()
    window.optical_lk_checkbox.click()
    window.optical_farneback_checkbox.click()
    assert window.enable_features['optical_methods'] == ['fb']
    window.detector.set_optical_methods.assert_called_with(['fb'])


def test_alert_from_worker_is_persisted_and_displayed_on_gui(window):
    import threading
    panel = window.alert_panel
    event = dict(height_m=25., threshold_m=20., level_threshold_m=20.,
                 alert_level='一级', mmsi='413289060', source_type='video',
                 source_path='ship.mp4', frame_index=5, timestamp='2025-01-01 11:11:11')
    before = panel.banner.text()
    worker = threading.Thread(target=panel.on_over_height, args=(event,))
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert panel.banner.text() == before
    QApplication.processEvents()
    assert '413289060' in panel.banner.text()
    assert not panel._events
    count = window.db_manager._get_connection().execute(
        'SELECT COUNT(*) FROM over_height_events').fetchone()[0]
    assert count == 1

def test_filtered_csv_preserves_sources_and_quoted_paths(window, tmp_path):
    import csv
    db = window.db_manager
    for vessel in ['413123456', '412000000']:
        db.insert_measurement(10, 11, .93, 55, 12, 36, 4, 5, video_path='港口,一号.mp4',
                              notes='距离来源=ais', source_type='video', mmsi=vessel)
    path = tmp_path / 'records.csv'
    assert db.export_measurements_csv(path, mmsi='413') == 1
    with path.open(encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.DictReader(fh))
    assert rows[0]['视频路径'] == '港口,一号.mp4'
    assert rows[0]['备注'] == '距离来源=ais'
    assert rows[0]['MMSI'] == '413123456'
    assert db.export_measurements_csv(path, mmsi='999') == 0
    assert '港口,一号.mp4' in path.read_text(encoding='utf-8-sig')
    with pytest.raises(ValueError):
        db.export_measurements_csv(db.db_path)


def test_frozen_segmentation_search_and_invalid_switch(tmp_path, monkeypatch):
    import threading
    from Core.segmentation.segmenter import ShipSegmenter
    monkeypatch.setattr(app_paths, 'get_bundle_root', lambda: str(tmp_path))
    monkeypatch.setattr(app_paths, 'get_resource_root', lambda: str(ROOT))
    detector = ShipDetector.__new__(ShipDetector)
    detector._lock = threading.RLock()
    detector.segmentation_model_path = None
    old = detector.segmenter = ShipSegmenter()
    assert old.is_available
    assert Path(old.mask_model_path).name == 'yolo11n-seg.pt'
    detector.set_segmentation_model(str(ROOT / 'models' / 'best.pt'))
    assert detector.segmenter is old
    assert detector.segmentation_model_path is None
