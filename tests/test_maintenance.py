"""Regression coverage for data integrity, statistics and operator workflows."""
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from Core.database import DatabaseManager, TrackStore
from Core.hardware import hardware_interface as hw
from Core.measurement.metrics import MetricSample, summarize
from Core.utils import app_paths
from UI.main_window import ShipHeightMainWindow
from UI.panels_stats import AccuracyStatsPanel
from UI.prefs import AppPreferences

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='session')
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def db(tmp_path):
    manager = DatabaseManager(str(tmp_path / 'live.db'))
    manager.upgrade_database()
    try:
        yield manager
    finally:
        manager._close_connection()


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(app_paths, 'get_storage_root', lambda: str(tmp_path))
    monkeypatch.setattr(app_paths, '_PATH_OVERRIDES', {})
    monkeypatch.setattr(hw, '_hardware_manager', hw.HardwareManager())
    for name in ('information', 'warning', 'critical'):
        monkeypatch.setattr(QMessageBox, name, Mock())
    win = ShipHeightMainWindow(Mock(track_store=TrackStore(), mmsi=''),
                               prefs=AppPreferences())
    try:
        yield win
    finally:
        win.video_thread = None
        win.close()
        qapp.processEvents()
        win.db_manager._close_connection()


def test_small_utilities_do_not_load_model_frameworks():
    code = """
import sys
import Core
import Core.measurement.metrics
import Core.utils.app_paths
assert not any(name in sys.modules for name in ('torch', 'ultralytics', 'cv2', 'numpy'))
assert 'ShipDetector' in dir(Core)
assert set(Core.__all__) == set(Core._EXPORTS)
assert set(Core.measurement.__all__) == set(Core.measurement._EXPORTS)
assert set(Core.utils.__all__) == set(Core.utils._EXPORTS)
from Core import PinholeHeightModel
from Core.measurement.geometry import PinholeHeightModel as Direct
assert PinholeHeightModel is Direct
assert 'torch' not in sys.modules
"""
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('value, expected', [('false', False), ('0', False),
                                           ('true', True), (0, False), (False, False)])
def test_preferences_respect_boolean_values(value, expected):
    prefs = AppPreferences.from_dict({'autosave_to_db': value, 'db_path': None})
    assert prefs.autosave_to_db is expected
    assert prefs.db_path == ''


def test_bad_preferences_save_preserves_previous_file(tmp_path):
    path = tmp_path / 'prefs.json'
    assert AppPreferences(theme='dark').save(path)
    before = path.read_bytes()
    assert not AppPreferences(ui_scale=float('nan')).save(path)
    assert path.read_bytes() == before
    assert len(list(tmp_path.iterdir())) == 1
    assert json.loads(before)['theme'] == 'dark'


def test_opposite_errors_do_not_create_false_accuracy(db):
    samples = [MetricSample(session_id='a', reference_height=10.,
                           raw_reference_height=10., corrected_height=10. + sign * 3.,
                           raw_height=10. + sign * 5., abs_error=sign * 3.,
                           rel_error=sign * .3, raw_abs_error=sign * 5.,
                           raw_rel_error=sign * .5).to_row() for sign in (-1, 1)]
    summary = summarize(samples)
    assert summary.mean_rel_error == pytest.approx(.3)
    assert summary.error_reduction == pytest.approx(40.)
    assert summary.bias == 0 and summary.pass_rate == 0
    assert summary.grade()[1] == 'danger'
    for sample in samples:
        db.insert_metric_sample(sample)
    stored = db.metric_summary(session_id='a')
    assert stored['mean_rel_error'] == pytest.approx(.3)
    assert stored['mean_raw_rel_error'] == pytest.approx(.5)
    assert stored['bias'] == 0


def test_backup_includes_committed_wal_and_all_tables(db, tmp_path):
    conn = db._get_connection()
    conn.execute('PRAGMA wal_autocheckpoint=0')
    conn.execute('CREATE TABLE proof (value TEXT)')
    conn.execute("INSERT INTO proof VALUES ('committed in WAL')")
    conn.commit()
    assert Path(db.db_path + '-wal').stat().st_size > 0
    target = tmp_path / 'backup.db'
    assert db.backup_to(target) == str(target)
    with closing(sqlite3.connect(target)) as saved:
        assert saved.execute('SELECT value FROM proof').fetchone()[0] == 'committed in WAL'
        assert saved.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert saved.execute("SELECT name FROM sqlite_master WHERE name='over_height_events'").fetchone()


@pytest.mark.parametrize('suffix', ['', '-wal', '-shm', '-journal'])
def test_backup_cannot_replace_live_database_or_sidecars(db, suffix):
    with pytest.raises(ValueError):
        db.backup_to(db.db_path + suffix)
    assert db._get_connection().execute('PRAGMA integrity_check').fetchone()[0] == 'ok'


def test_cancelled_backup_preserves_old_target(db, tmp_path):
    target = tmp_path / 'backup.db'
    target.write_bytes(b'previous backup')
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(InterruptedError):
        db.backup_to(target, cancelled=cancelled)
    assert target.read_bytes() == b'previous backup'
    assert not list(tmp_path.glob('.ship-backup-*'))


def test_empty_session_cannot_read_or_clear_history(qapp):
    database = Mock()
    panel = AccuracyStatsPanel(database)
    try:
        panel.refresh()
        panel.clear_all()
        database.query_metric_samples.assert_not_called()
        database.clear_metrics.assert_not_called()
    finally:
        panel.close()


def test_session_switch_clears_display_and_failed_delete_preserves_it(qapp):
    database = Mock()
    panel = AccuracyStatsPanel(database)
    try:
        panel.set_session('a')
        panel._samples = [{'session_id': 'a', 'corrected_height': 12.}]
        panel._live_points = [(1, 12., 13., 100., 105.)]
        database.clear_metrics.side_effect = sqlite3.OperationalError('locked')
        panel.clear_all()
        assert len(panel._samples) == len(panel._live_points) == 1
        database.clear_metrics.assert_called_once_with(session_id='a')
        panel.set_session('b')
        assert not panel._samples and not panel._live_points
        assert not panel.canvas_live._figure.axes[0].lines
    finally:
        panel.close()


def test_cancel_media_selection_keeps_current_workflow(window, monkeypatch):
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: ('', ''))
    window._force_stop_video = Mock()
    window._stop_extract_thread = Mock()
    window._start_video = Mock()
    window.current_image_path = 'keep.jpg'
    window.freq_combo.setEnabled(True)
    window.open_image()
    window.open_video()
    window._force_stop_video.assert_not_called()
    window._stop_extract_thread.assert_not_called()
    window._start_video.assert_not_called()
    assert window.current_image_path == 'keep.jpg' and window.freq_combo.isEnabled()


@pytest.mark.parametrize('text', ['garbage', 'nan', 'inf', '-1'])
def test_invalid_filters_cannot_silently_query_or_export_everything(window, monkeypatch, text):
    window.db_min_height.setText(text)
    window.db_manager.search_measurements = Mock()
    save_dialog = Mock()
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', save_dialog)
    window._on_database_search()
    window._on_database_export_csv()
    window.db_manager.search_measurements.assert_not_called()
    save_dialog.assert_not_called()


def test_edited_track_filter_uses_typed_value(window):
    combo = window.db_track_combo
    combo.clear()
    combo.addItem('全部', '')
    combo.addItem('一号船', 'track:old')
    combo.setCurrentIndex(1)
    combo.setEditText('track:new')
    assert window._selected_track_filter() == 'track:new'
    combo.setCurrentIndex(0)
    combo.setEditText('track:typed')
    assert window._selected_track_filter() == 'track:typed'
    combo.setCurrentIndex(1)
    assert window._selected_track_filter() == 'track:old'


def test_backup_runs_without_blocking_gui_and_cancels_on_close(window, qapp, monkeypatch, tmp_path):
    started, release = threading.Event(), threading.Event()
    original = window.db_manager.backup_to

    def controlled_backup(path, cancelled):
        started.set()
        while not release.wait(.01):
            if cancelled():
                raise InterruptedError()
        return original(path, cancelled)

    monkeypatch.setattr(window.db_manager, 'backup_to', controlled_backup)
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *args: (str(tmp_path / 'copy.db'), ''))
    panel = window.settings_panel
    panel.backup_btn.click()
    assert started.wait(3)
    heartbeat = []
    QTimer.singleShot(0, lambda: heartbeat.append(True))
    qapp.processEvents()
    assert heartbeat and not panel.backup_btn.isEnabled()
    assert panel._backup_thread.isRunning()
    release.set()
    deadline = time.monotonic() + 5
    while panel._backup_thread is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.01)
    assert panel._backup_thread is None and panel.backup_btn.isEnabled()
    with closing(sqlite3.connect(tmp_path / 'copy.db')) as saved:
        assert saved.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'

    release.clear()
    started.clear()
    panel.backup_btn.click()
    assert started.wait(3)
    worker = panel._backup_thread
    window.close()
    assert not worker.isRunning()
    qapp.processEvents()
    assert worker.cancelled
