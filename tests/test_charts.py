"""Check actual Qt rendering and chart units without user databases."""
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt5.QtWidgets import QApplication, QLabel

from Core.measurement.metrics import summarize
from UI import panels_stats
from UI.chart_diagnostics import check_charts
from UI.style import set_ui_scale


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize('scale', [1., 1.25, 1.5])
def test_embedded_charts_render(app, scale):
    set_ui_scale(scale)
    try:
        check_charts(app)
    finally:
        set_ui_scale(1.)


def test_histogram_uses_metres(app):
    panel = panels_stats.AccuracyStatsPanel()
    captured = []
    try:
        ax = panel.canvas_hist._figure.add_subplot(111)
        original = ax.hist

        def hist(values, **kwargs):
            captured.extend(values)
            return original(values, **kwargs)

        ax.hist = hist
        panel._plot = lambda holder, title, draw: draw(ax)
        samples = [dict(corrected_height=101., raw_height=102.,
                        reference_height=100., rel_error=.01,
                        raw_rel_error=.02, abs_error=1.)]
        panel._update_charts(samples, summarize(samples))
        assert captured == [1.]
    finally:
        panel.close()


def test_backend_failure_has_diagnostic(app, monkeypatch):
    monkeypatch.setattr(panels_stats, '_HAS_MPL', False)
    monkeypatch.setattr(panels_stats, '_MPL_ERROR', 'diagnostic/charts.log')
    panel = panels_stats.AccuracyStatsPanel()
    try:
        for holder in panel._chart_widgets:
            assert holder._canvas is None
            assert 'diagnostic/charts.log' in holder.findChild(QLabel).text()
        with pytest.raises(RuntimeError, match='backend unavailable'):
            check_charts(app)
    finally:
        panel.close()
