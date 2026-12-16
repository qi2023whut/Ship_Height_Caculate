"""Exercise the same embedded charts used by the application and frozen build."""
from Core.measurement.metrics import summarize
from UI.panels_stats import AccuracyStatsPanel


def check_charts(app):
    panel = AccuracyStatsPanel()
    try:
        panel.resize(1100, 1000)
        panel.show()
        app.processEvents()
        panel._live_points = [
            (i, 12 + i * .01, 12.4 + i * .02, 100 + i, 104 + i)
            for i in range(1, 9)
        ]
        samples = [dict(corrected_height=p[1], raw_height=p[2],
                        reference_height=12., rel_error=(p[1] - 12.) / 12.,
                        raw_rel_error=(p[2] - 12.) / 12.,
                        abs_error=abs(p[1] - 12.))
                   for p in panel._live_points]
        panel._draw_live_curve()
        panel._update_charts(samples, summarize(samples))
        for holder in panel._chart_widgets:
            if holder._canvas is None or holder._figure is None:
                raise RuntimeError('Chart backend unavailable; see charts.log')
            holder._canvas.draw()
            if not holder._figure.axes:
                raise RuntimeError('Chart has no axes')
            if not any(ax.lines or ax.patches for ax in holder._figure.axes):
                raise RuntimeError('Chart has no rendered sample data')
            if holder._canvas.grab().isNull():
                raise RuntimeError('Chart widget could not be captured')
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()
