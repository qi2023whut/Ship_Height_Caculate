"""最小复现：Qt + matplotlib QtAgg 画布定时重绘。

用法: python tools/repro_matplotlib_render.py [plain|ort|torch|cv2|all]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

mode = sys.argv[1] if len(sys.argv) > 1 else "plain"

if mode in ("ort", "all"):
    import onnxruntime  # noqa: F401
    print("onnxruntime loaded", flush=True)
if mode in ("cv2", "all"):
    import cv2  # noqa: F401
    print("cv2 loaded", flush=True)
if mode in ("torch", "all"):
    import torch  # noqa: F401
    print("torch loaded", flush=True)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication  # noqa: E402
from PyQt5.QtCore import QTimer  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from matplotlib.figure import Figure  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402

fig = Figure(figsize=(4, 3), dpi=100)
canvas = FigureCanvasQTAgg(fig)
ax = fig.add_subplot(111)
ax.plot([1, 2, 3], [1, 4, 9])

state = {"n": 0}


def tick():
    state["n"] += 1
    print(f"tick {state['n']}", flush=True)
    canvas.draw_idle()
    if state["n"] > 5:
        app.quit()


QTimer.singleShot(200, tick)
app.exec_()
print("clean exit", flush=True)
