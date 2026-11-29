"""原生崩溃（退出码 0xC0000409）复现 / 规避验证脚本

背景：该崩溃由**精度统计面板的实时高度曲线重绘**触发 —— 早先版本的
``UI/panels_stats.py::_plot()`` 用了 ``fig.tight_layout()``，它会在渲染
时逐个文本算紧包围盒；这一步与工作线程（OpenCV / PyTorch / ONNX Runtime）
并发时，matplotlib 的原生层直接 abort，Python 层没有任何异常信息。
现已改为**固定边距**（``Figure.subplots_adjust``），不再计算文本包围盒。

用法: python tools/repro_matplotlib_crash.py [ui|det|cap|vid|full|fixcheck]
  ui       : 建窗口 + 切标签 + grab
  det      : ui + 图片端到端检测
  cap      : det + 在主线程里直接打开/读取视频（不启动视频线程）
  vid      : ui + 视频线程（不做图片检测）
  full     : ui + 图片检测 + 视频线程（= 验收 I 的组合）
  fixcheck : 图片检测 → 登记样本 → 实时曲线重绘 → 视频线程；
             打印 SURVIVED / CRASHED，用于**验证修复是否生效**

环境变量开关：
  REPRO_REINTRODUCE_TIGHT_LAYOUT=1
        把 tight_layout 塞回面板的绘图流程，用于**演示**旧缺陷会复现崩溃
  REPRO_NO_DETECT  视频线程不做 YOLO 检测
  REPRO_NO_OCR     视频线程不做 OCR
  REPRO_NO_LOOP    视频线程只打开并读一帧就退出
  REPRO_NO_MPL     整个关掉 matplotlib
  REPRO_NO_LIVE    关掉实时曲线重绘

标记写入 %TEMP%/ship_repro.log
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LOG = os.path.join(os.environ.get("TEMP", "."), "ship_repro.log")
_stage = sys.argv[1] if len(sys.argv) > 1 else "full"


def mark(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if _stage.endswith("_agg"):
    _stage = _stage[:-4]
    os.environ["MPLBACKEND"] = "Agg"
open(LOG, "w", encoding="utf-8").close()

SAMPLE_IMG = os.path.join(ROOT, "test_example_data", "413289060示例数据.jpg")
SAMPLE_VID = os.path.join(ROOT, "test_example_data", "413289060示例数据.mp4")

mark(f"stage={_stage}")

from PyQt5.QtWidgets import QApplication  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)

from UI.style import apply_app_font, get_stylesheet  # noqa: E402
from UI.main_window import ShipHeightMainWindow  # noqa: E402
from Core.utils.app_paths import list_model_files  # noqa: E402

if os.environ.get("REPRO_FONT_ASCII"):
    from matplotlib import rcParams

    rcParams["font.sans-serif"] = ["DejaVu Sans"]
    rcParams["axes.unicode_minus"] = False
    mark("patched: matplotlib font -> DejaVu Sans")

if os.environ.get("REPRO_NO_MPL"):
    import UI.panels_stats as _ps

    _ps._HAS_MPL = False
    mark("patched: matplotlib disabled")

if os.environ.get("REPRO_REINTRODUCE_TIGHT_LAYOUT"):
    # 演示用：把旧缺陷（tight_layout 会逐个文本算紧包围盒）塞回绘图流程
    from UI.panels_stats import AccuracyStatsPanel

    _orig_plot = AccuracyStatsPanel._plot

    def _plot_with_tight(self, holder, title, draw_fn, margins=None):
        _orig_plot(self, holder, title, draw_fn, margins)
        try:
            holder._figure.tight_layout()
        except Exception:
            pass
    AccuracyStatsPanel._plot = _plot_with_tight
    mark("patched: tight_layout re-introduced (旧缺陷模式)")

if os.environ.get("REPRO_NO_LIVE"):
    from UI.panels_stats import AccuracyStatsPanel

    AccuracyStatsPanel._schedule_live_redraw = lambda self: None
    AccuracyStatsPanel._draw_live_curve = lambda self: None
    mark("patched: live chart redraw disabled")

if os.environ.get("REPRO_LIVE_VARIANT"):
    from UI.panels_stats import AccuracyStatsPanel

    _variant = os.environ["REPRO_LIVE_VARIANT"]

    def _mk(variant):
        def _draw(self):
            holder = getattr(self, "canvas_live", None)
            if holder is None or getattr(holder, "_figure", None) is None:
                return
            points = self._live_points
            if variant == "empty":
                self._plot(holder, "实时高度曲线", lambda ax: ax.set_axis_off())
                return
            if variant == "ascii":
                self._plot(holder, "Live curve", lambda ax: (
                    ax.plot([0, 1], [0, 1], color="#007AFF", lw=1.8),
                ))
                return
            if variant == "text":
                self._plot(holder, "实时高度曲线", lambda ax: (
                    ax.text(0.5, 0.5, "等待第一次测量…", ha="center", va="center",
                            color="#3C3C43", fontsize=10, transform=ax.trans_axes),
                    ax.set_axis_off(),
                ))
                return
            xs = [p[0] for p in points]
            corrected = [p[1] for p in points]
            raw = [p[2] for p in points]

            def _draw_ax(ax):
                ax.plot(xs, raw, color="#FF9F0A", lw=1.2, ls="--", label="改正前")
                ax.plot(xs, corrected, color="#007AFF", lw=1.8, label="改正后")
                if variant == "plot":
                    return
                ax.plot([xs[-1]], [corrected[-1]], marker="o", ms=5, color="#007AFF")
                if variant == "annotate":
                    ax.annotate(f"{corrected[-1]:.2f} m", (xs[-1], corrected[-1]),
                                textcoords="offset points", xytext=(-6, 8),
                                ha="right", fontsize=9, color="#007AFF")
                    return
                ax.legend(loc="best", frameon=False, fontsize=8)
                ax.set_ylabel("高度 (m)")
                ax.set_xlabel("测量序号")
            self._plot(holder, "实时高度曲线（每次测量即时更新）", _draw_ax)
        return _draw

    AccuracyStatsPanel._draw_live_curve = _mk(_variant)
    mark(f"patched: live chart variant = {_variant}")


class FakeDetector:
    min_confidence = 0.3

    def load_model(self, *a, **k):
        return True


apply_app_font(app)
app.setStyleSheet(get_stylesheet(dark=False))
mark("font+style ok")

win = ShipHeightMainWindow(FakeDetector())
mark("window ok")

for i in range(win.tab_widget.count()):
    win.tab_widget.setCurrentIndex(i)
    app.processEvents()
win.tab_widget.setCurrentIndex(0)
app.processEvents()
mark("tabs switched")

win.resize(1600, 950)
win.show()
app.processEvents()
mark("shown")

grab_path = os.path.join(os.environ.get("TEMP", "."), "ship_repro_grab.png")
if not os.environ.get("REPRO_NO_GRAB"):
    win.grab().save(grab_path)
    mark(f"grabbed {os.path.getsize(grab_path) if os.path.exists(grab_path) else -1}")

if _stage in ("det", "cap", "full", "ocrvid", "detonly", "fixcheck"):
    from Core.measurement.detector import ShipDetector

    models = list_model_files()
    model = models[0][1] if models else ""
    mark(f"building real detector {model}")
    win.detector = ShipDetector(model_path=model, min_confidence=0.25)
    mark("detector ok")
    win._detect_image(SAMPLE_IMG)
    th = getattr(win, "_extract_thread", None)
    deadline = time.time() + 120
    while th is not None and th.isRunning() and time.time() < deadline:
        app.processEvents()
        time.sleep(0.05)
    app.processEvents()
    mark("image detect done")
    if _stage != "ocrvid":
        win.current_image_path = SAMPLE_IMG
        win._detect_with_distance(SAMPLE_IMG, 1500.0)
        mark("detect_with_distance done")

if _stage == "ocrvid":
    _stage = "vid"

if _stage == "cap":
    import cv2

    mark("cap: constructing")
    cap = cv2.VideoCapture(SAMPLE_VID)
    mark(f"cap: constructed opened={cap.isOpened()}")
    ret, frame = cap.read()
    mark(f"cap: read={ret} shape={None if frame is None else frame.shape}")
    cap.release()
    mark("cap: released")
    mark("ALL DONE")

if _stage == "detonly":
    # 只做图片检测，然后在主线程里空转事件循环（不启动任何视频线程）
    _deadline = time.time() + 15
    while time.time() < _deadline:
        app.processEvents()
        time.sleep(0.05)
    mark("detonly: idle event loop done")
    mark("ALL DONE")

def dump_modules(tag):
    """列出进程内已加载的原生模块，重点看 Intel OpenMP / TBB / 并发运行时 / FFmpeg。"""
    import ctypes
    from ctypes import wintypes

    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        handles = (ctypes.c_void_p * 2048)()
        needed = wintypes.DWORD(0)
        if not psapi.EnumProcessModules(kernel32.GetCurrentProcess(), handles,
                                        ctypes.sizeof(handles), ctypes.byref(needed)):
            mark(f"{tag}: EnumProcessModules failed")
            return
        count = needed.value // ctypes.sizeof(ctypes.c_void_p)
        buf = ctypes.create_unicode_buffer(512)
        keys = ("iomp", "tbb", "concrt", "omp", "avcodec", "avformat", "swscale",
                "torch", "mkl", "opencv", "cv2", "qt5", "fre", "vcomp", "msvcp")
        names = []
        for i in range(count):
            if psapi.GetModuleFileNameExW(kernel32.GetCurrentProcess(), handles[i], buf, 512):
                names.append(buf.value)
        mark(f"{tag}: 共 {len(names)} 个原生模块；相关模块：")
        for p in sorted(set(names)):
            if any(k in os.path.basename(p).lower() for k in keys):
                mark("    " + p)
    except Exception as exc:
        mark(f"{tag}: dump_modules 失败 {exc}")


if _stage in ("vid", "full", "fixcheck"):
    from UI.threads.video import VideoProcessThread

    if os.environ.get("REPRO_THREADS1"):
        import cv2 as _cv2

        _orig_run = VideoProcessThread.run

        def _run1(self):
            mark(f"video thread: cv2.getNumThreads() BEFORE = {_cv2.getNumThreads()}")
            _cv2.setNumThreads(1)
            mark(f"video thread: cv2.getNumThreads() AFTER  = {_cv2.getNumThreads()}")
            return _orig_run(self)
        VideoProcessThread.run = _run1
        mark("patched: video thread limited to 1 OpenCV thread")

    if os.environ.get("REPRO_PLAIN_THREAD"):
        import threading

        def _plain():
            import cv2 as _cv
            mark("plain: constructing cap")
            cap = _cv.VideoCapture(SAMPLE_VID)
            mark(f"plain: constructed opened={cap.isOpened()}")
            ret, frame = cap.read()
            mark(f"plain: read={ret}")
            cap.release()
            mark("plain: released")

        t = threading.Thread(target=_plain, daemon=True)
        t.start()
        t.join(30)
        mark("plain: joined")

    if os.environ.get("REPRO_NO_DETECT"):
        VideoProcessThread._trigger_async_detect = lambda *a, **k: None
        mark("patched: video detect disabled")
    if os.environ.get("REPRO_NO_OCR"):
        VideoProcessThread._trigger_async_ocr = lambda *a, **k: None
        mark("patched: video ocr disabled")
    if os.environ.get("REPRO_NO_CAP"):
        def _no_cap(self):
            mark("loop: doing nothing at all")
        VideoProcessThread.run = _no_cap
        mark("patched: video thread does nothing")
    if os.environ.get("REPRO_NO_LOOP"):
        def _only_open(self):
            import cv2 as _cv
            mark("loop: constructing cap")
            cap = _cv.VideoCapture(self.video_path)
            mark(f"loop: constructed opened={cap.isOpened()}")
            ret, frame = cap.read()
            mark(f"loop: read={ret}")
            cap.release()
            mark("loop: released")
        VideoProcessThread.run = _only_open
        mark("patched: video loop disabled")

    frames = []
    errors = []
    if not os.environ.get("REPRO_PLAIN_THREAD"):
        vt = VideoProcessThread(SAMPLE_VID, win.detector, win.enable_features, {}, 1)
        vt.frame_signal.connect(lambda f, p, s, d, isd: frames.append(f))
        vt.error_signal.connect(errors.append)
        mark("starting video thread")
        dump_modules("after-detection")
        import cv2 as _cv3
        mark(f"main thread cv2.getNumThreads() = {_cv3.getNumThreads()}")
        vt.start()
        deadline = time.time() + 60
        _pump = (lambda: None) if os.environ.get("REPRO_NO_EVENTS") else app.processEvents
        while time.time() < deadline and len(frames) < 5 and not errors:
            _pump()
            time.sleep(0.05)
        mark(f"video loop done frames={len(frames)} errors={errors[:1]}")
        vt.stop()
        vt.wait(5000)
        mark(f"video stopped running={vt.isRunning()}")

mark("ALL DONE")
print("ALL DONE")
if _stage == "fixcheck":
    # 让实时曲线的 250 ms 定时器再跑几轮，确认重绘链路稳定
    for _ in range(40):
        app.processEvents()
        time.sleep(0.05)
    print("SURVIVED")
    mark("SURVIVED")
