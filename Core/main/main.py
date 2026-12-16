# Core/main/main.py
"""
主程序入口

流程：启动画面 → 数据库升级 → YOLO/OCR 预热（带进度回调）→ 主窗口 → 事件循环。

两种启动方式等价：

    python Core/main/main.py      # 直接跑脚本
    python -m Core.main.main      # 以模块方式跑（需在仓库根执行）
"""
import sys
import os

# 以脚本方式直接运行时，sys.path[0] 是 Core/main，仓库根不在路径里，
# 这里把仓库根补进去，保证 `import Core` / `import UI` 能解析。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if not getattr(sys, "frozen", False) and _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# OpenCV 的并行线程数必须在**加载 YOLO / OCR 之前**就定下来：
# OpenCV 与 PyTorch 各带一份 Intel OpenMP 运行时，进程内同时加载两份会在
# OpenCV 第一次创建并行区（非主线程做大图 resize）时直接 abort()，
# 且不打印任何错误。详见 Core/utils/cv_runtime.py。
from Core.utils.cv_runtime import configure_cv_runtime

_cv_threads = configure_cv_runtime()
print(f"OpenCV 并行线程数: {_cv_threads}")

from UI.main_window import create_main_window  # noqa: E402
from Core.database import DatabaseManager  # noqa: E402
from Core.utils.app_paths import (apply_path_overrides, find_model_file,  # noqa: E402
                                  get_bundle_root, list_model_files)
from UI.prefs import AppPreferences
from UI.progress_window import ProgressWindow
from UI.style import enable_high_dpi_scaling
from PyQt5.QtWidgets import QApplication, QMessageBox

# 高 DPI 支持必须在 QApplication 创建**之前**开启，否则不生效。
# 见 UI/style.py::enable_high_dpi_scaling 的说明。
enable_high_dpi_scaling()


def get_model_path():
    """
    获取模型文件路径

    约定：所有检测模型统一放在项目根下的 ``models/`` 目录，界面也从这里列出供选择。

    优先级：
    1. ``models/`` 目录下的权重（``best.pt`` 优先，其次按文件名排序）
    2. 项目目录下的 best.pt（训练脚本训练结束后自动回拷到这里）
    3. 训练输出目录中最新的 best.pt（ultralytics-8.3.163/runs/detect/*/weights/best.pt）
    4. 项目目录下的其它训练产物（如 20260514best.bag.pt）
    """
    # 打包态取 exe 所在目录，源码态取仓库根
    project_root = get_bundle_root()

    # 1. models/ 目录（界面下拉框也用这一份列表）
    models = list_model_files()
    if models:
        name, path = models[0]
        print(f"使用模型: {path}")
        return path

    # 2. 项目目录下的 best.pt
    best_pt_path = find_model_file('best.pt')
    if best_pt_path and os.path.exists(best_pt_path):
        return best_pt_path

    # 3. 训练产物中最新的 best.pt（按修改时间倒序）
    runs_dirs = [
        os.path.join(project_root, "ultralytics-8.3.163", "runs", "detect"),
        os.path.join(project_root, "runs", "detect"),
    ]
    candidates = []
    for runs_dir in runs_dirs:
        if not os.path.isdir(runs_dir):
            continue
        for entry in sorted(os.listdir(runs_dir)):
            weight = os.path.join(runs_dir, entry, "weights", "best.pt")
            if os.path.exists(weight):
                candidates.append(weight)
    if candidates:
        newest = max(candidates, key=os.path.getmtime)
        print(f"使用训练模型: {newest}")
        return newest

    # 4. 项目目录下的其它训练产物（*.pt，排除预训练权重）
    root_weights = []
    for name in sorted(os.listdir(project_root)):
        if name.endswith('.pt') and not name.startswith('yolo'):
            root_weights.append(os.path.join(project_root, name))
    if root_weights:
        newest = max(root_weights, key=os.path.getmtime)
        print(f"使用训练模型: {newest}")
        return newest

    return None


def main():
    """主函数"""
    print("智测千帆——基于视觉感知的船舶水上高度测量软件 V1.0 启动...")

    smoke = '--smoke-test' in sys.argv
    if '--chart-smoke-test' in sys.argv:
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    app = QApplication(sys.argv)

    if '--chart-smoke-test' in sys.argv:
        try:
            from UI.chart_diagnostics import check_charts
            check_charts(app)
        except Exception:
            import traceback
            traceback.print_exc()
            raise SystemExit(1)
        print('CHART SMOKE PASS', flush=True)
        return

    def startup_error(message):
        progress_win.close()
        if not smoke:
            QMessageBox.critical(None, '启动失败', message)
        print(message, file=sys.stderr)
        raise SystemExit(1)

    # 1. 显示进度窗口
    progress_win = ProgressWindow()
    progress_win.show()
    app.processEvents()

    # 获取模型路径
    model_path = get_model_path()
    if model_path is None:
        startup_error("未找到模型文件，请检查 models 目录")

    # 2. 初始化数据库
    #
    # 先把偏好里的"存储路径"灌回 app_paths，再建 DatabaseManager ——
    # 否则用户改过的数据库位置在本次启动就不生效。
    try:
        _prefs = AppPreferences.load()
        _overrides = apply_path_overrides({
            'db_path': _prefs.db_path,
            'logs_dir': _prefs.logs_dir,
            'export_dir': _prefs.export_dir,
        })
        if any(_overrides.values()):
            print(f"存储路径: {_overrides}")
    except Exception as exc:
        print(f"读取存储路径设置失败，使用默认路径: {exc}")

    progress_win.update_status(10, "正在初始化数据库...")
    db_manager = None
    try:
        db_manager = DatabaseManager()
        db_manager.upgrade_database()
        progress_win.update_status(20, "数据库初始化完成")
    except Exception as e:
        startup_error(f"数据库初始化失败: {e}")

    # 3. 初始化检测器 (这里会通过回调更新进度)
    print(f"正在加载模型: {model_path}")
    try:
        # Show the progress window before importing the model framework.
        from Core.measurement.detector import ShipDetector
        # 航迹持久化：把跟踪结果写进数据库的 tracks / track_observations 表
        try:
            # 注意：DatabaseManager 已在文件顶部导入，这里不要再导入一次，
            # 否则同名局部变量会遮蔽模块级名字，导致上面的 db_manager = DatabaseManager() 报
            # "cannot access local variable 'DatabaseManager'"
            from Core.database import TrackStore
            track_store = TrackStore(db=db_manager)
            print(f"航迹会话: {track_store.session_id}")
        except Exception as exc:
            print(f"航迹存储初始化失败（不影响测高）: {exc}")
            track_store = None

        detector = ShipDetector(
            model_path=model_path,
            track_store=track_store,
            class_id=0,
            # 交底书步骤 B 的置信度区间是 0.25~0.35，取下限以保证
            # 多船画面里远处的船不被滤掉（用 0.3 时只显示第一条船）。
            min_confidence=0.25,
            min_ship_area=100,
            use_error_correction=True,
            use_optical_flow=True,  # ✅ 启用光流法水线检测
            use_image_enhancement=False,
            use_super_resolution=False,
            load_progress_callback=progress_win.update_status
        )

        progress_win.update_status(95, "正在启动主界面...")
        
        # 4. 创建并显示主窗口
        _app, window = create_main_window(detector)
        window.show()

        # 5. 关闭进度窗口
        progress_win.close()
        
        print("\n系统已就绪，请在界面中打开图片或视频开始检测")
        if smoke:
            # 安装后自检，给定带 OSD 的样图，直接验证实际推理依赖。
            from Core.utils.image_io import imread_unicode
            image = imread_unicode(sys.argv[sys.argv.index('--smoke-test') + 1])
            if image is None:
                raise ValueError("自检需要有效的样例图片路径")
            app.processEvents()
            result = detector._param_recognizer.recognize_from_image(image)
            boxes = detector._run_detection(image, image, {})
            if not (result.success and result.params.get('timestamp') and boxes):
                raise RuntimeError("样例图片 OCR 或船舶检测未通过")
            if window.db_manager is not db_manager or window.tab_widget.count() != 8:
                raise RuntimeError("主窗口或数据库初始化不完整")
            from UI.chart_diagnostics import check_charts
            check_charts(app)
            segmenter = detector._ensure_segmenter()
            if segmenter is None or not segmenter.is_available:
                raise RuntimeError("分割模型无法加载")
            segmentation = segmenter.segment(image, boxes[0]['bbox'])
            if segmenter.last_error:
                raise RuntimeError(f"分割推理失败: {segmenter.last_error}")
            print(f"分割权重={segmenter.mask_model_path} 实际方法={segmentation.method}")
            if segmentation.method in ('bbox_fallback', 'grabcut_edge', 'fallback'):
                raise RuntimeError("自检样图未获得有效的模型分割结果")
            print(f"SMOKE PASS ships={len(boxes)} timestamp={result.params['timestamp']}")
            window.close()
            return
        sys.exit(app.exec_())

    except Exception as e:
        print(f"错误：检测器初始化失败 - {e}")
        import traceback
        traceback.print_exc()
        startup_error(f"初始化失败: {e}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
