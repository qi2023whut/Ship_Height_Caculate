# run_app.py
import sys
import os
from Core.detector import ShipDetector
from UI.main_window import create_main_window
from Core.database_manager import DatabaseManager
from Core.app_paths import find_model_file
from UI.progress_window import ProgressWindow
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt


def get_model_path():
    """
    获取模型文件路径
    优先级：
    1. 项目目录下的 best.pt（训练脚本训练结束后自动回拷到这里）
    2. 训练输出目录中最新的 best.pt（ultralytics-8.3.163/runs/detect/*/weights/best.pt）
    3. 预训练模型：yolo11n.pt
    """
    project_root = os.path.dirname(os.path.abspath(__file__))

    # 1. 项目目录下的 best.pt
    best_pt_path = find_model_file('best.pt')
    if best_pt_path and os.path.exists(best_pt_path):
        return best_pt_path

    # 2. 训练产物中最新的 best.pt（按修改时间倒序）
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

    # 3. 使用预训练模型
    pretrained_path = find_model_file('yolo11n.pt')
    if pretrained_path and os.path.exists(pretrained_path):
        return pretrained_path

    return None


def main():
    """主函数"""
    print("智测千帆——基于视觉感知的船舶水上高度测量软件 V1.0 启动...")

    app = QApplication(sys.argv)
    
    # 1. 显示进度窗口
    progress_win = ProgressWindow()
    progress_win.show()
    app.processEvents()

    # 获取模型路径
    model_path = get_model_path()
    if model_path is None:
        progress_win.update_status(0, "错误：未找到模型文件！")
        return

    # 2. 初始化数据库
    progress_win.update_status(10, "正在初始化数据库...")
    try:
        db_manager = DatabaseManager()
        db_manager.upgrade_database()
        progress_win.update_status(20, "数据库初始化完成")
    except Exception as e:
        print(f"数据库初始化失败: {e}")

    # 3. 初始化检测器 (这里会通过回调更新进度)
    print(f"正在加载模型: {model_path}")
    try:
        detector = ShipDetector(
            model_path=model_path,
            class_id=0,
            min_confidence=0.3,
            min_ship_area=100,
            use_error_correction=True,
            use_optical_flow=True,  # ✅ 启用光流法水线检测
            use_image_enhancement=False,
            use_super_resolution=False,
            load_progress_callback=progress_win.update_status
        )

        progress_win.update_status(95, "正在启动主界面...")
        
        # 4. 创建并显示主窗口
        app_dummy, window = create_main_window(detector)
        window.show()

        # 5. 关闭进度窗口
        progress_win.close()
        
        print("\n系统已就绪，请在界面中打开图片或视频开始检测")
        sys.exit(app.exec_())

    except Exception as e:
        print(f"错误：检测器初始化失败 - {e}")
        import traceback
        traceback.print_exc()
        progress_win.update_status(100, f"初始化失败: {e}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
