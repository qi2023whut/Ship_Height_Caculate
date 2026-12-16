import os
import sys
import ctypes

# 强化版运行时补丁
if getattr(sys, 'frozen', False):
    basedir = sys._MEIPASS
    # 无控制台的包内 sys.stderr/stdout 可能为 None，推理库仍会写日志。
    if sys.stdout is None or sys.stderr is None:
        if '--smoke-test' in sys.argv or '--chart-smoke-test' in sys.argv:
            log = os.path.join(os.path.dirname(sys.executable), 'smoke-test.log')
        else:
            log = os.devnull
        sys.stdout = sys.stderr = open(log, 'w', encoding='utf-8', buffering=1)
    torch_dir = os.path.join(basedir, 'torch')
    torch_lib = os.path.join(torch_dir, 'lib')
    
    # 1. 添加所有可能的 DLL 目录
    extra_dll_dirs = [
        torch_dir,
        torch_lib,
        os.path.join(basedir, 'numpy.libs'),
        os.path.join(basedir, 'scipy.libs'),
        os.path.join(basedir, 'Shapely.libs'),
        os.path.join(basedir, 'opencv_python.libs'),
        os.path.join(basedir, 'torchvision.libs'),
        os.path.join(basedir, 'onnxruntime'),
        os.path.join(basedir, 'cv2'),
    ]

    _dll_directory_handles = []
    for p in extra_dll_dirs:
        if os.path.exists(p):
            if hasattr(os, 'add_dll_directory'):
                try:
                    _dll_directory_handles.append(os.add_dll_directory(p))
                except:
                    pass
            os.environ['PATH'] = p + os.pathsep + os.environ.get('PATH', '')

    # 2. 尝试预加载核心 DLL，防止静默失败
    # 这能强制弹出具体的错误信息，而不是报 AttributeError
    preload_dlls = [] if '--chart-smoke-test' in sys.argv else [
        'c10.dll', 'torch_cpu.dll', 'libiomp5md.dll']
    for dll in preload_dlls:
        for p in [torch_dir, torch_lib]:
            dll_path = os.path.join(p, dll)
            if os.path.exists(dll_path):
                try:
                    ctypes.WinDLL(dll_path)
                    print(f"[RTHook] Preloaded {dll}")
                    break
                except Exception as e:
                    print(f"[RTHook] Failed to preload {dll} from {p}: {e}")
