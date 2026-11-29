# tests/conftest.py
"""
pytest 全局配置：把项目根目录加入 sys.path，
这样测试可以直接 `from Core.camera.params_parser import ...`。
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
