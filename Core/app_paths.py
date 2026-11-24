import os
import sys
from typing import Optional


APP_NAME = "ShipHeight"


def get_bundle_root() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_resource_root() -> str:
    if hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return get_bundle_root()


def get_user_data_root() -> str:
    appdata = os.environ.get("APPDATA")
    if appdata:
        root = os.path.join(appdata, APP_NAME)
    else:
        root = os.path.join(os.path.expanduser("~"), f".{APP_NAME}")
    os.makedirs(root, exist_ok=True)
    return root


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_logs_dir() -> str:
    return ensure_dir(os.path.join(get_user_data_root(), "logs"))


def get_data_dir() -> str:
    return ensure_dir(os.path.join(get_user_data_root(), "data"))


def get_database_path() -> str:
    return os.path.join(get_data_dir(), "ship_measurements.db")


def get_debug_log_path(filename: str = "debug_detector.log") -> str:
    return os.path.join(get_logs_dir(), filename)


def resolve_resource_path(*parts: str) -> str:
    return os.path.join(get_resource_root(), *parts)


def find_model_file(filename: str) -> Optional[str]:
    candidates = [
        os.path.join(get_bundle_root(), filename),
        resolve_resource_path(filename),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), filename),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None
