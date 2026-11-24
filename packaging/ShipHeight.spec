# -*- mode: python ; coding: utf-8 -*-

import importlib.util
import os
import sys

from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.utils.hooks import collect_submodules, copy_metadata


project_root = os.path.abspath(".")

# 该 spec 位于 packaging/ 下时，项目根目录为其上级目录。
_spec_ref = globals().get("SPECPATH") or globals().get("__file__") or "."
_spec_dir = os.path.dirname(os.path.abspath(_spec_ref))
if os.path.isdir(os.path.join(os.path.dirname(_spec_dir), "Core")):
    project_root = os.path.dirname(_spec_dir)

datas = []
binaries = []
hiddenimports = [
    "PyQt5.QtCore",
    "PyQt5.QtGui",
    "PyQt5.QtWidgets",
    "glob",
    "abc",
    "argparse",
    "ast",
    "base64",
    "binascii",
    "bisect",
    "calendar",
    "configparser",
    "ctypes",
    "ctypes.util",
    "csv",
    "datetime",
    "decimal",
    "email",
    "email.message",
    "email.parser",
    "email.utils",
    "importlib",
    "importlib.metadata",
    "importlib.resources",
    "importlib.util",
    "inspect",
    "io",
    "locale",
    "math",
    "mimetypes",
    "platform",
    "pprint",
    "selectors",
    "socket",
    "ssl",
    "stat",
    "string",
    "textwrap",
    "threading",
    "time",
    "timeit",
    "token",
    "tokenize",
    "typing",
    "types",
    "urllib",
    "urllib.parse",
    "urllib.request",
    "collections",
    "contextlib",
    "dataclasses",
    "enum",
    "functools",
    "itertools",
    "logging",
    "operator",
    "pathlib",
    "pickle",
    "queue",
    "random",
    "re",
    "shutil",
    "subprocess",
    "tempfile",
    "traceback",
    "uuid",
    "warnings",
    "weakref",
    "xml",
    "xml.etree.ElementTree",
    "zipfile",
    "zlib",
    "json",
    "copy",
    "numbers",
    "multiprocessing",
    "pkgutil",
    "site",
    "sysconfig",
]

stdlib_excludes = {
    "curses",
    "distutils",
    "ensurepip",
    "idlelib",
    "lib2to3",
    "msilib",
    "pydoc",
    "pydoc_data",
    "test",
    "tkinter",
    "turtle",
    "venv",
}
hiddenimports += sorted(
    name
    for name in getattr(sys, "stdlib_module_names", set())
    if not name.startswith("_") and name not in stdlib_excludes
)

for std_pkg in [
    "asyncio",
    "collections",
    "concurrent",
    "ctypes",
    "email",
    "html",
    "http",
    "importlib",
    "json",
    "logging",
    "multiprocessing",
    "sqlite3",
    "unittest",
    "urllib",
    "wsgiref",
    "xml",
    "xmlrpc",
]:
    hiddenimports += collect_submodules(std_pkg)


def add_path(src_path, dest_dir):
    if os.path.exists(src_path):
        datas.append((src_path, dest_dir))
        print(f"[spec] add: {src_path} -> {dest_dir}")
    else:
        print(f"[spec] skip missing: {src_path}")


def add_file(src_path, dest_dir="."):
    if os.path.isfile(src_path):
        add_path(src_path, dest_dir)


def add_dir(src_path, dest_dir):
    if os.path.isdir(src_path):
        add_path(src_path, dest_dir)


def add_import_package(name, dest_name=None):
    spec = importlib.util.find_spec(name)
    if spec is None:
        print(f"[spec] package not found: {name}")
        return

    target = dest_name or name.split(".")[0]
    locations = list(spec.submodule_search_locations or [])
    if locations:
        add_dir(locations[0], target)
    elif spec.origin and os.path.isfile(spec.origin):
        add_file(spec.origin, ".")


def add_site_dir(dirname):
    for base in [os.path.dirname(os.path.dirname(importlib.util.find_spec("torch").origin))]:
        path = os.path.join(base, dirname)
        if os.path.exists(path):
            add_path(path, dirname)


# Project runtime resources.
add_file(os.path.join(project_root, "best.pt"), ".")
add_file(os.path.join(project_root, "yolo11n.pt"), ".")
add_file(os.path.join(project_root, "PaddleOCR.yaml"), ".")
add_dir(os.path.join(project_root, "assets"), "assets")
add_dir(os.path.join(project_root, "configs"), "configs")


# Heavy packages are copied as runtime packages instead of being deeply analyzed.
for pkg in [
    "torch",
    "torchgen",
    "torchvision",
    "ultralytics",
    "ultralytics_thop",
    "cv2",
    "numpy",
    "scipy",
    "shapely",
    "onnxruntime",
    "rapidocr_onnxruntime",
    "PIL",
    "matplotlib",
    "pyparsing",
    "cycler",
    "contourpy",
    "fontTools",
    "kiwisolver",
    "dateutil",
    "pyclipper",
    "psutil",
    "lap",
    "yaml",
    "requests",
    "urllib3",
    "charset_normalizer",
    "certifi",
    "idna",
    "tqdm",
    "polars",
    "typing_extensions",
    "filelock",
    "sympy",
    "mpmath",
    "networkx",
    "jinja2",
    "fsspec",
    "packaging",
    "flatbuffers",
    "google",
    "protobuf",
    "six",
    "openpyxl",
    "et_xmlfile",
    "qt_material",
]:
    add_import_package(pkg)

for dirname in [
    "numpy.libs",
    "scipy.libs",
    "Shapely.libs",
    "opencv_python.libs",
    "torchvision.libs",
]:
    add_site_dir(dirname)

for meta_pkg in [
    "torch",
    "torchvision",
    "ultralytics",
    "ultralytics-thop",
    "numpy",
    "scipy",
    "opencv-python",
    "onnxruntime",
    "rapidocr-onnxruntime",
    "shapely",
    "Pillow",
    "matplotlib",
    "pyclipper",
    "psutil",
    "lap",
    "PyYAML",
    "requests",
    "tqdm",
    "polars",
    "openpyxl",
    "qt-material",
]:
    try:
        datas += copy_metadata(meta_pkg)
        print(f"[spec] metadata: {meta_pkg}")
    except Exception as exc:
        print(f"[spec] metadata skipped: {meta_pkg} | {exc}")


a = Analysis(
    [os.path.join(project_root, "run_app.py")],
    pathex=[project_root],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[os.path.join(project_root, "packaging", "rthook_torch.py")],
    excludes=[
        "torch",
        "torchvision",
        "ultralytics",
        "ultralytics_thop",
        "cv2",
        "numpy",
        "scipy",
        "shapely",
        "onnxruntime",
        "rapidocr_onnxruntime",
        "PIL",
        "matplotlib",
        "pyclipper",
        "psutil",
        "lap",
        "yaml",
        "paddle",
        "paddleocr",
        "paddlex",
        "tensorflow",
        "sklearn",
        "numba",
        "llvmlite",
        "soundfile",
        "tkinter",
        "notebook",
        "jupyter",
        "tensorboard",
        "pytest",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ShipHeight",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=os.path.join(project_root, "assets", "icon.ico")
    if os.path.exists(os.path.join(project_root, "assets", "icon.ico"))
    else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ShipHeight",
)
