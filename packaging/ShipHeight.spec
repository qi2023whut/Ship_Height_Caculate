# -*- mode: python ; coding: utf-8 -*-

import ast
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
    # Matplotlib 3.11 imports QtSvg in qt_compat.  Matplotlib is copied
    # below rather than analyzed, so PyInstaller cannot discover this edge.
    "PyQt5.QtSvg",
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

# Preserve public lazy exports in the frozen application. Their targets are
# declared as data in __init__, so static import analysis cannot see them.
for package in ("Core", "Core.measurement", "Core.utils"):
    init_path = os.path.join(project_root, *package.split('.'), '__init__.py')
    with open(init_path, encoding='utf-8') as stream:
        tree = ast.parse(stream.read())
    for node in tree.body:
        if (isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == '_EXPORT_MODULES'
                for target in node.targets)):
            hiddenimports += [importlib.util.resolve_name(module, package)
                              for module in ast.literal_eval(node.value)]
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
#
# 说明：模型权重统一放在项目根的 models/ 下（检测与分割权重都在那里），
# Core/utils/app_paths.py 的 get_model_search_dirs() 会同时搜索
#   1) exe 同级的 models/（用户可替换）
#   2) PyInstaller 解包目录下的 models/（随包分发）
# 所以这里直接把整个 models/ 目录作为 datas 打进包里。
add_dir(os.path.join(project_root, "models"), "models")
# OCR 的 ONNX 权重在 assets/ocr_models/onnx/ 下，上面整目录 add_dir("assets") 已经带进去了。
add_dir(os.path.join(project_root, "assets"), "assets")


# Heavy packages are copied as runtime packages instead of being deeply analyzed.
for pkg in [
    "torch",
    "torchgen",
    "pypylon",
    "serial",
    "ruamel",
    "markupsafe",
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
    "mpl_toolkits",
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
]:
    try:
        datas += copy_metadata(meta_pkg)
        print(f"[spec] metadata: {meta_pkg}")
    except Exception as exc:
        print(f"[spec] metadata skipped: {meta_pkg} | {exc}")


a = Analysis(
    [os.path.join(project_root, "Core", "main", "main.py")],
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
        "pypylon",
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
