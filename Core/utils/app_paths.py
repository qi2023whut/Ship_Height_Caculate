# Core/utils/app_paths.py
"""
路径解析工具

统一回答三个问题：

* **程序根目录在哪**（源码态＝仓库根，打包态＝exe 所在目录）；
* **只读资源在哪**（打包态＝PyInstaller 解包目录 ``sys._MEIPASS``）；
* **用户可写数据在哪**（项目内 ``DataBase/`` 目录）。

用户数据（偏好设置、预警配置）原先落在 ``%APPDATA%/ShipHeight``（C 盘），
与"其它路径都跟项目走"的约定不一致，现已改为 ``DataBase/user/``，
旧位置由 :func:`migrate_legacy_user_data` 一次性搬迁。

放在 ``Core/utils/`` 下而不是 ``Core/`` 根目录，是为了和算法子包分开——
这里只有路径/文件相关的通用逻辑，不含任何测量算法。
"""
import os
import shutil
import sys
from typing import Optional


APP_NAME = "ShipHeight"

#: 数据库文件名（设置页里填目录时，落到该目录下的这个文件名）
DEFAULT_DB_FILENAME = "ship_measurements.db"

#: 项目内数据根目录名 —— 数据库 / 日志 / 导出 默认都落在这里
#:
#: 需求："把存储有关的路径都放在项目中"。于是新建 ``DataBase/`` 目录，
#: 源码态是 ``<仓库根>/DataBase/``，打包态是 ``<exe 同级>/DataBase/``。
#: 用户在设置页改了路径之后仍然以用户填的为准，这里只是默认值。
DEFAULT_STORAGE_DIRNAME = "DataBase"


# ---------------------------------------------------------------------------
# 运行时路径覆盖（设置页可改）
# ---------------------------------------------------------------------------
#
# 交付给企业时，"数据存在哪儿"必须是**可配置**的：
# 有的客户要求数据库放在 D 盘而不是系统盘，有的甲方要求日志单独归档。
# 这些路径原先是写死的常量，改一处就得改代码 —— 这里改成"默认值 + 可覆盖"：
#
#   * 默认值仍然是 %APPDATA%/ShipHeight 下的固定位置（开箱即用）；
#   * 设置页改过之后写入 preferences.json，启动时由 :func:`apply_path_overrides`
#     灌回来，之后所有取路径的地方都跟着变。
#
# 注意：**用户数据根目录本身不覆盖** —— preferences.json 就放在那里，
# 覆盖它会导致"设置改了之后找不到自己的设置"。
_PATH_OVERRIDES: dict = {
    'db_path': '',      # 数据库文件（.db）
    'logs_dir': '',     # 日志目录
    'export_dir': '',   # 导出目录（CSV / 报告）
}


def set_path_overrides(db_path: str = '', logs_dir: str = '',
                       export_dir: str = '') -> dict:
    """
    设置运行时路径覆盖

    :param db_path: 数据库文件完整路径；空表示用默认
    :param logs_dir: 日志目录；空表示用默认
    :param export_dir: 导出目录；空表示用默认
    :return: 生效后的覆盖表
    """
    _PATH_OVERRIDES['db_path'] = str(db_path or '').strip()
    _PATH_OVERRIDES['logs_dir'] = str(logs_dir or '').strip()
    _PATH_OVERRIDES['export_dir'] = str(export_dir or '').strip()
    return dict(_PATH_OVERRIDES)


def get_path_overrides() -> dict:
    """当前生效的路径覆盖表（副本）"""
    return dict(_PATH_OVERRIDES)


def apply_path_overrides(overrides: dict) -> dict:
    """
    从偏好字典批量应用路径覆盖

    :param overrides: 形如 ``{'db_path': ..., 'logs_dir': ..., 'export_dir': ...}``
    :return: 生效后的覆盖表
    """
    data = overrides if isinstance(overrides, dict) else {}
    return set_path_overrides(
        db_path=data.get('db_path', ''),
        logs_dir=data.get('logs_dir', ''),
        export_dir=data.get('export_dir', ''),
    )


def get_bundle_root() -> str:
    """
    程序根目录

    * 打包态（PyInstaller）：exe 所在目录；
    * 源码态：仓库根目录（本文件在 ``Core/utils/`` 下，故上溯三级）。
    """
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    # Core/utils/app_paths.py → Core/utils → Core → 仓库根
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_resource_root() -> str:
    if hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return get_bundle_root()


def get_legacy_user_data_root() -> str:
    """**旧版**用户数据目录（``%APPDATA%/ShipHeight``）

    只给一次性迁移用：新版本不再往这里写。
    """
    appdata = os.environ.get("APPDATA")
    if appdata:
        return os.path.join(appdata, APP_NAME)
    return os.path.join(os.path.expanduser("~"), f".{APP_NAME}")


def get_user_data_root() -> str:
    """
    用户数据目录 —— ``<项目根>/DataBase/user``

    * 源码态：``<仓库根>/DataBase/user/``
    * 打包态：``<exe 同级>/DataBase/user/``

    交付需求"用户数据不默认保存在 C 盘，放在项目中，与其他路径一致"：
    以前落在 ``%APPDATA%/ShipHeight``（C 盘），和数据库 / 日志 / 导出
    这些项目内路径不一致 —— 换机器要单独拷一个隐藏目录。
    现在统一挂在项目内的 ``DataBase/user/`` 下。

    这个目录**不参与** :data:`_PATH_OVERRIDES` 覆盖：覆盖它会导致
    "设置改了之后找不到自己的设置"。可以覆盖的仍然只有
    ``db_path`` / ``logs_dir`` / ``export_dir`` 三项。
    """
    return ensure_dir(os.path.join(get_storage_root(), "user"))


def migrate_legacy_user_data() -> list:
    """
    把旧版 ``%APPDATA%/ShipHeight`` 下的用户数据搬进项目内

    只搬**文件**（``preferences.json`` / ``bridge_alert_config.json`` 等），
    目标位置已有同名文件时**不覆盖**（用户改过的新文件优先）。
    旧目录搬空后会被删掉。

    :return: 被搬走的文件名列表（没搬成时为空）
    """
    legacy = get_legacy_user_data_root()
    if not legacy or not os.path.isdir(legacy):
        return []
    try:
        if os.path.normcase(os.path.abspath(legacy)) == os.path.normcase(
                os.path.abspath(get_user_data_root())):
            return []
    except Exception:
        pass

    moved = []
    target_dir = get_user_data_root()
    try:
        entries = [n for n in os.listdir(legacy)
                   if os.path.isfile(os.path.join(legacy, n))]
    except OSError:
        return []

    for name in entries:
        src = os.path.join(legacy, name)
        dst = os.path.join(target_dir, name)
        if os.path.exists(dst):
            continue
        try:
            shutil.copy2(src, dst)
            moved.append(name)
        except OSError as exc:
            print(f"[路径] 迁移用户数据失败 {name}: {exc}")

    # 搬空了就把旧目录清掉，避免下次启动又来搬一遍
    if moved:
        try:
            if not os.listdir(legacy):
                shutil.rmtree(legacy, ignore_errors=True)
        except OSError:
            pass
        print(f"[路径] 用户数据已从 {legacy} 搬到 {target_dir}"
              f"（{len(moved)} 个文件）")
    return moved


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def get_storage_root() -> str:
    """
    项目内的数据根目录 —— ``<项目根>/DataBase``

    * 源码态：``<仓库根>/DataBase/``
    * 打包态：``<exe 同级>/DataBase/``

    目录不存在时会被自动创建。设置页里改过路径后，
    数据库 / 日志 / 导出都以用户填的为准，本函数只管默认值。
    """
    return ensure_dir(os.path.join(get_bundle_root(), DEFAULT_STORAGE_DIRNAME))


def get_logs_dir() -> str:
    """日志目录（设置页可覆盖）"""
    override = _PATH_OVERRIDES.get('logs_dir') or ''
    if override:
        return ensure_dir(override)
    return ensure_dir(os.path.join(get_storage_root(), "logs"))


def get_data_dir() -> str:
    """数据库目录（设置页可覆盖）"""
    override = _PATH_OVERRIDES.get('db_path') or ''
    if override and not os.path.splitext(override)[1]:
        return ensure_dir(os.path.abspath(override))
    return ensure_dir(os.path.join(get_storage_root(), "data"))


def get_ais_dir() -> str:
    """
    AIS 数据目录（手动导入 CSV 的默认落点）

    AIS 文件**不预置任何样例**，必须由用户手动导入；这里只提供一个
    便利的存放位置，方便用户把导出的 AIS CSV 统一放进来再选。
    """
    return ensure_dir(os.path.join(get_storage_root(), "ais"))


def get_database_path() -> str:
    """数据库文件路径（设置页可覆盖）"""
    override = _PATH_OVERRIDES.get('db_path') or ''
    if override:
        # 覆盖路径可能带目录名，也可能只给文件名；两种都支持
        if os.path.splitext(override)[1]:
            directory = os.path.dirname(os.path.abspath(override))
            if directory:
                ensure_dir(directory)
            return os.path.abspath(override)
        return os.path.join(ensure_dir(override), DEFAULT_DB_FILENAME)
    return os.path.join(get_data_dir(), DEFAULT_DB_FILENAME)


def get_export_dir() -> str:
    """导出目录（设置页可覆盖）"""
    override = _PATH_OVERRIDES.get('export_dir') or ''
    if override:
        return ensure_dir(override)
    return ensure_dir(os.path.join(get_storage_root(), "exports"))


def get_debug_log_path(filename: str = "debug_detector.log") -> str:
    return os.path.join(get_logs_dir(), filename)


def display_path(path: str) -> str:
    """把路径转成**适合给人看的**形式：项目内的用相对路径，项目外的用绝对路径

    交付反馈："路径的提示不太好，例如别人的电脑上没有 F 盘呢，
    但是他们一定有这个项目，所有跟着项目走。"

    也就是说，界面上写死 ``F:\\Ship_Height_Caculate_CODE\\...`` 这种路径
    是没有意义的 —— 换一个盘符、换一个用户名就不对了。这里把**项目内**
    的路径统一显示成 ``DataBase/data/ship_measurements.db`` 这样的相对
    形式（用户一眼能看出它在项目的哪个位置），只有**项目外**的路径
    （用户在设置页自己指定的目录）才显示绝对路径。

    :param path: 绝对路径
    :return: 显示用的路径文本
    """
    if not path:
        return ''
    try:
        root = os.path.normcase(os.path.abspath(get_bundle_root()))
        full = os.path.normcase(os.path.abspath(path))
        if full == root:
            return '.'
        if full.startswith(root + os.sep):
            return os.path.relpath(os.path.abspath(path), root)
    except Exception:
        pass
    return str(path)


def resolve_resource_path(*parts: str) -> str:
    return os.path.join(get_resource_root(), *parts)


def find_model_file(filename: str) -> Optional[str]:
    candidates = [
        os.path.join(get_bundle_root(), filename),
        resolve_resource_path(filename),
        os.path.join(get_models_dir(), filename),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


#: 权重文件扩展名
MODEL_SUFFIXES = (".pt", ".pth", ".onnx")


def get_models_dir() -> str:
    """
    权重存放目录（项目约定：所有检测模型放在 ``models/`` 下）

    打包后是 exe 同级的 ``models/``，源码态是仓库根下的 ``models/``。
    目录不存在时返回预期路径（由调用方决定是否创建）。
    """
    return os.path.join(get_bundle_root(), "models")


def get_model_search_dirs() -> list:
    """
    权重搜索目录列表（按优先级）

    * 源码态：仓库根下的 ``models/``；
    * 打包态：exe 同级的 ``models/``（用户可替换权重），其次是
      PyInstaller 解包目录下的 ``models/``（随包分发的权重）。

    :return: 绝对路径列表（已存在的目录在前）
    """
    candidates = [
        os.path.join(get_bundle_root(), "models"),
        os.path.join(get_resource_root(), "models"),
    ]

    # 去重且保持顺序
    seen = set()
    ordered = []
    for path in candidates:
        real = os.path.normcase(os.path.abspath(path))
        if real in seen:
            continue
        seen.add(real)
        ordered.append(path)

    existing = [p for p in ordered if os.path.isdir(p)]
    missing = [p for p in ordered if not os.path.isdir(p)]
    return existing + missing


def is_segmentation_weight(name: str) -> bool:
    """
    判断一个权重文件名是否为**分割**模型

    约定：文件名以 ``-seg`` 结尾（如 ``yolo11n-seg.pt``）即为分割模型。
    分割模型不能放进检测模型下拉框 —— 检测链路按 ``classes=[class_id]``
    过滤，YOLO11-seg 的类别编号与检测模型不同，选错会直接检不出船。

    :param name: 权重文件名
    :return: True 表示是分割权重
    """
    low = os.path.basename(str(name)).lower()
    return low.endswith("-seg.pt") or low.endswith("-seg.pth") or low.endswith("-seg.onnx")


def list_model_files() -> list:
    """
    列出可供界面选择的**检测**模型权重

    扫描 ``models/`` 目录下的权重文件；若该目录为空，再回退到项目根目录下的
    训练产物（例如训练脚本回拷的 ``best.pt`` / ``20260514best.bag.pt``）。

    排序规则：

    1. ``models/`` 下的权重优先；
    2. 同一目录内 ``best.pt`` 排在最前（它通常是自训练模型），其余按文件名排序；
    3. **分割权重（``*-seg.*``）不在此列表内** —— 见 :func:`list_segmentation_model_files`。

    :return: ``[(文件名, 绝对路径), ...]``
    """
    found = []

    for models_dir in get_model_search_dirs():
        if not os.path.isdir(models_dir):
            continue
        for name in sorted(os.listdir(models_dir)):
            if name.lower().endswith(MODEL_SUFFIXES) and not is_segmentation_weight(name):
                item = (name, os.path.join(models_dir, name))
                if item not in found:
                    found.append(item)

    # best.pt 优先
    found.sort(key=lambda item: (0 if os.path.basename(item[0]).lower() == "best.pt" else 1,
                                 item[0].lower()))

    if found:
        return found

    # 回退：项目根目录下的训练产物
    root = get_bundle_root()
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            if (name.lower().endswith(MODEL_SUFFIXES)
                    and not name.lower().startswith("yolo")
                    and not is_segmentation_weight(name)):
                found.append((name, os.path.join(root, name)))
        found.sort(key=lambda item: (0 if os.path.basename(item[0]).lower() == "best.pt" else 1,
                                     item[0].lower()))
    return found


def list_segmentation_model_files() -> list:
    """
    列出可供界面选择的**分割**模型权重

    只收录 ``*-seg.*`` 命名的权重（如 ``yolo11n-seg.pt``）。
    仓库里已经带了 COCO 预训练的 ``models/yolo11n-seg.pt``，
    用户不训练也能直接用来做船舶分割、定位上下边缘。

    :return: ``[(文件名, 绝对路径), ...]``
    """
    found = []

    for models_dir in get_model_search_dirs():
        if not os.path.isdir(models_dir):
            continue
        for name in sorted(os.listdir(models_dir)):
            if name.lower().endswith(MODEL_SUFFIXES) and is_segmentation_weight(name):
                item = (name, os.path.join(models_dir, name))
                if item not in found:
                    found.append(item)

    if found:
        return found

    # 回退：项目根目录下的训练产物
    root = get_bundle_root()
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            if name.lower().endswith(MODEL_SUFFIXES) and is_segmentation_weight(name):
                found.append((name, os.path.join(root, name)))
    return found
