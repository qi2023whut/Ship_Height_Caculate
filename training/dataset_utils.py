# training/dataset_utils.py
"""
数据集配置解析工具
==================

作用：
    ultralytics 读取数据 YAML 时，相对路径是相对 **当前工作目录** 解析的，
    这会导致「在项目根目录跑和在 training/ 下跑结果不一样」的诡异问题。

    本模块把数据 YAML 统一解析成绝对路径，并生成一份「已解析」的临时 YAML，
    训练 / 验证脚本都通过它拿到稳定的 train/val/test 目录。

约定：
    data_cfg/*.yaml 中的 path 字段，相对本 YAML 所在目录解析；
    数据本体放在项目根目录的 data/ 内（不入 git，见 .gitignore）。
"""
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_YAML = PROJECT_ROOT / "data_cfg" / "our_ships_data.yaml"

# ultralytics 仓库目录：库源码 + 数据集 + 训练输出都放在这里
CLONE_DIR = PROJECT_ROOT / "ultralytics-8.3.163"
RESOLVED_DIR = CLONE_DIR / "runs" / "_resolved"


def resolve_data_yaml(data: str | Path) -> Path:
    """把 --data 参数解析为绝对存在的 YAML 路径"""
    path = Path(data)
    if not path.is_absolute():
        # 优先按「相对项目根」解析，找不到再按「相对当前目录」解析
        candidate = PROJECT_ROOT / path
        path = candidate if candidate.exists() else path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"数据集配置不存在：{path}")
    return path


def _dataset_root(yaml_path: Path, cfg: Dict[str, Any]) -> Path:
    """确定数据集根目录"""
    raw = cfg.get("path")
    if raw:
        root = Path(raw)
        if root.is_absolute():
            return root
        # 相对 YAML 所在目录
        return (yaml_path.parent / root).resolve()
    # 未写 path，则以 YAML 所在目录为根
    return yaml_path.parent


def load_dataset_config(data: str | Path) -> Dict[str, Any]:
    """
    读取数据 YAML，返回解析后的绝对路径配置。

    返回:
        {
            "yaml": 数据 YAML 绝对路径,
            "root": 数据集根目录,
            "train": 训练图像目录,
            "val":   验证图像目录,
            "test":  测试图像目录(可为空),
            "names": {类别 id: 类别名},
            "nc":    类别数,
        }
    """
    yaml_path = resolve_data_yaml(data)
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}

    root = _dataset_root(yaml_path, cfg)
    if not root.exists():
        raise FileNotFoundError(
            f"数据集根目录不存在：{root}\n"
            f"请检查 {yaml_path} 中的 path 字段，或先准备好 data/ 下的数据集目录。"
        )

    def _split(key: str) -> Path | None:
        value = cfg.get(key)
        if not value:
            return None
        if isinstance(value, list):
            value = value[0]
        p = Path(value)
        return p if p.is_absolute() else (root / p).resolve()

    names = cfg.get("names") or {}
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}

    return {
        "yaml": yaml_path,
        "root": root,
        "train": _split("train"),
        "val": _split("val") or _split("validation"),
        "test": _split("test"),
        "names": names,
        "nc": int(cfg.get("nc") or len(names) or 1),
    }


def write_resolved_yaml(config: Dict[str, Any]) -> Path:
    """
    生成一份 path 为绝对路径的数据 YAML，返回其路径。

    ultralytics 的 check_det_dataset() 只能吃 YAML 文件，
    所以把绝对化后的配置落盘一份，避免相对路径受 CWD 影响。
    """
    RESOLVED_DIR.mkdir(parents=True, exist_ok=True)
    out = RESOLVED_DIR / (config["yaml"].stem + ".resolved.yaml")

    payload = {
        "path": str(config["root"]),
        "train": "",
        "val": "",
        "test": "",
        "nc": config["nc"],
        "names": {int(k): v for k, v in config["names"].items()},
    }
    # 划分目录：能相对 root 的写成相对路径，否则保留绝对路径
    for key in ("train", "val", "test"):
        value = config.get(key)
        if value is None:
            continue
        try:
            payload[key] = value.relative_to(config["root"]).as_posix()
        except ValueError:
            payload[key] = str(value)

    out.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return out


def summarize(config: Dict[str, Any]) -> str:
    """生成一段人类可读的数据集摘要"""
    lines = [f"数据 YAML : {config['yaml']}", f"数据根目录: {config['root']}"]
    for key, label in (("train", "训练集"), ("val", "验证集"), ("test", "测试集")):
        path = config.get(key)
        if path:
            count = len(list(path.glob("*"))) if path.exists() else 0
            lines.append(f"{label}    : {path}  ({count} 个文件)")
    lines.append(f"类别      : {config['nc']} 类 {list(config['names'].values())}")
    return "\n".join(lines)
