# training/dataset_utils.py
"""
数据集配置解析工具（公共库，不是脚本）

作用：
    ultralytics 解析 YAML 里的相对 path 时，基准不是 YAML 所在目录，
    「在项目根跑」和「在 training/ 下跑」结果会不一样。

    本模块把 data_cfg/*.yaml 统一解析成绝对路径，并落盘一份 .resolved.yaml，
    训练 / 验证脚本都通过它拿到稳定的 train/val/test 目录。

约定：
    data_cfg/*.yaml 中的 path 相对该 YAML 所在目录解析；
    数据本体放在项目根的 data/ 内（不入 git，见 .gitignore）。
"""
from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_YAML = PROJECT_ROOT / "data_cfg" / "roboflow_ships_data.yaml"

CLONE_DIR = PROJECT_ROOT / "ultralytics-8.3.163"   # ultralytics 源码 + 训练输出
RESOLVED_DIR = CLONE_DIR / "runs" / "_resolved"     # 绝对路径版 yaml 的落盘位置


def resolve_data_yaml(data: str | Path) -> Path:
    """把 --data 参数解析为绝对存在的 YAML 路径"""
    path = Path(data)
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path          # 优先按「相对项目根」解析
        path = candidate if candidate.exists() else path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"数据集配置不存在：{path}")
    return path


def _dataset_root(yaml_path: Path, cfg: Dict[str, Any]) -> Path:
    """确定数据集根目录：写了 path 就相对 YAML 目录解析，否则以 YAML 目录为根"""
    raw = cfg.get("path")
    if not raw:
        return yaml_path.parent
    root = Path(raw)
    return root if root.is_absolute() else (yaml_path.parent / root).resolve()


def load_dataset_config(data: str | Path) -> Dict[str, Any]:
    """读取数据 YAML，返回路径全部为绝对路径的配置"""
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
    """生成一份 path 为绝对路径的数据 YAML，返回其路径（ultralytics 只吃 YAML 文件）"""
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
    for key in ("train", "val", "test"):          # 能相对 root 的写成相对路径
        value = config.get(key)
        if value is None:
            continue
        try:
            payload[key] = value.relative_to(config["root"]).as_posix()
        except ValueError:
            payload[key] = str(value)

    out.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return out
