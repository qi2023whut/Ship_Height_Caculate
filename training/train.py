# training/train.py
"""
YOLO11 船舶检测模型训练
======================

怎么跑：
    1) 在 VSCode 里直接运行本文件（右上角 ▷）；
    2) 或在项目根目录用命令行：python training/train.py

改参数：
    直接改下面「训练参数」区里的常量再运行；命令行参数会覆盖它们。

训练产物：
    ultralytics-8.3.163/runs/detect/<name>/weights/best.pt   最佳权重
    ultralytics-8.3.163/runs/detect/<name>/weights/last.pt   最后一轮权重
    ultralytics-8.3.163/runs/detect/<name>/results.csv        每轮指标
    训练结束后 best.pt 会自动复制到 models/ 目录，供主程序 Core/main/main.py 直接使用
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# ===== 路径 =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent        # 项目根目录
CLONE_DIR = PROJECT_ROOT / "ultralytics-8.3.163"              # 仓库里的 ultralytics 源码，训练输出也放这里

# 让 import dataset_utils 能找到同目录的公共库
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import (  # noqa: E402  (必须在补完 sys.path 之后导入)
    DEFAULT_DATA_YAML,
    load_dataset_config,
    write_resolved_yaml,
)

# ===== 训练参数（改这里）=====
DATA_YAML = DEFAULT_DATA_YAML   # 数据集配置，默认 data_cfg/roboflow_ships_data.yaml
MODEL = "yolo11n.pt"            # 初始权重（yolo11n/s/m/l/x.pt 或本地 .pt 路径）
EPOCHS = 20                     # 训练轮数
BATCH = 4                       # 批次大小（显存不够就调小）
IMGSZ = 640                     # 输入图像尺寸
DEVICE = "auto"                 # auto（自动选显卡）/ 0 / cpu
WORKERS = 0                     # 数据加载线程数
CACHE = "false"                 # 数据集缓存：ram / disk / false
PATIENCE = 100                  # 早停 patience
SEED = 0                        # 随机种子
NAME = "ship_train"             # 实验名
PROJECT = str(CLONE_DIR / "runs" / "detect")   # 训练输出根目录
RESUME = ""                     # 断点续训的 last.pt，空表示不续训

# ===== 优化器 / 增广（一般不用改）=====
OPTIMIZER = "auto"              # auto / SGD / Adam / AdamW
LR0 = 0.01
LRF = 0.01
MOMENTUM = 0.937
WEIGHT_DECAY = 0.0005
HSV_H, HSV_S, HSV_V = 0.015, 0.7, 0.4
DEGREES, TRANSLATE, SCALE, SHEAR = 0.0, 0.1, 0.5, 0.0
FLIPLR, FLIPUD = 0.5, 0.0
MOSAIC, MIXUP = 1.0, 0.0
USE_AMP = True                  # 混合精度
PLOTS = True                    # 是否绘制训练曲线
COPY_BEST_TO_ROOT = True        # 训练结束后是否把 best.pt 回拷到项目根

# 训练必需的第三方依赖（缺了会在开跑前报出来，而不是训练到一半崩）
REQUIRED_MODULES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("yaml", "pyyaml"),
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
]


def summarize_dataset(config: dict) -> str:
    """把数据集配置拼成一段可读文本"""
    lines = [
        f"  根目录 : {config.get('root')}",
        f"  类别   : {config.get('nc')} 类 {list((config.get('names') or {}).values())}",
    ]
    for split in ("train", "val", "test"):
        path = config.get(split)
        lines.append(f"  {split:<6}: {path if path else '(未配置)'}")
    return "\n".join(lines)


def check_dependencies() -> list[str]:
    """开跑前体检：返回缺失的依赖模块名列表"""
    import importlib.util
    missing = []
    for module, package in REQUIRED_MODULES:
        if importlib.util.find_spec(module) is None:
            missing.append(package)
    if missing:
        print("[错误] 缺少训练必需的依赖: " + ", ".join(missing))
        print("       请先执行: pip install -r requirements/requirements-train.txt")
        print("       （注：ultralytics 仓库不内置源码，pip 安装即可；"
              "若想用本地源码副本，可自行下载解压到项目根的 ultralytics-8.3.163/）")
    return missing


def parse_args() -> argparse.Namespace:
    """命令行参数：留空就用上面的常量"""
    parser = argparse.ArgumentParser(
        description="YOLO11 船舶检测模型训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据
    parser.add_argument("--data", default=None, help="数据集 YAML")
    parser.add_argument("--model", default=None, help="初始权重（yolo11n/s/m/l/x.pt 或本地 .pt 路径）")

    # 训练
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch", type=int, default=None, help="批次大小")
    parser.add_argument("--imgsz", type=int, default=None, help="输入图像尺寸")
    parser.add_argument("--device", default=None, help="训练设备：auto / 0 / cpu / 0,1")
    parser.add_argument("--workers", type=int, default=None, help="数据加载线程数")
    parser.add_argument("--cache", default=None, help="数据集缓存：ram / disk / false")
    parser.add_argument("--patience", type=int, default=None, help="早停 patience")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--project", default=None, help="训练输出根目录")
    parser.add_argument("--name", default=None, help="实验名")
    parser.add_argument("--resume", default=None, help="从某个 last.pt 断点续训")

    # 优化器
    parser.add_argument("--optimizer", default=None,
                        choices=["auto", "SGD", "Adam", "AdamW"], help="优化器")
    parser.add_argument("--lr0", type=float, default=None, help="初始学习率")
    parser.add_argument("--lrf", type=float, default=None, help="最终学习率倍数")
    parser.add_argument("--momentum", type=float, default=None, help="SGD 动量")
    parser.add_argument("--weight-decay", type=float, default=None, help="权重衰减")

    # 数据增强
    parser.add_argument("--hsv-h", type=float, default=None, help="色调增强")
    parser.add_argument("--hsv-s", type=float, default=None, help="饱和度增强")
    parser.add_argument("--hsv-v", type=float, default=None, help="明度增强")
    parser.add_argument("--degrees", type=float, default=None, help="旋转角度")
    parser.add_argument("--translate", type=float, default=None, help="平移")
    parser.add_argument("--scale", type=float, default=None, help="缩放")
    parser.add_argument("--shear", type=float, default=None, help="剪切")
    parser.add_argument("--fliplr", type=float, default=None, help="左右翻转概率")
    parser.add_argument("--flipud", type=float, default=None, help="上下翻转概率")
    parser.add_argument("--mosaic", type=float, default=None, help="马赛克概率")
    parser.add_argument("--mixup", type=float, default=None, help="mixup 概率")

    # 其他
    parser.add_argument("--no-amp", action="store_true", help="关闭 AMP 混合精度")
    parser.add_argument("--no-plots", action="store_true", help="不绘制训练曲线")
    parser.add_argument("--no-copy", action="store_true",
                        help="训练结束后不把 best.pt 复制到项目根目录")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    """auto -> 有 GPU 用 GPU，否则用 CPU"""
    if device.lower() != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            return "0" if count == 1 else "0,1"
    except Exception:
        pass
    return "cpu"


def resolve_model(model: str) -> str:
    """在项目内查找预训练权重"""
    candidate = Path(model)
    if candidate.exists():
        return str(candidate)
    for base in (PROJECT_ROOT, CLONE_DIR):
        hit = base / model
        if hit.exists():
            return str(hit)
    print(f"[警告] 未找到权重文件 {model}，将交给 ultralytics 自行下载（需要联网）")
    return model


def main() -> int:
    args = parse_args()

    # 命令行覆盖「训练参数」区的常量
    data_yaml = args.data or DATA_YAML
    model_arg = args.model or MODEL
    epochs = args.epochs if args.epochs is not None else EPOCHS
    batch = args.batch if args.batch is not None else BATCH
    imgsz = args.imgsz if args.imgsz is not None else IMGSZ
    device_arg = args.device or DEVICE
    workers = args.workers if args.workers is not None else WORKERS
    cache = args.cache or CACHE
    patience = args.patience if args.patience is not None else PATIENCE
    seed = args.seed if args.seed is not None else SEED
    project = args.project or PROJECT
    name = args.name or NAME
    resume = args.resume if args.resume is not None else RESUME
    optimizer = args.optimizer or OPTIMIZER
    lr0 = args.lr0 if args.lr0 is not None else LR0
    lrf = args.lrf if args.lrf is not None else LRF
    momentum = args.momentum if args.momentum is not None else MOMENTUM
    weight_decay = args.weight_decay if args.weight_decay is not None else WEIGHT_DECAY
    hsv_h = args.hsv_h if args.hsv_h is not None else HSV_H
    hsv_s = args.hsv_s if args.hsv_s is not None else HSV_S
    hsv_v = args.hsv_v if args.hsv_v is not None else HSV_V
    degrees = args.degrees if args.degrees is not None else DEGREES
    translate = args.translate if args.translate is not None else TRANSLATE
    scale = args.scale if args.scale is not None else SCALE
    shear = args.shear if args.shear is not None else SHEAR
    fliplr = args.fliplr if args.fliplr is not None else FLIPLR
    flipud = args.flipud if args.flipud is not None else FLIPUD
    mosaic = args.mosaic if args.mosaic is not None else MOSAIC
    mixup = args.mixup if args.mixup is not None else MIXUP
    use_amp = USE_AMP and not args.no_amp
    plots = PLOTS and not args.no_plots
    copy_best = COPY_BEST_TO_ROOT and not args.no_copy

    print("=" * 70)
    print("智测千帆 —— YOLO11 船舶检测模型训练")
    print("=" * 70)

    # 0. 依赖体检
    if check_dependencies():
        return 1

    # 若项目根下有 ultralytics 源码副本（ultralytics-8.3.163/），优先用它；
    # 没有则用 pip 安装的同名包。仓库本身不收录该副本。
    if CLONE_DIR.is_dir() and str(CLONE_DIR) not in sys.path:
        sys.path.insert(0, str(CLONE_DIR))
    from ultralytics import YOLO  # noqa: E402  (必须在补完 sys.path 之后导入)

    # 1. 数据集
    try:
        config = load_dataset_config(data_yaml)
    except Exception as exc:
        print(f"[错误] 数据集配置解析失败: {exc}")
        return 1
    print("\n[数据集]")
    print(summarize_dataset(config))
    resolved_yaml = write_resolved_yaml(config)

    # 2. 模型与设备
    model_path = resolve_model(model_arg)
    device = resolve_device(device_arg)
    print("\n[训练参数]")
    print(f"  初始权重  : {model_path}")
    print(f"  设备      : {device}")
    print(f"  轮数/批次 : {epochs} / {batch}")
    print(f"  图像尺寸  : {imgsz}")
    print(f"  优化器    : {optimizer}  lr0={lr0}")
    print(f"  输出目录  : {project}/{name}")

    # 3. 训练
    model = YOLO(model_path)
    train_args = {
        "data": str(resolved_yaml),
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "device": device,
        "optimizer": optimizer,
        "lr0": lr0,
        "lrf": lrf,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "patience": patience,
        "workers": workers,
        "cache": False if str(cache).lower() in ("false", "none", "off") else cache,
        "project": project,
        "name": name,
        "exist_ok": True,
        "seed": seed,
        "deterministic": True,
        "pretrained": True,
        "amp": use_amp,
        "plots": plots,
        "val": True,
        "verbose": True,
        "save": True,
        # 数据增强
        "hsv_h": hsv_h,
        "hsv_s": hsv_s,
        "hsv_v": hsv_v,
        "degrees": degrees,
        "translate": translate,
        "scale": scale,
        "shear": shear,
        "fliplr": fliplr,
        "flipud": flipud,
        "mosaic": mosaic,
        "mixup": mixup,
    }

    try:
        if resume:
            print(f"\n[断点续训] {resume}")
            model = YOLO(resume)
            train_args["resume"] = True
            train_args.pop("pretrained", None)
        results = model.train(**train_args)
    except Exception as exc:
        print(f"\n[错误] 训练失败: {exc}")
        import traceback
        traceback.print_exc()
        return 1

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    last_pt = save_dir / "weights" / "last.pt"

    print("\n" + "=" * 70)
    print("[完成] 训练结束")
    print("=" * 70)
    print(f"  最佳权重: {best_pt}")
    print(f"  最新权重: {last_pt}")
    print(f"  指标曲线: {save_dir / 'results.csv'}")

    # 4. 验证指标
    try:
        metrics = model.val(data=str(resolved_yaml))
        print("\n[验证指标]")
        print(f"  mAP50    : {metrics.box.map50:.4f}")
        print(f"  mAP50-95 : {metrics.box.map:.4f}")
        print(f"  Precision: {metrics.box.mp:.4f}")
        print(f"  Recall   : {metrics.box.mr:.4f}")
    except Exception as exc:
        print(f"  [提示] 验证阶段出错（不影响已保存的权重）: {exc}")

    # 5. 回拷到项目根，供主程序直接使用
    if copy_best and best_pt.exists():
        target = PROJECT_ROOT / "best.pt"
        shutil.copy2(best_pt, target)
        print(f"\n[提示] 最佳权重已复制到: {target}")
        print("       主程序 Core/main/main.py 会优先加载该文件。")

    return 0


if __name__ == "__main__":
    sys.exit(main())
