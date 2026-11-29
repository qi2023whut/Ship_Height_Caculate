# training/validate.py
"""
YOLO11 船舶检测模型验证

怎么跑：
    1) 在 VSCode 里直接运行本文件（右上角 ▷）；
    2) 或在项目根目录用命令行：python training/validate.py --model best.pt

改参数：
    直接改下面「验证参数」区里的常量再运行；命令行参数会覆盖它们。

输出：
    终端打印 mAP50 / mAP50-95 / Precision / Recall / F1
    曲线图写在 ultralytics-8.3.163/runs/detect/val/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ===== 路径 =====
PROJECT_ROOT = Path(__file__).resolve().parent.parent        # 项目根目录
CLONE_DIR = PROJECT_ROOT / "ultralytics-8.3.163"              # 仓库里的 ultralytics 源码，验证输出也放这里

# 让 import dataset_utils 能找到同目录的公共库
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import (  # noqa: E402  (必须在补完 sys.path 之后导入)
    DEFAULT_DATA_YAML,
    load_dataset_config,
    write_resolved_yaml,
)

# 让 import ultralytics 用的是仓库里的源码，不需要 pip 安装 ultralytics
sys.path.insert(0, str(CLONE_DIR))

# ===== 验证参数（改这里）=====
MODEL = "best.pt"               # 待验证的权重（相对路径按项目根解析）
DATA_YAML = DEFAULT_DATA_YAML   # 数据集配置，默认 data_cfg/roboflow_ships_data.yaml
SPLIT = "val"                   # 验证划分：train / val / test
IMGSZ = 640                     # 输入图像尺寸
BATCH = 16                      # 批次大小
DEVICE = "auto"                 # auto（自动选显卡）/ 0 / cpu
CONF = None                     # 置信度阈值，None 表示用 ultralytics 默认值
IOU = 0.6                       # IoU 阈值


def parse_args() -> argparse.Namespace:
    """命令行参数：留空就用上面的常量"""
    parser = argparse.ArgumentParser(description="验证 YOLO11 船舶检测模型")
    parser.add_argument("--model", default=None, help="待验证的 .pt 权重")
    parser.add_argument("--data", default=None, help="数据集 YAML")
    parser.add_argument("--split", default=None, choices=["train", "val", "test"], help="验证划分")
    parser.add_argument("--imgsz", type=int, default=None, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=None, help="批次大小")
    parser.add_argument("--device", default=None, help="设备: auto / 0 / cpu")
    parser.add_argument("--conf", type=float, default=None, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=None, help="IoU 阈值")
    parser.add_argument("--half", action="store_true", help="FP16 验证")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    from ultralytics import YOLO  # 仓库里的 ultralytics 源码

    model_arg = args.model or MODEL
    data_yaml = args.data or DATA_YAML
    split = args.split or SPLIT
    imgsz = args.imgsz if args.imgsz is not None else IMGSZ
    batch = args.batch if args.batch is not None else BATCH
    device_arg = args.device or DEVICE
    conf = args.conf if args.conf is not None else CONF
    iou = args.iou if args.iou is not None else IOU

    # 1. 找权重：先按当前目录，再按项目根
    model_path = Path(model_arg)
    if not model_path.exists():
        candidate = PROJECT_ROOT / model_arg
        if candidate.exists():
            model_path = candidate
        else:
            print(f"[错误] 模型文件不存在: {model_arg}")
            return 1

    # 2. 读数据集配置
    try:
        config = load_dataset_config(data_yaml)
    except Exception as exc:
        print(f"[错误] 数据集配置解析失败: {exc}")
        return 1
    resolved_yaml = write_resolved_yaml(config)
    print(f"[数据集] {config['root']}  划分: {split}")

    # 3. 选设备
    device = device_arg
    if device == "auto":
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"

    # 4. 验证
    val_args = {
        "data": str(resolved_yaml),
        "split": split,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "iou": iou,
        "plots": True,
        "project": str(CLONE_DIR / "runs" / "detect"),
        "name": "val",
        "exist_ok": True,
    }
    if conf is not None:
        val_args["conf"] = conf
    if args.half:
        val_args["half"] = True

    try:
        metrics = YOLO(str(model_path)).val(**val_args)
    except Exception as exc:
        print(f"[错误] 验证失败: {exc}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n验证结果:")
    print(f"  mAP50    : {metrics.box.map50:.4f}")
    print(f"  mAP50-95 : {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall   : {metrics.box.mr:.4f}")
    print(f"  F1       : {metrics.box.f1:.4f}")
    print(f"  曲线图   : {CLONE_DIR / 'runs' / 'detect' / 'val'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
