# training/validate.py
"""
YOLO11 船舶检测模型验证脚本
==========================

用法:
    python training/validate.py --model best.pt
    python training/validate.py --model runs/detect/ship_train/weights/best.pt --split val
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import (  # noqa: E402
    CLONE_DIR,
    DEFAULT_DATA_YAML,
    load_dataset_config,
    summarize,
    write_resolved_yaml,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="验证 YOLO11 船舶检测模型")
    parser.add_argument("--model", type=str, required=True, help="待验证的 .pt 权重")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML), help="数据集 YAML")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"],
                        help="验证使用的数据划分")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument("--device", type=str, default="auto", help="设备：auto / 0 / cpu")
    parser.add_argument("--conf", type=float, default=None, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.6, help="IoU 阈值")
    parser.add_argument("--max-det", type=int, default=300, help="最大检测数")
    parser.add_argument("--half", action="store_true", help="FP16 验证")
    parser.add_argument("--save-json", action="store_true", help="保存 COCO JSON 结果")
    parser.add_argument("--project", type=str, default=str(CLONE_DIR / "runs" / "detect"),
                        help="输出根目录")
    parser.add_argument("--name", type=str, default="val", help="输出目录名")
    return parser.parse_args()


def resolve_device(device: str) -> str:
    if device.lower() != "auto":
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "0" if torch.cuda.device_count() == 1 else "0,1"
    except Exception:
        pass
    return "cpu"


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[错误] 模型文件不存在: {args.model}")
        return 1

    try:
        config = load_dataset_config(args.data)
    except Exception as exc:
        print(f"[错误] 数据集配置解析失败: {exc}")
        return 1
    print(summarize(config))

    resolved_yaml = write_resolved_yaml(config)

    val_args = {
        "data": str(resolved_yaml),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": resolve_device(args.device),
        "iou": args.iou,
        "max_det": args.max_det,
        "half": args.half,
        "plots": True,
        "save_json": args.save_json,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "verbose": True,
    }
    if args.conf is not None:
        val_args["conf"] = args.conf

    print("\n开始验证...")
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
