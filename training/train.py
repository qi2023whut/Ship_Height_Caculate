# training/train.py
"""
YOLO11 船舶检测模型训练脚本
==========================

用法:
    # 默认配置训练（数据集 data_cfg/our_ships_data.yaml)
    python training/train.py

    # 自定义参数
    python training/train.py --epochs 200 --batch 8 --imgsz 1280 --model yolo11s.pt

    # 断点续训
    python training/train.py --resume runs/detect/ship_train/weights/last.pt

训练产物:
    runs/detect/<name>/weights/best.pt   最佳权重
    runs/detect/<name>/weights/last.pt   最后一轮权重
    runs/detect/<name>/results.csv       每轮指标
    训练结束后 best.pt 会自动复制到项目根目录，覆盖主程序使用的 best.pt
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import (  # noqa: E402  (需先补 sys.path)
    CLONE_DIR,
    DEFAULT_DATA_YAML,
    load_dataset_config,
    summarize,
    write_resolved_yaml,
)

VENDOR_DIR = CLONE_DIR


def _ensure_ultralytics_importable() -> None:
    """若环境中没有安装 ultralytics，回退到仓库内置的 ultralytics 源码"""
    try:
        import ultralytics  # noqa: F401
        return
    except ImportError:
        pass
    if (VENDOR_DIR / "ultralytics").exists():
        sys.path.insert(0, str(VENDOR_DIR))
        print(f"[提示] 未检测到已安装的 ultralytics，改用仓库内源码: {VENDOR_DIR}")
        return
    raise ImportError(
        "未找到 ultralytics。请先执行：pip install -r requirements-train.txt\n"
        f"或确认项目下存在 {VENDOR_DIR / 'ultralytics'} 源码目录。"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="YOLO11 船舶检测模型训练",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML),
                        help="数据集 YAML")
    parser.add_argument("--model", type=str, default="yolo11n.pt",
                        help="初始权重（yolo11n/s/m/l/x.pt 或本地 .pt 路径）")

    # 训练
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--device", type=str, default="auto",
                        help="训练设备：auto / 0 / cpu / 0,1")
    parser.add_argument("--workers", type=int, default=0, help="数据加载线程数")
    parser.add_argument("--cache", type=str, default="ram",
                        help="数据集缓存：ram / disk / false")
    parser.add_argument("--patience", type=int, default=100, help="早停 patience")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--project", type=str, default=str(CLONE_DIR / "runs" / "detect"),
                        help="训练输出根目录")
    parser.add_argument("--name", type=str, default="ship_train", help="实验名")
    parser.add_argument("--resume", type=str, default="",
                        help="从某个 last.pt 断点续训")

    # 优化器
    parser.add_argument("--optimizer", type=str, default="auto",
                        choices=["auto", "SGD", "Adam", "AdamW"], help="优化器")
    parser.add_argument("--lr0", type=float, default=0.01, help="初始学习率")
    parser.add_argument("--lrf", type=float, default=0.01, help="最终学习率倍数")
    parser.add_argument("--momentum", type=float, default=0.937, help="SGD 动量")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="权重衰减")

    # 数据增强
    parser.add_argument("--hsv-h", type=float, default=0.015, help="色调增强")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="饱和度增强")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="明度增强")
    parser.add_argument("--degrees", type=float, default=0.0, help="旋转角度")
    parser.add_argument("--translate", type=float, default=0.1, help="平移")
    parser.add_argument("--scale", type=float, default=0.5, help="缩放")
    parser.add_argument("--shear", type=float, default=0.0, help="剪切")
    parser.add_argument("--fliplr", type=float, default=0.5, help="左右翻转概率")
    parser.add_argument("--flipud", type=float, default=0.0, help="上下翻转概率")
    parser.add_argument("--mosaic", type=float, default=1.0, help="马赛克概率")
    parser.add_argument("--mixup", type=float, default=0.0, help="mixup 概率")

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
    for base in (PROJECT_ROOT, VENDOR_DIR):
        hit = base / model
        if hit.exists():
            return str(hit)
    print(f"[警告] 未找到权重文件 {model}，将交给 ultralytics 自行下载（需要联网）")


def main() -> int:
    args = parse_args()
    _ensure_ultralytics_importable()
    from ultralytics import YOLO

    print("=" * 70)
    print("智测千帆 —— YOLO11 船舶检测模型训练")
    print("=" * 70)

    # 1. 数据集
    try:
        config = load_dataset_config(args.data)
    except Exception as exc:
        print(f"[错误] 数据集配置解析失败: {exc}")
        return 1
    print("\n[数据集]")
    print(summarize(config))
    resolved_yaml = write_resolved_yaml(config)

    # 2. 模型与设备
    model_path = resolve_model(args.model)
    device = resolve_device(args.device)
    print("\n[训练参数]")
    print(f"  初始权重  : {model_path}")
    print(f"  设备      : {device}")
    print(f"  轮数/批次 : {args.epochs} / {args.batch}")
    print(f"  图像尺寸  : {args.imgsz}")
    print(f"  优化器    : {args.optimizer}  lr0={args.lr0}")
    print(f"  输出目录  : {args.project}/{args.name}")

    # 3. 训练
    model = YOLO(model_path)
    train_args = {
        "data": str(resolved_yaml),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": device,
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "workers": args.workers,
        "cache": False if args.cache.lower() in ("false", "none", "off") else args.cache,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
        "seed": args.seed,
        "deterministic": True,
        "pretrained": True,
        "amp": not args.no_amp,
        "plots": not args.no_plots,
        "val": True,
        "verbose": True,
        "save": True,
        # 数据增强
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "degrees": args.degrees,
        "translate": args.translate,
        "scale": args.scale,
        "shear": args.shear,
        "fliplr": args.fliplr,
        "flipud": args.flipud,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
    }

    try:
        if args.resume:
            print(f"\n[断点续训] {args.resume}")
            model = YOLO(args.resume)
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
    if not args.no_copy and best_pt.exists():
        target = PROJECT_ROOT / "best.pt"
        shutil.copy2(best_pt, target)
        print(f"\n[提示] 最佳权重已复制到: {target}")
        print("       主程序 run_app.py 会优先加载该文件。")

    return 0


if __name__ == "__main__":
    sys.exit(main())
