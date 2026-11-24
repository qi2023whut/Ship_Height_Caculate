# training/export.py
"""
YOLO11 船舶检测模型导出脚本
==========================

用法:
    python training/export.py --model best.pt --format onnx
    python training/export.py --model best.pt --format engine --half
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出 YOLO11 船舶检测模型")
    parser.add_argument("--model", type=str, required=True, help="待导出的 .pt 权重")
    parser.add_argument("--format", type=str, default="onnx",
                        choices=["onnx", "torchscript", "coreml", "tflite", "pb",
                                 "openvino", "engine", "ncnn", "paddle"],
                        help="导出格式")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸")
    parser.add_argument("--batch", type=int, default=1, help="批次大小")
    parser.add_argument("--device", type=str, default="0", help="导出设备")
    parser.add_argument("--dynamic", action="store_true", help="动态输入尺寸")
    parser.add_argument("--simplify", action="store_true", help="简化模型")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset")
    parser.add_argument("--half", action="store_true", help="FP16 量化")
    parser.add_argument("--int8", action="store_true", help="INT8 量化")
    parser.add_argument("--output", type=str, default="", help="输出路径（可选）")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    from ultralytics import YOLO

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[错误] 模型文件不存在: {args.model}")
        return 1

    export_args = {
        "format": args.format,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "dynamic": args.dynamic,
        "simplify": args.simplify,
        "opset": args.opset,
        "verbose": True,
    }
    if args.half:
        export_args["half"] = True
    if args.int8:
        export_args["int8"] = True
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        export_args["output"] = str(out)

    print(f"导出 {model_path} -> {args.format}")
    try:
        YOLO(str(model_path)).export(**export_args)
    except Exception as exc:
        print(f"[错误] 导出失败: {exc}")
        import traceback
        traceback.print_exc()
        return 1
    print("[完成] 导出结束")
    return 0


if __name__ == "__main__":
    sys.exit(main())
