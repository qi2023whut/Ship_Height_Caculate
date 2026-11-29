# training/check_dataset.py
"""
数据集校验脚本
==============
【作用说明】
YOLO训练对标注文件格式、文件匹配关系要求严格,很多标注错误不会在训练启动时立刻报错,只会导致训练异常、指标变差,排查成本极高。
本脚本作为训练前的前置校验工具,在启动YOLO训练之前,自动批量检查数据集,提前发现并汇总标注问题,避免带着错误数据集开始训练。

如果跳过本校验直接训练，可能出现的问题：
1. 图片缺少标注：训练时该图片被丢弃，数据集实际样本量缩水，训练数据不足；
2. 空标注文件：若本意是存在目标，会造成正负样本混乱，模型学习逻辑错乱；
3. 标注行不是5列(格式非法): Ultralytics加载时报错,训练直接中断；
4. 类别ID越界: yaml定义类别数量和标注类别不匹配, 训练直接崩溃；
5. 归一化坐标超出[0,1]范围: 坐标无物理意义, 模型学不到有效特征, mAP极低、检测框乱飘;
6. 存在多余孤立标注txt: 统计样本数量失真，划分计数不准，引入无效文件干扰。

校验内容：
    1. 图片与标注一一对应：检查缺标注、空标注、有标注无图片
    2. 标注格式合法性: YOLO标准5列格式、class id合法、坐标归一化在 [0,1]
    3. 分别统计 train / val / test 三个划分的样本数量与问题数量

怎么跑：
    1) 在 VSCode 里直接运行本文件（右上角 ▷）；
    2) 或在项目根目录用命令行：python training/check_dataset.py

改参数：
    直接改下面「校验参数」区里的常量再运行；命令行参数会覆盖它们。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 让 import dataset_utils 能找到同目录的公共库
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_utils import DEFAULT_DATA_YAML, load_dataset_config  # noqa: E402

IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# ===== 校验参数（改这里）=====
DATA_YAML = DEFAULT_DATA_YAML   # 数据集配置，默认 data_cfg/roboflow_ships_data.yaml
MAX_REPORT = 20                 # 每类问题最多列出多少条


def parse_args() -> argparse.Namespace:
    """命令行参数：留空就用上面的常量"""
    parser = argparse.ArgumentParser(description="检查 YOLO 数据集完整性")
    parser.add_argument("--data", default=None, help="数据集 YAML")
    parser.add_argument("--max-report", type=int, default=None, help="每类问题最多列出多少条")
    return parser.parse_args()


def check_split(name: str, image_dir: Path | None, label_dir: Path | None,
                nc: int, max_report: int) -> int:
    if image_dir is None or not image_dir.exists():
        print(f"[{name}] 目录不存在，跳过: {image_dir}")
        return 0

    images = sorted(p for p in image_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    labels_dir = label_dir or image_dir.parent / "labels"
    print(f"\n[{name}] 图片 {len(images)} 张，标注目录: {labels_dir}")

    missing_label: list[Path] = []
    empty_label: list[Path] = []
    bad_format: list[tuple[Path, str]] = []
    out_of_range: list[tuple[Path, str]] = []
    bad_class: list[tuple[Path, str]] = []
    orphan_label: list[Path] = []

    for image in images:
        label = labels_dir / f"{image.stem}.txt"
        if not label.exists():
            missing_label.append(image)
            continue
        lines = [ln.strip() for ln in label.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            empty_label.append(label)
            continue
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                bad_format.append((label, line))
                continue
            try:
                cls = int(float(parts[0]))
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                bad_format.append((label, line))
                continue
            if not (0 <= cls < nc):
                bad_class.append((label, line))
            if any(not (0.0 <= v <= 1.0) for v in coords):
                out_of_range.append((label, line))

    if labels_dir.exists():
        stems = {p.stem for p in images}
        for label in labels_dir.glob("*.txt"):
            if label.stem not in stems:
                orphan_label.append(label)

    problems = 0
    for title, items in (("缺少标注", missing_label),
                         ("空标注文件", empty_label),
                         ("标注格式非法", bad_format),
                         ("类别 id 越界", bad_class),
                         ("坐标越界 [0,1]", out_of_range),
                         ("多余标注(无对应图片)", orphan_label)):
        if items:
            problems += len(items)
            print(f"  [!] {title}: {len(items)}")
            for item in items[:max_report]:
                extra = item[1] if isinstance(item, tuple) else ""
                print(f"       - {item[0].name} {extra}")
            if len(items) > max_report:
                print(f"       ... 其余 {len(items) - max_report} 条省略")

    if problems == 0:
        print("  [OK] 本划分无问题")
    return problems


def main() -> int:
    args = parse_args()
    data_yaml = args.data or DATA_YAML
    max_report = args.max_report if args.max_report is not None else MAX_REPORT

    config = load_dataset_config(data_yaml)
    print(f"数据集根目录: {config['root']}")
    print(f"类别: {config['nc']} 类 {list(config['names'].values())}")

    total = 0
    for split in ("train", "val", "test"):
        image_dir = config.get(split)
        # YOLO 目录约定：<split>/images 与 <split>/labels 并列
        label_dir = (image_dir.parent / "labels") if image_dir else None
        total += check_split(split, image_dir, label_dir, config["nc"], max_report)

    print("\n" + "=" * 60)
    if total:
        print(f"共发现 {total} 个问题，请修正后再训练。")
        return 1
    print("数据集检查通过，可以开始训练。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
