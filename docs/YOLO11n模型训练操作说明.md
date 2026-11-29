# YOLO11n 船舶检测模型训练说明

参数写在各脚本顶部的「参数区」，改完在 VSCode 里直接运行（右上角 ▷）即可；命令行用来临时覆盖参数。

环境准备见根目录 [README.md](../README.md)

训练用 **Roboflow 数据集**（`data/ship/`，约 7000 张），数据集配置为: `data_cfg/roboflow_ships_data.yaml`。

**流程**：第 0 步装依赖 → 第 1 步检查数据 → 第 2 步训练 → 第 3 步验证 → 第 4 步主程序加载新模型。

---

## 打开项目（使用命令行进入环境）

在 **Anaconda Prompt** 里执行：

```bash
conda activate ship         # 激活环境,其中ship为我用conda create创建的虚拟环境名称
cd /d f:\Ship_Height_Caculate_CODE\Ship_Project\Ship_Project    # 进项目目录（跨盘要加 /d）
code ./  # 用 VSCode 打开当前目录
```

这样打开的 VSCode，**集成终端（Ctrl+`）里已经是激活后的环境**，命令可以直接跑：

```bash
pip install -r requirements/requirements-train.txt   # 0. 装训练依赖（只需一次）

python training/check_dataset.py     # 1. 检查数据
python training/train.py             # 2. 训练
python training/validate.py --model best.pt   # 3. 验证
```

> 前提：VSCode 右下角 / 左下角的解释器选中同一个 conda 环境（`Ctrl+Shift+P` → `Python: Select Interpreter`），
> 这样点 ▷ 直接运行文件时用的也是它。

---

## 第 0 步：安装训练依赖（只需一次）

**这一步不能跳过。** 训练依赖和主程序（推理）依赖是**两套**，conda 环境里只装了推理那套的话，
训练会跑到一半才崩。

```bash
pip install -r requirements/requirements-train.txt
```

- 装什么：torch / torchvision / pyyaml / opencv-python / numpy / matplotlib / pandas / scipy / seaborn / tqdm
- **ultralytics 不用装**：仓库里的 `ultralytics-8.3.163/` 就是完整源码，脚本会自己把它加进 `sys.path`
- GPU 版 PyTorch 要按自己的 CUDA 版本单独装（示例 cu121）：

  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```

> **依赖没装全会怎样？**
> 典型报错：
>
> | 报错 | 含义 |
> |---|---|
> | `No module named 'pandas'` | 依赖没装全，执行上面的 pip 命令 |
> | `operator torchvision::nms does not exist` | torch 与 torchvision 版本不配套，需按 CUDA 版本重装 |
> | `OMP: Error #15: ... libiomp5md.dll already initialized` | conda 与 pip 混装导致 OpenMP 运行时重复，见下方「OpenMP 冲突」 |
>
> `No module named 'pandas'` 出现在**第一轮训练结束保存权重时**（ultralytics 的 `save_model()`
> 内部要 import pandas 读 `results.csv`），崩掉就白跑了一轮——所以第 0 步别跳过。

### OpenMP 冲突（`OMP: Error #15`）

在 conda 环境里执行 `pip install torch` 之后，训练可能一启动就报：

```
OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll already initialized.
```

- **原因**：conda 版 numpy 走 MKL，pip 版 torch 自带一份 Intel OpenMP 运行时，
  两个不同的 `libiomp5md.dll` 被加载进同一进程时 OpenMP 直接 `abort()`。
  这个崩溃 Python 层捕获不到，进程直接退出。
- **根治办法**（让环境里只剩一份 OpenMP 运行时，二选一）：

  ```bash
  # A. torch 换回 conda 版（和 conda 的 numpy 共用同一个 MKL）
  pip uninstall -y torch torchvision
  conda install pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia

  # B. numpy/scipy 换回 pip 版（pip 版用 OpenBLAS，不碰 MKL）
  pip install --force-reinstall --no-cache-dir numpy scipy pandas matplotlib
  ```

- **临时绕过**（PowerShell 里执行，只对当前窗口有效）：

  ```powershell
  $env:KMP_DUPLICATE_LIB_OK="TRUE"
  python training/train.py
  ```

  > Intel 明确说这个绕过是「不安全、不支持、未文档化」的，可能崩溃或**静默算错**。
  > 正式出模型前建议按上面的办法根治环境。

---

## 第 1 步：检查数据格式

**直接运行**：打开 [training/check_dataset.py](training/check_dataset.py)，点右上角 ▷，运行python文件。

**命令行**：

```bash
python training/check_dataset.py
```

- 检查图片与标注是否一一对应、是不是标准 5 列、类别 id 是否越界、坐标是否在 [0,1]。
- **输出**：直接打印在终端（有问题会列出明细）。
- **有问题时退出码为 1**，先修完再训练。
- **不产生任何文件。**

---

## 第 2 步：训练

**直接运行**：打开 [training/train.py](training/train.py)，在顶部「训练参数」区改好参数，点右上角 ▷，运行python文件。

```python
DATA_YAML = DEFAULT_DATA_YAML   # data_cfg/roboflow_ships_data.yaml
MODEL = "yolo11n.pt"            # 初始权重
EPOCHS = 20                    # 训练轮数
BATCH = 4                      # 批次大小（显存不够就调小）
IMGSZ = 640                     # 输入图像尺寸
DEVICE = "auto"                 # auto / 0 / cpu
CACHE = "false"                   # ram / disk / false
NAME = "ship_train"             # 实验名
```

**命令行**：

```bash
python training/train.py
python training/train.py --epochs 200 --batch 8 --name exp_200e     # 临时覆盖参数
python training/train.py --resume ultralytics-8.3.163/runs/detect/ship_train/weights/last.pt   # 断点续训
```

- **输出**：

```
ultralytics-8.3.163/runs/detect/<实验名>/
├─ weights/best.pt        ← 最佳权重（自动复制一份到项目根 best.pt）
├─ weights/last.pt        ← 最后一轮（断点续训用它）
├─ results.csv            ← 每轮指标
├─ results.png            ← 训练曲线
├─ confusion_matrix.png
├─ PR_curve.png / P_curve.png / R_curve.png / F1_curve.png
├─ val_batch0_labels.jpg / val_batch0_pred.jpg
└─ args.yaml              ← 本次运行的完整超参

ultralytics-8.3.163/runs/_resolved/roboflow_ships_data.resolved.yaml   ← 绝对路径版数据集配置
best.pt                                                                   ← 项目根，回灌主程序的权重
```

---

## 第 3 步：验证

**直接运行**：打开 [training/validate.py](training/validate.py)，点右上角 ▷,运行python文件。

**命令行**：

```bash
python training/validate.py --model best.pt --split val
```

- **输出**：终端打印 mAP50 / mAP50-95 / Precision / Recall / F1；
  曲线图写到 `ultralytics-8.3.163/runs/detect/val/`。

---

## 第 4 步：主程序加载新模型

**直接运行**：打开 [Core/main/main.py](Core/main/main.py)，点右上角 ▷。

**命令行**：

```bash
python Core/main/main.py
```

`Core/main/main.py` 找权重的顺序：`models/` 目录（`best.pt` 优先）→ 项目根 `best.pt` → `runs/detect/*/weights/best.pt`（最新的）→ `yolo11n.pt`。

---

## 参数配在哪

| 要改什么 | 改哪里 |
|---|---|
| epochs / batch / imgsz / device / cache / name / model | 各脚本顶部的「训练参数」区（[train.py](training/train.py)、[validate.py](training/validate.py)、[check_dataset.py](training/check_dataset.py)） |
| 上面这些的临时覆盖 | 命令行参数，如 `--epochs 200 --batch 8`（命令行 > 文件里的常量） |
| 固定项（optimizer / seed / amp / workers / val …） | [train.py](training/train.py) 的 `train_args` 字典 |
| 数据集路径、类别 | `data_cfg/roboflow_ships_data.yaml`（自采数据集用 `data_cfg/our_ships_data.yaml`） |
| 增广、优化器等 ultralytics 默认值 | `ultralytics-8.3.163/ultralytics/cfg/default.yaml`（不建议改） |

命令行参数：

```
--data --model --epochs --batch --imgsz --device --cache --name --resume --no-copy
```

> `optimizer="auto"` 时 ultralytics 自己选优化器并**忽略** `lr0`/`momentum`：
> `data/ship`（约 7000 张）→ SGD、lr0=0.01。
> 要自己指定学习率，得改 `train_args` 里的 `optimizer` 和 `lr0`。

---


# training/ —— 训练模块

YOLO11 船舶检测模型的训练脚本，与主程序（`Core/` `UI/`）完全解耦：
只依赖 `torch` / `torchvision` / `numpy` / `pyyaml` / `opencv-python` / `matplotlib`（+ 可选的 pandas / scipy / seaborn / tqdm），
ultralytics 直接用仓库内置的 `ultralytics-8.3.163/` 源码，**无需 pip 安装**。
依赖清单见 [requirements/requirements-train.txt](../requirements/requirements-train.txt)，安装见本文「第 0 步」。

**每个脚本在 VSCode 里直接运行即可**（右上角 ▷，自动用项目虚拟环境的解释器）。
参数写在各脚本顶部的「参数区」，改完直接运行；命令行参数只是可选的临时覆盖方式。

进入环境（在 Anaconda Prompt 里）：

```bash
conda activate <你的环境名>
cd /d f:\Ship_Height_Caculate_CODE\Ship_Project\Ship_Project
code ./
```

之后 VSCode 集成终端（Ctrl+`）里就是激活后的环境。

| 脚本 | 作用 | 输出 |
|---|---|---|
| `check_dataset.py` | 数据集体检：图片/标注一一对应、5 列格式、类别 id、坐标范围 | 终端输出，无文件；有问题退出码 1 |
| `train.py` | 训练（YOLO11n / 20 轮 / batch 4 / imgsz 640 / 自动选 GPU） | `ultralytics-8.3.163/runs/detect/<实验名>/`，训练结束把 `best.pt` 复制到项目根 |
| `validate.py` | 评估：mAP50 / mAP50-95 / Precision / Recall / F1 | 终端输出 + `runs/detect/val/` |
| `dataset_utils.py` | 公共库（不是脚本）：解析数据集 YAML、生成绝对路径 yaml | `runs/_resolved/<name>.resolved.yaml` |

默认数据集是 `data_cfg/roboflow_ships_data.yaml`（Roboflow 约 7000 张）。

---

## 常见问题

| 现象 | 处理 |
|---|---|
| `数据集根目录不存在` | `data_cfg/*.yaml` 的 `path` 与磁盘不符，应为 `../data/MyShip` / `../data/ship` |
| `FileNotFoundError: .../data` | 数据集没准备好，按 [data/数据格式说明.md](../data/数据格式说明.md) 摆好 `data/` |
| `No module named 'pandas'` | 训练环境依赖没装全，执行 `pip install -r requirements/requirements-train.txt`（见本文「第 0 步」）。该报错出现在**第一轮结束保存权重时**（ultralytics 的 `save_model()` 内部 import pandas 读 `results.csv`），崩掉就白跑一轮 |
| `operator torchvision::nms does not exist` | torch 与 torchvision 版本不配套。按 CUDA 版本重装，例如 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` |
| `OMP: Error #15: ... libiomp5md.dll already initialized` | conda 与 pip 混装，OpenMP 运行时重复。进程直接 abort，Python 捕获不到。根治办法见本文「第 0 步 → OpenMP 冲突」 |
| `No module named 'ultralytics'` | 脚本会把仓库里的 `ultralytics-8.3.163/` 加进 `sys.path`，不该失败；若真失败说明源码目录被移动了 |
| CUDA out of memory | `train.py` 参数区把 `BATCH` 调小（16→8→4），或 `IMGSZ` 降到 416，或 `CACHE` 改 `false` |
| 训练极慢 | 看启动横幅有没有 `CUDA:0`；CPU 训练很慢 |
| 内存被撑爆 | `CACHE="ram"` 会把数据集压进内存，7.8 G 数据集改 `"disk"` 或 `"false"` |
| Windows DataLoader 报错 | 脚本已固定 `workers=0` |
| mAP 低 / 框乱飘 | 先跑 `check_dataset.py`，多半是标注问题 |
| 改了 `lr0` 没效果 | `optimizer="auto"` 会忽略 lr0/momentum，见操作说明「参数配在哪」 |
| 小目标漏检 | `IMGSZ` 提到 960/1280 |
| 训练中断 | 断点续训：`python training/train.py --resume ultralytics-8.3.163/runs/detect/<实验名>/weights/last.pt` |
| 换了机器权重找不到 | `MODEL` 写绝对路径，如 `D:/path/to/best.pt` |