# 使用声明与免责声明

> 本文件是 [LICENSE](LICENSE)（GNU GPL v3）的中文说明，**以 LICENSE 原文为准**。

## 一、用途声明

本项目（智测千帆 / ShipHeight）是一个**开源的、面向学习与研究目的**的船舶水上高度测量软件。

**仅供学习、科研、教学与个人技术交流使用，不得用于任何商业用途**（包括但不限于：对外收费交付、
集成到商业产品、用于生产环境或商业性通航监管业务、作为盈利服务的一部分对外提供）。

如需闭源商用、内网生产部署、或去除版权声明，请联系作者另行签署商业授权协议。

## 二、许可与署名

- 本项目代码采用 **GNU General Public License v3.0**（GPL-3.0）发布，完整条款见 [LICENSE](LICENSE)。
- 使用、修改或分发本项目代码时，**必须保留原版权声明与许可证声明**。
- 基于本项目的修改版本进行分发时，**必须同样以 GPL-3.0 开源**（GPL 的传染性要求）。
- 引用本项目时，请注明来源：*智测千帆（ShipHeight）—— 基于视觉感知的船舶水上高度测量软件*，
  并附上原仓库链接。

## 三、免责声明

本软件按"现状"提供，作者**不作任何形式的担保**，包括但不限于：

- 不保证软件无错误、不中断、不产生数据丢失或精度损失；
- 不对使用本软件产生的测量结果、预警事件的**准确性、适用性或后果**承担责任；
- 船舶水上高度受吃水量、水面波动、观测条件等多种物理因素影响，
  本软件的输出**仅供分析与研究参考**，不得直接作为通航管制、桥梁净空核验等
  安全关键决策的唯一依据；
- 因使用或误用本软件造成的任何直接或间接损失，作者不承担责任。

## 四、第三方组件与模型

本项目使用了以下第三方组件，它们**各自保留其原始许可**，不受本项目声明的覆盖：

| 组件 | 用途 | 许可 |
|---|---|---|
| [ultralytics](https://github.com/ultralytics/ultralytics) v8.3.163 | YOLO11 检测 / 分割 | AGPL-3.0 |
| [PyQt5](https://www.riverbankcomputing.com/software/pyqt/) | 图形界面 | GPL v3 / 商业双许可 |
| [OpenCV](https://opencv.org/) | 图像处理 | Apache-2.0 |
| [onnxruntime](https://github.com/microsoft/onnxruntime) | OCR 推理 | MIT |
| [rapidocr-onnxruntime](https://github.com/RapidAI/RapidOCR) | OCR 引擎 | Apache-2.0 |
| [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) | OCR 模型来源 | Apache-2.0 |
| NumPy / SciPy / Matplotlib / Shapely / openpyxl / PyYAML / psutil / lap | 数值与报表 | 各自开源许可 |

**模型权重与数据**：

- `models/yolo11n.pt`、`models/yolo11n-seg.pt` 为 Ultralytics 官方发布，遵循 AGPL-3.0；
- `models/best.pt` 为本项目基于公开数据集自训练所得；
- `assets/ocr_models/onnx/` 下的 PP-OCRv4 系列模型源自 PaddleOCR（Apache-2.0）；
- 训练所用公开数据集 [Roboflow ship-hgewo](https://universe.roboflow.com/test-jxt1e/ship-hgewo/dataset/1)
  标注为 **CC BY 4.0**，使用时请遵守其署名要求；
- `test_example_data/` 中的 AIS 数据与影像为演示用途的样例，不含任何商业数据。

## 五、贡献

提交 Issue / Pull Request 即表示你同意你的贡献以 GPL-3.0 协议发布。
