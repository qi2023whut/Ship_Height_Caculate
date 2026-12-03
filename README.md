# 智测千帆 —— 基于视觉感知的船舶水上高度测量软件 V1.0

> ShipHeight · 单目视觉 + 激光/AIS 测距的船舶水线以上高度（Air Draft）测量系统
> 桌面端（PyQt5），面向海事监管、桥梁通航净空核验、船闸限高预警等落地场景

---

## 一、这个项目在干什么

给一张（或一段）**带 OSD 叠加信息的监控/热像仪画面**，自动回答一个问题：

**这艘船的水线以上高度（Air Draft）是多少米？**

整条链路不依赖船端配合、不需要双目或多视角，仅仅依靠「一台已知内参的相机 + 一次测距 + 一个检测框」，走的是**测角交会**（angular triangulation）路线：

```
                    ┌──────────────── 已知量 D（相机到船的水平距离） ────────────────┐
  相机光心 O ────────┼──────────────────────────────────────────────────────────────► 船体
        │           │
        │  θ_top    │
        ├───────────┴──► 船顶
        │  θ_water
        └──────────────► 水线

  θ 由像素纵坐标反算：θ = arctan((y_pixel − c_y) / f_y)
  高度 h = D · ( tan(θ_top) − tan(θ_water) )
```

代入云台俯仰角 tilt 后即为 [detector.py:1100-1105(Core/detector.py#L1100-L1105) 的实现：

```
h_water = D · tan(tilt + arctan((y_water − c_y)/f_y))
h_top   = D · tan(tilt + arctan((y_top   − c_y)/f_y))
h       = |h_top − h_water|
```

因此系统的**精度瓶颈不在 YOLO，而在三件事**：距离 D 的准确度、水线像素的准确度、内参（f_y, c_y, tilt）的准确度。整个项目的模块划分也正好对应这三条主线。

### 业务闭环

1. 导入图片/视频（支持拖拽）→ OCR 从 OSD 读出焦距/视场角/云台角/激光距离/拍摄时间
2. （可选）载入 AIS CSV + 输入 MMSI → 按**拍摄时间**插值出该船当时的位置 → 与相机锚点算大圆距离
3. YOLO11 检测船舶 → 水线精化 → 三角测高 → 多类误差改正
4. 结果落库（SQLite）+ CSV 归档 → 历史查询 / 导出 / 图片复用定位

---

## 二、技术路线与模块地图

| 层 | 文件 | 职责 |
|---|---|---|
| 入口 | [Core/main/main.py](Core/main/main.py) | 启动画面 → 数据库升级 → YOLO/OCR 预热（带进度回调）→ 主窗口 |
| 测高主流程 | [Core/measurement/](Core/measurement/) | 交底书步骤 A~F：预处理 → 检测 → 水线 → 参数 → 测高 → 改正；`geometry.py` 为针孔模型与四坐标系变换 |
| 检测引擎 | [Core/measurement/detector.py](Core/measurement/detector.py) | YOLO11 推理、双通道预处理、逐船测高、跟踪/分割/姿态接入、可视化绘制 |
| 分割 | [Core/segmentation/](Core/segmentation/) | 步骤 F1：HED 边缘先验 + Mask R-CNN/SFT + 精确轮廓 → Δh_edge（无权重时 GrabCut 兜底） |
| 跟踪 | [Core/tracking/](Core/tracking/) | 卡尔曼 + 匈牙利匹配 + 马氏距离门控的跨帧连续航迹，高度 EMA 平滑 |
| 误差改正 | [Core/correction/](Core/correction/) | 步骤 F：**只保留两项**——边缘 e1（分割+光流的上下边缘精化）与姿态 e2（ORB+本质矩阵，H/cosθ）；相机倾角与镜头畸变 e3 因依赖写死的经验常数而**默认关闭**；终式 H=(h+e1+e2+e3)·d/f |
| 参数 | [Core/camera/params_parser.py](Core/camera/params_parser.py) | 内参 K 构建（FOV / 物理焦距两条互逆路径）、参数合法性校验、投影/反投影 |
| OSD 识别 | [Core/ocr/](Core/ocr/) | 拆分后的 OCR 包：`types.py`(数据结构) / `paths.py`(模型路径) / `backend.py`(RapidOCR ONNX) / `parser.py`(纯正则解析) / `recognizer.py`(ROI 识别与合并) |
| 水线 | [Core/waterline/optical_flow.py](Core/waterline/optical_flow.py) | 船底先验锚定的 ROI 内 CLAHE + Canny + **逐行结构密度剖面** → 密度**塌陷处**即船-水交界（亚像素）+ 拟合水平线 + **算出来的置信度** + 按 track_id 的 EMA 平滑 |
| 增强 | [Core/enhancement/image_enhancement.py](Core/enhancement/image_enhancement.py) | 暗通道去雾、CLAHE、直方图、三种去噪、三种锐化 |
| 超分 | [Core/superresolution/super_resolution.py](Core/superresolution/super_resolution.py) | Bicubic / Lanczos / INTER_AREA（深度学习为占位） |
| 测距 | [Core/distance/integrated_distance_calculator.py](Core/distance/integrated_distance_calculator.py) | AIS CSV 索引、轨迹去噪、按时间线性插值/外推、Haversine |
| 硬件 | [Core/hardware/hardware_interface.py](Core/hardware/hardware_interface.py) | 激光/云台/相机的串口·网络·模拟三态接口与统一管理器 |
| 持久化 | [Core/database/](Core/database/) | measurements 表 + tracks / track_observations 表（航迹与逐帧观测落库） |
| 路径 | [Core/utils/app_paths.py](Core/utils/app_paths.py) | 冻结/源码双形态的资源与用户数据目录解析；`list_model_files()` 扫描 `models/` 目录下的**检测**权重，`list_segmentation_model_files()` 扫描 `*-seg.*` **分割**权重 |
| UI | [UI/main_window.py](UI/main_window.py) | 主窗口骨架（仅 __init__ 与通用工具），业务逻辑在 [UI/mixins/](UI/mixins/) 七组 mixin |
| UI | [UI/threads/](UI/threads/)、[UI/panels.py](UI/panels.py)、[UI/dialogs.py](UI/dialogs.py)、[UI/style.py](UI/style.py) | 视频/图片线程、结果面板、对话框；`style.py` 为 macOS Sonoma/Sequoia 设计系统（设计令牌 + 统一 QSS，界面代码零硬编码颜色） |
| UI | [UI/progress_window.py](UI/progress_window.py) | 无边框启动进度窗 |
| 训练 | [training/](training/)、[docs/YOLO11n模型训练操作说明.md](docs/YOLO11n模型训练操作说明.md)、[data_cfg/](data_cfg) | YOLO11 训练 / 验证 / 数据集体检（与主程序完全解耦） |
| 测试 | [tests/](tests/README.md)、[tools/verify_measurement.py](tools/verify_measurement.py)、[tools/acceptance_test.py](tools/acceptance_test.py)、[tools/acceptance_chain.py](tools/acceptance_chain.py)、[tools/font_render_audit.py](tools/font_render_audit.py)、[tools/audit_interfaces.py](tools/audit_interfaces.py) | pytest 分层用例 + 企业验收套件（63 项，A~J 十组）+ 全业务链路（47 项）+ 字体渲染体检（27 项）+ 补充组件体检（57 项）+ 9 个 `verify_*` 套件（583 项，含测高链路自检 45 项）+ 第二轮需求专项（53 项）+ 第四轮需求专项（41 项）+ 第五~七轮专项（81 项）+ 第八轮专项（47 项）+ 第九轮专项（36 项）+ 第十轮专项（30 项）+ 第十一轮专项（34 项）+ 第十八轮专项（33 项，邮箱预警通知整条移除）+ 第十九轮专项（69 项，13 条需求落地）+ 第二十轮专项（85 项，10 条需求落地）+ 第二十一轮专项（66 项，6 条需求落地）+ 第二十二轮专项（109 项，12 条需求落地）+ 第二十三轮专项（51 项，4 条需求落地）+ 第二十四轮专项（53 项，4 条需求落地）+ 第二十五轮专项（28 项，4 条需求落地）+ **第二十六轮专项（67 项，5 条需求落地）** + **第二十七轮专项（34 项，5 条需求落地）** + **第二十八轮专项（74 项，7 条需求落地）** + **第二十九轮专项（84 项，3 条需求落地）** + **第三十轮专项（48 项，2 条需求落地）** + **第三十一轮专项（38 项，2 条需求落地）** + **第三十二轮专项（45 项，1 条需求落地）** + **第三十三轮专项（36 项，2 条需求落地）**，合计 **2010 项全通过**（另 `pytest tests/` 34 项，合计 **2044 项**，**36 个计数套件**）；接口静态体检另扫 138 处 `connect()` |
| 工具 | [tools/](tools/README.md) | 项目整理、AIS 时间平移、OCR 模型准备、技术文档生成 |
| 打包 | [packaging/ShipHeight.spec](packaging/ShipHeight.spec)、[packaging/rthook_torch.py](packaging/rthook_torch.py)、[packaging/ShipHeight.iss](packaging/ShipHeight.iss) | PyInstaller 大包直拷策略 + DLL 预加载 + Inno Setup 安装包 |

> Core 根目录不再保留扁平模块，实现全部收在子包里；
> 导入请直接写 `from Core.measurement.detector import ShipDetector`、
> `from Core.correction.height_corrector import HeightErrorCorrector` 等。

---

## 三、已完整实现的功能

以下条目标注为「完整」表示**逻辑闭合、端到端可跑、有明确实现**，不是桩代码。括号内为关键代码位置。

### 3.1 检测与跟踪

| 功能 | 状态 | 说明 |
|---|---|---|
| YOLO11 船舶检测 | ✅ 完整 | 单类别（`class_id=0`），置信度/最小面积/高宽比三重过滤（[detector.py:1045-1051(Core/detector.py#L1045-L1051)） |
| 双通道预处理 | ✅ 完整 | **AI 通道**（保守增强，保证测量不跳变）与**显示通道**（强增强，追求观感）并行产出，[detector.py:465-586(Core/detector.py#L465-L586) |
| 尺寸回映射 | ✅ 完整 | 增强/超分导致分辨率变化时，`scale_x/scale_y` 把框坐标精确映射回原图，保证测角使用原始像元 |
| 模型热切换 | ✅ 完整 | 下拉框 + 自定义 `.pt` 导入，`load_model(None)` 可回退默认权重 |
| 多目标跟踪 | ✅ 完整 | [Core/tracking/](Core/tracking/)：8 维状态卡尔曼预测 + **匈牙利匹配**（`scipy.optimize.linear_sum_assignment`）+ IoU/中心距代价 + 马氏距离卡方门控；航迹状态 tentative/confirmed/lost，检测结果里带 `track_id`，UI 显示「航迹ID + 状态」 |
| **航迹尾迹（过去几个时刻的轨迹）** | ✅ 完整 | [Core/measurement/detector.py](Core/measurement/detector.py) `get_track_trails()` + [Core/measurement/drawing.py](Core/measurement/drawing.py)：只画**真实检测**过的位置（卡尔曼预测点不画，免得让人误以为船真去过那儿）；"确定是同一条船"的判据是**至少 2 次一致关联**（`trail_min_hits`，可调），画最近 `max_trail_points` 个点、最多 `max_trails` 条尾迹；锚点取**船尾顶点**；画成**点表示**（第十七轮回退，见 §3.26）—— `cv2.polylines()` 把历次检测框的船尾顶点连成一条细折线，`cv2.circle()` 在**每个顶点**画一个实心圆点（一次检测 = 一个点），**无色带填充、无残影框、无方向箭头、无采样点** |
| 航迹落库 | ✅ 完整 | [Core/database/](Core/database/)：`tracks`（汇总）+ `track_observations`（逐帧观测），`track_uid = "<session>:<track_id>"` 全局唯一，重复写同一帧保持幂等 |
| 图像分割（F1） | ✅ 完整 | [Core/segmentation/](Core/segmentation/)：HED 边缘先验 + Mask R-CNN/SFT 融合；无权重时 GrabCut 兜底，合成场景下上下边缘定位误差 ≤ 2 px |
| 姿态改正（F2） | ✅ 完整 | [Core/correction/attitude.py](Core/correction/attitude.py)：ORB → 暴力汉明 → KNN 比率测试 → 八点法本质矩阵 → `recoverPose` 求 R,t → SVD 分解欧拉角 → 单应矩阵透视校正；参考帧策略见 [3.17](#317-姿态改正的工作流参考帧与距离优先级2026-11-27) |
| 多目标排序 | ✅ 完整 | 按框中心与光心 `c_x` 的距离排序，最居中的船排第一，符合"主目标"业务直觉 |

### 3.2 参数获取（三条独立通道）

| 通道 | 状态 | 说明 |
|---|---|---|
| OSD OCR 识别 | ✅ 完整 | RapidOCR + 本地 ONNX（PP-OCRv4 det/rec + cls），**完全离线**；3 个固定 ROI（左上时间/右上角度焦距/中下距离）+ 核心参数不足 2 项时全图兜底（[Core/ocr/recognizer.py](Core/ocr/recognizer.py)） |
| 正则鲁棒解析 | ✅ 完整 | 时间（4 种模式 + 宽松兜底，含 O↔0、I↔1、Z↔2、S↔5 混淆纠正）、焦距、FOV、云台复合角、变倍三值、激光距离（含 km→m），[Core/ocr/parser.py](Core/ocr/parser.py) |
| 手动参数修正 | ✅ 完整 | 勾选后覆盖 OCR，支持 `307.840/-0.640`、`8.26/10.00/1.0` 复合格式，并即时重算已显示结果 |
| 内参双向推导 | ✅ 完整 | 有 FOV → 反算 f_y；只有 f_mm → 借传感器宽度反推 f_y 并回写 FOV（[detector.py:183-262(Core/detector.py#L183-L262)） |
| 参数合法性校验 | ✅ 完整 | 焦距/FOV/光心/云台角范围、K 行列式非奇异、K 维度检查 |

### 3.3 水线提取

> ⚠️ **第十轮重写了本节**：旧实现取"水平边缘密度**峰值行**"，实测**不正确**（落在船体结构密集带中部，
> 真实样例上旧水线落在 573~578 一带而真实船底 ≈ 592，测高偏矮约 10%）。现改为「**船体结构密度塌陷法**」。

| 功能 | 状态 | 说明 |
|---|---|---|
| ROI 定位 | ✅ 完整 | **ROI-B：恒以检测框底边 `y2` 为锚** —— 向上 **30** / 向下 **15** 像素（合计 45 px 高）、左右各外扩 10 像素（[Core/waterline/optical_flow.py](Core/waterline/optical_flow.py) `get_waterline_search_roi`）；分割出的船底**降级为"先验"**，只参与置信度与验收闸门，**不再决定 ROI**（第十七轮，见 §3.26） |
| 密度剖面分析 | ✅ 完整 | ROI 内 CLAHE → 高斯(5,5) → Canny(20,80) → 闭运算(3×3) → 逐行边缘密度 `p[r]`（3 点平滑）；峰值行以上一半划出**船体结构带**，`level` = 该带中位数 |
| 水线定位（塌陷法） | ✅ 完整 | 自峰值行**向下**找第一行跌破 `0.5·level` 的**密度塌陷处**（船-水交界），两行间线性插值给亚像素；**持续性校验**（其后 3 行均值 ≤ `0.6·level`）不满足则**不给水线**；交界行附近边缘点用 `fitLine` 拟合水平线，斜率 > 0.3 时退回交界行 |
| 置信度 | ✅ 完整 | **算出来的**：`0.45·对比度 + 0.20·边缘支撑 + 0.35·先验一致性`（`c_prior = exp(-(Δ/12)²)`，无先验取 0.7）—— 真实样例实测 **0.865**（有先验）/ **0.809**（无先验） |
| 独立开关 | ✅ 完整 | `ShipDetector.use_waterline_detection`（默认 **开**）+ 界面「边缘优化（水线 / 光流）」下的**「船体水线检测」复选框**，**与光流解耦** |
| 逐目标 EMA 平滑 | ✅ 完整 | 按 `track_id` 维护独立历史；**距离自适应 alpha**（1 km 0.25 → 4 km+ 0.05）；单帧跳变 > 12 px 时 alpha×0.3 抑制离群 |
| 跳变保护 | ✅ 完整 | 精化水线偏离参考底边超过框高一定比例则丢弃本次修正 |
| ROI 可视化 | ✅ 完整 | 蓝色虚线 ROI + 红色水线 + 右侧 callout 标签 + 引出箭头，字号随图像宽度自适应 |

### 3.4 AIS 测距

| 功能 | 状态 | 说明 |
|---|---|---|
| CSV 索引与去噪 | ✅ 完整 | `mmsi → 轨迹` 字典；按时间排序后剔除"瞬时航速 > 100 m/s"的跳点；兼容 NMEA 度分格式（>90/180 时自动转换） |
| 时间插值 | ✅ 完整 | `bisect` 定位 + 前后点线性插值；两端各支持 **5 分钟外推**；时间断层给出明确原因文案 |
| 大圆距离 | ✅ 完整 | Haversine，球面距离 |
| 视频动态同步 | ✅ 完整 | 用 OCR 首帧 OSD 时间 + `CAP_PROP_POS_MSEC` 锚定绝对时间轴，逐帧反查 AIS 距离（[main_window.py:587-627(UI/main_window.py#L587-L627)） |
| 图片 AIS 联动 | ✅ 完整 | OCR 出时间 → 自动算距 → 点击「执行综合测量」出高度 |

### 3.5 图像增强与超分

| 功能 | 状态 |
|---|---|
| 暗通道先验去雾（含引导滤波/中值快速两档） | ✅ 完整 |
| 大气光估计（避开 OSD 区域 + 跨帧 EMA 防闪烁） | ✅ 完整 |
| CLAHE / 直方图均衡 / 自动对比度 | ✅ 完整 |
| 高斯 / 双边 / 非局部均值去噪 | ✅ 完整 |
| Laplacian / 高提升 / 反锐化掩模三种锐化 | ✅ 完整 |
| Bicubic / Lanczos / INTER_AREA 超分 | ✅ 完整 |
| 增强质量评分（梯度 + 对比度） | ✅ 完整 |

### 3.6 工程化

| 功能 | 状态 | 说明 |
|---|---|---|
| 视频异步架构 | ✅ 完整 | 播放线程与**检测线程**、**OCR 线程**解耦；检测结果通过数据信号回传、画面始终由播放线程渲染，规避 stale frame 闪烁（[main_window.py:551-585(UI/main_window.py#L551-L585)） |
| 检测频率可调 | ✅ 完整 | 1/2/5/10 Hz，按 `fps/detect_hz` 换算跳帧间隔 |
| 播放精确控速 | ✅ 完整 | 用「理论帧时刻 − 实际耗时」动态 `msleep`，追赶/等待双向调节 |
| 进度条拖动 | ✅ 完整 | 拖动即暂停 → 松手 seek → 恢复；seek 后重置 OCR 计时器（修复回拖导致的 OCR 死锁） |
| 图片两阶段流水线 | ✅ 完整 | Phase-1 只跑 OCR（秒级回报时间/参数），Phase-2 跑 YOLO 出标注图（[main_window.py:714-796(UI/main_window.py#L714-L796)） |
| 数据库 | ✅ 完整 | 建表 + 自动加列（`source_type`、`mmsi`）+ 时间/高度/来源三条件查询 + 单条删除 + 时间范围批删 |
| 双份归档 | ✅ 完整 | 同时写 SQLite 与 `measurements_YYYYMMDD.csv`（UTF-8 BOM，Excel 直开） |
| CSV 导出 | ✅ 完整 | 按当前查询条件导出，字段做了 `None`/`—` 安全格式化 |
| 启动体验 | ✅ 完整 | 无框启动窗 + 分阶段进度；OCR 用 1280×1024 合成图**深度热身**，消除首图卡顿 |
| 打包 | ✅ 完整 | PyInstaller 对 torch/ultralytics/cv2 等重包采取"整包直拷 + 排除分析"策略，`rthook` 预加载 `c10.dll` 等以暴露真实加载错误；Inno Setup 生成安装包 |
| 训练 | ✅ 完整 | 独立 CLI 训练脚本（`training/`）+ 数据集体检，训练完自动回拷 `best.pt` 到 `models/` |

### 3.7 界面

8 个 Tab：检测结果（①图像信息 → ②手动修正 → ③AIS 距离 → 综合测量 → 硬件接口 → 船舶结果）、误差改正、增强功能、测量记录、数据库查询、**精度统计**、**超限预警**、**设置**。支持拖拽导入、上/下一张图片、模型切换、检测频率、硬件连接参数配置。

**视觉规范（macOS Sonoma / Sequoia）**：全部样式集中在 [UI/style.py](UI/style.py)，界面代码里不再有硬编码颜色。

| 维度 | 规范 |
|---|---|
| 字体 | SF Pro → 苹方 → 微软雅黑 UI 回退，基础字号 13px（macOS 系统字号） |
| 语义色 | 强调蓝 `#007AFF`、成功 `#34C759`、警告 `#FF9F0A`、危险 `#FF3B30` |
| 层次 | 窗口底 `#F2F2F7`、卡片纯白、分隔线 `#E5E5EA` |
| 圆角 | 按钮/输入框 8px，卡片与分组框 12px |
| 控件 | 下划线选项卡、无网格表格、12px 悬浮细滚动条、macOS 风格勾选框/单选框/滑块 |
| 反馈 | hover 提亮、pressed 压深、focus 3px 半透明聚焦环 |
| 深色模式 | [UI/style.py](UI/style.py) 内置 `DARK` 令牌，`get_stylesheet(dark=True)` 一行切换 |

**高 DPI 与字号缩放（2026-11 修复，2026-11-27 再调整）**：

- 启动前开启 `AA_EnableHighDpiScaling` + `AA_UseHighDpiPixmaps`，Windows 缩放 200% 时
  界面按 2× 像素渲染（不再糊），几何尺寸按逻辑像素算。
- 顶部提供 **界面缩放滑块**，**50% ~ 150% 连续可拖动**（步长 5%），
  设置页里也有一份，两边实时同步。
  字体、间距、内边距、圆角**一起**按比例变（`UI/style.py: scale_px()`）。
- 切换缩放会**重建整个界面**并保留用户当前状态（各开关、选中模型、
  当前选项卡、手动参数、已显示画面）。这是必须的：布局里大量尺寸是
  构建时用 `scale_px()` 算出的固定像素，只换字体不重建的话，
  字变大了、框没变大，文字就会被裁掉半截。
- 因为重建会销毁正在拖的滑块，拖动过程中**只更新百分比读数**，
  松手（或停手 0.4 s）才真正重建 —— 否则拖到一半手感就断了。
- 字号基准也整体调小了一档（正文 15px → 13px ≈ 10pt，标题 24px → 20px），
  数据密集型界面里同一屏能多显示约 15% 的行。

**标注绘制（macOS 视觉规范）**（[Core/measurement/drawing.py](Core/measurement/drawing.py)）：

- 检测框 = **深色描边光晕 + 圆角矩形 + macOS 四角括号**，任何底图上都清晰。
  光晕只比主框宽 1~2 px：早先宽到 5 px，深色描边本身变成一条粗黑杠，
  反而把目标轮廓糊掉。
- **配色降饱和**（2026-11-27）：航迹色板由 macOS 系统色（RGB 0,122,255 /
  255,159,10 …，饱和度 100%）换成**低饱和工程色**（饱和度 40%~55%）。
  原来的色板压在海面实景上非常刺眼，几条船并排时整幅画面像被霓虹灯刷过；
  现在色相仍然拉开（相邻航迹能互相区分），但整体是"仪器"而不是"广告"。
  分割边缘（橙）、水线（红）、水线 ROI（蓝）同步降饱和。
- **字号整体下调、卡片改为紧凑三行**（2026-11-27）：正文基准 16px → 13px，
  1080p 下数值行 17px → 15px、脚注 14px → 12px；标签卡由 5 行改成
  "标题 + 数值行 + 说明行"三行，卡片高度从 ~110px 降到 ~60px ——
  以前小船会被整张卡片盖住，反而看不清框住的到底是哪条船。
- 摆位顺序：**框上方 → 框下方 → 框内顶部**。上方放不下时优先放到框**下方**
  （船体上方通常就是天空，压在船上的面积最小），并用连接线把卡片和框角连起来。
- 标签卡内容：状态徽标（暂定/确认/丢失/已移除）、**MMSI 优先**的标识、
  大号粗体高度值 + 距离，**原始高度 / 改正量 / 置信度**合并在第二行
  （画面太窄时优先丢掉"原始"）。
- **历史航迹尾迹**：在船后方画最近 N 条航迹（默认 5，可调 1/3/5/8/12），
  越旧越淡、颜色渐变 —— 全画出来会变成一团乱麻，所以只留最近的。
- **尾迹画在船尾底部**：锚点取每个历史位置的**船尾底部**（落在检测框底边
  下方），整条尾迹是**一条连续的粗曲线**；不再画残影框、方向箭头和采样点 ——
  只留这一条线，才看得出船是怎么走过来的。
- **高度尺寸标注**：机械制图式垂直尺寸线，标出量测区间与高度值；
  左侧放不下时自动改画在右侧，数值做成圆角胶囊（不再是硬邦邦的黑矩形）。
- **图像分割可视化**（`show_segmentation`）：把实例分割掩膜以半透明色块
  （不透明度 0.26 → 0.20）叠回**原图**，并画出精化后的上/下边缘，同时给出
  「分割 ↑3px ↓1px yolo」的徽标 —— 直接看出分割把边缘挪了多少，
  用眼睛就能判断精度有没有改进。

> 不开相机也想核对标注效果？跑
> `python tools/render_label_preview.py`，会在 `out/label_preview.png`
> 生成一张合成画面（白船体 + 海面 + 两条船 + 航迹尾迹）的标注预览，
> 并打印调色板饱和度、字号与**标签遮挡比例**。

**界面体检工具**（[tools/ui_clipping_audit.py](tools/ui_clipping_audit.py)）：

界面截字（文字被控件裁掉）是"看着不专业"的头号来源。体检脚本会**逐个标签页**
切过去检查（早期版本只看当前可见控件，隐藏页从来没被查过），
在 50% / 75% / 100% / 125% / 150% 各档缩放下逐一验证：

```bash
python tools/ui_clipping_audit.py 150     # 检查 150% 缩放
```

覆盖：控件文字截断、换行标签高度不足、卡片内容溢出、表格列被省略号截断。

**存储路径可配置**（设置 → 数据与存储）：数据库文件、日志目录、导出目录
都能改，写入 `preferences.json`，启动时由
[Core/utils/app_paths.py](Core/utils/app_paths.py) 灌回运行时。
默认仍是 `%APPDATA%\ShipHeight\...`（开箱即用）。

**字号与字体的统一治理（2026-11-27）**

- 所有**以像素写死的字号**（Python 侧拼 stylesheet 的那些）统一改走
  [UI/style.py](UI/style.py) 的新接口 `font_px('font_body')` / `font_px('font_caption')` …，
  随界面缩放一起变；`BASE_METRICS` 是唯一的字号真值来源
  （正文 13 / 标签 13 / 脚注 12 / 小字 11 / 小标题 15 / 标题 20 / 大标题 24 / 等宽 12）。
- 布局里写死的固定高度（分组框标题行等）同样改走 `scale_px()`，
  避免缩放后"字变大了但框没变"导致文字被裁。
- 曾经被遮挡的两行控件（标注与航迹显示里的「尾迹长度」「残影数量」）
  拆成**上下两行**摆放，150% 下不再挤在一行里。
  （第七轮起尾迹不再有残影框，「残影数量」下拉框已随之移除。）
- 「误差改正」页新增的「改正参数」卡片与状态行使用可换行的 QLabel，
  体检脚本对可换行标签按 `heightForWidth()` 校验折行后高度是否够放。

**设置页的精简（2026-11-27）**

- 删除了「**自检**」卡片（原为一张罗列环境项的表格）与「**运行环境**」展示 ——
  这类信息对使用者没有决策价值，且自检内容与 `tools/verify_*.py` 重复。
  需要自检时直接跑 `tools/verify_functions.py` 等脚本，输出更详细。
- 设置页现在只保留真正影响运行的项：显示与主题、数据与存储路径、
  相机参数默认、界面缩放、AIS 导入入口。

**AIS 一律手动导入（2026-11-27）**

- 删除了 `find_default_ais_csv()` 与 `integrated_distance_calculator._default_ais_csv()`，
  也删掉了"启动时自动从项目 `data/` 目录挑一个 CSV 载入"的行为。
  硬编码的默认路径在换一台电脑后必然失效，交付包不该带这种假设。
- 现在的行为：界面「设置 → AIS 数据文件」处点「浏览」选文件 → 点「加载数据」；
  启动时状态栏显示"请选择 AIS 数据文件后点「加载数据」"。
- 只保留一个便利项：如果用户上次选过的文件**当前仍然存在**，
  输入框会预填该路径（纯记忆，不是内置默认）。
- 命令行工具 `tools/` 下的 AIS 脚本也改为**必须显式传入 CSV 路径**，
  不再回落到任何内置文件。

### 3.8 交底书步骤对照（A~F）

| 步骤 | 交底书要求 | 本项目实现位置 |
|---|---|---|
| A 预处理 | 暗通道去雾 / CLAHE / 高斯-中值-NLM-双边降噪 / Unsharp | [Core/enhancement/image_enhancement.py](Core/enhancement/image_enhancement.py)，检测器内部双通道（AI 通道保守 / 显示通道强增强） |
| B 检测 | YOLO11n、CIoU、NMS 0.45、置信度 0.25~0.35 | [Core/measurement/detector.py](Core/measurement/detector.py) `_run_detection()` |
| C 水线 | ROI Δp=10~20px、ESPCN 超分、HED、Farneback/LK 光流、Hough(δy=10, Δy=20~30, \|θ−α\|<5°)、加权最小二乘、卡尔曼时序滤波 λ=0.6~0.8 | [Core/waterline/optical_flow.py](Core/waterline/optical_flow.py) + 检测器 `_process_detection()` 步骤 C 段；高度 EMA α=0.6 |
| D 参数 | 内参 K、外参 R\|t、激光距离 D | [Core/camera/params_parser.py](Core/camera/params_parser.py)、[Core/distance/](Core/distance/)、[Core/hardware/](Core/hardware/) |
| E 测高 | 针孔模型 H = h·d/f，四坐标系 WCS/CCS/ICS/PCS | [Core/measurement/geometry.py](Core/measurement/geometry.py)：`PinholeHeightModel` + `wcs_to_ccs / ccs_to_ics / ics_to_pcs / pcs_to_ics` |
| F1 边缘 | HED + Mask R-CNN/SFT + FCN 融合 → 精确轮廓 → 改正后像素高 | [Core/segmentation/](Core/segmentation/)，输出 Δh_edge 进入 e1 |
| F2 姿态 | θ=arcsin(h/d)；>3km 远景为参考图、近景为待校正图；ORB→暴力汉明→KNN 比率测试→八点法本质矩阵→SVD 求 R,t→单应透视 | [Core/correction/attitude.py](Core/correction/attitude.py) `compute_relative_pose()` / `correct_perspective()` |
| F3 终式 | H = (h + e1 + e2 + e3) · d / f | [Core/correction/height_corrector.py](Core/correction/height_corrector.py) `correct_height()`，产出 `error_analysis` |

### 3.9 参数来源优先级（OCR 优先 → 手动兜底）

测高解算所需的参数按下面的顺序取，**OCR 优先**：

| 顺序 | 来源 | 说明 |
|---|---|---|
| 1 | **OCR 识别 OSD** | 画面上的焦距、视场角、云台角、变倍、拍摄时间、激光距离；识别结果自动显示在①框 |
| 2 | **手动输入** | OCR 没识别到（或识别错了）时，②框自动启用并提示补哪几项，填完点「应用手动修正参数」立即重算 |
| 3 | AIS / 硬件距离 | 距离来自 AIS 轨迹插值或激光测距仪，不走 OCR 通道（OSD 上没有距离时） |

实现要点：

- 焦距与视场角**二选一即可**（有焦距反算视场角，有视场角反算焦距），两者都缺才提示；
- 拍摄时间缺失也会提示（AIS 时间匹配要用它）；
- 手动输入框会**预填** OCR 已经识别到的值，用户只需补缺的那几项；
- 手动值优先级最高，填完立即原地重算并刷新结果面板与测量记录。

### 3.10 检测模型与分割模型目录

所有权重统一放在项目根下的 **`models/`** 目录。界面顶部的「检测模型」下拉框直接列出该目录里的**检测**权重
（`best.pt` 排在最前），旁边有「刷新」按钮可重新扫描：

| 位置 | 内容 |
|---|---|
| `models/best.pt` | 自训练权重，训练脚本结束后自动回拷到这里 |
| `models/yolo11n.pt` | 官方预训练权重（**COCO**，class 0 是 person，不是船） |
| `models/yolo11n-seg.pt` | 官方预训练**分割**权重（class 8 = boat） |
| 界面「导入」按钮 | 从其它目录临时导入 `.pt/.pth`（不入 models/ 也能用） |

> **检测与分割权重必须分开选。**
> 检测器按 `classes=[class_id=0]` 过滤预测结果，而 **COCO 的 class 0 是 'person'**——
> 若把 `yolo11n.pt` / `yolo11n-seg.pt` 当检测模型用，检出来的船会是 **0 艘**。
> 因此 [Core/utils/app_paths.py](Core/utils/app_paths.py) 提供了两个互斥的列表函数：
>
> | 函数 | 返回 | 用途 |
> |---|---|---|
> | `list_model_files()` | 排除 `*-seg.*` 的检测权重 | 「检测模型」下拉框 |
> | `list_segmentation_model_files()` | 只返回 `*-seg.*` | 「增强功能 → 图像分割精化上下边缘」里的分割模型下拉框 |
>
> 分割默认使用 `models/yolo11n-seg.pt`（**直接用官方预训练权重，不需训练**）。

`Core/main/main.py` 启动时也按同一规则挑默认检测模型：`models/` 优先 → 项目根 `best.pt` → `runs/detect/*` 最新产物。

### 3.11 硬件接口（预留）

`Core/hardware/` 里的**接口层已经就绪**，为将来"接真实硬件做实时测高"预留：

- 三类硬件（激光测距仪 / 云台控制器 / 相机）的连接 → 读数 → 断连 → 状态上报链路完整；
- 每类都提供 `simulated` 模拟实现，可联调、可写自动化测试；
- `serial` / `network` 分支按**参考协议**实现（激光 `$DIST,1234.5*M`、网络纯数字、云台 Pelco-D），
  接真实设备时只需按厂家协议改 `get_data()` 里的解析，上层调用不动；
- 接口类型既可在构造函数给，也可在 `connect(interface_type=…)` 给（**调用时优先**），
  避免"选了串口、实际连的是模拟设备"这种静默降级；
- `serial` 分支需要 `pyserial`，属**可选依赖**（见 [requirements/requirements-optional.txt](requirements/requirements-optional.txt)）；
  未安装时只有 `simulated` / `network` 模式可用，程序不会因此崩溃。

### 3.12 验收与自检

| 脚本 | 覆盖 | 规模 |
|---|---|---|
| [tools/verify_measurement.py](tools/verify_measurement.py) | 测高链路端到端自检：预处理 → 检测 → 水线 → 参数 → 测高 → 改正 → 绘制 | 45 项 |
| [tools/acceptance_test.py](tools/acceptance_test.py) | 企业验收套件，分 A~J 十组：结构与代码组织、OCR 解析单元、OCR 真实引擎、检测测高、跟踪、数据库、硬件、几何终式、UI 冒烟（含图片/视频端到端、模型列表、OCR 缺参兜底、**记录 CSV 的空值容错**）、工程规范 | 63 项 |
| [tools/verify_functions.py](tools/verify_functions.py) | **功能正确性独立复算**：用闭式解 / 手算值交叉验证测高、AIS、跟踪、改正、数据库、超分、分割、OCR，并含历轮缺陷修复的回归项 | 135 项 |
| [tools/verify_metrics.py](tools/verify_metrics.py) | 精度统计引擎 + 统计面板：时序抖动、误差计算、汇总评级、数据库往返、面板渲染 | 60 项 |
| [tools/verify_metrics_db.py](tools/verify_metrics_db.py) | 指标数据库：建表、写入、查询、汇总的一致性 | 69 项 |
| [tools/verify_alert.py](tools/verify_alert.py) | 超限预警 + MMSI 统一标识：等级判定（绝对高度）、旧倍数配置迁移、联系人匹配、配置持久化、事件落库与检索/复位/汇总、检测器集成、跨会话 ID 稳定性、**AIS 距离 → 综合测量联动** | 82 项 |
| [tools/verify_intrinsics.py](tools/verify_intrinsics.py) | **相机内外参独立复算**：视场角轴向换算、焦距/视场角二选一、两条路径同解、参数校验、焦距×视场角一致性自检、R 正交与 det=+1、投影/反投影互逆、四坐标系互逆、缺测距不编造高度、OCR 轴向识别与云台角不丢、**实机 OSD 文本 → 内参全链路** | 68 项 |
| [tools/verify_prefs_theme.py](tools/verify_prefs_theme.py) | 偏好持久化 + 主题系统：读写往返、坏配置兜底、跟随系统/明亮/黑暗切换、富文本令牌跟随主题、界面缩放滑块 | 51 项 |
| [tools/ui_clipping_audit.py](tools/ui_clipping_audit.py) | **界面截字体检**：逐个标签页检查文字截断、换行裁切、卡片溢出、表格列省略，多档缩放各跑一遍 | 190 控件 × N 档 |
| [tools/acceptance_chain.py](tools/acceptance_chain.py) | **全业务链路端到端**：视频读取 → YOLO 检测 → 目标跟踪 → 轨迹绘制 → 边缘提取 ROI → 光流边缘检测 → 超高判定 → AIS 读取 → AIS 视觉时空匹配 → MMSI 关联绑定 → 预警记录保存 → 可视化标注绘图 → 指标计算 → 字体渲染（以 MMSI 413289060 为样本） | 47 项 |
| [tools/font_render_audit.py](tools/font_render_audit.py) | **字体渲染体检**：真中文 TTF / 无豆腐块 / 卡片不出界 / 卡片不重叠 / 有实际墨迹 / 低分辨率自适应 / 统计面板 5 图坐标轴文字不出画布 | 28 项 |
| [tools/acceptance_components.py](tools/acceptance_components.py) | **补充组件体检**：三处导出、主题三态、打包配置、超分降级报告、8 种图像增强、分割/光流各路径、五档缩放界面重建 | 57 项 |
| [tools/repro_matplotlib_crash.py](tools/repro_matplotlib_crash.py) | **原生崩溃复现 / 修复验证**：既能复现（`REPRO_REINTRODUCE_TIGHT_LAYOUT=1`），也能验证规避方案生效（`fixcheck` 档打印 `SURVIVED`） | — |
| [tools/verify_manual_roi.py](tools/verify_manual_roi.py) | **手动画框检测**：画框 / 清空 / 计数、框内补检、坐标换算（显示帧 → 检测帧）、不影响自动检测结果 | 23 项 |
| [tools/verify_database_track.py](tools/verify_database_track.py) | **数据库与航迹**：航迹落库 / 查询 / 筛选 / CSV 导出（含航迹列） | 36 项 |
| [tools/verify_round2_acceptance.py](tools/verify_round2_acceptance.py) | **第二轮 19 条需求逐条核验**（在真实运行的窗口上核验，含"检测框"表述与缩放滑块位置） | 53 项 |
| [tools/verify_round4_acceptance.py](tools/verify_round4_acceptance.py) | **第四轮 7 条需求逐条核验**：检测框叠加文本不互相遮挡、姿态改正参考图排除文字/标注特征点、航迹轨迹直接画在船后面、等级下拉与用户自建等级同步、改正前/改正后各用自己的 N 点均值作参考值、检测结果文字一次看全（无横向滚动）、手动绘制的框只作检测范围 | 38 项 |
| [tools/verify_round5_acceptance.py](tools/verify_round5_acceptance.py) | **第五~七轮需求逐条核验**：尾迹锚点/配色/层级、贴边场景标注排版、分割器重试与视频墙钟节流、两个进度条同源、手动画框全链条、尾迹锚点落在船尾**底部**且只留一条粗曲线、检测框下方不再显示分割等信息、范围隐形 | 79 项 |
| [tools/verify_round8_acceptance.py](tools/verify_round8_acceptance.py) | **第八轮 3 条需求逐条核验**：标注重排版（框外单卡 / 4 行 / 放大字号 / 半透明底色 / 无模型名）、船尾航迹（船尾贴水面起点 / 与框同色 / 可配置滑动窗口）、**去除检测框**（画区域 → 彻底去除，自动检测的框也能去掉） | 47 项 |
| [tools/verify_round9_acceptance.py](tools/verify_round9_acceptance.py) | **第九轮 4 条需求逐条核验**：信息卡去绿色状态块（四种状态渲染逐像素一致）、检测框主框 1 px 细线 + 四角括号封顶 28 px、尾迹从检测框**船尾顶点**起笔（不再是底边中点）、尾迹改用独立的**鲜艳**调色板（`TRAIL_PALETTE`，与框色零重叠）；含真实样例视频的端到端可见性核验 | 40 项 |
| [tools/audit_interfaces.py](tools/audit_interfaces.py) | **接口静态体检**：AST 扫描全仓 `connect()`，比对信号发射参数与槽形参个数 | 138 处 connect() |
| [tools/audit_calls.py](tools/audit_calls.py) | **调用点参数体检**：AST 解析 import 关系，判定调用点必填参数是否传齐、有没有多传参数 | 2249 处调用点 |

```bash
python tools/verify_measurement.py          # 测高链路自检
python tools/verify_functions.py             # 功能正确性独立复算
python tools/verify_metrics.py               # 精度统计自检
python tools/verify_metrics_db.py            # 指标数据库自检
python tools/verify_alert.py                # 超限预警 + MMSI 自检
python tools/verify_intrinsics.py           # 相机内外参独立复算
python tools/verify_prefs_theme.py           # 偏好 + 主题自检
python tools/acceptance_test.py             # 全量验收
python tools/acceptance_test.py OCR         # 只跑名称含 OCR 的用例
python tools/acceptance_test.py --no-ui     # 跳过 UI 用例（无显示环境）
python tools/acceptance_chain.py            # 全业务链路端到端
python tools/font_render_audit.py           # 字体渲染体检
python tools/acceptance_components.py       # 补充组件体检
python tools/ui_clipping_audit.py 150       # 界面截字体检（150% 缩放）
python tools/verify_round4_acceptance.py   # 第四轮 7 条需求逐条核验
python tools/verify_round8_acceptance.py   # 第八轮 3 条需求逐条核验
python tools/verify_round9_acceptance.py   # 第九轮 4 条需求逐条核验
```

验收套件不依赖 pytest，可直接 `python tools/acceptance_test.py` 运行，输出逐项 PASS/FAIL 与失败明细。
**2026-11-29 企业验收复测结果：19 个计数套件合计 1075 项全部通过，0 失败**
（63 + 47 + 28 + 57 + 135 + 68 + 45 + 60 + 69 + 51 + 106 + 36 + 23 + 53 + 38 + 79 + 47 + 40 + 30）。
完整验收报告见 [docs/验收测试报告.md](docs/验收测试报告.md)。

### 3.13 精度统计（独立功能栏）

独立 Tab，内嵌 matplotlib（`backend_qtagg`，实时重绘，非导出 PNG）：

- **准确度**需要真值：把已知真值写回样本后计算绝对/相对误差，
  面板显示平均误差、偏差（bias）、最大误差。
- **精密度**不需要真值：同一条航迹的时序抖动（相对前 N 帧均值的偏差），
  用来量化"同一艘船反复测是不是稳定"。
- 样本落库到 `metric_samples` 表；误差改正**开 / 关**两组指标分开统计，
  用来量化"改正到底带来多少收益"。
- 参考真值回写走 `UPDATE`（`update_metric_sample`），不会插出重复行。
- **参考值自动口径**（2026-11-27 新增）：工具条下面一行选
  「前 N 次测量取平均 / 全部测量取平均」（N 默认 10，可在界面上改），
  点「统计」一次算完，把参考值写回样本表并重画全部图表。
  原来只能一格一格手填真值，一条船几十上百帧根本填不完。
- **实时高度曲线**（2026-11-27 新增）：图表区最后一行是「实时高度曲线」，
  每次测量追加一个点（改正前虚线 / 改正后实线），最新一点带数值标注；
  重绘走 250 ms 节流定时器，视频 10 Hz 时也不会卡界面。

### 3.14 超限预警（桥梁净空）

独立 Tab（[Core/alerting/](Core/alerting/)、[UI/panels_alert.py](UI/panels_alert.py)）：

- **桥梁净空**：填通航净空（默认 30 m）；填 0 表示不判定。
  改了净空，各等级阈值按原来的相对档位自动重算。
- **等级按绝对高度分级**（2026-11-27 改）：每一档配一个**绝对触发高度**，
  在表里逐档可改、可增删。默认净空 30 m 时是
  **一级 25 m / 二级 28 m / 三级 30 m** ——
  测得 28.4 m 报二级，测得 31 m 报三级。
  旧配置里的"超阈倍数"在读取时自动换算成绝对高度，不需要手工改。
- **联系人**：姓名 / 电话 / 关注的最低等级；只有达到其关注等级的预警才通知他。
- **记录**：事件写入 `over_height_events` 表，字段 = 时刻、MMSI、高度、
  触发高度、桥梁净空、等级、来源类型、来源文件、帧号、距离、置信度、
  已通知、已复位。
- **只记时刻信息，不存图片快照** —— 视频逐帧截图会迅速吃光内存；
  要回看时按 `source_path` + `frame_index` 回到原视频里翻更省事。
- **复位**只针对超高船舶这一类记录（复位选中 / 全部复位 / 清空已复位），
  不再承担"清空全部跟踪状态"之类的通用职责。

### 3.15 统一身份标识：MMSI

原来数据库里的 ID 每次开新会话都变，是因为它用的是"会话号:航迹号"。
现在：

- 航迹唯一标识改为 **`mmsi:<MMSI>`**（`TrackStore.track_uid()`）——
  同一艘船换视频、换会话，ID 都不变。
- 没有 MMSI 时退回会话内编号（`<session_id>:<track_id>`）。
- 数据库查询页新增 **MMSI 检索框**（前缀匹配，留空查全部）；
  MMSI 列加粗显示，"记录号"只是行号。
- 测量记录不再受"是否开启 AIS 追踪"限制：只要有船号就记上，
  否则同一艘船的记录会散成一片、查不出来。

### 3.16 相机内参 / 外参：口径与本轮修正（2026-11-27 审查）

**统一口径**（`Core/utils/fov.py` 是唯一定义处，OCR 侧与相机侧共用同一份实现）：

| 量 | 定义 |
|---|---|
| 水平视场角 | `fov_h`，OSD 上报的视场角必须先按轴向换算成它 |
| 像元焦距 | `f = (W_img / 2) / tan(fov_h / 2)`，**只由视场角与像幅宽决定** |
| 外参 R | `camera→world`，`R = Rz(pan) @ Ry(tilt)`（scipy 大写 `'ZYX'` = 内旋） |
| 世界→相机 | `P_ccs = R^T (P_wcs − t)`；相机→世界 `P_wcs = R P_ccs + t` |
| 测高 | 逐点射线模型 `h(y) = d·tan(tilt + atan((y − c_y)/f))`，上下边缘相减取绝对值 |

**本轮修掉的四个实质问题**：

1. **"焦距与视场角二选一即可"此前并未实现**：旧代码要求两者**同时**存在才建内参，
   校验器也把"缺焦距""缺视场角"分别判为非法 —— 只要 OSD 少报一项，整个测高就出不来。
   现在有视场角就能定出像元焦距（不需要传感器尺寸），有焦距也能借传感器宽度反推。
2. **视场角的轴向此前被当作水平**：OSD 上报"垂直视场角/对角视场角"时，
   像元焦距会差一个像幅比（16:9 → **1.78 倍**），高度同样差 1.78 倍。
   现在 OCR 侧先识别轴向，相机侧统一换算成水平视场角。
3. **归一化把云台方位角吃掉了**：`"水平角度" → "视场角度"` 的替换让云台水平角再也匹配不到
   （外参丢失）。现在保留为"水平角"：数值 >90° 判为方位角，≤90° 且无其它姿态字段时
   兼作视场角候选（应对"视场角度"被 OCR 误读的情况）。
4. **参数缺失时编造默认值**：`PinholeHeightModel`、倾角改正器、高度改正器在缺少
   测距距离时都默认 **1000 m**（像元焦距默认 **1000 px**），于是参数不全也会算出一个
   看起来正常的"高度"。现在缺失即失效 / 按 0 处理，并由上层明确提示缺参数。

**新增的自检**：`CameraParameterValidator.check_intrinsic_consistency()`
用 `W_sensor = 2·f_mm·tan(fov_h/2)` 反推传感器宽度，超出 2~50 mm 就报"焦距与视场角互相矛盾"。

在**实机样例**上验证（[test_example_data/413289060示例数据.jpg](test_example_data/413289060示例数据.jpg)）：
OSD 原文为

```
云台： 49.120°/-3.400°北偏东49.12
视场角度：13.72°
焦距位置：30mm
放大倍数：2.50/83.33 x1.0
```

解析结果 `f_mm=30.0`、`fov_h=13.72°` → 反推传感器宽度 **7.22 mm**，
正好是 **1/1.8 英寸靶面（7.18 mm）**，像元焦距 `f = 7979.7 px`。
两个 OSD 字段互相印证，说明"视场角 = 水平视场角、焦距 = 物理焦距"的理解是对的，
自检通过（`一致性正常`）。这同时是整条内参链路（OCR → 轴向判定 → 水平化 → 像元焦距）
的一次端到端验证。

**仍然解决不了的（必须由实机标定或厂商资料给出）**：

| 事项 | 现状 | 需要什么 |
|---|---|---|
| 传感器真实宽度 | 只识别到焦距、没识别到视场角时用缺省假设值 7.18 mm（1/1.8"），并打 `sensor_width_assumed` 标记 | 实机标定值，或 OSD 直接报传感器尺寸 / 靶面 |
| 畸变系数 k1/k2 | 镜头畸变**默认不参与**测高（只做检测与提示），因为没有标定数据 | 棋盘格标定或厂商出厂参数 |
| 主点 (c_x, c_y) | 取像幅中心 | 标定结果；广角镜头边缘畸变时中心也不准 |
| 变倍与内参的联动 | 只按 OSD **当前**读到的焦距/视场角计算（样例里 30mm / 13.72° 已含当前变倍状态） | 若某机型的 OSD 报的是**基础**焦距 + 变倍率，需按倍率换算（当前未做） |
| 外参在世界系里的姿态 | R 的相机→世界语义、正交性、det=+1 均正确；但测高链路实际只用 `tilt`（射线模型），`pan` 只进姿态改正 | 若要把外参真正接进测高，需先定义 WCS 的 Z 轴与"图像下方 = 世界上方"的对应关系 |

---

### 3.17 姿态改正的工作流：参考帧与距离优先级（2026-11-27）

这一节把"姿态改正怎么做"和"测高用的距离从哪来"两条链路定死，
避免现场出现"改正量不对""高度算不出来"却说不清原因的情况。

#### 3.17.1 参考帧：视频取**首个远景帧**，图片由用户指定

业务场景是"船开向桥，距离由远及近"，所以远景帧才是姿态基准。

| 模式 | 参考帧来源 | 界面表现 |
|---|---|---|
| **视频** | 系统自动缓存**第一个距离 > 3 km 的帧**并**锁定**（后续更近的帧不会替换它）；该帧同时显示在参考图面板上 | 分屏显示：上/下（或左/右）两块，左侧是"参考帧"，右侧是当前帧 |
| **图片** | 用户手动「载入参考图」（一张远景参考图 + 一张待测图） | 手动指定后**不受 3 km 门限约束**（人工指定 = 用户自己已判断过参考性） |
| **两者都没有** | 无 | 提示「**无参考图片，不进行姿态改正**」，画面**自动收成单幅**，姿态改正显示 **⊘ 未进行（无参考图片）** |

实现要点：

* 参考帧**锁定**在 `ShipAttitudeErrorCorrector._reference_locked`，
  `add_candidate_frame()` 只认"第一个"越过门限的帧 —— 这正是"把**第一个**时刻、距离超过 3 km 的图片保留下来（缓存）"的要求。
* 手动参考图走 `set_reference_image()`；特征点不足（< `min_matches`）时**明确报错**，不静默接受一张废图。
* `clear_reference_image()` 清除后回到"无参考图片"状态。
* 双图匹配点可视化：`match_keypoints()` 返回参考点、当前点与匹配对，
  界面在**两张图上分别画出对应点**，用户能直观看到"是不是真匹配上了"。

#### 3.17.2 测高距离的优先级：AIS → OCR → 没有距离

| 顺序 | 来源 | 说明 |
|---|---|---|
| 1 | **AIS** | AIS 同步出来的距离最实时，优先采用（`distance_source='ais'`） |
| 2 | **OCR** | 没有加载 AIS 时，从**图像下方区域**（ROI `center_bottom = (0.20, 0.60, 0.80, 1.00)`，OSD 上的"激光测距距离"）读数 |
| 3 | 手动固定值 / 硬件测距 | 兜底 |
| 4 | **都没有** | 距离为 0、来源标记 `none` → 界面明确提示「**没有距离，无法计算高度**」，不产出高度值 |

实现要点：

* `ShipDetector._resolve_distance()` 是**唯一**的距离裁决点，返回 `(距离, 来源)`。
* OCR 读到 **0**、负数、NaN 一律视为"没有距离"，**不会**短路掉后面的兜底。
* `params['distance_source']` / `params['has_distance']` 随参数一起下发，界面据此显示来源标签
  （AIS / OCR / 手动 / 固定值 / 激光雷达 / 网络测距 / 无）。

#### 3.17.3 尾迹什么时候会显示

尾迹需要**时间序列**才能画出来，因此：

| 数据源 | 尾迹 |
|---|---|
| 视频 | ✅ 每检测到一帧就追加一个历史点，同一条船画出来就是一条轨迹 |
| 图片**序列**（同一文件夹多张） | ✅ 逐张切换时同样累积 |
| **单张**图片 | ❌ 只有一个时刻，没有"过去"，因此不画（不是 bug） |

切换数据源（视频 ↔ 图片）时会调用 `detector.reset_tracking()`，
否则上一段视频的航迹编号、平滑高度、历史位置会被下一段继承，
尾迹会变成一条横跨两段画面的假轨迹。

### 3.18 原生层崩溃修复：精度统计面板的 matplotlib 实时曲线重绘（2026-11-27 定位 / 2026-11-28 修复）

**现象**：主窗口建好 → 图片端到端检测（OCR + YOLO）→ 精度统计面板登记样本
（拉起 250 ms 的实时曲线重绘定时器）→ 启动视频线程，**进程直接崩掉**：

* 退出码 `0xC0000409`（`STATUS_STACK_BUFFER_OVERRUN`，即 `__fastfail`）
* **stderr 一个字都没有**，Python 层没有异常，`faulthandler` 也抓不到

**根因（已被逐段验证）**：崩溃发生在 **matplotlib 画布重绘**时，不是 OpenCV：

```
图片检测完成
  └─ UI/mixins/result_ops.py::_add_measurement_record
       └─ _record_metric_samples → UI/panels_stats.py 登记样本
            └─ _schedule_live_redraw() → 250 ms QTimer
                 └─ _draw_live_curve() → _plot()
                      └─ fig.tight_layout()   ← 逐个文本算紧包围盒
                           └─ FigureCanvasQTAgg 实际 paint（Agg 渲染）
                                └─ ★ 原生崩溃 0xC0000409 ★
```

`tight_layout()` 会在渲染阶段为**每一个文本对象**计算紧包围盒；
这一步与工作线程（OpenCV / PyTorch / ONNX Runtime）并发时，
matplotlib 的原生层直接 abort。验证矩阵（`tools/repro_matplotlib_crash.py`）：

| 改动 | 结果 |
|---|---|
| 整个关掉 matplotlib（`_HAS_MPL = False`） | ✅ 不崩 |
| 只关掉实时曲线重绘（`_schedule_live_redraw` / `_draw_live_curve` 置空） | ✅ 不崩 |
| 把 `tight_layout` 换成 `subplots_adjust`（固定边距） | ✅ 不崩 |
| 其余任何改动（字体、绘制内容、视频线程、OpenMP、线程数…） | ❌ 仍崩 |

**修复**：`UI/panels_stats.py::_plot()` 不再调用 `fig.tight_layout()`，
改用**固定边距** `fig.subplots_adjust(...)`：

* 图表内容不变，只是把"自动算留白"换成"每张图用预先调好的留白"；
* 代价：留白不再随内容自动收缩 —— 已按本面板 5 张图的实际标签分别配好
  （`_PLOT_MARGINS` / `_PLOT_MARGINS_ROTATED`），
  并由 `tools/font_render_audit.py` 断言"所有坐标轴文字都不出画布"；
* 验证：`tools/acceptance_test.py I` 连续多次通过（修复前 100% 崩溃）。

**关于 `Core/utils/cv_runtime.py`**：该模块**不是**这个崩溃的修复措施
（早先的说明把它归因为"两套 Intel OpenMP 运行时并存"——**该结论已被证伪**：
进程内只有一份 `libiomp5md.dll`，且 `cv2.getNumThreads()` 本来就是 1，
OpenCV 的并行区从未被创建）。代码保留（限制线程数本身无害、行为可预测），
但**模块 docstring 已订正**，避免误导后续维护者。

顺带修掉两处视频线程的资源问题（这两条本身是对的，予以保留）：

* `UI/threads/video.py`：每帧少两次 1080p 整帧拷贝
  （`_current_raw_frame` 与 OCR 输入改为持引用 —— `cap.read()` 每次都会新分配数组，
  且本循环对 `frame` 只读不写；检测路径仍保留拷贝，因为检测链路可能改写像素）
* `UI/threads/video.py`：`finally` 里 `cap.release()` 补 `cap is not None` 保护
  （`VideoCapture` 构造本身抛异常时 `cap` 是 `None`，
  再抛一次 `AttributeError` 会让异常逃出 `QThread.run()` → 进程 abort）

### 3.19 第十轮调整（2026-11-28）：企业验收复测与四处缺陷修复

本轮以「企业项目验收人」身份对全项目做了逐组件复测，共跑出
**727 项断言全部通过**（详见 [docs/验收测试报告.md](docs/验收测试报告.md)）。
过程中发现并修复了 4 处缺陷：

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | 精度统计图表最后一个刻度标签**顶出画布**（`'12'` 的 x1=407 > 画布宽 400） | 右边距 `right=0.97` 不够 —— 刻度标签是以刻度位置**为中心**画的，宽度的一半会伸到坐标区外 | 右边距收至 0.92（旋转标签的"各航迹指标对比"图 0.86），并显式 `holder._canvas.get_renderer()`（matplotlib 3.10.8 的 `buffer_rgba()` 需要 renderer，原先是 `tight_layout()` 的副作用） |
| 2 | OCR 只认出部分参数时**整条测量记录写不进 CSV** | `UI/panels.py::_append_to_file` 直接把可能是 `None` 的值套进 `:.2f`，抛 `TypeError` | 新增模块级 `_num(value, default)` 安全转换；新增回归用例 `I11` |
| 3 | 150% 缩放时「缩放:」「150%」**被裁掉** | 控件只有固定像素宽，缩放后小于 `sizeHint()` | 标题按 `sizeHint().width()`、读数按最长文本 `horizontalAdvance` 设最小宽 |
| 4 | 深度学习超分**无权重时报告不实**（`method` 仍写 `esrgan`） | 降级分支未回填 `method` / `backend` / `fallback_reason` | 降级时如实写 `method='bicubic'`、`backend='interpolation'`，并给出 `fallback_reason` |

另外按需求 #11 清理了**永远走不到**的 OCR 备用分支（交付环境只有 RapidOCR(ONNX) 可用）：
删除 `Core/ocr/backend.py` 的 PaddleOCR / Tesseract 后端、`Core/ocr/paths.py::get_paddleocr_config`
与 `assets/ocr_models/PaddleOCR.yaml`，并把 `Core/ocr/types.py::OCRBackend` 收口为 `AUTO / RAPID / NONE`。
顺带修掉一处死路径缺陷：`get_ocr_model_dirs()` 原先指向**根本不存在的** `PP-OCRv5_server_det/rec` 目录，
已改为真实的 `assets/ocr_models/onnx`。删除后回归 6 个套件全绿。

新增的验收工具：

| 工具 | 用途 | 用例数 |
|---|---|---|
| `tools/acceptance_chain.py` | **全业务链路端到端**（视频读取 → YOLO → 跟踪 → 轨迹 → ROI → 光流 → 超高判定 → AIS → 时空匹配 → MMSI 绑定 → 预警入库 → 标注绘图 → 指标计算 → 字体渲染），以 MMSI 413289060 为样本 | 47 |
| `tools/font_render_audit.py` | **字体渲染体检**：真实中文 TTF / 无豆腐块 / 卡片不出界 / 卡片不重叠 / 有实际墨迹 / 低分辨率自适应 / 统计面板 5 图坐标轴文字不出画布 | 28 |
| `tools/acceptance_components.py` | **补充组件体检**：三处导出、主题三态、打包配置、超分降级报告、8 种图像增强、分割/光流各路径、五档缩放重建 | 57 |

`tools/acceptance_test.py` 由此前的 62 项增加到 **63 项**（新增 `I11`）。
`tools/repro_matplotlib_crash.py` 增加 `fixcheck` 档（打印 `SURVIVED`）与
`REPRO_REINTRODUCE_TIGHT_LAYOUT=1` 反向对照开关。


### 3.20 第十一轮调整（2026-11-29）：第五轮 5 条需求落地 + 复审新发现 8 处缺陷

本轮针对现场提出的 **5 条需求**逐条落地（不改需求、不简化实现），
复审与回归中另发现并修复 **8 处**此前未真正落地的缺陷；
新增 `tools/verify_round5_acceptance.py`（**76 项断言**）逐条回归，
全量自动化回归 **955 项断言 0 失败**（详见 [docs/验收测试报告.md](docs/验收测试报告.md)）。

| # | 需求 | 落地方式 |
|---|---|---|
| 1 | **历史轨迹可视化**：在船的末尾/底部，用与检测框相同的颜色表示 | 尾迹锚点取**船尾**（沿运动方向的后端点、贴水面；方向未知时退回底边中点）并沿外法向下沉；轨迹线**画在检测框之上**（画在框下会被框线整条盖住）；检测框与尾迹**共用同一张调色板**，同航迹同色（锚点算法见 §3.21，第七轮再细化为"船尾**底部**、只留一条粗曲线"，见 §3.22） |
| 2 | **高度显示不被遮挡、底部分割信息要恢复** | 高度胶囊按"整块矩形不压框"定位（第七轮再补上"几何先画、文字后画"的两阶段绘制，见 §3.22）；底部的分割徽标在第七轮已**整体删除** —— 检测框下方不再显示分割等信息 |
| 3 | **每个功能都能正常使用**（分割换一个视频就不生效、疑似电脑卡） | ① 分割器加载失败不再是**永久**的：改为冷却 20 秒后自动重试（原先一次失败整个会话都放弃分割）；② 视频检测由"每 N 帧一次"改为**墙钟节流**，检测频率恒等于配置的 `detect_hz`，不再因卡顿而反向升频抢 CPU；③ 删除检测后**回滚功能开关**的逻辑，图像链路主动把分割开关同步给检测器 |
| 4 | **两个进度条保持一致进度**（百分比条偏快） | 根因是几何：滑块填充段比槽短一个手柄宽度（14 px），而进度条填满整个控件。现改为**同一个比例驱动两条**，滑块量程固定千分比（换视频不用换量程），百分比条右侧让出一个手柄宽度使两者填充终点落在同一像素；时间标签同样由该比例换算 |
| 5 | **手动画框 → 框内检测 → 标注模型检出的框（没船就不标注）并显示检测结果** | 绘图侧本已按"用户画的框只作范围指引、画出的是模型检出的框"实现；本轮补齐显示链路：视频异步信号扩为 5 路参数把框内结果送出、界面写进结果面板、状态栏显示"检测框内另检出 N 艘"、结果面板新增「检测框 1 内船舶 1」卡片（航迹号「框1 内 #2」、来源说明「手动检测框内检测」）并与自动检测结果同时显示 |

复审中另外发现并修复的 **8 处**缺陷（详见 [docs/整理说明.md](docs/整理说明.md) §20.2）：

| 编号 | 现象 | 修复 |
|---|---|---|
| **F42** | 两船相邻时，一艘的高度胶囊 / 水线文字压在**另一艘的检测框**上 | 摆位函数新增 `avoid`，把其它船的检测框传进去，两侧都撞上时取重叠面积小的一侧 |
| **F43** | 自动检测的船在结果面板里航迹号被显示成「框0 内」 | `roi_index` 默认 `-1` 不该当成"框 0 内的船"，判断改为 `>= 0` |
| **F44** | 视频链路改检测框后画面不立刻刷新 | 新增 `_force_detect` 标志，下一帧无条件触发一次检测 |
| **F45** | 拖动进度条到最开头（0 帧）跳不过去 | 跳转判据改用独立的 `_should_seek` 标志 |
| **F46** | `_detect_frame_counter` 已无用却仍被维护 | 删除计数器与全部写入点，提示文案同步改为"每 N 秒检测一次" |
| **F47** | 图像链路的"分割"开关对检测器不生效 | 图像线程每次处理前同步 `detector.use_segmentation` |
| **F48** | 每次检测后功能开关被回滚 | 删除回滚逻辑 |
| **F49** | 分割器一次加载失败后整个会话都不再分割 | 改为冷却 20 秒后自动重试，切换权重时清零冷却计时 |

新增的验收工具：

| 工具 | 用途 | 用例数 |
|---|---|---|
| `tools/verify_round5_acceptance.py` | **第五轮 5 条需求逐条核验**：尾迹锚点/配色/层级、6 种贴边场景的标注排版、分割器重试与视频墙钟节流、两个进度条同源、手动画框全链条（绘图 → 面板 → 视频信号 → 图片链路）+ 第六、七轮反馈 | 78 |

`tools/verify_manual_roi.py` 同步了检测触发判据（帧计数器 → `_force_detect` 标志）。
排障期的 8 个 `tools/_probe_*.py` 临时脚本与 `logs/probe_render/` 已删除。


### 3.21 第十二轮调整（2026-11-29）：尾迹锚点改到船尾 + 手动范围在画面中可见

现场两条反馈，本轮逐条落地（`tools/verify_round5_acceptance.py` 断言 76 → **83**）。

> ⚠️ **本节部分结论已被第七轮推翻，最终状态见 [§3.22](#322-第十三轮调整2026-11-29第七轮反馈逐条收干净只留要的那几样)。**
> 第 2 条把手动范围改成"高饱和亮紫红、画完框立刻可见"，恰恰是用户明确否定的做法
> ——第七轮已把范围可视化**整体删除**，范围回到**完全隐形**。

| # | 反馈 | 根因 | 落地方式 |
|---|---|---|---|
| 1 | **"尾迹不在底边中点，而是在船运动方向的尾部的点处，即船的末尾显示（最好可以用粗一点的曲线表示）"** | 锚点写死为"检测框下边缘中点"（`_trail_anchor`），不管船往哪儿走，尾迹都从框底中间往外拖 | `_trail_anchor(rect, direction)` 改为按**运动方向**取船尾：向右行驶→框的**左下角**、向左→右下角、向上→下边中点、向下→上边中点；方向由相邻历史框的位移算出（船停住的那几帧沿用上一次有效方向），并同时返回该点的**外法向**，尾迹沿外法向从船尾往外拖；方向完全未知时才退回底边中点。线宽由 `max(2, base+1)` 提到 `max(5, base*3)`，并在拐角补圆头，整条尾迹是**连续的粗曲线**而不是一节一节的短线（第七轮再把锚点细化为**船尾底部**、并删掉残影框与箭头，见 §3.22） |
| 2 | **"绘制矩形框时，框定的范围并不显示在画面中"** | ① 范围指引的颜色是低饱和紫灰 `(150,110,160)`、线宽 1 px，画在海面上几乎看不见（实测整条范围只有 814 个近色像素）；② 范围指引只在**框内检出船之后**才画（`draw_roi_results` 拿到 `_last_roi_results` 才画），用户画完框的一瞬间画面上什么都没有 | 颜色改为高饱和亮紫红 `BGR(215,70,245)`、线宽加倍、四角加粗角标、标签改成**带底色的"范围 n"色块**（且贴在矩形**外侧**，绝不污染框内）；新增公开函数 `draw_roi_ranges()`，视频线程**无条件**调用（画完框立刻可见，与框内有没有检出船无关），图片链路同样补上；`draw_roi_results()` 增加 `draw_ranges` 参数避免画两遍。实测同一条范围由 814 → **2772** 个醒目像素，且位置与用户所画矩形一致 —— **⚠️ 本做法第七轮已撤销，范围重新变为隐形** |

### 3.22 第十三轮调整（2026-11-29）：第七轮反馈逐条收干净，只留要的那几样

现场 **5 条**反馈，本轮一条一条改（`tools/verify_round5_acceptance.py` 新增「第七轮」一节，
断言总数 **78 项**，0 失败）。

| # | 反馈 | 根因 | 落地方式 |
|---|---|---|---|
| 1 | **"yolo检测框信息下方不再显示分割等信息"** | 上一轮为"把分割徽标挪到不压任何东西的位置"做了整套候选位置搜索（`_draw_segmentation_badge` + `_flat_card`），但用户要的根本不是"挪位置"，是**别显示** | **整体删除** `_draw_segmentation_badge` / `_flat_card` 两个函数及全部调用点；检测框下方不再出现任何分割信息 |
| 2 | **"MMSI、置信度、高度等存在部分字体会被框遮挡"** | ① 每艘船是"画框 → 画自己的文字"**逐艘交替**的，后画的框线会压住先画好的卡片；② 信息卡片底板 `alpha=232`，**半透明** → 框线从卡片底下透上来 | `draw_results` 改为**两阶段绘制**：**阶段一**画完全部几何（检测框、尺寸线、水线、尾迹），**阶段二**才画全部文字（高度胶囊 → 水线文字 → 信息卡片），文字层永远在最上；卡片底板改为**完全不透明**（`alpha=255`）；水线文字另加不透明底块 `_draw_text_block`；文字之间互为 `avoid` 目标 |
| 3 | **"目标跟踪中轨迹是在船尾下方显示"** | 锚点取的是船尾**侧**（贴水面），尾迹从船侧往外拖，看起来"在船旁边"而不是"在船尾下方" | `_trail_anchor` 改为取**船尾底部**：向右→左下角、向左→右下角、纵向/方向未知→底边中点，锚点一律落在检测框**底边**上，再整体下沉 `wake_offset` 到框底下方 |
| 4 | **"绘制检测框时，不在画面中显示（我只是给一个范围，不要显示在画面中）"** | 第十二轮把范围改成了"高饱和亮紫红 + 角标 + 标签"，与"隐形范围"的意思正好相反 | **整体删除** `draw_roi_ranges` / `ROI_RANGE_COLOR` / `_draw_rect_corners` / `_draw_label_chip`；`draw_roi_results()` 的 `draw_ranges` 参数一并删除；视频线程与图片链路不再调用范围绘制；画面控件 `RoiCanvasLabel` 只保留**拖拽中的实时预览**（松开即消失），画好的范围不再常驻显示。用户画的矩形只是"在这个范围内调用模型检测"的隐含条件：框内有船 → 画模型检出的检测框；没船 → 画面上什么都不画 |
| 5 | **"一个一个修复，重点是轨迹（船尾底部，其余多余的不要出现）"** | 尾迹当时有**四层**：残影框 + 轨迹线 + 方向箭头 + 采样点 | 只保留**一条粗曲线**：`draw_track_trails` 的 `show_ghosts` / `ghost_count` / `parts` 参数从签名中删除，残影框、方向箭头、采样点全部移除；界面「标注与航迹显示」里的**残影个数**下拉框同步移除，`default_draw_options()` 里的 `show_trail_ghosts` / `trail_ghost_count` 一并删除 |

回归结果：`verify_round5` **78 项 0 失败**；全量自动化回归（12 个 verify 套件 + pytest + 4 个审计脚本）全部通过。


### 3.23 第十四轮调整（2026-11-29）：第八轮 3 条需求落地（标注重排版 / 船尾航迹 / 去除检测框）

现场 **3 条**需求，本轮逐条落地（**不简化实现**）。载体
`tools/verify_round8_acceptance.py`（**47 项断言，0 失败**）。

| # | 需求 | 根因 | 落地方式 |
|---|---|---|---|
| 1 | **"检测标注文字优化"**：文字布置在检测框**外侧**分行展示、字体放大、各项互不遮挡；移除模型名称等无关信息；可增加半透明底色 | 标注区其实有**两块**在抢同一片地方：① 检测框侧边的信息卡；② 尺寸线末端的**数值胶囊**（"6.00 m" 那种小方块）。两者各自找位置、互不知情，且卡片**允许落在检测框上**（`alpha=205` 半透明 → 框线从底下透上来），字号基数也只有 26/21 px | **两块合并成一块卡**：删除独立数值胶囊（`_height_dimension_layout` / `_draw_height_dimension` 改为纯几何，`_draw_height_capsule` 函数移除），高度值并入信息卡；卡片候选位置**硬性排除"压到自己检测框"**的所有落点（向右/向左/向上/向下 + 6 个错位变体），因此卡片必然落在框**外侧**；卡片内容按行排列 `MMSI → 高度 → 置信度 → 距离`（每项一行，字号 34/27 基数，`max(18,…)`/`max(15,…)` 兜底）；底板 `_glass_card` 改为**半透明**（`alpha=205`，兼有可读性与背景透出）；**结果面板不再拼入模型名称**（删除 `seg_info.get('method')`） |
| 2 | **"船尾航迹可视化新增"**：运动方向尾部、贴近水面的点位作为航迹起点；线条颜色与该船检测框一致；滑动窗口只保留最新 N 点；**用户明确选择"不做 AIS 门控"** | 锚点早已是船尾（第七轮），但① 尾迹用**逐段 alpha 淡出**（下限 40/255），视觉上根本不像框色；② 历史点**无上限截断**，`get_track_trails` / `_roi_track_history` 直接吐整段历史，画面会越积越冗余 | ① `draw_track_trails` 的 alpha 下限由 40 提到 **150**（`150 + 85*t^1.6`），整条线读起来就是该船的框色（同色系，实测色度差 0.000、亮度比 0.92）；② 新增 `max_trail_points` 配置项（界面「标注与航迹显示」→ **轨迹点数**下拉框可编辑），`get_track_trails` 与 `_roi_track_history` 均按 `history[-limit_points:]` 截断，超出阈值的最早点位自动丢弃；③ 按用户选择**不做 AIS 门控**（航迹只随视觉检测更新，不因 AIS 同步失效而停增） |
| 3 | **"清除检测框的机制和绘制检测框的机制一样"**：画一个区域，去掉区域内的检测框，**自动检测的框也能去掉** | 仓库里只有"画框 → 在框内补检"这一条链（`set_manual_rois` → `detect_in_rois`），没有反向的"排除"能力 | **新增"去除检测框"模式**，与绘制检测框完全同构：`RoiCanvasLabel.set_erase_enabled()` → 拖拽 → `erase_regions_changed` 信号 → `_push_erase_regions` → `detector.set_erase_regions()` / `thread.set_erase_regions()`；判定规则为「框中心落在范围内 **或** 重叠面积 ≥ 框面积的一半」。用户选择**彻底去除**：判定在**检测器层**（`_detect_ships` / `_detect_in_rois` / `get_track_trails` 三处），因此被去掉的框**画面不画、结果面板不显示、状态栏不计数、尾迹也不画**。界面新增「去除检测框」按钮 +「清除去除范围」按钮 +「去除范围: N」计数标签，与「绘制检测框」**互斥** |

回归结果：`verify_round8` **47 项 0 失败**；全量自动化回归 **957 项断言 0 失败**（另 `pytest tests/` **34/34**）。

> ⚠️ 上面的 **957** 是第八轮交付当时的数字，**已被第九、十轮重新实测订正**：
> 逐项加总时漏算了第八轮自身的 47 项，实际为 **1004 项**；第九轮再加 40 项、
> 第十轮再加 30 项，当前实测为 **1075 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1109 项**）。


### 3.24 第十五轮调整（2026-11-29）：第九轮 4 条需求落地（去绿色状态块 / 框线变细 / 尾迹从顶点起笔 / 尾迹改鲜艳色）

现场 **4 条**需求，本轮逐条落地（**不简化实现**）。载体
`tools/verify_round9_acceptance.py`（**40 项断言，0 失败**）。

| # | 需求 | 根因 | 落地方式 |
|---|---|---|---|
| 1 | **"检测框信息卡右侧的绿色状态组件 / 绿色标记无需显示"** | `_draw_ship_label` 在卡片右上角画了一个**状态胶囊**（`确认` / `暂定` / `丢失` / `已移除`），确认态取绿色 BGR `(70,150,90)`，在海面实景上是一块突兀的绿斑 | **整块删除**：状态字典、状态文案、胶囊绘制、胶囊尺寸计算全部移除，卡片只保留 `MMSI / 高度 / 置信度 / 距离` 四行 + 身份色条 + 半透明底板。卡片像素不再随 `track_status` 变化（四种状态渲染结果逐像素一致，实测右上角绿色像素 **0** 个） |
| 2 | **"检测框的线条不需要太粗"** | ① `draw_box_with_halo` 把深色压边（halo）**垫在主框底下**，1 px 主框被 halo 顶成约 3 px 的黑杠；② 四角括号长度按边长的 **24%** 取，大船上就是一条几百像素的粗拐角 | ① halo 改画在框**外侧**一圈（`x1-1, y1-1 → x2+1, y2+1`），主框保持 **1 px** 细线（实测竖切面上主框只占 1 行，压边行与之**完全不重叠**）；② 四角括号长度**封顶 28 px**（同时不超过边长的一半），大框小框都是一小撮干净的角标（实测 400×300 的框，左/右臂均 27 px） |
| 3 | **"轨迹显示还是没有体现，应该从检测框的一个顶点开始绘制（船舶尾）而不是从中点绘制"** | ① `_trail_anchor` 锚点取的是**底边中点**，尾迹从船肚子底下冒出来，还常被船体本身盖住；② 运动方向按**每一步位移**取，船原地不动时每步只有 1~2 px 抖动，正负号乱跳，锚点在左下角 / 右下角之间来回换，整条尾迹画成锯齿；③ `wake_offset` 额外下沉 4 px，把起点从顶点推离船尾 | ① `_trail_anchor` 一律返回检测框的**四个顶点之一**（向右 → 左下、向左 → 右下、向上 → 左下、向下 → 左上、方向未知 → 左下），**再无中点**；② 整条航迹改用**净位移**（最老点 → 最新点）定一次方向，抖动时退回最近一次有效方向，锚点全程落在同一侧；③ `wake_offset` 默认改 **0**，两个调用点（`draw_results` / `draw_roi_results`）都传 0，尾迹就从顶点起笔 |
| 4 | **"轨迹线不用检测框相同的颜色了，可以用一些比较鲜艳的颜色，比如紫色、黄色等等，可以区分"** | 尾迹一直复用检测框的低饱和工程色板（`TRACK_PALETTE`，均值饱和度 157），压在海面上与那条细检测框糊在一起 | 新增**独立的尾迹调色板** `TRAIL_PALETTE`（8 色：紫 / 黄 / 品红 / 青 / 橙红 / 亮绿 / 蓝紫 / 柠檬，**BGR**），与 `TRACK_PALETTE` **零重叠**；新增 `assign_trail_colors()`（与 `assign_track_colors` 同策略：每帧重分配、同帧不重色、帧间稳定），`draw_track_trails` 按它取色；alpha 下限由 205 起步（鲜艳色再压暗就看不出是紫是黄） |

**附带修复（同一根因链上的真实缺陷，未简化实现）**

| # | 缺陷 | 现状 |
|---|---|---|
| F33 | **尾迹短到看不见**：视频模式默认 **1 Hz** 检测（`detect_hz=1`），尾迹窗口是「点数」而非「时长」——10 个点只覆盖 **10 秒**，样例片里的远处慢船约 2 px/s，10 秒只挪 20 px，尾迹缩成一小截 | 「尾迹点数」默认值由 **10 → 30**（`default_draw_options()` / `get_track_trails` 兜底 / 界面下拉框三处同步），1 Hz 下覆盖约 30 秒，实测样例片尾迹跨度由 **21 px → 60 px**；下拉框 tooltip 写明「尾迹可见长度 ≈ 点数 ÷ 检测频率」（检测频率调到 10 Hz 时需相应调大点数）。该项**修订了第二轮「尾迹点数默认 10」的口径**（`verify_round2_acceptance` 需求 13 同步更新），仍可在界面手动输入 1 ~ 50 |

回归结果：`verify_round9` **40 项 0 失败**；全量自动化回归 **1045 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1079 项**）。


### 3.25 第十六轮调整（2026-11-29）：袋状（车通道式）轨迹 / 水线检测重写 / 高度链改正 / 水线 ROI 重锚

现场 **4 条**需求，本轮逐条落地（**不简化实现**）。载体
`tools/verify_round10_acceptance.py`（**30 项断言，0 失败**）。

| # | 需求 | 根因 | 落地方式 |
|---|---|---|---|
| 1 | **"轨迹现在用点来表示，是否可以用类似于车通道样式的袋状轨迹表示"** | 尾迹一直是「一串圆点 + 一条折线」，只能看出"走过哪里"，看不出"航迹的宽度和走向"，在海面实景上像一串散点 | 改为**车通道样式的袋状带**：① 中心线仍穿过每个历史框的**船尾顶点**；② 半宽沿航迹**由船尾（窄）向旧端（宽）单调张开**（`w_min = max(2, 厚度×0.8)` → `w_max = max(w_min×2, min(厚度×6, 航迹长×0.35))`）；③ 每个点用**局部切线的法向**求左右边界，袋口朝向船尾；④ 带体按段填充（alpha 90→255，越旧越实）+ 两条**实心车道边线**（`edge_alpha` 200→255）—— 视觉上就是一条"越走越宽的车道"。落点：[Core/measurement/drawing.py](Core/measurement/drawing.py) 的 `_trail_band_geometry()` / `draw_track_trails()` |
| 2 | **"水线检测确定是否正确？"** | **确认不正确**。旧实现取 ROI 内**水平边缘密度峰值行**（`argmax`）。在真实样例上实测：密度**峰值行 573**（重写前旧实现在其原 ROI 上落点 **578**），而分割掩膜给出的**真实船底 = 592** —— 旧水线**截在船体中段**，比真实船底**高 14~19 px**，测高**系统性偏矮约 10%**（精化像素高度 166 px，真实值 185 px）。根因是"峰值行"本身落在船体结构的**密集带中部**，不是船-水交界 | **整体重写为「船体结构密度塌陷法」**：① ROI 内 CLAHE + 高斯(5,5) + Canny(20,80) + 闭运算(3×3)，统计**每行**边缘像素数 `p[r]`；② 取密度峰值行，以 `0.5·peak` 划出**船体结构带**，其密度中位数记为 `level`（船体结构的典型密度）；③ 自峰值行**向下**找第一行跌破 `0.5·level` 的位置 —— 那才是结构密度**塌陷**的船-水交界，两行间**线性插值**给亚像素；④ 要求塌陷**持续**（其后 3 行均值 ≤ `0.6·level`），否则判为船体内部纹理波动、**不给水线**。落点：[Core/waterline/optical_flow.py](Core/waterline/optical_flow.py) 的 `analyze_waterline_profile()` / `detect_waterline_detailed()`（旧的 93 行 `argmax` 实现已删除） |
| 3 | **"高度计算应该是改正后的，例如图像分割的顶点到图像分割的底部（如果使用了水线检测，那就是分割的顶部到水线的地方）"** | ① **检测链路顺序错了**：先找水线、后做分割 → 水线 ROI 锚在**未精化的检测框底边**上，拿不到真实船底；② **高度链有洞**：`use_error_correction=False` 时 `corrected_height` 被赋成 `raw_height`（**检测框高度**），把分割 / 水线精化的高度**整个丢掉** | ① 检测链路改为**先分割（F1）→ 再找水线（C）→ 边缘融合 → 测高**，水线 ROI 因此可以**锚在分割出的真实船底**上；② 高度链修复：上边缘 = **分割顶点**，下边缘 = **水线**（未启用水线检测时 = **分割底部**）；`corrected_height` 在**误差改正关闭**时取 **`refined_height`（精化高度）**，不再退回 `raw_height`；`raw_height`（检测框高度）保留为"**改正前**"对照列。落点：[Core/measurement/detector.py](Core/measurement/detector.py) 的 `_process_detection()` / `_fuse_edges()` |
| 4 | **"ROI 的区域要合适，确保水线正确"** | 旧 ROI 以**检测框底边**为锚、固定 60 px 高。检测框底边常常在船体中段（水线以下还露出一段船体），ROI 就**整段落在船体上**，找不到真正的交界 | ① ROI **改为以分割出的船底为锚**：向上 40 px（覆盖没入水面的船体）、向下 20 px（水面反光 / 船体下沉），水平方向检测框 ±10 px 覆盖整条船宽；② 无先验时退回**以检测框底边为锚**（同样 60 px 高、向下 20 px）；③ ROI 参数（上下偏移、横向扩展、塌陷比、持续行数、最小结构带行数、最小边缘比、先验容差）全部提为 `ShipWaterlineDetector` 的**可调属性**。落点：`get_waterline_search_roi()` / `analyze_waterline_profile()` |

**本轮实测证据**（真实样例 `test_example_data/413289060示例数据.jpg` + 真实权重 + 真实分割）

| 指标 | 旧实现 | 新实现 |
|---|---|---|
| 水线落点 | **573~578**（密度峰值行，截在船体中段） | **588**（密度塌陷行），与分割底边 **592** 相差 **4 px** |
| 精化像素高度 | 166 px（真实值 185 px） | **181 px**（检测框 175 px） |
| 上报高度 / 改正前 | — | **2.28 m** / **2.20 m**（精化比例放大生效） |
| 水线置信度 | 写死 **0.8** | **0.865**（有先验）/ **0.809**（无先验）—— 由 `0.45·对比度 + 0.20·边缘支撑 + 0.35·先验一致性` 算出 |
| 水线搜索 ROI | 锚在检测框底（`y[554,614]`） | 锚在分割船底（`y[552,612]`），船底落在 ROI 内 |
| 袋状轨迹半宽 | — | **14 → 9 → 4 px**（旧端宽、船尾窄，单调） |

**附带修复 / 新增**

| # | 项 | 说明 |
|---|---|---|
| F34 | **水线检测可独立开关** | 新增 `ShipDetector.use_waterline_detection`（默认 **开**），并在界面「边缘优化（水线 / 光流）」分组新增**「船体水线检测」复选框**（默认勾选）。原先水线只能搭着光流一起开，现在**两者解耦**：`UI/mixins/ui_builders.py` / `UI/mixins/features_ops.py::_toggle_feature_waterline` / `UI/mixins/ais_ops.py` / `UI/threads/image.py` / `UI/threads/video.py` 均同步下发该开关 |
| F35 | **边缘来源标注更正** | 下边缘来源由 `'optical_flow'` 更正为 **`'waterline'`**，上边缘为 `'segmentation_out'`（结果面板与 `segmentation_info` 一致） |

回归结果：`verify_round10` **30 项 0 失败**；全量自动化回归 **1075 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1109 项**，19 个计数套件）。

> ⚠️ **本节的尾迹形态与水线 ROI 锚点已被第十七轮（§3.26）推翻**：
> 尾迹由"袋状带"**回退为点表示**；水线搜索 ROI 由"锚在分割出的船底"改为**恒锚检测框底边**（ROI-B），分割船底降级为"先验"。
> `tools/verify_round10_acceptance.py` 的断言口径同步**重述**（30 项 → **29 项**）。


### 3.26 第十七轮调整（2026-11-29）：两个 ROI / 点状尾迹 / 姿态角点限定 / KNN+暴力匹配

> 📌 **轮次说明**：本文档的"第 N 轮调整"是**交付轮次**计数；本轮对应的是用户提出的
> **第 11 批需求**（承接第十轮"袋状轨迹 / 水线重写 / 高度改正 / ROI 重锚"之后）。
> 载体 `tools/verify_round11_acceptance.py`（**34 项断言，0 失败**）。
> 另：第十轮的验收脚本 `tools/verify_round10_acceptance.py` 因本轮口径变化已**重述**
> （尾迹断言由"袋状"改为"点"、水线 ROI 断言由"锚在分割船底"改为"锚在检测框底边"），
> 现为 **29 项断言，0 失败**。

现场 **4 条**需求，本轮逐条落地（**不简化实现**）。

| # | 需求 | 根因 | 落地方式 |
|---|---|---|---|
| 1 | **"应该是两个ROI呀？一个是在检测框上方上下扩展一定范围，用于精细化图像分割；一个适用于检测框下方上下扩展一定范围，这样可以减少水线检测的区域，提升精度"** | ① 分割的边缘精化 ROI 原先**上下两条一起做**，下沿的精化结果与水线检测**抢同一段船体**；② 水线搜索区域原锚在**分割出的船底**上（向上 40 / 向下 20 px、高 60），仍是一大块区域 | **拆成两个互不重叠、职责不同的 ROI**：<br>**ROI-A（上沿，精细化分割）** —— `ShipSegmenter.EDGE_ROI_BANDS = ('top',)`，只作用在检测框**上沿**上下各 **12** px（`EDGE_ROI_EXPAND_PX`）；`_refine_edges_in_rois()` 的两个分支分别受 `'top' in want` / `'bottom' in want` 控制，可**单独开关**；<br>**ROI-B（下沿，水线检测）** —— `ShipWaterlineDetector.get_waterline_search_roi()` **恒以检测框底边为锚**，向上 **30** px、向下 **15** px（合计 **45** px 高）、水平方向框 ±10 px；分割出的船底**降级为"先验"**，只参与置信度与验收闸门，**不再决定 ROI** |
| 2 | **"轨迹显示还是用点表示吧"** | 第十轮按需求改成了"车通道样式的袋状色带"（`_trail_band_geometry()` + `fillPoly` + `addWeighted`），与用户最终偏好不符 | **回退成点表示**：`draw_track_trails()` 用 `cv2.polylines()` 把历次检测框的**船尾顶点**连成一条细折线（`line_w = max(3, thickness)`），再用 `cv2.circle()` 在**每个顶点**画一个实心圆点（`dot_r = max(2, thickness // 2)`）—— **一次检测 = 一个点**；`_trail_band_geometry()` 已删除，函数内不再有 `fillPoly` / `addWeighted`；颜色仍取自独立的 `TRAIL_PALETTE`（与检测框色明确区分） |
| 3 | **"载入参考图时，为什么视频，或者图片都没有正确检测角点？……检测角点的范围是在检测框周围，可以上下左右各扩展一些像素"** | 两个叠加的根因：① **参考图侧是全局检测** —— 参考图上同样叠着 OSD 文字，ORB 把文字笔画当成角点（实测未加限时参考点 **245 / 245** 全部落在画面顶部的文字带上，横跨 x 35~1760、y 38~169）；② 当前侧虽有 ROI，但参考侧无 ROI 时匹配结果整体被文字带污染，**由匹配结果派生的参考 ROI 也就跟着错** | **两侧都限定到各自的船体框**：① 当前侧用**检测框上下左右各扩展 40 px**（`ShipAttitudeErrorCorrector.roi_expand_px = 40`，`_build_roi_mask()` 四向扩展）；② **参考图侧新增"参考图里船的检测框"**（`_reference_ship_box`）—— `ShipDetector._detect_ship_boxes_in_image()` 用真实权重在参考图上**重新检出船**，多船时取**最靠近画面中心**的那条；参考侧 ORB 只在 `参考图船框 ± 40 px` 内提取（`_reference_detection_mask()`），特征不足时才回退整图并照常报错；③ 视频链路 `add_candidate_frame()` 同样**记住该帧的船体框**；④ 界面"载入参考图"后**立刻**用当前帧的检测框跑一次匹配并画出角点（`UI/mixins/media_ops.py::_annotate_reference`） |
| 4 | **"角点间的匹配可以用KNN、或者暴力匹配等方式，总之要确保功能正确，同时要性能好"** | ① 原实现只有 `BFMatcher(crossCheck=True)` 暴力匹配，**没有几何校验**，文字笔画也能成对；② 代码里本想加 Lowe 比率测试，但 `crossCheck=True` 的 matcher **不支持 `knnMatch`**（OpenCV 抛 `(-215)Assertion failed: K == 1`），异常被 `except` 吞掉 —— **比率测试从来没有真正执行过** | **三段式匹配**（`_match_orb_features()`）：① **暴力匹配** `BFMatcher(NORM_HAMMING, crossCheck=True)` 取互为最近邻的一对；② **KNN 比率测试** —— 另建 `BFMatcher(crossCheck=False)`，`knnMatch(k=2)` **双向**跑（反向配对 `(trainIdx, queryIdx)`），Lowe 比率 **0.75** 剔除次优近似；③ **几何一致性校验** `_verify_matches_geometry()` —— `cv2.estimateAffinePartial2D`（RANSAC，阈值 **4 px**）拟合相似变换，只保留**内点**。<br>**性能**：参考图特征点**缓存**（`_reference_features()`，缓存键含图像形状 + 内容指纹），参考图只算一次 ORB，后续每帧只算当前帧 |

**本轮实测证据**（真实样例 `test_example_data/413289060示例数据.jpg` + `…示例数据0.jpg` + 真实权重）

| 指标 | 实测值 |
|---|---|
| ROI-A（上沿） | 检测框顶 **412** → ROI `y[400,424)`，分割顶精化到 **407**；备注里只出现「上ROI」，下沿不受影响 |
| ROI-A（下沿可单独打开） | 开 `('bottom',)` 带 → 备注「下ROI[575,599)→592」，上沿 **407** 不变 —— 两个 ROI **各管一头、互不干扰** |
| ROI-B（下沿） | 检测框底 **586** → ROI `y[556,601]`（上 30 / 下 15），面积占整幅画面 **1.49%** |
| 点状尾迹 | 单个检测框 → **7 × 5 px** 点斑；三个检测框 → 沿线列高 **8~9 px**，**旧端与新端同宽**（不随年龄张开） |
| 参考图船框 | 检出 `(844,451,1122,555)`，真值 `(844,452,1123,555)`（≤ 1 px） |
| 角点限定效果 | 限定后 **22** 对匹配，参考点落在 OSD 文字带内 **0** 个；**对照组**（不限定）**245 / 245** 全在文字带内 |
| 匹配过滤力度 | 纯 crossCheck **282** 对 → 三段过滤后 **22** 对；合成 8 真对应 + 20 独立离群 → RANSAC 恰好保留 **8** 个内点（真对应全部保留、离群全部剔除） |
| 匹配性能 | 参考图特征 **882** 个（缓存）；首帧 **151 ms** → 后续帧 **98 ms**；单次匹配 **97~143 ms**（< 1 s） |

**附带修复（同一根因链上的真实缺陷，未简化实现）**

| # | 缺陷 | 修复 |
|---|---|---|
| F36 | **边缘精化 ROI 上下一起做**，下沿精化与水线检测互相干扰 | `EDGE_ROI_BANDS` 名单化，两个分支可分别开关 |
| F37 | **水线 ROI 仍锚在分割船底**（60 px 高），区域偏大 | 改锚检测框底边（45 px 高，面积降至画面的 1.49%），分割船底降级为先验 |
| F38 | **参考图侧 ORB 全局检测**，OSD 文字被当成角点 | 参考侧改用"参考图里检出的船框 ± 40 px" |
| F39 | **Lowe 比率测试从未真正执行**（`crossCheck` matcher 不能 `knnMatch`，异常被吞） | 拆分两个 matcher：crossCheck 负责暴力匹配，独立 matcher 负责双向 `knnMatch` 比率测试；再叠加 RANSAC 几何校验 |

回归结果：`verify_round11` **34 项 0 失败**、`verify_round10`（重述后）**29 项 0 失败**、
`verify_round9`（修复后）**40 项 0 失败**；
全量自动化回归 **1108 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1142 项**，**20 个计数套件**）—— 原始记录 `logs/battery_round11.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.17。

> ℹ️ **本轮同时修复了第九轮验收脚本自身的两处缺陷**（**非业务代码缺陷**）：
> ① 脚本把 `original_size` 传成 `(w, h)`，而绘图层约定是 **`(h, w)`**（`Core/measurement/drawing.py:865`），尾迹因此按 `scale_x=1.7778 / scale_y=0.5625` **错位绘制**；
> ② 两次渲染各自重新检测，跟踪器继续推进使**框线像素混入差集** —— 改为复用**同一份** `ships`。
> 修复后第九轮套件 **40 项 0 失败**。业务侧（`Core/measurement/detector.py:525`）一直产出 `(h_orig, w_orig)`，**不受影响**。

### 3.27 第十八轮调整（2026-11-30）：邮箱预警通知功能整条移除，去掉冗余

> 📌 **轮次说明**：本轮对应用户提出的**第 12 批需求**：
> "项目中有关邮箱预警通知的功能可以暂时先去除，然后去掉相关代码，避免冗余"。
> 载体 `tools/verify_round12_acceptance.py`（**28 项断言，0 失败**）。
> **范围**：删掉的是**通知通道**（SMTP 发信），**预警能力本身完整保留**。

| 层面 | 删掉了什么 | 保留什么 |
|---|---|---|
| 代码 | `Core/alerting/notifier.py`（整个 SMTP 模块：`MailError` / `collect_recipients` / `build_alert_email` / `send_email` / `send_test_email`） | `Core/alerting/evaluator.py` 的等级判定与事件生成 |
| 配置 | `EmailSettings` 数据类、`BridgeAlertConfig.email` 字段、序列化里的 `email` 段 | `BridgeAlertConfig` 的净空阈值 / 等级表 / 等级模式 |
| 接口 | `Core.alerting.__init__` 不再导出 `EmailSettings` | `AlertContact` / `BridgeAlertConfig` / `OverHeightEvent` / `classify` / `evaluate` 等原样导出 |
| 界面 | 预警面板整张「邮件通知」卡片（启用开关 / SMTP 主机 / 端口 / SSL / 校验 / 发件人 / 授权码 / 收件人 / 测试发送）、后台发信线程、`AlertContact.email` 与联系人表的「邮箱」列 | 等级判定、联系人**关注等级**、事件横幅、事件入库 / 检索 / 复位 / CSV 导出 |
| 工具 | `tools/mock_smtp.py`（本地模拟 SMTP 服务器）、`tools/_selfsigned_cert.py`（自签证书生成器） | `tools/verify_alert.py`（82 项）改写后仍全通过 |
| 打包 | `ShipHeight.spec` 的 `email` / `email.message` / `email.parser` / `email.utils` 隐藏导入 | 其余隐藏导入与数据打包规则不变 |

**旧配置的兼容**：用户目录里已有的 `bridge_alert_config.json` 若仍带 `email` 段、联系人带邮箱字段，
读取时**直接忽略**（不报错、不迁移、不回写）；新保存的配置里不再产生 `email` 段。

**验收载体**：`tools/verify_round12_acceptance.py`（28 项，0 失败）分五组核验 ——
A 代码层无邮件/SMTP 残留标识符、B 接口层不再导出邮件接口、C 旧配置读取被忽略、
D 界面无邮件控件且联系人表只剩三列、E 预警主流程（等级判定 / 事件生成 / 通知名单 / 横幅）未受损。

回归结果：全量自动化回归 **1112 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1146 项**，
**21 个计数套件**）—— 原始记录 `logs/battery_round12.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.18。
（⚠️ 上面的数字是**第十八轮当时**的实测值；第十九轮之后全量基线已更新为
**1175 项断言 / 22 个计数套件**，见 §3.28；第二十轮之后为
**1251 项断言 / 23 个计数套件**，见 §3.29；第二十一轮之后为
**1332 项断言 / 24 个计数套件**（第二十二轮之后为 **1433 项断言 / 25 个计数套件**），见 §3.30。本节的 `verify_round12_acceptance.py`
也因第十九轮"删预警联系人"改写为 **33 项断言**。）

---

### 3.28 第十九轮调整（2026-11-30）：13 条需求落地（删联系人 / 放宽选项栏 / 修高度箭头 / 三值一行 / 数据搬进项目 / 光流水线 / 视频角点 / 去雾确认 / 按钮提示 / 角点数量 / 超高事件检索 / 检测时间字段）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **13 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §二十八）。
> 载体 `tools/verify_round13_acceptance.py`（**61 项断言，0 失败**）。
> **范围**：横跨"功能瘦身 / 界面观感 / 算法口径 / 数据模型 / 检索追溯"五类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 超限预警删除「预警联系人」 | `AlertContact` 数据类、`BridgeAlertConfig.contacts`、`should_notify`、`OverHeightEvent.notified` 与数据库 `notified` 列**整体删除**（含 SQLite 重建迁移）；旧配置里的 `contacts` 段读取时忽略 | `Core/alerting/`、`UI/panels_alert.py`、`Core/database/manager.py` |
| 2 | 顶部功能选项栏放宽 | 右侧最小宽度 520→620 px、分割比例 45/55→42/58、页签内边距 16→12 px；页签条显式 `setExpanding(True)` + `ElideNone` + 关闭滚动箭头，杜绝省略号 | `UI/mixins/ui_builders.py`、`UI/style.py` |
| 3 | 白色高度指示线不显示 | 根因是"纯白 1 px 且无压边"，在亮船壳上等于隐形 → 改为**深色压边 + 白色主线两遍绘制**（与检测框 `draw_box_with_halo` 同策略）；并解除 `ship.height > 0` 的绘制门槛、手动画框链路补上 `show_height_dimension` 判断 | `Core/measurement/drawing.py` |
| 4 | 检测结果每行放 3 个数值 | `_ship_card_html` 由 4 列表格改为 **6 列**（标签+值 ×3），「检测框」「改正量」的值跨列；值单元格允许换行、不加 `nowrap` | `UI/mixins/result_ops.py` |
| 5 | 用户数据不再默认存 C 盘 | `get_user_data_root()` 由 `%APPDATA%\ShipHeight` 改为 `<项目根>/DataBase/user/`；新增一次性迁移 `migrate_legacy_user_data()`，启动时把旧的 `preferences.json` / `bridge_alert_config.json` 搬过来并提示 | `Core/utils/app_paths.py`、`Core/main/main.py` |
| 6 | 水线检测改用光流法 | 新增 `detect_waterline_by_flow`：ROI 外扩上下文上算稠密 Farneback 流场 → 扣除全局相机垂直运动 → 按行取残差 `vy` 的 IQR 判"船体相干 / 水面湍动" → 阈值 `max(k·base, rel·water_level, floor)` 下**首个**湍动行即水线并做亚像素插值；图片模式回退密度塌陷法，结果里 `info['method']` 标注 `optical_flow` / `density_collapse`；LK/Farneback 单选接线到 `edge_extractor.set_method()`（此前是死代码） | `Core/waterline/optical_flow.py`、`Core/measurement/detector.py` |
| 7 & 11 | 视频链路检不出 / 不显示角点 | ① 远景参考帧 ORB 特征不足（船框 ±40 px 内点太少）时，**仅自动锁定的远景帧**降级为"整帧 − 文字掩码"重检（手动参考图不降级）；② 匹配点缓存进 `corrector.last_match_points`，检测器经 `_draw_options_with_matches()` 传给绘图层，**当前帧**上标出与参考图 PiP 一一对应的角点；③ 新增「显示姿态角点」复选框 | `Core/correction/attitude.py`、`Core/measurement/detector.py`、`Core/measurement/drawing.py`、`UI/mixins/ui_builders.py` |
| 8 | 去雾算法确认 | **是标准暗通道先验（DCP，He et al. CVPR'09）**，详见下方"问答" | `Core/enhancement/image_enhancement.py` |
| 9 | 综合测量按钮旁加提示 | 按钮下方加说明："图片检测专用：先选图 → 填好距离 → 点本按钮出高度；视频为逐帧自动测量，无需点此按钮。"；并修掉视频模式误拿旧图片路径重跑检测的 bug | `UI/mixins/ui_builders.py`、`UI/mixins/ais_ops.py` |
| 10 | 多少个角点够用 | `min_matches = 20` 是硬门槛，实测远景参考帧 882 个特征点、纯 crossCheck 282 对 → 三段式过滤后 22 对可用；详见下方"问答" | `Core/correction/attitude.py` |
| 12 | 超高事件检索逻辑修正 | 内存中的未落库事件**也要过筛**；"共 N 条"改用 `count_over_height_events()` 真实计数；新增 `source_type`（图片/视频）与 `session_id`（本次会话）筛选；去重键加强为 `session_id\|event_time\|mmsi\|height\|frame_index`；补 `session` / `ack` 索引 | `UI/panels_alert.py`、`Core/database/manager.py` |
| 13 | 新增「检测时间」字段 | 新增 `detected_at`（= 执行检测的那一刻，`datetime.now()`），与 OSD 的 `event_time` / `timestamp` 语义分离，写入 `metric_samples` / `tracks` / `over_height_events` 三张表；并把航迹唯一键从 `track_uid` 改成 **`(track_uid, session_id)`**（否则第二次检测同一条船会**覆盖**第一次的航迹行） | `Core/database/manager.py`、`UI/panels_stats.py` |

**回归结果**：全量自动化回归 **1175 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1209 项**，
**22 个计数套件**）—— 原始记录 `logs/battery_round19.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.19。
（⚠️ 上面的数字是**第十九轮当时**的实测值；第二十轮之后全量基线已更新为
**1251 项断言 / 23 个计数套件**，见 §3.29；第二十一轮之后为
**1332 项断言 / 24 个计数套件**（第二十二轮之后为 **1433 项断言 / 25 个计数套件**），见 §3.30。本轮的 `verify_round13_acceptance.py`
因"移除高度尺寸标注 / 卡片改 4 列"改写为 **63 项断言**。）

---

### 3.29 第二十轮调整（2026-11-30）：10 条需求落地（模型下拉 / 控件合并一行 / 事件单条增删 / 去掉高度白线 / 卡片竖排 / 视频角点数 / AIS 紧凑 / 全屏 / 清冗余 / git 描述）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **10 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §二十九）。
> 载体 `tools/verify_round14_acceptance.py`（**72 项断言，0 失败**）。
> **范围**：横跨"界面观感 / 功能增删 / 显示正确性 / 代码瘦身"四类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 模型下拉不再有「默认模型」 | 下拉里只列 `models/` 目录下真实存在的权重（`list_model_files()`），删掉 `default` 项与 `_on_model_changed` 里的 `default` 分支；**仍静默使用列表里第一个可用权重**（不额外弹窗、不自动切换用户已选的模型） | `UI/mixins/result_ops.py`、`UI/mixins/ui_builders.py` |
| 2 | 四个检测框按钮合并一行 + 检测频率换位置 | 「绘制检测框 / 清除检测框 / 去除检测框 / 清除去除范围」四个按钮合并到**同一行**；「检测频率」由"独占一行"改为**并入模型行**（省一整行给画面）；状态条只留「检测框计数 / 去除范围计数 / 状态胶囊 / 全屏按钮」 | `UI/mixins/ui_builders.py` |
| 2b | **提示信息不能被挤没** | 上一条改动一度把状态胶囊压到 **139 px**，中文提示被省略号截掉一多半（「手动」两字直接看不见）→ 把检测频率让给状态胶囊，胶囊宽度回到 **251 px**；并把缺参提示语改成**关键字前置**（`⚠ 缺参数需手动补齐：…`，而不是把「手动」写在句末）；`ElidedLabel` 从尾部截断的特性写成断言 | `UI/mixins/ui_builders.py`、`UI/mixins/result_ops.py` |
| 3 | 超高事件支持单条删除 / 确认 | 事件表新增「删除选中」「确认选中」两个按钮；`acknowledge_over_height_events(id)` 只改这一条；`clear_over_height_events(event_ids=[...])` 按主键只删指定行（原来只能全清） | `UI/panels_alert.py`、`Core/database/manager.py` |
| 4 | 去掉船旁的白色高度线段 | 整套高度尺寸标注**彻底移除**：`_draw_height_dimension` / `_height_dimension_layout` / `_draw_height_capsule` 全部删除，绘制选项里的 `show_height_dimension` 一并去掉 | `Core/measurement/drawing.py`、`UI/mixins/ui_builders.py` |
| 5 | 检测结果卡片竖排乱码 | 根因是 Qt 富文本表格里 **`colspan` 会把跨列单元格的宽度缺口压到第一列**，中文标签被挤成一列一个字 → 改为 **4 列 × 3 行、零 colspan**；配套验收脚本用"旧版 6 列 vs 新版 4 列"的文档高度差（104 px vs 39 px）自证检测方法有效 | `UI/mixins/result_ops.py` |
| 6 | 视频也显示角点数 + 角点太少 | ORB 特征点上限 1000 → **3000**；参考帧掩码由"单船框 ±40 px"扩展为**画面内所有船框**并集（多船时角点不再只在一个框附近）；视频链路改走 `use_cached=True` 复用检测器缓存的匹配点，参考面板刷新时显示角点数量 | `Core/correction/attitude.py`、`UI/mixins/media_ops.py` |
| 7 | AIS 面板紧凑但不影响提示 | 「AIS 数据文件输入框 / 浏览 / 加载数据」并到一行；「船号(MMSI) 输入框 / 确认目标并同步」并到一行；两条状态提示标签保留 `wordWrap` 与可见高度，且**互不重叠** | `UI/mixins/ui_builders.py`、`UI/mixins/ais_ops.py` |
| 8 | 全屏 / 还原 | 新增 `UI/mixins/view_ops.py`：`toggle_fullscreen()` 让**整个窗口**铺满屏幕并隐藏右侧面板与控制面板，只留船舶检测画面；画布改为**按控件尺寸等比缩放绘制**（`RoiCanvasLabel._source_pixmap` + `_pixmap_geometry()`），所以画面、右下角"参考图画中画"（含视频截取的那一帧）一起放大；Esc 或点「退出全屏」还原 | `UI/mixins/view_ops.py`、`UI/dialogs.py` |
| 9 | 清理冗余代码 | AST 全仓扫描（模块级定义 + 模块级名字加载集）找出 16 处真正的死变量、1 个无调用者的方法与 1 组失效的内参兜底分支，一并删除；复查后剩下的只有 pytest 用例函数与 Qt 虚函数（`dragEnterEvent` / `dropEvent` / `closeEvent`），**正确保留** | `Core/correction/attitude.py`、`Core/database/manager.py`、`Core/superresolution/super_resolution.py`、`UI/panels.py` 等 |
| 10 | git 描述 | 由使用者手动提交；本轮**不代为提交**，只提供描述文本 | — |

**回归结果**：全量自动化回归 **1251 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1285 项**，
**23 个计数套件**）—— 原始记录 `logs/battery_round20.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.20。
（⚠️ 上面的数字是**第二十轮当时**的实测值；第二十一轮之后全量基线已更新为
**1332 项断言 / 24 个计数套件**（第二十二轮之后为 **1433 项断言 / 25 个计数套件**），见 §3.30。本轮的 `verify_round14_acceptance.py`
因"卡片改分组布局 / AIS 状态合并一行"改写为 **75 项断言**，第二十二轮再改写为 **61 项断言**。）

---

### 3.30 第二十一轮调整（2026-11-30）：6 条需求落地（卡片分组对齐 / 删坐标行 / AIS 状态合并一行 / 参考图全屏 / 清除参考图去画中画 / AIS 分步提示）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **6 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十）。
> 载体 `tools/verify_round21_acceptance.py`（第二十二轮改写为 **61 项断言，0 失败**）。
> **范围**：横跨"界面观感 / 交互流程 / 一个真实缺陷"三类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 卡片测量参数**分组对齐**排版 | 参数按语义重排为 4 组：**测高结果**（像素高度·原始高度·测量高度·平滑高度）/ **目标与测距**（MMSI·距离·改正量）/ **水线检测**（水线方法·水线置信度）/ **分割精化**（分割Δh·精化高度·上下边缘）。实现上仍用**一张表**：第 1 列放组名、后 4 列放该组字段，不足 4 个的组用空单元格补齐 —— 只有一张表，各组的列宽才真正对齐（用"组标题 + 各自一张小表"的话，第二组的第一个字段会飘到第一组第一个字段的右边，看上去仍是乱的）。**零 colspan**（Qt 跨列会把该列压成竖排） | `UI/mixins/result_ops.py` |
| 2 | 删掉卡片底部的检测框坐标行 | 末尾那行 `检测框 (538, 417) → (1164, 586)` **整个删除**，不再渲染。坐标对操作员没有意义（画面上本来就有检测框，画中画与数据库里也留有原始坐标） | `UI/mixins/result_ops.py` |
| 3 | AIS 状态提示与距离结果**合并到同一行** | 「✅ 目标在库中」与「✅ 距离: 1523.4 m · 通过时间比例线性插值计算距离成功」同处第 3 行横向展示；状态标签 `wordWrap=False`，结果标签改用 `ElidedLabel`（放不下时**从尾部截断**，而不是换行或把卡片撑宽）；结果文案里不再有 `\n` | `UI/mixins/ui_builders.py`、`UI/mixins/ais_ops.py` |
| 4 | 点姿态参考图可**全屏** | 画中画新增 `pip_clicked` 信号，点它弹出菜单「全屏查看姿态参考图」→ 参考图按**原分辨率**铺满主画面，**待测画面退成画中画**（标题「待测画面」）；Esc 或点「退出参考图全屏」还原，画中画恢复成参考图 | `UI/dialogs.py`、`UI/mixins/view_ops.py`、`UI/mixins/media_ops.py` |
| 5 | 清除参考图片时画中画**一起消失** | 修一个真实缺陷：清除逻辑只清了手动参考图 `_reference_image`，**没清视频自动缓存的远景帧** `_auto_reference_image` → 下一次刷新画中画又被画回来（正是用户看到的"画中画还在、角点已经 0 个"）。现在两份都清，并加一道防线：`_update_reference_panel` 改为**跟随检测器的参考图状态**，检测器里没有参考图就不画画中画 | `UI/mixins/media_ops.py` |
| 6 | AIS 操作流程**分步提示** | AIS 卡片底部新增一行提示（`ElidedLabel`，单行不换行），按步骤推进：① 选文件 → ② 加载数据 → ③ 填 MMSI → ④ 确认目标并同步；每一步只说当前要做的那一件事，不铺陈 | `UI/mixins/ui_builders.py`、`UI/mixins/ais_ops.py` |

**回归结果**：全量自动化回归 **1332 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1366 项**，
**24 个计数套件**）—— 原始记录 `logs/battery_round21.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.21。

---

### 3.31 第二十二轮调整（2026-12-01）：12 条需求落地（视频不重播 / 删指标样本块 / 画中画浮窗 / 删冗余提示 / 事件检索修正 / 卡片样例化 / 测高口径 / 角点限定 / 六图三行）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **12 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十一）。
> 载体 `tools/verify_round22_acceptance.py`（**106 项断言，0 失败**）。
> **范围**：横跨"播放行为 / 功能瘦身 / 交互形态 / 检索正确性 / 测高口径"五类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 视频播完**不自动重播** | 播放循环读到 EOF 时置 `playback_finished = True` 并 `break`（原为"重新开始（循环播放）"，同一段画面被重复检测、重复落库）；新增 `finished_signal`，播完时**保留最后一帧**（不刷黑屏）并置状态「视频播放完毕（不自动重播）」，暂停/停止按钮置灰 | `UI/threads/video.py`、`UI/mixins/media_ops.py` |
| 2 | 删掉精度统计里的「指标样本」整块 | 「指标样本（可直接填写【参考真值】以计算绝对精度）」分组连同**逐格填真值**与「应用到选中航迹」批量填写**整体移除**；参考值统一由上方「参考值」行给出（改正前/改正后各一个，高度与像素各一个）；**样本数据仍入库、CSV 导出与图表照常可用** | `UI/panels_stats.py` |
| 3 & 10 | 参考图 ↔ 待测画面互换 + 画中画可拖动 | 参考图全屏后画中画里是待测画面，**再点画中画即互换回去**（`swap_reference_and_measure`）；画中画改为**可拖动浮窗**：按住拖动改位置（左右 + 上下两个方向都生效），位移小于 5 px 仍算单击（弹菜单/互换），并夹在画面范围内不出界 | `UI/dialogs.py`、`UI/mixins/view_ops.py` |
| 4 | 超限预警删冗余提示 | 「等级按【绝对高度】判定：…」「事件产生后默认是【待处理】…」两类说明文字**整段删除**（等级表与横幅本身保留） | `UI/panels_alert.py` |
| 5 | 检测结果删 AIS 流程提示 | 检测结果区的 AIS 四步提示（浏览数据 / 加载数据 / 输入 MMSI / 确认目标）全部去掉；「执行综合测量与高度计算」按钮标题改为 **「执行综合测量与高度计算（图片检测需点击该按钮）」**，下方不再另起说明行 | `UI/mixins/ui_builders.py`、`UI/mixins/result_ops.py` |
| 6 | 超高事件检索 bug + 按钮改名 | ① MMSI 由**前缀匹配**改为**精确匹配**（输入不相关船号不再检索出别人的数据，数据库侧同样由 `LIKE` 改为 `=`）；② 「只看待处理」在内存事件与数据库两侧都真正生效（原先内存副本绕过了筛选）；③ 「确认选中」→「**处理选中**」、「全部确认」→「**全部处理**」，动词全流程统一为「处理」 | `UI/panels_alert.py`、`Core/database/manager.py` |
| 7 | 检测信息卡片按样例重排 | 卡片改成**一行一个「标签：值」**的清单式排版，字段顺序严格按交付样例：置信度 / 高度 / MMSI / 原始高度 / 测量高度 / 平滑高度 / 距离 / 改正量 / 水线方法 / 水线置信度；**零 colspan**（Qt 跨列会把该列压成竖排），标签 `nowrap`、值可换行 | `UI/mixins/result_ops.py` |
| 8 | 原始高度 / 改正后高度口径 | **原始高度**＝检测框所占像素高度 × d/f（平行投影，不再混入逐点射线模型的透视修正）；**改正后高度**＝图像分割优化的上边缘与水线检测优化的下边缘之差 × d/f，再叠加姿态改正；无水线检测时用分割上下边缘之差，无图像分割时仍退回检测框像素数值；结果里同时保存改正前/改正后的**像素高度** | `Core/measurement/detector.py` |
| 9 | 角点检测限定在检测框 ±N 像素 | 移除全部"整帧 ORB 兜底"（当前帧侧、参考帧侧、以及"整帧 − 文字掩码"的降级路径）；当前帧掩码＝**检测框上下左右各扩展 N 像素** ∩ 非文字区域（N 可设置，默认 12 px，与「边缘 ROI 扩展」保持同一数值）；OSD 文字不再可能被当成角点 | `Core/correction/attitude.py`、`Core/measurement/detector.py`、`UI/mixins/features_ops.py`、`UI/mixins/ui_builders.py` |
| 11 | 六张图三行 + 像素参考值 | 指标图表保留**六张、排成三行两列**：实时高度曲线 / 像素数值曲线（改正前后对比）、相对误差曲线（高度）/（像素）、绝对误差分布（高度）/（像素）；参考提示**一行**给出四个值：改正后参考值、改正前参考值、**改正后参考像素值**、**改正前参考像素值** | `UI/panels_stats.py` |
| 12 | 逐条修复、不简化 | 12 条需求各有独立验收函数与可执行断言（`tools/verify_round22_acceptance.py` 106 项） | `tools/verify_round22_acceptance.py` |

**回归结果**：全量自动化回归 **1433 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1467 项**，
**25 个计数套件**）—— 原始记录 `logs/battery_round22.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.22。

### 3.32 第二十三轮调整（2026-12-01）：4 条需求落地（卡片表头+明细两行 / 上下拖分隔条 / 单击直接切全屏 / 逐条修复不简化）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **4 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十二）。
> 载体 `tools/verify_round23_acceptance.py`（**49 项断言，0 失败**）。
> **范围**：横跨"结果排版 / 界面布局 / 全屏交互"三类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 检测结果卡片改成 **表头一行 + 明细两行** | 卡片改成**一张 4 列 × 3 行的网格**：表头一行 =「船舶 1」+ **置信度 / 高度 / MMSI**（与船号同处一行，带底色区分）；明细第一行 = **原始高度 / 测量高度 / 平滑高度 / 改正量**；明细第二行 = **距离 / 水线方法 / 水线置信度**。四列**共用同一套列宽**（26/24/24/26 %），表头与明细上下自然对齐；每格"标签在上、数值在下"，标签 `nowrap`、值可换行；**零 colspan**（Qt 跨列会把该列压成竖排）；高度值改用强调色数字 + 独立「⚠超限」角标（格子窄，整块胶囊底色一换行就很难看） | `UI/mixins/result_ops.py::_ship_card_html` |
| 2 | 画面**上下拖动**调整大小 | 画面区与下方控制面板之间新增一条**纵向 `QSplitter`**（上下拖动即调画面高度）；左右方向仍由主分割条负责。控制面板外面套一层 **`QScrollArea`**（拖矮时出滚动条，而不是把控件裁掉一半）；分隔条 `setChildrenCollapsible(False)`（两侧都不许拖没）、手柄宽 6 px 并给 hover 高亮 | `UI/mixins/ui_builders.py::_create_left_panel`、`UI/style.py` |
| 3 | **单击姿态图直接切换全屏** | 画中画单击**不再弹"全屏查看姿态参考图"菜单**（`QMenu` 整段删除），而是**直接切换**：常态点画中画 → **姿态参考图全屏**（待测画面退成画中画）；已是参考图全屏时再点画中画 → **待测画面全屏、参考图退成画中画**。退出全屏时主画面还原成待测画面、画中画还原成参考图；"退出全屏"按钮文案随模式切换 | `UI/mixins/view_ops.py::_on_reference_pip_clicked`、`swap_reference_and_measure` |
| 4 | 逐条修复、不简化 | 4 条需求各有独立验收函数与可执行断言（`tools/verify_round23_acceptance.py` 49 项） | `tools/verify_round23_acceptance.py` |

**回归结果**：全量自动化回归 **1491 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1525 项**，
**26 个计数套件**）—— 原始记录 `logs/battery_round23.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.23。

### 3.33 第二十四轮调整（2026-12-01）：4 条需求落地（暂停后拖进度条不自动播放 / 卡片按样例重排 / 航迹条数默认 1 / 设置页去掉提示）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **4 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十三）。
> 载体 `tools/verify_round24_acceptance.py`（**52 项断言，0 失败**）。
> **范围**：横跨"视频交互 / 结果排版 / 默认参数 / 设置页文案"四类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | **暂停后拖动进度条不再自动播放** | ①按下进度条时**先记住拖动前的播放状态**（`_slider_pause_before`），释放时按它恢复：拖动前是**暂停** → 释放后**仍然暂停**；拖动前在**播放** → 释放后继续播放。②按钮文案 / 状态栏 / 「打开图片·视频」按钮的可用性统一由 `_sync_pause_ui()` 同步，杜绝"按钮写着播放、画面却在动"。③**暂停状态下跳转要真的换画面**：以前暂停分支直接 `continue`，把跳转"吃掉"了，画面停在跳转前那一帧；现在读出目标帧并渲染一次，**同时保持暂停** | `UI/mixins/media_ops.py::_on_slider_pressed/_on_slider_released/_sync_pause_ui`、`UI/threads/video.py`（暂停分支） |
| 2 | 检测结果卡片按**用户样例**重排 | 卡片改成**三行、每项「标签：数值」同行**：①`船舶 1　置信度：85%　高度：24.04 m　MMSI：413289060`；②`原始高度：21.39 m　测量高度：24.04 m　平滑高度：23.77 m`；③`改正量：+2.6497 m (+12.39%)　距离：1108 m　水线方法：光流法　水线置信度：36%`。**不用表格、更不用 colspan**（Qt 富文本会把跨列内容压成竖排中文），改用三个 `<div>` 当行、行间 `border-bottom` 分隔；每项整体 `nowrap`（标签与数值同行），**整行仍可换行** —— 实测 900 px → 98 px、430 px → 162 px，理想宽 428 px ≤ 容器 431 px，**不竖排、不横向溢出** | `UI/mixins/result_ops.py::_ship_card_html` |
| 3 | 航迹条数**启动默认 1 条**（仍可设置） | 「航迹条数」下拉默认由 **10 改为 1**（下拉档位 1/3/5/8/12），仍**可编辑、可手动输入**（`QIntValidator(1, 100)`），并加提示说明"默认 1；可以直接输入数字（1 ~ 100）"；读取失败时的兜底默认值也由 10 改为 1 | `UI/mixins/ui_builders.py`（下拉构造 + `_on_trail_options_changed`） |
| 4 | 设置页**不再显示**那段提示 | 删除设置页底部的「智测千帆——基于视觉感知的 XXXX，本页面所有设置 XXXX」提示标签（版权与版本信息仍在窗口标题栏里）；源码里只保留一行注释说明"当初删掉的是哪句话" | `UI/panels_settings.py` |

**回归结果**：全量自动化回归 **1551 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1585 项**，
**27 个计数套件**）—— 原始记录 `logs/battery_round24.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.24。

### 3.34 第二十五轮调整（2026-12-01）：精度统计口径精简（去「选中航迹」/ 去改正口径下拉 / 参考值提示改写 / 清理遗留 db）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **4 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十四）。
> 载体 `tools/verify_round25_acceptance.py`（**25 项断言，0 失败**）。
> **范围**：横跨"精度统计面板 / 数据库页 / 样例目录清理"三类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 精度统计里**去掉「选中航迹」**统计范围 | 「选中航迹」这条统计口径**整条移除**：①「精度统计」面板的统计范围下拉只剩**当前会话 / 全部记录**两项，提示文案同步删掉「选中航迹」那一行；②删除 `AccuracyStatsPanel.set_selected_track()` 与 `_selected_track_uid`，`refresh()` / `clear_all()` / `_filtered_samples()` 里对应的分支一并删干净；③数据库页的**「统计选中航迹」按钮**与其槽函数 `_on_database_stats_track()` 一并删除（留着一个点下去没反应的按钮比没有更糟），选中行后改为在状态栏报出航迹号 | `UI/panels_stats.py`、`UI/mixins/ui_builders.py`、`UI/mixins/database_ops.py` |
| 2 | 去掉**「全部样本 / 已改正 / 未改正」**下拉 | 改正前后两套指标**本来就同时算**（改正前用改正前均值当参考、改正后用改正后均值当参考），再让用户挑一遍反而挡住对比 —— 下拉整块删除，**直接就是全部样本**；`_filtered_samples()` 里按 `error_correction` 过滤的逻辑一并删掉 | `UI/panels_stats.py` |
| 3 | 蓝色参考值提示改成新写法 | 提示行改为 `N个样本：高度参考（改正后 x m / 改正前 y m） \| 像素参考（改正后 a px / 改正前 b px）`（高度 3 位小数、像素 2 位小数），一行看清"用了多少样本 + 两套口径的高度参考 + 两套口径的像素参考"；未统计时是 `-- 个样本：…` 占位写法 | `UI/panels_stats.py::_ref_value_text` |
| 4 | `test_example_data` 下的遗留 db | 该目录里的 `ship_measurements.db` 是**旧版本（2026 年 3 月、只有 `measurements` 一张表）**跑出来的数据库快照，**没有任何源码引用它**（已全仓扫描确认），程序真正用的库在项目内的 `DataBase/data/ship_measurements.db` —— 判定为**用不到，已删除**；样例图片 / 视频 / CSV 全部保留 | `test_example_data/` |

**回归结果**：全量自动化回归 **1579 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1613 项**，
**28 个计数套件**）—— 原始记录 `logs/battery_round25.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.25。

---

### 3.35 第二十六轮调整（2026-12-01）：视频播完可继续用 / 控制面板默认全显示 / 水线与改正精度 / 统计只留当前会话 / 运行效率提速 3.15×

> 📌 **轮次说明**：本轮对应用户一次性提出的 **5 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十五）。
> 载体 `tools/verify_round26_acceptance.py`（**66 项断言，0 失败**）。
> **范围**：横跨"视频会话收尾 / 控制面板布局 / 水线与改正算法 / 精度统计面板 / 全链路性能"五类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 视频**播放完**后图片、视频等组件直接不能用了 | 视频自然播完走 `_finish_video_session()`：停后台 OCR 线程 → 置线程停止标志 → 恢复播放态让线程看得到停止标志 → 断开 **9 路信号**（旧线程的异步结果不得再流到界面）→ 等线程退出（≤1.5 s）→ `video_thread = None`（线程真正释放）→ **恢复界面**：图片/视频按钮重新可用、暂停/停止按钮复位、检测频率下拉复位并禁用、图片前后导航保持禁用（视频模式没有图片序列）、进度条停在 **100 %** 且保持可见、`video_slider` 滑到最大值；并置 `_video_session_ended = True`，供"执行综合测量"按钮识别"当前是视频场景"（提示"视频为逐帧自动测量，无需点击本按钮"），避免对着旧图偷偷重跑一次图片检测 | `UI/mixins/media_ops.py::_finish_video_session` / `_restore_controls_after_video` |
| 2 | 默认打开界面时，控制面板的组件（**视频百分比进度条**）要**直接显示完全**，不用滚动去找 | 根因：控制面板默认高度按"没打开视频"算的 —— 滑块 / 时间标签 / 百分比条在没开视频时是**隐藏**的，Qt 的 `sizeHint` **不计隐藏控件**，面板被"量矮"了；一打开视频，进度区长出来把面板撑高 → 超出可视高度，进度条被挤到折叠线以下。修法：新增 `_reserve_control_panel_height()` —— 把进度区临时显示出来量一次**真实**高度，钉成面板的 `minimumHeight`（默认起步 320 px，可拖矮但拖不没，最小 90 px），之后进度区显不显示面板都按这个高度申请空间。**必须在界面显示出来之后调用**（构建期控件还没 polish，隐藏→显示不触发布局重算，量出来仍是旧高度），故挂在 `showEvent` 里首次显示后调用 | `UI/mixins/ui_builders.py`、`UI/main_window.py` |
| 3 | A/B/C 三组对照实验暴露的**测高准确性**问题（毛刺密集 / 单点崩溃 / 基础水线噪声大） | 拆成 5 件事落地：<br>**① 两个开关真正独立** —— 原来判据写的是 `if use_waterline_detection or use_optical_flow:`，即"只要开了光流，水线就一定参与测高"，"关掉光流法"这个开关对水线判据**完全无效** —— A/B/C 三组对照实验根本分不开（C 组"不用光流"跑的仍是光流水线）。现在两个开关各自把控；<br>**② 时序稳定性闸门**（新增 `Core/measurement/edge_gate.py`）—— 水线与像素高度各维护一条历史，用**中位数 + MAD** 判离群，离群值**直接拒绝**（既不进历史也不参与滤波），连续离群时沿用上一次采信的值（不再把毛刺"记住"再拖偏后面几帧）；<br>**③ 测高失败不再归零** —— B 组的"高度直接归零、像素值突变"来自失败时把 `height` / `pixel_height` 写成 0；现在失败时沿用上一帧的像素高度并把 `raw_pixel_height` 显式记为 `pixel_height_bbox`（不再出现 0）；<br>**④ 随机误差改正改为分航迹的稳健中位数**（`Core/correction/random_error.py`）—— 原 EMA 只是把离群值"慢慢混进历史"，毛刺照样被记住；改为按 `track_id` 的稳健中位数 + 离群剔除；<br>**⑤ 姿态倾角按航迹做时序平滑**（`Core/correction/attitude.py::_resolve_theta`）—— 单帧极端倾角不再直接传导到改正量，位姿不可信时沿用上一次采信的 θ（标注 `held`），避免"改正帧/不改正帧"交替 | `Core/measurement/edge_gate.py`、`Core/measurement/detector.py`、`Core/waterline/optical_flow.py`、`Core/correction/random_error.py`、`Core/correction/attitude.py`、`Core/tracking/tracker.py` |
| 4 | 精度统计**只保留「当前会话」**，不要「全部记录」 | 统计范围下拉只剩**一个**「当前会话」并**被禁用**（范围固定）；`refresh()` 改为按 `session_id` 查询，`clear_all()` 改为按会话清理；连带删掉下拉上的「全部记录」档与 `set_selected_track` 入口；受影响的 `tools/verify_round25_acceptance.py`、`tools/verify_database_track.py` 按新口径重写 | `UI/panels_stats.py` |
| 5 | **优化代码运行效率** | 四处改动（每处都有 A/B 实测）：① 稠密 Farneback 光流从**整幅 1080p** 改为**船框附近 ±40 px 裁剪区**（219 → 33 ms/次）；② ORB 特征从**整图 detectAndCompute** 改为**按掩码外接矩形（外扩 40 px 余量）裁剪后**检测（38 → 9 ms/帧）；③ 候选参考帧**取特征加节流**（距离没拉开就不重算）；④ ORB 进程内**首次调用 ~1.2 s 的一次性初始化**移到启动时的**后台线程热身**，不再卡在视频第一帧。**实测单帧中位耗时 677.3 ms → 215.3 ms（下降 68.2 %，加速 3.15×）**，对照脚本 `tools/bench_round26_pipeline.py --compare` 可复现 | `Core/correction/attitude.py`、`Core/measurement/detector.py`、`Core/waterline/optical_flow.py`、`tools/bench_round26_pipeline.py` |

**本轮顺带修掉的一个真 bug**：ORB 裁剪检测最初按掩码外接矩形**精确**裁剪，
而 OpenCV 的 ORB 会**丢弃距离图像边缘 31 px 以内的特征点**（`borderSize`）——
掩码允许的像素几乎全贴着裁剪图边缘，结果是**一个特征点都检不出来**
（实测：整图检测 175 个点，裁剪检测 0 个点），姿态改正因此整条失效。
修法：裁剪区域向外扩 `orb_crop_padding_px = 40` px 余量，并加回归断言守着。

**回归结果**：全量自动化回归 **1650 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1684 项**，
**29 个计数套件**）—— 原始记录 `logs/battery_round26.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.26。

---

### 3.36 第二十七轮调整（2026-12-01）：精度统计图改 4 张两行 / 视频播完可拖进度条 / 轨迹与检测框同色 / 水线 ROI 跟「边缘ROI扩展」/ 卡尔曼滤波

> 📌 **轮次说明**：本轮对应用户一次性提出的 **5 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十六）。
> 载体 `tools/verify_round27_acceptance.py`（**31 项断言，0 失败**）。
> **范围**：横跨"精度统计面板 / 视频播放会话 / 轨迹绘制 / 水线检测范围 / 时序滤波"五类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 像素统计误差时**不再画像素的绝对误差 / 相对误差**，图调整为 **4 个、两行** | 精度统计的图表区从 6 张减为 **4 张**（实时高度曲线 / 像素数值曲线 / **高度**相对误差曲线 / **高度**绝对误差分布），并排成 **两列两行**（`QGridLayout` + `_apply_chart_columns()`，随面板宽度自适应列数，窄屏退回单列）。删掉的是**像素**的绝对误差与相对误差两张图；**像素误差的"数据"没丢** —— `metric_samples.raw_rel_error` 等列照旧入库 / 导出 CSV，只是不再画成图（像素数值本来就会变，画它的绝对误差只会误导） | `UI/panels_stats.py` |
| 2 | 视频**播完后**支持手动拖进度条，只要进度没播完，暂停 / 播放等视频功能照常可用 | 视频线程播完**不再直接退出**，而是进入「片尾待命」：`playback_finished` 置位但线程仍活着；`seek_to_frame()` 在待命态下**唤醒**线程并从目标帧继续播（帧号从头数），暂停 / 播放 / 停止按钮保持可用；只有「停止」才真正结束线程。界面侧 `_enter_playback_standby()` 让进度条停在 **100 %** 且仍可往回拖 | `UI/threads/video.py`、`UI/mixins/media_ops.py` |
| 3 | 轨迹的颜色改为**与检测框一致** | 尾迹不再另用一套调色板（原来 `assign_trail_colors` 与 `assign_track_colors` 各走各的），改为**共用检测框的 `TRACK_PALETTE`**，同一条航迹的框与尾迹**恒等同色** | `Core/measurement/drawing.py` |
| 4 | 水线检测范围**按界面「边缘 ROI 扩展」的数值**，**只在检测框底边上下各扩展该数值**的区域内检测 | 「边缘 ROI 扩展」这一数值现在**一值两用**：既控分割的边缘 ROI，也控水线搜索带 —— 水线 ROI 改为**以检测框底边为中心上下对称**扩展 E px（默认 **12**，下限 **8**、上限 **200**），并把**光流交界的搜索区间夹回 ROI 之内**（原来允许往下多找 25 行，会把 ROI 之外的水面报成水线）。界面数值改动即时生效（`set_edge_roi_refine` → `set_waterline_roi_expand` → `set_roi_expand`） | `Core/waterline/optical_flow.py`、`Core/measurement/detector.py`、`UI/mixins/features_ops.py` |
| 5 | 着重优化滤波方法（卡尔曼）：消除残留跳变，修掉「Farneback 只有前几个样本在变、后面数值不变」的冻结 | 新增 `Core/tracking/scalar_kalman.py`（**1 维常速度卡尔曼**：预测 → **绝对像素门限**（默认 6 px）→ **创新裁剪** → 卡尔曼增益更新 → 连续离群时门限自适应放宽），取代原来的 EMA + 硬剔除；并修掉**三处独立的"永久冻结"**：① `ShipEdgeExtractor` 的 EMA 整体换成卡尔曼；② `EdgeStabilityGate` 连续 **3 次**保持旧值后**强制重新同步**；③ `RandomErrorCorrector` 连续 **3 次**拒绝粗差后**强制采信**（否则稳健中位数窗口的"多数"永远换不过来） | `Core/tracking/scalar_kalman.py`、`Core/waterline/optical_flow.py`、`Core/measurement/edge_gate.py`、`Core/correction/random_error.py` |

**本轮顺带改写的既有验收脚本**：`tools/verify_round10_acceptance.py` 的**需求 4**
（水线 ROI）被本轮需求 4 取代 —— 旧的"ROI 向上至少留 30 px / 向下留 10 px 以上、
扩展量写死"这条口径**不再成立**（默认扩展量就是 12 px 且上下对称），
已按新口径重写并在脚本头部注明取代关系（断言数 29 → **30**）。

**回归结果**：全量自动化回归 **1676 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1710 项**，
**30 个计数套件**）—— 原始记录 `logs/battery_round27.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.27。

### 3.37 第二十八轮调整（2026-12-02）：实时曲线最新点实时更新 / 1% 内占比 / 水线双判据融合与自适应滤波 / 检测频率默认 1 Hz / 统计提示行定稿 / 前 N 次虚化 / 相机参数与距离全链路校核

> 📌 **轮次说明**：本轮对应用户一次性提出的 **7 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十七）。
> 载体 `tools/verify_round28_acceptance.py`（**74 项断言，0 失败**）。
> **范围**：横跨"精度统计面板 / 水线检测算法 / 时序滤波 / 偏好设置 / 相机与距离链路"五类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 实时高度曲线中**最新的一个点**数值没有做到实时更新 | 根因有二：① `refresh()` 用 `self._samples = list(rows)` **直接抹掉**写库失败的"已登记未落库"样本，最新一次测量在曲线上凭空消失；② 排序键用的是画面上的 **OSD 时间 `timestamp`**，同一段视频被反复检测时它会乱序，"最新一点"其实不是最新那次测量。改为：保留 pending 样本（按 `id` 去重），排序键换成 **`detected_at`（本次检测发生的时刻）+ `id`**，`_rebuild_live_points()` 每次都按"测量先后"重建 —— **曲线上最后一点 = 最新一次测量** | `UI/panels_stats.py` |
| 2 | 统计并显示**相对误差在 1% 内**的样本数占总检测数的百分比（已改正 / 未改正各一套，可以不画图） | 新增 `REL_ERROR_WITHIN = 0.01`、`within_tolerance_share()`（分子 = \|相对误差\| ≤ 1% 的样本数，**分母 = 总检测数**，不是"有参考值的样本数"）、`preview_within_tolerance_share()`（没有参考真值时用"前 N 次平均值"做**只读**预览，不写库）；`AccuracySummary` 增 `within_count / within_rate / raw_within_count / raw_within_rate`；面板新增一行「1% 内占比」文字（改正后 / 改正前两套口径 + 分母写明"总检测数"） | `Core/measurement/metrics.py`、`UI/panels_stats.py` |
| 3 | 水线检测 / 光流边缘**还可以进一步完善精度与稳定性**（仍有跳变，怀疑滑动窗口太小） | ① **双判据融合**：`detect_waterline_fused()` 同时跑光流法与密度塌陷法，两者落点相差 ≤ 8 px 时按置信度加权平均（`mode='averaged'`），否则取置信度更高的一方；压在搜索带边界上的候选**降级**并标 `boundary_*`；结果里带 `fusion` 明细（两个判据的落点/置信度/是否压边），界面第四行直接显示；② **自适应卡尔曼**：新息噪声 σ̂ = 1.4826·MAD(残差) → 观测方差 `R` 按 σ̂/3.0 缩放（夹在 4~400）、门限 `gate = max(6, 3σ̂)`（上限 60 px），**稳定时收紧、抖动时放宽**；③ **尖刺钳位**：单帧跳变被钳在 `预测 ± max(12, 3σ̂)` 内（钳位而非丢弃，可诊断、不冻结）；④ **窗口加宽**：稳定性闸门 8 → **12** 帧、分航迹稳健中位数 5 → **7**；⑤ **上边缘也过闸门**：分割上边缘新增**独立**的 `EdgeStabilityGate`（`abs_tolerance=5 px`），此前只有水线下边缘被滤波 | `Core/waterline/optical_flow.py`、`Core/measurement/edge_gate.py`、`Core/correction/height_corrector.py`、`Core/measurement/detector.py`、`Core/tracking/scalar_kalman.py` |
| 4 | 设置里**检测频率为什么默认是 2 Hz**，不是 1 Hz 吗 | 两个原因：① 工具栏下拉框 `addItem('1Hz')` **没写 item data**，`findData(1)` 永远返回 −1 → 偏好回填失败；② 持久化的 `DataBase/user/preferences.json` 里 `detect_hz` 确实被存成了 **2**。修复：下拉框写入 `addItem(f'{hz}Hz', int(hz))`、`_on_freq_changed` 优先读 `itemData()`、偏好文件里的 2 改回 **1**（代码默认值本来就是 1 Hz） | `UI/mixins/ui_builders.py`、`UI/mixins/result_ops.py`、`DataBase/user/preferences.json` |
| 5 | 精度统计信息提示改成 `--个样本｜高度参考：改正后-- m / 改正前-- m，像素参考：改正后-- px / 改正前-- px` | `AccuracyStatsPanel._ref_value_text()` 按该格式**逐字**实现：有值时高度保留 3 位小数、像素保留 2 位小数，没统计过时用 `--` 占位 | `UI/panels_stats.py` |
| 6 | 参考值若选了「全部测量取平均」，则后面的**10 次**应变虚化、不能改动 | `ref_count_spin` 在 `all` 口径下 `setEnabled(False)` + 叠一层**弱化色**样式（颜色取 `UI/style.py` 的 `text3` 令牌，不硬编码），并给出说明性 tooltip；切回「前 N 次测量取平均」立即恢复可用、样式清空 | `UI/panels_stats.py` |
| 7 | 每个功能都要**完整实现**，高度要准确稳定，可能还涉及**相机参数、距离计算**，确保每个环节都正确、**没有简化** | 全链路审计结论：焦距 `f = (W/2)/tan(fov_h/2)` 正确、主点取像幅中心正确、**垂直/对角视场角已按像幅比换算成水平视场角**（`Core/utils/fov.py`）、距离优先级链（显式/AIS > 手动 OCR > OCR > 固定 > 硬件 > 无，且**没有距离时返回 0 而不是编造**）正确；真正的缺口是**平行投影口径的系统偏差没有被报告**。为此新增**透视交叉校验**：逐点射线模型 `d·\|tan(tilt+atan((y−c_y)/f)) − tan(...)\|` 与交付口径 `h·d/f` 并列算出，偏差百分比写进 `ShipDetectionResult.perspective_deviation_pct` 并显示在结果卡片第四行（≥ 3 % 变警示色）；**交付高度仍走交底书 E2 的 `h·d/f`，口径不变** | `Core/measurement/geometry.py`、`Core/measurement/detector.py`、`Core/measurement/types.py`、`UI/mixins/result_ops.py` |

**本轮顺带改写的既有验收脚本**（否则回归会红）：

- `tools/verify_round13/14/21/22/23/24_acceptance.py`：结果卡片从 **3 行**变为 **4 行**（新增「水线判据 / 透视偏差」一行），
  相应断言改为 4 行 + 分隔线 3 道（原来 2 道）；
- `tools/verify_metrics.py`、`tools/verify_round25_acceptance.py`：参考值提示行格式（`个样本：` → `个样本｜`）按需求 5 定稿而改写；
- `tools/acceptance_test.py` 的 I4（界面无内联硬编码样式）促使"虚化"样式改用设计令牌 —— 配色不再写死在界面代码里。

**回归结果**：全量自动化回归 **1756 项断言 0 失败**（另 `pytest tests/` **34/34**，合计 **1790 项**，
**31 个计数套件**）—— 原始记录 `logs/battery_round28.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.28。

---

### 3.38 第二十九轮调整（2026-12-02）：视频进度条续播语义 / 光流测高曲线去"持续走高"与去"先凹后回" / 屏幕自适应缩放（组件随屏幕放大）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **3 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十八）。
> 载体 `tools/verify_round29_acceptance.py`（**83 项断言，0 失败**）。
> **范围**：横跨"视频交互 / 水线光流与时序滤波 / 全局界面缩放"三类。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | 视频播放时**拖动进度条可以接着播放**；**播完后再拖动进度条应当保持暂停**，播放按钮亮起，点播放才继续 | 进度条拖动语义按"**拖动前是否已播完**"分流：① 线程新增 `seek_to_frame(frame_number, resume=None)`，`resume=None` = 由线程自决（播放中拖动 → **接着播**），`resume=False` = 明确不续播（**已播完**时拖动 → 保持暂停）；② 视频播完不再让线程退出，而是停在片尾待命（进度条仍可往回拖）；③ 主窗口记 `_slider_ended_before`（按下滑块时是否已播完），释放时据此下发 `resume`；④ `_sync_pause_ui()` 统一"播放/暂停"按钮文案与可用状态，暂停时按钮显示「播放」且可点 | `UI/threads/video.py`、`UI/mixins/media_ops.py`、`UI/main_window.py` |
| 2 | 精度统计里的**高度曲线仍有剧烈变化**：LK 方法在某些时段后**持续走高**，Farneback 方法在某段时段**走低然后又回来** | 四个根因逐个拆掉：① **位移估计量错了对象** —— 旧口径 LK 在**整个船框**、FB 只取**框正中一行**上求位移，量到的其实是**水面**的运动；现在 LK / FB 统一只量**船体带**（`camera_vy` 用的同一条带）；② **滤波自反馈** —— 判据失效时的"航位推算值"被当成**测量**喂回卡尔曼，滤波器输出又成了下一帧推算的基准，常速模型把这份持续偏差当成**速度** → 位置一路爬升；现在推算值**只作输出**，不进卡尔曼、不进实测历史，基准只由**真实测量**驱动；③ **R 增长无上限** —— σ̂ 把测量噪声撑大后滤波器"不信测量"，输出落后于真实值（看着**走低一段**），抖动结束 σ̂ 塌回、输出又**追上来**（**然后回来**）；现在 σ̂ 的影响封顶在 `kalman_sigma_gain_cap = 2.0`；④ **判据失效段输出冻住** —— 推算基准恒为"最后一次实测"，输出在失效段**停住**，恢复时**跳回来**；现在按**实测速度**逐帧推进卡尔曼位置（新增 `ScalarKalmanFilter.advance()`），推算链连续推进、恢复时无台阶 | `Core/waterline/optical_flow.py`、`Core/tracking/scalar_kalman.py` |
| 3 | 完善各个组件，**在不同屏幕间不出现错乱 / 换行 / 显示不全**；笔记本上正常，**放到大屏上组件没有自动放大** | 缩放模型改成**两层**：**实际缩放 = 自动缩放（按屏幕尺寸）× 用户缩放（0.5~1.5 滑条）**。自动缩放 `min(w/1920, h/1080)` 并钳制在 **[1.0, 1.5]**（**小屏绝不缩小**，大屏最多放大 1.5 倍）；`scale_px` / `font_px` / 样式表度量 / 表格列宽 / 右面板下限 / 启动画面全部改走**实际缩放**；新增 `ScreenOpsMixin` 订阅 `primaryScreenChanged` / `screenAdded` / `screenRemoved` 与窗口换屏事件（PyQt5 5.15 没有 `QEvent.ScreenChangeInternal` 枚举名，按编号 214 / 216 判断），**换屏后重建界面**并按新比例恢复；窗口初始按屏幕可用区域摆位（92 % × 86 %，留 24 px 边距）；数据库表末列改 `Stretch` + 按缩放设置最小宽度，列不会被挤扁 | `UI/style.py`、`UI/mixins/screen_ops.py`、`UI/mixins/ui_builders.py`、`UI/main_window.py`、`UI/progress_window.py` |

**本轮实测证据**（`tools/verify_round29_acceptance.py`，全部为合成场景的可复现测量）：

| 场景 | 旧口径 | 新口径 |
|---|---|---|
| 判据连续失败 + 位移带固定偏差 0.5 px/帧，跑 60 帧 | 位置**持续爬升 +29.0 px** | 漂移 **+0.0 px** |
| 判据失效 10 帧后恢复（船体实测速度 0.5 px/帧） | 失效段偏离 **4.50 px**，恢复瞬间**跳 3.00 px** | 偏离 **1.00 px**，恢复步进 **1.00 px**，失效段累计推进 4.0 px |
| σ̂ 把测量噪声撑大 | `meas_var` 一路涨到 **47.4**（基准 11.25 的 4.2 倍） | 封顶 **22.5**（基准 × 2） |
| 合成船体平移 +4 px，水面不动 | 旧 LK **+0.00 px** / 旧 FB **+0.06 px**（量的是水） | 新 LK **+3.65 px** / 新 FB **+2.82 px**（量的是船体） |
| 屏幕 1920 / 2560 / 3840 宽 | 组件尺寸固定，小屏挤、大屏留白 | 自动缩放 1.00 / 1.33 / 1.50，三档均**0 处控件裁切或换行裁切** |

**收尾修正（2026-12-02，手动启动时暴露）**：启动画面 `UI/progress_window.py`
曾写 `QFont(family, 24 * _s)`，而缩放系数是 **float** ——
`QFont(family, pointSize)` 重载**只接受 int**，程序在启动第一步就抛
`TypeError: argument 2 has unexpected type 'float'` 直接崩掉。
已改为 `QFont(family)` + `setPointSizeF(24.0 * _s)`。
同时发现全局 QSS 的 `QWidget { font-size }` **优先级高于 `setFont`**，
三处 `setFont` 一直被盖掉（字号恒为 13 px，不随屏幕放大）——
已改为在各自 `setStyleSheet` 里写 `font-size: scale_px(32)px`。
实测启动画面字号：缩放 1.0 → 32 px，1.333 → 43 px，1.5 → 48 px。
此前验收脚本从未构造过 `ProgressWindow`，现已补上 **9 条断言**钉住这个场景。

**回归结果**：全量自动化回归 **1842 项断言 0 失败**（另 `pytest tests/` **34**，合计 **1876 项**，
**32 个计数套件**）—— 原始记录 `logs/battery_round29.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.29。

### 3.39 第三十轮调整（2026-12-02）：检测节流改按**视频时间**（样本数 = 时长 × Hz）/ 高度稳定性专项（Hampel + Theil–Sen 趋势 + 判据迟滞 + 亚像素 + 距离稳健平滑）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **2 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §三十九）。
> 载体 `tools/verify_round30_acceptance.py`（**48 项断言，0 失败**）。
> **范围**：① 视频检测**节流口径**；② 逐帧测高的**时序稳定性**。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | "检测个数是不是有问题呀？我设为 1 Hz，视频时长 60 s，为什么样本能有 70 多个？" | **根因不是重复写库，而是节流基准错了**：原来按**墙钟**节流，而实测播放速度只有 **0.3~0.5 倍**（推理耗时拖慢），60 s 视频实际播了约 **200 s 墙钟** → 触发约 **187 次**检测，而库里 OSD 时间只跨了 60 s，于是"样本数"远大于"时长 × Hz"。改法：① 节流基准换成**视频时间**（`CAP_PROP_POS_MSEC`），与播放速度彻底解耦；② `_detect_running` 标志改在**调用方线程**置位（原先放在 worker 里，主循环下一帧就可能看到 False → **同一帧被并发触发两次检测** → 一次检测写两条样本）；③ seek 后重置视频时间基准（否则往回拖不再触发检测）；④ 改检测频率时重算节流间隔；⑤ 视频时间不可用（`POS_MSEC <= 0`）时退回墙钟节流 | `UI/threads/video.py` |
| 2 | "高度计算还是不太稳定；请再改善；这个一定要实现，可以看看主流的方法有哪些优化方法，给用上" | 新增 `Core/tracking/signal_filters.py`（学界/工程界在时序测高上真正在用的方法，每个方法对应一类明确的病因）：① **Hampel 滤波器**（Hampel et al., 1974）运行中位数 + MAD(×1.4826)，离群点用**局部中位数替换**（不冻结、不跳变），窗口存**原始值**，容差带绝对下限与相对下限（MAD=0 不再把序列顶死），**连续偏离 3 帧判为真实台阶直接采信**；② **Theil–Sen 稳健回归**（Theil 1958 / Sen 1968）做因果局部线性趋势，崩溃点 **50 %** —— 孤立尖刺被忽略、真实台阶一两帧跟上，斜率限幅、拟合值夹在观测区间内（台阶不过冲）；③ **判据迟滞（施密特触发）**：两套水线判据不再每帧互相抢 —— 挑战者要**领先 `fuse_conf_margin`** 且**连续 2 帧**领先才接管，现任缺席的帧**不改写信任锚点**；④ **亚像素保留**：水线浮点行号一路交到像素高度（原先 `int()` 截断引入 ±0.5 px 量化噪声）；⑤ **距离稳健平滑**：`H = h·d/f` 对距离是 1:1，放大的是距离本身的抖动，按来源分路做 Hampel + 中位数窗，变化超 20 % 判为"改了设置"直接采信；⑥ **随机误差改正器**：容差下限 `max(0.5·m/px, 1e-3·|值|)`（MAD=0 不再冻结输出），连续拒绝达上限时**重设基准**（真实台阶 5 帧内跟上） | `Core/tracking/signal_filters.py`、`Core/correction/random_error.py`、`Core/correction/height_corrector.py`、`Core/waterline/optical_flow.py`、`Core/measurement/detector.py` |

**本轮实测证据**（`tools/verify_round30_acceptance.py`，全部为可复现的合成场景测量）：

| 场景 | 旧口径 | 新口径 |
|---|---|---|
| 60 s 视频 @1 Hz，播放速度 0.3×（墙钟 200 s） | **187 次**检测（样本数 ≈ 187 ≫ 60） | **60 次**（= 时长 × Hz），0.3× / 0.5× / 1× / 2× **均为 60 次** |
| 60 s 视频 @2 Hz / 0.5 Hz | 随播放速度漂移 | **116 次**（帧量化：25 fps 下 0.5 s 需跨 13 帧）/ **30 次** |
| 高度序列带 σ=0.25 m 噪声 + 每 9 帧一个 +4 m 尖刺 | 最大跳变 **4.14 m** | 最大跳变 **0.253 m**（↓94 %），末段中位数 29.86 m（真值 30.0） |
| 真实台阶 20 m → 26 m | 输出被顶死在 20 m | 台阶后**第 5 帧**越过 25 m，末值 26.0 m |
| 距离 1000/1002/998/1001 m | 逐帧抖动 | 平滑后相邻差 ≤ 2 m；距离突变到 1500 m **立即采信**（不拖） |
| 水线判据置信度 0.60 vs 0.65（差 < margin 0.15） | 每帧重新投票，来回抢 | 维持现任（`incumbent_kept`）→ 连续 2 帧领先才切（`switched`） |
| 亚像素水线 258.37 / 上边缘 100 | 像素高度 **158**（整行量化） | 像素高度 **158.37**（无亚像素时仍退回整行，兼容旧路径） |

**回归结果**：全量自动化回归 **1890 项断言 0 失败**（另 `pytest tests/` **34**，合计 **1924 项**，
**33 个计数套件**）—— 原始记录 `logs/battery_round30.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.30。

### 3.40 第三十一轮调整（2026-12-02）：屏幕缩放改用**主流软件的处理方式**（取消几何缩放 / 窗口铺满 / 布局自适应）/ 高度稳定性**再修一次**（Hampel 前置 + 稳健局部线性 + 量级突变重同步）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **2 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §四十）。
> 载体 `tools/verify_round31_acceptance.py`（**38 项断言，0 失败**）。
> **范围**：① 屏幕/窗口缩放模型；② 逐帧测高的时序稳定性。
>
> ⚠️ **本轮含一处"取代"**：需求 1 **取代第二十九轮需求 3**（"屏幕自适应缩放"，
> 按屏幕大小把界面整体放大）。第二十九轮的验收断言
> （`tools/verify_round29_acceptance.py::_req3`）已按新口径**改写**并登记取代关系。

| # | 需求 | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | "屏幕自动缩放没有处理好，这是个大问题（**使用主流软件的处理方式**）" | 第二十九轮的做法是**几何缩放**：屏幕比 1920×1080 大多少，界面（字号、间距、固定宽高）就整体放大多少（2560×1440 → 1.33×、3840×2160 → 1.50×）。这**不是**主流桌面软件的做法 —— Chrome / VS Code / JetBrains 都**不做**按屏幕的几何缩放，而是：① 字号与间距**固定**（逻辑像素），**物理**缩放交给操作系统/Qt 的高 DPI；② 窗口**铺满**屏幕可用区域；③ 面板与画面区**随窗口拉伸**吸收多余空间；④ 用户缩放滑块是**唯一**的整体缩放入口（浏览器式）。本轮按此改写：① `AUTO_SCALE_MIN = AUTO_SCALE_MAX = 1.0`，`compute_auto_scale()` **恒返回 1.0**（保留函数只为调用方不必大改），`set_auto_scale()` 把任何外部要求钳到 1.0；② **取消"缩放变了就重建整个界面"**（重建既慢又会闪），换屏只重摆窗口；③ 窗口按可用区域**铺满**（`FILLED_RATIO = 0.85`、留 24 px 边距）；④ 分割器给画面区更多初始宽度（620/940），stretch 保持 **42/58**（改成 1/0 会把画面区压到 380 px 下限、右侧控制面板被迫滚动 → 第二十六轮回归红）；⑤ 物理 DPI 仍由 Qt 负责（`AA_EnableHighDpiScaling` / `AA_UseHighDpiPixmaps` 保留） | `UI/style.py`、`UI/mixins/screen_ops.py`、`UI/mixins/ui_builders.py`、`UI/main_window.py` |
| 2 | "高度计算时的稳定性，**更差了**，再修改" | 病因已定位：**第三十轮的链把 Hampel 放在中位数窗之后**，Hampel 看到的是**阶梯**序列（MAD ≈ 0 → 容差退化到下限）→ **每一条真实台阶都被判成离群** → 先"冻住" 3 帧、再直接采信 → 正是用户说的"更差了"。本轮换成：**Hampel 看原始信号 → 稳健局部线性（两遍 Theil–Sen，取值 = 内点时间中位数 + 领先 1 帧）→ 滑动中位数(3) → 自适应限速**；并给限速器补了**量级突变重同步**（观测明显超出当前速率包络 → 直接采信，否则真实台阶会被限速器"慢慢磨"上来）；`RandomErrorCorrector` **降级为纯统计参照**（窗口 7，不参与输出、不冻结、不强制重同步）；距离平滑从"按来源分路"改成**单一窗口**（来源逐帧翻转时分路窗口几乎是空的） | `Core/tracking/signal_filters.py`、`Core/correction/height_corrector.py`、`Core/measurement/detector.py` |

**本轮实测证据**（`tools/verify_round31_acceptance.py`，全部为可复现的合成场景测量）：

| 场景 | 旧口径 | 新口径 |
|---|---|---|
| 屏幕 1366×768 / 1920×1080 / 2560×1440 / 3840×2160 | 自动缩放 1.00 / 1.00 / **1.33** / **1.50**（整体放大） | **恒为 1.000**（任何屏幕都不整体放大） |
| 窗口在 1920×1080 / 2560×1440 / 3840×2160 下 | 随缩放系数变大 | **1896×1056 / 2536×1416 / 3816×2136**（铺满可用区域） |
| 换屏（1920×1080 → 3840×2160） | 右面板下限、表格列宽**整体放大** | 右面板下限 **640 → 640 px**、表格列宽 **220 → 220 px**、字号 **13 → 13 px**（尺寸固定）；画面区 **626 → 1341 px**（随窗口拉伸） |
| 用户滑块 125 % | —— | 字号 **13 → 16 px**（滑块是**唯一**的整体缩放入口） |
| 真实视频 36 帧高度序列 | 第三十轮链：最大跳变 **0.480 m**、逐帧抖动离散度 0.127 | **0.327 m**、**0.091**（分别 ↓32 % / ↓28 %） |
| σ=0.25 m 噪声 + 每 9 帧 +4 m 尖刺 | 输入最大跳变 **4.140 m** | 输出 **0.155 m**（↓96 %），末段中位数 29.893 m（真值 30.0） |
| 真实台阶 20 m → 26 m | 先"冻住"再"跳一下" | 台阶后**第 7 帧**越过 25 m，末值 **26.000 m** |
| 缓慢真实台阶 0.25 m/帧 | —— | 台阶段最大单帧变化 **0.250 m**（无"某一帧突然跳一下"） |
| 距离来源逐帧翻转（OCR/手动交替） | 分路平滑几乎失效（每路窗口都是空的） | 单一窗口平滑后 **[1000.0, 1001.0, 1000.0, 1001.0, 999.0, 1000.5]**；大幅变化立即采信 |

**回归结果**：全量自动化回归 **1929 项断言 0 失败**（另 `pytest tests/` **34**，合计 **1963 项**，
**34 个计数套件**）—— 原始记录 `logs/battery_round31.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.31。

---

### 3.41 第三十二轮调整（2026-12-02）：**Farneback 水线判据重写**（方向反了 → 刚体相干）/ 融合阶段**硬性禁止**把高度抬高 / 卡尔曼**预热**（"刚开始检测"不再偏高）

> 📌 **轮次说明**：本轮对应用户一次性提出的 **1 条需求**（含 3 个子句，清单见
> [docs/整理说明.md](docs/整理说明.md) §四十一）。
> 载体 `tools/verify_round32_acceptance.py`（**45 项断言，0 失败**）。
> **范围**：① 水线的光流判据本身；② 双判据融合；③ 逐帧测高的起始段。
> 参考素材：`test_example_data/413289060示例数据片段1.mp4` +
> `test_example_data/413289060示例数据.csv`（MMSI **413289060**）。

**病因（实测，不是推测）**

1. **旧的 Farneback 判据方向是反的**。旧判据拿"行内垂直位移的离散度 IQR"当湍动度，
   指望"船体相干（IQR 小）→ 水面湍动（IQR 大）"。实测这条船的成像**恰好相反**：
   船体是**无纹理暗区**，Farneback 在那一带基本是噪声（IQR ≈ **0.19 px**）；
   水面有浪纹，光流反而算得更准（IQR ≈ **0.03 px**）。
   于是"相干 → 湍动"这个前提**几乎从不成立** ——
   实测**相邻帧命中率只有 0.8 %（1/120）**，光流判据等于没在工作；
   而偶尔成立时，落点又比真水线**低 4~10 px**（画面更靠下 = 像素高度更大 = 船更高），
   这正是用户说的"**Farneback 方法刚开始检测时高度计算偏高**"的机制。
2. 生产链路上光流判据拿到的是**上一检测帧**（`detect_hz=1` @30 fps → **间隔 30 帧**），
   帧间位移更大，偏差被放大。
3. 融合阶段是**按置信度加权平均**的 —— 光流的系统偏差被**直接带进高度**。
4. 卡尔曼的**第一次测量原样成为初始位置**（不做平滑），
   而第一帧恰恰最不稳（刚建轨、框还在收敛、判据刚起效）。

**本轮改动**

| # | 需求（用户原话） | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | "高度计算还是需要再优化，而且 Farneback 方法在刚开始检测时还会存在**高度计算偏高**（**仅有水线检测时也偏高**）；需要再优化高度处理时**稳定性以及精度**；一定要优化" | ① **光流判据重写**：改看"**整行相对相机的垂直位移**" —— 船体是刚体，整块随相机一起动（残差 ≈ 0）；水面被浪推着动（残差明显偏离 0）。阈值取**船体参考带**（框底以上一整段）的稳健水平（P85）再除以 `flow_coh_k = 2.5` → **随帧间运动量自动缩放**，相机一动一动都不用改参数；交界下面必须**持续偏离** `flow_coh_sustain = 3` 行（排除孤立噪声）；**不做亚像素插值**（实测插值反而 MAE 变大）。② **融合阶段硬性禁止抬高高度**：只要密度判据可信（`conf ≥ 0.5`），融合落点**不允许**比它更低，最多低 `fuse_max_downward_px = 2` px，超出即夹住并在 `fusion` 里如实记录（`downward_clamped` / `clamp_from` / `clamp_to` / `y_final`）。③ **卡尔曼预热**：先攒够 `kalman_warmup_samples = 3` 个测量，用**中位数**作为初始位置；预热期间**照常记账**（实测历史 / 航迹当前水线），只是不把测量喂给卡尔曼 | `Core/waterline/optical_flow.py` |

**本轮实测证据**（`tools/verify_round32_acceptance.py`，真实视频 + AIS，MMSI 413289060）：

| 场景 | 旧口径 | 新口径 |
|---|---|---|
| 光流判据**相邻帧**命中率 | **0.8 %**（1/120，等于没在工作） | **87 %**（39 帧中命中 34 帧） |
| 光流落点 − 密度落点（5 帧间隔） | **+4.16 px**（系统性偏低 ⇒ 高度系统性偏高） | **−0.22 px**（开头区段）/ **−1.63 px**（全片） |
| 光流落点 − 密度落点（生产间隔 30 帧） | —— | **−0.82 px**（不偏低 ⇒ 不会抬高高度） |
| 最坏单帧落点偏差 | **+10.2 px** | **8.77 px**（正向尾部 +6.08 px，且会被融合夹住） |
| 融合落点相对可信密度水线的最大下偏 | 无约束（可任意低） | **+1.94 px**（夹紧上限 2 px） |
| 卡尔曼起始段 | 第 1 帧**原值**直接当"真值" | 前 3 帧取**中位数**作初始位置（实测 100/130/110 → 100/115/110） |
| 全视频 475 采样帧：高度标准差 | **0.500 m** | **0.486 m** |
| 全视频 475 采样帧：光流参与融合的帧数 | **52 / 475（11 %）** | **415 / 475（87 %）** |
| 全视频 475 采样帧：高度中位数 | 22.780 m | 22.710 m |

**回归结果**：全量自动化回归 **1974 项断言 0 失败**（另 `pytest tests/` **34**，合计 **2008 项**，
**35 个计数套件**）—— 原始记录 `logs/battery_round32.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.32。

---

### 3.42 第三十三轮调整（2026-12-03）：超高事件记录的**检索 / 处理**返工 —— 「处理选中」不再漏条、「检索」不再串条

> 📌 **轮次说明**：本轮对应用户一次性提出的 **2 条需求**（清单见
> [docs/整理说明.md](docs/整理说明.md) §四十二）。
> 载体 `tools/verify_round33_acceptance.py`（**36 项断言，0 失败**）。
> **范围**：① 超高事件列表的「处理选中 / 全部处理 / 删除」；② 事件列表的**检索**与统计。

**病因（实测复现，不是推测）**

| # | 现象 | 实测到的成因 |
|---|---|---|
| A1 | 点「处理选中」，**总有几条没处理** | 事件表是 **单选模式**（`QAbstractItemView.SingleSelection`）—— 用户按住 Ctrl 再点另一行，Qt 会把上一行的选择清掉，**最后永远只有一行**被处理 |
| A2 | 同上 | 整个处理循环包在**一个 try** 里 —— **任何一行**抛异常，后面所有行都不处理，而且只在控制台 `print`，界面上一点提示都没有 |
| A3 | 同上，且**处理到了不对的记录** | 没有主键的行（入库失败留下的内存副本）走的是"**按 `event_time` 找第一条**"的回退匹配。`event_time` 只到**秒**，1 Hz 检测时同一秒可能有多条事件 —— 实测把 **id=2** 处理了，真正该处理的 **id=1 纹丝不动** |
| B1 | 检索时**有几条不对**（删了又冒出来） | 「删除已处理」把记录从 SQLite 删了，但**内存缓冲里还留着一份副本**，刷新时又冒出来；冒出来的那行**没有主键**，正好又踩进 A3 的岔路 |
| B2 | 同上 | 来源列显示的是 `image` / `video`，而筛选下拉写的是「图片 / 视频」—— 同一列两种说法，用户按"视频"筛完再在表里找 `video`，很容易以为筛错了 |
| C | （根因）记录**静默丢失** | `insert_over_height_event` 把**所有**白名单列都塞进 INSERT，调用方少给一个键就显式写 NULL，直接违反 `NOT NULL DEFAULT` 约束 —— 整条记录写不进去，只在控制台 print 一行，界面上看着"记录出来了"其实库里没有 |

**本轮改动**

| # | 需求（用户原话） | 落地要点 | 关键文件 |
|---|---|---|---|
| 1 | "为什么我点击**处理选中**时，**总有几条记录没有处理**" | ① 事件表改 **多选**（`ExtendedSelection`），Ctrl 加选 / Shift 连选都能用；② 处理循环改成**逐行隔离** —— 一行失败不连累其余行，失败的行会在弹窗里**逐条列出**（时间 + 船号）；③ 主键缺失时按**完整事件键**（会话号 + 事件时刻 + 船号 + 高度 + 帧号）回查，**绝不**按时间近似匹配；④ 操作结果写进**状态栏**（`_last_op_note`）："已处理 N 条；M 条失败 / N 条未入库（仅在本机标记）" | `UI/panels_alert.py` |
| 2 | "然后**检索**的时候为什么**还是有几条不对**" | ① 内存缓冲改为**只放未入库的事件** —— 入库成功当场就从缓冲里删掉，**数据库成为唯一事实来源**，删掉的记录不再"复活"；② 「删除已处理」同步清掉内存副本；③ 来源列显示**中文**「图片 / 视频」，与筛选下拉口径一致；④ 合并内存记录与库记录后**统一按 limit 截断**，不再出现"显示条数比 limit 多"；⑤ 统计数字一律用**数据库真实计数**（`count_over_height_events`），不受 `limit` 截断影响 | `UI/panels_alert.py` |
| C | （根因修复） | `insert_over_height_event` **只写有值的列** —— DEFAULT 只在不写这一列时生效，显式写 NULL 会违反 NOT NULL；同时新增 `find_over_height_event_id`（完整事件键查找）与 `find_over_height_event_ids`（多候选诊断） | `Core/database/manager.py` |

**本轮实测证据**（`tools/verify_round33_acceptance.py`，真实 SQLite + 真实 `AlertPanel`）：

| 场景 | 旧口径 | 新口径 |
|---|---|---|
| 事件表选中模式 | `SingleSelection`（只能选 1 行） | `ExtendedSelection`（Ctrl 多选，实测选中 3 行 → **3 行全部处理**） |
| 单行处理失败 | 整批中断，**后面所有行都不处理**，界面无提示 | 其余行**全部处理**（实测 5/5），弹窗列出失败行，状态栏写"已处理 5 条；1 条失败" |
| 同秒两条事件（`16:14:31`，帧 10 / 帧 11） | 回退匹配处理了 **id=2**，**id=1 没动** | **谁都不误伤**（实测全表 `{2: 0, 1: 0}`），该行如实标注"未入库" |
| 「删除已处理」后 | 表里仍剩 2 行（**复活**，且无主键），库里 0 条 | 表里 **0 行**，库里 **0 条** |
| 「删除选中」后 | 可能复活 | 表里 2 行**全部带主键**，无复活 |
| 来源列 | `image` / `video` | `图片` / `视频`（与下拉筛选口径一致） |
| 统计数字 | 受 `limit` 截断影响 | 用数据库真实计数（"共 6 条，待处理 6 条"） |
| 缺列入库 | 整条记录**静默丢失**（只有控制台 print） | 正常入库并返回主键（`id=1`），默认值正确填上 |

**回归结果**：全量自动化回归 **2010 项断言 0 失败**（另 `pytest tests/` **34**，合计 **2044 项**，
**36 个计数套件**）—— 原始记录 `logs/battery_round33.log`，逐条核验明细见
[docs/验收测试报告.md](docs/验收测试报告.md) §2.33。

---

## 四、简化 / 占位 / 有缺陷的功能（必须补的）

> 这一节是"如实清单"。凡标注 ❌ 的，都不是"配置没开"，而是**代码路径本身缺失或算错**。

> **本轮重构已修复的问题（2026-11 版）**
>
> | 原编号 | 现状 | 落点 |
> |---|---|---|
> | 2 姿态改正旋转矩阵未生效 | ✅ 已重写 | [Core/correction/attitude.py](Core/correction/attitude.py) 走 ORB→本质矩阵→`recoverPose`→R,t→单应，不再用 `acos(宽高比)`；改正量按几何量 **H/cosθ** 给出，R=I 时恒等、无参考帧时**不改正**（不再套用来源不明的常数） |
> | 3 相机倾角量纲不自洽 | ✅ 已重写 | 量纲错误的 `arcsin(h_px/d)` 换成 `atan(h_px/f)`（像面张角）；且该项改正**默认关闭**（见下方"只保留两项改正"） |
> | 4 P_world 与 P_pixel 维度不符 | ✅ 已重写 | [Core/measurement/geometry.py](Core/measurement/geometry.py) 显式实现 WCS/CCS/ICS/PCS 四坐标系变换 |
> | 5 畸变改正未参与几何 | ⚠️ 默认关闭 | 畸变系数（k1=−0.02、p1=−0.005）是**假设值**、无标定依据，会给高度引入稳定系统偏差，故默认关闭；待拿到相机标定参数后再开启 |
> | 6 手动改参数后不重算 | ✅ 已修复 | 手动参数变更后调用 `detector.calculate_ship_height()` 原地重算并刷新结果面板 |
> | 7 数据库复用定位必崩 | ✅ 已修复 | 改用 `manual_input_widgets[...]`，兼容旧控件名 |
> | 8 `_draw_results` NameError | ✅ 已修复 | 绘制逻辑独立到 [Core/measurement/drawing.py](Core/measurement/drawing.py)，并新增 `ShipDetector._draw_results()` 供视频线程调用 |
> | 10 导出 CSV 距离列恒空 | ✅ 已修复 | 字段名改为 `laser_distance` |
> | 14 光流名不副实 | ✅ 已修复 | [Core/waterline/optical_flow.py](Core/waterline/optical_flow.py) 实现 Farneback / Lucas-Kanade 双通道边缘提取 |
> | 18 随机误差滤波等于没开 | ✅ 已修复 | 改为按 `track_id` 的独立滑动窗口 + EMA 平滑 |
> | 23 数据库无索引/无迁移 | ✅ 部分修复 | 新增 `tracks` / `track_observations` 表与索引；迁移版本表仍待补 |
> | 25 无测试 | ✅ 已修复 | 新增 [tools/verify_measurement.py](tools/verify_measurement.py) 端到端自检（44 项）、[tools/acceptance_test.py](tools/acceptance_test.py) 企业验收套件（62 项）、[tools/verify_functions.py](tools/verify_functions.py) **功能正确性独立复算**（90 项：用闭式解/手算值交叉验证测高、AIS、跟踪、改正、数据库、超分、分割、OCR，并含本轮缺陷修复的回归项）与 `tests/` 分层用例 |
> | 26 OCR 判为“项目不使用” | ✅ 已修复 | 注释与文档统一改为“本项目**使用** OCR 识别 OSD”；OCR 实现收拢到 [Core/ocr/](Core/ocr/) 五模块 |
> | 27 单独调用检测器高度恒为 0 | ✅ 已修复 | 检测器默认开启 OSD 自动识别（界面流程仍走 Phase-1 结果，避免重复计算） |
> | 28 OCR 解析：全角数字/“倍数”被误改写 | ✅ 已修复 | 归一化增加全角→半角映射，“倍数”不再被替换成“x” |
> | 29 手改参数后主点缺失导致内参计算失败 | ✅ 已修复 | 内参反算对 `c_x/c_y` 缺失做图像中心兜底 |
> | 30 卡尔曼速度项永远学不到 | ✅ 已修复 | [Core/tracking/kalman.py](Core/tracking/kalman.py) 协方差初值按 SORT 把 `P[4:,4:]` 放大 1000（原值使 `P[4:,0:4]≡0` → 卡尔曼增益的速度行恒为 0，滤波器退化成"位置不变"）；观测噪声改为随目标尺寸自适应，Joseph 形式更新保证 P 对称正定 |
> | 31 高度 EMA 被重复平滑 | ✅ 已修复 | 平滑只在 `ShipTracker.apply_heights()` 做一次；`update()` 里的第二次 EMA 会把恒定 100 m 压成 71.4 m（系统性偏低 29%） |
> | 32 航迹号跨视频复用 | ✅ 已修复 | `ShipTracker.reset()` 不再重置编号；切视频/图片序列时 UI 调用 `detector.reset_tracking()`，并开启新的航迹会话 |
> | 33 分割修正量与上报边缘不同源 | ✅ 已修复 | 掩膜先被裁到精化边缘、再重算 Δh_edge，得到的是另一组边缘；改为把已知边缘传入 `edge_error_correction()` |
> | 34 边缘改正 e1 符号在两处相反 | ✅ 已修复 | 检测器写 `edge_correction_px`、改正器读 `edge_error_px`（键名不一致 + 符号相反）→ 统一为"加法约定"，键名统一为 `edge_error_px` |
> | 35 测高用的上下边缘不同源 | ✅ 已修复 | 上边缘取分割（有置信度门槛）、下边缘取光流水线（无光流时退回分割底边），并记录 `edge_sources`；边缘交叉时退回检测框 |
> | 36 AIS 默认 CSV 路径错误 | ✅ 已修复 | 文件移到 `Core/distance/` 后只上溯两级只能到 `Core/` → 改用 `Core.utils.app_paths.get_bundle_root()`；**2026-11-27 起进一步取消默认路径**：AIS 一律由用户在界面上「导入」，不再自动加载任何内置/项目内 CSV（换一台电脑不会因为路径不存在而报错或读到别的文件）。命令行工具 `integrated_distance_calculator.py` 也改为必须显式传入 CSV 路径 |
> | 37 AIS 只认 receiveTime 列 | ✅ 已修复 | 换列名后所有点时间戳为 0 → 整条轨迹塌成一个点且**不报错**（距离恒 0）；新增 `_parse_ais_time_ms()` 兼容多种时间列与秒/毫秒 |
> | 38 纯时间戳被解析成 1900 年 | ✅ 已修复 | "10:33:21" 这类 OSD 时间戳补上当天的日期，AIS 距离不再静默为 0 |
> | 39 数据库建目录用了全局路径 | ✅ 已修复 | `_ensure_dir_exists()` 改按本实例 `db_path` 建目录，自定义路径不再 "unable to open database file" |
> | 40 老库缺列导致测量记录写不进 | ✅ 已修复 | `mmsi` 等列的迁移移到 `_init_db()` 里幂等执行（原来只在 `upgrade_database()` 里做，UI 不会调用），并补 `timestamp` 索引 |
> | 41 按会话删航迹会误删其它会话 | ✅ 已修复 | 会话号含 `_`，在 `LIKE` 里是单字符通配符 → 改用 `ESCAPE` 转义 + 独立 `session_id` 列精确匹配 |
> | 42 快速目标断轨 | ✅ 已修复 | 只用 IoU 门限时 60 px/帧 的目标相邻帧零重叠必然断轨；关联代价增加卡尔曼运动兜底（马氏距离在门限内即可匹配，优先级低于 IoU 达标配对） |
> | 43 OCR 视场角误抓（高度差 35 倍） | ✅ 已修复 | [Core/ocr/parser.py](Core/ocr/parser.py) 的宽松正则把"俯仰角:1.0"、"温度:25.5"里的数字当成视场角；而 `f_y = W_img/(2·tan(fov/2))` **完全不含 f_mm**，抓错一次高度就差几十倍。改为：只认带明确视场语义的写法（视场角/视角/FOV/水平视场…），退化匹配加负向上下文屏蔽（俯仰/水平角/温度/距离/海拔/云台/倾角…） |
> | 44 OCR 焦距兜底截断小数（高度差 2.7 倍） | ✅ 已修复 | 兜底正则 `([0-9]{2,4})\s*mm` 会从 "307.840mm" 里匹配出 "840"（真值 307.84）→ 焦距偏大 2.7 倍；改为允许小数 `([0-9]+(?:\.[0-9]+)?)\s*mm`，并按物理合理区间（5~500mm）择优 |
> | 45 OCR 变倍兜底把云台角当变倍 | ✅ 已修复 | "云台:-0.640/1.0" 被解析成 0.64 倍 / 1.0 倍；兜底匹配增加上下文屏蔽（云台/俯仰/水平角/垂直角/方位/倾角） |
> | 46 分割顶边漏检（高度偏大） | ✅ 已修复 | [Core/segmentation/contour.py](Core/segmentation/contour.py) 的轮廓行门限 `max(0.75·body_width, …)` 要求边缘接近船体满宽，带舱室的船顶边只有船体宽度的 30~50% → 顶边被判成"不是边缘行"，y_top 落到舱室与船体之间。门限改为以噪声基线为主（`baseline×1.6`），实体行宽度门槛由 50% 放宽到 25%（并要求 ≥4 px，桅杆仍被忽略） |
> | 47 百分位语义形同虚设 | ✅ 已修复 | `np.percentile(body_rows, p)` 取的是**行号**集合的分位，≈取最小值（"抗细长离群点"的承诺不存在）；改为**按行宽排序**后再取分位，细长离群行宽度小会被排到后面 |
> | 48 边缘概率图当像素计数 | ✅ 已修复 | HED 输出是 0~1 概率图，`_edge_row_counts` 直接 `sum()` 得到的是"概率之和"，与"占船体宽度的比例"量纲不符；统一按 0.5 阈值二值化后再计数 |
> | 49 SFT 广播崩溃 / 归一化错误 | ✅ 已修复 | [Core/segmentation/sft.py](Core/segmentation/sft.py) 的 γ/β 是 (H,W)、f 是 (H,W,C) → 广播异常；`cv2.filter2D(ones, CV_32F, (ksize,ksize))` 第 3 参数是**卷积核**不是窗口（分母 62 而非 961，常量场被拉偏到 0.765）；β 符号写反（实为锐化，与文档相反）。三处一并修正，常量场现在严格保持 0.5 |
> | 50 SFT 单帧 100 秒 | ✅ 已修复 | 961 次 `np.roll`（且是环绕边界）→ 1920×1080 需 100 s。改为一次性 reflect 填充 + 切片取邻域，并在大图上先缩到 640 再算（现 3.1 s） |
> | 51 auto_contrast 裁掉 80% 画面并崩溃 | ✅ 已修复 | [Core/enhancement/image_enhancement.py](Core/enhancement/image_enhancement.py) 把**灰度裁剪阈值**当**行下标**去切片，彩色路径再 `cv2.merge` 直接抛异常（被 `enhance()` 的 `except: continue` 吞掉，用户只看到"没效果"）。改为 256 项 LUT 线性拉伸，**形状保持不变** |
> | 52 去雾大气光跨图泄漏 | ✅ 已修复 | `estimate_atmospheric_light` 用 `self._last_a` 做跨帧 EMA，检测链路会拿到别的图的大气光 → 整幅偏色、亮度漂移。默认按图独立估计（`temporal_smooth` 显式开启才跨帧），并加 `reset()` |
> | 53 去雾除零出 NaN | ✅ 已修复 | 大气光为 0 时归一化溢出成 inf/NaN 并污染整幅图；大气光与暗通道均加下限保护与 `nan_to_num` |
> | 54 超分 INTER_AREA 放大=最近邻 | ✅ 已修复 | `INTER_AREA` 是缩小用的插值，放大时退化成块状最近邻；改为放大用 `INTER_CUBIC`、缩小才用 `INTER_AREA` |
> | 55 超分质量评分恒为 0 | ✅ 已修复 | 原式按"梯度/对比度比原图提高多少"打分，而插值类超分本就不产生新细节 → 比值≈1 → 恒为 0。改为 **PSNR 重建保真度**（缩回原尺寸比较）+ **相对双线性基线的细节增益** 两项加权（bicubic 0.499 / lanczos 0.528） |
> | 56 深度学习超分构造即崩 + 相对导入错误 | ✅ 已修复 | `DeepLearningSREnhancer.__init__` 直接用 `torch.cuda.is_available()` 却**没有 import torch** → NameError；兜底路径写 `from .superresolution.super_resolution import …` → ImportError。torch 改为可选依赖（缺失时回落 CPU），相对导入修正为 `from .super_resolution import …` |
> | 57 超分降级后仍谎报方法名 | ✅ 已修复 | 深度学习权重缺失时实际用双三次插值，却仍把 `method` 报成 `esrgan`；现在如实上报实际算法 |
> | 58 检测链路与显示链路增强选项不一致 | ✅ 已修复 | `denoise` 在检测链路是双边滤波、在显示链路是高斯滤波；`auto_contrast` 只有显示链路认。统一到 `build_enhancement_methods()`，两条链路共用同一份映射 |
> | 59 参数校验范围与 OCR 解析范围不一致 | ✅ 已修复 | 焦距校验 1~1000mm 而 OCR 能解析 1~2000mm（识别成功却被判非法）；云台水平角校验 [-180,360] 而 OCR 允许 ±360。校验范围对齐到 1~2000mm / ±360° / 变倍 0~200 |
> | 60 姿态改正把噪声位姿当真（高度乱跳 16 倍） | ✅ 已修复 | 海面视频里 ORB 匹配到的多是浪花/反光伪特征，八点法在退化场景下**总能**解出一个 R，但那是纯噪声：实测同一段视频高度在 33 m 与 531 m 之间乱跳。新增**位姿可信度闸门**（[Core/correction/attitude.py](Core/correction/attitude.py) `_check_pose_credibility`）：匹配点数、内点率、估计倾角三项同时达标才允许改正，否则**不改正**并在分析里写明原因。修正后视频高度稳定在 32.3~34.0 m |
> | 61 中文路径读图静默失败 | ✅ 已修复 | OpenCV 的 `imread`/`imwrite` 走窄字符接口，中文路径会**返回 None 而不报错**（本项目样例图 "413289060示例数据.jpg" 即中招）。新增 [Core/utils/image_io.py](Core/utils/image_io.py)（`imread_unicode` / `imwrite_unicode`，改走 `fromfile`+`imdecode`），并替换全部 6 处调用点 |
> | 62 GrabCut 在整幅图上跑（单船 7 s） | ✅ 已修复 | [Core/segmentation/segmenter.py](Core/segmentation/segmenter.py) 的 grabCut 原本作用在整幅 1920×1080 上。改为只裁"检测框 + 背景环"再跑、结果贴回整幅：**7.0 s → 1.9 s**，测高结果逐像素一致（上边缘 399 / 下边缘 578 / 高度 33.79 m 不变） |
> | 63 视频链路分割耗时不可接受 | ✅ 已修复 | 分割（GrabCut+HED）是视频链路最耗时的一步，整帧 7 s（0.14 fps）。按航迹缓存"边缘相对检测框的偏移"（同一艘船若干帧内不变），缓存 10 帧、目标尺度变化 >25% 自动失效：整帧 **7.0 s → 0.54 s**（约 13 倍），实测图像测量结果不变 |
> | 64 增强质量评分恒为 0 | ✅ 已修复 | 与超分同样的问题：按"梯度/对比度相对原图提高多少"打分，去噪类增强本就会**降低**梯度能量 → 恒为 0。改为 PSNR 保真度 + 细节保持 + 对比度三项加权，现在能区分 clahe 0.61 / 去噪 0.28 / 锐化 0.60 |
> | 65 **云台旋转矩阵顺序反了** | ✅ 已修复 | [Core/camera/params_parser.py](Core/camera/params_parser.py) 的 `get_camera_rotation_matrix` 用 scipy **小写** `'zyx'`（外旋）得到 `Ry(tilt)@Rz(pan)`，与"先方位后俯仰"的物理顺序相反 —— pan=30°/tilt=5° 时姿态完全错位。改为**大写** `'ZYX'`（内旋）得到 `Rz(pan)@Ry(tilt)`，与 [Core/measurement/geometry.py](Core/measurement/geometry.py) 的 WCS/CCS 约定一致。实测 5 组 (pan,tilt) 与显式 `Rz@Ry` 逐元素相等（最大偏差 2.2e-16），det=1.0 |
> | 66 **反投影把"欧氏距离"当成"Z 深度"** | ✅ 已修复 | `backproject_to_3d` 原按 `z_depth` 缩放视线方向，而调用方传的是沿视线的**距离** → 投影/反投影往返误差 7.84 m（`atol=1e-3` 直接失败）。现 depth 语义统一为欧氏距离（`K⁻¹[u,v,1]` 归一化成单位方向后缩放）；需要轴向深度的调用方改用新增的 `backproject_to_3d_by_z`。往返误差 **7.84 → 1.2e-13** |
> | 67 **R 的语义在两处不一致** | ✅ 已修复 | 统一为 **camera→world**：`project_point_to_image` 用 `P_cam = Rᵀ(P_world − t)`，`backproject_to_3d` 用 `P_world = R·P_cam + t`。同时 `project_point_to_image` 改为返回**浮点**像素（原 `.astype(int)` 截断亚像素，直接破坏严格互逆） |
> | 68 **主点与焦距没真正参与几何计算** | ✅ 已修复 | [Core/measurement/geometry.py](Core/measurement/geometry.py) 重新自洽化：ICS 定义为**归一化像平面坐标** `(X/Z, Y/Z)`，PCS = `(f·x + c_x, f·y + c_y)`；`ccs_to_ics` 改走标准针孔流程（先投影到像素、再相对主点归一化），`ics_to_pcs` 的 `focal_px` 从**死参数**变成真正参与计算。主点统一为 `(c_x, c_y)`、X↔列 u、Y↔行 v；新增 `ccs_to_pcs` / `ccs_to_wcs` |
> | 69 **畸变分析是空壳（恒返回固定值）** | ✅ 已修复 | 新增模块级 `analyze_distortion(image, …)`，`CameraCalibrationChecker.analyze_distortion` 改为转调。实现链路 Canny → `HoughLinesP` → 按端点邻近拼折线链（记录每处接缝的**有符号转折角**）→ 显著弯折/最大弯曲度统计 → 按径向模型 `k1 ≈ 弓高/距离³` 估计并做**径向一致性投票**（镜头畸变是全局性质，场景自身弧形方向各异）。判定需同时满足弯曲度超阈 + 数据充分 + 径向一致性达标 + \|k1\| 超下限。实测：合成畸变图检出（k1=−0.0107、radial_consistency=1.0），纯直线图**不误报**，真实照片与 `assets/splash_bg.png` 均判 False |
> | 70 **分割模型与检测模型混在同一个下拉框** | ✅ 已修复 | `list_model_files()` 现排除 `*-seg.*`，新增 `list_segmentation_model_files()`；界面拆成"检测模型"与"分割模型"两个独立下拉框。**必须拆**——检测器按 `classes=[class_id=0]` 过滤，而 COCO 的 class 0 是 'person'，误选 `yolo11n.pt` / `yolo11n-seg.pt` 会检出 **0 艘船** |
> | 71 **分割实例可能与检测框不是同一艘船** | ✅ 已修复 | COCO 预训练的 'boat' 类会把画面里所有小艇都检出来，遇到自训练框给出的"大货船"时可能选到框内的另一条小艇：实测货船框 `(845,217)-(1879,619)`（高 402 px）上选中的掩膜**高仅 84 px、IoU 0.058** —— 若直接采纳，测高用的像素高度会从 402 px 错缩到 84 px。新增 [Core/segmentation/segmenter.py](Core/segmentation/segmenter.py) `_check_mask_plausibility`：掩膜与框须重叠、**垂直跨度比 ∈ [0.35, 2.5]**、面积比 ≥5%，任一不满足即丢弃该实例并回退经典路径 |
> | 72 **GrabCut 单船 10.5 s** | ✅ 已修复 | GrabCut 复杂度与像素数近似成正比，大船 ROI 可达 70 万像素。改为 ROI 超过 **16 万像素**先降采样再跑、结果放大回去：**10.5 s → 1.13 s**（9 倍），轮廓精度不受影响 |
> | 73 **分割结果缓存形同虚设** | ✅ 已修复 | 缓存的 `SegmentationResult` **缺 `mask`**（而 `is_valid` 要求 `mask is not None`）→ 每份缓存都被判无效、其边缘被静默丢弃。改为存/恢复掩膜裁剪，缓存真正生效 |
> | 74 **误差改正链路整体抛异常（两项改正全失效）** | ✅ 已修复 | `RandomErrorCorrector` 没有 `current_deviation` 属性，而 `height_corrector.py` 无条件读取它 → `correct_height` 抛 `AttributeError` → **e1 边缘改正与 e2 姿态改正全部没有生效**（实测 `e1_edge`/`e2_attitude` 全为 None）。已在 `RandomErrorCorrector` 中**真正实现**该量（当前值相对滤波后均值的偏差，随 `add_measurement` 维护，缓冲区空时返回 0.0） |
> | 75 **时间戳解析在 7 处各写一遍** | ✅ 已修复 | 收拢到 [Core/utils/timeparse.py](Core/utils/timeparse.py)（`parse_timestamp` / `parse_timestamp_ms`）：格式表一处维护，统一处理"日期与时间缺空格"（`2024-03-2510:00:00`）、ISO8601 的 `T`、紧凑写法（`20240325100000`）、纯时间补当天日期 |
> | 76 **IoU 有两份独立实现** | ✅ 已修复 | `Core/tracking/tracker.py` 的 `_iou` 与 `Core/tracking/association.py` 的 `iou_matrix` 各自写了一遍公式。统一为 `association.bbox_iou`（单框），`iou_matrix` 改为调用它，跟踪器删除本地副本 |
> | 77 **硬件 `connect(interface_type=…)` 参数被忽略** | ✅ 已修复 | `__init__(interface_type)` 决定分支，但 UI 传的是 `connect(interface_type="serial", …)` 关键字 → 构造函数仍是 `simulated`，**选串口实际连的是模拟设备**。三种设备的 `connect()` 现在都从 `kwargs` 取 `interface_type` 并覆盖实例属性（调用时优先） |
> | 78 **GrabCut 前景模型被污染 → 掩膜铺满 ROI** | ✅ 已修复 | 原实现把"框内缩 25% 的一整块"标成 **确定前景（`GC_FGD`）**。`GC_FGD` 的像素**永远不会被重新分类**，只要这块区域混进背景像素（检测框偏上时框内上部是水面），背景色就进了前景模型 → 整幅 ROI 的背景都被判成前景。实测合成图上掩膜覆盖 **99% 的 ROI**（每行宽度都是 ROI 全宽），上下边缘跑到 y=86/234，而真实船体只有 y=120~200。改为：框内 `GC_PR_FGD`、框外 `GC_PR_BGD`，只把**与背景环中位色差异显著**的像素标成 `GC_FGD`；HED 强边缘只标 `GC_PR_FGD`（标成确定前景同样会污染前景模型） |
> | 79 **GrabCut 的退化结果没人拦** | ✅ 已修复 | 掩膜铺满 ROI 也照样当成有效结果用，测高直接跑偏。新增覆盖率检查：掩膜覆盖 >90% 的 ROI 判定为退化 → 放弃本次分割；并对 GrabCut 掩膜也施加**掩膜-框合理性校验**（重叠 + 垂直跨度比 0.35~2.5） |
> | 80 **分割彻底失败时会凭空造一组边缘** | ✅ 已修复 | 分割失败时返回空掩膜，上层拿不到边缘。改为**回退检测框边缘**（`method='bbox_fallback'`，`top/bottom_confidence = 0` → 检测器的置信度门槛会拒绝它，测高继续用检测框，与"没分割"完全等价）。**分割只是对检测框的精化，不能凭空虚构一条上下边缘** |
> | 81 **桅杆被当成船顶** | ✅ 已修复 | 行宽可信阈值是 `max(3, 1%×最大宽)`，6 px 宽的桅杆轻松过关 → `y_top` 落在桅杆上（实测 100 而非 150），像素高度凭空多算 50 px。阈值改为 `clamp(1%×最大宽, 8, 12)` px：8 px 下限排掉 1~2 px 的噪点行与细桅杆，12 px 上限保证大船上"顶行仅 12 px 宽"的真实结构不被误杀 |
> | 82 **自检套件里两条过期断言** | ✅ 已修复 | `tools/verify_measurement.py` 断言 `method_hint == 'grabcut_edge'`（编码的是"仓库没有分割权重"这个**旧前提**；现在 `models/yolo11n-seg.pt` 已在位，NN 路径是主路径）。改为校验**"路径与权重可用性自洽"**（有权重走神经网络、无权重走 GrabCut 兜底），并新增两条回归用例锁住本轮行为：「分割失败时回退检测框边缘」「掩膜与检测框不是同一艘船时丢弃该实例」 |
> | 83 **主测量按钮在 AIS 路径上被误判为"缺距离"** | ✅ 已修复 | 「执行综合测量与高度计算」只在 `_ais_tracking_active` 为真时才采用 AIS 距离，而**填 MMSI 触发的自动同步并不置这个标志** —— 界面上明明显示着"✅ 距离: 1001.7 m"，点测量按钮却被判成"缺乏有效距离 (AIS 未同步且图中无激光数值)"直接拒绝测量，主测量按钮在这条最常用的路径上是坏的 | 判据改为「有没有算出距离」：`_on_main_measure_clicked()` 只要 `distance_m > 0` 就用它；同时 `_auto_update_ais_distance()` 成功时置 `_ais_tracking_active = True`。回归用例见 `tools/verify_alert.py` 第 8 节（4 项） |
> | 84 **航迹尾迹画不出来** | ✅ 已修复 | 三处原因叠加：① 跟踪器要 3 次命中才置 CONFIRMED，而画尾迹只需要"两次一致关联"就能说明是同一条船 → 新增 `trail_min_hits`（默认 2）；② 历史里混进了卡尔曼**预测**点，画出来会让人误以为船真去过那里 → 只取 `is_predicted=False` 的真实观测；③ 切视频/图片序列时没重置跟踪，上一段的航迹被下一段继承 → 界面按 `_media_mode` 变化调用 `reset_tracking()`。回归用例见 `tools/verify_functions.py` 第 11 节 |
> | 85 **姿态改正没有参考帧的判据混乱** | ✅ 已修复 | 原实现没有区分"还没等到远景帧"和"根本没有参考图"，两者都表现为一律不改正、用户看不出原因。现在 `reference_status()` 给出 `ready / ready_near / no_reference / waiting_far / no_candidate` 五态，`no_reference` 的文案固定为「无参考图片，不进行姿态改正」；界面据此**自动收成单幅画面**并把姿态改正显示为 `⊘ 未进行（无参考图片）` |
> | 86 **视频模式没有把缓存的远景帧显示出来** | ✅ 已修复 | 视频里参考帧是系统自动缓存的，界面上看不到 → 姿态改正量无从核对。新增 `_show_auto_reference_if_any()`：自动参考帧直接送进参考图面板（与手动参考图分开存放，语义不混） |
> | 87 **姿态改正的参考帧从未真正参与运算** | ✅ 已修复 | 检测器没有把 `reference_frame` 塞进 `ship_params`，"用参考帧走本质矩阵"的分支**在运行时从来没执行过**。改为在 `_process_detection` 里传入，并新增 `get_attitude_match_points()` 把匹配点画在两张图上 |
> | 88 **OCR 读到 0 会被当成有效距离** | ✅ 已修复 | `_resolve_distance()` 用 `if value:` 判断，OCR 的 `0.0` 被当成"有值"，把后面的固定值/硬件兜底全部短路掉。改为 `_positive()`：0 / None / NaN / 负数一律视为"没有距离" |
> | 89 **自检套件里的本地 SMTP 服务器没有证书，6 条邮件用例永远失败** | ✅ 已修复 | `tools/mock_smtp.py` 用 `ssl.create_default_context()` 造**服务端**上下文却没加载任何证书 → `wrap_socket(server_side=True)` 抛异常 → 服务端静默吞掉、客户端只看到"连接被重置"。新增 [tools/_selfsigned_cert.py](tools/_selfsigned_cert.py)：**纯 Python** 生成 ECDSA P-256 自签证书（不依赖 `cryptography`，也不依赖 `openssl` 命令行），并把服务器改成用裸 socket 行协议（避免 `makefile` 缓冲在 STARTTLS 换层时丢数据）。`tools/verify_alert.py` 现 106 项全通过，明文 / STARTTLS(587) / 隐式 SSL(465) / 授权码错误 / 自签证书被拒 / 服务器不可达 六条链路均被真实跑通。**⚠️ 第十八轮（2026-11-30）：邮箱预警通知功能已整条移除，本条随之作废**，`tools/mock_smtp.py` / `tools/_selfsigned_cert.py` 一并删除 |
> | 90 **视频线程启动后进程直接崩掉（无任何 Python 异常）** | ✅ 已修复 | 退出码 `0xC0000409`、stderr 全空、`faulthandler` 抓不到。**根因是精度统计面板的实时高度曲线重绘**：旧版 `UI/panels_stats.py::_plot()` 调用 `fig.tight_layout()`，它在渲染时逐个文本算紧包围盒，这一步与工作线程（OpenCV / PyTorch / ONNX Runtime）并发时 matplotlib 原生层直接 `abort()`。改用固定边距 `fig.subplots_adjust(...)` 修掉（`fig.tight_layout()` 不再出现）。**早先"OpenCV 与 PyTorch 各带一份 Intel OpenMP 运行时导致并行区初始化冲突"的归因已被证伪**：进程内只有一份 `libiomp5md.dll`，且 `cv2.getNumThreads()` 本来就是 1，OpenCV 并行区从未被创建。[Core/utils/cv_runtime.py](Core/utils/cv_runtime.py) 予以保留（限制线程数无害、行为可预测），但**它不是本次崩溃的修复手段**，模块说明已订正。另顺带修掉视频线程 `finally` 里 `cap.release()` 未判空（会让异常逃出 `QThread.run()` → 同样 abort）。详见 §3.18 |

### 4.0 误差改正：只保留两项（2026-11-25 定稿，2026-11-27 移除冗余代码）

工程上只承认**两项**误差改正，其余项一律不进高度：

| 项 | 含义 | 实现 | 状态 |
|---|---|---|---|
| **e1 边缘改正** | 检测框的上下边缘不准，用**图像分割 + 水线检测**精化出真实上下边缘 | [Core/segmentation/](Core/segmentation/)（HED 先验 + 分割掩膜 + 行宽剖面/水平长边双重证据）给出上边缘与掩膜底边；[Core/waterline/optical_flow.py](Core/waterline/optical_flow.py)（Canny + 行投影 + 直线拟合 + 按航迹号 EMA）给出水线下边缘 | ✅ 启用 |
| **e2 姿态改正** | 观测平台姿态变化使船的竖轴偏离像面竖直方向 | [Core/correction/attitude.py](Core/correction/attitude.py)：ORB → 本质矩阵 → `recoverPose` 求 R → `H_true = H_meas / cosθ` | ✅ 启用 |
| ~~e3 相机倾角（透视）~~ | — | 依赖写死的经验常数（−0.3°/−0.2°/−0.1°），与实际标定无关 | ⛔ **代码已整体移除** |
| ~~e3 镜头畸变~~ | — | 依赖写死的经验常数（k1=−0.02、p1=−0.005），无标定依据 | ⛔ **代码已整体移除** |

**终式**（[Core/measurement/geometry.py](Core/measurement/geometry.py) `PinholeHeightModel.final_height`）：

```
H = (h + e1 + e2) · d / f
```

2026-11-27 起，相机倾角与镜头畸变**不再以"默认关闭"的形式留在仓库里**：

- 删除了 `Core/correction/lens_distortion.py`、`Core/correction/camera_tilt.py`；
- `HeightErrorCorrector` 删掉 `enable_camera_tilt` / `enable_lens_distortion`
  两个开关与对应阶段，**终式去掉 e3**；
- 相机参数解析里那整套"畸变分析"（直线链拟合 + k1 估计）从未参与测高，
  属于死代码，一并删除；
- 界面"误差改正"面板**不再展示**畸变/透视的改正值，只显示
  **边缘 / 姿态 / 总改正** 三列；
- 数据库 `metric_samples.e3_tilt` 列已废弃，启动时自动迁移删除
  （见 [Core/database/manager.py](Core/database/manager.py) `upgrade_database()`）。

开关位置：[Core/correction/height_corrector.py](Core/correction/height_corrector.py) 的
`enable_edge` / `enable_ship_attitude`（随机误差为恒定分量，无开关）；
界面"误差改正"面板通过 `get_error_correction_details()` 显示真实开关状态。

**改正前 / 改正后的定义（2026-11-27 修正）**

此前数据库里"改正前"与"改正后"两列**恒等**——这不是显示问题，而是定义问题：

- 旧实现以**精化后**（分割+光流融合）的像素高度作为 `raw_height`；
- 而改正器在 `edge_correction_applied=True` 时**有意不再重复累加 e1**
  （因为 e1 已经体现在那副精化边缘里）；
- 于是 `corrected = refined`、`raw = refined`，两列数学上必然相等。

现改为以**检测框直接测高**作为基线：

| 量 | 含义 |
|---|---|
| 改正前 `height_before_edge_m` | **检测框**上下边缘直接测得的高度（未经边缘精化） |
| e1 边缘改正 | `精化后高度 − 检测框高度`（米级，直接给出，不重复累加） |
| 改正后 `height_after_edge_m` | 边缘精化后的高度 |
| 最终上界面/入库的 `height` | `改正后 + e2 姿态改正` |

所以现在 `改正前 ≠ 改正后`（除非 e1、e2 都恰为 0），
`error_analysis` 中额外给出 `e1_edge_equivalent_m` 与 `formula_note` 说明用的是哪条基线。
旧调用方（只传 `raw_height`、不带 `height_before/after_edge_m`）仍走
"e1 = e1_px·d/f 累加"的老语义，行为不变（回归用例 `tools/verify_functions.py` 4.10）。

**姿态改正的远景门限（2026-11-27）**

姿态改正要靠"远处那艘船几乎是正的"作为参考系，参考帧太近则参考本身带着同样的
倾斜误差，改正就没有意义。因此：

- `ShipAttitudeCorrector.max_distance_threshold`（默认 **3000 m**，界面「误差改正 →
  改正参数 → 姿态改正远景门限」可调，范围 200–50000 m）；
- 只在**距离 ≥ 门限**的帧里选参考帧，并在所有候选中取**最远**的一帧；
- 尚未出现远景帧时，姿态改正**挂起**（不写入 e2），并在三处提示：
  1. 检测结果区顶部横幅：`⏳ 等待远距离参考图像：当前最远 1200 m，需 ≥ 3000 m 后开始姿态改正`；
  2. 「误差改正」面板内的状态行；
  3. 「改正参数」卡片底部的状态行。
- 远景帧出现后自动恢复改正，横幅变为 `✓ 姿态改正进行中（远景参考帧 4210 m）`。

状态机见 `ShipAttitudeCorrector.reference_status()`：
`no_candidate` → `waiting_far` → `ready_near`（未达门限但允许）→ `ready`。

**「误差改正」页的改正参数卡片**

页面顶部新增「改正参数」卡片，集中控制：

| 控件 | 作用 | 落点 |
|---|---|---|
| 启用误差改正 | 总开关 | `detector.enable_error_correction()` |
| 边缘改正 (e1) | 开关边缘精化改正 | `corrector.enable_edge` |
| 姿态改正 (e2) | 开关姿态改正 | `corrector.enable_ship_attitude` |
| 姿态改正远景门限 | 参考帧距离门限 (m) | `corrector.attitude_corrector.max_distance_threshold` |

**符号约定（全局统一，勿混用）**

- `e1_px` = 精化后像素高度 − 检测框像素高度 = **要加到**像素高度上的修正量；
  高度改正量 `e1 = e1_px · d/f`。
- 分割模块内部用的是相反方向的量 `Δh_edge = Δh_up + Δh_down = 检测框高 − 精化后高`；
  两者互为相反数，改正器内部已做转换（`seg_delta_h_edge_px` 字段保留原值可查）。
- 测高用的上下边缘必须**同源**：上边缘取分割（有置信度门槛），下边缘取光流水线
  （无光流时退回分割底边），并记录 `edge_sources` 以便追溯。
- 当测高已经用了精化边缘（`edge_correction_applied=True`）时，e1 **不再重复累加**到
  精化高度上，而是直接取"精化后高度 − 检测框高度"的米级差值作为 e1 上报
  （见上文「改正前 / 改正后的定义」）。

### 4.1 会直接导致错误结果的（P0）

| # | 问题 | 位置 | 现象 | 修法 |
|---|---|---|---|---|
| 1 | **无距离时高度退化为 0.1 m** | [detector.py:39-44, 346-392(Core/detector.py#L346-L392) | `LASER_DISTANCE_SOURCE='manual'` 不在 `get_laser_distance` 任何分支中，兜底返回 `0.0`；`h_water=h_top=0`，误差改正的 `max(0.1, …)` 把结果钳到 **0.1 m**，UI 上看起来像"测出来了" | 距离为 0 时短路：`valid=False`，高度返回 `None` 并在界面明确"缺距离"；去掉 `max(0.1, …)` 对 0 的兜底 |
| 2 | **姿态改正的旋转矩阵未真正生效** | [error_correction.py:246-325(Core/error_correction.py#L246-L325) | `compute_attitude_from_matches` 里 `R = inv(eye)` 后直接 `pass`；真正用的只是前 4 对匹配点的宽/高比，`roll=acos(宽比)`、`pitch=acos(高比)`——这**不是**船舶姿态角，且取前 4 个匹配点（非 RANSAC 内点）极度不稳定 | 用 `cv2.findHomography`（海面/甲板近似平面）或 `findEssentialMat + recoverPose` 分解出真实 R；或用 `solvePnP` 配合已知船体尺度 | → ✅ 已修复（见上表 #60；旋转矩阵与云台外参另见 #65）
| 3 | **相机倾角量纲不自洽** | [error_correction.py:686-696, 704-739(Core/error_correction.py#L686-L696) | `sin_theta = pixel_height / (distance/f_y)`，200 px 船 @1 km 得 ≈150，`asin` 前被钳到 1 → 恒为 90°；同时真正参与改正的是 `tilt_x_error_model.magnitude = -0.3°` 这个**硬编码常数** | 倾角应由 `params['tilt_deg']` 与外参 R 提供；改正量按 `h·(1/cos Δtilt − 1)` 推导，删除硬编码模型 | → ✅ 已修复（见上表 #60；量纲改为 `atan(h_px/f)`）
| 4 | **P_world 与 P_pixel 维度对不上** | [error_correction.py:528-548(Core/error_correction.py#L528-L548) | `camera_coords = K⁻¹·[u,v,1]` 已是 3 维，却与 3×3 R 相乘后当"高度变化因子"，`perspective_factor = z/z'` 与高度无因果关系 | 重写为：把 y_water / y_top 分别经 `K⁻¹R⁻¹` 反投影到水面平面，再按射线重算交点高度 | → ✅ 已修复（见上表 #68、#67）
| 5 | **镜头畸变改正未参与几何** | [error_correction.py:1084-1097(Core/error_correction.py#L1084-L1097) | `correct_lens_distortion` 算出的 `corrected_bbox` 被**丢弃**；实际只减去 `raw_height ×(k1×0.5 + p1×0.2)`（k1=−0.02 为假设值） | → ✅ 已处理（2026-11-27：该路径依赖写死常数、无标定依据，**代码整体移除**，见 §4.0；若将来要恢复，必须先做真实标定并把系数从标定文件读入） |
| 6 | **手动改参数后不重算** | [main_window.py:2111-2130(UI/main_window.py#L2111-L2130) | 依赖 `self.ships_info`，该属性**从未被赋值**（实际存的是 `self._last_ships_info`）→ 整段死代码，用户改完参数界面无变化 | 统一为 `self._last_ships_info`；并把它同时喂给 `update_ships_info` / 误差面板 / 记录 |
| 7 | **数据库"复用定位"必崩** | [main_window.py:3895-3899(UI/main_window.py#L3895-L3899) | 引用 `manual_laser_edit / manual_focal_edit / manual_fov_edit / manual_pan_edit / manual_tilt_edit`，这些控件在重构后已改名为 `manual_input_widgets[]` → `AttributeError` | 改为 `self.manual_input_widgets['laser_distance'].setText(...)` 等 | → ✅ 已修复（见上表 #7）
| 8 | **`_draw_results` 潜伏 NameError** | [detector.py:1288(Core/detector.py#L1288) | `ship_color_idx = ship.track_id if ship.track_id >= 0 else idx`，循环变量是 `i`，`idx` 未定义；当前 `track_id` 恒 ≥ 0 所以尚未触发，一旦关闭光流/改代码即崩 | 改为 `i`；同时清理 1383-1384 的**重复 `@staticmethod`** | → ✅ 已修复（见上表 #8）
| 9 | **数据库升级逻辑有洞** | [database_manager.py:90-136(Core/database_manager.py#L90-L136) | `columns` 在加 `source_type` **之前**读取，后面判 `'mmsi' not in columns` 用的是旧列表；若 `mmsi` 已存在也会再 `ALTER`（重复加列失败 → `rollback` 可能回滚刚加好的列） | 每次 `ALTER` 后重新 `PRAGMA table_info`；或改用版本号/迁移脚本 |
| 10 | **导出 CSV 的"距离"列恒空** | [main_window.py:3845(UI/main_window.py#L3845) | 取 `row.get('distance')`，表里字段名是 `laser_distance` | 改为 `laser_distance` | → ✅ 已修复（见上表 #10）
| 11 | **构造参数被接口忽略** | [hardware_interface.py:82-138(Core/hardware_interface.py#L82-L138) | `__init__(interface_type)` 决定分支，但 UI 传的是 `connect(interface_type="serial", …)` 关键字 → 构造函数仍为 `simulated`，**选串口实际连的是模拟** | 用 `kwargs.pop('interface_type')` 覆盖实例属性；`import serial` 缺失且未列入 requirements | → ✅ 已修复（见上表 #77）
| 12 | **`set_distance_source` 在 Py3.11+ 抛 TypeError** | [database_manager.py:308-317(Core/database_manager.py#L308-L317) | `if source in DistanceSource` 对 Enum 类做成员判断需 `DistanceSource.__members__.values()` 或在 Py3.12 才支持 | 改 `if source in DistanceSource.__members__.values()` | → ✅ 已修复（改为 `DistanceSource.__members__.values()`）
| 13 | **硬编码绝对路径** | [Core/main/main.py(Core/main/main.py)、[main_window.py(UI/main_window.py)、[integrated_distance_calculator.py(Core/integrated_distance_calculator.py)、[configs/ship_detection.yaml(configs/ship_detection.yaml) | `D:\YOLO_XQQ\...`、`d:\计算机设计大赛\...`、`D:\Ship_Project\1555_1640_shifted.csv`、相机锚点经纬度写死在源码 | ✅ 模型路径改为「项目根 best.pt → runs/detect/* 最新 best.pt → yolo11n.pt」；✅ AIS CSV **取消默认路径**，改为界面导入（命令行工具必须显式传路径）；✅ 数据集配置改为 `datasets/mydata.yaml`（相对路径）；⏳ 相机锚点经纬度、误差改正常量仍待迁入 `settings.json` |

### 4.2 结构性简化（P1，精度天花板所在）

| # | 现状 | 说明 | 目标 |
|---|---|---|---|
| 14 | 光流**名不副实** | 类名 `ShipEdgeExtractor(use_optical_flow=…)`、UI 里"Lucas-Kanade / Farneback"两个勾选框，`set_method()` 是 `pass`；实际水线来自 **Canny + 行投影**，`calcOpticalFlowFarneback` 只在 `main()` 演示里用到 | 要么真做 LK/Farneback 帧差求相位，要么把 UI 文案改为"边缘投影法"，别误导评审与用户 | → ✅ 已修复（`set_method()` 已实现；Farneback/LK 双通道做**帧间竖直位移补偿**，见上表 #75 前置改造）
| 15 | 超分实为插值 | ESRGAN/SRGAN/EDSR/Real-ESRGAN 全部回退 Bicubic；`DeepLearningSREnhancer` 引用 `torch` 但**未 import**（[super_resolution.py:245(Core/super_resolution.py#L245)），构造即 `NameError` | 接 `Real-ESRGAN`（ncnn/onnx 版）或直接用 `ultralytics` 的 ONNX 推理；小目标场景用 **SAHI 切片推理**性价比更高 |
| 16 | 距离来源单一 | `DistanceSource` 定义了 MANUAL/OCR/AIS，但 `_get_ocr_distance` / `_get_ais_distance` 均 `return 0.0`（"预留"）；真正生效的只有 UI 里 AIS 与 OCR 两条 | 统一到一个 `DistanceProvider` 抽象，硬件/OCR/AIS/手动四种实现，带优先级与来源标注 |
| 17 | 硬件接口半成品 | 串口协议 `$DIST,1234.5*M`、网络裸 `float(data)`、Pelco-D 只读到字节不解析；无心跳、无超时重连、无单位校验 | 抽象协议层（协议 YAML 描述），加 QoS/重连/超时；参考 `pyserial` + `pymodbus` 的工程实践 |
| 18 | 随机误差滤波等于没开 | `RandomErrorCorrector(window_size=1)` → 移动平均恒等变换 | 按 `track_id` 建独立滑动窗口（15–30 帧）+ 鲁棒 **Huber/RTS 平滑**，而不是全局 buffer | → ✅ 已修复（见上表 #74、#18）
| 19 | 不确定度不是真正合成 | `calculate_total_uncertainty` 用 `estimate_*_error(10.0)`（固定 10 m 假设）平方和开根，与当前测量无关 | 按 GUM：`σ_h² = (∂h/∂D)²σ_D² + (∂h/∂θ)²σ_θ² + …`，逐项传播 |
| 20 | 单图无标定 | 依赖 OSD 自报焦距/FOV，无法验证；`CameraCalibrationChecker` 的光心检测用 Canny 质心，物理意义弱 | 增加棋盘格 / 自标定模块（`cv2.calibrateCamera`），保存每台设备的标定档案 |
| 21 | AIS 相机锚点写死 | `CAMERA_LAT/LON` 为常量，且程序里没有站点/设备概念 | 引入"观测站"实体：位置、相机内参、安装高、朝向，一并入库 |
| 22 | 无坐标系统一 | AIS 为 WGS84，国内海图/监管多用 CGCS2000（近似）、部分设备输出 BD-09；代码注释里提到"坐标系漂移需要偏转算法"但**未实现** | 加 `pyproj` 做 WGS84↔CGCS2000↔GCJ02/BD09，明确记录每条记录的坐标系 |
| 23 | 数据库无索引/无迁移 | 只有 `id` 主键；`timestamp` 查询全表扫；无 `WAL`，无连接池；无 Alembic 式迁移 | 加 `timestamp / mmsi / source_type` 复合索引、`PRAGMA journal_mode=WAL`、迁移版本表 |
| 24 | 无日志框架 | 全项目 `print`，仅 `detector._debug_log` 写一个 txt；无级别、无轮转、无请求 ID | `logging` + `RotatingFileHandler`，UI 侧挂一个 handler 展示最近的告警 |
| 25 | 无测试 | 只有若干 `if __name__ == "__main__"` 自测块 | `pytest` 分层：几何单测（含合成场景的**真值回代**）、解析器参数化测试（OSD 文本样本库）、UI smoke test（`pytest-qt`） | → ✅ 已修复（见上表 #25：`tools/` 下三个自检套件 + `tests/` 分层用例）
| 26 | UI 与算法强耦合 | `main_window.py` 5545 行，同时负责布局、线程、AIS、DB、导出、样式；`detector` 被 UI 直接改属性来"开关特性" | 抽 `AppController` / `MeasurementService`，UI 只发命令收事件（MVVM/信号总线） |
| 27 | 全局可变状态 | `detector.params` 由 UI 与检测线程共享；`detector.use_*` 由后台线程临时改写再恢复 | 改为**不可变请求对象**（`MeasureRequest`）一路传参，去掉"临时改全局再复原" |
| 28 | 打包体积 | 直拷 torch 全家桶（数 GB）；无 ONNX 推理路径 | 训练期 PyTorch、推理期 **ONNX Runtime**（或 TensorRT），体积可降一个量级 |

### 4.3 功能缺失（P2，明确"没有"）

- **时序/多帧融合测高**：视频里同一 `track_id` 的高度没有做轨迹级融合（只有水线做了 EMA）。应有 Kalman / RTS 平滑 + 收敛判定（"已稳定"徽标）。
- **批量处理与报表**：无"选一个文件夹批量出 CSV/PDF 报告"。
- **标注/复核工作流**：无人工修正检测框、无"认可/存疑"标记、无审计留痕（谁在何时改了哪个参数）。
- **多相机/立体**：单目方案，无双目基线、无多站点交会。
- **船型/吃水先验**：未利用 AIS 静态数据（船长、船宽、船型）做合理性约束——这是**提升鲁棒性最便宜的一招**（见 §5.4）。
- **权限与配置管理**：无用户/角色，无配置 UI（参数全靠输入框）。
- **国际化的 OSD 模板**：ROI 与正则针对国产云台 OSD；换厂商需改代码而非改配置。

---

## 五、对标优质开源项目：该借什么

### 5.1 Ultralytics YOLO（本项目已用其推理，但只用了 10%）

| 它的长处 | 本项目可借鉴 |
|---|---|
| `model.track(persist=True, tracker='bytetrack.yaml')` 一行拿到稳定 ID | 直接替换自研 IOU 跟踪，`requirements/requirements.txt` 已含 `lap`，等于**成本为零**的升级 |
| `export(format='onnx'/'engine')` + `half/int8` | 推理侧走 ONNX/TensorRT，摆脱 torch 打包；小目标再叠 `imgsz` 与切片 |
| `cfg/default.yaml` 集中超参 + CLI `overrides` | 把 `laser/min_distance/max_distance`、误差改正开关、ROI 比例统一进 YAML |
| `increment_path()` 实验目录管理 | 批量测量任务按时间戳建目录，结果/图/参数同目录归档 |
| 内置 `Results.plot()` 与 `verbosity` 分级 | 替换手写 `_draw_results` 的若干易错坐标换算 |

> **关键提醒**：`model.track` 的 ID 与 `_assign_local_ids` 的 ID 语义不同（后者在丢检时会新建 ID），迁移时要保证 EMA 历史键一致。

### 5.2 PaddleOCR / RapidOCR

> **2026-11-28 更新**：已按"难实现就删代码"的要求**删掉 PaddleOCR / Tesseract 两条备用分支**
> （交付环境里既没装 paddleocr，也没装 tesseract + chi_sim 语言包，永远走不到）。
> OCR 现在**只有 RapidOCR(ONNX) 一条路径**，相关死代码与 `assets/ocr_models/PaddleOCR.yaml`
> 一并移除，`OCRBackend` 枚举收口为 `auto / rapid / none`。

| 它的长处 | 本项目可借鉴 |
|---|---|
| PaddleOCR 3.x 的 `predict()` 返回结构化 `rec_texts/rec_scores/dt_polys` | 兼容代码已随分支一起删除；本项目只保留 RapidOCR 一条路径 |
| RapidOCR 的模型自动下载 + 配置化 | 本项目强制本地 ONNX（离线友好，正确）；但 `get_ocr_model_dirs` 仍指向不存在的 `PP-OCRv5_server_*` 目录，属遗留死代码 |
| OSD 类文本的识别，业界常用"ROI 模板 + 字段字典" | 建议把 3 个 ROI 与字段正则**外置为 `configs/osd_profiles/*.yaml`**，按厂商模板切换 |

### 5.3 ByteTrack / BoT-SORT（Tracking-by-Detection 的工业标准）

- 本项目自研的"贪心 IOU + 最近一帧"在**丢检 1 帧**时就会换 ID，导致水线 EMA 历史断链、颜色跳变、测高抖动。
- ByteTrack 的核心思想（**低分框也参与二次关联**）恰好解决"远距离小船分数低、偶发漏检"这一本项目最典型的场景。

### 5.4 MMDetection / MMYOLO（评测与实验规范）

- 提供标准 mAP/PR 曲线、`tools/analysis_tools`、config 继承体系。
- 本项目 `scripts/validate.py` 与训练脚本只打印几个数；建议对齐"固定随机种子 + 固定 val 集 + 输出混淆矩阵/P-R 曲线"的评测模板，把**检测召回**和**测高误差**分开报告。

### 5.5 OpenCV contrib / 标定生态

- `cv2.calibrateCamera`、`cv2.solvePnP`、`cv2.stereoRectify` 是"从像素到米"的正统工具链。本项目大量自研公式（姿态、倾角、畸变）**绕开了**这些成熟实现，反而引入了 §4.1 的 2/3/4/5 号问题。
- 参考项目：`opencv/opencv_contrib` 的 `sfm` 模块、`colmap`（稀疏重建求相机位姿）。

### 5.6 值得单独借鉴的"业务型"思路

| 思路 | 出处/依据 | 在本项目的落地 |
|---|---|---|
| **用 AIS 船长做尺度自检** | 单目测距的标准 trick：已知物体真实尺寸 → 反解距离 | 框宽像素 ↔ 船长（AIS 静态数据）→ 独立距离估计，与激光/AIS 距离**互校**，偏差 > 20% 时告警 |
| **地平线/水天线检测做 tilt 校正** | 海事视觉常见做法：远处海天线即地平线 | 用长直线检测（Hough / LSD）求真实 horizon，替代硬编码 tilt |
| **收敛判定而非单帧值** | 测量类系统通用 | 同一 `track_id` 连续 N 帧高度标准差 < 0.1 m 才标"已稳定" |
| **双通道渲染** | 本项目已实现，属亮点 | 保持并文档化：AI 通道求稳、显示通道求观感 |

---

## 六、Roadmap（按投入产出排序）

### P0 —— 正确性修复（1–2 周）
1. 距离缺失时的短路与显式提示，删掉 `max(0.1, …)` 对 0 的兜底
2. 修复 §4.1 的 6/7/8/9/10/11/12 号确定性缺陷（都是局部改动，见表格"修法"）
3. 姿态 / 倾角 / 畸变三项改正**要么按 §5.5 重写，要么默认关闭并在界面标注"实验性"**——当前状态下它们会给评审留下"算错了还在改"的印象
4. 所有硬编码路径迁入配置

### P1 —— 精度与工程化（1–2 月）
5. 换 ByteTrack（`model.track`），水线 EMA 与高度平滑都锚定稳定 ID
6. 时序融合：每 ID 一条高度序列 + 鲁棒平滑 + 收敛判定 + 不确定度按 GUM 传播
7. AIS 船长尺度自检（§5.6）与坐标系转换（`pyproj`）
8. ONNX 推理路径 + 打包瘦身
9. 日志框架、配置体系、pytest 分层（几何合成场景真值回测是重中之重）
10. UI 拆分：`ShipHeightMainWindow` 按 Tab 拆为独立组件类

### P2 —— 产品化（3–6 月）
11. 批量任务与 PDF/Excel 报表（`reportlab` / `openpyxl`）
12. 观测站档案（位置、内参、安装高、朝向）+ 设备标定向导
13. 人工复核与审计留痕；权限模型
14. 可选：REST 服务化（FastAPI）供监管平台接入；实时 RTSP 流输入

---

## 七、部署与数据位置

程序安装后，数据默认存储在用户 AppData 目录下（**这些路径都可以在
「设置 → 数据与存储」里改**，不是写死的）：

| 数据类型 | 默认路径 | 可改 |
|---------|------|------|
| 数据库 | `%APPDATA%\ShipHeight\data\ship_measurements.db` | ✅ 数据库文件（填目录则用该目录下的 `ship_measurements.db`） |
| CSV记录 | `%APPDATA%\ShipHeight\logs\measurements_YYYYMMDD.csv` | ✅ 日志目录 |
| 导出目录 | `%APPDATA%\ShipHeight\exports\` | ✅ 导出目录（CSV / 报告） |
| 调试日志 | `%APPDATA%\ShipHeight\logs\` | ✅ 同上 |

改完点「应用存储路径」立即生效，并写进 `preferences.json`，
下次启动自动沿用（「恢复默认路径」可退回默认位置）。
路径解析统一在 [Core/utils/app_paths.py](Core/utils/app_paths.py)，
所有取路径的地方都跟着变，没有第二份硬编码。

**使用注意**

- 图片检测需要先手动点击「🚀 执行综合测量与高度计算」按钮后才会输出高度结论（缺距离时该按钮会明确拒绝执行）。
- 数据库中"图片检测复用定位"功能已修复（改为按 `manual_input_widgets[...]` 的键名回填，见 §4.1 第 7 条），可正常加载历史记录并回显参数。
- AIS 距离依赖 OSD 拍摄时间与 CSV 时间戳对齐；若两路时间存在系统性偏移，可参考 `tools/shift_ais_time.py` 的整段平移做法（该脚本为一次性工具，路径需自行修改）。

**环境**：见 §八之二「环境准备」（推理 / 训练两套依赖、数据集准备、打包命令）

**依赖情况**：`torch`（深度学习超分）与 `pyserial`（串口硬件）均为**可选依赖**，统一列在
[requirements/requirements-optional.txt](requirements/requirements-optional.txt)。缺失时对应功能**自动降级**
（超分回落到 OpenCV 插值并**如实上报实际算法**，不谎报 esrgan；硬件接口的 serial 分支不可用），
不影响主程序启动与测高。

---

## 八、目录速览

```
Ship_Project/
├─ Core/
│  ├─ main/main.py                # 入口：进度窗 → DB 升级 → 模型/OCR 预热 → 主窗
│  ├─ measurement/                # 【核心】交底书步骤 A~F 主流程
│  │  ├─ detector.py              #   YOLO11 检测 + 逐船测高 + 跟踪/分割/姿态接入
│  │  ├─ geometry.py              #   针孔模型 H=h·d/f 与 WCS/CCS/ICS/PCS 变换
│  │  ├─ drawing.py               #   检测框/水线/上下边缘/航迹号绘制
│  │  └─ types.py                 #   ShipDetectionResult 数据结构
│  ├─ segmentation/               # 步骤 F1：HED + YOLO11-seg/SFT + 轮廓精化（掩膜-框合理性校验）
│  ├─ tracking/                   # 多目标跟踪：卡尔曼 + 匈牙利匹配 + 航迹管理
│  ├─ correction/                 # 步骤 F：e1 边缘 / e2 姿态 / e3 倾角畸变 / 终式
│  ├─ camera/params_parser.py     # 内参构建与校验、外参旋转矩阵、投影/反投影
│  ├─ ocr/                         # OSD OCR 子包（离线）：types/paths/backend/parser/recognizer
│  ├─ waterline/optical_flow.py   # 水线 ROI 提取 + Farneback/LK 帧间竖直位移补偿 + EMA 平滑
│  ├─ enhancement/image_enhancement.py  # 去雾/CLAHE/去噪/锐化
│  ├─ superresolution/super_resolution.py  # 插值超分 + 深度学习超分（ONNX/RRDBNet，缺权重时如实降级）
│  ├─ distance/integrated_distance_calculator.py  # AIS 轨迹索引与时间插值
│  ├─ hardware/hardware_interface.py  # 激光/云台/相机接口（串口/网络/模拟）
│  ├─ database/                   # SQLite 持久化（measurements / tracks / 观测）
│  └─ utils/                      # 通用工具
│     ├─ app_paths.py             #   资源 / 用户目录 / models 目录解析（检测与分割权重列表分离）
│     ├─ image_io.py              #   中文路径安全读写（imread/imwrite 走 fromfile+imdecode）
│     └─ timeparse.py             #   时间戳解析唯一实现（格式表一处维护）
├─ UI/
│  ├─ main_window.py              # 主窗口骨架（仅 __init__ 与通用工具）
│  ├─ mixins/                     # 七组功能 mixin（界面/AIS/硬件/数据库/开关/媒体/结果）
│  ├─ threads/                    # 视频处理线程、图片两阶段提取线程
│  ├─ panels.py                   # 增强状态 / 误差改正 / 测量记录面板
│  ├─ dialogs.py                  # AIS 距离对话框、拖拽标签
│  ├─ style.py                    # macOS 设计系统：设计令牌 + 统一 QSS
│  └─ progress_window.py          # 启动进度窗
├─ training/                      # 【训练】train / validate / check_dataset
├─ tests/                         # 【测试】pytest 用例
├─ tools/                         # 【工具】整理脚本、AIS 时间平移、OCR 模型准备、测高自检
├─ packaging/                     # 【打包】ShipHeight.spec / .iss / rthook_torch.py
├─ configs/ship_detection.yaml    # 检测/测高超参参考表（不被代码自动加载）
├─ data_cfg/                      # 【数据集配置】只放 yaml
│  ├─ our_ships_data.yaml         #   自采数据集（.bmp，677 张标注）
│  └─ roboflow_ships_data.yaml    #   Roboflow 版（.jpg，约 7000 张）
├─ data/                          # 【数据集本体】约 7.8 G，不入 git
│  ├─ MyShip/                     #   自采数据集 train/valid/test × images/labels
│  └─ ship/                       #   Roboflow 数据集 train/valid/test × images/labels
├─ models/                        # 权重目录（界面顶部下拉框从这里选）
├─ ultralytics-8.3.163/          # ultralytics 官方仓库（库源码保持官方原样，无需 pip 安装）
│  ├─ ultralytics/                #   ← 官方包本体，不要塞自定义文件
│  └─ runs/detect/<实验名>/        #   ← 训练输出（weights / results.csv 曲线）
├─ assets/                        # 图标、启动背景、OCR 资源
│  └─ ocr_models/                 #   onnx/（RapidOCR 权重）
│  ├─ best.pt                      #   自训练检测权重（训练后自动回拷到这里）
│  ├─ yolo11n.pt                   #   官方预训练检测权重（COCO，class 0 = person）
│  └─ yolo11n-seg.pt               #   官方预训练分割权重（COCO，class 8 = boat）
└─ requirements/                  # 依赖清单
   ├─ requirements.txt             #   主程序（推理）依赖
   ├─ requirements-optional.txt    #   可选依赖（pyserial 串口 / torch 深度超分），缺失时自动降级
   ├─ requirements-train.txt       #   训练依赖
   └─ requirements-build.txt       #   打包依赖
```

---

## 八之二、环境准备

### 进入项目

在 **Anaconda Prompt** 里：

```bash
conda activate <你的环境名>                                    # 激活环境
cd /d f:\Ship_Height_Caculate_CODE\Ship_Project\Ship_Project    # 进项目目录（跨盘要加 /d）
code .                                                          # 用 VSCode 打开当前目录
```

这样打开的 VSCode，集成终端（Ctrl+`）里就是激活后的环境，命令行可以直接跑；
另外用 `Ctrl+Shift+P` → `Python: Select Interpreter` 选中同一个环境，
点 ▷ 直接运行 .py 文件时用的也是它。

### 推理环境（跑主程序）

```bash
pip install -r requirements/requirements.txt          # PyQt5 / opencv / torch / onnxruntime / RapidOCR 等
```

- Python 3.10+ / Windows x64；打包追加 `pip install -r requirements/requirements-build.txt`
- 模型：`models/` 目录下的权重（船舶检测，界面顶部下拉框切换）+ `assets/ocr_models/onnx/*.onnx`（OCR，离线）
- 打包：`pyinstaller packaging/ShipHeight.spec` → `dist/ShipHeight`；安装包：`iscc packaging/ShipHeight.iss`

**启动主程序**（在项目根目录执行，两种写法等价）：

```bash
python Core/main/main.py        # 直接跑脚本
python -m Core.main.main        # 以模块方式跑
```

### 训练环境（重训模型）

```bash
pip install -r requirements/requirements-train.txt   # torch / pyyaml / opencv / numpy / pandas 等

# GPU 版 PyTorch 按自己的 CUDA 版本装（示例 cu121）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

- **ultralytics 不需要 pip 安装**：仓库里的 `ultralytics-8.3.163/` 就是完整源码，`training/` 下的脚本会把它加进 `sys.path`
- **数据集 `data/` 不在 git 里**（约 7.8 G），需自行按 [data/数据格式说明.md](data/数据格式说明.md) 摆好：
  `data/MyShip/{train,valid,test}/{images,labels}`、`data/ship/{train,valid,test}/{images,labels}`
- 初始权重：`models/yolo11n.pt`（离线可用），训练配置在 `data_cfg/*.yaml`

> **训练报 `ModuleNotFoundError: No module named 'pandas'`？**
> 说明训练环境的依赖没装全（pandas 只是其中之一）。执行
> `pip install -r requirements/requirements-train.txt` 即可。
> 该报错会出现在**第一轮训练结束保存权重时**（ultralytics 的 `save_model()` 内部要 import pandas
> 去读 `results.csv`），崩掉就白跑了一轮。

> **训练报 `OMP: Error #15: ... libiomp5md.dll already initialized`？**
> 这是 conda + pip 混装导致的 **OpenMP 运行时重复**：conda 版 numpy 走 MKL，pip 版 torch 自带
> 一份 Intel OpenMP，两个 `libiomp5md.dll` 同时加载会让进程直接 `abort()`（Python 捕获不到）。
> （注意：**这是训练环境的问题，与 §3.18 那个"静默崩溃"不是同一件事** ——
> 那个有明确的 `OMP: Error #15` 文本，这里有；§3.18 那个一个字都不打印。）
> 常见于在 conda 环境里执行了 `pip install torch`。
> 根治办法（torch 换回 conda 版，或 numpy/scipy 换回 pip 版）见
> [docs/YOLO11n模型训练操作说明.md](docs/YOLO11n模型训练操作说明.md)「OpenMP 冲突」一节。
> 只想先手动绕过（PowerShell 当前窗口有效）：
> ```powershell
> $env:KMP_DUPLICATE_LIB_OK="TRUE"
> ```

---

## 八之三、重新训练一个模型

三个脚本在 VSCode 里依次直接运行（右上角 ▷），参数写在各脚本顶部的「参数区」：

1. [training/check_dataset.py(training/check_dataset.py) —— 数据集体检
2. [training/train.py(training/train.py) —— 训练
3. [training/validate.py(training/validate.py) —— 评估指标

训练产物落在 `ultralytics-8.3.163/runs/detect/<实验名>/`，训练结束后 `best.pt` 会自动回拷到 `models/` 目录，
`Core/main/main.py` 启动时优先加载它。

详细步骤与产物位置见 [docs/YOLO11n模型训练操作说明.md(docs/YOLO11n模型训练操作说明.md)（含依赖安装、常见问题）。

---

## 九、一句话总结

**已完整落地的是一条"OSD 读参 → YOLO 检测 → 水线拟合 → 三角测高 → 多源距离 → 入库归档"的可用闭环，工程完整度高（异步、打包、离线 OCR、AIS 联动都是真做出来的）；真正的短板集中在"误差改正"这一层——它目前是若干启发式公式的串联，尚未走通摄影测量的正统路径（PnP / 单应分解 / 畸变反投影），并因此带来若干可复现的计算错误。下一步的最优解不是加新功能，而是把这一层按 §5.5 重写、把跟踪换成 ByteTrack、把高度改成时序融合输出。**

---

如后续碰到的所有问题；均可联系 3062587780@qq.com 进行改正！
