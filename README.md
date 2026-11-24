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

代入云台俯仰角 tilt 后即为 [detector.py:1100-1105](Ship_Project/Core/detector.py#L1100-L1105) 的实现：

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
| 入口 | [run_app.py](Ship_Project/run_app.py) | 启动画面 → 数据库升级 → YOLO/OCR 预热（带进度回调）→ 主窗口 |
| 检测 | [Core/detector.py](Ship_Project/Core/detector.py) | YOLO11 推理、双通道预处理、逐船测高、本地 IOU 跟踪、可视化绘制 |
| 参数 | [Core/params_parser.py](Ship_Project/Core/params_parser.py) | 内参 K 构建（FOV / 物理焦距两条互逆路径）、参数合法性校验、投影/反投影 |
| OSD 识别 | [Core/image_param_recognizer.py](Ship_Project/Core/image_param_recognizer.py) | RapidOCR(ONNX) + 固定 ROI + 正则归一化 + 多路兜底解析 |
| 水线 | [Core/optical_flow.py](Ship_Project/Core/optical_flow.py) | 检测框底部 ROI 内 Canny + 行投影 + RANSAC 直线拟合 + 按 track_id 的 EMA 平滑 |
| 误差 | [Core/error_correction.py](Ship_Project/Core/error_correction.py) | 船舶姿态 / 相机倾角 / 镜头畸变 / 随机误差四级串行改正 |
| 增强 | [Core/image_enhancement.py](Ship_Project/Core/image_enhancement.py) | 暗通道去雾、CLAHE、直方图、三种去噪、三种锐化 |
| 超分 | [Core/super_resolution.py](Ship_Project/Core/super_resolution.py) | Bicubic / Lanczos / INTER_AREA（深度学习为占位） |
| 测距 | [Core/integrated_distance_calculator.py](Ship_Project/Core/integrated_distance_calculator.py) | AIS CSV 索引、轨迹去噪、按时间线性插值/外推、Haversine |
| 硬件 | [Core/hardware_interface.py](Ship_Project/Core/hardware_interface.py) | 激光/云台/相机的串口·网络·模拟三态接口与统一管理器 |
| 持久化 | [Core/database_manager.py](Ship_Project/Core/database_manager.py) | measurements 表的建表/升级/插查删 |
| 路径 | [Core/app_paths.py](Ship_Project/Core/app_paths.py) | 冻结/源码双形态的资源与用户数据目录解析 |
| UI | [UI/main_window.py](Ship_Project/UI/main_window.py) | 主窗口、5 个 Tab、视频异步线程、图片两阶段线程、AIS 联动 |
| UI | [UI/progress_window.py](Ship_Project/UI/progress_window.py) | 无边框启动进度窗 |
| 训练 | [training/](Ship_Project/training/README.md)、[datasets/mydata.yaml](Ship_Project/datasets/mydata.yaml) | YOLO11 训练 / 验证 / 导出 / 数据集体检（与主程序完全解耦） |
| 测试 | [tests/](Ship_Project/tests/README.md) | pytest 分层用例（几何单测 + OCR 集成/性能） |
| 工具 | [tools/](Ship_Project/tools/README.md) | 项目整理、AIS 时间平移、OCR 模型准备、技术文档生成 |
| 打包 | [packaging/ShipHeight.spec](Ship_Project/packaging/ShipHeight.spec)、[packaging/rthook_torch.py](Ship_Project/packaging/rthook_torch.py)、[packaging/ShipHeight.iss](Ship_Project/packaging/ShipHeight.iss) | PyInstaller 大包直拷策略 + DLL 预加载 + Inno Setup 安装包 |

---

## 三、已完整实现的功能

以下条目标注为「完整」表示**逻辑闭合、端到端可跑、有明确实现**，不是桩代码。括号内为关键代码位置。

### 3.1 检测与跟踪

| 功能 | 状态 | 说明 |
|---|---|---|
| YOLO11 船舶检测 | ✅ 完整 | 单类别（`class_id=0`），置信度/最小面积/高宽比三重过滤（[detector.py:1045-1051](Ship_Project/Core/detector.py#L1045-L1051)） |
| 双通道预处理 | ✅ 完整 | **AI 通道**（保守增强，保证测量不跳变）与**显示通道**（强增强，追求观感）并行产出，[detector.py:465-586](Ship_Project/Core/detector.py#L465-L586) |
| 尺寸回映射 | ✅ 完整 | 增强/超分导致分辨率变化时，`scale_x/scale_y` 把框坐标精确映射回原图，保证测角使用原始像元 |
| 模型热切换 | ✅ 完整 | 下拉框 + 自定义 `.pt` 导入，`load_model(None)` 可回退默认权重 |
| 本地 IOU 跟踪 | ⚠️ 可用但简易 | 自研贪心 IOU 匹配（阈值 0.3），不依赖 `lap`，[detector.py:1389-1421](Ship_Project/Core/detector.py#L1389-L1421)。**非** ByteTrack/BoT-SORT |
| 多目标排序 | ✅ 完整 | 按框中心与光心 `c_x` 的距离排序，最居中的船排第一，符合"主目标"业务直觉 |

### 3.2 参数获取（三条独立通道）

| 通道 | 状态 | 说明 |
|---|---|---|
| OSD OCR 识别 | ✅ 完整 | RapidOCR + 本地 ONNX（PP-OCRv4 det/rec + cls），**完全离线**；3 个固定 ROI（左上时间/右上角度焦距/中下距离）+ 核心参数不足 2 项时全图兜底（[image_param_recognizer.py:303-397](Ship_Project/Core/image_param_recognizer.py#L303-L397)） |
| 正则鲁棒解析 | ✅ 完整 | 时间（4 种模式 + 宽松兜底，含 O↔0、I↔1、Z↔2、S↔5 混淆纠正）、焦距、FOV、云台复合角、变倍三值、激光距离（含 km→m），[image_param_recognizer.py:694-1036](Ship_Project/Core/image_param_recognizer.py#L694-L1036) |
| 手动参数修正 | ✅ 完整 | 勾选后覆盖 OCR，支持 `307.840/-0.640`、`8.26/10.00/1.0` 复合格式，并即时重算已显示结果 |
| 内参双向推导 | ✅ 完整 | 有 FOV → 反算 f_y；只有 f_mm → 借传感器宽度反推 f_y 并回写 FOV（[detector.py:183-262](Ship_Project/Core/detector.py#L183-L262)） |
| 参数合法性校验 | ✅ 完整 | 焦距/FOV/光心/云台角范围、K 行列式非奇异、K 维度检查 |

### 3.3 水线提取

| 功能 | 状态 | 说明 |
|---|---|---|
| ROI 定位 | ✅ 完整 | 以框底 `y2` 为中心，向上 20 / 向下 20 像素、左右各外扩 10 像素（[optical_flow.py:52-68](Ship_Project/Core/optical_flow.py#L52-L68)） |
| 水线拟合 | ✅ 完整 | CLAHE → 高斯 → Canny(20,80) → 闭运算 → 水平边缘行投影 → 峰值行 ±5 内收集边缘点 → `fitLine`，斜率 > 0.3 时退化为行均值 |
| 逐目标 EMA 平滑 | ✅ 完整 | 按 `track_id` 维护独立历史；**距离自适应 alpha**（1 km 0.25 → 4 km+ 0.05）；单帧跳变 > 12 px 时 alpha×0.3 抑制离群（[optical_flow.py:322-367](Ship_Project/Core/optical_flow.py#L322-L367)） |
| 跳变保护 | ✅ 完整 | 精化水线偏离原框底超过框高 30% 则丢弃本次修正（[detector.py:1065-1075](Ship_Project/Core/detector.py#L1065-L1075)） |
| ROI 可视化 | ✅ 完整 | 蓝色虚线 ROI + 红色水线 + 右侧 callout 标签 + 引出箭头，字号随图像宽度自适应 |

### 3.4 AIS 测距

| 功能 | 状态 | 说明 |
|---|---|---|
| CSV 索引与去噪 | ✅ 完整 | `mmsi → 轨迹` 字典；按时间排序后剔除"瞬时航速 > 100 m/s"的跳点；兼容 NMEA 度分格式（>90/180 时自动转换） |
| 时间插值 | ✅ 完整 | `bisect` 定位 + 前后点线性插值；两端各支持 **5 分钟外推**；时间断层给出明确原因文案 |
| 大圆距离 | ✅ 完整 | Haversine，球面距离 |
| 视频动态同步 | ✅ 完整 | 用 OCR 首帧 OSD 时间 + `CAP_PROP_POS_MSEC` 锚定绝对时间轴，逐帧反查 AIS 距离（[main_window.py:587-627](Ship_Project/UI/main_window.py#L587-L627)） |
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
| 视频异步架构 | ✅ 完整 | 播放线程与**检测线程**、**OCR 线程**解耦；检测结果通过数据信号回传、画面始终由播放线程渲染，规避 stale frame 闪烁（[main_window.py:551-585](Ship_Project/UI/main_window.py#L551-L585)） |
| 检测频率可调 | ✅ 完整 | 1/2/5/10 Hz，按 `fps/detect_hz` 换算跳帧间隔 |
| 播放精确控速 | ✅ 完整 | 用「理论帧时刻 − 实际耗时」动态 `msleep`，追赶/等待双向调节 |
| 进度条拖动 | ✅ 完整 | 拖动即暂停 → 松手 seek → 恢复；seek 后重置 OCR 计时器（修复回拖导致的 OCR 死锁） |
| 图片两阶段流水线 | ✅ 完整 | Phase-1 只跑 OCR（秒级回报时间/参数），Phase-2 跑 YOLO 出标注图（[main_window.py:714-796](Ship_Project/UI/main_window.py#L714-L796)） |
| 数据库 | ✅ 完整 | 建表 + 自动加列（`source_type`、`mmsi`）+ 时间/高度/来源三条件查询 + 单条删除 + 时间范围批删 |
| 双份归档 | ✅ 完整 | 同时写 SQLite 与 `measurements_YYYYMMDD.csv`（UTF-8 BOM，Excel 直开） |
| CSV 导出 | ✅ 完整 | 按当前查询条件导出，字段做了 `None`/`—` 安全格式化 |
| 启动体验 | ✅ 完整 | 无框启动窗 + 分阶段进度；OCR 用 1280×1024 合成图**深度热身**，消除首图卡顿 |
| 打包 | ✅ 完整 | PyInstaller 对 torch/ultralytics/cv2 等重包采取"整包直拷 + 排除分析"策略，`rthook` 预加载 `c10.dll` 等以暴露真实加载错误；Inno Setup 生成安装包 |
| 训练 | ✅ 完整 | 独立 CLI 训练脚本（`training/`）+ 数据集体检，训练完自动回拷 `best.pt` 到项目根 |

### 3.7 界面

5 个 Tab：检测结果（①图像信息 → ②手动修正 → ③AIS 距离 → 综合测量 → 硬件接口 → 船舶结果）、误差改正、增强功能、测量记录、数据库查询。支持拖拽导入、上/下一张图片、模型切换、检测频率、硬件连接参数配置。

---

## 四、简化 / 占位 / 有缺陷的功能（必须补的）

> 这一节是"如实清单"。凡标注 ❌ 的，都不是"配置没开"，而是**代码路径本身缺失或算错**。

### 4.1 会直接导致错误结果的（P0）

| # | 问题 | 位置 | 现象 | 修法 |
|---|---|---|---|---|
| 1 | **无距离时高度退化为 0.1 m** | [detector.py:39-44, 346-392](Ship_Project/Core/detector.py#L346-L392) | `LASER_DISTANCE_SOURCE='manual'` 不在 `get_laser_distance` 任何分支中，兜底返回 `0.0`；`h_water=h_top=0`，误差改正的 `max(0.1, …)` 把结果钳到 **0.1 m**，UI 上看起来像"测出来了" | 距离为 0 时短路：`valid=False`，高度返回 `None` 并在界面明确"缺距离"；去掉 `max(0.1, …)` 对 0 的兜底 |
| 2 | **姿态改正的旋转矩阵未真正生效** | [error_correction.py:246-325](Ship_Project/Core/error_correction.py#L246-L325) | `compute_attitude_from_matches` 里 `R = inv(eye)` 后直接 `pass`；真正用的只是前 4 对匹配点的宽/高比，`roll=acos(宽比)`、`pitch=acos(高比)`——这**不是**船舶姿态角，且取前 4 个匹配点（非 RANSAC 内点）极度不稳定 | 用 `cv2.findHomography`（海面/甲板近似平面）或 `findEssentialMat + recoverPose` 分解出真实 R；或用 `solvePnP` 配合已知船体尺度 |
| 3 | **相机倾角改正量纲不自洽** | [error_correction.py:686-696, 704-739](Ship_Project/Core/error_correction.py#L686-L696) | `sin_theta = pixel_height / (distance/f_y)`，200 px 船 @1 km 得 ≈150，`asin` 前被钳到 1 → 恒为 90°；同时真正参与改正的是 `tilt_x_error_model.magnitude = -0.3°` 这个**硬编码常数** | 倾角应由 `params['tilt_deg']` 与外参 R 提供；改正量按 `h·(1/cos Δtilt − 1)` 推导，删除硬编码模型 |
| 4 | **P_world 与 P_pixel 维度对不上** | [error_correction.py:528-548](Ship_Project/Core/error_correction.py#L528-L548) | `camera_coords = K⁻¹·[u,v,1]` 已是 3 维，却与 3×3 R 相乘后当"高度变化因子"，`perspective_factor = z/z'` 与高度无因果关系 | 重写为：把 y_water / y_top 分别经 `K⁻¹R⁻¹` 反投影到水面平面，再按射线重算交点高度 |
| 5 | **镜头畸变改正未参与几何** | [error_correction.py:1084-1097](Ship_Project/Core/error_correction.py#L1084-L1097) | `correct_lens_distortion` 算出的 `corrected_bbox` 被**丢弃**；实际只减去 `raw_height ×(k1×0.5 + p1×0.2)`（k1=−0.02 为假设值） | 先把 (y_water, y_top) 用 `cv2.undistortPoints` 去畸变，再进入三角公式；畸变系数来自标定或 `dist_coeffs` |
| 6 | **手动改参数后不重算** | [main_window.py:2111-2130](Ship_Project/UI/main_window.py#L2111-L2130) | 依赖 `self.ships_info`，该属性**从未被赋值**（实际存的是 `self._last_ships_info`）→ 整段死代码，用户改完参数界面无变化 | 统一为 `self._last_ships_info`；并把它同时喂给 `update_ships_info` / 误差面板 / 记录 |
| 7 | **数据库"复用定位"必崩** | [main_window.py:3895-3899](Ship_Project/UI/main_window.py#L3895-L3899) | 引用 `manual_laser_edit / manual_focal_edit / manual_fov_edit / manual_pan_edit / manual_tilt_edit`，这些控件在重构后已改名为 `manual_input_widgets[]` → `AttributeError` | 改为 `self.manual_input_widgets['laser_distance'].setText(...)` 等 |
| 8 | **`_draw_results` 潜伏 NameError** | [detector.py:1288](Ship_Project/Core/detector.py#L1288) | `ship_color_idx = ship.track_id if ship.track_id >= 0 else idx`，循环变量是 `i`，`idx` 未定义；当前 `track_id` 恒 ≥ 0 所以尚未触发，一旦关闭光流/改代码即崩 | 改为 `i`；同时清理 1383-1384 的**重复 `@staticmethod`** |
| 9 | **数据库升级逻辑有洞** | [database_manager.py:90-136](Ship_Project/Core/database_manager.py#L90-L136) | `columns` 在加 `source_type` **之前**读取，后面判 `'mmsi' not in columns` 用的是旧列表；若 `mmsi` 已存在也会再 `ALTER`（重复加列失败 → `rollback` 可能回滚刚加好的列） | 每次 `ALTER` 后重新 `PRAGMA table_info`；或改用版本号/迁移脚本 |
| 10 | **导出 CSV 的"距离"列恒空** | [main_window.py:3845](Ship_Project/UI/main_window.py#L3845) | 取 `row.get('distance')`，表里字段名是 `laser_distance` | 改为 `laser_distance` |
| 11 | **构造参数被接口忽略** | [hardware_interface.py:82-138](Ship_Project/Core/hardware_interface.py#L82-L138) | `__init__(interface_type)` 决定分支，但 UI 传的是 `connect(interface_type="serial", …)` 关键字 → 构造函数仍为 `simulated`，**选串口实际连的是模拟** | 用 `kwargs.pop('interface_type')` 覆盖实例属性；`import serial` 缺失且未列入 requirements |
| 12 | **`set_distance_source` 在 Py3.11+ 抛 TypeError** | [database_manager.py:308-317](Ship_Project/Core/database_manager.py#L308-L317) | `if source in DistanceSource` 对 Enum 类做成员判断需 `DistanceSource.__members__.values()` 或在 Py3.12 才支持 | 改 `if source in DistanceSource.__members__.values()` |
| 13 | **硬编码绝对路径** | [run_app.py](Ship_Project/run_app.py)、[main_window.py](Ship_Project/UI/main_window.py)、[integrated_distance_calculator.py](Ship_Project/Core/integrated_distance_calculator.py)、[configs/ship_detection.yaml](Ship_Project/configs/ship_detection.yaml) | `D:\YOLO_XQQ\...`、`d:\计算机设计大赛\...`、`D:\Ship_Project\1555_1640_shifted.csv`、相机锚点经纬度写死在源码 | ✅ 模型路径改为「项目根 best.pt → runs/detect/* 最新 best.pt → yolo11n.pt」；✅ AIS CSV 改为从 `data/` 自动选取；✅ 数据集配置改为 `datasets/mydata.yaml`（相对路径）；⏳ 相机锚点经纬度、误差改正常量仍待迁入 `settings.json` |

### 4.2 结构性简化（P1，精度天花板所在）

| # | 现状 | 说明 | 目标 |
|---|---|---|---|
| 14 | 光流**名不副实** | 类名 `ShipEdgeExtractor(use_optical_flow=…)`、UI 里"Lucas-Kanade / Farneback"两个勾选框，`set_method()` 是 `pass`；实际水线来自 **Canny + 行投影**，`calcOpticalFlowFarneback` 只在 `main()` 演示里用到 | 要么真做 LK/Farneback 帧差求相位，要么把 UI 文案改为"边缘投影法"，别误导评审与用户 |
| 15 | 超分实为插值 | ESRGAN/SRGAN/EDSR/Real-ESRGAN 全部回退 Bicubic；`DeepLearningSREnhancer` 引用 `torch` 但**未 import**（[super_resolution.py:245](Ship_Project/Core/super_resolution.py#L245)），构造即 `NameError` | 接 `Real-ESRGAN`（ncnn/onnx 版）或直接用 `ultralytics` 的 ONNX 推理；小目标场景用 **SAHI 切片推理**性价比更高 |
| 16 | 距离来源单一 | `DistanceSource` 定义了 MANUAL/OCR/AIS，但 `_get_ocr_distance` / `_get_ais_distance` 均 `return 0.0`（"预留"）；真正生效的只有 UI 里 AIS 与 OCR 两条 | 统一到一个 `DistanceProvider` 抽象，硬件/OCR/AIS/手动四种实现，带优先级与来源标注 |
| 17 | 硬件接口半成品 | 串口协议 `$DIST,1234.5*M`、网络裸 `float(data)`、Pelco-D 只读到字节不解析；无心跳、无超时重连、无单位校验 | 抽象协议层（协议 YAML 描述），加 QoS/重连/超时；参考 `pyserial` + `pymodbus` 的工程实践 |
| 18 | 随机误差滤波等于没开 | `RandomErrorCorrector(window_size=1)` → 移动平均恒等变换 | 按 `track_id` 建独立滑动窗口（15–30 帧）+ 鲁棒 **Huber/RTS 平滑**，而不是全局 buffer |
| 19 | 不确定度不是真正合成 | `calculate_total_uncertainty` 用 `estimate_*_error(10.0)`（固定 10 m 假设）平方和开根，与当前测量无关 | 按 GUM：`σ_h² = (∂h/∂D)²σ_D² + (∂h/∂θ)²σ_θ² + …`，逐项传播 |
| 20 | 单图无标定 | 依赖 OSD 自报焦距/FOV，无法验证；`CameraCalibrationChecker` 的光心检测用 Canny 质心，物理意义弱 | 增加棋盘格 / 自标定模块（`cv2.calibrateCamera`），保存每台设备的标定档案 |
| 21 | AIS 相机锚点写死 | `CAMERA_LAT/LON` 为常量，且程序里没有站点/设备概念 | 引入"观测站"实体：位置、相机内参、安装高、朝向，一并入库 |
| 22 | 无坐标系统一 | AIS 为 WGS84，国内海图/监管多用 CGCS2000（近似）、部分设备输出 BD-09；代码注释里提到"坐标系漂移需要偏转算法"但**未实现** | 加 `pyproj` 做 WGS84↔CGCS2000↔GCJ02/BD09，明确记录每条记录的坐标系 |
| 23 | 数据库无索引/无迁移 | 只有 `id` 主键；`timestamp` 查询全表扫；无 `WAL`，无连接池；无 Alembic 式迁移 | 加 `timestamp / mmsi / source_type` 复合索引、`PRAGMA journal_mode=WAL`、迁移版本表 |
| 24 | 无日志框架 | 全项目 `print`，仅 `detector._debug_log` 写一个 txt；无级别、无轮转、无请求 ID | `logging` + `RotatingFileHandler`，UI 侧挂一个 handler 展示最近的告警 |
| 25 | 无测试 | 只有若干 `if __name__ == "__main__"` 自测块 | `pytest` 分层：几何单测（含合成场景的**真值回代**）、解析器参数化测试（OSD 文本样本库）、UI smoke test（`pytest-qt`） |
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
| `model.track(persist=True, tracker='bytetrack.yaml')` 一行拿到稳定 ID | 直接替换自研 IOU 跟踪，`requirements.txt` 已含 `lap`，等于**成本为零**的升级 |
| `export(format='onnx'/'engine')` + `half/int8` | 推理侧走 ONNX/TensorRT，摆脱 torch 打包；小目标再叠 `imgsz` 与切片 |
| `cfg/default.yaml` 集中超参 + CLI `overrides` | 把 `laser/min_distance/max_distance`、误差改正开关、ROI 比例统一进 YAML |
| `increment_path()` 实验目录管理 | 批量测量任务按时间戳建目录，结果/图/参数同目录归档 |
| 内置 `Results.plot()` 与 `verbosity` 分级 | 替换手写 `_draw_results` 的若干易错坐标换算 |

> **关键提醒**：`model.track` 的 ID 与 `_assign_local_ids` 的 ID 语义不同（后者在丢检时会新建 ID），迁移时要保证 EMA 历史键一致。

### 5.2 PaddleOCR / RapidOCR

| 它的长处 | 本项目可借鉴 |
|---|---|
| PaddleOCR 3.x 的 `predict()` 返回结构化 `rec_texts/rec_scores/dt_polys` | 本项目已兼容其两种返回结构（[image_param_recognizer.py:506-568](Ship_Project/Core/image_param_recognizer.py#L506-L568)），但主路径走 RapidOCR——建议**只保留一条**，删掉 Paddle/Tesseract 死分支 |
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

程序安装后，数据存储在用户 AppData 目录下：

| 数据类型 | 路径 |
|---------|------|
| 数据库 | `%APPDATA%\ShipHeight\data\ship_measurements.db` |
| CSV记录 | `%APPDATA%\ShipHeight\logs\measurements_YYYYMMDD.csv` |
| 调试日志 | `%APPDATA%\ShipHeight\logs\` |

**使用注意**

- 图片检测需要先手动点击「🚀 执行综合测量与高度计算」按钮后才会输出高度结论（缺距离时该按钮会明确拒绝执行）。
- 数据库中"图片检测复用定位"功能**当前不可用**（见 §4.1 第 7 条），修复前请勿依赖。
- AIS 距离依赖 OSD 拍摄时间与 CSV 时间戳对齐；若两路时间存在系统性偏移，可参考 `tools/shift_ais_time.py` 的整段平移做法（该脚本为一次性工具，路径需自行修改）。

**环境**

- Python 3.10+ / Windows x64；`pip install -r requirements.txt`（`requirements-build.txt` 追加 PyInstaller）
- 模型：项目根 `best.pt`（船舶检测）+ `assets/ocr_models/onnx/*.onnx`（OCR，离线）
- 打包：`pyinstaller packaging/ShipHeight.spec` → `dist/ShipHeight`；安装包：`iscc packaging/ShipHeight.iss`（或 `powershell -File packaging/build_installer.ps1`）

**已知依赖问题**：`super_resolution.py` 的 `DeepLearningSREnhancer` 使用 `torch` 但未导入；`hardware_interface.py` 的串口分支依赖 `pyserial` 但 `requirements.txt` 未列。二者均在未触发的分支上，不影响主流程。

---

## 八、目录速览

```
Ship_Project/
├─ run_app.py                     # 入口：进度窗 → DB 升级 → 模型/OCR 预热 → 主窗
├─ Core/
│  ├─ detector.py                 # YOLO11 检测 + 三角测高 + 绘制（核心）
│  ├─ params_parser.py            # 内参构建与校验
│  ├─ image_param_recognizer.py   # OSD OCR 与正则解析（离线）
│  ├─ optical_flow.py             # 水线 ROI 提取与 EMA 平滑
│  ├─ error_correction.py         # 四级误差改正（⚠️ 部分为启发式）
│  ├─ image_enhancement.py        # 去雾/CLAHE/去噪/锐化
│  ├─ super_resolution.py         # 插值超分（DL 为占位）
│  ├─ integrated_distance_calculator.py  # AIS 轨迹索引与时间插值
│  ├─ hardware_interface.py       # 激光/云台/相机接口（串口/网络/模拟）
│  ├─ database_manager.py         # SQLite 持久化
│  └─ app_paths.py                # 资源与用户目录解析
├─ UI/
│  ├─ main_window.py              # 主界面（5 Tab + 视频/图片异步线程）
│  └─ progress_window.py          # 启动进度窗
├─ training/                      # 【训练】train / validate / export / check_dataset
├─ tests/                         # 【测试】pytest 用例
├─ tools/                         # 【工具】整理脚本、AIS 时间平移、OCR 模型准备
├─ packaging/                     # 【打包】ShipHeight.spec / .iss / rthook_torch.py
├─ configs/ship_detection.yaml    # 检测/测高超参参考表（不被代码自动加载）
├─ datasets/                      # 【数据集配置】只放 yaml，数据在 ultralytics-8.3.163/datasets
│  ├─ mydata.yaml                 #   主数据集（.bmp 版，~677 张标注）
│  └─ mydata_roboflow.yaml        #   Roboflow 版（.jpg，约 7000 张）
├─ ultralytics-8.3.163/          # ultralytics 官方仓库（库源码保持官方原样）
│  ├─ ultralytics/                #   ← 官方包本体，不要塞自定义文件
│  ├─ datasets/                   #   ← 训练数据（MyShip / ship / 原始视频 / ship.zip）
│  └─ runs/detect/<实验名>/        #   ← 训练输出（weights / results.csv 曲线）
├─ assets/                        # 图标、启动背景、OCR ONNX 模型
├─ best.pt                        # 船舶检测权重（训练后自动回拷）
└─ requirements*.txt
```

---

## 八之二、重新训练一个模型

```bash
pip install -r requirements-train.txt

python training/check_dataset.py        # 1. 数据集体检
python training/train.py                # 2. 训练（默认 yolo11n / 100 轮 / 自动选 GPU）
python training/validate.py --model best.pt   # 3. 验证
```

训练产物落在 `ultralytics-8.3.163/runs/detect/ship_train/`，训练结束后 `best.pt` 会自动回拷到项目根目录，
`run_app.py` 启动时优先加载它。详细说明见 [training/README.md](Ship_Project/training/README.md)。

---

## 九、一句话总结

**已完整落地的是一条"OSD 读参 → YOLO 检测 → 水线拟合 → 三角测高 → 多源距离 → 入库归档"的可用闭环，工程完整度高（异步、打包、离线 OCR、AIS 联动都是真做出来的）；真正的短板集中在"误差改正"这一层——它目前是若干启发式公式的串联，尚未走通摄影测量的正统路径（PnP / 单应分解 / 畸变反投影），并因此带来若干可复现的计算错误。下一步的最优解不是加新功能，而是把这一层按 §5.5 重写、把跟踪换成 ByteTrack、把高度改成时序融合输出。**

---

如后续碰到的所有问题；均可联系 3062587780@qq.com 进行改正！
