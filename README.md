# 智测千帆 —— 基于视觉感知的船舶水上高度测量软件 V1.0

>借助YOLO目标检测手段，使用图像分割等手段优化船舶的像素检测高度，借助相机针孔模型，将图像中的像素高度转换为真实的船舶水上高度，可用于海事监管、桥梁通航净空核验、船闸限高预警等场景。


---

## 目录

0. [演示效果](#0-演示效果)
1. [能做什么](#1-能做什么)
2. [项目结构](#2-项目结构)
3. [准备工作](#3-准备工作)
4. [运行项目](#4-运行项目)
5. [如何自己训练一个模型](#5-如何自己训练一个模型)
6. [数据存储路径配置](#6-数据存储路径配置)
7. [交付验收、测试命令及现场限制](./ACCEPTANCE.md)







---

## 0. 演示效果 

![演示视频](./assets/videos/视频演示.gif)

完整演示演示视频可见：[点击查看完整演示视频](https://github.com/qi2023whut/Ship_Height_Caculate/releases/download/V1.0/full_demo_video.mp4)  

---

## 1. 能做什么

### 1.1 核心原理：相机针孔模型（三角相似）
![高度计算原理](./assets/images/相机针孔模型原理.png)
- Step1. 获取船舶像素高度（通过YOLO检测框获取）
- Step2. 获取相机距离船舶的距离  
  - 可以通过激光测距得到
  - 也可以通过AIS计算距离，本项目中相机坐标仅供参考：北纬30度13分1秒，东经122度0分24秒
- Step3. 根据像素高度和距离，通过三角相似即可转换为实际高度
- Step4. 真实高度受船舶轮廓检测精度的影响、姿态的影响等，需要有针对性的改正  
  - 可以使用图像分割优化船舶上边缘[桅杆]等的提取
  - 使用光流法、水线检测等优化下边缘[水面]的提取
  - 使用角点检测、角点匹配等改正姿态等  

### 1.2 主要功能

- **船舶检测**：支持自训单类别船舶权重和 COCO 权重，按类别名称选择船舶
- **目标跟踪**： 可视化船舶航迹（用与检测框相同的颜色进行标识）
- **图像分割**：使用[yolo11n-seg.pt](https://github.com/ultralytics/assets/releases)进行船舶轮廓的分割，如果追求精度，可以自己进一步训练。（[SAM](https://github.com/facebookresearch/sam2) 项目未集成，仅作进一步尝试的建议）
- **水线提取**: 在YOLO检测框下方上下各扩展N个像素（在项目中可设置），在这个ROI区域内进行水线检测
- **OCR参数识别**：从图片/视频中获取时间、焦距、距离等参数，用于后续AIS距离计算[时间]、内参[焦距]、在没有AIS数据，同时图片/视频中存在距离信息时，可识别该信息，并使用其计算高度
- **图像增强**： 暗通道去雾 / CLAHE / 直方图 / 去噪 / 锐化 
- **姿态改正**：ORB（FAST角点检测和BRIEF二进制描述子） → 本质矩阵 → 单应透视校正 
- **参数设置**：手动（用于兜底） / OCR / AIS 
- **精度统计**：相对精度，因为真实的船舶水上高度并不固定，其受吃水量、水面波动等因素影响，无真实参考值，本项目采用连续N次测量的平均值代替，用于评估检测的稳定性
- **超限预警**：分级事件入库、检索、处理、CSV 导出等
- **其他**：可选择检测模型、分割模型、设置ROI扩展像素、航迹显示条数、航迹显示点数、视频检测频率、全屏显示检测画面、数据存储路径、实时高度曲线、预警等级等

### 1.3 页面介绍-八个页签

| 页签 | 能干什么 | 关键操作 |
|---|---|---|
| **检测结果** | 主作业页：画面 + 标注 + 每条船的结果 | 看框、水线、上下边缘、尾迹、尺寸标注 |
| **误差改正** | e1 边缘改正 / e2 姿态改正的明细与改正量 | 需要参考图时点「载入参考图」；改正量与原始高度同列显示 |
| **增强功能** | 超分、图像增强、水线/光流开关、分割精化、标注与航迹显示 | 超分方法和光流方法各自单选，切换后可重新检测 |
| **测量记录** | 本次会话的测量流水 | 自动追加，可写 CSV |
| **数据库查询** | 按时间/高度/来源/MMSI 查询历史 | 「查询」→ 选中行「删除选中」/「批量删除(时间范围)」/「导出CSV」/「复用定位」回填参数 |
| **精度统计** | 高度曲线、去趋势抖动、1 % 内占比等 | 统计只含当前会话；参考值为 N 次测量的平均值 |
| **超限预警** | 超高事件列表 | 事件表**多选**，「处理选中」逐行隔离处理；可检索、删除、导出 |
| **设置** | 显示与主题、数据与存储路径、界面缩放 | 存储路径可改，点「应用存储路径」立即生效并记住 |
  
---

## 2. 项目结构

```
Ship_Project/
├─ Core/                          # 【核心】算法与业务逻辑，不含界面
│  ├─ main/main.py                #   入口：进度窗 → DB 升级 → 模型/OCR 预热 → 主窗
│  ├─ measurement/                #   测高主流程（预处理→检测→分割精化→水线→参数→测高→改正）
│  │   ├─ detector.py             #     YOLO11 检测 + 逐船测高 + 跟踪/分割/姿态接入
│  │   ├─ geometry.py             #     针孔模型 H=h·d/f 与 WCS/CCS/ICS/PCS 变换
│  │   ├─ drawing.py              #     检测框/水线/上下边缘/航迹尾迹绘制
│  │   ├─ edge_gate.py            #     逐航迹边缘/像素高度时序稳定性闸门
│  │   ├─ metrics.py              #     精度指标与不确定度
│  │   └─ types.py                #     ShipDetectionResult 等公共数据结构
│  ├─ segmentation/               #   分割精化（F1：HED 边缘先验 → YOLO11-seg/SFT → 轮廓上下边缘）
│  │   ├─ hed.py                  #     HED 边缘先验（无权重时退化为 Canny+Scharr）
│  │   ├─ mask_rcnn.py            #     YOLO11-seg 分割 + SFT 保守式精化
│  │   ├─ sft.py                  #     空间特征变换（方向场 + 联合双边滤波）
│  │   ├─ contour.py              #     轮廓提取与上/下边缘定位
│  │   ├─ segmenter.py            #     分割器对外接口与权重选择
│  │   └─ types.py                #     SegmentationResult
│  ├─ tracking/                   #   多目标跟踪
│  │   ├─ tracker.py              #     航迹管理 + 卡尔曼 + 匈牙利匹配
│  │   ├─ kalman.py               #     BBoxKalmanFilter 位置/速度状态滤波
│  │   ├─ scalar_kalman.py        #     标量状态（高度/边缘）滤波
│  │   ├─ association.py          #     前后帧目标关联
│  │   ├─ signal_filters.py       #     Hampel / 稳健局部线性 / 中位 / 限速 高度滤波链
│  │   └─ types.py                #     TrackState / TrackStatus
│  ├─ correction/                 #   误差改正（F：e1 边缘 / e2 姿态 + 随机误差滤波 + 终式 H=(h+e1+e2)·d/f）
│  │   ├─ height_corrector.py     #     改正总控：e1/e2 逐项改正 + 随机误差滤波 + 不确定度评估
│  │   ├─ attitude.py             #     e2 姿态：ORB 匹配 → 本质矩阵 → 单应透视校正
│  │   ├─ random_error.py         #     随机误差：分航迹稳健中位数 + 离群拒绝
│  │   ├─ environment.py          #     环境误差（仅评估展示，不参与改正）
│  │   ├─ systematic.py           #     系统误差（仅评估展示，不参与改正）
│  │   └─ base.py                 #     误差模型基类
│  ├─ camera/params_parser.py     #   内参构建与校验、外参旋转矩阵、投影/反投影
│  ├─ ocr/                        #   OSD OCR 子包：types/paths/backend/parser/recognizer
│  ├─ waterline/optical_flow.py   #   水线 ROI 提取 + 密度塌陷法 + Farneback/LK 位移补偿
│  ├─ enhancement/                #   去雾/CLAHE/去噪/锐化
│  ├─ superresolution/            #   插值超分 + 深度学习超分（缺权重时如实降级）
│  ├─ distance/                   #   AIS 轨迹索引与时间插值
│  ├─ hardware/                   #   激光/云台/相机接口（串口/网络/模拟）
│  ├─ database/                   #   SQLite 持久化（measurements / tracks / 观测）
│  │   ├─ manager.py              #     数据库读写与表结构升级
│  │   └─ track_store.py          #     航迹持久化
│  ├─ alerting/                   #   桥梁超高预警：净空配置 + 等级判定 + 事件生成
│  └─ utils/                      #   app_paths / image_io / timeparse / fov / cv_runtime
├─ UI/                            # 【界面】PyQt5
│  ├─ main_window.py              #   主窗口骨架（业务逻辑在 mixins/）
│  ├─ mixins/                     #   十组功能 mixin（公共/AIS/硬件/数据库/开关/媒体/
│  │                              #   结果/视图/屏幕/界面搭建）
│  ├─ threads/                    #   视频处理线程、图片两阶段提取线程
│  ├─ panels.py / panels_*.py     #   增强状态 / 误差改正 / 测量记录 / 统计 / 预警 / 设置面板
│  ├─ dialogs.py                  #   AIS 距离对话框等
│  ├─ prefs.py                    #   偏好设置读写（DataBase/user/preferences.json）
│  ├─ scale_slider.py             #   界面缩放滑块
│  ├─ table_items.py              #   表格单元格控件
│  ├─ style.py                    #   macOS 设计系统：设计令牌 + 统一 QSS
│  └─ progress_window.py          #   无边框启动进度窗
├─ training/                      # 【训练】check_dataset / dataset_utils / train / validate
├─ tests/                         # 【测试】pytest 用例（OCR 集成/性能、参数解析）
├─ tools/                         # 【工具】验收套件（run_acceptance_battery 等）、基准脚本、
│                                 #   界面探针、AIS 时间平移、整理脚本
├─ packaging/                     # 【打包】ShipHeight.spec / .iss / rthook_torch.py
├─ data_cfg/                      # 数据集 yaml（our_ships_data / roboflow_ships_data）
├─ data/                          # 数据集本体（约 7.8 G，不入 git）
├─ models/                        # 权重目录（界面下拉框从这里选）
├─ assets/                        # 图标、启动背景、OCR 资源、示例视频
├─ DataBase/                      # 运行时数据（data/logs/exports/ais/user），见 §6
├─ docs/                          # 【本地】模型训练说明等文档（不随仓库分发）
├─ requirements/                  # 依赖清单（主程序 / 可选 / 训练 / 打包 四份）
│
└─ ultralytics-8.3.163/           # 【可选·自训才需要】ultralytics 官方源码副本
                                  #   仓库不收录（避免 AGPL 源码混入本仓库），
                                  #   需要自训请按 §5 自行下载；训练输出也落在其 runs/ 下
```

## 3. 准备工作
> 本项目使用Python开发，为方便使用源码并进行修改、扩展等操作，这里建议使用Anaconda或Miniconda进行环境管理，这里以Anaconda为例做简要说明，如不需要可跳过该部分。

### 3.1 安装
- **Step1. 安装Anaconda**  
-- 可通过[清华大学开源软件镜像站](https://mirrors.tuna.tsinghua.edu.cn/anaconda/archive/)中获取下载，选择Anaconda3-2024.06-1-Windows-x86_64.exe版本下载  
![Anaconda版本下载](./assets/images/001image.png)  
-- 安装完成后，打开Anaconda Prompt，显示如下所示，即说明Anaconda可以正常使用了  
![Anaconda安装成功](./assets/images/002image.png)  
-- 之后，为了相关依赖和安装更为方便，推荐进一步设置conda和pip镜像  

- **Step2. 设置conda镜像**  
-- 打开Anaconda Prompt，输入```notepad .condarc```在记事本中创建一个新文件。之后回到[清华大学开源软件镜像站](https://mirrors.tuna.tsinghua.edu.cn/help/anaconda/)，找到如下所示的内容，将其复制到刚才打开的记事本文件中，并保存关闭。  
![设置conda镜像](./assets/images/003image.png)  
-- conda设置文件保存完毕后，在Anaconda Prompt中输入```type .condarc```可查看内容，出现以下内容则说明conda镜像设置完成  
 ![设置conda镜像完成](./assets/images/004image.png)  

- **Step3. 设置pip镜像**  
-- 打开[清华大学开源软件镜像站](https://mirrors.tuna.tsinghua.edu.cn/help/pypi/)，找到如下所示的命令语句，在Anaconda Prompt中执行  
![设置pip镜像](./assets/images/005image.png)  
-- 看到如下所示内容，说明pip镜像设置完成  
![设置pip镜像完成](./assets/images/006image.png) 

- **Step4. 创建虚拟环境（推荐）**  
-- 为避免用户使用软件时与现有Python环境冲突，推荐创建独立的虚拟环境。使用conda创建虚拟环境，打开Anaconda Prompt，输入
```conda create -n ship python=3.11```（该命令表示使用conda创建一个名为ship的虚拟环境，python版本为3.11）。
显示如下所示的内容时，可以按回车键进行，之后会自动安装图中所示的内容
![创建虚拟环境](./assets/images/007image.png)  
-- 之后，若显示如下内容，则说明创建的ship虚拟环境已完成  
![创建虚拟环境成功](./assets/images/008image.png)  
-- 在Anaconda Prompt中输入```conda env list```，看到如下所示的ship即说明使用conda创建的ship环境已存在  
![查看创建的虚拟环境](./assets/images/009image.png)  
-- 后续，只需要在Anaconda Prompt中输入```conda activate ship```，即可从base环境切换到ship环境，如上所示

- **Step5. 安装Pytorch**  
  > 如果有GPU，就请下载对应的GPU版本的Pytorch  
  
  -- PyTorch安装的版本，需要综合考虑用户电脑的显卡型号、显卡驱动的版本、python的版本、安装其他包的版本等。为了便于大多数用户在自己电脑上配置并使用本软件，这里给出CPU版本的PyTorch安装步骤。打开[PyTorch](https://pytorch.org/get-started/previous-versions/)，这里以2.5.0版本安装为例，找到如下内容，复制CPU版本的安装命令。  
  ![安装Pytorch](./assets/images/010image.png)  
  -- 打开Anaconda Prompt，输入```conda activate ship```，激活创建好的ship虚拟环境。并将复制到的CPU版本的安装命令输入到Anaconda Prompt中，即可开始安装PyTorch。  
  ![安装Pytorch](./assets/images/011image.png)  
  -- 看到上述内容，即说明CPU版本的PyTorch安装完成  

- **Step6. 安装其他依赖**  
-- 打开Anaconda Prompt，输入```conda activate ship```，激活创建好的ship虚拟环境。输入以下命令，即可安装所需依赖：
  ```bash
  pip install -r requirements/requirements.txt
  ```  
  -- ！！！这里需要注意你的```requirements```在什么地方，例如如果在电脑F盘的某个位置，那需要像下面这样执行：  
  ```bash
  conda activate ship       #打开Anaconda Prompt ,激活创建的虚拟环境
  cd /d f:\Ship_Height_Caculate_CODE\Ship_Project\Ship_Project   # 进项目目录（跨盘要加 /d）
  pip install -r requirements/requirements.txt
  ```

- **Step7. 查看代码（两种方式）**  
  > 使用JetBrains开发的Python专用IDE PyCharm查看代码  

  --Step1. 访问[JetBrains官网](https://www.jetbrains.com.cn/pycharm/download/other/)，下载PyCharm。选择2025.1.1.1的Windows版本进行下载，如下所示。  
  ![安装Pycharm](./assets/images/012image.png)  
  --Step2. 配置Anaconda虚拟环境。按照提示安装完成后，在PyCharm中打开软件的源码。之后配置已创建好的虚拟环境。依次点击“文件”、“设置”，如下所示：  
  ![配置Pycharm虚拟环境](./assets/images/013image.png)  
  -- 在设置中依次点击项目“Ship_Project”（项目名可能会有所改变，但不影响操作）中的“Python解释器”；之后，点击“添加解释器”、“添加本地解释器”，如下所示：  
  ![配置Pycharm虚拟环境](./assets/images/014image.png)  
  -- 添加Python解释器中，依次点击“选择现有”；在类型中选择“Conda” 如图所示：  
  ![配置Pycharm虚拟环境](./assets/images/015image.png)  
  -- 选择conda的路径为之前Anaconda安装的路径；选择conda.bat；之后，选择环境为之前创建的虚拟环境“ship”，之后点击“确定”即可, 如图所示：  
  ![配置Pycharm虚拟环境](./assets/images/016image.png)  
  -- 上述操作完成后，即可在PyCharm中看到如图中红框内容更改为“ship”，这说明此时已成功进入创建的ship虚拟环境中  
  ![配置Pycharm虚拟环境](./assets/images/017image.png)  
  -- 后续即可进行运行、查看、修改源代码等操作！
  > 使用VS code查看代码   

  --  在 **Anaconda Prompt** 里执行：
  ```bash
  conda activate ship         # 激活环境,其中ship为我用conda create创建的虚拟环境名称
  cd /d f:\Ship_Height_Caculate_CODE\Ship_Project\Ship_Project    # 进项目目录（跨盘要加 /d）
  code ./  # 用 VSCode 打开当前目录
  ```
  这样打开的 VSCode，**集成终端（Ctrl+`）里已经是激活后的环境**


### 3.2 准备模型与数据

- 检测模型：[yolo11n.pt](./models/yolo11n.pt)、[best.pt](./models/best.pt)   (均在项目中models文件夹下，其中yolo11n为官方下载模型，未做改动，主要用于best.pt的训练。best.pt为基于yolo11n训练的单类别[船舶]的检测模型)  
- 分割模型：[yolo11n-seg.pt](./models/yolo11n-seg.pt)  (在项目中models文件夹下，其为官方下载模型，未做改动。主要用于图像的分割，感兴趣的可以尝试自己训练一个分割模型，亦或者使用[SAM](https://github.com/facebookresearch/sam2)做进一步尝试)  
- OCR模型：[ONNX](./assets/ocr_models/onnx)已随项目提供，感兴趣的可尝试不同的OCR模型
- 测试数据：在 [test_example_data](test_example_data) 中提供了 AIS 数据、4 张测试图片（船舶 MMSI 均为 413289060），视频需另备（见[验收说明](./ACCEPTANCE.md)）；可[点击这里下载测试视频](https://github.com/qi2023whut/Ship_Height_Caculate/releases/download/V1.0/413289060.1.mp4)




## 4 运行项目  
> 这里以VS code为例，运行代码  

- 打开**Anaconda Prompt**,执行：  
```bash
conda activate ship 
cd /d f:\Ship_Height_Caculate_CODE\Ship_Project\Ship_Project   # 进项目目录（跨盘要加 /d）
python Core/main/main.py        # 直接跑脚本(在集成终端中打开)
```


### 4.1 跑通第一张图

1. 点顶部 **「图片」** 选一张带 OSD 的图（也可以直接**拖拽**进窗口）。
2. 程序自动跑 OCR（Phase-1，秒级），左侧「① 图像信息提取」会显示识别到的时间、焦距、视场角、云台角、激光距离。
3. 缺距离就在「② 手动参数修正/输入」里填距离（单位 m），或走「③ AIS距离提取」。
4. 点 **「执行综合测量与高度计算（图片检测需点击该按钮）」** → 右侧「船舶检测结果」给出高度值。

> ⚠️ **图片模式不会自动出高度**，必须点上面那个按钮；缺距离时按钮会明确拒绝执行。

![演示视频](./assets/videos/图片演示.gif)




### 4.2 跑通一段视频  
选择或拖入视频，核对画面时间与 AIS 时间后开始播放。在设置中指定检测频率。跳转后会清空旧帧的跟踪及 OCR 状态。多船画面中需要核对目标船和距离的对应关系，当前选择的 MMSI 不会自动逐船匹配。

### 4.3 测距、硬件与记录

- 图片先预览并读取 OCR，点击测量才会产生测量结果。按有效的 AIS 距离、主动修改的手动距离、图中或采集时的距离、已连接的实测激光依次取值。更换 MMSI 后需重新匹配 AIS。
- 在「硬件接口」勾选设备，设置参数后点「连接硬件」。USB 或兼容的 Basler GigE 相机连接成功后，可点「采集图片」保存单帧，再按图片流程测量。模拟激光仅用于联调。驱动及串口依赖见 `requirements/requirements-optional.txt`。
- 在「数据库查询」选择筛选条件后导出 CSV，导出覆盖所有匹配记录，包含图片或视频路径及备注。数据库切换同时作用于测量、预警与航迹，不自动迁移历史数据。
- 在现场使用前请按[验收说明](./ACCEPTANCE.md)校准。连续测量的稳定性无法给出相对真实船高的误差。


---

## 5. 如何自己训练一个模型

```bash
pip install -r requirements/requirements-train.txt   # 如果之前已经执行过 pip install -r requirements/requirements.txt 可不执行这条命令
# 如果前期准备中已经安装了Pytorch，直接开始训练即可！建议尽可能下载GPU版本
```
1. 准备 ultralytics —— **二选一**（仓库不内置其源码，避免第三方 AGPL 源码混入本仓库）：
   - **方式 A（推荐）**：直接用 pip 装的版本，上一步的 `pip install -r requirements/requirements-train.txt` 已经装好了 `ultralytics==8.3.163`；
   - **方式 B（想改源码或离线训练）**：自行下载 [ultralytics v8.3.163](https://github.com/ultralytics/ultralytics/tree/v8.3.163) 源码，解压后把目录改名为 `ultralytics-8.3.163` 放到项目根目录下 —— 训练脚本会**自动优先使用**它（会把它插到 `sys.path` 最前面），不需要时直接删掉该目录即可。

   同时确保[models](./models)下含有yolo11n.pt，将基于此模型训练一个单类别的船舶检测模型。如果没有yolo11n.pt，则可自行下载[yolo11n](https://github.com/ultralytics/assets/releases)。
2. 数据集放在项目[data/ship](./data/ship)中，注意文件名的嵌套！
3. 如果你没有数据集，你可以从[roboflow](https://universe.roboflow.com/test-jxt1e/ship-hgewo/dataset/1)这里下载开源数据。亦可以通过`labelimg`进行数据的标注与数据集的构建。注意我们要训练一个单类别的检测模型！这个数据集中的标注类别涵盖了多类，这里可以写一个脚本，批量将数据集中的标注类别改为0（或者其他的数字也可以，只要保证所有的类别的数字都是这个即可）--这里任何一个AI都可以写出，可以尝试直接让AI写代码批量处理数据！
4. 现在，可以开始训练模型了：  
### Step1：检查数据格式

**直接运行**：打开 [training/check_dataset.py](./training/check_dataset.py)，点右上角 ▷，运行python文件。 或者**命令行**：

```bash
python training/check_dataset.py
```

- 检查图片与标注是否一一对应、是不是标准 5 列、类别 id 是否越界、坐标是否在 [0,1]。
- **输出**：直接打印在终端（有问题会列出明细）。
- **有问题时退出码为 1**，先修完再训练。
- **不产生任何文件。**

---

## Step2：训练

**直接运行**：打开 [training/train.py](./training/train.py)，在顶部「训练参数」区改好参数，点右上角 ▷，运行python文件。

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
这里以20轮训练为例，其PR曲线如下：  

![20轮训练PR曲线](./assets/images/BoxPR_curve.png)
---

## Step3：验证

**直接运行**：打开 [training/validate.py](./training/validate.py)，点右上角 ▷,运行python文件。

**命令行**：

```bash
python training/validate.py --model best.pt --split val
```

- **输出**：终端打印 mAP50 / mAP50-95 / Precision / Recall / F1；
  曲线图写到 `ultralytics-8.3.163/runs/detect/val/`。

---

## 第 4 步：主程序加载新模型

**直接运行**：打开 [Core/main/main.py](./Core/main/main.py)，点右上角 ▷。

**命令行**：

```bash
python Core/main/main.py
```

`Core/main/main.py` 找权重的顺序：`models/` 目录（`best.pt` 优先）→ 项目根 `best.pt` → `runs/detect/*/weights/best.pt`（最新的）→ 项目根其他非 YOLO 预训练权重。训练后如需替换默认模型，请更新 `models/best.pt`。

---


## 6. 数据存储路径配置
> 程序数据默认落在**项目内**的 `DataBase/` 目录
> （源码态在仓库根目录，打包态在 exe 同级目录），
> **数据库 / 日志 / 导出目录都能在「设置 → 数据与存储」里改**：

| 数据类型 | 默认路径 | 可改 |
|---|---|---|
| 数据库 | `DataBase/data/ship_measurements.db` | ✅ 数据库文件（填目录则用其下的 `ship_measurements.db`） |
| CSV 记录 | `DataBase/logs/measurements_YYYYMMDD.csv` | ✅ 日志目录 |
| 导出目录 | `DataBase/exports/` | ✅ 导出目录（CSV / 报告） |
| 调试日志 | `DataBase/logs/`（`debug_detector.log`、`ocr_debug.log`） | ✅ 同上 |
| AIS 导入文件 | `DataBase/ais/` | — |
| 偏好设置 | `DataBase/user/preferences.json` | — |

---

