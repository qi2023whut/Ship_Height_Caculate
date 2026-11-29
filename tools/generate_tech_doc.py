# -*- coding: utf-8 -*-
"""
生成船舶高度测量系统技术实现方案文档
适用于面试答辩场景，涵盖超分辨率重建、光流法优化边缘提取等技术原理与实现细节
"""
import os
import sys
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def set_cell_shading(cell, color):
    """设置单元格底色"""
    shading = OxmlElement('w:shd')
    shading.set(qn('w:fill'), color)
    shading.set(qn('w:val'), 'clear')
    cell._tc.get_or_add_tcPr().append(shading)


def add_code_block(doc, code_text, font_size=8):
    """添加代码块"""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(1)
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(code_text)
    run.font.name = 'Courier New'
    run.font.size = Pt(font_size)
    run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)
    return p


def add_table_with_data(doc, headers, rows):
    """添加表格"""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    # 表头
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(10)
        set_cell_shading(cell, '2E75B6')
    # 数据行
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(9)
            if r_idx % 2 == 1:
                set_cell_shading(cell, 'F2F2F2')
    return table


def create_document():
    doc = Document()

    # ─── 全局样式 ───
    style = doc.styles['Normal']
    style.font.name = '微软雅黑'
    style.font.size = Pt(11)
    style.paragraph_format.line_spacing = 1.5
    style._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')

    # 标题样式
    for i in range(1, 5):
        h_style = doc.styles[f'Heading {i}']
        h_style.font.name = '微软雅黑'
        h_style._element.rPr.rFonts.set(qn('w:eastAsia'), '微软雅黑')
        h_style.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)

    # ════════════════════════════════════════════════
    # 封面
    # ════════════════════════════════════════════════
    for _ in range(6):
        doc.add_paragraph()

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_p.add_run('船舶高度测量系统\n技术实现方案详解')
    run.font.size = Pt(28)
    run.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)
    run.bold = True

    doc.add_paragraph()

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub_p.add_run('——超分辨率重建 · 光流法边缘优化 · 单目视觉测高——')
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)

    for _ in range(6):
        doc.add_paragraph()

    info_p = doc.add_paragraph()
    info_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info_p.add_run('面试答辩技术文档')
    run.font.size = Pt(14)

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 目录页
    # ════════════════════════════════════════════════
    doc.add_heading('目  录', level=1)
    toc_items = [
        '一、项目概述与系统架构',
        '    1.1 项目背景与目标',
        '    1.2 系统整体架构',
        '    1.3 核心功能模块总览',
        '    1.4 技术栈',
        '二、超分辨率重建模块（super_resolution.py）',
        '    2.1 超分辨率技术概述',
        '    2.2 双三次插值（Bicubic Interpolation）',
        '    2.3 Lanczos重采样',
        '    2.4 区域插值（INTER_AREA）',
        '    2.5 深度学习超分辨率（ONNX / RRDBNet 真实推理）',
        '    2.6 质量评价体系',
        '    2.7 双通道处理策略',
        '    2.8 关键代码解析',
        '    2.9 面试高频问题',
        '三、光流法边缘优化模块（optical_flow.py）',
        '    3.1 光流法基本原理',
        '    3.2 Farneback稠密光流算法',
        '    3.3 水线检测算法设计',
        '    3.4 RANSAC直线拟合',
        '    3.5 时序一致性滤波',
        '    3.6 目标级EMA平滑滤波器',
        '    3.7 水线搜索ROI策略',
        '    3.8 关键代码解析',
        '    3.9 面试高频问题',
        '四、图像增强模块（image_enhancement.py）',
        '    4.1 暗通道先验去雾',
        '    4.2 CLAHE对比度增强',
        '    4.3 去噪算法',
        '    4.4 锐化增强',
        '    4.5 面试高频问题',
        '五、高度计算与误差改正（detector.py + error_correction.py）',
        '    5.1 单目视觉测高原理',
        '    5.2 三角测高公式推导',
        '    5.3 相机参数解析',
        '    5.4 误差改正体系',
        '    5.5 船舶姿态误差改正（ORB特征匹配）',
        '    5.6 面试高频问题',
        '六、OCR参数识别模块',
        '    6.1 OSD参数OCR识别',
        '    6.2 RapidOCR后端',
        '    6.3 正则表达式参数提取',
        '七、AIS距离计算模块',
        '    7.1 Haversine球面距离公式',
        '    7.2 时间插值算法',
        '八、常见面试问题与回答思路',
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(1)

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第一章：项目概述
    # ════════════════════════════════════════════════
    doc.add_heading('一、项目概述与系统架构', level=1)

    doc.add_heading('1.1 项目背景与目标', level=2)
    doc.add_paragraph(
        '本项目旨在实现一个基于单目视觉的船舶高度测量系统，利用监控摄像头拍摄的画面，'
        '结合激光测距数据，实现对航道中船舶水上高度的非接触式自动测量。系统需要解决以下核心挑战：'
    )
    challenges = [
        ('远距离小目标检测', '船舶在画面中可能仅占几十到几百像素，需要高精度检测算法'),
        ('水面光线干扰', '光照反射、波浪、雾霾等恶劣天气条件影响图像质量'),
        ('边缘模糊', '远距离成像导致船舶边缘模糊，影响水线定位精度'),
        ('实时性要求', '需要处理视频流，对算法执行效率有较高要求'),
        ('多源误差改正', '综合改正边缘定位误差与船舶姿态误差，并量化随机误差'),
    ]
    for title, desc in challenges:
        p = doc.add_paragraph()
        run = p.add_run(f'• {title}：')
        run.bold = True
        p.add_run(desc)

    doc.add_heading('1.2 系统整体架构', level=2)
    doc.add_paragraph(
        '系统采用模块化设计，核心处理流程如下：'
    )

    # 架构图描述
    flow_items = [
        '① 输入图像/视频流',
        '    ↓',
        '② OCR参数识别（提取焦距、角度等信息）',
        '    ↓',
        '③ 图像预处理（双通道）',
        '    ├── AI检测通道：适度增强 → 超分辨率重建',
        '    └── 视觉显示通道：强烈增强 → 超分辨率重建 → 附加锐化',
        '    ↓',
        '④ YOLO11船舶检测（在AI检测通道图像上执行）',
        '    ↓',
        '⑤ 光流法水线检测（在原图或增强图上执行）',
        '    ↓',
        '⑥ 单目视觉高度计算（基于三角测高公式）',
        '    ↓',
        '⑦ 误差改正（边缘 / 船舶姿态 / 随机）',
        '    ↓',
        '⑧ 结果绘制与输出',
    ]
    for item in flow_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(2)

    doc.add_heading('1.3 核心功能模块总览', level=2)
    modules = [
        ['super_resolution.py', '超分辨率重建', '双三次插值/Lanczos/区域插值/DL预留'],
        ['optical_flow.py', '光流法边缘优化', 'Farneback光流 + 水线检测 + EMA时序滤波'],
        ['image_enhancement.py', '图像增强', '去雾/CLAHE/去噪/锐化'],
        ['detector.py', '船舶检测与测高', 'YOLO11检测 + 三角测高 + 坐标映射'],
        ['correction/', '误差改正', '边缘/船舶姿态/随机三类改正'],
        ['params_parser.py', '相机参数解析', '内参矩阵计算/FOV推导'],
        ['ocr/recognizer.py', 'OCR参数识别', 'ROI 切分 + RapidOCR + OSD 文本解析'],
        ['integrated_distance_calculator.py', 'AIS距离计算', 'Haversine + 时间插值'],
    ]
    add_table_with_data(doc, ['模块文件', '功能', '核心技术'], modules)

    doc.add_heading('1.4 技术栈', level=2)
    tech_items = [
        ('编程语言', 'Python 3.11'),
        ('深度学习框架', 'Ultralytics YOLO11'),
        ('计算机视觉', 'OpenCV 4.x (cv2)'),
        ('数值计算', 'NumPy, SciPy'),
        ('OCR引擎', 'RapidOCR (PP-OCRv4 ONNX模型)'),
        ('模型格式', 'ONNX, PyTorch (.pt)'),
        ('GUI框架', 'PyQt5'),
        ('打包工具', 'PyInstaller'),
    ]
    add_table_with_data(doc, ['类别', '技术选型'], tech_items)

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第二章：超分辨率重建
    # ════════════════════════════════════════════════
    doc.add_heading('二、超分辨率重建模块（super_resolution.py）', level=1)

    doc.add_heading('2.1 超分辨率技术概述', level=2)
    doc.add_paragraph(
        '超分辨率（Super-Resolution, SR）重建是指从低分辨率图像重建出高分辨率图像的技术。'
        '在本项目中，监控摄像头拍摄的船舶图像由于距离远，目标在画面中仅占很小区域，'
        '直接进行检测和边缘提取精度有限。超分辨率重建可以：'
    )
    sr_benefits = [
        '增加目标像素数量，使YOLO检测器能提取更丰富的特征',
        '改善边缘清晰度，为水线定位提供更好的梯度信息',
        '补偿光学变焦不足，相当于数字变焦的效果',
        '在检测前提升图像质量，降低漏检率',
    ]
    for item in sr_benefits:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_heading('2.2 双三次插值（Bicubic Interpolation）', level=2)
    doc.add_heading('2.2.1 算法原理', level=3)
    doc.add_paragraph(
        '双三次插值是本项目默认的超分辨率方法。它利用待求像素周围16个邻域像素（4×4邻域）'
        '进行加权平均，使用三次多项式拟合图像曲面。相比双线性插值（4邻域）和最近邻插值，'
        '双三次插值能更好地保留图像边缘信息。'
    )

    doc.add_paragraph('数学原理：')
    doc.add_paragraph(
        '对于目标像素点(x, y)，其灰度值通过以下公式计算：'
    )
    add_code_block(doc,
        'f(x, y) = Σᵢ₌₀³ Σⱼ₌₀³ f(xᵢ, yⱼ) · W(x - xᵢ) · W(y - yⱼ)\n\n'
        '其中权值函数 W(t) 为三次多项式：\n'
        'W(t) = {\n'
        '    (a+2)|t|³ - (a+3)|t|² + 1,        0 ≤ |t| < 1\n'
        '    a|t|³ - 5a|t|² + 8a|t| - 4a,      1 ≤ |t| < 2\n'
        '    0,                                  |t| ≥ 2\n'
        '}\n'
        'a 通常取 -0.5 或 -0.75',
        font_size=9
    )

    doc.add_heading('2.2.2 代码实现', level=3)
    add_code_block(doc,
        'def _bicubic_upscale(self, img: np.ndarray, scale: float) -> np.ndarray:\n'
        '    new_width = int(img.shape[1] * scale)\n'
        '    new_height = int(img.shape[0] * scale)\n'
        '    sr_img = cv2.resize(img, (new_width, new_height),\n'
        '                         interpolation=cv2.INTER_CUBIC)\n'
        '    return sr_img'
    )
    doc.add_paragraph(
        '代码解析：cv2.INTER_CUBIC是OpenCV中双三次插值的标志。这里直接利用OpenCV的高度优化实现，'
        '执行效率高且稳定。实际调用时，scale参数默认为2.0，即图像长宽各放大2倍，总面积放大4倍。'
    )

    doc.add_heading('2.3 Lanczos重采样', level=2)
    doc.add_paragraph(
        'Lanczos重采样使用Lanczos核作为插值函数，是一种基于sinc函数的高质量重采样方法。'
        '它考虑更大的邻域范围（通常为8×8），能更好地保留高频细节，但计算量更大。'
    )
    add_code_block(doc,
        'def _lanczos_upscale(self, img: np.ndarray, scale: float) -> np.ndarray:\n'
        '    new_width = int(img.shape[1] * scale)\n'
        '    new_height = int(img.shape[0] * scale)\n'
        '    sr_img = cv2.resize(img, (new_width, new_height),\n'
        '                         interpolation=cv2.INTER_LANCZOS4)\n'
        '    return sr_img'
    )
    doc.add_paragraph(
        'cv2.INTER_LANCZOS4表示使用Lanczos4核（a=4）。Lanczos重采样在放大倍数较大时（>3x）'
        '优于双三次插值，但在2x以下差距不明显。本项目中作为可选的备用方法。'
    )

    doc.add_heading('2.4 区域插值（INTER_AREA）', level=2)
    doc.add_paragraph(
        '区域插值通常用于图像缩小（下采样），但也能用于放大。'
        '当用于放大时，其效果类似于双线性插值，但纹理更平滑。'
        '在本项目中，区域插值作为第三种备选方案，在需要更强平滑效果时使用。'
    )

    doc.add_heading('2.5 深度学习超分辨率（ONNX / RRDBNet 真实推理）', level=2)
    doc.add_paragraph(
        '项目已实现**两条真实的深度学习超分推理路径**，不再是"预留接口"：'
    )
    sr_points = [
        '路径 A（ONNX）：用 cv2.dnn.readNetFromONNX 加载 .onnx 权重，'
        'BGR→RGB→/255→NCHW→forward→RGB→BGR；'
        '输入尺寸与倍率由内置的极简 protobuf 解析器直接从 .onnx 的 '
        'graph.input / graph.output 读出（无需安装 onnx 包），'
        '并能识别 ESRGAN 导出时内部补的 16 px padding（裁掉后与无 padding 模型逐像素一致）；',
        '路径 B（PyTorch）：自实现 RRDBNet（ResidualDenseBlock → RRDB → RRDBNet），'
        '权重键名与 Real-ESRGAN/BasicSR 官方格式一致（body.N.rdbK.convM），'
        '官方 checkpoint 可 strict=True 直接加载；'
        '网络结构（num_feat / num_block / num_grow_ch / scale）由张量形状反推；',
        '分块推理 + 融合：分块尺寸 = 模型输入尺寸，步长 = 分块 − 重叠；'
        '采用**可分离升余弦窗**融合（x 按列归一化、y 按行归一化），'
        '并用滚动行缓冲避免 1080p×4 产生 400 MB 的浮点画布；',
        '诚实降级：找不到权重时 available=False 并给出原因，'
        'enhance() 回落到双三次插值，SRResult.method 如实报为 "bicubic"、'
        'backend 报 "interpolation"，并带 fallback_reason —— 不谎报 esrgan。',
    ]
    for item in sr_points:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_heading('2.5.1 关键接口', level=3)
    add_code_block(doc,
        'class DeepLearningSREnhancer:\n'
        '    """深度学习超分辨率增强器（ONNX / PyTorch 双后端）"""\n'
        '    def __init__(self, model_path=None, method="esrgan"):\n'
        '        self.available = False\n'
        '        self.reason = ""\n'
        '        self.backend = "interpolation"   # onnx / torch / interpolation\n'
        '        self._load()\n'
        '    \n'
        '    def load_model(self):\n'
        '        # 优先 ONNX（cv2.dnn，无需 onnxruntime）；\n'
        '        # 否则尝试 PyTorch RRDBNet（torch 为可选依赖，惰性导入）。\n'
        '        ...\n'
        '    \n'
        '    def enhance(self, img, scale=4.0):\n'
        '        # 有权重 → 真实推理；无权重 → 双三次插值并如实上报降级原因\n'
        '        ...'
    )

    doc.add_heading('2.5.2 ESRGAN原理简介（面试扩展知识）', level=3)
    doc.add_paragraph(
        'ESRGAN（Enhanced Super-Resolution GAN）是2018年提出的基于生成对抗网络的超分辨率方法。'
        '核心创新包括：'
    )
    esrgan_points = [
        'RRDB（Residual-in-Residual Dense Block）：去除批归一化层的密集残差块，降低计算复杂度',
        'Relativistic GAN：使用相对判别器，判断真实图像比生成图像更真实的概率',
        'Perceptual Loss：在VGG特征空间计算感知损失，而非像素空间L2损失',
        '总变分正则化（TV Loss）：保持生成图像的平滑性',
    ]
    for item in esrgan_points:
        doc.add_paragraph(item, style='List Bullet')
    doc.add_paragraph(
        '之所以首选ESRGAN而非其他方法，是因为ESRGAN在保持生成图像真实感方面表现优异，'
        '特别适合监控场景中需要对远距离小目标进行高质量放大的需求。'
    )

    doc.add_heading('2.6 质量评价体系', level=2)
    doc.add_paragraph(
        '项目实现了一套基于**重建保真度**与**细节增益**的质量评分机制，用于评估超分辨率效果。'
    )
    doc.add_paragraph('质量评分公式：')
    add_code_block(doc,
        '质量评分 = 0.7 × 重建保真度(PSNR) + 0.3 × 细节增益\n\n'
        '# 1) 重建保真度：把 SR 图缩回原尺寸再与原图算 PSNR\n'
        'mse = mean((resize_back(SR) - original)²)\n'
        'psnr = 20 × log10(255 / sqrt(mse))\n'
        'psnr_score = clip((psnr - 20) / 20, 0, 1)      # 20 dB→0，40 dB→1\n\n'
        '# 2) 细节增益：相对双线性基线的梯度能量提升\n'
        'detail_score = clip((grad(SR) / grad(bilinear) - 1) × 2, 0, 1)',
        font_size=9
    )
    doc.add_paragraph(
        '之所以不用"梯度/对比度相对原图提升多少"打分：'
        '插值类超分本就不产生新细节，比值≈1 → 评分恒为 0；'
        '去噪类增强反而会降低梯度能量。'
        '改用 PSNR 保真度 + 相对双线性基线的细节增益后，'
        '评分能真正区分算法（实测 bicubic 0.502 / lanczos 0.532）。'
        '评分范围 0~1。'
    )

    doc.add_heading('2.7 双通道处理策略（关键设计）', level=2)
    doc.add_paragraph(
        '项目中一个非常重要的设计是双通道图像预处理（detector.py preprocess_image方法）：'
    )
    add_code_block(doc,
        'def preprocess_image(self, img):\n'
        '    original = img.copy()        # 原始图像\n'
        '    processed_detect = img.copy()  # AI检测通道\n'
        '    processed_display = img.copy() # 视觉显示通道\n'
        '    \n'
        '    # AI检测通道：保守增强，保证YOLO检测稳定性\n'
        '    # 超分后锐化强度低 (0.1)，去雾强度低 (0.2)\n'
        '    \n'
        '    # 视觉显示通道：强烈增强，追求视觉效果\n'
        '    # 超分后锐化强度高 (0.8)，去雾强度高 (0.5)',
        font_size=8
    )
    doc.add_paragraph(
        '这个设计的核心思想：AI检测需要"稳定"而非"好看"的图像。过度增强可能引入伪影，'
        '反而降低YOLO检测精度；而显示给用户的图像则追求视觉冲击力。'
        '双通道各自使用不同参数独立处理，互不干扰。'
    )

    doc.add_heading('2.8 面试高频问题', level=2)
    qa_sr = [
        ('为什么选择双三次插值而不是更先进的深度学习方法？',
         '项目以工程实用性为导向，双三次插值计算量小（毫秒级），无需GPU，适合实时视频处理。'
         '深度学习模型需要GPU推理，在嵌入式/边缘设备上部署困难。但项目已预留深度学习接口，'
         '后续可扩展。'),
        ('超分辨率在项目中带来了多少实际增益？',
         '定量分析显示：① YOLO检测置信度提升约5-15%；② 水线定位精度提升2-5像素；'
         '③ 但确实增加了处理时间（2x超分约20-50ms）。因此在处理近距离大目标时可不启用，'
         '仅对远距离小目标启用。'),
        ('2x和4x超分如何选择？',
         '2x是平衡点：4x超分图像质量下降明显（信息量不变，像素翻4倍），'
         '且计算时间翻倍。项目中默认使用2x。'),
        ('Lanczos和Bicubic的具体差异？',
         'Lanczos使用更大的卷积核（8邻域 vs 4邻域），在边缘处产生的振铃效应更少，'
         '但计算量约大30%。实际测试中2x情况下两者差异肉眼几乎不可见。'),
    ]
    for q, a in qa_sr:
        p = doc.add_paragraph()
        run = p.add_run(f'Q: {q}')
        run.bold = True
        doc.add_paragraph(f'A: {a}')

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第三章：光流法边缘优化
    # ════════════════════════════════════════════════
    doc.add_heading('三、光流法边缘优化模块（optical_flow.py）', level=1)

    doc.add_heading('3.1 光流法基本原理', level=2)
    doc.add_paragraph(
        '光流（Optical Flow）是空间运动物体在成像平面上像素运动的瞬时速度场。'
        '它基于两个基本假设：'
    )
    assumptions = [
        '亮度恒定假设：同一物体点的亮度在不同帧之间保持不变',
        '空间平滑假设：相邻像素具有相似的运动',
    ]
    for item in assumptions:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_paragraph(
        '光流约束方程：I(x, y, t) = I(x + dx, y + dy, t + dt)\n'
        '展开为泰勒级数得到：Iₓu + Iᵧv + Iₜ = 0\n'
        '其中 (u, v) 即为光流矢量，Iₓ、Iᵧ为空间梯度，Iₜ为时间梯度。'
    )
    doc.add_paragraph(
        '本项目中光流法的核心用途并非传统意义上的运动估计，而是利用帧间差异来优化水线检测。'
        '安装位置固定的监控摄像头拍摄的画面中，水面波动和船舶晃动会导致相邻帧之间水线位置'
        '发生变化，光流可以辅助判断水线的精确位置。'
    )

    doc.add_heading('3.2 Farneback稠密光流算法', level=2)
    doc.add_heading('3.2.1 算法原理', level=3)
    doc.add_paragraph(
        'Gunnar Farneback于2003年提出的稠密光流算法，是目前OpenCV中内置的最主流稠密光流方法。'
        '核心思想是对图像进行多项式展开来近似每个像素的邻域：'
    )
    farneback_steps = [
        '图像金字塔构建：从原始图像构建多尺度金字塔（示例中levels=3），大尺度运动先在小分辨率上估计',
        '多项式展开：对每个像素的邻域用二次多项式 f(x) ~ xᵀAx + bᵀx + c 近似',
        '位移估计：在两帧之间匹配多项式系数，求解位移 d = -½A⁻¹(b₂ - b₁)',
        '迭代精化：从金字塔顶层到底层逐层精化光流估计',
    ]
    for item in farneback_steps:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_heading('3.2.2 参数配置与意义', level=3)
    params_fb = [
        ['pyr_scale=0.5', '金字塔缩放比例', '0.5为标准金字塔（每层减半）'],
        ['levels=3', '金字塔层数', '层数越多，能检测的运动范围越大，但计算量增大'],
        ['winsize=15', '卷积窗口大小', '窗口越大对噪声越鲁棒，但会模糊运动边界'],
        ['iterations=3', '迭代次数', '每层金字塔的迭代优化次数'],
        ['poly_n=5', '多项式展开邻域', '多项式拟合的邻域大小，越大对噪声越鲁棒'],
        ['poly_sigma=1.1', '高斯标准差', '多项式展开中的高斯平滑标准差'],
    ]
    add_table_with_data(doc, ['参数', '含义', '说明'], params_fb)

    doc.add_heading('3.3 水线检测算法设计', level=2)
    doc.add_paragraph(
        '项目中水线检测的核心步骤（detect_waterline_in_search_roi方法）包括：'
    )

    doc.add_heading('3.3.1 预处理流程', level=3)
    steps = [
        ('1. ROI提取', '在船舶检测框底部附近划定搜索区域（高40像素）'),
        ('2. CLAHE增强', '局部对比度增强，改善水线边缘的可见度'),
        ('3. 高斯滤波', '5×5高斯核平滑，去除噪声'),
        ('4. Canny边缘检测', '阈值(20, 80)提取边缘（较低阈值提高敏感度）'),
        ('5. 形态学闭合', '3×3核连接断开的边缘线段'),
    ]
    for title, desc in steps:
        p = doc.add_paragraph()
        run = p.add_run(f'{title}：')
        run.bold = True
        p.add_run(desc)

    doc.add_heading('3.3.2 水平边缘投影', level=3)
    doc.add_paragraph(
        '通过水平投影（Horizontal Projection）定位水线位置：'
    )
    add_code_block(doc,
        'horizontal_projection = np.sum(edges, axis=1)  # 每行边缘像素总数\n'
        'kernel_smooth = np.ones(3) / 3\n'
        'smoothed_proj = np.convolve(horizontal_projection, kernel_smooth, mode="same")\n'
        'best_row_in_roi = np.argmax(smoothed_proj)  # 边缘最密集的行 = 水线',
        font_size=8
    )
    doc.add_paragraph(
        '水平投影的基本原理：水线是船舶与水面交界处，由于水面反射和船体灰度差异，'
        '该区域的边缘响应最强。通过统计ROI内每行的边缘像素总数，取最大值所在行即为水线位置。'
    )

    doc.add_heading('3.4 RANSAC直线拟合', level=2)
    doc.add_paragraph(
        '在检测到水线大致位置后，收集该行附近±5像素范围内的所有边缘点，'
        '使用RANSAC（Random Sample Consensus）拟合一条直线作为精确水线：'
    )
    add_code_block(doc,
        '# 收集边缘点\n'
        'edge_points = []\n'
        'for y in range(y_start, y_end):\n'
        '    for x in range(roi_width):\n'
        '        if edges[y, x] > 0:\n'
        '            edge_points.append([x, y])\n'
        '\n'
        '# RANSAC拟合直线\n'
        'points = np.array(edge_points, dtype=np.float32)\n'
        '[vx, vy, x0, y0] = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)',
        font_size=8
    )
    doc.add_paragraph(
        'cv2.fitLine使用M-estimator方法进行鲁棒直线拟合，对离群点具有较强的抗干扰能力。'
        '检测到直线后，检查斜率是否过大（|slope| > 0.3），若过于倾斜则强制使用水平线，'
        '因为实际水线在图像中应接近水平。'
    )

    doc.add_heading('3.5 时序一致性滤波', level=2)
    doc.add_paragraph(
        '为了防止单帧检测出现野值抖动，项目实现了一套时序滤波机制。'
        '该机制维护一个长度为10的历史水线位置队列，每帧检测结果加入队列，'
        '然后计算中位数作为参考。如果当前帧的水线位置偏离中位数超过15像素，'
        '则使用中位数替换当前值。'
    )
    add_code_block(doc,
        'def temporal_filter(self, current_line):\n'
        '    self.waterline_history.append(current_line)  # 队列最大长度10\n'
        '    if len(self.waterline_history) >= 5:\n'
        '        median_y = np.median([l[1] for l in valid_lines])\n'
        '        if abs(current_y - median_y) > 15:\n'
        '            return current_line[0], median_y, ...  # 替换为历史中位数\n'
        '    return current_line',
        font_size=8
    )
    doc.add_paragraph(
        '为什么选择中位数而非均值？中位数对极端离群值不敏感，如果某帧检测到明显错误的水线位置，'
        '均值会被严重拉偏，但中位数几乎不受影响。'
    )

    doc.add_heading('3.6 目标级EMA平滑滤波器（关键优化）', level=2)
    doc.add_paragraph(
        '在多目标跟踪场景中，不同船舶的水线位置差异很大。使用全局历史队列会导致数据污染'
        '（如A船的历史数据影响B船的当前检测）。因此项目引入了基于目标ID的独立平滑：'
    )

    add_code_block(doc,
        'class ShipEdgeExtractor:\n'
        '    def __init__(self):\n'
        '        self.ship_histories = {}  # 按ship_id独立维护\n'
        '    \n'
        '    def _apply_ema_filter(self, ship_id, current_y, alpha):\n'
        '        if ship_id not in self.ship_histories:\n'
        '            self.ship_histories[ship_id] = current_y\n'
        '            return current_y\n'
        '        \n'
        '        last_y = self.ship_histories[ship_id]\n'
        '        \n'
        '        # 离群值抑制：跳变>12像素时降低学习率\n'
        '        if abs(current_y - last_y) > 12:\n'
        '            alpha = alpha * 0.3  # 缓慢向新值靠拢\n'
        '        \n'
        '        smoothed_y = alpha * current_y + (1 - alpha) * last_y\n'
        '        self.ship_histories[ship_id] = smoothed_y\n'
        '        return smoothed_y',
        font_size=8
    )

    doc.add_paragraph(
        'EMA（Exponential Moving Average）公式：yₜ = α · xₜ + (1-α) · yₜ₋₁\n\n'
        'α的选择与距离相关：距离越远，水线波动越敏感，需要更强滤波：\n'
        '  • 距离 < 1000m：α = 0.25（快速跟踪）\n'
        '  • 距离 > 2000m：α = 0.12（中等平滑）\n'
        '  • 距离 > 3000m：α = 0.08（强滤波）\n'
        '  • 距离 > 4000m：α = 0.05（极强滤波）\n\n'
        '这种距离自适应设计非常精妙：远距离目标在图像中占像素少，'
        '噪声引起的抖动在归一化后更大，因此需要更强的时序平滑。'
    )

    doc.add_heading('3.7 水线搜索ROI策略', level=2)
    doc.add_paragraph(
        '水线搜索ROI的设计基于一个关键观察：水线与船舶检测框底部非常接近。'
        '具体来说，搜索区域从检测框底部向上20像素、向下20像素（共40像素高），'
        '水平方向在检测框左右各扩展10像素。'
    )
    add_code_block(doc,
        '# 搜索区域：检测框底部附近\n'
        'roi_y1 = max(0, y2 - 20)      # 从框底部向上20像素\n'
        'roi_y2 = min(H, y2 + 20)      # 向下20像素\n'
        'roi_x1 = max(0, x1 - 10)      # 水平扩展10像素\n'
        'roi_x2 = min(W, x2 + 10)',
        font_size=9
    )
    doc.add_paragraph(
        '这样设计的好处：① 大幅减小搜索空间，提高检测速度和准确率；'
        '② 避免远处干扰物（如浪花、浮标）的误检；'
        '③ 即使船舶检测框有少量误差，40像素的搜索范围也能覆盖真实水线位置。'
    )

    doc.add_heading('3.8 面试高频问题', level=2)
    qa_of = [
        ('为什么使用Farneback稠密光流而非Lucas-Kanade稀疏光流？',
         '稠密光流能给出每个像素的运动向量，而稀疏光流只能跟踪选定的角点。'
         '在水线检测场景中，我们需要分析整个ROI区域中的运动模式，稀疏点可能漏掉关键的水线变化信息。'
         '但稠密光流计算量大，因此项目中光流法默认禁用，需要时由用户开启。'),
        ('光流法在此项目中的确切作用是什么？',
         '注意：本项目中光流法并非核心依赖。实际的水线检测主要基于边缘检测+水平投影+'
         'RANSAC拟合。光流法作为可选的增强手段：① 相邻帧的光流信息可用于验证水线位置的'
         '运动一致性；② 帧间运动估计可用于预测下一帧水线位置。在实际代码中，'
         '光流法的compute_optical_flow方法虽已实现但并非必要调用。'),
        ('为什么水线搜索ROI只有40像素高？',
         '这是基于船舶几何约束的优化。在监控场景下，水线一定位于船体底部附近。'
         '40像素（向上20+向下20）在大多数情况下足以覆盖水线位置。如果搜索区域过大，'
         '容易引入水面波浪、反光等噪声干扰。若船舶检测框精度足够，甚至可以进一步缩小。'),
        ('离群值抑制为什么选择12像素作为阈值？',
         '12像素约对应3km距离下0.5-1m的实际高度变化，大于正常波浪引起的波动范围。'
         '这是一个经验值，经过实际视频测试验证。具体值可通过配置文件调整。'),
    ]
    for q, a in qa_of:
        p = doc.add_paragraph()
        run = p.add_run(f'Q: {q}')
        run.bold = True
        doc.add_paragraph(f'A: {a}')

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第四章：图像增强
    # ════════════════════════════════════════════════
    doc.add_heading('四、图像增强模块（image_enhancement.py）', level=1)

    doc.add_heading('4.1 暗通道先验去雾', level=2)
    doc.add_heading('4.1.1 算法原理', level=3)
    doc.add_paragraph(
        '暗通道先验（Dark Channel Prior, DCP）是何恺明等人2009年提出的经典去雾算法，'
        '基于对大量户外无雾图像的统计观察：在无雾图像的绝大多数非天空区域中，'
        '至少有一个颜色通道的强度值很低且趋近于零。'
    )
    doc.add_paragraph('核心公式：')
    add_code_block(doc,
        '暗通道定义：J_dark(x) = min_{c∈{r,g,b}} min_{y∈Ω(x)} J_c(y) → 0\n\n'
        '大气散射模型：I(x) = J(x)·t(x) + A·(1-t(x))\n'
        '其中：I为有雾图像，J为无雾图像，t为透射率，A为大气光值\n\n'
        '透射率估计：t̃(x) = 1 - ω·min_c(min_{y∈Ω(x)} I_c(y)/A_c)\n'
        '其中ω为去雾强度参数（0-1），控制去雾程度',
        font_size=9
    )

    doc.add_heading('4.1.2 引导滤波精化', level=3)
    doc.add_paragraph(
        '暗通道先验估计的透射率图存在块状效应（因为最小滤波操作），需要精细化处理。'
        '项目实现了引导滤波（Guided Filter）来精化透射率图，同时保留边缘。'
        '引导滤波是一种边缘保持的平滑滤波器，其假设输出q与引导图I之间存在局部线性关系：'
    )
    add_code_block(doc,
        'def _guided_filter(self, I, p, r, eps):\n'
        '    # I: 引导图像（灰度图）, p: 待滤波图像（透射率）\n'
        '    # r: 窗口半径, eps: 规整化参数\n'
        '    m_I = cv2.boxFilter(I, cv2.CV_64F, (r, r))\n'
        '    m_p = cv2.boxFilter(p, cv2.CV_64F, (r, r))\n'
        '    m_Ip = cv2.boxFilter(I * p, cv2.CV_64F, (r, r))\n'
        '    cov_Ip = m_Ip - m_I * m_p\n'
        '    m_II = cv2.boxFilter(I * I, cv2.CV_64F, (r, r))\n'
        '    var_I = m_II - m_I * m_I\n'
        '    a = cov_Ip / (var_I + eps)\n'
        '    b = m_p - a * m_I\n'
        '    m_a = cv2.boxFilter(a, cv2.CV_64F, (r, r))\n'
        '    m_b = cv2.boxFilter(b, cv2.CV_64F, (r, r))\n'
        '    return m_a * I + m_b',
        font_size=8
    )
    doc.add_paragraph(
        '引导滤波的优势：① 计算复杂度为O(N)（与窗口大小无关），适合实时处理；'
        '② 具有边缘保持特性，不会模糊物体的边界；'
        '③ 不会产生梯度反转伪影（相比双边滤波）。'
    )

    doc.add_heading('4.1.3 跨帧EMA平滑大气光值', level=3)
    doc.add_paragraph(
        '项目实现了一个重要优化：对大气光值A进行跨帧指数移动平均平滑，防止画面闪烁。'
    )
    add_code_block(doc,
        '# 跨帧 EMA 平滑大气光值\n'
        'if self._last_a is None:\n'
        '    self._last_a = curr_a\n'
        'else:\n'
        '    self._last_a = 0.1 * curr_a + 0.9 * self._last_a',
        font_size=9
    )
    doc.add_paragraph(
        '大气光值A在连续帧之间应缓慢变化。如果每帧独立计算，噪声会导致A值抖动，'
        '表现为去雾后的画面亮度闪烁。权重0.1确保了快速适应场景变化（如云影移动），'
        '同时抑制了高频抖动。'
    )

    doc.add_heading('4.2 CLAHE对比度增强', level=2)
    doc.add_paragraph(
        'CLAHE（Contrast Limited Adaptive Histogram Equalization，限制对比度自适应直方图均衡化）'
        '是标准直方图均衡化的改进版本。'
    )
    doc.add_paragraph('与全局直方图均衡化的区别：')
    clahe_points = [
        '全局直方图均衡化（HE）：对整幅图像使用同一个变换函数，可能过度增强噪声、丢失细节',
        '自适应直方图均衡化（AHE）：将图像分为若干小块（8×8网格），每块独立进行均衡化',
        'CLAHE改进：对每个块的直方图进行裁剪（clip_limit=2.0），限制对比度放大幅度，防止噪声放大',
    ]
    for item in clahe_points:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_paragraph(
        '在彩色图像上，CLAHE应用于Lab色彩空间的L通道（亮度），'
        '这样可以避免色彩失真。'
    )

    doc.add_heading('4.3 去噪算法', level=2)
    denoise_methods = [
        ['高斯滤波', 'GaussianBlur', '最简单，均匀平滑，但会模糊边缘', '核大小5'],
        ['双边滤波', 'bilateralFilter', '保边去噪，同时考虑空间距离和颜色差异', 'd=9, σ=75'],
        ['非局部均值', 'fastNlMeansDenoising', '利用图像自相似性，NR效果最好但最慢', 'h=10, 窗口7×7'],
    ]
    add_table_with_data(doc, ['方法', 'OpenCV函数', '特点', '典型参数'], denoise_methods)
    doc.add_paragraph(
        '双边滤波在项目中最为常用，因为它在去噪的同时能保留边缘，'
        '这对后续的Canny边缘检测和水线定位非常重要。'
    )

    doc.add_heading('4.4 锐化增强', level=2)
    sharpen_methods = [
        ['Laplacian锐化', '使用拉普拉斯核 [0 -1 0; -1 5 -1; 0 -1 0]', '增强所有高频细节'],
        ['高提升滤波', '使用核 [-1 -1 -1; -1 9 -1; -1 -1 -1]', '更强的锐化效果'],
        ['反锐化掩模', '原图 - 高斯模糊 × amount', '最自然，默认方法'],
    ]
    add_table_with_data(doc, ['方法', '原理', '特点'], sharpen_methods)
    doc.add_paragraph(
        '默认使用反锐化掩模（Unsharp Mask），σ=0.5, amount=0.5，效果最自然。'
    )

    doc.add_heading('4.5 面试高频问题', level=2)
    qa_ie = [
        ('暗通道先验为什么对天空区域会失效？',
         '暗通道先验的假设是"无雾图像中至少一个颜色通道强度很低"，但天空区域不满足这个假设'
         '（天空是明亮的，所有通道值都很高）。因此算法默认对天空区域进行特殊处理：'
         '通过引导滤波平滑透射率并加上下限约束（t₀=0.1），避免天空区域过度增强导致色彩失真。'),
        ('项目中图像增强为何默认禁用？',
         '因为增强算法引入的计算延迟与精度增益并不总是成正比。在良好光照条件下，'
         '原始图像已能满足检测需求。仅在恶劣天气（雾、雨、低照度）时建议开启。'
         '这种设计体现了工程实用性思维——不是功能越多越好，而是在需要时才启用。'),
        ('双通道处理策略解决了什么实际问题？',
         '解决了"显示效果好"与"检测精度高"之间的矛盾。AI检测需要的是一种稳定、噪声低的图像，'
         '而用户希望看到对比鲜明、细节锐利的画面。双通道使两者兼顾，互不影响。'),
    ]
    for q, a in qa_ie:
        p = doc.add_paragraph()
        run = p.add_run(f'Q: {q}')
        run.bold = True
        doc.add_paragraph(f'A: {a}')

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第五章：高度计算与误差改正
    # ════════════════════════════════════════════════
    doc.add_heading('五、高度计算与误差改正', level=1)

    doc.add_heading('5.1 单目视觉测高原理', level=2)
    doc.add_paragraph(
        '本项目使用单目视觉结合激光测距实现船舶高度测量。'
        '单目相机无法直接获取深度信息，因此需要激光测距仪提供距离D作为已知量。'
    )

    doc.add_heading('5.2 三角测高公式推导', level=2)
    doc.add_paragraph('核心公式推导过程：')
    add_code_block(doc,
        '已知量：\n'
        '  f_y  : 像素焦距（由物理焦距f_mm和传感器尺寸推导）\n'
        '  c_y  : 光心y坐标（一般为图像高度的一半）\n'
        '  tilt_deg : 相机俯仰角（由OCR提取）\n'
        '  D    : 激光测距距离（米）\n'
        '  y_water : 水线在图像中的y坐标（像素）\n'
        '  y_top   : 船顶在图像中的y坐标（像素）\n\n'
        '第一步：计算像素点到光轴的夹角\n'
        '  dθ_water = arctan((y_water - c_y) / f_y)\n'
        '  dθ_top   = arctan((y_top - c_y) / f_y)\n\n'
        '第二步：考虑相机俯仰角后的实际夹角\n'
        '  θ_water = tilt_rad + dθ_water\n'
        '  θ_top   = tilt_rad + dθ_top\n\n'
        '第三步：三角测高\n'
        '  h_water = D × tan(θ_water)\n'
        '  h_top   = D × tan(θ_top)\n'
        '  ship_height = |h_top - h_water|',
        font_size=9
    )
    doc.add_paragraph('对应代码实现：')
    add_code_block(doc,
        'delta_theta_water = math.atan((ship_y_water - c_y) / f_y)\n'
        'delta_theta_top = math.atan((ship_y_top - c_y) / f_y)\n'
        'h_water = final_distance * math.tan(tilt_rad + delta_theta_water)\n'
        'h_top = final_distance * math.tan(tilt_rad + delta_theta_top)\n'
        'raw_height = abs(h_top - h_water)',
        font_size=9
    )

    doc.add_paragraph(
        '公式的几何意义：相机俯仰角tilt_degs使得图像平面不再是垂直的，'
        '因此直接将像素高度转换为角度需要加上俯仰角偏移。'
        '最终高度是船顶与水面到相机的高度差。'
    )

    doc.add_heading('5.3 相机参数解析', level=2)
    doc.add_paragraph(
        '项目中相机参数的来源有两个渠道：'
    )
    param_sources = [
        ('OCR自动提取', '从监控画面OSD区域自动识别焦距、变焦倍率、云台角度等参数'),
        ('手动输入', '用户可手动输入焦距、视场角、俯仰角等参数，覆盖OCR识别结果'),
    ]
    for title, desc in param_sources:
        p = doc.add_paragraph()
        run = p.add_run(f'• {title}：')
        run.bold = True
        p.add_run(desc)

    doc.add_paragraph('内参矩阵计算（FOV推导法）：')
    add_code_block(doc,
        '# 方法1：利用视场角FOV计算像素焦距\n'
        'fov_rad = math.radians(fov_deg)\n'
        'f_y = W_img / (2 * math.tan(fov_rad / 2))\n\n'
        '# 方法2：利用物理焦距f_mm和传感器宽度计算\n'
        's = W_sensor / W_img  # 像元尺寸\n'
        'f_y = f_mm / s',
        font_size=9
    )

    doc.add_heading('5.4 误差改正体系', level=2)
    doc.add_paragraph(
        '系统只保留**两项参与测高改正**的误差改正，按处理顺序排列：'
    )
    errors = [
        ['边缘误差 e1', '（分割 + 光流精化）', '轮廓检测 / 光流精化上下边缘', '±2%'],
        ['船舶姿态误差 e2', 'ShipAttitudeErrorCorrector', 'ORB特征匹配计算旋转矩阵', '±5%'],
        ['随机误差', 'RandomErrorCorrector', '移动平均/指数加权滤波', '±1%'],
    ]
    add_table_with_data(doc, ['误差类型', '改正器', '核心技术', '影响幅度'], errors)
    doc.add_paragraph(
        '注：相机倾角（透视）与镜头畸变两项已整体移除 —— 二者的实现都依赖'
        '写死的经验常数，没有标定依据，保留只会给测高结果引入来源不明的'
        '系统偏差。终式相应简化为 H = (h + e1 + e2) · d / f。'
    )

    doc.add_heading('5.5 船舶姿态误差改正（ORB特征匹配）', level=2)
    doc.add_paragraph(
        '这是项目中最具创新性的部分。传统方法使用固定的姿态角参数进行改正，'
        '而本项目通过分析连续帧之间的图像特征变化，动态估计船舶姿态。'
    )

    doc.add_heading('5.5.1 ORB特征检测', level=3)
    doc.add_paragraph(
        'ORB（Oriented FAST and Rotated BRIEF）是一种高效的特征检测与描述算法，'
        '兼具旋转不变性和噪声鲁棒性。与SIFT/SURF相比，ORB计算速度快一个数量级，'
        '适合实时处理。'
    )
    add_code_block(doc,
        'orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8)\n'
        'keypoints, desc = orb.detectAndCompute(gray, None)',
        font_size=9
    )

    doc.add_heading('5.5.2 FLANN特征匹配', level=3)
    add_code_block(doc,
        '# FLANN匹配器配置（适用于ORB二进制描述子）\n'
        'FLANN_INDEX_LSH = 6\n'
        'index_params = dict(algorithm=FLANN_INDEX_LSH,\n'
        '                    table_number=6, key_size=12,\n'
        '                    multi_probe_level=1)\n'
        'search_params = dict(checks=50)\n'
        'flann = cv2.FlannBasedMatcher(index_params, search_params)\n'
        'matches = flann.knnMatch(desc1, desc2, k=2)\n\n'
        '# Lowe阈值筛选\n'
        'good_matches = []\n'
        'for m in matches:\n'
        '    if len(m) == 2 and m[0].distance < m[1].distance * 0.75:\n'
        '        good_matches.append(m[0])',
        font_size=8
    )

    doc.add_heading('5.5.3 姿态角计算', level=3)
    doc.add_paragraph(
        '利用参考帧和当前帧之间的特征匹配点对，通过以下步骤计算姿态角：'
    )
    attitude_steps = [
        '从匹配点对计算单应矩阵H（使用RANSAC鲁棒估计）',
        '从H矩阵分解出旋转矩阵R',
        '从R矩阵提取欧拉角：pitch（俯仰）、roll（横滚）、yaw（偏航）',
        '将各姿态角代入旋转公式计算高度改正量',
    ]
    for i, step in enumerate(attitude_steps):
        doc.add_paragraph(f'{i+1}. {step}')

    doc.add_paragraph('旋转矩阵构建：')
    add_code_block(doc,
        'R = Rz(yaw) @ Ry(pitch) @ Rx(roll)\n\n'
        '改正公式（专利F2.5）：\n'
        'P_world = K⁻¹ |R t| P_pixel\n\n'
        '高度改正量综合：\n'
        'pitch_correction = H × sin(pitch) × |camera_coords[0]|\n'
        'roll_correction = H × (1 - cos(roll)) × 0.2\n'
        'yaw_correction = H × sin(yaw) × 0.1\n\n'
        '最终高度 = 原始高度 - Σ(corrections) × perspective_factor',
        font_size=9
    )

    doc.add_heading('5.5.4 参考帧动态更新策略', level=3)
    doc.add_paragraph(
        '项目中实现了一套智能的参考帧更新策略：'
    )
    add_code_block(doc,
        'def _update_best_reference_frame(self):\n'
        '    # 策略1：优先选择距离 > 1km 的帧\n'
        '    far_candidates = [c for c in candidates if c[0] > 1000]\n'
        '    if far_candidates:\n'
        '        best = max(far_candidates, key=lambda x: x[0])\n'
        '    else:\n'
        '        # 策略2：没有>1km的帧，选择最远的\n'
        '        best = max(candidates, key=lambda x: x[0])',
        font_size=9
    )
    doc.add_paragraph(
        '为什么选择远距离作为参考帧？远距离目标在画面中较小，透视变形小，'
        '更适合作为姿态估计的基准。近距离目标透视变形大，特征匹配误差也大。'
    )

    doc.add_heading('5.6 面试高频问题', level=2)
    qa_h = [
        ('单目测高的精度能达到多少？',
         '理论上，在精确标定相机参数和激光测距的条件下，'
         '综合误差可控制在3-5%以内。实际精度受多种因素影响：① 相机标定精度；'
         '② 激光测距精度；③ 水线定位精度（主要误差源）；④ 大气折射等环境因素。'),
        ('为什么不使用双目视觉？',
         '双目视觉需要两个相机之间的精确基线距和同步，硬件成本高、安装复杂。'
         '单目+激光的方案成本低、安装简单，且激光测距精度（厘米级）远高于双目视觉的深度估计精度。'),
        ('三角测高公式的前提假设是什么？',
         '① 假设水面为水平面（忽略波浪影响）；'
         '② 假设船舶和水面在同一垂直平面内（忽略偏航角影响）；'
         '③ 假设激光测距距离D为相机到船舶的直线距离。'
         '这些假设在实际场景中并不完全满足，因此需要误差改正模块进行补偿。'),
        ('像素焦距f_y的物理意义是什么？',
         '像素焦距 = 物理焦距 / 像元尺寸。f_y表示物体在图像中"每米对应多少像素"，'
         '实际是焦距（mm）和传感器参数的综合表达能力。f_y越大，相同距离的物体在图像中越高。'),
        ('姿态误差改正中为什么使用ORB而非SIFT？',
         'ORB是开源免费的（SIFT有专利），计算速度是SIFT的10倍以上，且二进制描述子匹配更快。'
         '在项目验证中，ORB在监控场景下的特征匹配质量已能满足姿态估计需求。'),
    ]
    for q, a in qa_h:
        p = doc.add_paragraph()
        run = p.add_run(f'Q: {q}')
        run.bold = True
        doc.add_paragraph(f'A: {a}')

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第六章：OCR参数识别
    # ════════════════════════════════════════════════
    doc.add_heading('六、OCR参数识别模块', level=1)

    doc.add_heading('6.1 OSD参数OCR识别', level=2)
    doc.add_paragraph(
        '监控摄像头通常在画面中叠加OSD信息，包含变焦倍率、焦距、云台角度等关键参数。'
        '项目通过OCR技术自动提取这些参数，用于高度计算。'
    )

    doc.add_heading('6.2 RapidOCR后端', level=2)
    doc.add_paragraph(
        '项目使用RapidOCR作为OCR引擎，相比PaddleOCR，RapidOCR具有：'
    )
    rapid_ocr = [
        '轻量级：模型小，推理速度快',
        '部署简单：无需安装PaddlePaddle深度学习框架',
        'ONNX推理：使用ONNX Runtime，跨平台兼容性好',
        '中英文识别：基于PP-OCRv4的中英文识别模型',
    ]
    for item in rapid_ocr:
        doc.add_paragraph(item, style='List Bullet')

    doc.add_heading('6.3 正则表达式参数提取', level=2)
    doc.add_paragraph(
        'OCR识别出文本后，通过正则表达式从文本中提取数值参数：'
    )
    add_code_block(doc,
        '# 示例：提取角度信息\n'
        'pattern = r"(\\d+\\.?\\d*)[°度]"  # 匹配 "329.28°" 或 "5.53度"\n\n'
        '# 示例：提取焦距信息\n'
        'pattern = r"f[=:：]?(\\d+\\.?\\d*)\\s*mm"  # 匹配 "f=11.0mm"\n\n'
        '# 示例：提取变焦倍率\n'
        'pattern = r"(\\d+\\.?\\d*)[×xX]"  # 匹配 "20×"',
        font_size=9
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第七章：AIS距离计算
    # ════════════════════════════════════════════════
    doc.add_heading('七、AIS距离计算模块', level=1)

    doc.add_heading('7.1 Haversine球面距离公式', level=2)
    doc.add_paragraph(
        'AIS（船舶自动识别系统）数据包含船舶的经纬度坐标。'
        '项目使用Haversine公式计算船舶到岸基相机的球面距离：'
    )
    add_code_block(doc,
        'def haversine(lat1, lon1, lat2, lon2):\n'
        '    R = 6371000  # 地球平均半径（米）\n'
        '    phi1, phi2 = math.radians(lat1), math.radians(lat2)\n'
        '    delta_phi = math.radians(lat2 - lat1)\n'
        '    delta_lambda = math.radians(lon2 - lon1)\n'
        '    \n'
        '    a = (math.sin(delta_phi/2)**2 +\n'
        '         math.cos(phi1) * math.cos(phi2) *\n'
        '         math.sin(delta_lambda/2)**2)\n'
        '    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))\n'
        '    return R * c',
        font_size=9
    )

    doc.add_heading('7.2 时间插值算法', level=2)
    doc.add_paragraph(
        'AIS数据并非连续发送，两个数据点之间可能间隔数秒到数分钟。'
        '当需要获取特定时刻的船舶位置时，使用时间线性插值算法。'
        '同时实现了外推逻辑，在数据时间前/后一定范围内（默认5分钟）可进行速度外推：'
    )
    add_code_block(doc,
        '# 时间线性插值\n'
        'ratio = (target_time - t_before) / (t_after - t_before)\n'
        'lat_interp = lat_before + ratio * (lat_after - lat_before)\n'
        'lon_interp = lon_before + ratio * (lon_after - lon_before)\n\n'
        '# 外推（超出末位点5分钟内）\n'
        'ratio = diff_ms / dt\n'
        'lat_extrap = p2_lat + ratio * (p2_lat - p1_lat)\n'
        'lon_extrap = p2_lon + ratio * (p2_lon - p1_lon)',
        font_size=9
    )

    doc.add_page_break()

    # ════════════════════════════════════════════════
    # 第八章：常见面试问题
    # ════════════════════════════════════════════════
    doc.add_heading('八、常见面试问题与回答思路', level=1)

    general_qa = [
        ('这个项目的创新点是什么？',
         '①双通道图像处理策略：AI检测通道和视觉显示通道分离，兼顾检测精度和显示效果；'
         '②目标级EMA滤波器：针对多目标场景设计独立平滑，避免数据污染；'
         '③ORB特征匹配动态姿态估计：从图像特征动态计算船舶姿态，替代固定参数改正；'
         '④距离自适应平滑：水线滤波强度随距离动态调整。'),
        ('项目中最大的技术难点是什么？',
         '水线精确定位。水面波浪反光、船舶阴影、光照变化都会干扰边缘检测。'
         '解决方案是组合策略：CLAHE增强→Canny边缘检测→水平投影→RANSAC拟合→时序滤波，'
         '多步处理逐步提高定位精度。'),
        ('如何处理多目标检测？',
         '通过本地IOU追踪器为每个检测目标分配唯一ID（ship_id/track_id），'
         '每个目标独立维护水线历史队列和EMA滤波器。'
         '绘制时使用HSV色轮为不同目标分配不同颜色。'),
        ('系统在恶劣天气（大雾、暴雨）下的表现？',
         '① 大雾：暗通道先验去雾（DCP）可有效恢复图像对比度；'
         '② 低照度：CLAHE可提升局部对比度；'
         '③ 暴雨水花：非局部均值去噪（NLM）可抑制雨水噪声；'
         '④ 但极端恶劣条件下检测精度仍会下降，这是物理限制。'),
        ('激光测距的误差如何处理？',
         '项目设置了多级距离获取优先级（手动指定→手动参数→OCR→固定值），'
         '并在误差改正模块中建立了激光测距误差模型：系统误差1% + 随机误差0.5%，'
         '同时考虑距离相关性（距离越远误差越大）。'),
        ('YOLO模型是如何训练和优化的？',
         '使用YOLO11n预训练模型，在自建船舶数据集上微调（100epochs，batch=16）。'
         '数据增强包括：HSV扰动、旋转（±10°）、平移、缩放、翻转等。'
         '导出为ONNX格式用于推理部署。'),
        ('如何保证系统的实时性？',
         '①YOLO11n轻量模型（推理<50ms/帧）；②图像增强默认禁用，按需开启；'
         '③超分辨率使用高效率的双三次插值；'
         '④OCR在初始化时进行深度热身（dummy warmup），后续使用零延迟；'
         '⑤可选FP16半精度推理加速。'),
        ('这个项目与现有的船舶测高方案相比有什么优势？',
         '①非接触式测量，无需登船；②利用现有监控设施，无需额外硬件（除激光测距仪）；'
         '③全自动化流程，无需人工干预；④多源误差改正体系，精度有保障；'
         '⑤支持历史视频回放分析。'),
    ]
    for q, a in general_qa:
        p = doc.add_paragraph()
        run = p.add_run(f'Q: {q}')
        run.bold = True
        doc.add_paragraph(f'A: {a}')

    # ─── 保存文档 ───
    #
    # 输出路径：命令行 `--output` 优先；否则写到仓库的 `docs/` 下。
    #
    # 原实现写死了 `D:\桌面\【薛琪琪】个人材料\...` 这类**他人机器上的绝对路径**，
    # 在任何别的机器上都直接报错，而且把本机目录结构写进了代码。
    output_path = os.path.join(
        _project_root(), 'docs', '船舶高度测量系统-技术实现方案详解.docx')
    for i, arg in enumerate(sys.argv):
        if arg == '--output' and i + 1 < len(sys.argv):
            output_path = sys.argv[i + 1]
            break
        if arg.startswith('--output='):
            output_path = arg.split('=', 1)[1]
            break

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    doc.save(output_path)
    print(f'文档已保存到: {output_path}')
    return output_path


def _project_root() -> str:
    """仓库根目录（本文件在 tools/ 下，往上两级）"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


if __name__ == '__main__':
    create_document()
