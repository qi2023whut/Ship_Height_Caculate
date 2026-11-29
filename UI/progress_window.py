import os
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel, QProgressBar, QGraphicsDropShadowEffect

from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QFont, QColor, QPalette

from UI.style import DARK, FONT_STACK

class ProgressWindow(QWidget):
    """
    智测千帆 - 系统启动进度窗口 (高级美化版)
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("智测千帆 正在启动...")
        
        # 1. 窗口属性设置
        # 无边框、始终置顶
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground) # 支持半透明/圆角
        self.setFixedSize(640, 320) # 优化窗口尺寸，放大显示

        
        # 2. 核心容器（用于应用圆角和阴影）
        self.container = QWidget(self)
        self.container.setGeometry(10, 10, 620, 300)

        self.container.setObjectName("container")
        
        # 应用高级阴影
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(20)
        shadow.setColor(QColor(0, 0, 0, 80))
        shadow.setOffset(0, 5)
        self.container.setGraphicsEffect(shadow)

        # 获取背景图片路径
        from Core.utils.app_paths import get_resource_root
        bg_path = os.path.join(get_resource_root(), "assets", "splash_bg.png").replace('\\', '/')

        # 3. 样式表 (应用动态背景图)
        # 启动画面自带的深色主题（独立于主窗口样式表）
        self.container.setStyleSheet(f"""
            #container {{
                background-color: {DARK['window']};
                border-image: url({bg_path}) 0 0 0 0 stretch stretch;
            }}
            QLabel {{
                border: none;
                background-color: transparent;
            }}
        """)


        # 4. 布局
        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(40, 30, 40, 30)
        layout.setSpacing(10)

        # --- 品牌标题区 ---
        # "智测千帆" 品牌名
        self.brand_label = QLabel("智测千帆")
        brand_font = QFont(FONT_STACK.split(",")[0].strip('"'), 24, QFont.Bold)
        self.brand_label.setFont(brand_font)
        self.brand_label.setAlignment(Qt.AlignCenter)
        self.brand_label.setStyleSheet(f"color: {DARK['text']};")
        
        # 给标题添加文字阴影以提升在复杂背景上的可读性
        shadow_brand = QGraphicsDropShadowEffect(self)
        shadow_brand.setBlurRadius(8)
        shadow_brand.setColor(QColor(0, 0, 0, 180))
        shadow_brand.setOffset(1, 2)
        self.brand_label.setGraphicsEffect(shadow_brand)
        
        layout.addWidget(self.brand_label)


        # 软件全称 (副标题)
        self.title_label = QLabel("基于视觉感知的船舶水上高度测量软件")
        self.title_label.setWordWrap(True) # 允许折行，防止溢出被切断
        title_font = QFont(FONT_STACK.split(",")[0].strip('"'), 11, QFont.Weight(50))
        self.title_label.setFont(title_font)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet(f"color: {DARK['text_secondary']}; margin-bottom: 5px;")
        
        shadow_title = QGraphicsDropShadowEffect(self)
        shadow_title.setBlurRadius(5)
        shadow_title.setColor(QColor(0, 0, 0, 150))
        shadow_title.setOffset(1, 1)
        self.title_label.setGraphicsEffect(shadow_title)
        
        layout.addWidget(self.title_label)


        layout.addStretch()

        # --- 状态与进度条 ---
        # 状态描述
        self.status_label = QLabel("系统核心引擎初始化中...")
        status_font = QFont(FONT_STACK.split(",")[0].strip('"'), 10)
        self.status_label.setFont(status_font)
        self.status_label.setStyleSheet(f"color: {DARK['text_secondary']};")
        layout.addWidget(self.status_label)


        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(8)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet(f"""
            QProgressBar {{
                background-color: {DARK['separator']};
                border: none;
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background-color: {DARK['accent']};
                border-radius: 3px;
            }}
        """)
        layout.addWidget(self.progress_bar)

        # 5. 居中屏幕
        self._center_on_screen()

    def _center_on_screen(self):
        from PyQt5.QtWidgets import QDesktopWidget
        qr = self.frameGeometry()
        cp = QDesktopWidget().availableGeometry().center()
        qr.moveCenter(cp)
        self.move(qr.topLeft())

    def update_status(self, progress, text=None):
        """更新进度和文本"""
        self.progress_bar.setValue(progress)
        if text:
            # 简化状态文字，避免过长
            clean_text = text.replace("正在", "").replace("...", "")
            self.status_label.setText(f"Loading: {clean_text}")
        
        from PyQt5.QtWidgets import QApplication
        QApplication.processEvents()
