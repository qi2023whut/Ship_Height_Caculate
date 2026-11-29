# Core/correction/__init__.py
"""
误差改正模块

功能：
1. 边缘误差改正 e1（交底书 F1，配合 Core/segmentation/）
2. 船舶姿态 + 透视误差改正 e2（交底书 F2，ORB → KNN 比率测试 → 本质矩阵 → SVD → R,t）
3. 随机误差改正（移动平均滤波）
4. 环境误差与系统误差评估（只做不确定度评估与界面展示，**不参与测高改正**）
5. 终式汇总：H = (h + e1 + e2) · d / f

> **相机倾角（透视）与镜头畸变已整体移除**：
> 两者的实现都依赖写死的经验常数（倾角 -0.3°/-0.2°/-0.1°，畸变 k1=-0.02、p1=-0.005），
> 与实际相机标定无关，保留只会给高度引入一个来源不明的系统偏差。
> 终式因此简化为两项改正：边缘 e1 + 姿态 e2。
"""
from .base import ErrorType, ErrorModel
from .attitude import ShipAttitudeErrorCorrector
from .environment import EnvironmentalErrorCorrector
from .random_error import RandomErrorCorrector
from .systematic import SystematicErrorCorrector
from .height_corrector import HeightErrorCorrector, correct_height_measurement

__all__ = [
    'ErrorType',
    'ErrorModel',
    'ShipAttitudeErrorCorrector',
    'RandomErrorCorrector',
    'EnvironmentalErrorCorrector',
    'SystematicErrorCorrector',
    'HeightErrorCorrector',
    'correct_height_measurement',
]
