# Core/correction/base.py
"""
误差改正的公共基础类型

本模块提供两类公共类型：

1. :class:`ErrorType` —— 误差类型的**公开枚举**，
   是"可开关的两类误差"的规范命名（随机 / 船舶姿态）。
   它随 ``Core.correction`` 包一起导出（``from Core.correction import ErrorType``），
   供界面、配置与日志按统一名称索引各误差项。

   注意：本项目特有的"**边缘改正 e1**"（轮廓检测 + 光流水线精化上下边缘）
   不在这个枚举里——它是测高链路里独立于"设备误差模型"的一项，
   在 HeightErrorCorrector 上以 ``enable_edge`` 开关控制。

   相机倾角（透视）与镜头畸变已按工程要求整体移除：
   两者的实现都依赖写死的经验常数，没有标定依据，
   保留只会给高度引入来源不明的系统偏差。

2. :class:`ErrorModel` —— 单个误差模型的描述数据类，
   记录误差名称、说明、幅度、改正因子、是否启用与不确定度。
   姿态微调等"写死的经验模型"都用它来表达。
"""
from dataclasses import dataclass
from enum import Enum


class ErrorType(Enum):
    """误差类型枚举（公开 API）"""
    RANDOM = "random"              # 随机误差
    SHIP_ATTITUDE = "ship_attitude" # 船舶姿态误差


@dataclass
class ErrorModel:
    """误差模型数据类"""
    name: str
    description: str
    magnitude: float  # 误差幅度
    correction_factor: float  # 改正因子
    enabled: bool = True
    uncertainty: float = 0.0  # 不确定度
