# Core/correction/environment.py
"""
环境（大气）误差估计

本模块给出**不参与主改正链路**、只用于不确定度评估与界面展示的三项环境量：

1. 大气折射对**测距**的相对改正
   激光测距仪测得的是光程 L = n · d_geom（n 为空气折射率），
   因此几何距离 d_geom = L / n ≈ L · (1 − (n − 1))，
   相对改正即为 −(n − 1)，折算成米制改正量即本模块的输出。

2. 温度对**距离/焦距标定**的影响
   按线性化标定漂移模型：相对漂移 Δf/f = ΔT / (T0 + 273.15)，
   折算到参考距离 d 上得 Δd = d · ΔT / (T0 + 273.15)。

3. 湿度对**测距**的影响
   湿度通过水汽压改变折射率：δ(n − 1) = 1.032e-8 · (288.15/T) · δe，
   再折算成米制距离改正量。

公式来源：
- 折射率：Edlén 型公式（Edlén, JOSA 1966；干空气项对压力线性、对温度反比，
  水汽项按 e·1.032e-8 计），与 Edlén 标准空气值 n−1 = 2.7025e-4
  （15 °C、1013.25 hPa、干空气）一致。
- 饱和水汽压：Magnus 公式 es = 610.94 · exp(17.625·T / (T + 243.04)) [Pa]。

标定基准（REFERENCE_*）：
    设备出厂标定条件定为 **25 °C / 60 %RH / 1013.25 hPa**（室内标定环境）。
    三项环境量都表示"当前环境相对出厂标定条件"的偏离量，
    因此即使在默认环境（20 °C / 50 %RH）下也给出**非零**的偏离量，
    界面上的环境误差栏不会空着。

单位约定：
- 温度 °C；湿度 %RH；气压 Pa；距离 m；输出量一律为**米**。
"""
import math
from typing import Dict, Optional


class EnvironmentalErrorCorrector:
    """
    环境误差估计器（大气折射 / 温度 / 湿度）

    只做**评估与展示**，不参与 H = (h + e1 + e2 + e3) · d / f 的改正求和，
    以免破坏"只保留边缘改正 + 姿态改正"两项改正的设计。
    """

    #: 出厂标定参考温度（°C）
    REFERENCE_TEMPERATURE = 25.0
    #: 出厂标定参考湿度（%RH）
    REFERENCE_HUMIDITY = 60.0
    #: 出厂标定参考气压（Pa）
    REFERENCE_PRESSURE = 101325.0
    #: 参考距离（米），用于把相对量折算成米制量
    REFERENCE_DISTANCE = 1000.0

    def __init__(self,
                 temperature: float = 20.0,
                 humidity: float = 50.0,
                 pressure: float = 101325.0,
                 distance: Optional[float] = None):
        """
        :param temperature: 温度（°C）
        :param humidity: 相对湿度（%RH）
        :param pressure: 气压（Pa）
        :param distance: 参考距离（米），用于把相对改正折算成米
        """
        self.temperature = float(temperature)
        self.humidity = float(humidity)
        self.pressure = float(pressure)
        self.distance = float(distance) if distance is not None else self.REFERENCE_DISTANCE

    # ==================================================================
    # 参数设置
    # ==================================================================
    def set_environment(self,
                        temperature: float = 20.0,
                        humidity: float = 50.0,
                        pressure: float = 101325.0) -> None:
        """
        更新环境参数（与 HeightErrorCorrector.set_environment_parameters 同步）

        :param temperature: 温度（°C）
        :param humidity: 相对湿度（%RH）
        :param pressure: 气压（Pa）
        """
        self.temperature = float(temperature)
        self.humidity = float(humidity)
        self.pressure = float(pressure)

    def set_reference_distance(self, distance: float) -> None:
        """
        设置参考距离（米），相对改正量按此距离折算成米

        :param distance: 距离（米）
        """
        self.distance = float(distance)

    # ==================================================================
    # 中间量
    # ==================================================================
    def saturation_vapor_pressure(self, temperature: Optional[float] = None) -> float:
        """
        饱和水汽压（Pa）——Magnus 公式

            es = 610.94 · exp(17.625·T / (T + 243.04))

        :param temperature: 温度（°C），None 表示用当前温度
        :return: 饱和水汽压（Pa）
        """
        t_c = float(self.temperature if temperature is None else temperature)
        return 610.94 * math.exp(17.625 * t_c / (t_c + 243.04))

    def vapor_pressure(self) -> float:
        """
        实际水汽压（Pa）

            e = RH/100 · es(T)

        :return: 水汽压（Pa）
        """
        return max(0.0, min(100.0, float(self.humidity))) / 100.0 * self.saturation_vapor_pressure()

    def refractive_index(self) -> float:
        """
        空气折射率 n（Edlén 型公式）

            n − 1 = 2.7025e-4 · (P / 101325) · (288.15 / T)          （干空气项）
                   + 1.032e-8 · e · (288.15 / T)                    （水汽项）

        其中 P [Pa]、e [Pa]、T [K]。
        在 15 °C、1013.25 hPa、干空气下 n − 1 = 2.7025e-4（Edlén 标准空气值）。

        :return: 折射率 n（无量纲）
        """
        t_k = max(1.0, float(self.temperature) + 273.15)
        p_pa = max(0.0, float(self.pressure))
        e_pa = self.vapor_pressure()

        dry = 2.7025e-4 * (p_pa / self.REFERENCE_PRESSURE) * (288.15 / t_k)
        wet = 1.032e-8 * e_pa * (288.15 / t_k)
        return 1.0 + dry + wet

    # ==================================================================
    # 三项相对量（无量纲）：距离改正量 = 相对量 × 距离
    # ==================================================================
    def relative_refraction(self) -> float:
        """
        大气折射引起的**距离相对改正**（无量纲）

        测距仪测得光程 L = n·d_geom，故
            d_geom = L / n  ⇒  Δd/d = 1/n − 1 ≈ −(n − 1)
        负值表示测得距离偏长（需要减小读数）。

        :return: 相对改正量（无量纲，带符号）
        """
        n = self.refractive_index()
        if n == 0.0:
            return 0.0
        return 1.0 / n - 1.0

    def relative_temperature(self) -> float:
        """
        温度引起的**标定相对漂移**（无量纲）

        线性化模型：温度相对出厂标定温度 T0 偏离 ΔT 时，
            Δf/f = ΔT / (T0 + 273.15)
        正值表示标定值偏大（读数偏小，需要把距离调大）。

        :return: 相对漂移量（无量纲，带符号）
        """
        delta_t = float(self.temperature) - self.REFERENCE_TEMPERATURE
        return delta_t / (self.REFERENCE_TEMPERATURE + 273.15)

    def relative_humidity(self) -> float:
        """
        湿度引起的**距离相对改正**（无量纲）

        湿度经由水汽压改变折射率：
            δ(n − 1) = 1.032e-8 · (288.15 / T) · δe
        其中 δe = (RH − RH_ref)/100 · es(T) 为相对出厂标定湿度（60 %RH）的水汽压偏差。
        距离改正量 Δd/d = −δ(n − 1)。

        :return: 相对改正量（无量纲，带符号）
        """
        t_k = max(1.0, float(self.temperature) + 273.15)
        delta_rh = float(self.humidity) - self.REFERENCE_HUMIDITY
        delta_e = delta_rh / 100.0 * self.saturation_vapor_pressure()
        delta_n = 1.032e-8 * delta_e * (288.15 / t_k)
        return -delta_n

    # ==================================================================
    # 三项环境量（单位：米）
    # ==================================================================
    def calculate_atmospheric_refraction(self, distance: Optional[float] = None) -> float:
        """
        大气折射对**测距**的改正量（米）

        测距仪测得光程 L = n·d_geom，故几何距离
            d_geom = L / n ≈ L · (1 − (n − 1))
        改正量（加到测得距离上即为几何距离）：
            ΔD = L · (1/n − 1) ≈ −L · (n − 1)

        :param distance: 距离（米），None 表示用参考距离
        :return: 测距改正量（米），负值表示测得距离偏长
        """
        d = float(self.distance if distance is None else distance)
        return d * self.relative_refraction()

    def calculate_temperature_effect(self, distance: Optional[float] = None) -> float:
        """
        温度对**距离/焦距标定**的影响量（米）

        线性化标定漂移模型：温度相对出厂基准 T0 偏离 ΔT 时，
        距离/焦距标定的相对漂移为
            Δf/f = ΔT / (T0 + 273.15)
        折算到参考距离 d 上：
            Δd = d · ΔT / (T0 + 273.15)

        :param distance: 距离（米），None 表示用参考距离
        :return: 影响量（米），正负号表示标定偏大/偏小
        """
        d = float(self.distance if distance is None else distance)
        return d * self.relative_temperature()

    def calculate_humidity_effect(self, distance: Optional[float] = None) -> float:
        """
        湿度对**测距**的影响量（米）

        湿度经由水汽压改变折射率：
            δ(n − 1) = 1.032e-8 · (288.15 / T) · δe
        其中 δe = (RH − RH_ref)/100 · es(T) 为相对出厂标定湿度（60 %RH）的水汽压偏差。
        距离改正量：
            ΔD = −d · δ(n − 1)

        :param distance: 距离（米），None 表示用参考距离
        :return: 影响量（米），负值表示测得距离偏长
        """
        d = float(self.distance if distance is None else distance)
        return d * self.relative_humidity()

    # ==================================================================
    def summary(self, distance: Optional[float] = None) -> Dict[str, float]:
        """
        汇总三项环境量（米）

        :param distance: 距离（米），None 表示用参考距离
        :return: 含温度/湿度/气压/折射率与三项改正量的字典
        """
        d = float(self.distance if distance is None else distance)
        return {
            'temperature': self.temperature,
            'humidity': self.humidity,
            'pressure': self.pressure,
            'distance': d,
            'refractive_index': self.refractive_index(),
            'refraction_correction': self.calculate_atmospheric_refraction(d),
            'temperature_effect': self.calculate_temperature_effect(d),
            'humidity_effect': self.calculate_humidity_effect(d),
        }
