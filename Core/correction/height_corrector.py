# Core/correction/height_corrector.py
"""
高度测量误差改正总控

交底书步骤 F3 终式：
    H = (h + e1 + e2) · d / f

其中：
    h  — 像素高度（检测/分割得到的上下边缘之差）
    e1 — 边缘误差（分割精化带来的上下边缘修正）
    e2 — 姿态误差（船舶姿态 + 透视）
    d  — 激光测距距离（米）
    f  — 焦距（像素）

实现说明：
本模块内部以**米**为单位做累加，这与终式完全等价——
因为 h·d/f 就是未改正的高度，而 (h+Σe)·d/f = h·d/f + Σe·d/f，
只要把各项误差统一折算成米即可，数值上更稳（避免像素↔米来回换算的累积误差）。
同时对外**同时给出**像素量与米量两套数值，便于与交底书逐项对照。

改正项的边界（工程要求）：
    只保留两项**参与测高改正**的量：
        1) 边缘改正 e1（轮廓检测 + 光流水线精化上下边缘）
        2) 姿态改正 e2（观测平台姿态变化的几何改正 1/cosθ）
    相机倾角（透视）与镜头畸变已整体移除：本项目不做畸变标定，
    也不做基于经验常数的改正 —— 保留只会给高度引入来源不明的系统偏差。
    环境误差与系统误差**只做不确定度评估与展示**，不进入改正求和。

e1 的符号推导（重要，改动前务必读完）：
    分割模块的符号约定（见 Core/segmentation/types.py）：
        delta_h_up   = y_top      - bbox_top    （负 = 真实顶比框顶高）
        delta_h_down = bbox_bottom - y_bottom   （正 = 真实水线在框内更高）
        Δh_edge = delta_h_up + delta_h_down
    于是
        Δh_edge = (y_top - bbox_top) + (bbox_bottom - y_bottom)
                = (bbox_bottom - bbox_top) - (y_bottom - y_top)
                = h_bbox - h_refined
    即 Δh_edge 是"框高 − 精化高"，精化高 = h_bbox - Δh_edge。
    本模块统一使用"**要加到像素高度上的修正量**"作为 e1 的符号约定：
        e1_px = h_refined - h_bbox = -Δh_edge
    所以从分割结果取 e1 必须取 **-Δh_edge**（现有实现正确，已用单元自测验证）。
    参数直给路径 params['edge_error_px'] 采用同一约定（精化高 − 框高）。
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .attitude import ShipAttitudeErrorCorrector
from .environment import EnvironmentalErrorCorrector
from .random_error import RandomErrorCorrector
from .systematic import SystematicErrorCorrector
from ..tracking.signal_filters import RobustHeightFilter, RobustTrendFilter


def _as_float(value) -> Optional[float]:
    """把可能是 None / 非法类型的高度值转成 float，非法时返回 None"""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class HeightErrorCorrector:
    """高度测量误差改正器"""

    def __init__(self):
        # ── 随机误差改正器（第二十六轮）──────────────────────────────
        #
        # 两条通路：
        #   random_corrector      —— 窗口=1（恒等），供**没有航迹**的
        #                           单帧场景使用，保持原有行为不变；
        #   track_random_corrector —— 分航迹的**稳健中位数**滤波，
        #                           用于视频链路的逐帧测高。
        #
        # 为什么必须是稳健的：移动平均对单点粗差毫无抵抗力 ——
        # 一个失效帧会把后面几帧的平均值一起拖偏，
        # 时序曲线上就出现"单点崩溃 + 后续整体偏移"（B 组症状）。
        # 中位数 + 离群拒绝对单点粗差免疫。
        self.random_corrector = RandomErrorCorrector(window_size=1)
        # 第三十一轮（需求2）：视频链路的高度滤波链整体换掉。
        #
        # 第三十轮的链是"稳健中位数窗(7) → Hampel(7) → 局部线性(5)"，
        # 实测**更不稳定**（用户："高度计算时的稳定性，更差了"）。病因：
        # Hampel 看到的是中位数窗的**阶梯**输出，阶梯的 MAD ≈ 0 →
        # 离群容差退化到下限 → **真实的台阶变化被判成离群** →
        # "先冻住、再跳一下"，正是用户看到的台阶感。
        #
        # 现在的链是（见 :class:`Core.tracking.signal_filters.RobustHeightFilter`）：
        #   原始高度 → Hampel(看原始) → 稳健局部线性(7) → 中位(3) → 自适应限速
        #
        # 下面这个 ``track_height_stats`` **不再参与输出**，
        # 只作为"随机误差统计"的参照：它是一个**纯移动平均**窗口，
        # 记录该航迹最近若干帧原始高度的均值与瞬时偏差，
        # 供不确定度评估与界面展示使用（不做离群拒绝，
        # 因此不会冻结、也不会强制重同步而跳变）。
        self.track_height_stats = RandomErrorCorrector(
            window_size=7, robust=False)
        self.random_window_size = 7
        # ── 第三十一轮（需求2）：稳健测高序列滤波器 ───────────────────
        #
        # Hampel 必须看**原始**信号（原始信号的 MAD 是真实的噪声尺度）；
        # 稳健局部线性用两遍 Theil–Sen 把"阶梯 + 毛刺"的窗口压成
        # 一个趋势水平（取值时刻 = 内点时间中位数 + 领先 1 帧）；
        # 3 点中位数抹平残余的半级台阶；自适应限速兜底单帧大跳。
        self.track_height_filter = RobustHeightFilter(
            hampel_window=7,
            n_sigma=3.0,
            sustain_frames=3,
            trend_window=7,
            k=3.0,
            min_samples=4,
            floor=0.0,
            lead=1.0,
            median_window=3,
            slew_window=8,
            slew_k=4.0,
            slew_min_step=0.0,
        )
        self.ship_attitude_corrector = ShipAttitudeErrorCorrector()

        # 环境误差与系统误差：**只用于不确定度评估与展示**，不参与测高改正
        self.environmental_corrector = EnvironmentalErrorCorrector()
        self.systematic_corrector = SystematicErrorCorrector()

        # 最近一次设置的环境参数（温度 °C / 湿度 %RH / 气压 Pa）
        self.environment: Dict[str, float] = {
            'temperature': float(self.environmental_corrector.temperature),
            'humidity': float(self.environmental_corrector.humidity),
            'pressure': float(self.environmental_corrector.pressure),
        }

        # 历史高度测量缓存（用于随机误差改正）
        # 第二十六轮：改为**分航迹**缓存（key → 列表），
        # ``self.height_buffer`` 始终指向"当前这条航迹"的缓冲。
        self.height_buffer: List[Tuple[float, Dict]] = []
        self._height_buffers: Dict[Any, List[Tuple[float, Dict]]] = {}

        # 最近一次测量的上下文（供不确定度估计使用）
        self._last_params: Dict = {}
        self._last_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._last_raw_height: float = 0.0

        # 误差改正开关
        #
        # 按工程要求，**只保留两项改正**：
        #   1) 边缘改正（轮廓检测 + 光流水线精化上下边缘）
        #   2) 姿态改正（观测平台姿态变化的几何改正 1/cosθ）
        #
        # 相机倾角（透视）与镜头畸变已整体移除：两者的实现都依赖写死的
        # 经验常数（倾角 -0.3°/-0.2°/-0.1°，畸变 k1=-0.02、p1=-0.005），
        # 与实际相机标定无关，保留只会给高度引入稳定的系统偏差。
        self.enable_random = True           # 随机误差改正（视频链路走稳健中位数滤波）
        self.enable_ship_attitude = True    # 启用：观测姿态改正（1/cosθ）

        # 边缘误差改正（分割精化 + 光流水线）开关
        self.enable_edge = True

    # ==================================================================
    # 环境 / 标定参数
    # ==================================================================
    def set_environment_parameters(self,
                                   temperature: float = 20.0,
                                   humidity: float = 50.0,
                                   pressure: float = 101325.0) -> None:
        """
        设置环境参数（温度、湿度、气压）

        位置参数与关键字参数**都**可调用：
            set_environment_parameters(25.0, 60.0, 100000.0)
            set_environment_parameters(temperature=25.0, humidity=60.0, pressure=100000.0)

        结果同时写入 self.environment 与 self.environmental_corrector，
        保证界面展示与内部计算使用同一组数值。

        :param temperature: 温度（°C）
        :param humidity: 相对湿度（%RH）
        :param pressure: 气压（Pa）
        """
        self.environment = {
            'temperature': float(temperature),
            'humidity': float(humidity),
            'pressure': float(pressure),
        }
        self.environmental_corrector.set_environment(
            temperature=self.environment['temperature'],
            humidity=self.environment['humidity'],
            pressure=self.environment['pressure'],
        )

    # ==================================================================
    def correct_height(self,
                       raw_height: float,
                       params: Dict,
                       bbox: Tuple[int, int, int, int]) -> Dict:
        """
        综合改正高度测量误差

        :param raw_height: 原始高度值（米）
        :param params: 相机参数
        :param bbox: 检测框 (x1, y1, x2, y2)
        :return: 改正后的高度和误差分析
        """
        # 距离与像素焦距必须来自真实参数。
        # 早先这里缺失时**编造** used_distance=1000m / f_y=1000px，
        # 于是参数不全也会算出一个像模像样的米制改正量 —— 那是没有依据的数字。
        # 现在缺失即按 0 处理（对应改正量为 0），并由上层明确提示缺参数。
        distance = params.get('used_distance')
        if distance is None:
            distance = params.get('laser_distance')
        try:
            distance = float(distance) if distance is not None else 0.0
        except (TypeError, ValueError):
            distance = 0.0
        try:
            f_y = float(params.get('f_y') or 0.0)
        except (TypeError, ValueError):
            f_y = 0.0
        corrected_height = raw_height

        # 记住本次测量的上下文，不确定度估计需要用到
        self._last_params = params
        self._last_bbox = bbox
        self._last_raw_height = float(raw_height)

        # 环境量的距离参考同步到本次测距距离（影响折射/温湿度的米制折算）
        if distance:
            self.environmental_corrector.set_reference_distance(float(distance))

        # 像素↔米的换算比例：H = h · d / f
        meters_per_pixel = (distance / f_y) if (f_y and distance) else 0.0

        # ========== 阶段1：边缘误差改正 e1（交底书 F1） ==========
        #
        # 两种情形：
        # 1) 调用方已把**精化后的边缘**用于测高（edge_correction_applied=True）：
        #    e1 只是"精化了多少"的记录值，已经包含在高度里，**不能重复累加**；
        # 2) 调用方仍用检测框测高：e1 作为修正量累加，e1 = e1_px · d/f。
        edge_analysis = {}
        e1_m = 0.0
        e1_px = 0.0
        already_applied = bool(params.get('edge_correction_applied', False))
        #
        # 新链路约定（重要）：
        #   调用方传入的 raw_height 必须是**检测框直接测得**的高度（未做任何改正），
        #   并同时给出 height_before_edge_m / height_after_edge_m：
        #       height_before_edge_m = 检测框上下边缘测得的高度
        #       height_after_edge_m  = 精化后上下边缘测得的高度
        #   于是 e1 = after − before 就是边缘精化带来的**真实米制变化**，
        #   改正后高度 = after + e2。
        #   这样"改正前/改正后"两列才有意义，数据库里不再恒等。
        #
        #   老调用方（不提供这两个量）保持旧行为：e1 = e1_px · d/f 直接累加。
        #
        height_before = _as_float(params.get('height_before_edge_m'))
        height_after = _as_float(params.get('height_after_edge_m'))
        has_edge_heights = height_before is not None and height_after is not None

        edge_base: Dict = {}
        if already_applied and has_edge_heights:
            # 精化后的边缘已用于测高：e1 是"精化改动了多少"，不再重复累加，
            # 但改正的**基准**要换成检测框高度，最终值取精化后高度。
            #
            # 这一段**不受 enable_edge 开关影响**（第二十二轮要求）：
            # 改正后高度 = 精化后像素高度换算值 + 姿态改正，
            # 与"边缘误差模块是否启用"无关 ——
            # 早先把它放在 enable_edge 分支里，一旦关掉边缘改正，
            # 精化后的边缘就被整个丢掉，高度退回检测框口径。
            e1_m = float(height_after) - float(height_before)
            corrected_height = float(height_after)
            edge_base = {
                'already_applied': True,
                'source': 'refined_edges',
                'height_before_edge_m': float(height_before),
                'height_after_edge_m': float(height_after),
                'note': ('以检测框测高为基线，边缘精化量 e1 = '
                         '精化后高度 − 检测框高度（不重复累加）'),
            }

        if self.enable_edge:
            e1_px, edge_detail = self._compute_edge_error(params)
            edge_analysis = dict(edge_detail)
            edge_analysis.update(edge_base)
            if already_applied and has_edge_heights:
                # 已在上面按"精化后高度"设好基准，这里不再重复累加 e1。
                pass
            elif already_applied:
                edge_analysis['already_applied'] = True
                edge_analysis['note'] = '精化量已包含在测高用像素高度中，不重复累加'
                # 仅折算出等效米数供对照，高度不再变动
                e1_m = 0.0
            else:
                # 符号约定（全局统一）：
                #   e1_px = 精化后的像素高度 − 检测框像素高度
                #         = 需要**加到**像素高度上的修正量
                # 因此 e1 = e1_px · d/f
                #
                # 注意：分割模块内部用的是相反方向的量
                #   Δh_edge = 检测框像素高度 − 精化后像素高度
                # 两者互为相反数，_compute_edge_error 里已做转换。
                e1_m = e1_px * meters_per_pixel
                corrected_height += e1_m
        else:
            edge_analysis = dict(edge_base)

        # ========== 阶段2：船舶姿态误差改正 e2（交底书 F2） ==========
        attitude_analysis = {}
        e2_m = 0.0
        if self.enable_ship_attitude:
            before = corrected_height
            corrected_height, attitude_analysis = self.ship_attitude_corrector.correct_ship_attitude(
                corrected_height, bbox, params
            )
            e2_m = corrected_height - before

        # ========== 阶段3：随机误差改正 ==========
        #
        # 有航迹号 → 走**分航迹的稳健高度滤波链**（视频链路）：
        #   原始高度 → Hampel(原始) → 稳健局部线性(7) → 中位(3) → 自适应限速
        # 没有航迹号（单帧图片等）→ 沿用窗口=1 的恒等通路，行为不变。
        #
        # 第三十一轮（需求2）换链的缘由：第三十轮那条链把 Hampel 放在
        # **中位数窗之后**，Hampel 看到的是阶梯序列（容差退化），
        # 于是真实台阶被误判成离群 → "先冻住、再跳一下" → 稳定性更差。
        # 现在 Hampel 直接看原始信号，台阶交给"内点时间中位数 + 领先 1 帧"
        # 的稳健局部线性跟随，残余微跳由中位(3)与自适应限速收拾。
        random_errors = {}
        track_key = params.get('track_id')
        if self.enable_random:
            if track_key is not None and int(track_key) >= 0:
                track_id = int(track_key)
                # ---- 统计参照（**不参与输出**）--------------------------
                # 纯移动平均窗口：记录该航迹最近 7 帧原始高度的均值，
                # 供不确定度评估与界面展示。它不做离群拒绝，
                # 因此既不会冻结输出，也不会强制重同步而跳变。
                stats = self.track_height_stats
                stats.set_key(track_id)
                stats.add_measurement(corrected_height, key=track_id)
                random_errors['method'] = 'robust_local_linear'
                random_errors['stat_reference'] = 'moving_average'
                random_errors['window_size'] = stats.window_size
                random_errors['min_tolerance'] = (
                    self._random_min_tolerance(meters_per_pixel,
                                               corrected_height))

                # ---- 新链路（第三十一轮）--------------------------------
                # 容差下限 = 半个像素对应的米数（测量分辨率的物理下界）：
                # 小于测量分辨率的波动不算离群，MAD 也不会退化到 0。
                half_px = 0.5 * meters_per_pixel
                res = self.track_height_filter.update(
                    corrected_height, key=track_id, scale_floor=half_px)
                corrected_height = res['value']
                random_errors['pre_filter'] = ('hampel+robust_local_linear'
                                               '+median3+slew')
                random_errors['trend_value'] = res['trend_value']
                random_errors['trend_slope'] = res['slope']
                random_errors['hampel_outlier'] = res['outlier']
                random_errors['trend_samples'] = res['samples']
                random_errors['slew_limited'] = res['slew_limited']
                random_errors['slew_resync'] = res['slew_resync']
                random_errors['rejected_count'] = int(
                    self.track_height_filter.hampel.outlier_count)
                random_errors['sustained_count'] = int(
                    self.track_height_filter.hampel.sustained_count)
                corrector = stats
            else:
                corrector = self.random_corrector
                corrected_height = corrector.add_measurement(corrected_height)
                random_errors['method'] = 'moving_average'
                random_errors['window_size'] = corrector.window_size
                random_errors['rejected_count'] = corrector.rejected_count
            random_errors['moving_average'] = corrector.moving_average()
            random_errors['buffer_size'] = len(corrector.measurement_buffer)
            random_errors['current_deviation'] = corrector.current_deviation
            random_errors['track_key'] = (int(track_key)
                                          if track_key is not None else None)

        # 缓存测量结果（**分航迹**缓存 —— 第二十六轮）
        #
        # 以前只有一条全局缓存，多条船的高度混在一起算标准差，
        # 随机误差估计因此完全失真（两条船高度差 10 m 时，
        # "随机误差"会算出 5 m 这种荒唐数字）。
        buffer_key = int(track_key) if (track_key is not None
                                        and int(track_key) >= 0) else '__global__'
        buf = self._height_buffers.get(buffer_key)
        if buf is None:
            buf = []
            self._height_buffers[buffer_key] = buf
        self.height_buffer = buf
        buf.append((float(corrected_height), {
            'distance': float(distance),
            'bbox': bbox,
            'raw_height': float(raw_height)
        }))

        if len(self.height_buffer) > 10:
            self.height_buffer.pop(0)

        # ========== 阶段6：计算综合误差分析 ==========
        e_total = e1_m + e2_m

        # 环境 / 系统误差：只做评估与展示，**不进入上面的改正求和**
        environmental_errors = self.estimate_environmental_errors(float(raw_height))
        systematic_errors = self.estimate_systematic_errors(float(raw_height))

        error_analysis = {
            'raw_height': raw_height,
            'corrected_height': corrected_height,
            'correction_amount': corrected_height - raw_height,
            'correction_ratio': (corrected_height - raw_height) / raw_height * 100 if raw_height > 0 else 0,

            # 各种误差
            'attitude_analysis': attitude_analysis,
            'random_errors': random_errors,
            'edge_analysis': edge_analysis,

            # ---- 交底书 F3 终式的两项误差（米）----
            'e1_edge': e1_m,
            'e2_attitude': e2_m,
            'e_total': e_total,

            # ---- 同一批误差的像素量（便于与终式逐项对照）----
            'e1_edge_px': e1_px,
            # ---- 边缘精化的等效米数（物理量）----
            # 新链路：直接取"精化后高度 − 检测框高度"，是真实米制变化量；
            # 老链路：退化为 e1_px · d/f，与 e1_edge_px 一一对应。
            'e1_edge_equivalent_m': (e1_m if (already_applied and has_edge_heights)
                                     else ((e1_px * meters_per_pixel) if meters_per_pixel else 0.0)),
            'e1_edge_added_to_height': ((not already_applied)
                                        or (already_applied and has_edge_heights)),
            'e2_attitude_px': (e2_m / meters_per_pixel) if meters_per_pixel else 0.0,
            'meters_per_pixel': meters_per_pixel,
            'final_formula': 'H = (h + e1 + e2) * d / f',
            # 说明：h 取**检测框**像素高度（未改正基线）；e1 是边缘精化量，
            #       e2 为姿态改正。相机倾角（透视）与镜头畸变已整体移除，终式不再有 e3。
            'formula_note': ('h=检测框像素高度, e1=边缘精化量, e2=姿态改正'
                             if (already_applied and has_edge_heights)
                             else ('h=精化后像素高度, e1=边缘精化量(已含于h), e2=姿态改正'
                                   if already_applied
                                   else 'h=检测框像素高度, e1=边缘精化量, e2=姿态改正')),
            # ---- 改正前/改正后的两个基线（数据库与界面直接引用）----
            'height_before_correction_m': float(raw_height),
            'height_after_correction_m': float(corrected_height),
            'corrections_enabled': {
                'edge': self.enable_edge,
                'ship_attitude': self.enable_ship_attitude,
                'random': self.enable_random,
            },

            # ---- 环境 / 系统误差（仅评估与展示，不参与改正）----
            'environmental_errors': environmental_errors,
            'systematic_errors': systematic_errors,
            'environment': dict(self.environment),
            'environmental_analysis': self.environmental_corrector.summary(distance),
            'systematic_analysis': self.systematic_corrector.summary(),

            # 误差估计
            'attitude_error': self.estimate_attitude_error(raw_height),
            'random_error': self.estimate_random_error(),
            'total_uncertainty': self.calculate_total_uncertainty(raw_height)
        }

        return {
            'height': corrected_height,
            'error_analysis': error_analysis,
            'corrected_params': {
                'distance': distance,
            }
        }

    # ==================================================================
    @staticmethod
    def _random_min_tolerance(meters_per_pixel: float,
                               value: float) -> float:
        """
        随机误差离群判定的**容差下限**（米）

        第三十轮（需求2）新增。容差下限的作用是：**小于测量分辨率的
        波动不该被当成粗差**。

        以前容差是纯自适应的 ``max(4·1.4826·MAD, 1e-6)``：
        窗口里取值完全相同时 MAD = 0，容差退化成 ``1e-6``，
        于是任何偏离都被判成粗差 → 输出冻住 → 强制重同步时跳变。

        取值规则（取大者）：

        * ``0.5 · meters_per_pixel`` ——
          半个像素对应的米数，即**几何测量分辨率**的物理下界；
        * ``1e-3 · |value|`` ——
          量值的 0.1%，作为没有距离参数时的相对噪声底。

        :param meters_per_pixel: 每像素对应的米数（d/f）
        :param value: 当前高度（米）
        :return: 容差下限（米）
        """
        try:
            mpp = float(meters_per_pixel or 0.0)
        except (TypeError, ValueError):
            mpp = 0.0
        try:
            val = float(value or 0.0)
        except (TypeError, ValueError):
            val = 0.0
        return max(0.5 * mpp, 1e-3 * abs(val))

    # ==================================================================
    def _compute_edge_error(self, params: Dict) -> Tuple[float, Dict]:
        """
        求边缘误差 e1（像素）

        返回值的符号约定：**要加到像素高度上的修正量**
        （精化后像素高度 − 检测框像素高度）。

        由
            Δh_edge = delta_h_up + delta_h_down = h_bbox − h_refined
        可得
            e1_px = h_refined − h_bbox = −Δh_edge
        故分割路径必须取负号；参数直给路径（params['edge_error_px']）
        已经是"精化高 − 框高"，直接使用。

        数据来源（按优先级）：
        1. params['edge_error_px']：调用方已算好的像素量
        2. params['segmentation_result']：分割结果对象，取其 Δh_edge

        :return: (e1 像素量, 分析信息)
        """
        analysis: Dict = {'enabled': True, 'source': 'none'}

        # 1. 直接给定（检测器给出的"精化量"：精化后像素高度 − 检测框像素高度）
        if 'edge_error_px' in params and params['edge_error_px'] is not None:
            value = float(params['edge_error_px'])
            analysis.update({
                'source': 'params',
                'e1_px': value,
                'delta_h_edge_px': value,
                'pixel_height_bbox': params.get('pixel_height_bbox'),
                'pixel_height_final': params.get('pixel_height_final'),
                'edge_sources': params.get('edge_sources'),
            })
            return value, analysis

        # 2. 分割结果对象
        seg = params.get('segmentation_result')
        if seg is not None:
            try:
                # 分割模块的 Δh_edge = 检测框像素高度 − 精化后像素高度
                # 本函数约定返回"要加上去"的修正量，故取相反数
                delta = -float(getattr(seg, 'delta_h_edge', 0.0) or 0.0)
                analysis.update({
                    'source': 'segmentation',
                    'e1_px': delta,
                    'delta_h_edge_px': delta,
                    'seg_delta_h_edge_px': -delta,
                    'delta_h_up_px': float(getattr(seg, 'delta_h_up', 0.0) or 0.0),
                    'delta_h_down_px': float(getattr(seg, 'delta_h_down', 0.0) or 0.0),
                    'method': getattr(seg, 'method', ''),
                    'pixel_height': getattr(seg, 'pixel_height', None),
                    'y_top': getattr(seg, 'y_top', None),
                    'y_bottom': getattr(seg, 'y_bottom', None),
                    'top_confidence': getattr(seg, 'top_confidence', 0.0),
                    'bottom_confidence': getattr(seg, 'bottom_confidence', 0.0),
                })
                return delta, analysis
            except Exception as exc:
                # 分割结果字段异常 → 退回"无边缘改正"，并把原因写进分析信息
                analysis['source'] = 'none'
                analysis['error'] = f'分割结果解析失败: {exc}'
                return 0.0, analysis

        analysis['source'] = 'none'
        return 0.0, analysis

    # ==================================================================
    # 不确定度估计
    # ==================================================================
    def estimate_attitude_error(self, height: float) -> float:
        """
        估计姿态改正引入的测高不确定度（米）

        模型：
            H_true = H_meas / cosθ
        θ 的估计不确定度 σ_θ 来自本质矩阵的重投影残差：
            σ_θ ≈ τ_px / f_px   （τ_px 为 RANSAC 重投影阈值，单位像素）
        传播到高度：
            ΔH = |dH/dθ| · σ_θ = H · tanθ · σ_θ

        若位姿**未被采信**（没有可信的参考帧/匹配），则姿态完全未知，
        此时按可信度闸门允许的最大倾角 θ_max 给出上界：
            ΔH = H · (1/cos θ_max − 1)

        :param height: 测得高度（米）
        :return: 姿态引入的测高不确定度（米）
        """
        height = float(height)
        if height <= 0.0:
            return 0.0

        corrector = self.ship_attitude_corrector
        if corrector.last_pose_trusted:
            theta_deg = float(corrector.last_theta_deg)
            focal_px = float(self._last_params.get('f_y', 0.0) or 0.0)
            if focal_px <= 0.0:
                return 0.0
            sigma_theta = float(corrector.ransac_threshold) / focal_px
            return height * abs(math.tan(math.radians(theta_deg))) * sigma_theta

        # 位姿不可信 → 姿态完全未知，取最大可信倾角作上界
        theta_max = float(corrector.max_attitude_deg)
        return height * (1.0 / math.cos(math.radians(theta_max)) - 1.0)

    def estimate_random_error(self) -> float:
        """
        估计随机误差（米）

        基于最近若干次测量的标准差（样本标准差，ddof=1）：
            σ = sqrt( Σ(h_i − h̄)² / (n − 1) )
        样本不足 2 个时返回 0（无法估计）。

        :return: 随机误差（米）
        """
        if len(self.height_buffer) < 2:
            return 0.0

        heights = [h[0] for h in self.height_buffer]
        if len(heights) < 2:
            return 0.0
        return float(np.std(heights, ddof=1))

    # ==================================================================
    # 环境 / 系统误差（仅评估与展示）
    # ==================================================================
    def estimate_environmental_errors(self, height: float) -> Dict[str, float]:
        """
        环境误差对测高的等效贡献（米）

        高度 H 与距离 d 成正比，因此距离的相对误差 δd/d 等价于高度的相对误差：

            折射：   Δd/d = −(n − 1)                    → ΔH = H·|n − 1|
            温度：   Δd/d = ΔT/(T0 + 273.15)            → ΔH = H·|ΔT/(T0+273.15)|
            湿度：   Δd/d = −δ(n − 1)                   → ΔH = H·|δ(n − 1)|

        :param height: 测得高度（米）
        :return: {'refraction':…, 'temperature':…, 'humidity':…}（米）
        """
        height = float(height)
        env = self.environmental_corrector

        # 三项相对量直接取自 EnvironmentalErrorCorrector，
        # 保证"界面展示的米制量"与"距离改正量"用的是同一套公式
        refraction = abs(env.relative_refraction())
        temperature = abs(env.relative_temperature())
        humidity = abs(env.relative_humidity())

        return {
            'refraction': height * refraction,
            'temperature': height * temperature,
            'humidity': height * humidity,
        }

    def estimate_systematic_errors(self, height: float) -> Dict[str, float]:
        """
        系统误差对测高的等效贡献（米）

        由焦距相对误差、主点偏移、角度误差三项传播得到，
        详见 SystematicErrorCorrector.estimate_height_error_parts。

        :param height: 测得高度（米）
        :return: {'focal':…, 'center':…, 'angle':…}（米）
        """
        params = self._last_params
        # 与 correct_height 同一口径：缺失的距离/焦距按 0 处理，不编造默认值
        distance = params.get('used_distance')
        if distance is None:
            distance = params.get('laser_distance')
        try:
            distance = float(distance) if distance is not None else 0.0
        except (TypeError, ValueError):
            distance = 0.0
        try:
            focal_px = float(params.get('f_y') or 0.0)
        except (TypeError, ValueError):
            focal_px = 0.0
        return self.systematic_corrector.estimate_height_error_parts(
            height, distance, focal_px)

    # ==================================================================
    def calculate_total_uncertainty(self, height: Optional[float] = None) -> float:
        """
        计算总不确定度（米）

        各分项按独立误差做平方和开根（RSS）合成：
            姿态 / 随机误差
          + 环境误差（三项）
          + 系统误差（三项）

        注：相机倾角（透视）与镜头畸变已整体移除，不参与不确定度合成。

        :param height: 参考高度（米），None 表示用最近一次测量的原始高度
        :return: 总不确定度（米）
        """
        if height is None:
            height = self._last_raw_height
        height = float(height)

        attitude = self.estimate_attitude_error(height)
        random_err = self.estimate_random_error()

        environmental = self.estimate_environmental_errors(height)
        systematic = self.estimate_systematic_errors(height)

        total = math.sqrt(
            attitude ** 2 +
            random_err ** 2 +
            sum(v * v for v in environmental.values()) +
            sum(v * v for v in systematic.values())
        )

        return total


def correct_height_measurement(raw_height: float,
                                params: Dict,
                                bbox: Tuple[int, int, int, int]) -> Dict:
    """
    高度测量误差改正的便捷函数

    注意：这是 Core 包的**公开 API**（Core/__init__.py 中导出），
    不能删除；它等价于"新建一个 HeightErrorCorrector 并改正一次"。

    :param raw_height: 原始高度值（米）
    :param params: 相机参数
    :param bbox: 检测框 (x1, y1, x2, y2)
    :return: 改正后的高度和误差分析
    """
    corrector = HeightErrorCorrector()
    return corrector.correct_height(raw_height, params, bbox)
