# UI/mixins/result_ops.py
"""
检测结果展示与模型/频率设置（mixin）

相机参数显示、船舶结果面板、误差面板、历史记录、模型切换、检测频率切换、窗口关闭。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403
from UI.style import font_px, html_tokens, set_role


class ResultOpsMixin:
    """结果展示：参数、船舶结果、误差面板、历史、模型与频率"""

    # ── 解算参数：OCR 优先，识别不到才提示手动输入 ──────────────────────
    #: 求解测高所需的核心参数：(参数键, 界面显示名, 手动输入框键)
    SOLVE_CORE_PARAMS = (
        ("f_mm", "物理焦距", "f_mm"),
        ("fov_w_deg", "视场角", "fov_w_deg"),
        ("timestamp", "拍摄时间", "timestamp"),
    )

    def missing_solve_params(self, params: Dict) -> List[str]:
        """
        找出 OCR 没能识别出来、但测高解算需要的参数

        判定规则：

        * 焦距与视场角**二选一**即可（有焦距可反算视场角，有视场角可反算焦距），
          只有两者都缺才算缺；
        * 拍摄时间用于 AIS 时间匹配，缺失同样需要人工补。

        :param params: OCR / 检测得到的参数字典
        :return: 缺失项的界面显示名列表
        """
        params = params or {}
        missing = []
        has_focal = params.get("f_mm") not in (None, "")
        has_fov = params.get("fov_w_deg") not in (None, "") or params.get("fov_deg") not in (None, "")
        if not has_focal and not has_fov:
            missing.append("物理焦距/视场角")
        if params.get("timestamp") in (None, ""):
            missing.append("拍摄时间")
        return missing

    def _prefill_manual_inputs(self, params: Dict) -> None:
        """
        把 OCR 已识别到的参数**实时**回填到手动输入框

        用户的要求："图片中有时间、角度等信息，是可以 OCR 识别的，
        也可以实时传给手动改参数的区域，这样我只需要在手动输入参数的
        地方输一个距离就可以了"。

        所以这里不再只填空框，而是**持续刷新** —— 视频播放时时间戳
        每秒都在变，手动区要跟着变，用户才不用自己抄。

        唯一不覆盖的是**用户亲手输入过**的字段
        （``_manual_dirty_keys``）：手输的距离不能被下一帧的 OCR 冲掉。
        """
        if not hasattr(self, "manual_input_widgets"):
            return
        params = params or {}
        dirty = getattr(self, "_manual_dirty_keys", set())
        mapping = {
            "f_mm": "f_mm",
            "fov_w_deg": "fov_w_deg",
            "fov_deg": "fov_w_deg",
            "pan_deg": "pan_deg",
            "timestamp": "timestamp",
            "zoom_ratio": "zoom_ratio",
            "laser_distance": "laser_distance",
        }
        for src_key, widget_key in mapping.items():
            value = params.get(src_key)
            if value in (None, ""):
                continue
            widget = self.manual_input_widgets.get(widget_key)
            if widget is None:
                continue
            if widget_key in dirty:
                continue                      # 用户自己填的，不动
            text = str(value)
            if widget.text().strip() == text:
                continue
            widget.setText(text)

    def _prompt_manual_input_if_needed(self, params: Dict) -> List[str]:
        """
        OCR 优先；识别不到核心解算参数时，提示用户手动输入

        行为：

        1. 把 OCR 识别到的值预填到②手动输入框；
        2. 缺哪些就提示哪些，并自动启用手动输入框、聚焦第一个缺失项；
        3. 全部识别到则不打扰用户（参数状态显示"已设置"）。

        :return: 缺失项列表（空表示 OCR 已够用）
        """
        missing = self.missing_solve_params(params)
        self._prefill_manual_inputs(params)

        status_label = self.camera_params.get("参数状态") if hasattr(self, "camera_params") else None
        if not missing:
            self._last_prompt_missing = []
            return []

        # 同样的缺项不反复弹同样的提示（视频里 OCR 每帧都回调一次）
        if getattr(self, '_last_prompt_missing', None) == missing:
            return missing
        self._last_prompt_missing = list(missing)

        # 打开手动输入通道
        if hasattr(self, "manual_override_checkbox") and not self.manual_override_checkbox.isChecked():
            self.manual_override_checkbox.setChecked(True)   # 触发 _on_manual_override_toggled
        for widget in getattr(self, "manual_input_widgets", {}).values():
            widget.setEnabled(True)
        if hasattr(self, "apply_manual_button"):
            self.apply_manual_button.setEnabled(True)

        if status_label is not None:
            status_label.setText("需手动输入")
            set_role(status_label, "danger")

        # 提示语把"要做什么"放在最前面：状态胶囊是 ElidedLabel，
        # 放不下时从**尾部**截断，"手动"若写在句末就永远看不到。
        self.status_label.setText(
            f"⚠ 缺参数需手动补齐：{'、'.join(missing)}（在②手动参数区填写）"
        )
        set_role(self.status_label, "warning")

        # 聚焦第一个还空着的输入框
        for key in ("f_mm", "fov_w_deg", "timestamp", "laser_distance"):
            widget = getattr(self, "manual_input_widgets", {}).get(key)
            if widget is not None and not widget.text().strip():
                widget.setFocus()
                break

        print(f"[参数] OCR 缺少 {missing}，已提示用户手动输入")
        return missing

    def update_camera_params(self, params):
        """更新相机参数显示 (增加合并逻辑，防止部分更新导致其他字段变空)"""
        # 1. 维护一个持久的提取参数缓存
        if not hasattr(self, '_extracted_params_cache'):
            self._extracted_params_cache = {}

        # 将新参数合并到缓存中（仅更新非空值，加入类型安全检查防止NumPy数组导致闪退）
        import numpy as np
        for k, v in params.items():
            if v is not None:
                # 针对 NumPy 数组或列表，不能直接用 != "" 比较
                if isinstance(v, (np.ndarray, list)):
                    self._extracted_params_cache[k] = v
                elif isinstance(v, str) and v.strip() == "":
                    continue # 跳过空字符串
                else:
                    # 数值或已验证的非空字符串
                    self._extracted_params_cache[k] = v

        # 最终使用的参数集合 = 历史缓存 + 当前传入
        # 策略：当前传入仅在有新值时覆盖缓存，避免后续检测循环中因局部参数缺失导致 UI 闪烁或被抹除
        merged_params = self._extracted_params_cache.copy()
        for k, v in params.items():
            if v is not None:
                if isinstance(v, str) and v.strip() == "":
                    continue
                merged_params[k] = v

        valid = merged_params.get('valid', False)
        from_fallback = merged_params.get('from_fallback', False)

        # 检查手动开关
        has_manual = hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked()

        # 2. 更新状态标签
        #    缺参时必须显示「需手动输入」：Phase-1 的提示会被 Phase-2 的
        #    update_camera_params 覆盖成「手动模式」，用户就看不到还缺什么。
        effective = dict(merged_params)
        for k, v in (getattr(self, 'manual_params', {}) or {}).items():
            if v not in (None, ""):
                effective[k] = v
        missing_now = self.missing_solve_params(effective) if hasattr(self, 'missing_solve_params') else []
        if missing_now:
            status_text, status_role = "需手动输入", "danger"
        elif merged_params.get('sensor_width_assumed'):
            status_text, status_role = "传感器宽度为估值", "warning"
        elif has_manual:
            status_text, status_role = "手动模式", "accent"
        elif valid and from_fallback:
            status_text, status_role = "默认参数", "warning"
        elif valid:
            status_text, status_role = "已设置", "success"
        else:
            status_text, status_role = "未设置", "danger"

        if "参数状态" in self.camera_params:
            self.camera_params["参数状态"].setText(status_text)
            set_role(self.camera_params["参数状态"], status_role)

        # 后续所有显示逻辑统一使用 merged_params 变量
        params = merged_params

        # 更新拍摄时间显示 (支持手动优先)
        if has_manual and self.manual_params.get('timestamp'):
            ts = self.manual_params.get('timestamp')
        else:
            ts = params.get('timestamp')

        if ts:
            if hasattr(self, 'img_timestamp_label'):
                self.img_timestamp_label.setText(str(ts))
            # 同时更新可能存在的属性映射
            if hasattr(self, 'camera_params') and "拍摄时间" in self.camera_params:
                self.camera_params["拍摄时间"].setText(str(ts))

        # 1. 放大倍数 (支持手动复合格式显示)
        zoom_val = params.get('zoom_ratio')
        z_curr = params.get('zoom_current')
        z_max = params.get('zoom_max')

        if has_manual:
            if self.manual_params.get('zoom_ratio') is not None:
                zoom_val = self.manual_params.get('zoom_ratio')
            if self.manual_params.get('zoom_current') is not None:
                z_curr = self.manual_params.get('zoom_current')
            if self.manual_params.get('zoom_max') is not None:
                z_max = self.manual_params.get('zoom_max')

        if zoom_val is not None:
            if z_curr is not None and z_max is not None:
                # 显式显示复合格式
                self.camera_params["放大倍数"].setText(f"{z_curr:.2f}/{z_max:.2f} ×{zoom_val:.1f}")
            else:
                self.camera_params["放大倍数"].setText(f"{zoom_val:.1f}×")
        else:
            self.camera_params["放大倍数"].setText("--")

        # 2. 云台角度 (水平/俯仰)
        p_val = params.get('pan_deg')
        t_val = params.get('tilt_deg', 0)

        if has_manual:
            if self.manual_params.get('pan_deg') is not None:
                p_val = self.manual_params.get('pan_deg')
            if self.manual_params.get('tilt_deg') is not None:
                t_val = self.manual_params.get('tilt_deg')

        if p_val is not None:
            # 兼容带有方向信息的显示
            direction = params.get('direction', "")
            d_angle = params.get('direction_angle')
            t_val_safe = t_val if t_val is not None else 0.0 # 增加安全检测

            if d_angle is not None and not has_manual: # 手动模式不显示方向补偿，除非逻辑需要
                self.camera_params["云台水平角"].setText(f"{p_val:.3f}° / {t_val_safe:+.3f}° {direction}{d_angle:.2f}°")
            else:
                self.camera_params["云台水平角"].setText(f"{p_val:.3f}° / {t_val_safe:+.3f}°")
        else:
            self.camera_params["云台水平角"].setText("-- / --")

        # 3. 视场角 (FOV)
        fov_val = params.get('fov_w_deg') or params.get('fov_deg')
        if has_manual and self.manual_params.get('fov_w_deg') is not None:
            fov_val = self.manual_params.get('fov_w_deg')

        if fov_val is not None:
            self.camera_params["视场角"].setText(f"{fov_val:.2f}°")
        else:
            self.camera_params["视场角"].setText("--")

        # 焦距
        if has_manual and self.manual_params.get('f_mm') is not None:
            f_mm = self.manual_params.get('f_mm')
            self.camera_params["物理焦距"].setText(f"{f_mm:.0f}mm")
        else:
            f_mm = params.get('f_mm')
            if f_mm is not None:
                self.camera_params["物理焦距"].setText(f"{f_mm:.0f}mm")
            else:
                self.camera_params["物理焦距"].setText("--")

        W_img = params.get('W_img', 0)
        H_img = params.get('H_img', 0)
        if W_img > 0 and H_img > 0:
            # 如果启用了超分且尺寸发生了变化，在括号中显示处理后的分辨率
            size_info = params.get('size_info')
            if size_info and size_info.get('processed_size'):
                h_proc, w_proc = size_info['processed_size']
                if w_proc != W_img or h_proc != H_img:
                    self.camera_params["图像分辨率"].setText(f"{W_img}×{H_img} (超分: {w_proc}×{h_proc})")
                else:
                    self.camera_params["图像分辨率"].setText(f"{W_img}×{H_img}")
            else:
                self.camera_params["图像分辨率"].setText(f"{W_img}×{H_img}")
        else:
            self.camera_params["图像分辨率"].setText("--")

        # ── 新增：实时更新显示距离 ──
        # 距离来源的优先级：AIS → OCR（图中激光测距）→ 手动 → 无
        source_key = str(params.get('laser_distance_source') or params.get('distance_source') or '')
        source_text = {
            'ais': "AIS", 'ocr': "OCR", 'manual': "手动",
            'fixed': "固定值", 'serial': "激光雷达", 'network': "网络测距",
            'hardware': "硬件测距", 'none': "无",
        }.get(source_key, source_key or "OCR")

        if getattr(self, '_ais_tracking_active', False) and getattr(self, 'distance_m', 0) > 0:
            dist_to_show = self.distance_m
            source = "AIS"
        # 其次使用探测器上报的实际距离 (手动模式或 OCR 自动完成模式)
        elif params.get('used_distance') is not None:
            dist_to_show = params['used_distance']
            source = source_text
        else:
            dist_to_show = params.get('laser_distance')
            source = source_text

        if dist_to_show is not None:
            if float(dist_to_show or 0) > 0:
                self.laser_distance_label.setText(self._format_distance(dist_to_show))
                # 同步更新框二的状态文字（保持全局连动）
                if source == "AIS":
                    self.ais_result_label.setText(f"✅ 距离: {dist_to_show:.1f} m (动态同步中)")
                    set_role(self.ais_result_label, "success")
            else:
                # 没有距离 → 明确提示"没有距离，无法计算高度"
                self.laser_distance_label.setText("无距离")
                self.ais_result_label.setText("❌ 没有距离，无法计算高度")
                set_role(self.ais_result_label, "danger")

        # ── 新增：自动将提取值预填充到手动输入框 ──
        # 仅在非手动模式下进行预填充，即用户尚未接管控制权时，方便用户随时开启手动修改
        if not has_manual and hasattr(self, 'manual_input_widgets'):
            # 物理焦距
            f_val = params.get('f_mm')
            if f_val is not None:
                self.manual_input_widgets['f_mm'].setText(f"{f_val:.1f}")
            # 视场角
            fov_ext = params.get('fov_w_deg') or params.get('fov_deg')
            if fov_ext is not None:
                self.manual_input_widgets['fov_w_deg'].setText(f"{fov_ext:.2f}")
            # 放大倍数 (复合格式)
            if params.get('zoom_ratio') is not None:
                zr, zc, zm = params.get('zoom_ratio'), params.get('zoom_current'), params.get('zoom_max')
                if zc is not None and zm is not None:
                    self.manual_input_widgets['zoom_ratio'].setText(f"{zc:.2f}/{zm:.2f}/{zr:.1f}")
                else:
                    self.manual_input_widgets['zoom_ratio'].setText(f"{zr:.1f}")
            # 激光距离 (新增)
            ldist = params.get('laser_distance')
            if ldist is not None:
                self.manual_input_widgets['laser_distance'].setText(f"{ldist:.1f}")
            # 拍摄时间
            if ts:
                self.manual_input_widgets['timestamp'].setText(str(ts))
            # 云台角度 (水平/俯仰)
            if params.get('pan_deg') is not None:
                p_ext = params['pan_deg']
                t_ext = params.get('tilt_deg')
                t_ext_safe = t_ext if t_ext is not None else 0.0
                self.manual_input_widgets['pan_deg'].setText(f"{p_ext:.2f}/{t_ext_safe:+.2f}")
            # 分辨率
            W_ext, H_ext = params.get('W_img', 0), params.get('H_img', 0)
            if W_ext > 0 and H_ext > 0:
                self.manual_input_widgets['resolution'].setText(f"{W_ext}x{H_ext}")

    def _attitude_status_html(self, T) -> str:
        """
        姿态改正状态提示条

        * 还没有远景参考帧 → "等待远距离参考图像…"（改正延后开始）
        * 已经有远景参考帧 → "姿态改正进行中…"

        :return: HTML 片段；没有状态时返回空串
        """
        detector = getattr(self, 'detector', None)
        if detector is None:
            return ''
        try:
            details = detector.get_error_correction_details() or {}
        except Exception:
            return ''
        ref = details.get('attitude_reference')
        if not ref:
            return ''
        status = str(ref.get('status') or '')
        if status in ('ready', 'ready_near'):
            icon, color, bg = '✓', T['success'], T['success_soft']
        elif status == 'no_reference':
            # 没有参考图片 → 明确提示"不做姿态改正"
            icon, color, bg = '⊘', T['warning'], T['warning_soft']
        elif status in ('waiting_far', 'no_candidate'):
            icon, color, bg = '⏳', T['warning'], T['warning_soft']
        else:
            return ''
        message = str(ref.get('message') or '')
        fs = font_px('font_caption')
        return (f"<div style='background: {bg}; color: {color}; "
                f"border: 1px solid {color}; border-radius: 8px; "
                f"padding: 6px 10px; margin-bottom: 10px; font-size: {fs}px;'>"
                f"{icon} {message}</div>")

    def update_ships_info(self, ships_info, roi_results=None):
        """更新船舶检测结果

        :param ships_info: 全幅自动检测到的船
        :param roi_results: 手动检测框内的检测结果
            （:meth:`ShipDetector.detect_in_rois` 的返回值）。
            框内检出的船也要在结果面板里显示出来，
            否则界面上只画了框、看不到测量结果。
        """
        # 记一份：切换主题时富文本要用新配色的内联样式重画一遍
        self._last_ships_info = list(ships_info) if ships_info else []
        self._last_roi_results = list(roi_results) if roi_results else []
        T = html_tokens()

        # 收集手动检测框里检出的船（带上是第几个框）
        roi_ships = []
        for roi in (roi_results or []):
            try:
                roi_index = int(roi.get('roi_index', 0) or 0)
            except (TypeError, ValueError):
                roi_index = 0
            for ship in (roi.get('ships') or []):
                roi_ships.append((ship, roi_index))

        if not ships_info and not roi_ships:
            fs_sub = font_px('font_subhead')
            fs_cap = font_px('font_caption')
            html = f"""
                <div style='text-align: center; padding: 32px 20px; color: {T['text3']};'>
                    <p style='font-size: {fs_sub}px; font-weight: 600; color: {T['text2']};'>暂无检测结果</p>
                    <p style='font-size: {fs_cap}px; margin-top: 6px;'>请导入图片或视频开始检测</p>
                </div>
            """
            self._set_ships_html(html)
            return

        # 构建结果文本
        html = self._attitude_status_html(T)

        for i, ship in enumerate(ships_info):
            html += self._ship_card_html(ship, i, T, title=f"船舶 {i + 1}")

        # 手动检测框内检出的船：单独一组，标题写清楚来源
        seen = {}
        for ship, roi_index in roi_ships:
            seen[roi_index] = seen.get(roi_index, 0) + 1
            html += self._ship_card_html(
                ship, seen[roi_index] - 1, T,
                title=f"检测框 {roi_index + 1} 内船舶 {seen[roi_index]}",
                from_roi=True)

        self._set_ships_html(html)

    def _set_ships_html(self, html: str) -> None:
        """写入结果面板的富文本 —— **内容没变就不重设**

        ``setHtml()`` 会让 Qt 重新解析整段富文本并重排版，是界面上最贵的
        操作之一。视频模式下检测频率是 1 Hz 而帧率是 30 Hz，
        非检测帧上这份内容其实**一个像素都没变**，
        不做这个判断就等于每帧白重排一次版。
        """
        if getattr(self, '_last_ships_html', None) == html:
            return
        self._last_ships_html = html
        self.ships_result_text.setHtml(html)

    def _ship_card_html(self, ship, index, T, title="", from_roi=False):
        """生成单艘船的结果卡片 HTML

        排版按用户给的样例（第二十四轮定稿）：**三行，每行若干项同行排布**，
        每一项写成「标签：数值」：

            船舶 1   置信度：85%   高度：24.04 m   MMSI：413289060
            原始高度：21.39 m   测量高度：24.04 m   平滑高度：23.77 m
            改正量：+2.6497 m (+12.39%)   距离：1108 m   水线方法：光流法   水线置信度：36%

        实现要点：
        · **不用表格、更不用 colspan** —— Qt 富文本会把跨列内容压成竖排中文；
          这里用三个 ``<div>`` 当行，行间用 ``border-bottom`` 分隔。
        · 每一项整体 ``white-space: nowrap``，保证「标签：数值」不会被拆到两行；
          但**整行仍然可以换行**（面板变窄时换行，而不是横向溢出）。
        · 不再出现检测框像素坐标。

        :param ship: 检测结果
        :param index: 序号（从 0 开始）
        :param T: 颜色令牌
        :param title: 卡片标题
        :param from_roi: 是否来自手动检测框（用不同颜色区分）
        """
        # ---- 高度 ----
        if ship.height > 0:
            height_text = f"{ship.height:.2f} m"
        else:
            height_text = "未计算"

        # 原始高度（检测框像素口径直接换算出来的改正前高度）
        raw_height_text = f"{ship.raw_height:.2f} m" if ship.raw_height > 0 else "--"

        # 距离
        distance_text = (f"{ship.used_distance:.0f} m"
                         if ship.used_distance > 0 else "--")

        # 改正量 - 用语义色标注（正/负号决定用强调色还是成功色）
        correction_text = "--"
        if ship.error_analysis:
            correction_amount = ship.error_analysis.get('correction_amount', 0)
            correction_ratio = ship.error_analysis.get('correction_ratio', 0)
            if abs(correction_amount) > 0.0001:
                c_color = T['accent'] if correction_amount >= 0 else T['warning']
                correction_text = (f"<span style='color: {c_color}; font-weight: 600;'>"
                                   f"{correction_amount:+.4f} m "
                                   f"({correction_ratio:+.2f}%)</span>")

        # 高度高亮显示
        #
        # 超过桥梁净空阈值时换成告警色并加「⚠超限」角标，
        # 让操作员一眼看到哪条船有撞桥风险。
        #
        # 第二十三轮起卡片改成"四列三行"的紧凑网格，格子很窄 ——
        # 高度值不再用整块胶囊底色（底色一换行就很难看），
        # 改成**强调色数字 + 独立的 ⚠超限 小角标**。
        threshold = 0.0
        detector = getattr(self, 'detector', None)
        if detector is not None:
            threshold = float(getattr(detector, 'bridge_threshold_m', 0.0) or 0.0)
        over = threshold > 0 and ship.height > threshold

        if ship.height > 0:
            height_display = (f"<span style='color: {T['accent']}; font-weight: 600;'>"
                              f"{ship.height:.2f} m</span>")
        else:
            height_display = (f"<span style='color: {T['danger']}; font-weight: 600;'>"
                              f"未计算</span>")
        if over:
            height_display += (f" <span style='background: {T['danger_soft']}; "
                               f"color: {T['danger']}; padding: 1px 5px; "
                               f"border-radius: 8px; font-weight: 600;'>⚠超限</span>")

        # 航迹信息（目标跟踪）：优先显示 MMSI（统一身份标识，跨会话不变），
        # 没有 MMSI 时才退回会话内的航迹号
        track_value = "--"
        track_color = T['text3']
        track_id = getattr(ship, 'track_id', None)
        mmsi = str(getattr(ship, 'mmsi', '') or '').strip()
        status_cn = {'tentative': '暂定', 'confirmed': '确认',
                     'lost': '丢失', 'removed': '已移除'}.get(
                         str(getattr(ship, 'track_status', '') or ''), '')
        # 手动检测框里的船：航迹号是"框内局部号"，要标明是哪个框
        # （自动检测的船 roi_index = -1，**不能**当成"框 0 内的船"，
        #   否则所有自动检测的船都会显示成"框0 内"，把真正的航迹号顶掉）
        roi_idx = getattr(ship, 'roi_index', None)
        roi_tid = getattr(ship, 'roi_track_id', None)
        if mmsi:
            track_value = mmsi
            track_color = T['accent']
            track_label = "MMSI"
        elif roi_idx is not None and int(roi_idx) >= 0:
            prefix = f"框{int(roi_idx) + 1} 内"
            if roi_tid is not None and int(roi_tid) >= 0:
                prefix += f" #{int(roi_tid)}"
            track_value = prefix
            track_color = T['warning']
            track_label = "航迹"
        elif track_id is not None and track_id >= 0:
            track_value = f"#{track_id}" + (f" {status_cn}" if status_cn else "")
            track_color = T['text2']
            track_label = "航迹"
        else:
            track_label = "MMSI"

        # 平滑高度（时序滤波后的稳定值）
        smooth_text = "--"
        smoothed = getattr(ship, 'smoothed_height', None)
        if smoothed is not None and smoothed > 0:
            smooth_text = f"{smoothed:.2f} m"

        # 水线检测方法（视频走光流法，图片走密度塌陷法）
        #
        # 两种方法**不等价**，界面必须写清楚用的是哪一种，
        # 否则用户看到"视频里能测高、图片里测不准"时会以为是随机波动。
        edge_info = getattr(ship, 'edge_info', None) or {}
        wl_method = str(edge_info.get('waterline_method') or '')
        wl_method_text = {'optical_flow': '光流法',
                           'density_collapse': '密度塌陷法'}.get(wl_method, '--')
        wl_conf = edge_info.get('waterline_confidence')
        try:
            wl_conf_text = (f'{float(wl_conf):.0%}'
                            if wl_conf is not None else '--')
        except (TypeError, ValueError):
            wl_conf_text = '--'

        # ---- 双判据融合（第二十八轮需求3）------------------------------
        #
        # 视频链路上水线由"光流水线 + 结构密度塌陷法"两个判据融合给出，
        # 界面必须写清楚是**融合**还是**哪一个主导**、两者差多少像素，
        # 否则用户看到数值变化时无从判断是判据在动还是目标在动。
        wl_fusion = edge_info.get('waterline_fusion') or {}
        wl_mode = str(wl_fusion.get('mode') or '')
        wl_fusion_text = '--'
        if wl_mode == 'averaged':
            try:
                _delta = float(wl_fusion.get('delta_px') or 0.0)
            except (TypeError, ValueError):
                _delta = 0.0
            wl_method_text = '光流法（双判据融合）'
            wl_fusion_text = f'两判据一致 Δ{_delta:.1f}px'
        elif wl_mode == 'optical_flow':
            wl_method_text = '光流法'
            wl_fusion_text = '光流主导'
        elif wl_mode == 'density_collapse':
            wl_method_text = '密度塌陷法'
            wl_fusion_text = '密度主导'

        # ---- 透视交叉校验（第二十八轮需求7）--------------------------
        #
        # 交付口径是平行投影 H = h·d/f，它忽略"上下边缘到光轴的视角差"。
        # 船离光轴远或相机有俯仰时，这是一个**系统性**偏差，
        # 误差改正器纠正不了。这里把逐点射线模型的对照结果报出来，
        # 偏差大时用告警色提示，避免"数字看着准、其实有偏"。
        persp_text = '--'
        persp_color = T['text']
        try:
            _dev = float(getattr(ship, 'perspective_deviation_pct', 0.0) or 0.0)
        except (TypeError, ValueError):
            _dev = 0.0
        if abs(_dev) >= 0.5:
            try:
                _ray = float(getattr(ship, 'ray_model_height', 0.0) or 0.0)
            except (TypeError, ValueError):
                _ray = 0.0
            persp_text = f'{_dev:+.1f}%（射线模型 {_ray:.2f} m）'
            if abs(_dev) >= 3.0:
                persp_color = T['warning']

        # 富文本里的字号也要跟缩放走 —— 否则缩到 150% 时卡片标题
        # 仍是 13px（周围控件都变大了），视觉上就是"字体出格"。
        fs_body_html = font_px('font_body')
        fs_caption_html = font_px('font_caption')

        # ---- 行样式 --------------------------------------------------
        # 第二十四轮定稿的排版：**三行，每行若干项同行**，每项「标签：数值」。
        #
        #   船舶 1   置信度：85%   高度：24.04 m   MMSI：413289060
        #   原始高度：21.39 m   测量高度：24.04 m   平滑高度：23.77 m
        #   改正量：+2.6497 m (+12.39%)   距离：1108 m   水线方法：光流法   水线置信度：36%
        #
        # · **不用表格**（更不用 colspan）—— Qt 富文本会把跨列内容压成竖排中文；
        #   三个 ``<div>`` 当行，行间用 ``border-bottom`` 分隔。
        # · 每一项整体 nowrap（「标签：数值」不被拆行），
        #   但整行仍然可以换行 —— 面板再窄宁可换行，也不要横向溢出。
        # · 项与项之间用不换行空格拉开（普通空格在 HTML 里会被折叠）。
        gap = '&nbsp;&nbsp;&nbsp;'
        row_style = (f"padding: 5px 0; font-size: {fs_caption_html}px; "
                     f"color: {T['text']}; line-height: 150%;")
        sep_style = f"border-bottom: 1px solid {T['border']};"

        def _item(label, value_html):
            """一项：「标签：数值」，整体不换行"""
            return (f"<span style='white-space: nowrap;'>"
                    f"<span style='color: {T['text3']};'>{label}：</span>"
                    f"<span style='color: {T['text']};'>{value_html}</span>"
                    f"</span>")

        mmsi_display = (f"<span style='color: {track_color}; font-weight: 600;'>"
                        f"{track_value}</span>")

        # 手动检测框里检出的船用另一种颜色区分，避免和自动检测混在一起
        card_accent = T['warning'] if from_roi else T['accent']
        card_title = title or f"船舶 {index + 1}"

        # 第 1 行：船号 + 置信度 + 高度 + MMSI
        row1 = (
            f"<span style='font-weight: 600; font-size: {fs_body_html}px; "
            f"color: {T['text']}; white-space: nowrap;'>{card_title}</span>"
            + gap
            + _item("置信度", f"{ship.confidence:.0%}")
            + gap
            + _item("高度", height_display)
            + gap
            + _item(track_label, mmsi_display)
        )
        # 第 2 行：三个高度口径
        row2 = (
            _item("原始高度", raw_height_text)
            + gap
            + _item("测量高度", height_text)
            + gap
            + _item("平滑高度", smooth_text)
        )
        # 第 3 行：改正量 + 距离 + 水线信息
        row3 = (
            _item("改正量", correction_text)
            + gap
            + _item("距离", distance_text)
            + gap
            + _item("水线方法", wl_method_text)
            + gap
            + _item("水线置信度", wl_conf_text)
        )
        # 第 4 行：双判据融合明细 + 透视交叉校验（第二十八轮）
        row4 = (
            _item("水线判据", wl_fusion_text)
            + gap
            + f"<span style='white-space: nowrap;'>"
              f"<span style='color: {T['text3']};'>透视偏差：</span>"
              f"<span style='color: {persp_color};'>{persp_text}</span>"
              f"</span>"
        )

        html = f"""
        <div style='background: {T['surface']}; border: 1px solid {T['border']};
                    border-top: 3px solid {card_accent};
                    border-radius: 12px; padding: 2px 14px 10px 14px; margin-bottom: 12px;'>
            <div style='{row_style}{sep_style}'>{row1}</div>
            <div style='{row_style}{sep_style}'>{row2}</div>
            <div style='{row_style}{sep_style}'>{row3}</div>
            <div style='{row_style}'>{row4}</div>
        </div>
"""

        # 检测框像素坐标：**不再展示**。
        # 交付要求"直接删除该条检测框坐标信息" —— 坐标对操作员没有意义，
        # 画面上本来就有检测框，画中画/数据库里也留有原始坐标。

        if from_roi:
            # 手动框内的船不落正式测量记录，标注出来免得和正式结果混淆
            html += (f"<div style='{row_style}'>"
                     f"<span style='color: {T['warning']};'>"
                     f"来源 手动检测框内检测（补充检测，不计入正式测量记录）"
                     f"</span></div>")

        return html

    def _update_error_panel(self, ships_info, error_details=None):
        """更新误差修正面板"""
        if error_details is None:
            error_details = {}

        # 兜底：图片检测路径的 debug_info 里不一定带误差改正详情，
        # 姿态改正状态（等待远景 / 进行中）必须每帧都能显示，
        # 所以缺哪项就向检测器现取哪项。
        if 'attitude_reference' not in (error_details or {}):
            detector = getattr(self, 'detector', None)
            if detector is not None:
                try:
                    fresh = detector.get_error_correction_details() or {}
                except Exception:
                    fresh = {}
                if fresh:
                    merged = dict(fresh)
                    merged.update(error_details)
                    error_details = merged

        # 记一份：切换主题时富文本要用新配色的内联样式重画一遍
        self._last_error_details = dict(error_details)

        self.error_panel.update_error_details(error_details, ships_info)

        # 改正状态提示（等待远景 / 改正进行中）每帧刷新
        try:
            self._refresh_correction_status()
        except Exception:
            pass

    def _refresh_html_panels(self) -> None:
        """
        主题切换后重画富文本区域

        QSS 管不到 ``setHtml()`` 里的内联颜色，所以切主题时
        检测结果卡片、误差面板里的 HTML 必须重新生成一遍，
        否则会出现"深色界面里嵌着白底卡片"的割裂感。
        """
        ships = getattr(self, '_last_ships_info', None)
        roi_results = getattr(self, '_last_roi_results', None)
        try:
            if ships is not None:
                self.update_ships_info(ships, roi_results)
        except Exception as exc:
            print(f"[主题] 重画检测结果失败: {exc}")
        try:
            details = getattr(self, '_last_error_details', None)
            if details is not None:
                self._update_error_panel(ships or [], details)
        except Exception as exc:
            print(f"[主题] 重画误差面板失败: {exc}")

    def _add_measurement_record(self, ships_info, params):
        """添加测量记录到历史"""
        self._measurement_write_error = ''
        timestamp = QDateTime.currentDateTime().toString("hh:mm:ss")
        self.history_panel.add_measurement(timestamp, ships_info, params)

        # 精度统计采样（独立于下面的数据库写入：即使参数不完整，
        # 时序抖动这类"精密度"指标也算得出来，不该被一起丢掉）
        self._record_metric_samples(ships_info, params)

        # 偏好：是否自动入库
        if not self._pref_flag('autosave_to_db', True):
            return

        # 新增：写入数据库
        if ships_info and params:
            #3.22 23 23更新
            # 新增：写入数据库
            # 1. 基础验证：确保有船舶信息和参数
            if not ships_info or not params:
                return

            # 2. 参数有效性验证：确保参数中包含必要字段
            required_params = ['f_mm', 'fov_w_deg', 'pan_deg', 'tilt_deg']
            if not all(key in params for key in required_params):
                print(f"[数据库写入] 参数不完整，跳过写入")
                return

            # 3. 船舶信息验证：确保至少有一艘船舶且高度有效
            valid_ships = [ship for ship in ships_info if ship.height > 0 and ship.confidence > 0]
            if not valid_ships:
                print(f"[数据库写入] 没有有效的船舶数据，跳过写入")
                return
            # 4. 判断当前是图片模式还是视频模式
            # 逻辑：优先检查是否有正在运行的视频线程，如果有，则视为视频模式
            is_video_mode = False
            if hasattr(self, 'video_thread') and self.video_thread is not None and self.video_thread.isRunning():
                is_video_mode = True

            # 2. 获取当前文件路径
            current_file = None
            if is_video_mode:
                # 视频模式：从视频线程获取路径
                if hasattr(self, 'video_thread') and self.video_thread:
                    current_file = self.video_thread.video_path
            else:
                # 图片模式：从主窗口获取路径
                current_file = self.current_image_path

            # 只有获取到了有效文件路径才进行数据库操作
            if current_file:
                for ship in valid_ships:
                    try:
                        # 3. 根据模式决定填入哪个字段
                        img_path = current_file if not is_video_mode else None
                        vid_path = current_file if is_video_mode else None

                        # 4. 获取OSD时间戳
                        osd_time = self.img_timestamp_label.text().strip()
                        if osd_time == "--":
                            osd_time = None

                        # 5. 获取 MMSI —— 统一身份标识
                        #
                        # 优先用检测器里锁定的目标船号（用户在 AIS 框里输入过就同步过去了），
                        # 其次退回输入框，最后才用 '0' 表示"未指定"。
                        # 不再受 _ais_tracking_active 限制：只要有船号就该记上，
                        # 否则同一艘船的记录会散成一片，查不到。
                        current_mmsi = '0'
                        detector = getattr(self, 'detector', None)
                        detector_mmsi = str(getattr(detector, 'mmsi', '') or '').strip()
                        if detector_mmsi:
                            current_mmsi = detector_mmsi
                        elif hasattr(self, 'ais_mmsi_edit'):
                            current_mmsi = self.ais_mmsi_edit.text().strip() or '0'
                        ship_mmsi = str(getattr(ship, 'mmsi', '') or '').strip()
                        if ship_mmsi:
                            current_mmsi = ship_mmsi

                        # 6. 关键修改：显式指定 source_type 和 custom_timestamp
                        source_type = 'video' if is_video_mode else 'image'

                        # 7. 航迹标识：让这条记录能按航迹检索，
                        #    也能在「数据库查询」里选中一条航迹去做统计
                        track_uid = ''
                        try:
                            tid = int(getattr(ship, 'track_id', -1))
                            store = getattr(self.detector, 'track_store', None)
                            if store is not None and tid >= 0:
                                track_uid = store.track_uid(tid)
                        except Exception:
                            track_uid = ''

                        self.db_manager.insert_measurement(
                            raw_height=ship.raw_height,
                            corrected_height=ship.height,
                            confidence=ship.confidence,
                            laser_distance=ship.used_distance,
                            focal_length_mm=params.get('f_mm') or 0,
                            fov_deg=params.get('fov_w_deg') or 0,
                            pan_deg=params.get('pan_deg') or 0,
                            tilt_deg=params.get('tilt_deg') or 0,
                            image_path=img_path,
                            video_path=vid_path,
                            source_type=source_type,
                            mmsi=current_mmsi,
                            track_uid=track_uid,
                            notes='距离来源=' + str(params.get('distance_source') or 'unknown'),
                            custom_timestamp=params.get('timestamp') or osd_time
                        )
                    except Exception as e:
                        self._measurement_write_error = f"⚠ 测量记录写入失败：{e}"
                        self.status_label.setText(self._measurement_write_error)
                        print(self._measurement_write_error)

    def _pref_flag(self, name: str, default: bool = True) -> bool:
        """读一个布尔偏好；取不到就用默认值"""
        prefs = getattr(self, 'prefs', None)
        if prefs is None:
            return default
        try:
            return bool(getattr(prefs, name, default))
        except Exception:
            return default

    def _record_metric_samples(self, ships_info, params):
        """
        把本次测量登记到「精度统计」面板

        采集两样东西：
        * 改正前 / 改正后的高度（用于对比误差改正的收益）
        * 时序抖动（相对该航迹此前若干帧均值的偏差）
        """
        panel = getattr(self, 'stats_panel', None)
        if panel is None or not ships_info:
            return
        # 偏好：是否采集精度样本
        if not self._pref_flag('record_metric_samples', True):
            return
            return

        try:
            is_video_mode = bool(
                getattr(self, 'video_thread', None) is not None
                and self.video_thread.isRunning()
            )
            source_type = 'video' if is_video_mode else 'image'
            if is_video_mode:
                source_path = getattr(self.video_thread, 'video_path', '') or ''
            else:
                source_path = getattr(self, 'current_image_path', '') or ''

            session_id = ''
            try:
                store = getattr(self.detector, 'track_store', None)
                session_id = getattr(store, 'session_id', '') or ''
            except Exception:
                session_id = ''
            if not session_id:
                session_id = source_path or 'image'

            # 时间戳优先用 OSD 上的拍摄时间
            timestamp = ''
            try:
                osd_time = self.img_timestamp_label.text().strip()
                if osd_time and osd_time != '--':
                    timestamp = osd_time
            except Exception:
                timestamp = ''
            if not timestamp:
                timestamp = QDateTime.currentDateTime().toString('yyyy-MM-dd hh:mm:ss')

            # detected_at = **本次检测发生**的时刻，与画面上的 OSD 时间无关。
            # 同一段视频被反复检测时，靠这一列就能逐条区分。
            detected_at = QDateTime.currentDateTime().toString('yyyy-MM-dd HH:mm:ss')

            use_correction = bool(getattr(self.detector, 'use_error_correction', False))
            frame_index = int(getattr(self.detector, '_frame_index', 0) or 0)

            for ship in ships_info:
                try:
                    track_uid = ''
                    try:
                        tid = int(getattr(ship, 'track_id', -1))
                        store = getattr(self.detector, 'track_store', None)
                        if store is not None and tid >= 0:
                            # track_uid 由"会话号:航迹号"拼成，全局唯一
                            track_uid = store.track_uid(tid)
                    except Exception:
                        track_uid = ''

                    panel.record_ship(
                        ship,
                        session_id=session_id,
                        source_type=source_type,
                        source_path=source_path,
                        timestamp=timestamp,
                        detected_at=detected_at,
                        frame_index=frame_index,
                        track_uid=track_uid,
                        error_correction=use_correction,
                    )
                except Exception as exc:
                    print(f"[精度统计] 采样失败: {exc}")

            # 只在有新增样本时刷新图表，避免每帧重绘
            try:
                panel.refresh()
            except Exception:
                pass
        except Exception as exc:
            print(f"[精度统计] 登记指标失败: {exc}")

    def _refresh_model_list(self, select_path: str = "") -> int:
        """
        重新扫描 ``models/`` 目录，刷新模型下拉框

        约定：检测模型统一放在项目根下的 ``models/`` 目录，
        界面直接列出目录里的权重供选择（``best.pt`` 排在最前）。

        :param select_path: 需要选中的权重路径（可选）
        :return: 下拉框里的模型条目数
        """
        if not hasattr(self, "model_combo"):
            return 0

        current = select_path or (self.model_combo.currentData() or "")
        # 记下当前选中的文件名，避免刷新后跳回默认项
        current_name = ""
        for i in range(self.model_combo.count()):
            if self.model_combo.itemData(i) == current:
                current_name = self.model_combo.itemText(i)
                break

        # 清空全部条目（下拉里只有 models/ 里真实存在的权重）
        while self.model_combo.count() > 0:
            self.model_combo.removeItem(self.model_combo.count() - 1)

        models = list_model_files()
        for name, path in models:
            self.model_combo.addItem(name, path)
            # 下拉框宽度有限，完整路径放到提示气泡里
            idx = self.model_combo.count() - 1
            self.model_combo.setItemData(idx, path, Qt.ToolTipRole)

        # 恢复选中项
        target_index = -1
        for i in range(self.model_combo.count()):
            data = self.model_combo.itemData(i)
            if (select_path and data == select_path) or \
                    (current_name and self.model_combo.itemText(i) == current_name):
                target_index = i
                break
        if target_index >= 0:
            self.model_combo.setCurrentIndex(target_index)
        elif self.model_combo.count() > 0:
            # 没有可恢复的旧选择 → 选中列表里的第一个权重
            # （用户可以自己改；不选时也按这个权重跑）
            self.model_combo.setCurrentIndex(0)

        return len(models)

    def _import_custom_model(self):
        """导入自定义模型文件"""
        from PyQt5.QtWidgets import QFileDialog
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "模型文件 (*.pt *.pth);;所有文件 (*)"
        )
        if file_path:
            model_name = os.path.basename(file_path)
            index = self.model_combo.findData(file_path)
            if index < 0:
                self.model_combo.addItem(model_name, file_path)
                index = self.model_combo.count() - 1
                self.model_combo.setItemData(index, file_path, Qt.ToolTipRole)
            self.model_combo.setCurrentIndex(index)
            if self.current_model_path == file_path:
                self.status_label.setText(f"已导入模型: {model_name}")
                set_role(self.status_label, "accent")

    def _on_model_changed(self, index):
        """模型切换处理"""
        model_data = self.model_combo.itemData(index)
        if not model_data:
            # 下拉里一个权重都没有：保持现状，由检测器用兜底权重
            return
        try:
            self.detector.load_model(model_data)
        except Exception as exc:
            self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(self.model_combo.findData(self.current_model_path))
            self.model_combo.blockSignals(False)
            self.status_label.setText(f"切换模型失败，保留原模型：{exc}")
            set_role(self.status_label, "danger")
            return
        self.current_model_path = model_data
        model_name = self.model_combo.currentText()
        self.status_label.setText(f"已加载: {model_name}")
        set_role(self.status_label, "accent")

    def _set_freq_hint(self, text: str) -> None:
        """更新检测频率的提示文字

        第二十轮起频率下拉挪到了媒体按钮行，那一行放不下说明标签了，
        提示改为挂在下拉框的 tooltip 上（悬停即可看到）。
        """
        combo = getattr(self, 'freq_combo', None)
        if combo is None:
            return
        combo.setToolTip(f'检测频率：{text}（每秒检测几次）')

    def _on_freq_changed(self, index):
        """检测频率切换处理（Hz：每秒检测N次）"""
        freq_text = self.freq_combo.currentText()
        # Hz格式: 1Hz=每秒1次, 2Hz=每秒2次, 5Hz=每秒5次, 10Hz=每秒10次

        # 解析频率值（Hz）
        #
        # 第二十八轮需求4：**优先读 item data**。
        # 以前这里只按文字解析（"1HZ" in "10HZ" 之类），
        # 文字一改（比如写成 "1 Hz"）就整条失效；
        # 现在条目自带整型 data，直接取，取不到再退回文字解析。
        old_hz = self.detect_hz
        hz = None
        try:
            data = self.freq_combo.itemData(index)
            if data is not None:
                hz = int(data)
        except (TypeError, ValueError):
            hz = None
        if hz is None:
            upper = freq_text.upper().replace(' ', '')
            if "1HZ" in upper:
                hz = 1
            elif "2HZ" in upper:
                hz = 2
            elif "5HZ" in upper:
                hz = 5
            elif "10HZ" in upper:
                hz = 10
        if hz is not None and hz > 0:
            self.detect_hz = hz

        panel = getattr(self, 'settings_panel', None)
        if panel is not None:
            panel.freq_combo.setCurrentIndex(panel.freq_combo.findData(self.detect_hz))

        print(f"[频率切换] 从 {old_hz}Hz 切换到 {self.detect_hz}Hz")

        # 检测器也要知道新频率：程序化调用 detect_ships() 时，
        # OSD OCR 的识别节奏是按它算的（1 Hz → 每秒识别一次）。
        try:
            self.detector.set_detection_hz(self.detect_hz)
        except Exception as e:
            print(f"[频率切换] 同步检测器失败: {e}")

        self.status_label.setText(f"检测频率: {freq_text}")

        # 如果视频线程存在，直接更新检测频率（每秒检测N次）
        if hasattr(self, 'video_thread') and self.video_thread is not None:
            try:
                # 直接调用更新方法
                self.video_thread.update_detect_hz(self.detect_hz)
                print(f"[频率切换] 已更新视频线程的检测频率")
            except Exception as e:
                print(f"[频率切换] 更新失败: {e}")
        else:
            print(f"[频率切换] 视频线程不存在，跳过更新")

    def closeEvent(self, event):
        """关闭窗口时停止视频线程，并把偏好存盘"""
        settings = getattr(self, 'settings_panel', None)
        if settings is not None:
            settings.stop_background_tasks()
        self.stop_video()
        self._stop_extract_thread()
        self._disconnect_hardware()
        try:
            self._save_preferences()
        except Exception as exc:
            print(f"[偏好] 退出时保存失败: {exc}")
        event.accept()

    def _save_preferences(self) -> None:
        """把当前界面状态写回偏好文件（退出时调用）"""
        prefs = getattr(self, 'prefs', None)
        if prefs is None:
            from UI.prefs import AppPreferences
            prefs = AppPreferences.load()
            self.prefs = prefs

        # 主题与缩放
        try:
            from UI.style import get_theme, get_ui_scale
            prefs.theme = get_theme()
            prefs.ui_scale = float(get_ui_scale())
        except Exception:
            pass

        # 检测频率
        try:
            prefs.detect_hz = int(self.detect_hz)
        except Exception:
            pass

        # 上次打开的目录 / 模型
        try:
            if getattr(self, 'image_folder', None):
                prefs.last_dir = str(self.image_folder)
            elif getattr(self, 'current_image_path', None):
                prefs.last_dir = os.path.dirname(str(self.current_image_path))
        except Exception:
            pass
        try:
            combo = getattr(self, 'model_combo', None)
            if combo is not None and combo.currentData():
                prefs.last_model = str(combo.currentData())
        except Exception:
            pass
        try:
            combo = getattr(self, 'segmentation_model_combo', None)
            if combo is not None and combo.currentData():
                prefs.last_segmentation_model = str(combo.currentData())
        except Exception:
            pass

        # 窗口几何（保存成 "x,y,w,h"）
        try:
            rect = self.geometry()
            prefs.window_geometry = f'{rect.x()},{rect.y()},{rect.width()},{rect.height()}'
        except Exception:
            pass

        prefs.save()
