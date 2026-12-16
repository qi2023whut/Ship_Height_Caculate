# UI/mixins/ais_ops.py
"""
AIS 距离（mixin）

读表、查轨迹、按拍摄时间插值测距，以及"执行综合测量"流程。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403
from UI.style import set_role


class AisOpsMixin:
    """AIS 距离：读表、查轨迹、动态测距与综合测量"""

    def _ais_browse_file(self):
        """浏览并选择 AIS CSV 文件"""
        # AIS 数据**不预置在项目里**，一律由用户手动导入。
        # 文件对话框默认打开项目内的 DataBase/ais/ 目录，方便把导出的
        # AIS CSV 统一放进去再选；该目录不存在时回退到用户主目录。
        start_dir = ''
        try:
            from Core.utils.app_paths import get_ais_dir
            start_dir = get_ais_dir()
        except Exception:
            start_dir = os.path.expanduser('~')
        # 上次用过的 AIS 文件所在目录，比默认目录更省事
        # （路径本身不会出现在界面路径框里 —— 见 ui_builders 的说明）
        try:
            from UI.prefs import AppPreferences
            last = (AppPreferences.load().last_ais_csv or '').strip()
            if last and os.path.exists(last):
                start_dir = os.path.dirname(last)
        except Exception:
            pass
        path, _ = QFileDialog.getOpenFileName(
            self, "选择AIS数据文件", start_dir, "CSV Files (*.csv);;All Files (*)")
        if path:
            self.ais_csv_edit.setText(path)
            self._remember_ais_csv(path)

    def _remember_ais_csv(self, path: str) -> None:
        """把用过的 AIS 文件记进偏好，下次启动自动预填（不再写死路径）"""
        try:
            from UI.prefs import AppPreferences
            prefs = getattr(self, 'prefs', None) or AppPreferences.load()
            prefs.last_ais_csv = str(path or '')
            prefs.save()
        except Exception as exc:
            print(f"[AIS] 记住数据文件路径失败（不影响使用）: {exc}")

    def _ais_load_data(self):
        """加载 AIS CSV 数据"""
        path = self.ais_csv_edit.text().strip()
        self._invalidate_ais()
        self._ais_reader = None
        thread = getattr(self, 'video_thread', None)
        if thread:
            thread.ais_reader = None
        if not os.path.isfile(path):
            self.ais_load_status.setText("❌ 请选择有效的 AIS CSV 文件")
            set_role(self.ais_load_status, "danger")
            return
        try:
            from Core.distance.integrated_distance_calculator import AISDataReader
            self.ais_load_status.setText("⏳ 正在加载...")
            set_role(self.ais_load_status, "secondary")
            QApplication.processEvents()
            reader = AISDataReader(path)
            reader.load_data()
            self._ais_reader = reader
            self._on_mmsi_input_changed(self.ais_mmsi_edit.text())
            self.ais_load_status.setText("✅ AIS 数据加载成功")
            set_role(self.ais_load_status, "success")
            self._remember_ais_csv(path)
            # 同步更新视频线程中的 reader (如果视频正在播放)
            if hasattr(self, 'video_thread') and self.video_thread and self.video_thread.isRunning():
                self.video_thread.ais_reader = self._ais_reader

        except Exception as e:
            self.ais_load_status.setText(f"❌ 加载失败: {str(e)[:40]}")
            set_role(self.ais_load_status, "danger")

    def _invalidate_ais(self):
        """目标、文件或时间变化后，旧距离不能再参与计算。"""
        if self.distance_m and hasattr(self, 'laser_distance_label'):
            self.laser_distance_label.setText('--')
        self.distance_m = 0.0
        self._target_mmsi = ''
        self._ais_tracking_active = False
        if hasattr(self, 'ais_result_label'):
            self.ais_result_label.setText("等待同步...")
            set_role(self.ais_result_label, 'secondary')

    def _compute_ais_and_detect(self, silent=False):
        """框二按钮：根据MMSI + 图片拍摄时间，插值计算AIS距离，然后触发完整检测 (支持静默模式)"""
        self._invalidate_ais()
        # ① 检查数据基础：图片已加载 OR 正在放视频
        is_video = hasattr(self, 'video_thread') and self.video_thread and self.video_thread.isRunning()
        if not self.current_image_path and not is_video:
            # 如果都没有，才报错
            # 静默模式（OCR 自动刷新时间戳时触发）不弹模态框，只写状态栏
            if silent:
                self.status_label.setText("⚠ 请先导入图片或播放视频")
                return
            QMessageBox.warning(self, "提示", "请先导入图片或播放视频！")
            return

        # ② 检查 AIS 数据
        if not self._ais_reader or not self._ais_reader.is_loaded:
            if silent:
                self.status_label.setText("⚠ 未加载 AIS 数据文件，已跳过 AIS 距离计算")
                return
            QMessageBox.warning(self, "提示", "请先加载AIS数据文件！")
            return

        mmsi = self.ais_mmsi_edit.text().strip()
        if not mmsi:
            return

        # ④ 解析图片时间戳（从框一的拍摄时间标签获取）
        ts_str = self.img_timestamp_label.text().strip()
        target_time_ms = None

        if ts_str and ts_str != "--":
            target_time_ms = parse_timestamp_ms(ts_str)

        if target_time_ms is None:
            self._set_ais_error('拍摄时间无效，请先填写有效时间')
            return

        # ⑤ 插值计算距离
        try:
            distance_m, msg = self._ais_reader.get_interpolated_distance_at_time(
                mmsi, target_time_ms, max_time_diff_ms=300000
            )
        except Exception as e:
            self._set_ais_error(f"AIS计算异常: {e}")
            return

        if distance_m is None:
            self._set_ais_error(f"❌ {msg}")
            return

        if not np.isfinite(distance_m) or distance_m <= 0:
            self._set_ais_error('AIS 距离无效')
            return

        # ⑥ 成功 — 更新距离显示
        self.distance_m = distance_m
        self.laser_distance_label.setText(self._format_distance(distance_m))
        # 同时更新顶栏的 AIS 距离显示
        if hasattr(self, 'camera_params') and 'AIS距离' in self.camera_params:
            self.camera_params['AIS距离'].setText(self._format_distance(distance_m))

        # 结果提示**一行**显示（交付要求"显示信息不要分行"）：
        # 原来这里用 \n 把"距离"和"计算方式"拆成两行，卡片因此高出一截。
        self.ais_result_label.setText(
            f"✅ 距离: {distance_m:.1f} m · {msg}"
        )
        set_role(self.ais_result_label, "success")

        # ⑦ 同步到线程
        if is_video:
            # 视频模式：同步 MMSI 和 AIS Reader，并强制锚定基准时间（如果还没锚定）
            self.video_thread.target_mmsi = mmsi
            self.video_thread.ais_reader = self._ais_reader
            self.status_label.setText(f"✅ 已确认目标 {mmsi}，正在同步视频 AIS...")
            # 标记为锁定追踪状态
            self._ais_tracking_active = True
        else:
            # 图片模式：保存 MMSI 和 AIS Reader，供后续检测使用
            self._target_mmsi = mmsi
            self.status_label.setText(f"✅ 已同步 AIS 距离: {distance_m:.1f}m，请点击下方按钮开始检测")
            # 标记追踪激活，以便后续自动刷新
            self._ais_tracking_active = True

    def _on_mmsi_input_changed(self, text):
        """MMSI 输入框内容变化回调：自动触发距离更新 (极致防御版，杜绝闪退)"""
        try:
            # 0. 同步给检测器：MMSI 是这艘船的**统一身份标识**，
            #    界面显示、数据库记录、航迹 UID 都用它 —— 换视频也不再变。
            detector = getattr(self, 'detector', None)
            if detector is not None and hasattr(detector, 'set_target_mmsi'):
                try:
                    detector.set_target_mmsi(text.strip())
                except Exception as exc:
                    print(f"[跟踪] 同步目标船号失败: {exc}")

            # 1. 安全同步视频线程中的 MMSI
            # 使用 getattr 避免直接访问可能不存在或已被销毁的对象
            v_thread = getattr(self, 'video_thread', None)
            if v_thread and hasattr(v_thread, 'isRunning'):
                # 只有线程正在运行才同步，且需要保证此时对象未被 Python 垃圾回收
                try:
                    if v_thread.isRunning():
                        v_thread.target_mmsi = text.strip()
                        v_thread.ais_reader = getattr(self, '_ais_reader', None)

                except (RuntimeError, AttributeError):
                    pass  # 这里的 RuntimeError 通常代表 C++ 对象已被销毁

            # 2. 尝试自动计算当前画面的距离
            self._auto_update_ais_distance()

            # 3. 实时验证 MMSI 是否在库中
            m_text = text.strip()
            if not m_text:
                self.ais_mmsi_status.setText("等待输入...")
                set_role(self.ais_mmsi_status, "secondary")
            elif getattr(self, '_ais_reader', None) and self._ais_reader.is_loaded:
                # 检查输入是否在索引中 (需要确保类型一致，MMSI 在索引中通常是字符串)
                if m_text in self._ais_reader.mmsi_index or (m_text.isdigit() and int(m_text) in self._ais_reader.mmsi_index):
                    self.ais_mmsi_status.setText("✅ 目标在库中")
                    set_role(self.ais_mmsi_status, "success")
                else:
                    self.ais_mmsi_status.setText("❌ 库中无此 MMSI")
                    set_role(self.ais_mmsi_status, "danger")
            else:
                self.ais_mmsi_status.setText("⚠️ 请先加载数据文件")
                set_role(self.ais_mmsi_status, "warning")

            # 如果手动清空了 MMSI，取消追踪锁定
            if not m_text:
                self._ais_tracking_active = False
        except Exception:
            # 极致兜底：输入框逻辑绝不允许导致主程序由于任何未知异常而闪退
            pass

    def _auto_update_ais_distance(self):
        """核心：根据当前画面时间和当前 MMSI，自动更新 AIS 距离"""
        try:
            self._invalidate_ais()
            # 1. 检查数据基础
            if not getattr(self, '_ais_reader', None) or not self._ais_reader.is_loaded:
                return

            mmsi = self.ais_mmsi_edit.text().strip()
            if not mmsi or len(mmsi) < 5:
                return

            # 2. 检查时间显示标签
            if not hasattr(self, 'img_timestamp_label'):
                return
            ts_str = self.img_timestamp_label.text().strip()
            if not ts_str or ts_str == "--":
                return

            # 3. 执行计算 (静默运行)
            #    parse_timestamp_ms 内部会修复"日期与时间缺空格"这类脏数据
            target_time_ms = parse_timestamp_ms(ts_str)

            if target_time_ms:
                distance_m, msg = self._ais_reader.get_interpolated_distance_at_time(
                    mmsi, target_time_ms, max_time_diff_ms=300000
                )
                if distance_m and np.isfinite(distance_m) and distance_m > 0:
                    self._target_mmsi = mmsi
                    # ── 基本状态同步 ──
                    self.distance_m = distance_m
                    # 距离既然已经算出来了，就说明当前 MMSI + 画面时间
                    # 已经锁上了船 —— 必须把追踪锁打开。
                    # 以前只有「计算距离并检测」按钮会置位，用户若只填 MMSI
                    # 让距离自动同步，点「执行综合测量」会因为"没有距离"
                    # 被拒绝（距离明明就显示在界面上）。
                    self._ais_tracking_active = True
                    if hasattr(self, 'laser_distance_label'):
                        self.laser_distance_label.setText(self._format_distance(distance_m))
                    if hasattr(self, 'ais_result_label'):
                        status_msg = "✅ 距离: {:.1f} m (动态同步中)".format(distance_m)
                        self.ais_result_label.setText(status_msg)
                        set_role(self.ais_result_label, "success")

                else:
                    # ── 错误反馈：明确告知用户为何无法同步 (针对 16:14 等缺失数据的情况) ──
                    self.distance_m = 0
                    if hasattr(self, 'ais_result_label'):
                        self.ais_result_label.setText(f"❌ {msg}")
                        set_role(self.ais_result_label, "danger")
        except Exception as e:
            print(f"AIS 自动更新失败: {e}")

    def _set_ais_error(self, msg):
        """在框二显示 AIS 错误信息"""
        self.ais_result_label.setText(msg)
        set_role(self.ais_result_label, "danger")

    def _on_main_measure_clicked(self):
        """用户独立控制：点击触发最终的综合测量与高度计算（仅图片检测）"""
        # 视频是**逐帧自动测量**的，点这个按钮没有意义。
        # 更要紧的是：视频模式下 ``current_image_path`` 还是"打开视频前
        # 那张旧图"的路径，继续往下走会对旧图偷偷重跑一次图片检测。
        video_thread = getattr(self, 'video_thread', None)
        if video_thread is not None and callable(
                getattr(video_thread, 'isRunning', None)):
            try:
                running = bool(video_thread.isRunning())
            except Exception:
                running = False
            if running:
                self.status_label.setText(
                    "ℹ️ 视频为逐帧自动测量，无需点击本按钮；"
                    "本按钮用于图片检测：先选图 → 填好距离 → 点此按钮出高度。")
                return

        # 视频已经**播完**（线程退出）同样算视频场景：
        # 此时 current_image_path 还是"打开视频前那张旧图"的路径，
        # 继续往下走会对旧图偷偷重跑一次图片检测。
        if bool(getattr(self, '_video_session_ended', False)):
            self.status_label.setText(
                "ℹ️ 视频为逐帧自动测量，无需点击本按钮；"
                "本按钮用于图片检测：先选图 → 填好距离 → 点此按钮出高度。")
            return

        if not self.current_image_path:
            self.status_label.setText("⚠ 请先在「图片模式」下选择图片，再点击本按钮")
            return

        # distance_m 只保存当前 AIS 匹配值，绝不能把手动/OCR 距离写回其中。
        use_dist = getattr(self, 'distance_m', 0)
        source_name, distance_source = "AIS 同步距离", 'ais'
        manual = getattr(self, 'manual_override_checkbox', None)
        if manual and manual.isChecked():
            try:
                self._parse_manual_widgets()
            except ValueError as exc:
                self.status_label.setText(f'手动参数无效：{exc}')
                return
            widget = self.manual_input_widgets.get('laser_distance')
            raw = widget.text().strip() if widget is not None else ''
            dirty = getattr(self, '_manual_dirty_keys', set())
            if 'timestamp' in dirty:
                self.img_timestamp_label.setText(self.manual_input_widgets['timestamp'].text().strip())
                self._auto_update_ais_distance()
                use_dist = self.distance_m
            if not use_dist and raw and 'laser_distance' in dirty:
                try:
                    use_dist = float(raw)
                except ValueError:
                    use_dist = 0
                if not np.isfinite(use_dist) or use_dist <= 0:
                    self.status_label.setText("❌ 手动距离必须为有限正数")
                    return
                source_name, distance_source = "手动输入距离", 'manual'
        if not use_dist:
            use_dist = self._extracted_params.get('laser_distance') or 0
            source_name, distance_source = "图中激光距离", 'ocr'
            if self._extracted_params.get('laser_distance_source') in ('serial', 'network'):
                source_name = "采集时硬件距离"
                distance_source = self._extracted_params['laser_distance_source']
        if not use_dist and getattr(self, 'use_hardware', False):
            manager = self.hardware_manager
            if manager.use_hardware_laser and manager.laser_interface.is_connected():
                if manager.laser_interface.interface_type == 'simulated':
                    self.status_label.setText("⚠ 模拟激光仅供联调，不能用于测量，请输入实测距离")
                    return
                use_dist = manager.get_laser_distance() or 0
                source_name = "硬件测距"
                distance_source = manager.laser_interface.interface_type
        if not np.isfinite(use_dist) or use_dist <= 0:
            self.status_label.setText("❌ 没有有效距离，无法计算高度，请检查 AIS、手动距离、OCR 或激光设备")
            return

        self.status_label.setText(f"正在使用【{source_name}】{use_dist:.1f}m 计算高度…")
        self._image_measurement_active = True
        # ①区"距离"标签同步显示，让用户看到这次用的是哪个距离
        if hasattr(self, 'laser_distance_label'):
            self.laser_distance_label.setText(self._format_distance(use_dist))

        self._detect_with_distance(self.current_image_path, use_dist,
                                   distance_source=distance_source)

    def _detect_with_distance(self, file_path, distance_m, distance_source=None):
        """Phase-2: 带AIS距离重新运行完整检测，更新船舶结果面板

        :param file_path: 待测图片路径
        :param distance_m: 使用的测距距离（<=0 表示交给检测器按 OCR/手动优先级自行决定）
        :param distance_source: 距离来源标识（'ais' / 'ocr' / 'manual'）
        """
        try:
            from Core.utils.image_io import imread_unicode
            img = imread_unicode(file_path)
            if img is None:
                self.status_label.setText("无法读取待测图片，请重新选择文件")
                return
            # 记下当前待测图（姿态改正的匹配点要在它上面标注）
            self._current_measure_image = img

            original_sr = self.detector.use_super_resolution
            original_opt = self.detector.use_optical_flow
            original_enh = self.detector.use_image_enhancement
            original_seg = getattr(self.detector, 'use_segmentation', True)
            self.detector.use_super_resolution = self.enable_features.get('sr', False)
            self.detector.use_optical_flow = self.enable_features.get('optical', False)
            # 船体水线检测（Canny 结构密度塌陷法），独立于光流
            self.detector.use_waterline_detection = self.enable_features.get('waterline', True)
            self.detector.use_image_enhancement = self.enable_features.get('enhancement', False)
            # 图像分割（上下边缘精化）：默认开启，可在"增强功能"页取消
            self.detector.use_segmentation = self.enable_features.get('segmentation', True)

            # 传递具体的子选项
            self.detector.sr_methods = self.enable_features.get('sr_methods', [])
            self.detector.sr_scale = self.enable_features.get('sr_scale', 2.0)
            self.detector.enhancement_methods = self.enable_features.get('enhancement_methods', [])
            self.detector.optical_methods = self.enable_features.get('optical_methods', [])
            # 界面上选的 LK / Farneback 真正下发给边缘精化器
            # （影响帧间位移估计与 LK 光流路径）。
            try:
                self.detector.set_optical_methods(
                    self.enable_features.get('optical_methods', []))
            except Exception as exc:
                print(f"[光流] 方法设置失败: {exc}")

            try:
                # 正确处理手动覆盖逻辑
                #
                # 手动参数（用户填的）**覆盖** OCR 参数，而不是整体替换：
                # 整体替换会让"只填了距离"的用户把焦距/时间也一起丢掉。
                # 手动值为 None 且用户没主动清过该字段时，保留 OCR 的值。
                extracted = dict(self._extracted_params) if hasattr(self, '_extracted_params') else {}
                manual_params = self.current_manual_params()
                m_params = dict(extracted)
                if getattr(self, 'use_hardware', False) and not getattr(self, '_capture_params', None):
                    for key, value in self.hardware_manager.read_measurement_params().items():
                        if m_params.get(key) is None:
                            m_params[key] = value
                m_params.update(self._edited_params(manual_params))

                # 使用提取参数或手动参数 + AIS距离
                # 如果没有有效距离，尝试使用AIS进行插值（先插值再检测）
                use_distance = distance_m
                if not use_distance or use_distance <= 0:
                    if hasattr(self, '_ais_reader') and self._ais_reader and hasattr(self, '_target_mmsi') and self._target_mmsi:
                        # 从m_params中尝试获取时间戳进行AIS插值
                        ocr_timestamp = m_params.get('timestamp') if m_params else None
                        if ocr_timestamp:
                            target_time_ms = parse_timestamp_ms(ocr_timestamp)
                            if target_time_ms is not None:
                                ais_dist, _ais_msg = self._ais_reader.get_interpolated_distance_at_time(
                                    self._target_mmsi, target_time_ms, max_time_diff_ms=300000
                                )
                                if ais_dist is not None:
                                    use_distance = ais_dist
                                    distance_source = 'ais'
                                    print(f"[AIS插值] 使用时间戳 {ocr_timestamp} 插值计算距离: {ais_dist:.1f}m")

                # 先插值AIS距离，再执行检测（确保AIS距离立即生效）
                final_distance = use_distance if use_distance and use_distance > 0 else None

                # OCR 已在 Phase-1/异步线程跑过，这里显式关闭，避免重复识别
                m_params = dict(m_params or {})
                m_params['auto_extract'] = False

                # 告诉检测器这一帧的来源（超高事件要记来源路径，只存字符串不存图）
                try:
                    self.detector.set_source_context(
                        'image', str(getattr(self, 'current_image_path', '') or ''))
                except Exception:
                    pass

                img_draw, ships_info, params = self.detector.detect_ships(
                    img, final_distance,
                    manual_params=m_params,
                    distance_source=distance_source,
                )
            finally:
                self.detector.use_super_resolution = original_sr
                self.detector.use_optical_flow = original_opt
                self.detector.use_image_enhancement = original_enh
                self.detector.use_segmentation = original_seg

            # 姿态改正：把参考图与待测图上的匹配点画出来（双图流程的可视化）
            self._update_reference_panel(img_draw, params)

            # ── 手动检测框内检测（需求 18）──
            # 与自动检测完全独立：单独跟踪、不落库、结果单独画
            roi_count = 0
            roi_results = []
            try:
                roi_list = self._manual_rois_in_det_coords((img.shape[1], img.shape[0]))
                if roi_list:
                    from Core.measurement.drawing import draw_roi_results
                    # **范围不画在画面上**（交付反馈："绘制检测框时，不在画面中
                    # 显示（我只是给一个范围，不要显示在画面中）"）：
                    # 范围只是隐形条件，画面上只画模型检出的船。
                    roi_results = self.detector.detect_in_rois(
                        img, roi_list, params=params,
                        distance_m=final_distance)
                    img_draw = draw_roi_results(
                        img_draw, roi_results, params,
                        params.get('size_info') or {},
                        options=getattr(self.detector, 'draw_options', None))
                    roi_count = sum(len(r.get('ships') or []) for r in roi_results)
            except Exception as exc:
                print(f"[检测框] 框内检测失败: {exc}")

            self.show_frame(img_draw)
            self.update_camera_params(params)
            # 框内检出的船也要进结果面板（不只画框，还要显示测量结果）
            self.update_ships_info(ships_info, roi_results)
            self._update_error_panel(ships_info)
            self._add_measurement_record(ships_info, params)
            if getattr(self, '_measurement_write_error', ''):
                return
            if roi_count:
                self.status_label.setText(
                    f"✅ 检测完成：检测到 {len(ships_info)} 艘船舶"
                    f"（手动检测框内另检出 {roi_count} 艘）")
            else:
                self.status_label.setText(f"✅ 检测完成：检测到 {len(ships_info)} 艘船舶")

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.status_label.setText("检测出错")
            self.ships_result_text.setText(f"错误：{str(e)}")
