# UI/mixins/media_ops.py
"""
图片 / 视频 媒体处理（mixin）

打开图片、视频，两阶段 OCR→YOLO 提取流程，视频播放控制与进度条，增强应用与画面显示。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403
from UI.style import set_role


class MediaOpsMixin:
    """媒体处理：图片打开/导航、视频播放/控制、画面显示"""

    def _last_open_dir(self) -> str:
        """打开文件对话框的初始目录 —— 上次打开的目录

        受「设置 → 启动时回到上次打开的目录」开关控制（默认开）。
        目录已经被删掉时回退到空串（对话框从上次打开的位置开始）。
        """
        prefs = getattr(self, 'prefs', None)
        if prefs is None:
            return ''
        try:
            if not prefs.auto_load_last_dir:
                return ''
            folder = str(prefs.last_dir or '')
            return folder if folder and os.path.isdir(folder) else ''
        except Exception:
            return ''

    def open_image(self):
        """打开图片并检测"""
        try:
            # 先停止视频（如果正在播放）
            self._force_stop_video()
            # 再停止旧的图片提取线程
            self._stop_extract_thread()

            # 禁用检测频率选项（图片检测不需要）
            self.freq_combo.setEnabled(False)
            self._set_freq_hint("仅视频")

            file_path, _ = QFileDialog.getOpenFileName(
                self, "选择图片", self._last_open_dir(),
                "Image Files (*.bmp *.jpg *.png *.jpeg)"
            )
            if not file_path:
                return

            # 扫描同文件夹下的所有图片
            import os
            folder = os.path.dirname(file_path)
            self.image_folder = folder
            self.image_files = []
            for f in os.listdir(folder):
                if f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png')):
                    self.image_files.append(os.path.join(folder, f))
            self.image_files.sort()

            # 找到当前图片的索引
            self.current_image_index = self.image_files.index(file_path) if file_path in self.image_files else 0
            self.current_image_path = file_path

            # 更新按钮状态
            self._update_image_navigation_buttons()

            # 执行检测
            self._detect_image(file_path)
        except Exception as e:
            print(f"打开图片错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.setText("打开图片失败")
            # 确保视频线程被正确停止
            self._force_stop_video()

    def _force_stop_video(self):
        """强制停止视频播放（用于切换到图片模式）"""
        # 如果没有视频线程，直接返回
        if not hasattr(self, 'video_thread') or self.video_thread is None:
            return

        # 🔴 第一步：通知后台OCR线程停止
        try:
            self.video_thread._stop_ocr_threads = True
            print("[停止视频] 已通知后台OCR线程停止")
        except Exception as e:
            print(f"[停止视频] 通知OCR线程停止失败: {e}")

        # 第二步：标记主线程停止，防止它继续发送信号
        try:
            # 第二十七轮：线程可能正停在"片尾待命"（播完但没退出），
            # 只置 is_running 的话它会一直卡在等待里 —— 必须调用 stop()，
            # 由它把等待事件唤醒，线程才会真正退出。
            if hasattr(self.video_thread, 'stop'):
                self.video_thread.stop()
            else:
                self.video_thread.is_running = False
        except Exception as e:
            print(f"[停止视频] 标记线程停止失败: {e}")

        # 第三步：如果视频处于暂停状态，必须先恢复播放以便线程能检测到is_running=False
        if hasattr(self.video_thread, 'pause') and self.video_thread.pause:
            try:
                self.video_thread.pause = False
                # 给线程一些时间来处理状态变化
                QThread.msleep(100)
            except Exception as e:
                print(f"[停止视频] 恢复播放失败: {e}")

        # 第四步：等待一小段时间，让线程有机会检测到停止信号
        QThread.msleep(100)

        # 第五步：安全地断开所有信号连接
        try:
            self.video_thread.frame_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.detect_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.progress_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.error_signal.disconnect()
        except Exception:
            pass
        try:
            self.video_thread.ocr_params_only_signal.disconnect()
        except Exception:
            pass
        # 后台检测结果也必须断开：旧线程的异步 worker 还可能再发一轮结果，
        # 不断开就会把上一段视频的船写进新一段的界面和数据库。
        try:
            self.video_thread.async_results_signal.disconnect()
        except Exception:
            pass

        # 第六步：重置滑块状态
        # （滑块量程固定为 0~1000，不再随视频长度变化，无需重置最大值标记）

        # 第七步：停止视频线程 (❌ 修复：不存在 stop() 方法，只设置标志)
        try:
            if self.video_thread and self.video_thread.isRunning():
                # ✅ 改为等待线程，最多等待3秒
                if not self.video_thread.wait(3000):
                    # 如果线程没有正常结束，强制终止
                    print("[停止视频] 线程响应超时，强制终止")
                    self.video_thread.terminate()
                    self.video_thread.wait(1000)
        except Exception as e:
            print(f"[停止视频] 停止线程时出错: {e}")
            import traceback
            traceback.print_exc()

        self.video_thread = None

        # 重置所有视频相关UI状态
        self.open_img_btn.setEnabled(True)
        self.open_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.pause_video_btn.setText("暂停")
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.video_slider.setVisible(False)
        self.video_time_label.setVisible(False)
        self.video_slider.setValue(0)
        self.status_label.setText("就绪")

        # 重置图片导航按钮
        self.prev_img_btn.setEnabled(False)
        self.next_img_btn.setEnabled(False)

        # 清空显示区域（等待新图片）
        #
        # 占位文字用**相对字号**（%）而不是固定 pt，这样跟着"界面缩放"一起变；
        # 并且拆成多行 + 允许换行，窄面板下宁可折行也不裁字。
        self.frame_label.setText(
            "<html><body style='color:#8E8E93; text-align:center;'>"
            "<p style='font-size:130%;'>智测千帆</p>"
            "<p style='font-size:110%;'>基于视觉感知的船舶水上高度测量软件 V1.0</p>"
            "<p style='font-size:100%;'>请导入图片或视频开始检测</p>"
            "<p style='font-size:95%; color:#8E8E93;'>支持拖拽文件到此处</p>"
            "</body></html>")

    def _stop_extract_thread(self):
        """安全停止图片参数提取线程（防止闪退）"""
        if not hasattr(self, '_extract_thread') or self._extract_thread is None:
            return

        try:
            # 首先断开所有信号连接，防止已完成的线程向UI发送信号导致冲突
            try:
                self._extract_thread.params_only.disconnect()
            except:
                pass
            try:
                self._extract_thread.params_ready.disconnect()
            except:
                pass
            try:
                self._extract_thread.error_signal.disconnect()
            except:
                pass

            # 等待线程完成（最多等待2秒）
            if self._extract_thread.isRunning():
                if not self._extract_thread.wait(2000):
                    # 如果线程未正常完成，强制终止
                    print("[提取线程清理] 线程响应超时，进行强制终止")
                    self._extract_thread.terminate()
                    self._extract_thread.wait(1000)
        except Exception as e:
            print(f"[提取线程清理] 错误: {e}")
        finally:
            self._extract_thread = None

            # ━━━ 额外的安全措施：确保线程完全释放 ━━━
            # 给系统一些时间来完全释放线程资源
            QThread.msleep(100)

    def _detect_image(self, file_path):
        """Phase-1: 在后台线程提取图像信息（不阻塞UI），填充框一参数。
        Phase-2 (完整检测) 将在用户点击框二的「计算距离并检测」后触发。"""
        if not file_path or not os.path.exists(file_path):
            return

        # ── 关键修复：停止旧的图片提取线程，防止闪退 ──
        self._stop_extract_thread()

        # ── 关键重置：打开新图片时，必须清空上一张图的所有状态 ──
        self._image_measurement_active = False
        self._ais_tracking_active = False   # 重置 AIS 锁定状态
        self.distance_m = 0                 # 清空全局距离，防止显示旧图数据
        self._extracted_params_cache = {}   # 清空参数合并缓存，防止旧参数残留

        # 手动 ROI 是画在**这一张图**上的，换图必须清空，
        # 否则旧图的框会套到新图上（位置完全对不上）
        try:
            self._clear_manual_rois()
        except Exception:
            pass

        # 去除范围同理（画在旧图上的位置套到新图上会剔掉别的船）
        try:
            self._clear_erase_regions()
        except Exception:
            pass

        # 切换数据源 → 必须重置跟踪：
        # 上一段视频的航迹（编号、平滑高度、历史位置）不能带进图片序列，
        # 否则尾迹会把两段完全不同的画面连成一条假轨迹。
        if getattr(self, '_media_mode', None) != 'image':
            try:
                self.detector.reset_tracking(new_session=True)
            except Exception as exc:
                print(f"重置跟踪状态失败: {exc}")
        self._media_mode = 'image'
        # 回到图片场景：视频会话的"已播完"标记作废
        self._video_session_ended = False

        if hasattr(self, 'ais_result_label'):
            self.ais_result_label.setText("等待同步...")
            set_role(self.ais_result_label, "secondary")

        # 清空上一次的参数缓存
        self._extracted_params = {}

        # 更新框一状态为"提取中"
        for lbl in self.camera_params.values():
            lbl.setText("--")
        self.img_timestamp_label.setText("--")
        self.laser_distance_label.setText("--")
        self.status_label.setText("提取图像信息中...")

        # 先把原图显示到左侧预览
        from Core.utils.image_io import imread_unicode
        img_preview = imread_unicode(file_path)
        if img_preview is not None:
            self.show_frame(img_preview)
        # 记下当前待测图（姿态改正的匹配点要在它上面标注）
        self._current_measure_image = img_preview

        # 图片模式：没有视频流，自动缓存"首个远景帧"没有意义 ——
        # 姿态改正改由用户手动指定参考图（双图流程）。
        try:
            self.detector.set_attitude_auto_reference(False)
        except Exception:
            pass

        # 没有手动指定参考图 → 画面保持单幅（视频模式留下的自动参考帧不再显示）
        if getattr(self, '_reference_image', None) is None:
            self._auto_reference_image = None
            self._set_reference_panel_visible(False)

        # 停止上一次可能残留的提取线程
        if hasattr(self, '_extract_thread') and self._extract_thread and self._extract_thread.isRunning():
            self._extract_thread.wait(500)

        # 启动后台异步提取线程（两阶段：OCR先快速回报，YOLO后返回标注图）
        # 如果当前已锁定 AIS 追踪，将距离传递给后台线程 (针对 Phase-2 快速重新同步)
        ais_active = getattr(self, '_ais_tracking_active', False)
        dist_m = self.distance_m if ais_active else None
        self._extract_thread = ImageExtractThread(file_path, self.detector,
                                                  self.enable_features, dist_m,
                                                  distance_source='ais' if ais_active else None)
        self._extract_thread.params_only.connect(self._on_ocr_params_only)   # Phase-1: OCR完成
        self._extract_thread.params_ready.connect(self._on_image_params_ready)  # Phase-2: YOLO完成
        self._extract_thread.error_signal.connect(self._on_image_extract_error)
        self._extract_thread.start()

    def _on_ocr_params_only(self, ocr_params: dict):
        """Phase-1 回调（OCR完成，~1-2s）：立即更新拍摄时间和相机参数，无需等待YOLO。"""
        # 1. 缓存提取出的参数包，以便手动模式关闭后恢复
        if not hasattr(self, '_extracted_params'): self._extracted_params = {}
        self._extracted_params.update(ocr_params)

        # 2. 第一时间把 OCR 解析出来的相机参数（比如视角、焦距、倍率）显示到界面上
        self.update_camera_params(ocr_params)

        # 2.1 OCR 优先：识别不到核心解算参数时，提示用户手动输入
        missing = self._prompt_manual_input_if_needed(ocr_params)

        # 2. 提取并显示时间戳
        ts = (ocr_params.get('timestamp') or ocr_params.get('timestamp_str')
              or ocr_params.get('capture_time') or "")
        if ts:
            old_ts = self.img_timestamp_label.text().strip()
            # 只有不在手动模式下，才自动更新标签
            has_manual = hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked()
            if not (has_manual and self.manual_params.get('timestamp')):
                self.img_timestamp_label.setText(ts)

            # 💡 核心联动：如果处于锁定追踪状态且时间确实更新了，自动执行一键同步
            if getattr(self, '_ais_tracking_active', False) and ts != old_ts:
                self.status_label.setText(f"✅ [自动同步] 时间更新为 {ts}，正在重算 AIS 距离...")
                # 模拟点击确认按钮的全部逻辑 (silent=True 屏蔽弹窗)
                self._compute_ais_and_detect(silent=True)
            else:
                self._auto_update_ais_distance()
        else:
            # 缺参时保留「请手动输入」的提示，不要被进度文案盖掉
            if not missing:
                self.status_label.setText("OCR完成，YOLO检测中…")

    def _on_image_params_ready(self, img_draw, ships_info, params):
        """Phase-2 回调（YOLO完成）：显示标注图并更新全部参数。"""
        self._extracted_params = params

        # 姿态改正：把匹配上的特征点标到参考图与待测图上（双图流程）
        self._update_reference_panel(img_draw, params)

        # 显示带检测框的标注图
        if img_draw is not None:
            self.show_frame(img_draw)

        # 更新框一各参数标签
        self.update_camera_params(params)

        # OCR 优先：Phase-2 仍然识别不到核心解算参数时，再次提示手动输入
        missing = self._prompt_manual_input_if_needed(params)

        # 时间戳：Phase-1 已经写过一遍，这里以最终 params 为准再覆盖一次
        ts = params.get('timestamp') or params.get('timestamp_str') or params.get('capture_time') or ""
        if not ts:
            for key in ('datetime_str', 'osd_time', 'time_str'):
                val = params.get(key, '')
                if val:
                    ts = val
                    break
        # 时间戳显示：只有不在手动模式下且解析到新时间时才更新显示
        has_manual = hasattr(self, 'manual_override_checkbox') and self.manual_override_checkbox.isChecked()
        if not (has_manual and self.manual_params.get('timestamp')):
            if ts:
                self.img_timestamp_label.setText(ts)
            # 若 Phase-2 没识别到时间，则沿用 Phase-1 已经在 update_camera_params 中设置好的缓存值，不强制清空

        # 更新状态（若 OCR 缺参，保留"请手动输入"的提示，不覆盖）
        if not missing:
            self.status_label.setText("✅ 图像框一提取完毕，请在框二计算AIS距离并执行检测。")

        # 若先前已计算过AIS距离，自动触发Phase-2
        if self.distance_m and self.distance_m > 0:
            self.laser_distance_label.setText(self._format_distance(self.distance_m))

    def _on_image_extract_error(self, msg):
        """Phase-1 提取失败的回调"""
        self.status_label.setText("图像信息提取失败")

    def _update_image_navigation_buttons(self):
        """更新图片导航按钮状态"""
        has_multiple = len(self.image_files) > 1
        self.prev_img_btn.setEnabled(has_multiple and self.current_image_index > 0)
        self.next_img_btn.setEnabled(has_multiple and self.current_image_index < len(self.image_files) - 1)

    def prev_image(self):
        """切换到上一张图片"""
        if self.current_image_index > 0:
            # 先停止旧的提取线程
            self._stop_extract_thread()

            self.current_image_index -= 1
            self.current_image_path = self.image_files[self.current_image_index]
            self._update_image_navigation_buttons()
            self._detect_image(self.current_image_path)

    def next_image(self):
        """切换到下一张图片"""
        if self.current_image_index < len(self.image_files) - 1:
            # 先停止旧的提取线程
            self._stop_extract_thread()

            self.current_image_index += 1
            self.current_image_path = self.image_files[self.current_image_index]
            self._update_image_navigation_buttons()
            self._detect_image(self.current_image_path)

    def _on_file_dropped(self, file_path: str):
        """处理拖拽文件事件"""
        import os
        if not file_path or not os.path.exists(file_path):
            return

        # 停止当前视频和图片处理
        self.stop_video()
        self._stop_extract_thread()

        # 根据文件类型执行相应操作
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ('.bmp', '.jpg', '.jpeg', '.png'):
            # 图片文件 - 禁用检测频率选项
            self.freq_combo.setEnabled(False)
            self._set_freq_hint("仅视频")

            # 扫描同文件夹下的所有图片（先设置好，再检测）
            folder = os.path.dirname(file_path)
            self.image_folder = folder
            self.image_files = []
            for f in os.listdir(folder):
                if f.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png')):
                    self.image_files.append(os.path.join(folder, f))
            self.image_files.sort()
            # 找到当前图片的索引
            if file_path in self.image_files:
                self.current_image_index = self.image_files.index(file_path)
            else:
                self.current_image_index = 0
            self.current_image_path = file_path

            # 更新导航按钮
            self._update_image_navigation_buttons()

            # 执行检测
            self._detect_image(file_path)
        elif ext in ('.mp4', '.avi', '.mov', '.mkv'):
            # 视频文件 - 启用检测频率选项
            self.freq_combo.setEnabled(True)
            self._set_freq_hint("视频检测间隔")
            self.camera_params["参数状态"].setText("--")
            # 禁用图片导航按钮（视频模式下不允许切换图片）
            self.prev_img_btn.setEnabled(False)
            self.next_img_btn.setEnabled(False)

            # 切换数据源 → 重置跟踪 + 打开视频模式的姿态参考帧策略
            try:
                self.detector.reset_tracking(new_session=True)
            except Exception as exc:
                print(f"重置跟踪状态失败: {exc}")
            self._media_mode = 'video'
            # 新的一段视频：作废上一段的"已播完"标记
            self._video_session_ended = False
            try:
                self.detector.set_attitude_auto_reference(True)
            except Exception as exc:
                print(f"切换姿态参考帧策略失败: {exc}")

            # 注入当前 AIS 读卡器和目标 MMSI
            mmsi = self.ais_mmsi_edit.text().strip()
            self.video_thread = VideoProcessThread(
                file_path, self.detector, self.enable_features,
                self.manual_params, self.detect_hz,
                ais_reader=self._ais_reader,
                target_mmsi=mmsi
            )
            self.video_thread.frame_signal.connect(self._on_video_frame)
            self.video_thread.detect_signal.connect(self._on_video_detect)
            self.video_thread.progress_signal.connect(self._on_video_progress)
            self.video_thread.error_signal.connect(self._on_video_error)
            self.video_thread.finished_signal.connect(self._on_video_finished)
            self.video_thread.ocr_params_only_signal.connect(self._on_ocr_params_only) # 重要：连接 OCR 刷新信号
            # 后台检测线程的结果信号：测量记录 / 误差面板 / 指标样本都靠它。
            # 漏连会让"拖进来的视频"没有任何测量结果。
            self.video_thread.async_results_signal.connect(self._on_async_results)

            # 更新按钮状态
            self.open_img_btn.setEnabled(False)
            self.open_video_btn.setEnabled(False)
            self.pause_video_btn.setEnabled(True)
            self.stop_video_btn.setEnabled(True)
            self.progress_bar.setVisible(True)
            self.video_slider.setVisible(True)
            self.video_time_label.setVisible(True)
            self.video_slider.setValue(0)
            self.video_time_label.setText("00:00 / 00:00")

            # 启动线程
            self.video_thread.start()
            self.status_label.setText("播放中...")

    def open_video(self):
        """打开视频并检测"""
        self._force_stop_video()
        self._stop_extract_thread()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", self._last_open_dir(),
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if not file_path:
            return

        # 启用检测频率选项（视频检测需要）
        self.freq_combo.setEnabled(True)
        self._set_freq_hint("视频检测间隔")

        # 切换数据源 → 必须重置跟踪：
        # 否则上一段视频的航迹（编号、平滑高度）会被这一段继承
        try:
            self.detector.reset_tracking(new_session=True)
        except Exception as exc:
            print(f"重置跟踪状态失败: {exc}")
        self._media_mode = 'video'
        # 新的一段视频：作废上一段的"已播完"标记
        self._video_session_ended = False

        # 视频模式：姿态改正的参考图由系统自动缓存
        # —— 船舶开向桥体、距离由远及近，取**第一个 > 远景门限（3 km）的帧**
        #    作为参考图并锁定，之后不再替换。
        try:
            self.detector.set_attitude_auto_reference(True)
        except Exception as exc:
            print(f"切换姿态参考帧策略失败: {exc}")

        # 精度统计也跟着换会话：上一段视频的样本不该混进这一段的统计
        try:
            store = getattr(self.detector, 'track_store', None)
            session_id = getattr(store, 'session_id', '') or ''
            panel = getattr(self, 'stats_panel', None)
            if panel is not None:
                panel.set_session(session_id)
        except Exception as exc:
            print(f"[精度统计] 切换统计会话失败: {exc}")

        # 超高预警的「本次会话」筛选同样要用当前会话号
        try:
            alert_panel = getattr(self, 'alert_panel', None)
            if alert_panel is not None:
                alert_panel.set_session(session_id)
        except Exception as exc:
            print(f"[预警] 切换预警会话失败: {exc}")

        # 清空上一个源的参数缓存，防止手动开关后恢复到旧参数
        self._extracted_params = {}
        self._cached_video_params = {}
        self.manual_params = {}  # 加强：打开新视频时同时清空手动参数，回归全自动状态
        if hasattr(self, 'manual_override_checkbox'):
            self.manual_override_checkbox.setChecked(False) # 强制关闭手动勾选

        # 手动 ROI 是画在上一段画面上的，换视频必须清空
        try:
            self._clear_manual_rois()
        except Exception:
            pass

        # 去除范围同理
        try:
            self._clear_erase_regions()
        except Exception:
            pass

        # 创建视频线程（传递参数和检测频率，注入 AIS 同步）
        mmsi = self.ais_mmsi_edit.text().strip()
        self.video_thread = VideoProcessThread(
            file_path, self.detector, self.enable_features,
            self.manual_params, self.detect_hz,
            ais_reader=self._ais_reader,
            target_mmsi=mmsi
        )
        self.video_thread.frame_signal.connect(self._on_video_frame)
        self.video_thread.detect_signal.connect(self._on_video_detect)
        self.video_thread.progress_signal.connect(self._on_video_progress)
        self.video_thread.error_signal.connect(self._on_video_error)
        self.video_thread.finished_signal.connect(self._on_video_finished)
        self.video_thread.async_results_signal.connect(self._on_async_results)
        self.video_thread.ocr_params_only_signal.connect(self._on_ocr_params_only)

        # 更新按钮状态
        self.open_img_btn.setEnabled(False)
        self.open_video_btn.setEnabled(False)
        self.pause_video_btn.setEnabled(True)
        self.pause_video_btn.setText("暂停")
        self.stop_video_btn.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.video_slider.setVisible(True)
        self.video_time_label.setVisible(True)
        self.video_slider.setValue(0)
        self.video_time_label.setText("00:00 / 00:00")

        # 禁用图片导航按钮（视频模式下不允许切换图片）
        self.prev_img_btn.setEnabled(False)
        self.next_img_btn.setEnabled(False)

        # 启动线程
        self.video_thread.start()
        self.status_label.setText("播放中...")

    def _on_video_frame(self, frame, params, ships_info, debug_info, is_detect_frame=False):
        """处理视频帧更新"""
        if frame is None:
            return

        # 调试输出
        #
        # 以前这里每帧都拼一条字符串并打印（视频 30 fps → 每秒 30 次格式化 +
        # 控制台输出）。打包成 exe 后 stdout 还可能是无缓冲管道，
        # 逐帧打印本身就成了可观的开销。现在只在检测帧打印。
        if is_detect_frame:
            print(f"[UI接收] frame.shape={frame.shape if frame is not None else None}, "
                  f"ships={len(ships_info)}, params.valid={params.get('valid') if params else None}")

        # 缓存有效的相机参数，用于非检测帧时保持显示
        if params and params.get('valid'):
            self._cached_video_params = params
            # 同步更新提取出的参数缓存，供手动开关逻辑使用
            self._extracted_params = params
        elif (not params or not params.get('valid')) and self._cached_video_params:
            # 如果当前帧没有参数，使用缓存的参数
            params = self._cached_video_params
            self._extracted_params = params

        # 姿态角点：把"检出了多少个角点"写进参考图画中画的标题。
        #
        # 以前只有图片模式会刷新这个标题，视频里一直看不到角点数 ——
        # 用户以为视频链路没做角点检测（实际上检测框上的角点一直在画，
        # 只是没人告诉他数量）。这里用检测器缓存的最近一次匹配结果，
        # 不重跑 ORB 匹配，帧率不受影响。
        try:
            self._update_reference_panel(None, params, use_cached=True)
        except Exception as exc:
            print(f"[姿态] 刷新角点数失败: {exc}")

        # 更新UI - 显示带标注的视频帧
        self.show_frame(frame)

        # 更新船舶信息面板
        # （逐帧打印每艘船的高度 → 每次检测都刷一屏，删掉；
        #   需要看明细时用「检测结果」面板或精度统计页）

        self.update_camera_params(params)
        # 手动检测框里的船也要留着：逐帧刷新不能把框内结果冲掉
        self.update_ships_info(ships_info, getattr(self, '_last_roi_results', None))
        self._update_error_panel(ships_info, debug_info.get('error_correction_details', {}))

        # 更新状态标签，显示检测到的船舶数量
        if is_detect_frame:
            if ships_info:
                ship_count = len(ships_info)
                self.status_label.setText(f"检测到 {ship_count} 艘船舶")
            else:
                self.status_label.setText("未检测到船舶")

        # 只在真正的检测帧时添加测量记录到历史
        if is_detect_frame and ships_info and params:
            self._add_measurement_record(ships_info, params)
            print(f"[测量记录] 已记录检测结果 (检测帧)")

    def _show_auto_reference_if_any(self) -> None:
        """
        视频模式：把系统自动缓存的"首个远景帧"显示到参考图面板

        这样用户能直接看到姿态改正到底拿哪一帧当参考，
        不用猜"为什么改正量是这个数"。
        """
        detector = getattr(self, 'detector', None)
        if detector is None:
            return
        try:
            ref = detector.get_attitude_reference_image()
        except Exception:
            return
        if ref is None:
            return
        try:
            # 注意：**不**写进 self._reference_image —— 那是"用户手动指定的参考图"，
            # 两者语义不同，混在一起会让图片模式误用视频的自动参考帧。
            self._auto_reference_image = ref
            self._set_reference_panel_visible(True)
            self.show_reference_frame(self._annotate_reference(
                ref, '参考帧',
                current_image=getattr(self, '_current_measure_image', None)))
        except Exception as exc:
            print(f"[姿态] 显示自动参考帧失败: {exc}")

    def _current_ship_boxes(self):
        """
        当前检测到的船框（当前帧坐标系）

        角点检测只在这几个框附近进行 —— 画面上叠加的 OSD 文字
        （时间、距离、倍率…）的笔画也是角点，全图检测会把它们
        一起当成匹配点，姿态改正就完全跑偏了。
        """
        boxes = []
        # 最近一次检测到的船（窗口统一存在 _last_ships_info，
        # 原来这里读的是不存在的 self.ships_info → 永远为空）
        for ship in (getattr(self, '_last_ships_info', None) or []):
            bbox = getattr(ship, 'bbox', None)
            if bbox is None and isinstance(ship, dict):
                bbox = ship.get('bbox')
            if not bbox:
                continue
            try:
                x1, y1, x2, y2 = [float(v) for v in tuple(bbox)[:4]]
            except (TypeError, ValueError):
                continue
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
        return boxes

    def _annotate_reference(self, ref, title='参考图', current_image=None,
                            info=None):
        """
        在参考图上标出参与姿态改正匹配的特征点

        参考点取自检测器最近一次求解位姿时的匹配结果，
        用户在参考图上看到的绿点，就是真正参与姿态计算的那些点 ——
        点分布是否合理、是不是都落在船体/岸线上，一眼就能判断。

        :param current_image: 待测图。给了就用它来匹配（"载入参考图"时
            检测器还没跑过，``last_current_frame`` 是空的，不传就没有角点）；
            没给则退回检测器缓存的最近一帧。
        :param info: 已经取好的匹配结果。给了就直接用，不再重跑一次 ORB
            匹配（视频链路每帧都要用，重跑会把帧率拖垮）。
        """
        try:
            from Core.measurement.drawing import draw_match_points
        except Exception:
            return ref
        detector = getattr(self, 'detector', None)
        if detector is None:
            return ref
        if info is None:
            cur = current_image if current_image is not None else \
                getattr(self, '_current_measure_image', None)
            boxes = self._current_ship_boxes()
            if not boxes and cur is not None:
                # 还没有跑过检测 → 现场在待测图上检一次船，
                # 角点检测范围照样限定在检测框附近（不然会吃到 OSD 文字）
                try:
                    boxes = detector._detect_ship_boxes_in_image(cur)
                except Exception as exc:
                    print(f"[姿态] 待测图船体检测失败: {exc}")
                    boxes = []
            try:
                info = detector.get_attitude_match_points(
                    cur, roi_boxes=boxes) or {}
            except Exception as exc:
                print(f"[姿态] 取匹配点失败: {exc}")
                info = {}
        num = int(info.get('num_matches') or 0)
        pts = info.get('reference_points') or []
        if not pts:
            return ref
        try:
            out = ref.copy()
            draw_match_points(out, pts, caption=f'{title} · 匹配 {num} 点')
            return out
        except Exception as exc:
            print(f"[姿态] 绘制参考帧匹配点失败: {exc}")
            return ref

    def _on_async_results(self, ships_info, params, debug_info, frame_idx,
                          roi_results=None):
        """处理后台检测产生的数据结果，不涉及画面更新"""
        if not self.video_thread or not self.video_thread.is_running:
            return

        # 自动缓存的远景参考帧 → 显示到参考图面板
        self._show_auto_reference_if_any()

        # 手动检测框里检出的船（补充检测）也要显示出来
        roi_count = 0
        for roi in (roi_results or []):
            roi_count += len(roi.get('ships') or [])

        # 更新状态栏
        if ships_info or roi_count:
            text = f"检测到 {len(ships_info or [])} 艘船 (第 {frame_idx} 帧)"
            if roi_count:
                text += f"，检测框内另检出 {roi_count} 艘"
            self.status_label.setText(text)
        else:
            self.status_label.setText(f"未检测到船舶 (第 {frame_idx} 帧)")

        # 即使不更新画面，也要更新数据面板和记录
        self.update_camera_params(params)
        self.update_ships_info(ships_info, roi_results)
        self._update_error_panel(ships_info, debug_info.get('error_correction_details', {}))

        # 添加历史记录
        if ships_info and params:
            self._add_measurement_record(ships_info, params)

    def _on_video_progress(self, current, total):
        """处理视频进度更新

        进度条、进度滑块、时间标签**全部由同一个比例驱动**：

        * 滑块固定 0~1000（千分比），拖动时不再需要换量程；
        * 百分比进度条取同一个比例的百分数；
        * 时间标签取同一个比例乘以总时长。

        三者共用一个来源，就不会再出现"下面的百分比条比上面的滑块快"。
        """
        try:
            if total <= 0:
                self.progress_bar.setValue(0)
                return

            frac = max(0.0, min(1.0, float(current) / float(total)))
            self._apply_video_progress(frac, total)
        except Exception:
            self.progress_bar.setValue(0)

    def _apply_video_progress(self, frac, total):
        """把一个进度比例（0~1）同步到滑块 / 百分比条 / 时间标签"""
        frac = max(0.0, min(1.0, float(frac)))

        # 百分比进度条
        self.progress_bar.setValue(int(round(frac * 100)))

        # 进度滑块（固定量程 0~1000）
        if not getattr(self, '_slider_pressed', False):
            self.video_slider.setValue(int(round(frac * VIDEO_SLIDER_RANGE)))

        # 时间标签：用比例乘总时长，和滑块、进度条同源
        self._update_video_time_label(frac, total)

    def _update_video_time_label(self, frac, total):
        """更新时间标签（格式：超过60s显示分秒，超过60min显示时分秒）"""
        thread = getattr(self, 'video_thread', None)
        fps = getattr(thread, 'fps', 30) if thread else 30
        try:
            fps = float(fps)
        except (TypeError, ValueError):
            fps = 30.0
        if fps <= 0:
            fps = 30.0

        total_time_sec = float(total) / fps
        current_time_sec = max(0.0, min(total_time_sec, frac * total_time_sec))

        # 格式化总时间（先判断，决定整体格式）
        if total_time_sec >= 3600:  # 超过1小时，总时间显示HH:MM:SS
            total_str = f"{int(total_time_sec//3600):02d}:{int((total_time_sec%3600)//60):02d}:{int(total_time_sec%60):02d}"
            # 当前时间也显示HH:MM:SS
            current_str = f"{int(current_time_sec//3600):02d}:{int((current_time_sec%3600)//60):02d}:{int(current_time_sec%60):02d}"
        elif total_time_sec >= 60:  # 超过1分钟，总时间显示MM:SS
            total_str = f"{int(total_time_sec//60):02d}:{int(total_time_sec%60):02d}"
            # 当前时间也显示MM:SS
            current_str = f"{int(current_time_sec//60):02d}:{int(current_time_sec%60):02d}"
        else:  # 不到1分钟
            total_str = f"00:{int(total_time_sec):02d}"
            current_str = f"00:{int(current_time_sec):02d}"

        self.video_time_label.setText(f"{current_str} / {total_str}")

    def _on_slider_pressed(self):
        """滑块按下时暂停视频

        **按下之前**的播放状态要记下来 —— 释放时按它恢复。
        早先这里在释放时无条件 `pause = False`，于是
        "用户先按暂停、再拖进度条"会被强行恢复播放，
        而按钮仍显示「播放」，画面与按钮对不上。

        第二十九轮需求1：还要记下"按下之前**是不是已经播完**"。
        "播完"和"暂停"是两回事 ——
        播完时线程停在**片尾待命**（并没有处于 pause 状态），
        以前这里记下来的是 ``pause=False``，释放时按它恢复成"播放中"，
        于是用户往回拖一下，画面自己就动了起来。
        """
        self._slider_pressed = True
        if self.video_thread:
            self._slider_pause_before = bool(
                getattr(self.video_thread, 'pause', False))
            self._slider_ended_before = bool(
                getattr(self.video_thread, 'playback_finished', False))
            self.video_thread.pause = True

    def _on_slider_released(self):
        """滑块释放时跳转，并**恢复拖动前的播放状态**

        · 拖动前是**播放**的 → 释放后**继续播放**；
        · 拖动前是**暂停**的 → 释放后**仍然暂停**（不自动播放）；
        · 拖动前**已经播完**（第二十九轮需求1）→ 跳过去但**保持暂停**，
          画面停在跳转后的那一帧，「播放」按钮保持可用（文案为「播放」），
          **只有用户点「播放」才继续播放**。

        释放后同时把按钮文案 / 状态栏同步到真实状态，
        避免出现"按钮写着「播放」、画面却在动"这种对不上的情况。
        """
        self._slider_pressed = False
        thread = self.video_thread
        if thread is None:
            return
        # 滑块是千分比，要换算回帧号
        total = getattr(thread, 'total_frames', 0) or 0
        value = self.video_slider.value()
        if total > 0:
            target_frame = int(round(value / float(VIDEO_SLIDER_RANGE) * total))
        else:
            target_frame = value

        # 拖动前**已经播完** → 跳转后保持暂停（不自动播放）
        ended_before = bool(getattr(self, '_slider_ended_before', False))
        if ended_before:
            thread.seek_to_frame(target_frame, resume=False)
            # 播完后往回拖：画面停在跳转后的那一帧，
            # 「播放」按钮保持可用（文案由 _sync_pause_ui 统一改成「播放」），
            # **只有用户点「播放」才继续播放**。
            was_paused = True
        else:
            thread.seek_to_frame(target_frame)
            # 恢复**拖动前**的状态：原先暂停的仍然暂停，原先播放的继续播放
            was_paused = bool(getattr(self, '_slider_pause_before', False))
            if hasattr(thread, 'pause'):
                thread.pause = was_paused
        self._sync_pause_ui(was_paused)

    def _sync_pause_ui(self, paused):
        """把「暂停 / 播放」状态同步到按钮文案、状态栏与相关按钮的可用性

        单独抽出来是为了让 **拖动进度条** 与 **点击暂停按钮** 走同一套逻辑，
        不会出现两处文案各写一份、改一处漏一处的情况。
        """
        try:
            btn = getattr(self, 'pause_video_btn', None)
            label = getattr(self, 'status_label', None)
            if paused:
                if label is not None:
                    label.setText("已暂停")
                if btn is not None:
                    btn.setText("播放")
                    # 暂停时「播放」按钮必须**可用** ——
                    # 播完之后往回拖进度条正是靠它继续播放
                    # （第二十九轮需求1）。
                    btn.setEnabled(True)
                # 暂停时可以导入图片和视频
                for name in ('open_img_btn', 'open_video_btn'):
                    b = getattr(self, name, None)
                    if b is not None:
                        b.setEnabled(True)
            else:
                if label is not None:
                    label.setText("播放中...")
                if btn is not None:
                    btn.setText("暂停")
                for name in ('open_img_btn', 'open_video_btn'):
                    b = getattr(self, name, None)
                    if b is not None:
                        b.setEnabled(False)
        except Exception as exc:
            print(f"[视频] 同步播放状态失败: {exc}")

    def _on_slider_value_changed(self, value):
        """滑块值改变时更新显示"""
        # 当用户拖动滑块时，显示当前位置
        if self._slider_pressed and self.video_thread:
            total = self.video_thread.total_frames if hasattr(self.video_thread, 'total_frames') else 0
            if total > 0:
                # 滑块是千分比 → 进度比例 → 百分比条与时间标签同源
                frac = max(0.0, min(1.0, float(value) / float(VIDEO_SLIDER_RANGE)))
                self.progress_bar.setValue(int(round(frac * 100)))
                self._update_video_time_label(frac, total)

    def _on_video_detect(self, frame_idx, total_frames, is_detect_frame):
        """处理视频检测状态更新（仅用于高度实时刷新，不需要更新状态栏）"""
        # 高度实时刷新已经在_on_video_frame中实现
        # 这里只需要确保播放状态显示正确即可
        if is_detect_frame:
            self.status_label.setText("播放中... (实时检测)")
        else:
            self.status_label.setText("播放中...")

    def _on_video_error(self, error_msg):
        """处理视频错误"""
        self.status_label.setText("错误")
        self.ships_result_text.setText(f"错误：{error_msg}")
        # 恢复按钮状态
        self._force_stop_video()

    def _on_video_finished(self):
        """视频自然播放完毕

        播放到片尾**不自动重播**（同一段画面不再被重复检测、重复落库）。
        画面保留在最后一帧上。

        第二十六轮修的 bug：视频播完后"图片 / 视频"等组件**全部点不动**。
        原因有两层：

        1. 播放期间 ``open_img_btn`` / ``open_video_btn`` 被禁用
           （防止播放中切换数据源），而"停止"按钮在播完后又被禁掉 ——
           于是**唯一的恢复入口没了**，界面就此死锁；
        2. 线程对象的 ``is_running`` 仍是 True、信号也没断开，
           后台 OCR / 异步检测还在往界面上写结果。

        第二十七轮追加：播完之后**不结束会话**，线程停在"片尾待命"，
        用户**可以拖动进度条回看**，暂停/播放/停止等控制仍然可用
        （只要进度没播完，播放功能就应当能继续用）。
        """
        self.status_label.setText("视频播放完毕（不自动重播，可拖动进度条回看）")
        self._finish_video_session(keep_session=True)

    def _finish_video_session(self, keep_session: bool = False):
        """视频自然播完后的收尾

        :param keep_session: ``True`` = **保留会话**（第二十七轮的新口径）：
            线程不停、信号不断，停在"片尾待命"状态，
            用户仍可拖动进度条回看、暂停/播放/停止照常可用；
            ``False`` = 彻底收尾（停线程、断信号、释放线程对象）。

        与 :meth:`_force_stop_video` 的区别：那个函数会把画面清成占位文字，
        这里要保留最后一帧（用户还要看结果）。
        """
        if keep_session:
            self._enter_playback_standby()
            return

        thread = getattr(self, 'video_thread', None)
        if thread is not None:
            # 1) 通知后台 OCR 线程停止
            try:
                thread._stop_ocr_threads = True
            except Exception:
                pass
            # 2) 标记主线程停止（线程自己的 finally 也会置位）
            try:
                thread.is_running = False
            except Exception:
                pass
            # 3) 若处于暂停态，先恢复播放，线程才有机会看到停止标志
            try:
                if getattr(thread, 'pause', False):
                    thread.pause = False
            except Exception:
                pass
            # 4) 断开所有信号：旧线程的异步结果不能继续流到界面上
            for sig in ('frame_signal', 'detect_signal', 'progress_signal',
                        'error_signal', 'ocr_params_only_signal',
                        'async_results_signal', 'params_signal',
                        'ships_signal'):
                try:
                    getattr(thread, sig).disconnect()
                except Exception:
                    pass
            # 5) 等线程真正退出（最多 1.5 s）
            try:
                if thread.isRunning():
                    thread.wait(1500)
            except Exception:
                pass

        self.video_thread = None

        # 恢复界面：**图片 / 视频按钮必须重新可用**，否则用户被卡死
        self.open_img_btn.setEnabled(True)
        self.open_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.pause_video_btn.setText("暂停")
        # 图片导航按钮：视频模式下没有图片序列，保持禁用
        self.prev_img_btn.setEnabled(False)
        self.next_img_btn.setEnabled(False)
        # 检测频率只在视频里有效
        try:
            self.freq_combo.setEnabled(False)
        except Exception:
            pass
        # 进度条停在 100%，告诉用户"放完了"
        try:
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(True)
            self.video_slider.setValue(self.video_slider.maximum())
        except Exception:
            pass
        # 视频会话结束标记：供"执行综合测量"按钮判断当前是不是视频场景
        self._video_session_ended = True

    # ------------------------------------------------------------------
    def _enter_playback_standby(self):
        """进入"片尾待命"状态（第二十七轮）

        视频播完之后**不结束会话**：线程停在等待里（见
        ``VideoProcessThread.run`` 的片尾分支），用户可以：

        * 拖动进度条 → 跳回那一段继续播（:meth:`_on_slider_released`）；
        * 点「播放」→ 从当前进度（或开头）重新播（:meth:`toggle_video_pause`）；
        * 点「暂停」→ 暂停（拖动进度条之后进度没播完时照常可用）；
        * 点「停止」或换数据源 → 彻底收尾（:meth:`stop_video`）。

        界面状态：进度条停在 100 %，暂停/停止按钮**恢复可用**，
        "打开图片 / 打开视频"也保持可用（用户可以随时换数据源）。
        """
        try:
            # 进度停在 100%，滑块也拉满（用户从这里往回拖）
            self.progress_bar.setValue(100)
            self.progress_bar.setVisible(True)
            self.video_slider.setValue(self.video_slider.maximum())

            # 播放/暂停、停止按钮恢复可用（播完之后还能继续用）
            self.pause_video_btn.setEnabled(True)
            self.pause_video_btn.setText("播放")
            self.stop_video_btn.setEnabled(True)

            # 换数据源的入口同样保持可用
            self.open_img_btn.setEnabled(True)
            self.open_video_btn.setEnabled(True)
        except Exception as exc:
            print(f"[视频] 进入片尾待命状态失败: {exc}")

        # 视频会话结束标记：供"执行综合测量"按钮判断当前是不是视频场景
        self._video_session_ended = True

    def _restart_after_playback_finished(self):
        """播完之后点「播放」：从当前进度（滑块在末尾则从头）继续播

        第二十七轮：以前播完之后按钮被禁用，想再看一遍只能重新打开视频；
        现在播完只是"停在末尾"，点播放就能接着看。
        """
        thread = getattr(self, 'video_thread', None)
        if thread is None:
            return
        total = int(getattr(thread, 'total_frames', 0) or 0)
        value = int(self.video_slider.value())
        maximum = int(self.video_slider.maximum())
        at_end = value >= maximum - 1
        if total > 0:
            target = 0 if at_end else int(round(value / float(maximum) * total))
        else:
            target = 0
        # 唤醒"片尾待命"的线程并跳到目标帧
        thread.seek_to_frame(target)
        try:
            thread.pause = False
        except Exception:
            pass
        self._video_session_ended = False
        if at_end or maximum <= 0:
            self.progress_bar.setValue(0)
        else:
            self.progress_bar.setValue(int(round(value / float(maximum) * 100)))
        self.pause_video_btn.setText("暂停")
        self.status_label.setText("播放中...")
        self.open_img_btn.setEnabled(False)
        self.open_video_btn.setEnabled(False)

    def stop_video(self):
        #停止视频播放
        # 重置滑块状态
        self._slider_pressed = False
        self._slider_ended_before = False
        self.video_slider.setMaximum(VIDEO_SLIDER_RANGE)
        self.video_slider.setValue(0)

        # 禁用检测频率选项
        self.freq_combo.setEnabled(False)
        self._set_freq_hint("仅视频")

        # 先标记线程停止
        if self.video_thread:
            try:
                # 第二十七轮：线程可能停在"片尾待命"，只置标志的话它醒不过来，
                # 必须走 stop()（它会把等待事件唤醒）。
                if hasattr(self.video_thread, 'stop'):
                    self.video_thread.stop()
                else:
                    self.video_thread.is_running = False
            except:
                pass

        if self.video_thread:
            try:
                if self.video_thread.isRunning():
                    # ✅ 修复：不存在 stop() 方法，直接等待
                    if not self.video_thread.wait(3000):
                        self.video_thread.terminate()
                        self.video_thread.wait(1000)
            except Exception as e:
                print(f"等待线程失败: {e}")

            # 断开所有信号连接
            try:
                self.video_thread.frame_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.detect_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.progress_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.error_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.finished_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            try:
                self.video_thread.ocr_params_only_signal.disconnect()
            except (TypeError, RuntimeError):
                pass
            # 同上：旧线程的异步检测结果不能流到新会话
            try:
                self.video_thread.async_results_signal.disconnect()
            except (TypeError, RuntimeError):
                pass

        self.video_thread = None
        self.open_img_btn.setEnabled(True)
        self.open_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.pause_video_btn.setText("暂停")
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.video_slider.setVisible(False)
        self.video_time_label.setVisible(False)
        self.video_slider.setValue(0)
        self.status_label.setText("就绪")

        # 重置视频相关状态
        self.video_slider.setMaximum(VIDEO_SLIDER_RANGE)
        self.current_image_path = None
        self.image_folder = None
        self.image_files = []
        self.current_image_index = -1
        self._update_image_navigation_buttons()

    def toggle_video_pause(self):
        """暂停/继续视频"""
        try:
            thread = self.video_thread
            if thread and thread.isRunning():
                # 第二十七轮：播完之后线程停在"片尾待命"，
                # 此时点「播放」= 从当前进度（末尾则从头）继续播。
                if bool(getattr(thread, 'playback_finished', False)):
                    self._restart_after_playback_finished()
                    return
                thread.toggle_pause()
                self._sync_pause_ui(bool(thread.pause))
        except Exception as e:
            print(f"暂停视频错误: {e}")
            import traceback
            traceback.print_exc()

    def show_frame(self, frame):
        """显示画面到UI"""
        if frame is None:
            return

        # 记下当前画面（全屏/还原时按新尺寸重新渲染，见 ViewOpsMixin）
        self._last_display_frame = frame

        try:
            # 转换颜色空间
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape

            # 确保有有效的尺寸
            if w <= 0 or h <= 0:
                return

            if getattr(self, '_fs_reference_mode', False):
                # 姿态参考图全屏：主画面是参考图，待测画面退到**画中画**。
                # 这里给画中画用**原始分辨率**，不做缩放 —— 画中画会按
                # 控件尺寸再缩一次，预先缩过就只剩一层糊。
                qt_img = QImage(rgb_frame.data, w, h, w * ch, QImage.Format_RGB888)
                self.frame_label.set_pip_pixmap(QPixmap.fromImage(qt_img), '待测画面')
                self._roi_display_size = (w, h)
                self.frame_label.set_image_size(w, h)
                return

            # 缩放适配（保持比例）
            label_size = self.frame_label.size()
            label_w = max(label_size.width(), 1)
            label_h = max(label_size.height(), 1)

            scale = min(label_w / w, label_h / h)
            # 确保scale有效
            if scale <= 0 or scale > 10:
                scale = 1.0

            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))

            scaled_frame = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

            # 转换为QPixmap
            qt_img = QImage(scaled_frame.data, new_w, new_h, new_w * ch, QImage.Format_RGB888)
            self.frame_label.setPixmap(QPixmap.fromImage(qt_img))
            # 手动 ROI 的坐标换算要用显示帧的尺寸
            self._roi_display_size = (w, h)
            self.frame_label.set_image_size(w, h)
        except Exception as e:
            print(f"显示帧错误: {e}")

    # ==================================================================
    # 手动绘制检测框（框内补检）
    # ==================================================================
    #
    # 需求："在图片或者视频中手动绘制矩形框，然后在这个框内进行船舶检测、
    # 目标跟踪等操作，支持手动绘制多个矩形框，同时不影响自动检测的结果"。
    #
    # 坐标体系：框是在**显示帧**上画出来的，而检测跑在**原图/视频帧**上，
    # 两者比例 = 检测尺寸 / 显示尺寸，因此下发前要换算一次。

    def _on_roi_draw_toggled(self, checked):
        """开关「拖拽画框」模式"""
        label = getattr(self, 'frame_label', None)
        if label is None:
            return
        label.set_draw_enabled(bool(checked))
        if checked:
            # 与「去除检测框」互斥：两种拖拽语义不能同时生效
            erase_btn = getattr(self, 'roi_erase_btn', None)
            if erase_btn is not None and erase_btn.isChecked():
                erase_btn.setChecked(False)
            self.status_label.setText(
                "🖱 在画面上按住左键拖出检测框（可画多个），框内单独检测与跟踪")
        else:
            self.status_label.setText("就绪")

    def _on_roi_clear_clicked(self):
        """清空所有手动绘制的检测框"""
        self._clear_manual_rois()

    def _on_rois_changed(self, rois):
        """用户画完一个矩形框"""
        self._manual_rois = list(rois or [])
        label = getattr(self, 'roi_count_label', None)
        if label is not None:
            label.setText(f"检测框: {len(self._manual_rois)}")
        self._push_manual_rois()
        self._refresh_after_roi_change()

    def _clear_manual_rois(self):
        """清空检测框（换图/换视频时也要调用）"""
        label = getattr(self, 'frame_label', None)
        if label is not None:
            label.set_rois([])
        self._manual_rois = []
        count = getattr(self, 'roi_count_label', None)
        if count is not None:
            count.setText("检测框: 0")
        self._push_manual_rois()

    def _detection_frame_size(self):
        """当前检测链路使用的图像尺寸（宽, 高）"""
        thread = getattr(self, 'video_thread', None)
        if thread is not None and getattr(thread, 'isRunning', lambda: False)():
            size = getattr(thread, 'frame_size', None)
            if size:
                return (int(size[0]), int(size[1]))
        img = getattr(self, '_current_measure_image', None)
        if img is not None and getattr(img, 'size', 0):
            return (int(img.shape[1]), int(img.shape[0]))
        return None

    def _manual_rois_in_det_coords(self, det_size):
        """把界面上的 ROI（显示帧坐标）换算成检测帧坐标"""
        return self._rois_in_det_coords(
            getattr(self, '_manual_rois', None) or [], det_size)

    def _rois_in_det_coords(self, rois, det_size):
        """显示帧坐标 → 检测帧坐标（检测框 / 去除范围共用）"""
        disp = getattr(self, '_roi_display_size', None)
        if not rois or not det_size or not disp:
            return []
        sx = det_size[0] / float(disp[0]) if disp[0] else 1.0
        sy = det_size[1] / float(disp[1]) if disp[1] else 1.0
        out = []
        for roi in rois:
            try:
                x1, y1, x2, y2 = [int(v) for v in roi]
            except (TypeError, ValueError):
                continue
            out.append((int(x1 * sx), int(y1 * sy),
                        int(x2 * sx), int(y2 * sy)))
        return out

    def _push_manual_rois(self):
        """把 ROI 下发到检测器与视频线程"""
        rois = self._manual_rois_in_det_coords(self._detection_frame_size())
        detector = getattr(self, 'detector', None)
        if detector is not None and hasattr(detector, 'set_manual_rois'):
            try:
                detector.set_manual_rois(rois)
            except Exception as exc:
                print(f"[ROI] 下发 ROI 失败: {exc}")
        thread = getattr(self, 'video_thread', None)
        if thread is not None and hasattr(thread, 'set_manual_rois'):
            try:
                thread.set_manual_rois(rois)
            except Exception as exc:
                print(f"[ROI] 下发 ROI 到视频线程失败: {exc}")

    # ==================================================================
    # 去除检测框（画一个区域 → 去掉区域内的检测框）
    # ==================================================================
    #
    # 交付需求："清除检测框的机制和绘制检测框的机制一样，需要我绘制区域，
    # 然后去除这个区域内的检测框，包括自动检测的框也可以通过这种方式去除"。
    #
    # 判定与剔除都在**检测器**里做（``ShipDetector.set_erase_regions``）：
    # 落在范围内的检测框压根不会进入结果 —— 画面上不画、结果面板里没有、
    # 状态栏不计数、也不会触发超高预警。

    def _on_roi_erase_toggled(self, checked):
        """开关「拖拽画去除范围」模式"""
        label = getattr(self, 'frame_label', None)
        if label is None:
            return
        label.set_erase_enabled(bool(checked))
        if checked:
            # 与「绘制检测框」互斥：两种拖拽语义不能同时生效
            draw_btn = getattr(self, 'roi_draw_btn', None)
            if draw_btn is not None and draw_btn.isChecked():
                draw_btn.setChecked(False)
            self.status_label.setText(
                "🖱 在画面上按住左键拖出要去掉的区域，区域内的检测框将被彻底去除")
        else:
            self.status_label.setText("就绪")

    def _on_roi_erase_clear_clicked(self):
        """清空所有去除范围"""
        self._clear_erase_regions()
        self._refresh_after_roi_change()

    def _on_erase_regions_changed(self, regions):
        """用户画完一个要去掉的区域"""
        self._erase_regions = list(regions or [])
        label = getattr(self, 'roi_erase_count_label', None)
        if label is not None:
            label.setText(f"去除范围: {len(self._erase_regions)}")
        self._push_erase_regions()
        self._refresh_after_roi_change()

    def _clear_erase_regions(self):
        """清空去除范围（换图/换视频时也要调用）"""
        label = getattr(self, 'frame_label', None)
        if label is not None:
            label.set_erase_regions([])
        self._erase_regions = []
        count = getattr(self, 'roi_erase_count_label', None)
        if count is not None:
            count.setText("去除范围: 0")
        self._push_erase_regions()

    def _push_erase_regions(self):
        """把去除范围下发到检测器与视频线程"""
        regions = self._rois_in_det_coords(
            getattr(self, '_erase_regions', None) or [],
            self._detection_frame_size())
        detector = getattr(self, 'detector', None)
        if detector is not None and hasattr(detector, 'set_erase_regions'):
            try:
                detector.set_erase_regions(regions)
            except Exception as exc:
                print(f"[去除范围] 下发失败: {exc}")
        thread = getattr(self, 'video_thread', None)
        if thread is not None and hasattr(thread, 'set_erase_regions'):
            try:
                thread.set_erase_regions(regions)
            except Exception as exc:
                print(f"[去除范围] 下发到视频线程失败: {exc}")

    def _refresh_after_roi_change(self):
        """ROI 变化后刷新结果（图片模式立刻重跑，视频模式下一帧生效）"""
        thread = getattr(self, 'video_thread', None)
        if thread is not None and getattr(thread, 'isRunning', lambda: False)():
            try:
                thread.request_detect()
            except Exception as exc:
                print(f"[ROI] 请求视频重新检测失败: {exc}")
            return
        path = getattr(self, 'current_image_path', None)
        if path:
            self._redetect_current()

    # ==================================================================
    # 姿态参考图（图片模式的双图流程）
    # ==================================================================
    # 视频模式：系统自动缓存"第一个距离 > 远景门限（默认 3 km）的帧"作参考图；
    # 图片模式：用户手动指定参考图，参考图与待测图并排显示，
    #           两边都标出匹配上的特征点，方便直观确认是否真的在匹配。
    # 没有参考图时参考图面板整体隐藏 —— 画面自动变回单幅。

    def _on_load_attitude_reference(self):
        """载入姿态改正的参考图

        完整链路（用户点一次按钮应当全部发生）：

        1. 选文件 → 读图；
        2. 交给检测器做特征点检查（**不合格要当场报错，且不能连带清掉
           上一张好的参考图**）；
        3. **立刻**把参考图画到主画面的画中画（右下角小窗）—— 早先这里
           只把面板设为可见，面板上还是"未载入"字样，要等下一次检测跑完
           才出图，用户看到的就是"载入参考图没实现"；
        4. 刷新改正状态提示；
        5. 用当前待测图重跑一次检测，让姿态改正立刻生效。
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择姿态参考图（建议选远景图）", "",
            "Image Files (*.bmp *.jpg *.png *.jpeg)")
        if not file_path:
            return

        from Core.utils.image_io import imread_unicode
        img = imread_unicode(file_path)
        if img is None:
            self.status_label.setText("❌ 参考图读取失败（文件损坏或格式不支持）")
            return

        detector = getattr(self, 'detector', None)
        if detector is None:
            self.status_label.setText("❌ 检测器未就绪，无法载入参考图")
            return

        # 参考图对应的距离：优先用当前测距距离（0 表示还没测距）
        dist = float(getattr(self, 'distance_m', 0) or 0)
        try:
            detector.set_attitude_reference_image(img, distance=dist or None)
        except Exception as exc:
            self.status_label.setText(f"❌ 参考图不可用：{exc}")
            # 检测器里原来的参考图没被动过，界面也保持原样，
            # 不让"界面显示有参考图、检测器却没有"这种不同步发生
            self._refresh_correction_status()
            return

        self._reference_image = img
        self._set_reference_panel_visible(True)
        # 立刻把参考图画出来（不等下一次检测）
        try:
            self.show_reference_frame(self._annotate_reference(
                img, '参考图', current_image=self._current_measure_image))
        except Exception as exc:
            print(f"[姿态] 显示参考图失败: {exc}")

        dist_txt = f"，距离 {dist:.0f} m" if dist > 0 else ""
        self.status_label.setText(
            f"✅ 已载入姿态参考图（{file_path}）{dist_txt}；"
            f"参考图以画中画显示在主画面右下角，角点只检测框附近")
        self._refresh_correction_status()
        self._redetect_current()

    def _on_clear_attitude_reference(self):
        """清除参考图 → 不进行姿态改正，画面自动恢复单幅"""
        detector = getattr(self, 'detector', None)
        if detector is not None:
            try:
                detector.clear_attitude_reference_image()
            except Exception as exc:
                print(f"[姿态] 清除参考图失败: {exc}")
        # **手动参考图与自动参考帧都要清**：
        # 视频模式自动缓存的远景帧存在 _auto_reference_image 里，
        # 只清 _reference_image 的话，下一次刷新画中画时它又被捡回来
        # （画中画还在、角点已经变成 0 个 —— 用户看到的正是这个现象）。
        self._reference_image = None
        self._auto_reference_image = None
        self._reference_frame_numpy = None
        self._pip_caption = ''
        self._last_pip_corner_count = None
        self._set_reference_panel_visible(False)
        self.status_label.setText("已清除参考图：不进行姿态改正")
        self._refresh_correction_status()
        self._redetect_current()

    def _set_reference_panel_visible(self, visible: bool) -> None:
        """显示/隐藏参考图**画中画**"""
        label = getattr(self, 'frame_label', None)
        if label is None or not hasattr(label, 'set_pip_pixmap'):
            return
        try:
            if visible:
                # 画中画的具体内容由 _update_reference_panel 填，
                # 这里只保证它处于"已开启"状态
                if not label.has_pip():
                    label.set_pip_pixmap(None, '')
            else:
                label.clear_pip()
                self._pip_caption = ''
        except Exception as exc:
            print(f"[姿态] 切换参考图画中画失败: {exc}")

    def show_reference_frame(self, frame):
        """把参考图放进画中画（PiP）"""
        label = getattr(self, 'frame_label', None)
        if label is None or frame is None or not hasattr(label, 'set_pip_pixmap'):
            return
        try:
            # 留一份**原始分辨率**的标注图：全屏查看姿态参考图时用得上
            # （画中画那份被缩到 640px，直接放大会糊）。
            self._reference_frame_numpy = frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            if w <= 0 or h <= 0:
                return

            if getattr(self, '_fs_reference_mode', False):
                # 参考图全屏：参考图是**主画面**（原分辨率），
                # 待测画面在画中画里（由 show_frame 负责）。
                qt_native = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
                label.setPixmap(QPixmap.fromImage(qt_native))
                return

            # 画中画最终只占画面宽度的 ~1/3，这里先缩到 640 px 封顶，
            # 交给 paintEvent 再按实际控件尺寸缩放
            if w > 640:
                scale = 640.0 / w
                rgb = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))),
                                 interpolation=cv2.INTER_AREA)
                h, w, ch = rgb.shape
            qt_img = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
            label.set_pip_pixmap(QPixmap.fromImage(qt_img),
                                 getattr(self, '_pip_caption', ''))
        except Exception as e:
            print(f"显示参考图错误: {e}")

    def _update_reference_panel(self, img_draw=None, params=None,
                                use_cached: bool = False) -> None:
        """
        刷新参考图画中画，并在两张图上标出匹配上的特征点

        参考图（画中画）与待测图各自画出参与 ORB 匹配的点（翠绿色），
        用户一眼就能看出"到底匹配上了没有、点分布是否合理"。

        角点检测**只在检测框附近**进行（见 :meth:`_current_ship_boxes`），
        画面上的 OSD 文字不会被当成角点。

        :param use_cached: True 时直接用检测器缓存的"最近一次匹配点"，
            不重跑 ORB 匹配 —— 视频链路每帧都要用，重跑会把帧率拖垮。
        """
        detector = getattr(self, 'detector', None)
        # 视频链路的参考图是"自动缓存的远景帧"（_auto_reference_image），
        # 不是用户手动指定的那张（_reference_image）——
        # 只认后者的话，视频里整块面板都不会刷新，角点数更是不显示。
        # 注意：参考图是 numpy 数组，不能用 `or` 判空（会触发
        # "truth value of an array is ambiguous"），必须显式比 None。
        ref_img = getattr(self, '_reference_image', None)
        if ref_img is None:
            ref_img = getattr(self, '_auto_reference_image', None)
        if detector is None or ref_img is None:
            return

        # 检测器里已经没有参考图了 → 画中画必须一起消失。
        #
        # 以前只盯着界面上的 `_reference_image` / `_auto_reference_image`，
        # 结果是：清掉参考图后界面变量可能还留着旧的自动参考帧，
        # 下一次刷新又把画中画画了回来（角点已是 0 个）。
        # 以**检测器**的参考图状态为准，画中画与它严格同生共死。
        try:
            has_ref = detector.get_attitude_reference_image() is not None
        except Exception:
            has_ref = True
        if not has_ref:
            self._reference_image = None
            self._auto_reference_image = None
            self._reference_frame_numpy = None
            self._set_reference_panel_visible(False)
            return

        if use_cached:
            try:
                info = detector.get_last_attitude_match_points() or {}
            except Exception as exc:
                print(f"[姿态] 取匹配点失败: {exc}")
                info = {}
        else:
            try:
                info = detector.get_attitude_match_points(
                    getattr(self, '_current_measure_image', None),
                    roi_boxes=self._current_ship_boxes()) or {}
            except Exception as exc:
                print(f"[姿态] 取匹配点失败: {exc}")
                info = {}

        num = int(info.get('num_matches') or 0)
        cur_pts = info.get('current_points') or []

        try:
            from Core.measurement.drawing import draw_match_points
        except Exception:
            return

        # 视频链路：角点数没变就不重画画中画
        # （每帧重画一遍整幅参考图会把帧率拖垮）
        if use_cached and num == getattr(self, '_last_pip_corner_count', None):
            return
        self._last_pip_corner_count = num

        # ---- 画中画标题：参考图 · 匹配 N 点 ----
        self._pip_caption = f"参考图 · 角点 {num} 个"

        # ---- 参考图（画中画）：标出匹配点 ----
        try:
            self.show_reference_frame(self._annotate_reference(
                ref_img, '参考图',
                current_image=getattr(self, '_current_measure_image', None),
                info=info))
        except Exception as exc:
            print(f"[姿态] 绘制参考图匹配点失败: {exc}")

        # ---- 待测图：标出匹配点（画在检测结果图上）----
        if img_draw is None or not cur_pts:
            return
        try:
            size_info = (params or {}).get('size_info') or {}
            h_orig, w_orig = size_info.get('original_size',
                                           (img_draw.shape[0], img_draw.shape[1]))
            scale_x = img_draw.shape[1] / w_orig if w_orig else 1.0
            scale_y = img_draw.shape[0] / h_orig if h_orig else 1.0
            scaled_pts = [(float(x) * scale_x, float(y) * scale_y)
                          for x, y in cur_pts]
            draw_match_points(img_draw, scaled_pts,
                              caption=f"待测图 · 匹配 {num} 点")
        except Exception as exc:
            print(f"[姿态] 绘制待测图匹配点失败: {exc}")

    def _redetect_current(self) -> None:
        """用当前媒体重跑一次检测（改了参考图/距离后让结果立刻生效）"""
        path = getattr(self, 'current_image_path', None)
        if not path:
            return
        dist = float(getattr(self, 'distance_m', 0) or 0)
        source = 'ais' if getattr(self, '_ais_tracking_active', False) else None
        try:
            self._detect_with_distance(path, dist, distance_source=source)
        except Exception as exc:
            print(f"[姿态] 重新检测失败: {exc}")
