# UI/mixins/database_ops.py
"""
数据库页（mixin）

检索、删除、批量删除、导出 CSV、复用定位。
方法体从原 UI/main_window.py 原样搬运，行为保持不变。
"""
from .common import *  # noqa: F401,F403
from UI.style import font_px, html_tokens


class DatabaseOpsMixin:
    """数据库页：检索、删除、导出、定位"""

    # ------------------------------------------------------------------
    def _collect_db_filters(self) -> dict:
        """
        收集界面上的查询条件

        查询与导出**共用这一份**，否则会出现"表格里按 MMSI 筛了，
        导出的 CSV 却把全部记录都倒出来"这种对不上的情况。

        :return: ``search_measurements()`` 的关键字参数
        """
        filters = {
            'start_time': self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss"),
            'end_time': self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss"),
            'min_height': None,
            'max_height': None,
            'source_type': None,
            'mmsi': None,
            'track_uid': None,
        }

        for key, widget in (('min_height', self.db_min_height),
                            ('max_height', self.db_max_height)):
            text = widget.text().strip()
            if text:
                try:
                    filters[key] = float(text)
                except ValueError:
                    filters[key] = None

        source_type_text = self.db_source_type_combo.currentText()
        if source_type_text == "从图片截取":
            filters['source_type'] = 'image'
        elif source_type_text == "从视频截取":
            filters['source_type'] = 'video'

        mmsi_edit = getattr(self, 'db_mmsi_edit', None)
        if mmsi_edit is not None and mmsi_edit.text().strip():
            filters['mmsi'] = mmsi_edit.text().strip()

        track_combo = getattr(self, 'db_track_combo', None)
        if track_combo is not None:
            track_text = self._selected_track_filter()
            if track_text:
                filters['track_uid'] = track_text

        return filters

    def _selected_track_filter(self) -> str:
        """当前航迹筛选框里的航迹标识

        下拉框是**可编辑**的：列表项显示的是"标识（MMSI …）· N 条"这种
        带说明的文字，直接拿它去查会查不到。所以列表选中时取 itemData
        （真正的标识），用户手输时（index == -1）才取输入框的文字。
        """
        combo = getattr(self, 'db_track_combo', None)
        if combo is None:
            return ''
        try:
            idx = combo.currentIndex()
            if idx > 0:
                return str(combo.itemData(idx) or '').strip()
            if idx == 0:
                return ''
            return combo.currentText().strip()
        except Exception:
            return combo.currentText().strip()

    # ------------------------------------------------------------------
    def _update_db_summary(self, results) -> None:
        """更新结果区的统计摘要条"""
        label = getattr(self, 'db_summary_label', None)
        if label is None:
            return
        if not results:
            label.setText('查询结果：0 条')
            return

        def _nums(key):
            out = []
            for r in results:
                try:
                    v = r.get(key)
                    if v is not None:
                        out.append(float(v))
                except (TypeError, ValueError):
                    continue
            return out

        heights = _nums('corrected_height') or _nums('raw_height')
        distances = _nums('laser_distance')
        mmsis = {str(r.get('mmsi')).strip() for r in results
                 if r.get('mmsi') not in (None, '', '0')}

        parts = [f'查询结果：{len(results)} 条']
        if mmsis:
            parts.append(f'{len(mmsis)} 艘船')
        if heights:
            parts.append(f'平均高度 {sum(heights) / len(heights):.2f} m')
            parts.append(f'最大 {max(heights):.2f} m')
            parts.append(f'最小 {min(heights):.2f} m')
        if distances:
            parts.append(f'平均距离 {sum(distances) / len(distances):.0f} m')
        label.setText('　|　'.join(parts))

    # ------------------------------------------------------------------
    def _on_database_reset_filters(self) -> None:
        """把查询条件恢复成默认（最近 7 天、全部来源、无 MMSI）"""
        now = QDateTime.currentDateTime()
        self.db_start_time.setDateTime(now.addDays(-7))
        self.db_end_time.setDateTime(now)
        self.db_min_height.clear()
        self.db_max_height.clear()
        self.db_mmsi_edit.clear()
        self.db_source_type_combo.setCurrentIndex(0)
        track_combo = getattr(self, 'db_track_combo', None)
        if track_combo is not None:
            track_combo.setCurrentText('')
        if getattr(self, 'db_quick_range_combo', None) is not None:
            self.db_quick_range_combo.setCurrentIndex(0)
        self.status_label.setText('查询条件已重置')

    # ------------------------------------------------------------------
    def _on_db_quick_range_changed(self) -> None:
        """快捷时间范围：最近1小时 / 今天 / 最近7天 / 最近30天 / 全部"""
        combo = getattr(self, 'db_quick_range_combo', None)
        if combo is None:
            return
        idx = combo.currentIndex()
        now = QDateTime.currentDateTime()
        if idx == 1:      # 最近 1 小时
            self.db_start_time.setDateTime(now.addSecs(-3600))
            self.db_end_time.setDateTime(now)
        elif idx == 2:    # 今天
            self.db_start_time.setDateTime(QDateTime(now.date(), QTime(0, 0, 0)))
            self.db_end_time.setDateTime(now)
        elif idx == 3:    # 最近 7 天
            self.db_start_time.setDateTime(now.addDays(-7))
            self.db_end_time.setDateTime(now)
        elif idx == 4:    # 最近 30 天
            self.db_start_time.setDateTime(now.addDays(-30))
            self.db_end_time.setDateTime(now)
        elif idx == 5:    # 全部（放宽到 1970 年之前 / 未来）
            self.db_start_time.setDateTime(QDateTime(QDate(2000, 1, 1), QTime(0, 0, 0)))
            self.db_end_time.setDateTime(QDateTime(QDate(2099, 12, 31), QTime(23, 59, 59)))
        else:
            return
        self._on_database_search()

    # ------------------------------------------------------------------
    def _on_database_search(self):
        """执行数据库查询"""
        try:
            filters = self._collect_db_filters()

            # 调用数据库管理器的查询方法
            results = self.db_manager.search_measurements(
                start_time=filters['start_time'],
                end_time=filters['end_time'],
                min_height=filters['min_height'],
                max_height=filters['max_height'],
                source_type=filters['source_type'],
                mmsi=filters['mmsi'],
                track_uid=filters['track_uid'],
                limit=1000
            )

            # 更新表格显示
            self.db_table.setSortingEnabled(False)
            self.db_table.setRowCount(len(results))
            for row_idx, record in enumerate(results):
                # ID
                self.db_table.setItem(row_idx, 0, SortableTableItem(
                    str(record.get('id', '--')), record.get('id')))

                # 来源 (新增列)
                source_type = record.get('source_type', 'image')
                source_text = "图片" if source_type == 'image' else "视频"
                self.db_table.setItem(row_idx, 1, SortableTableItem(source_text, source_type))

                # 时间
                self.db_table.setItem(row_idx, 2, SortableTableItem(
                    record.get('timestamp', '--'), record.get('timestamp') or ''))

                # 在时间列后添加MMSI列
                # MMSI 是这艘船的**统一身份标识**（跨会话、跨视频不变），
                # 所以它用强调色加粗显示；"记录号"只是这一行的行号。
                mmsi = record.get('mmsi')
                mmsi_str = str(mmsi) if mmsi is not None else "--"
                mmsi_item = SortableTableItem(mmsi_str, mmsi_str)
                if mmsi_str not in ('--', '0', ''):
                    font = mmsi_item.font()
                    font.setBold(True)
                    mmsi_item.setFont(font)
                self.db_table.setItem(row_idx, 3, mmsi_item)

                # 原始高度
                raw_height = record.get('raw_height')
                raw_height_str = f"{raw_height:.4f}" if raw_height is not None else "--"
                self.db_table.setItem(row_idx, 4, SortableTableItem(
                    raw_height_str, raw_height))

                # 改正高度
                corrected_height = record.get('corrected_height')
                corrected_height_str = f"{corrected_height:.4f}" if corrected_height is not None else "--"
                self.db_table.setItem(row_idx, 5, SortableTableItem(
                    corrected_height_str, corrected_height))

                # 改正量
                correction_amount = record.get('correction_amount')
                correction_str = f"{correction_amount:+.4f}" if correction_amount is not None else "--"
                self.db_table.setItem(row_idx, 6, SortableTableItem(
                    correction_str, correction_amount))

                # 置信度
                confidence = record.get('confidence')
                confidence_str = f"{confidence:.2%}" if confidence is not None else "--"
                self.db_table.setItem(row_idx, 7, SortableTableItem(
                    confidence_str, confidence))

                # 激光距离
                laser_distance = record.get('laser_distance')
                distance_str = f"{laser_distance:.1f}" if laser_distance is not None else "--"
                self.db_table.setItem(row_idx, 8, SortableTableItem(
                    distance_str, laser_distance))

                # 焦距
                focal_length = record.get('focal_length_mm')
                focal_str = f"{focal_length:.1f}" if focal_length is not None else "--"
                self.db_table.setItem(row_idx, 9, SortableTableItem(
                    focal_str, focal_length))

                # 水平角
                pan_deg = record.get('pan_deg')
                pan_str = f"{pan_deg:.2f}" if pan_deg is not None else "--"
                self.db_table.setItem(row_idx, 10, SortableTableItem(pan_str, pan_deg))

                # 俯仰角
                tilt_deg = record.get('tilt_deg')
                tilt_str = f"{tilt_deg:.2f}" if tilt_deg is not None else "--"
                self.db_table.setItem(row_idx, 11, SortableTableItem(tilt_str, tilt_deg))

                # 航迹（没有跟踪结果的老记录是空的）
                track_uid = str(record.get('track_uid') or '').strip()
                track_str = track_uid if track_uid else "--"
                self.db_table.setItem(row_idx, 12, SortableTableItem(track_str, track_uid))

                # 将完整数据存储在第一列(ID)的UserRole中，方便后续获取
                self.db_table.item(row_idx, 0).setData(Qt.UserRole, record)

            # 填完再打开排序：填表过程中开启排序会打乱行序
            self.db_table.setSortingEnabled(True)

            self._update_db_summary(results)
            self._refresh_db_track_list()
            self.status_label.setText(f"查询完成，共找到 {len(results)} 条记录")
        except Exception as e:
            print(f"数据库查询错误: {e}")
            import traceback
            traceback.print_exc()
            self.status_label.setText("查询失败")

    def _on_db_table_clicked(self, item):
        """表格点击事件：启用定位按钮，并记录当前选中的行数据"""
        # 获取点击的行索引
        row = item.row()

        # 获取该行第一列(ID)存储的完整数据
        record_item = self.db_table.item(row, 0)
        if record_item:
            self.current_db_record = record_item.data(Qt.UserRole)

            # 只有来源是图片时才启用定位按钮
            if self.current_db_record.get('source_type') == 'image':
                self.db_locate_btn.setEnabled(True)
                self.db_locate_btn.setText("复用定位 (图片)")
            else:
                self.db_locate_btn.setEnabled(False)
                self.db_locate_btn.setText("复用定位 (仅限图片)")

            # 选中航迹：只有这一行确实属于某条航迹时才让"统计选中航迹"可用
            track_uid = str(self.current_db_record.get('track_uid') or '').strip()
            btn = getattr(self, 'db_track_stats_btn', None)
            if btn is not None:
                btn.setEnabled(bool(track_uid))
                btn.setToolTip(
                    f'把航迹 {track_uid} 送到「精度统计」'
                    if track_uid else
                    '这一行没有航迹信息（该记录不是目标跟踪产生的）')
            if track_uid:
                self.status_label.setText(f'已选中航迹 {track_uid}')

    # ------------------------------------------------------------------
    def _refresh_db_track_list(self) -> None:
        """把数据库里已出现的航迹填进筛选下拉框

        下拉框是可编辑的：列表里选一条，或者直接手输航迹标识前缀。
        """
        combo = getattr(self, 'db_track_combo', None)
        if combo is None:
            return
        try:
            tracks = self.db_manager.list_measurement_tracks()
        except Exception as exc:
            print(f"[数据库] 读取航迹列表失败: {exc}")
            tracks = []
        try:
            current = self._selected_track_filter()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("")
            for t in tracks:
                uid = str(t.get('track_uid') or '').strip()
                if not uid:
                    continue
                count = int(t.get('count') or 0)
                mmsi = str(t.get('mmsi') or '').strip()
                label = uid
                if mmsi and mmsi not in ('0', ''):
                    label += f'（MMSI {mmsi}）'
                label += f' · {count} 条'
                combo.addItem(label, uid)
            # 尽量把原来的选择恢复回来（按标识匹配，不按显示文字）
            restored = False
            for i in range(1, combo.count()):
                if str(combo.itemData(i) or '') == current:
                    combo.setCurrentIndex(i)
                    restored = True
                    break
            if not restored:
                combo.setCurrentText(current)
            combo.blockSignals(False)
        except Exception as exc:
            print(f"[数据库] 刷新航迹下拉框失败: {exc}")

    # ------------------------------------------------------------------
    def _on_database_stats_track(self) -> None:
        """把选中的航迹送到「精度统计」，按这条航迹单独统计"""
        record = getattr(self, 'current_db_record', None)
        track_uid = str((record or {}).get('track_uid') or '').strip()
        if not track_uid:
            self.status_label.setText('请先选中一条属于航迹的记录')
            return
        panel = getattr(self, 'stats_panel', None)
        if panel is None:
            self.status_label.setText('精度统计面板不可用')
            return
        try:
            panel.set_selected_track(track_uid)
        except Exception as exc:
            print(f"[数据库] 设置选中航迹失败: {exc}")
            self.status_label.setText('选中航迹失败')
            return
        # 切到「精度统计」标签页，让用户直接看到结果
        try:
            for i in range(self.tab_widget.count()):
                if self.tab_widget.tabText(i) == '精度统计':
                    self.tab_widget.setCurrentIndex(i)
                    break
        except Exception:
            pass
        self.status_label.setText(f'已按航迹 {track_uid} 统计')

    def _on_database_delete_selected(self):
        """删除选中的数据"""
        selected_items = self.db_table.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "提示", "请先在表格中选择要删除的数据行")
            return

        # 确认对话框（偏好里可以关掉，适合批量作业场景）
        if self._pref_flag('confirm_delete', True):
            reply = QMessageBox.question(
                self, '确认删除',
                '确定要删除选中的数据吗？此操作不可恢复。',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
        else:
            reply = QMessageBox.Yes

        if reply == QMessageBox.Yes:
            try:
                # 获取选中行的ID
                ids_to_delete = []
                selected_rows = set()  # 去重

                for item in selected_items:
                    row = item.row()
                    if row not in selected_rows:
                        selected_rows.add(row)
                        # 获取ID列(第0列)的数据
                        id_item = self.db_table.item(row, 0)
                        if id_item:
                            record_id = int(id_item.text())
                            ids_to_delete.append(record_id)

                # 执行删除
                success_count = 0
                for record_id in ids_to_delete:
                    if self.db_manager.delete_measurement(record_id):
                        success_count += 1

                # 刷新表格
                self._on_database_search()

                self.status_label.setText(f"成功删除 {success_count} 条记录")
                QMessageBox.information(self, "成功", f"已删除 {success_count} 条数据")
            except Exception as e:
                print(f"删除数据失败: {e}")
                QMessageBox.critical(self, "错误", f"删除失败: {str(e)}")

    def _on_database_batch_delete(self):
        """批量删除指定时间范围的数据"""
        start_time = self.db_start_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")
        end_time = self.db_end_time.dateTime().toString("yyyy-MM-dd HH:mm:ss")

        # 确认对话框（偏好里可以关掉）
        if self._pref_flag('confirm_delete', True):
            reply = QMessageBox.question(
                self, '确认批量删除',
                f'确定要删除 {start_time} 至 {end_time} 期间的所有数据吗？\n此操作不可恢复！',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
        else:
            reply = QMessageBox.Yes

        if reply == QMessageBox.Yes:
            try:
                deleted_count = self.db_manager.delete_measurements_by_time_range(start_time, end_time)

                # 刷新表格
                self._on_database_search()

                self.status_label.setText(f"批量删除完成，共删除 {deleted_count} 条记录")
                QMessageBox.information(self, "成功", f"已删除 {deleted_count} 条数据")
            except Exception as e:
                print(f"批量删除失败: {e}")
                QMessageBox.critical(self, "错误", f"批量删除失败: {str(e)}")

    def _on_database_export_csv(self):
        """将数据库中的数据导出为CSV文件

        导出条件与表格上看到的**完全一致**（复用 _collect_db_filters），
        否则会出现"表格筛了 MMSI，导出却是全量"这种对不上的情况。
        """
        filters = self._collect_db_filters()

        try:
            # 查询数据库中的数据
            results = self.db_manager.search_measurements(
                start_time=filters['start_time'],
                end_time=filters['end_time'],
                min_height=filters['min_height'],
                max_height=filters['max_height'],
                source_type=filters['source_type'],
                mmsi=filters['mmsi'],
                track_uid=filters['track_uid'],
                limit=100000  # 导出不限制数量
            )

            if not results:
                QMessageBox.information(self, "提示", "查询范围内没有数据")
                return

            # 选择保存路径
            from PyQt5.QtWidgets import QFileDialog
            from Core.utils.app_paths import get_export_dir
            default_filename = os.path.join(
                get_export_dir(),
                f"measurements_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
            file_path, _ = QFileDialog.getSaveFileName(
                self, "导出CSV文件", default_filename,
                "CSV Files (*.csv);;All Files (*)"
            )

            if not file_path:
                return  # 用户取消

            # 写入CSV文件
            def safe_float(val, fmt='.4f'):
                """安全转换为浮点数格式字符串"""
                if val is None or val == '' or val == '—':
                    return '—'
                try:
                    return f"{float(val):{fmt}}"
                except (ValueError, TypeError):
                    return '—'

            def safe_percent(val):
                """安全转换为百分比格式字符串"""
                if val is None or val == '' or val == '—':
                    return '—'
                try:
                    return f"{float(val):.2%}"
                except (ValueError, TypeError):
                    return '—'

            with open(file_path, 'w', encoding='utf-8-sig', newline='') as f:
                # 写入表头
                f.write("ID,来源,时间,MMSI,航迹,原始高度(m),改正高度(m),改正量(m),"
                        "置信度,距离(m),焦距(mm),水平角(度),俯仰角(度),图片路径\n")

                # 写入数据行
                for row in results:
                    source = "图片" if row.get('source_type') == 'image' else "视频"
                    # 距离列的字段名是 laser_distance（表里就是这个列名）。
                    # 早先这里写成 row.get('distance')，取不到值，
                    # 导出的 CSV 距离列全是空值 —— 已修正。
                    f.write(f"{row.get('id', '')},{source},{row.get('timestamp', '')},"
                            f"{row.get('mmsi', '')},{row.get('track_uid', '')},"
                            f"{safe_float(row.get('raw_height'))},"
                            f"{safe_float(row.get('corrected_height'))},{safe_float(row.get('correction_amount'), '+.4f')},"
                            f"{safe_percent(row.get('confidence'))},{safe_float(row.get('laser_distance'), '.1f')},"
                            f"{safe_float(row.get('focal_length_mm'), '.1f')},{safe_float(row.get('pan_deg'), '.2f')},"
                            f"{safe_float(row.get('tilt_deg'), '.2f')},{row.get('image_path', '')}\n")

            self.status_label.setText(f"✅ 导出成功：已导出 {len(results)} 条记录到 {file_path}")
            QMessageBox.information(self, "成功", f"已导出 {len(results)} 条记录到：\n{file_path}")

        except Exception as e:
            print(f"导出CSV失败: {e}")
            QMessageBox.critical(self, "错误", f"导出失败: {str(e)}")

    def _on_database_locate(self):
        """复用定位功能：加载图片并显示检测结果"""
        if not hasattr(self, 'current_db_record') or not self.current_db_record:
            return

        record = self.current_db_record

        # 1. 检查是否为图片数据
        if record.get('source_type') != 'image':
            QMessageBox.warning(self, "提示", "复用定位功能仅支持从图片截取的数据")
            return

        image_path = record.get('image_path')
        if not image_path or not os.path.exists(image_path):
            QMessageBox.warning(self, "错误", f"找不到图片文件：{image_path}")
            return

        try:
            # 2. 停止当前视频（如果有）
            self._force_stop_video()

            # 3. 加载并显示图片
            self.current_image_path = image_path
            from Core.utils.image_io import imread_unicode
            self.show_frame(imread_unicode(image_path))

            # 4. 恢复并显示历史检测结果
            # 从数据库记录中恢复参数
            params = {
                'f_mm': record.get('focal_length_mm'),
                'fov_w_deg': record.get('fov_deg'),
                'pan_deg': record.get('pan_deg'),
                'tilt_deg': record.get('tilt_deg'),
                'valid': True
            }

            # 更新UI上的参数显示
            self.update_camera_params(params)

            # 更新手动参数输入框（可选，为了方便用户查看）
            # 说明：手动输入框统一存放在 self.manual_input_widgets 里（键名见 ui_builders.py），
            # 这里按同样的键名回填，避免访问不存在的属性导致整段"复用定位"流程异常终止。
            widgets = getattr(self, 'manual_input_widgets', {}) or {}

            def _fill(key, value, fmt=None):
                edit = widgets.get(key)
                if edit is None:
                    return
                if value is None:
                    edit.setText('')
                elif fmt is not None:
                    edit.setText(fmt.format(value))
                else:
                    edit.setText(str(value))

            _fill('laser_distance', record.get('laser_distance'), '{:.1f}')
            _fill('f_mm', record.get('focal_length_mm'), '{:.1f}')
            _fill('fov_w_deg', record.get('fov_deg'), '{:.2f}')

            # 云台角度在界面上是"水平/俯仰"合并输入框，格式为 "pan/tilt"
            pan_val = record.get('pan_deg')
            tilt_val = record.get('tilt_deg')
            if pan_val is not None or tilt_val is not None:
                _fill('pan_deg', None)
                pan_edit = widgets.get('pan_deg')
                if pan_edit is not None:
                    pan_edit.setText('{:.2f}/{:+.2f}'.format(
                        float(pan_val or 0.0), float(tilt_val or 0.0)))

            # 5. 在"检测结果"文本框中显示历史高度信息
            # 由于我们只存了高度值，没有存完整的 ships_info 对象（如 bbox 等），
            # 这里我们手动构建一个简化的显示文本
            raw_height = record.get('raw_height')
            corrected_height = record.get('corrected_height')
            correction = corrected_height - raw_height if raw_height is not None else 0

            # 富文本令牌：颜色跟主题走、字号跟界面缩放走
            T = html_tokens()
            fs_body = font_px('font_body')
            fs_caption = font_px('font_caption')

            html = f"""
            <div style='background: {T['surface']}; border: 1px solid {T['border']}; border-radius: 8px; padding: 10px; margin-bottom: 10px;'>
                <div style='background: {T['accent']}; color: #FFFFFF; padding: 4px 8px; border-radius: 2px; margin-bottom: 6px;'>
                    <span style='font-weight: bold; font-size: {fs_body}px;'>历史检测结果 (ID: {record['id']})</span>
                    <span style='float: right; font-size: {fs_caption}px;'>时间: {record['timestamp']}</span>
                </div>
                <table style='width: 100%; font-size: {fs_body}px; color: {T['text']}; white-space: nowrap; border-collapse: separate; border-spacing: 60px 12px;' cellpadding='6'>
                    <tr>
                        <td style='color: {T['text2']};'>原始高度:</td>
                        <td style='color: {T['text2']};'>{raw_height:.4f} m</td>
                    </tr>
                    <tr>
                        <td style='color: {T['text2']};'>改正高度:</td>
                        <td style='color: {T['success']}; font-weight: bold;'>{corrected_height:.4f} m</td>
                    </tr>
                    <tr>
                        <td style='color: {T['text2']};'>改正量:</td>
                        <td style='color: {T['danger']};'>{correction:+.4f} m</td>
                    </tr>
                </table>
            </div>
            """
            self.ships_result_text.setHtml(html)

            # 6. 切换到"检测结果"选项卡
            self.tab_widget.setCurrentIndex(0)  # 假设"检测结果"是第一个Tab

            self.status_label.setText(f"已加载历史数据: ID {record['id']}")

        except Exception as e:
            print(f"复用定位失败: {e}")
            import traceback
            traceback.print_exc()
            QMessageBox.critical(self, "错误", f"加载失败: {str(e)}")
