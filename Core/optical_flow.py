import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque
import matplotlib.pyplot as plt


class ShipWaterlineDetector:
    def __init__(self, yolo_model_path):
        # 加载YOLO模型
        self.model = YOLO(yolo_model_path)

        # Farneback光流参数
        self.farneback_params = {
            'pyr_scale': 0.5,
            'levels': 3,
            'winsize': 15,
            'iterations': 3,
            'poly_n': 5,
            'poly_sigma': 1.1,
            'flags': 0
        }

        # 水线检测参数
        self.hough_threshold = 50
        self.min_line_length_ratio = 0.3
        self.max_line_gap = 20
        self.horizontal_tolerance = 15

        # 水线搜索ROI参数：从检测框底部向上20像素，向下20像素（总高度40像素）
        self.waterline_roi_height = 40  # 水线搜索区域高度（像素）
        self.waterline_roi_up_offset = 20  # 从检测框底部向上偏移量
        self.waterline_roi_down_offset = 20  # 从检测框底部向下偏移量

        # 时序滤波
        self.waterline_history = deque(maxlen=10)
        self.prev_gray = None

    def get_ship_roi(self, detections, frame_shape):
        """从YOLO检测结果中提取船舶ROI"""
        frame_height, frame_width = frame_shape[:2]

        if len(detections) == 0:
            return None

        # 选择置信度最高的船舶检测框
        best_detection = max(detections, key=lambda x: x[4])
        x1, y1, x2, y2, conf, cls = best_detection

        return (int(x1), int(y1), int(x2), int(y2))

    def get_waterline_search_roi(self, ship_box, frame_shape):
        """根据船舶检测框创建水线搜索ROI（覆盖检测框底部附近区域）"""
        if ship_box is None:
            return None

        x1, y1, x2, y2 = ship_box
        frame_height, frame_width = frame_shape[:2]

        # 搜索区域：从检测框底部向上20像素开始，向下20像素结束
        roi_y1 = max(0, y2 - self.waterline_roi_up_offset)
        roi_y2 = min(frame_height, y2 + self.waterline_roi_down_offset)

        # 水平方向稍微扩展一点，覆盖船体宽度
        roi_x1 = max(0, x1 - 10)
        roi_x2 = min(frame_width, x2 + 10)

        return (roi_x1, roi_y1, roi_x2, roi_y2)

    def compute_optical_flow(self, prev_gray, curr_gray):
        """计算稠密光流"""
        if prev_gray is None:
            return None
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, **self.farneback_params)
        return flow

    def draw_dashed_rectangle(self, img, x1, y1, x2, y2, color, thickness=2, dash_length=15):
        """绘制虚线矩形框"""
        # 上边
        for i in range(x1, x2, dash_length * 2):
            cv2.line(img, (i, y1), (min(i + dash_length, x2), y1), color, thickness)
        # 下边
        for i in range(x1, x2, dash_length * 2):
            cv2.line(img, (i, y2), (min(i + dash_length, x2), y2), color, thickness)
        # 左边
        for i in range(y1, y2, dash_length * 2):
            cv2.line(img, (x1, i), (x1, min(i + dash_length, y2)), color, thickness)
        # 右边
        for i in range(y1, y2, dash_length * 2):
            cv2.line(img, (x2, i), (x2, min(i + dash_length, y2)), color, thickness)

    def draw_arrow(self, img, start_point, end_point, color, thickness=2, tip_length=0.3):
        """绘制箭头"""
        cv2.arrowedLine(img, start_point, end_point, color, thickness, tipLength=tip_length)

    def detect_waterline_in_search_roi(self, search_roi_frame, search_roi, frame_width):
        """在搜索ROI区域内检测水线"""
        if search_roi_frame is None or search_roi_frame.size == 0:
            return None

        roi_x1, roi_y1, roi_x2, roi_y2 = search_roi
        roi_height, roi_width = search_roi_frame.shape[:2]

        # 预处理
        gray = cv2.cvtColor(search_roi_frame, cv2.COLOR_BGR2GRAY)

        # 对比度增强
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_enhanced = clahe.apply(gray)

        # 高斯滤波
        gray_blurred = cv2.GaussianBlur(gray_enhanced, (5, 5), 0)

        # 边缘检测（使用更灵敏的参数）
        edges = cv2.Canny(gray_blurred, 20, 80)

        # 形态学操作（连接断开的边缘）
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        # 水平边缘投影
        horizontal_projection = np.sum(edges, axis=1)

        if len(horizontal_projection) > 0 and np.max(horizontal_projection) > 0:
            # 平滑投影曲线
            kernel_smooth = np.ones(3) / 3
            smoothed_proj = np.convolve(horizontal_projection, kernel_smooth, mode='same')

            # 找到投影最强的行（水线位置）
            best_row_in_roi = np.argmax(smoothed_proj)
            max_val = smoothed_proj[best_row_in_roi]

            # 如果边缘响应太弱，可能没有水线
            if max_val < 30:
                return None

            # 在最佳行附近收集边缘点
            search_range = 5
            y_start = max(0, best_row_in_roi - search_range)
            y_end = min(roi_height, best_row_in_roi + search_range + 1)

            # 收集边缘点
            edge_points = []
            for y in range(y_start, y_end):
                for x in range(roi_width):
                    if edges[y, x] > 0:
                        edge_points.append([x, y])

            if len(edge_points) < 10:  # 需要足够多的点
                return None

            # 使用RANSAC拟合直线
            points = np.array(edge_points, dtype=np.float32)

            # 拟合直线
            [vx, vy, x0, y0] = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)

            vx = float(vx[0])
            vy = float(vy[0])
            x0 = float(x0[0])
            y0 = float(y0[0])

            # 计算直线斜率（应该接近水平）
            if abs(vx) > 0.01:
                slope = vy / vx
                # 如果斜率太大（太倾斜），尝试强制水平
                if abs(slope) > 0.3:
                    # 使用边缘点的平均y坐标作为水平线
                    avg_y = np.mean([p[1] for p in edge_points])
                    best_row_in_roi = int(avg_y)

                # 延长水线：扩展到整个ROI宽度并额外延长50像素
                extension = 50
                x1_line = -extension
                y1_line = roi_y1 + best_row_in_roi
                x2_line = roi_width - 1 + extension
                y2_line = roi_y1 + best_row_in_roi

                # 转换到原图坐标
                x1_global = max(0, roi_x1 + x1_line)
                y1_global = y1_line
                x2_global = min(frame_width, roi_x1 + x2_line)
                y2_global = y2_line

                return (x1_global, y1_global, x2_global, y2_global)

        return None

    def temporal_filter(self, current_line):
        """时序一致性滤波"""
        if current_line is None:
            if len(self.waterline_history) > 0:
                valid_lines = [l for l in self.waterline_history if l is not None]
                if valid_lines:
                    y_coords = [l[1] for l in valid_lines]
                    median_y = int(np.median(y_coords))
                    last_line = self.waterline_history[-1]
                    if last_line is not None:
                        return (last_line[0], median_y, last_line[2], median_y)
            return None

        self.waterline_history.append(current_line)

        # 中位数滤波
        if len(self.waterline_history) >= 5:
            valid_lines = [l for l in self.waterline_history if l is not None]
            if valid_lines:
                y_coords = [l[1] for l in valid_lines]
                median_y = int(np.median(y_coords))
                current_y = current_line[1]
                # 如果偏离中位数太大，使用中位数
                if abs(current_y - median_y) > 15:
                    return (current_line[0], median_y, current_line[2], median_y)

        return current_line

    def process_frame(self, frame, results):
        """处理单帧图像"""
        frame_height, frame_width = frame.shape[:2]

        # 解析YOLO检测结果
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy()

            for box, conf, cls in zip(boxes, confs, classes):
                detections.append([box[0], box[1], box[2], box[3], conf, cls])

        # 获取船舶检测框
        ship_box = self.get_ship_roi(detections, frame.shape)

        waterline = None
        waterline_search_roi = None

        if ship_box is not None:
            # 获取水线搜索ROI（在检测框下方）
            waterline_search_roi = self.get_waterline_search_roi(ship_box, frame.shape)

            if waterline_search_roi is not None:
                x1, y1, x2, y2 = waterline_search_roi
                search_roi_frame = frame[y1:y2, x1:x2]

                # 检测水线 —— 传递frame_width修复报错
                waterline = self.detect_waterline_in_search_roi(search_roi_frame, waterline_search_roi, frame_width)

                # 时序滤波
                waterline = self.temporal_filter(waterline)

        return waterline, waterline_search_roi, detections, ship_box

    def process_box(self, frame, ship_box):
        """核心方法：针对指定的船舶框进行水线提取（不运行独立YOLO）"""
        waterline = None
        waterline_search_roi = None
        
        if ship_box is not None:
            # 获取水线搜索ROI（在检测框底部附近）
            waterline_search_roi = self.get_waterline_search_roi(ship_box, frame.shape)
            
            if waterline_search_roi is not None:
                x1, y1, x2, y2 = waterline_search_roi
                search_roi_frame = frame[y1:y2, x1:x2]
                
                # 在指定ROI内检测水线
                waterline = self.detect_waterline_in_search_roi(search_roi_frame, waterline_search_roi, frame.shape[1])
                
                # 改动：在集成模式下禁用内部全局滤波器，避免多目标数据污染
                # waterline = self.temporal_filter(waterline)
                pass
                
        return waterline, waterline_search_roi


# ============================================================================
# ShipEdgeExtractor 类（用于detector.py集成）
# ============================================================================
class ShipEdgeExtractor:
    """船舶边缘精化提取器 - 使用光流法检测水线"""
    def __init__(self, use_optical_flow=False):
        self.use_optical_flow = use_optical_flow
        self.waterline_detector = None
        self.shared_model = None
        # ── 关键：按目标 ID 维护独立历史，解决多目标干扰导致的抖动 ──
        self.ship_histories = {} 
        self.max_history_age = 30  # 历史记录最大保留帧数
    
    def set_method(self, method):
        """设置光流方法"""
        pass
    
    def set_shared_model(self, model):
        """设置共享的YOLO模型（来自detector）"""
        self.shared_model = model
        # 初始化水线检测器（只初始化一次）
        if self.waterline_detector is None and model is not None:
            self.waterline_detector = ShipWaterlineDetector(model)
    
    def extract_refined_edges(self, image, bbox, prev_image=None, ship_id=-1, distance=1000.0):
        """提取精化的船舶边缘（水线）
        
        使用独立目标的 EMA 平滑滤波逻辑，确保数值稳定。
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]
        
        if self.waterline_detector is None:
            return {'top_edge': (y1, 0.0), 'water_edge': (y2, 0.0), 'waterline_roi': None}
        
        try:
            # 1. 坐标取整
            ship_box = (x1, y1, x2, y2)
            
            # 2. 调用核心方法探测水线
            waterline, waterline_roi = self.waterline_detector.process_box(image, ship_box)
            
            # 3. 如果探测成功，应用 EMA 平滑滤波
            if waterline is not None:
                _, y_water_raw, _, _ = waterline
                
                # 计算动态平滑系数 alpha (距离越远，波动越敏感，滤波需越强)
                # 针对 1000m-5000m 范围进行智能调节
                base_alpha = 0.25
                if distance > 4000: base_alpha = 0.05
                elif distance > 3000: base_alpha = 0.08
                elif distance > 2000: base_alpha = 0.12
                elif distance > 1000: base_alpha = 0.18
                
                # 应用分目标平滑
                smoothed_y = self._apply_ema_filter(ship_id, y_water_raw, base_alpha)
                
                return {
                    'top_edge': (y1, 0.0),  
                    'water_edge': (int(smoothed_y), 0.8),
                    'waterline_roi': waterline_roi
                }
            else:
                return {
                    'top_edge': (y1, 0.0),
                    'water_edge': (int(y2), 0.0),
                    'waterline_roi': waterline_roi
                }
                
        except Exception as e:
            print(f"[水线精化] 异常: {e}")
            return {'top_edge': (y1, 0.0), 'water_edge': (y2, 0.0), 'waterline_roi': None}

    def _apply_ema_filter(self, ship_id, current_y, alpha):
        """指数加权移动平均滤波器 + 离群值抑制"""
        if ship_id <= 0:
            return current_y
            
        if ship_id not in self.ship_histories:
            self.ship_histories[ship_id] = float(current_y)
            return current_y
            
        last_y = self.ship_histories[ship_id]
        
        # ── 关键：增加离群值过滤 ──
        # 如果单帧坐标跳变超过了 12 像素 (在 3km 外这通常是不合理的海浪或伪影)
        if abs(current_y - last_y) > 12:
            # 缓慢向新数值靠拢，而不是直接采纳
            alpha = alpha * 0.3
            
        smoothed_y = alpha * current_y + (1 - alpha) * last_y
        self.ship_histories[ship_id] = smoothed_y
        return smoothed_y


def refine_ship_edges_optical_flow(image, prev_image, bbox, flow=None):
    """使用光流法优化船舶边缘（兼容接口）"""
    extractor = ShipEdgeExtractor(use_optical_flow=True)
    return extractor.extract_refined_edges(image, bbox, prev_image)


# ============================================================================
# main函数
# ============================================================================
def main():
    import os
    
    # YOLO模型路径 - 使用项目根目录的best.pt
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    yolo_model_path = os.path.join(current_dir, "best.pt")
    
    # 检查模型是否存在
    if not os.path.exists(yolo_model_path):
        print(f"错误：模型文件不存在: {yolo_model_path}")
        print("请在项目根目录放置 best.pt 文件")
        return

    # 视频路径 - 如果需要测试，请指定完整路径
    video_path = None  # 需要用户指定
    
    if video_path is None:
        print("请指定视频路径")
        print(f"YOLO模型已找到: {yolo_model_path}")
        print("\n使用方法示例:")
        print('  video_path = r"D:\\path\\to\\your\\video.mp4"')
        print("  main()  # 或者修改此函数中的 video_path")
        return

    # 加载YOLO模型
    print("加载YOLO模型...")
    model = YOLO(yolo_model_path)

    # 初始化水线检测器
    detector = ShipWaterlineDetector(yolo_model_path)

    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"错误：无法打开视频文件: {video_path}")
        return

    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"视频信息：{total_frames} 帧，{fps} fps")

    # 创建输出视频
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('ship_waterline_detection.mp4', fourcc, fps, (frame_width, frame_height))

    frame_count = 0
    waterline_positions = []
    frame_numbers = []

    print("开始处理视频，按 'q' 键退出...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # YOLO预测
        results = model.predict(frame, verbose=False)

        # 检测水线
        waterline, waterline_search_roi, detections, ship_box = detector.process_frame(frame, results)

        # 绘制结果
        result_frame = frame.copy()

        # 1. 绘制YOLO检测框（半透明填充）统一改为2像素
        for det in detections:
            x1, y1, x2, y2, conf, cls = det
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # 半透明填充
            overlay = result_frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)
            cv2.addWeighted(overlay, 0.15, result_frame, 0.85, 0, result_frame)

            # 边框 2像素
            cv2.rectangle(result_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 标签背景
            label = f"SHIP {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            label_y = y1 - 10
            if label_y - 20 < 0:
                label_y = y2 + 25

            cv2.rectangle(result_frame, (x1, label_y - 20), (x1 + label_size[0] + 10, label_y), (0, 255, 0), -1)
            cv2.putText(result_frame, label, (x1 + 5, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # 2. 绘制水线搜索ROI区域（蓝色虚线框 2像素）
        if waterline_search_roi is not None:
            x1, y1, x2, y2 = waterline_search_roi
            detector.draw_dashed_rectangle(result_frame, x1, y1, x2, y2, (255, 0, 0), 2, 15)
            cv2.putText(result_frame, "Waterline ROI", (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # 3. 绘制水线（红色 2像素）
        if waterline is not None:
            x1, y1, x2, y2 = waterline
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # 绘制红色水线 2像素
            cv2.line(result_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # 水线标签
            label = f"WATERLINE Y:{y1}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

            label_x = min(x2 + 30, frame_width - label_size[0] - 20)
            label_y = y1 - 15

            if label_y < 25:
                label_y = y1 + 25
            if label_x + label_size[0] > frame_width - 20:
                label_x = x1 - label_size[0] - 30
                if label_x < 10:
                    label_x = x1 + 50

            overlay = result_frame.copy()
            cv2.rectangle(overlay, (label_x - 8, label_y - 22),
                          (label_x + label_size[0] + 8, label_y + 8), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, result_frame, 0.4, 0, result_frame)

            cv2.putText(result_frame, label, (label_x, label_y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # ✅ 修改：只从水线最右端(x2, y2)引出红色箭头
            arrow_start = (x2, y2)  # 水线最右端
            if label_x > x2:
                arrow_end_x = label_x - 10
            else:
                arrow_end_x = label_x + label_size[0] + 10
            arrow_end_y = label_y - 12
            arrow_end = (arrow_end_x, arrow_end_y)

            detector.draw_arrow(result_frame, arrow_start, arrow_end,
                                (0, 0, 255), 2, 0.3)  # 红色箭头，2像素

            # 水线端点
            cv2.circle(result_frame, (x1, y1), 4, (0, 0, 255), -1)
            cv2.circle(result_frame, (x2, y2), 4, (0, 0, 255), -1)

            waterline_positions.append(y1)
            frame_numbers.append(frame_count)

            if frame_count % 30 == 0:
                print(f"帧 {frame_count}: 水线位置 Y={y1}")
        else:
            if detections:
                cv2.putText(result_frame, "WATERLINE NOT DETECTED", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 信息面板
        info_panel_y = frame_height - 80
        overlay = result_frame.copy()
        cv2.rectangle(overlay, (10, info_panel_y), (300, frame_height - 10), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, result_frame, 0.4, 0, result_frame)

        if waterline_positions:
            cv2.putText(result_frame, f"Frame: {frame_count}", (20, info_panel_y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(result_frame, f"Waterline: {waterline_positions[-1]}px", (20, info_panel_y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            if len(waterline_positions) > 1:
                diff = waterline_positions[-1] - waterline_positions[-2]
                cv2.putText(result_frame, f"Change: {diff:+d}px", (20, info_panel_y + 75),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if abs(diff) < 5 else (0, 0, 255), 1)

        out.write(result_frame)
        cv2.imshow('Ship Waterline Detection', result_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # 绘制水线变化曲线
    if waterline_positions:
        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        plt.plot(frame_numbers, waterline_positions, 'b-', linewidth=1.5, alpha=0.7)
        if len(waterline_positions) > 10:
            from scipy import signal
            window = min(11, len(waterline_positions))
            if window % 2 == 0:
                window += 1
            if window >= 3:
                smoothed = signal.savgol_filter(waterline_positions, window, 3)
                plt.plot(frame_numbers, smoothed, 'r-', linewidth=2, label='Smoothed')
        plt.xlabel('Frame Number')
        plt.ylabel('Waterline Y Position (pixels)')
        plt.title('Waterline Position Over Time')
        plt.grid(True, alpha=0.3)
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.hist(waterline_positions, bins=30, edgecolor='black', alpha=0.7)
        plt.xlabel('Waterline Y Position (pixels)')
        plt.ylabel('Frequency')
        plt.title('Waterline Position Distribution')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('waterline_analysis.png', dpi=300)
        plt.show()

        print(f"\n统计结果：")
        print(f"平均水线位置：{np.mean(waterline_positions):.1f} 像素")
        print(f"水线波动：±{np.std(waterline_positions):.1f} 像素")
        print(
            f"检测成功率：{len(waterline_positions)}/{frame_count} = {len(waterline_positions) / frame_count * 100:.1f}%")

    print("\n处理完成！")


if __name__ == "__main__":
    main()