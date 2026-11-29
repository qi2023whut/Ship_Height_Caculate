"""
标注渲染核对：把示例图片的**全分辨率**标注结果存成 PNG。

用途：交付前人工确认「YOLO 检测框 / 标签卡片 / 尺寸标注 / 分割上下边缘」
在真实画面上是否清晰、是否互相遮挡。

距离取自示例 AIS CSV（按图片 OSD 时间戳插值），不是编的。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402

from Core.utils.app_paths import find_model_file  # noqa: E402
from Core.utils.image_io import imread_unicode  # noqa: E402
from Core.measurement.detector import ShipDetector  # noqa: E402
from Core.distance.integrated_distance_calculator import AISDataReader  # noqa: E402

sample_dir = os.path.join(ROOT, 'test_example_data')
sample_img = os.path.join(sample_dir, '413289060示例数据.jpg')
sample_csv = os.path.join(sample_dir, '413289060示例数据.csv')

out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'logs', 'gui_check')
os.makedirs(out_dir, exist_ok=True)

# ── 距离：按图片 OSD 时间戳从 AIS 轨迹插值 ──────────────────────
img = imread_unicode(sample_img)
if img is None:
    raise SystemExit(f'读不到图片: {sample_img}')

reader = AISDataReader(sample_csv)
reader.load_data()
dist, note = reader.get_interpolated_distance_at_time(
    '413289060', 1774426471000)
print(f'[AIS] 距离 = {dist:.2f} m（{note}）')

detector = ShipDetector(model_path=find_model_file('best.pt'))
detector.set_draw_options(show_labels=True, show_trails=True,
                           show_height_dimension=True, show_segmentation=True)

drawn, ships, params = detector.detect_ships(img, distance_m=float(dist))
print(f'[检测] 检出 {len(ships)} 艘船')
for s in ships:
    print(f'   高度 {s.height:.2f} m  原始 {s.raw_height:.2f} m  '
          f'置信度 {s.confidence:.2f}')
    for k, v in sorted((s.error_analysis or {}).items()):
        print(f'      {k} = {v}')

path = os.path.join(out_dir, 'annotated_full.png')
cv2.imwrite(path, drawn)
print('[输出]', path, drawn.shape)

# 原始图也存一份，方便对比
cv2.imwrite(os.path.join(out_dir, 'raw.png'), img)
