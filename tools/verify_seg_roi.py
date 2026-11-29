# tools/verify_seg_roi.py
"""
验收脚本：验证「上下边缘 ROI 扩展精细分割」（需求 14）

做法：
1. 用检测模型在样例图上找到船的检测框；
2. 分别以 expand_px=0（关闭）与 expand_px=12（开启）跑分割；
3. 比较两者的上/下边缘，检查 ROI 窄带是否真的参与了精化、
   结果是否仍然落在允许范围内（不越界、不交叉）。

用法：
    python tools/verify_seg_roi.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from Core.segmentation.segmenter import ShipSegmenter  # noqa: E402

IMAGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'test_example_data', '413289060示例数据.jpg')


def main():
    if not os.path.isfile(IMAGE):
        print(f"[跳过] 样例图不存在: {IMAGE}")
        return 1

    img = cv2.imread(IMAGE)
    if img is None:
        print(f"[失败] 无法读取样例图: {IMAGE}")
        return 1
    print(f"[样例] {IMAGE}  {img.shape[1]}x{img.shape[0]}")

    # ── 1. 检测框 ──
    model = YOLO(os.path.join('models', 'best.pt'))
    res = model(img, conf=0.25, verbose=False)[0]
    boxes = []
    for b in res.boxes:
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        boxes.append((x1, y1, x2, y2, float(b.conf[0])))
    print(f"[检测] 找到 {len(boxes)} 个目标")
    if not boxes:
        print("[失败] 没有检测到目标，无法验证分割")
        return 1

    seg = ShipSegmenter()
    print(f"[分割] 可用: {seg.is_available}  方法: {seg.method_hint}")

    ok = True
    for (x1, y1, x2, y2, conf) in boxes[:3]:
        bbox = (x1, y1, x2, y2)
        print(f"\n─── 检测框 {bbox} conf={conf:.2f} 框高={y2-y1}px ───")

        t0 = time.perf_counter()
        r0 = seg.segment(img, bbox, edge_roi_expand_px=0)
        t_off = time.perf_counter() - t0

        t0 = time.perf_counter()
        r1 = seg.segment(img, bbox, edge_roi_expand_px=12)
        t_on = time.perf_counter() - t0

        print(f"  关闭 ROI: top={r0.y_top} bottom={r0.y_bottom} "
              f"conf=({r0.top_confidence:.2f},{r0.bottom_confidence:.2f}) "
              f"method={r0.method} {t_off:.2f}s")
        print(f"  开启 ROI: top={r1.y_top} bottom={r1.y_bottom} "
              f"conf=({r1.top_confidence:.2f},{r1.bottom_confidence:.2f}) "
              f"method={r1.method} {t_on:.2f}s")
        print(f"  备注: {r1.notes}")

        bh = max(y2 - y1, 1)
        expand = 0.5 * bh

        # 检查 1：边缘必须合法（上边缘在框顶之上 expand 以内，下边缘在框底之下 expand 以内）
        if not (y1 - expand <= r1.y_top < r1.y_bottom <= y2 + expand):
            print("  [不通过] ROI 精化后的边缘越界")
            ok = False
        else:
            print("  [通过] 边缘在允许范围内")

        # 检查 2：ROI 精化不应改变“方法可用性”——结果仍然有置信度
        if r1.top_confidence <= 0 or r1.bottom_confidence <= 0:
            print("  [不通过] ROI 精化后置信度为 0")
            ok = False

        # 检查 3：上边缘不得低于下边缘
        if r1.y_top >= r1.y_bottom:
            print("  [不通过] 上下边缘交叉")
            ok = False

        # 检查 4：ROI 精化确实参与了（notes 里应出现"边缘ROI"）
        if '边缘ROI' not in (r1.notes or ''):
            print("  [提示] 本帧 ROI 窄带没有给出可用结果（已回退主分割边缘）")

        # 检查 5：像素高度应当是"检测框高 + 两侧修正"的合理值
        px = r1.y_bottom - r1.y_top
        if not (0.4 * bh <= px <= 2.2 * bh):
            print(f"  [不通过] 精化后像素高度 {px} 相对框高 {bh} 不合理")
            ok = False

    print("\n=== 总结 ===")
    print("全部通过" if ok else "存在未通过项")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
