"""截屏工具：把指定窗口或整屏存成 PNG（仅用于人工核对界面效果）"""
import ctypes
import sys
from ctypes import wintypes

from PIL import ImageGrab

user32 = ctypes.windll.user32
user32.SetProcessDPIAware()

out = sys.argv[1] if len(sys.argv) > 1 else 'shot.png'
title_filter = sys.argv[2] if len(sys.argv) > 2 else None


def find_window():
    hits = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n == 0:
            return True
        buf = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        title = buf.value
        if title_filter and title_filter not in title:
            return True
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        w, h = rect.right - rect.left, rect.bottom - rect.top
        if w > 200 and h > 150:
            hits.append((hwnd, title, rect.left, rect.top, w, h))
        return True

    user32.EnumWindows(cb, 0)
    return hits


hits = find_window()
if hits:
    # 取面积最大的那个
    hwnd, title, l, t, w, h = max(hits, key=lambda x: x[4] * x[5])
    print(f'窗口: {title}  {w}x{h} @ ({l},{t})')
    img = ImageGrab.grab(bbox=(l, t, l + w, t + h), all_screens=True)
else:
    print('未找到窗口，截取整屏')
    img = ImageGrab.grab(all_screens=True)

img.save(out)
print(f'已保存 {out}  {img.size}')
