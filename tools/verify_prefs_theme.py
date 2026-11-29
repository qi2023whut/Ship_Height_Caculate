"""
偏好持久化 + 主题系统 的自检脚本

覆盖：
    1. 偏好读写往返（存 → 读 → 一致）
    2. 坏配置兜底（损坏 JSON、字段类型不对、越界值）
    3. 主题切换（跟随系统 / 明亮 / 黑暗）与样式表令牌
    4. 富文本令牌跟随主题（深色下不再出现白底卡片）
    5. 界面缩放系数与 scale_px

用法：python tools/verify_prefs_theme.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PASS = 0
FAIL = 0


def check(name, cond, detail=''):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f'  [PASS] {name}' + (f'  {detail}' if detail else ''))
    else:
        FAIL += 1
        print(f'  [FAIL] {name}' + (f'  {detail}' if detail else ''))


def section(title):
    print(f'\n=== {title} ===')


# ----------------------------------------------------------------------
section('1. 偏好读写往返')
from UI.prefs import AppPreferences, DETECT_HZ_STEPS  # noqa: E402

tmp_dir = tempfile.mkdtemp(prefix='ship_prefs_')
path = os.path.join(tmp_dir, 'prefs.json')

prefs = AppPreferences()
prefs.theme = 'dark'
prefs.ui_scale = 1.25
prefs.detect_hz = 5
prefs.auto_load_last_dir = False
prefs.last_dir = 'D:/videos'
prefs.last_model = 'D:/models/best.pt'
check('保存成功', prefs.save(path))
check('文件已生成', os.path.exists(path))

loaded = AppPreferences.load(path)
check('主题读回一致', loaded.theme == 'dark', loaded.theme)
check('缩放读回一致', abs(loaded.ui_scale - 1.25) < 1e-9, str(loaded.ui_scale))
check('检测频率读回一致', loaded.detect_hz == 5, str(loaded.detect_hz))
check('布尔项读回一致', loaded.auto_load_last_dir is False)
check('上次目录读回一致', loaded.last_dir == 'D:/videos')
check('上次模型读回一致', loaded.last_model == 'D:/models/best.pt')

with open(path, 'r', encoding='utf-8') as fh:
    raw = json.load(fh)
check('文件是合法 JSON 且含全部键',
      set(raw) == set(AppPreferences().to_dict()), str(sorted(raw)))

# ----------------------------------------------------------------------
section('2. 坏配置兜底')
bad = os.path.join(tmp_dir, 'bad.json')
with open(bad, 'w', encoding='utf-8') as fh:
    fh.write('{ not json at all')
p = AppPreferences.load(bad)
check('损坏 JSON 退回默认', p.theme == 'system' and p.ui_scale == 1.0)

check('文件不存在也退回默认',
      AppPreferences.load(os.path.join(tmp_dir, 'nope.json')).detect_hz == 1)

p2 = AppPreferences.from_dict({
    'theme': 'rainbow',        # 非法主题
    'ui_scale': 99.0,          # 越界
    'detect_hz': 7,            # 不在档位里
    'auto_load_last_dir': 'yes',   # 类型不对
})
check('非法主题退回 system', p2.theme == 'system', p2.theme)
check('越界缩放退回 1.0', abs(p2.ui_scale - 1.0) < 1e-9, str(p2.ui_scale))
check('非法频率退回 1', p2.detect_hz == 1, str(p2.detect_hz))
check('类型不对的布尔按真处理', p2.auto_load_last_dir is True)
check('from_dict(None) 不崩', AppPreferences.from_dict(None).theme == 'system')
check('update() 链式生效',
      AppPreferences().update(theme='light').theme == 'light')

# ----------------------------------------------------------------------
section('3. 主题切换')
from UI.style import (THEME_DARK, THEME_LABELS, THEME_LIGHT,  # noqa: E402
                       THEME_SYSTEM, get_app_stylesheet, get_theme,
                       html_tokens, resolve_dark, set_theme,
                       get_stylesheet, get_ui_scale, scale_px, set_ui_scale)

check('默认主题是跟随系统', get_theme() == THEME_SYSTEM, get_theme())
check('设置明亮', set_theme(THEME_LIGHT) == THEME_LIGHT)
check('明亮 → resolve_dark 为 False', resolve_dark() is False)
check('设置黑暗', set_theme(THEME_DARK) == THEME_DARK)
check('黑暗 → resolve_dark 为 True', resolve_dark() is True)
check('非法主题退回 system', set_theme('rainbow') == THEME_SYSTEM)
check('主题名有中文标签',
      THEME_LABELS[THEME_SYSTEM] == '跟随系统'
      and THEME_LABELS[THEME_LIGHT] == '明亮'
      and THEME_LABELS[THEME_DARK] == '黑暗')

light_sheet = get_stylesheet(dark=False)
dark_sheet = get_stylesheet(dark=True)
check('亮/暗样式表不同', light_sheet != dark_sheet)
check('暗色样式表含深色底', '#1C1C1E' in dark_sheet)
check('亮色样式表含浅色底', '#F2F2F7' in light_sheet)

set_theme(THEME_DARK)
check('get_app_stylesheet 跟随当前主题', get_app_stylesheet() == dark_sheet)
set_theme(THEME_LIGHT)
check('get_app_stylesheet 跟随当前主题（亮）', get_app_stylesheet() == light_sheet)

# ----------------------------------------------------------------------
section('4. 富文本令牌跟随主题')
set_theme(THEME_LIGHT)
light_tokens = html_tokens()
set_theme(THEME_DARK)
dark_tokens = html_tokens()
check('深色下文本色变亮', dark_tokens['text'] != light_tokens['text'],
      f"{light_tokens['text']} -> {dark_tokens['text']}")
check('深色下卡片底色变深', dark_tokens['surface'] != light_tokens['surface'])
check('两种主题都有 success/warning/danger',
      all(k in dark_tokens for k in ('success', 'warning', 'danger',
                                     'success_soft', 'warning_soft',
                                     'danger_soft')))
check('显式指定 dark=True 时用暗色',
      html_tokens(dark=True)['text'] == dark_tokens['text'])
check('显式指定 dark=False 时用亮色',
      html_tokens(dark=False)['text'] == light_tokens['text'])
set_theme(THEME_SYSTEM)

# ----------------------------------------------------------------------
section('5. 界面缩放')
set_ui_scale(1.0)
check('scale_px(100) @100% = 100', scale_px(100) == 100, str(scale_px(100)))
set_ui_scale(1.5)
check('scale_px(100) @150% = 150', scale_px(100) == 150, str(scale_px(100)))
check('scale_px(0) 至少为 1', scale_px(0) == 1)
set_ui_scale(0.5)
check('scale_px(100) @50% = 50', scale_px(100) == 50, str(scale_px(100)))
set_ui_scale(5.0)
check('缩放被钳制到 1.5（滑块上限）', abs(get_ui_scale() - 1.5) < 1e-9, str(get_ui_scale()))
set_ui_scale(0.1)
check('缩放被钳制到 0.5（滑块下限）', abs(get_ui_scale() - 0.5) < 1e-9, str(get_ui_scale()))
set_ui_scale('abc')
check('非法缩放退回 1.0', abs(get_ui_scale() - 1.0) < 1e-9, str(get_ui_scale()))
set_ui_scale(1.0)

# 缩放滑块控件本身
from UI.scale_slider import ScaleSlider  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication(sys.argv[:1])
ss = ScaleSlider('缩放:')
check('滑块默认 100%', ss.value() == 100, str(ss.value()))
check('滑块行程 50% ~ 150%',
      ss.slider.minimum() == 50 and ss.slider.maximum() == 150,
      f'{ss.slider.minimum()}~{ss.slider.maximum()}')
ss.setValue(175)
check('超出上限被钳制到 150', ss.value() == 150, str(ss.value()))
ss.setValue(20)
check('低于下限被钳制到 50', ss.value() == 50, str(ss.value()))
ss.setValue(120)
check('设定 120% 生效', ss.value() == 120 and abs(ss.scale() - 1.2) < 1e-9,
      f'{ss.value()} {ss.scale()}')
_seen = []
_committed = []
ss.scaleChanged.connect(lambda v: _seen.append(v))
ss.scaleCommitted.connect(lambda v: _committed.append(v))
ss.slider.setValue(85)
check('拖动滑块发出 scaleChanged',
      bool(_seen) and abs(_seen[-1] - 0.85) < 1e-9, str(_seen[-1:]))
check('拖动过程中不重建界面（还没 commit）', not _committed, str(_committed))
ss._on_slider_released()
check('松手后发出 scaleCommitted（这时才重建界面）',
      bool(_committed) and abs(_committed[-1] - 0.85) < 1e-9, str(_committed[-1:]))

# 程序化设值不应触发任何信号（避免重建界面时自己把自己重建了）
_seen.clear()
_committed.clear()
ss.setValue(110)
check('程序化设值不发信号',
      not _seen and not _committed, f'{_seen} {_committed}')
check('程序化设值后读数正确', ss.value() == 110, str(ss.value()))

# ----------------------------------------------------------------------
import shutil  # noqa: E402
shutil.rmtree(tmp_dir, ignore_errors=True)

print('\n' + '=' * 60)
print(f'通过 {PASS} 项，失败 {FAIL} 项')
print('全部通过 ✔' if FAIL == 0 else '存在失败项 ✘')
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
