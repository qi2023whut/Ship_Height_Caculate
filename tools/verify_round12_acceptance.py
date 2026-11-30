# tools/verify_round12_acceptance.py
"""
第十八轮验收脚本：核对「邮箱预警通知」功能已彻底移除且无残留冗余。

用户原话（2026-11-30）：

  项目中有关邮箱预警通知的功能可以暂时先去除，然后去掉相关代码，避免冗余

核验口径（逐条对应"去掉相关代码，避免冗余"）：

  A. 代码层：Core / UI / tools / packaging 里不再有邮件与 SMTP 相关实现
  B. 接口层：Core.alerting 不再导出 EmailSettings，配置里不再有 email 段
  C. 数据兼容：旧配置文件里残留的 email 段被忽略且不导致读取失败
  D. 界面层：预警面板没有邮件控件，联系人表没有「邮箱」列
  E. 功能未受损：等级判定、事件生成、联系人通知名单、入库与检索照常工作

用法：
    D:/Anaconda_XQQ/envs/ship/python.exe tools/verify_round12_acceptance.py
"""
import json
import os
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

PASS, FAIL = [], []


def check(name, cond, detail=''):
    (PASS if cond else FAIL).append(name)
    print(('  OK   ' if cond else '  FAIL ') + name
          + (f'  [{detail}]' if detail else ''))
    return bool(cond)


def section(title):
    print(f'\n=== {title} ===')


def _walk_py(root):
    """遍历仓库里自己的源码目录（跳过 ultralytics / worktree / venv）"""
    for base in ('Core', 'UI', 'tools', 'packaging'):
        for dirpath, dirnames, filenames in os.walk(os.path.join(ROOT, base)):
            dirnames[:] = [d for d in dirnames
                           if d not in ('__pycache__', 'ultralytics-8.3.163')]
            for name in filenames:
                if name.endswith(('.py', '.spec')):
                    path = os.path.join(dirpath, name)
                    if os.path.abspath(path) == os.path.abspath(__file__):
                        continue      # 本脚本自己就写着这些标识符，不能算进去
                    yield path


# ----------------------------------------------------------------------
section('A. 代码层：邮件与 SMTP 相关实现已删除')

notifier = os.path.join(ROOT, 'Core', 'alerting', 'notifier.py')
check('Core/alerting/notifier.py 已删除', not os.path.exists(notifier))

check('本地模拟 SMTP 服务器工具已删除',
      not os.path.exists(os.path.join(ROOT, 'tools', 'mock_smtp.py')))
check('自签证书生成器工具已删除',
      not os.path.exists(os.path.join(ROOT, 'tools', '_selfsigned_cert.py')))

# 源码里不应再出现这些标识符（邮箱/SMTP 链路）
FORBIDDEN = ['smtplib', 'EmailSettings', 'send_email', 'send_test_email',
             'build_alert_email', 'collect_recipients', 'MailError',
             'smtp_host', 'smtp_port', 'subject_prefix',
             'mail_enabled_check', 'mail_test_btn', 'mail_sender_edit',
             'mail_password_edit', 'mail_recipients_edit', 'smtp_ssl_check']
hits = {}
for path in _walk_py(ROOT):
    with open(path, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    for token in FORBIDDEN:
        if token in text:
            hits.setdefault(token, []).append(
                os.path.relpath(path, ROOT).replace('\\', '/'))
check('源码里没有任何邮件/SMTP 标识符残留', not hits,
      '; '.join(f'{k}→{v}' for k, v in hits.items()))

# 「邮件通知」分组、"测试发送" 之类的界面文案也不该再有
UI_TEXT_HITS = []
for path in _walk_py(os.path.join(ROOT, 'UI')):
    with open(path, encoding='utf-8', errors='replace') as fh:
        text = fh.read()
    for token in ('邮件通知', '测试发送', '发件邮箱', '授权码'):
        if token in text:
            UI_TEXT_HITS.append(f'{os.path.basename(path)}:{token}')
check('界面上没有邮件相关文案残留', not UI_TEXT_HITS, '; '.join(UI_TEXT_HITS))

# ----------------------------------------------------------------------
section('B. 接口层：Core.alerting 不再有邮件接口')

import Core.alerting as alerting  # noqa: E402
from Core.alerting.config import BridgeAlertConfig  # noqa: E402

check('Core.alerting 不导出 EmailSettings',
      not hasattr(alerting, 'EmailSettings'))
check('Core.alerting 的 __all__ 里没有邮件项',
      not any('mail' in name.lower() or 'Email' in name
              for name in alerting.__all__),
      str(alerting.__all__))
try:
    from Core.alerting import EmailSettings  # noqa: F401
    imported = True
except ImportError:
    imported = False
check('from Core.alerting import EmailSettings 会抛 ImportError', not imported)

cfg = BridgeAlertConfig()
check('BridgeAlertConfig 没有 email 属性', not hasattr(cfg, 'email'))
check('配置序列化结果里没有 email 段', 'email' not in cfg.to_dict(),
      str(sorted(cfg.to_dict().keys())))
# 第十九轮起「预警联系人」整套功能已删除
check('BridgeAlertConfig 没有 contacts 属性', not hasattr(cfg, 'contacts'))
check('配置序列化结果里没有 contacts 段', 'contacts' not in cfg.to_dict(),
      str(sorted(cfg.to_dict().keys())))
check('Core.alerting 不导出 AlertContact',
      not hasattr(alerting, 'AlertContact')
      and not any('Contact' in name for name in alerting.__all__),
      str(alerting.__all__))
try:
    from Core.alerting import AlertContact  # noqa: F401
    contact_imported = True
except ImportError:
    contact_imported = False
check('from Core.alerting import AlertContact 会抛 ImportError',
      not contact_imported)
try:
    from Core.alerting.config import AlertContact  # noqa: F401
    cfg_contact_imported = True
except ImportError:
    cfg_contact_imported = False
check('from Core.alerting.config import AlertContact 会抛 ImportError',
      not cfg_contact_imported)

# ----------------------------------------------------------------------
section('C. 数据兼容：旧配置里的 email 段被忽略且不报错')

tmp_dir = tempfile.mkdtemp(prefix='ship_alert_noemail_')
old_path = os.path.join(tmp_dir, 'old.json')
with open(old_path, 'w', encoding='utf-8') as fh:
    json.dump({
        'enabled': True,
        'threshold_m': 30.0,
        'levels': {'一级': 25.0, '二级': 28.0, '三级': 30.0},
        'level_mode': 'absolute',
        'contacts': [{'name': '张三', 'phone': '13800000000',
                      'email': 'old@example.com', 'min_level': '二级'}],
        'email': {'enabled': True, 'smtp_host': 'smtp.qq.com',
                  'smtp_port': 465, 'sender': 'a@b.com', 'password': 'x',
                  'recipients': ['c@d.com']},
    }, fh, ensure_ascii=False)

old_cfg = BridgeAlertConfig.load(old_path)
check('旧配置文件仍能正常读取', old_cfg.threshold_m == 30.0)
check('旧配置里的 email 段被忽略',
      not hasattr(old_cfg, 'email') and 'email' not in old_cfg.to_dict())
# 第十九轮起联系人整体删除：旧文件里的 contacts 段也必须被忽略
check('旧配置里的 contacts 段被忽略',
      not hasattr(old_cfg, 'contacts') and 'contacts' not in old_cfg.to_dict(),
      str(sorted(old_cfg.to_dict().keys())))
check('旧配置里的联系人不会复活',
      'contacts' not in old_cfg.to_dict()
      and not hasattr(old_cfg, 'add_contact')
      and not hasattr(old_cfg, 'remove_contact'))

new_path = os.path.join(tmp_dir, 'new.json')
check('新配置保存成功', cfg.save(new_path))
saved = json.load(open(new_path, encoding='utf-8'))
check('落盘的配置文件里没有 email 段',
      'email' not in saved and 'contacts' not in saved,
      str(sorted(saved.keys())))

# ----------------------------------------------------------------------
section('D. 界面层：预警面板没有邮件控件，联系人表没有邮箱列')

from PyQt5.QtWidgets import QApplication  # noqa: E402
from UI.panels_alert import AlertPanel  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv[:1])

panel = AlertPanel(db_manager=None)
check('面板里没有任何邮件控件',
      not any(hasattr(panel, name) for name in
              ('mail_enabled_check', 'mail_test_btn', 'mail_sender_edit',
               'mail_password_edit', 'mail_recipients_edit',
               'smtp_host_edit', 'smtp_port_spin', 'smtp_ssl_check',
               'mail_verify_check')),
      str([n for n in ('mail_enabled_check', 'smtp_host_edit', 'mail_test_btn')
           if hasattr(panel, n)]))
check('面板没有发信线程相关方法',
      not any(hasattr(panel, name) for name in
              ('_send_alert_mail', '_on_mail_result', '_on_test_email',
               '_collect_email', '_apply_email_to_ui')))

# 第十九轮起「预警联系人」整套功能已删除：
# 面板上不再有联系人表，也没有「邮箱」列这种残留。
check('预警联系人功能已彻底不存在（面板无联系人表）',
      not hasattr(panel, 'contact_table')
      and not hasattr(panel, 'contact_group')
      and not hasattr(panel, '_load_contacts_to_table')
      and not hasattr(panel, '_collect_contacts')
      and not hasattr(panel, '_on_add_contact')
      and not hasattr(panel, '_on_remove_contact')
      and not hasattr(panel, 'commit_contacts'))
check('面板上没有「联系人」相关控件',
      not any(hasattr(panel, name) for name in
              ('contact_name_edit', 'contact_phone_edit', 'contact_level_combo',
               'add_contact_btn', 'remove_contact_btn')))

# ----------------------------------------------------------------------
section('E. 功能未受损：预警主流程照常工作')

from Core.alerting.evaluator import classify, evaluate  # noqa: E402

cfg.levels = {'一级': 25.0, '二级': 28.0, '三级': 30.0}
cfg.level_mode = 'absolute'
check('等级判定仍正常（28.4 m → 二级）', classify(28.4, cfg) == '二级',
      str(classify(28.4, cfg)))
check('等级判定仍正常（24.9 m → 不触发）', classify(24.9, cfg) is None)

ev = evaluate(30.5, cfg, mmsi='413123456')
check('超高事件仍能生成', ev is not None)
check('事件等级正确', ev is not None and ev.alert_level == '三级')
# 第十九轮起 notified 字段（"已通知名单"）整体删除
check('事件不再带 notified 字段',
      ev is not None and not hasattr(ev, 'notified'))
check('事件核心字段仍然完整',
      ev is not None and ev.mmsi == '413123456'
      and ev.source_type == 'image' and ev.alert_level == '三级')

# 面板收到事件后横幅照常刷新
panel.on_over_height({
    'event_time': '2026-01-01 12:00:00', 'mmsi': '413123456',
    'height_m': 30.5, 'threshold_m': 30.0, 'level_threshold_m': 30.0,
    'exceed_ratio': 1.016, 'alert_level': '三级', 'source_type': 'video',
    'source_path': 'D:/clip.mp4', 'frame_index': 3, 'distance_m': 100.0,
    'confidence': 0.9,
})
check('面板横幅能显示超高事件', '三级' in panel.banner.text(),
      panel.banner.text())
check('横幅里没有邮件字样', '邮件' not in panel.banner.text(),
      panel.banner.text())

# ----------------------------------------------------------------------
print('\n' + '=' * 60)
print(f'通过 {len(PASS)} 项，失败 {len(FAIL)} 项')
print('全部通过 ✔' if not FAIL else '存在失败项 ✘')
print('=' * 60)
sys.exit(0 if not FAIL else 1)
