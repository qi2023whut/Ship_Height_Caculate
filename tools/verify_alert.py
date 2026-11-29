"""
超限预警 + MMSI 统一标识 的自检脚本

覆盖：
    1. 等级判定（绝对高度分级、边界、旧倍数配置的迁移）
    2. 联系人匹配（关注等级）
    3. 配置持久化（写 → 读 → 一致）
    4. 事件落库与检索（含 MMSI 前缀检索、复位、汇总）
    5. 检测器集成（阈值下发、超高回调）
    6. MMSI 统一标识（航迹 UID 跨会话稳定）
    7. MMSI 写入测量记录
    8. AIS 距离 → 综合测量的联动（主测量按钮的回归用例）
    9. 邮件通知（对着本地模拟 SMTP 服务器跑完整协议）

用法：python tools/verify_alert.py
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


def approx(a, b, tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


# ----------------------------------------------------------------------
section('1. 等级判定（绝对高度）')
from Core.alerting.config import (AlertContact, BridgeAlertConfig,  # noqa: E402
                                   EmailSettings, default_level_thresholds,
                                   level_rank)
from Core.alerting.evaluator import classify, evaluate, summarize_events  # noqa: E402

cfg = BridgeAlertConfig(threshold_m=30.0)
check('默认等级按净空生成（25/28/30）',
      cfg.levels == {'一级': 25.0, '二级': 28.0, '三级': 30.0}, str(cfg.levels))
check('低于一级不触发', classify(24.9, cfg) is None)
check('刚到一级 → 一级', classify(25.0, cfg) == '一级', classify(25.0, cfg))
check('一级区间 → 一级', classify(27.9, cfg) == '一级', classify(27.9, cfg))
check('刚到二级 → 二级', classify(28.0, cfg) == '二级', classify(28.0, cfg))
check('刚到三级 → 三级', classify(30.0, cfg) == '三级', classify(30.0, cfg))
check('超过三级仍取三级', classify(45.0, cfg) == '三级', classify(45.0, cfg))
check('等级严重度排序正确',
      level_rank('一级') < level_rank('二级') < level_rank('三级'))
check('未知等级返回 -1', level_rank('不存在') == -1)

# 阈值可自定义（这正是交付要求的"25/28/30 可以自己配"）
custom = BridgeAlertConfig(threshold_m=30.0)
custom.levels = {'一级': 24.0, '二级': 27.0, '三级': 29.5}
check('自定义等级阈值生效', classify(24.0, custom) == '一级')
check('自定义等级：27.5 → 二级', classify(27.5, custom) == '二级')
check('自定义等级：29.6 → 三级', classify(29.6, custom) == '三级')

# 净空改了，各级按同样的相对档位重算
cfg2 = BridgeAlertConfig(threshold_m=30.0)
cfg2.apply_clearance(20.0)
check('净空 30→20 后等级同比缩放',
      cfg2.levels == {'一级': 16.7, '二级': 18.7, '三级': 20.0},
      str(cfg2.levels))
check('净空改了之后判定也跟着变', classify(19.0, cfg2) == '二级',
      classify(19.0, cfg2))

check('默认档位生成器：净空 30 → 25/28/30',
      default_level_thresholds(30.0) == {'一级': 25.0, '二级': 28.0, '三级': 30.0},
      str(default_level_thresholds(30.0)))

# 净空 <= 0 时不判定
cfg0 = BridgeAlertConfig(threshold_m=0.0)
cfg0.levels = {}
check('阈值为 0 时不判定', classify(100.0, cfg0) is None)

# ----------------------------------------------------------------------
section('2. 联系人匹配')
c_general = AlertContact('张三', '13800000000', 'zhang@example.com', '一级')
c_serious = AlertContact('李四', '13900000000', 'li@example.com', '三级')
cfg.contacts = [c_general, c_serious]
check('一级通知「一级」联系人', c_general.should_notify('一级'))
check('一级不通知「三级」联系人', not c_serious.should_notify('一级'))
check('三级通知「三级」联系人', c_serious.should_notify('三级'))
check('三级事件也通知「三级」联系人', c_serious.should_notify('三级'))
check('联系方式能取到', c_general.contacts() == ['13800000000', 'zhang@example.com'])

ev = evaluate(30.5, cfg, mmsi='413123456')
check('超阈生成事件', ev is not None)
check('事件等级正确', ev.alert_level == '三级', ev.alert_level if ev else '')
check('事件记录了触发高度', approx(ev.level_threshold_m, 30.0),
      str(ev.level_threshold_m))
check('事件相对净空的比例正确', approx(ev.exceed_ratio, 30.5 / 30.0, 1e-3),
      ev.exceed_ratio if ev else '')
check('事件带 MMSI', ev.mmsi == '413123456')
check('达到关注等级的联系人都会被通知（门槛低的也要知道更严重的）',
      set(ev.notified) == {'张三', '李四'}, ev.notified)

# 门槛高于事件等级的联系人**不应**被通知
c_urgent = AlertContact('王五', '13700000000', 'wang@example.com', '四级')
cfg.contacts = [c_general, c_serious, c_urgent]
ev_u = evaluate(30.5, cfg, mmsi='413123456')
check('关注等级高于事件等级的联系人不被通知',
      '王五' not in ev_u.notified and set(ev_u.notified) == {'张三', '李四'},
      ev_u.notified)
cfg.contacts = [c_general, c_serious]
check('事件描述含船号与高度', '413123456' in ev.message() and '30.50' in ev.message())

row = ev.to_row()
check('事件字典含全部 18 个列', len(row) == 18, f'{len(row)} 列')
check('事件字典含来源字段', 'source_type' in row and 'source_path' in row)

check('禁用时不生成事件', evaluate(100.0, BridgeAlertConfig(enabled=False,
                                                           threshold_m=30.0)) is None)

summary = summarize_events([ev, ev])
check('事件汇总总数正确', summary['total'] == 2)
check('事件汇总最高等级正确', summary['max_level'] == '三级')

# ----------------------------------------------------------------------
section('3. 配置持久化')
tmp_dir = tempfile.mkdtemp(prefix='ship_alert_cfg_')
cfg_path = os.path.join(tmp_dir, 'cfg.json')
cfg.contacts = [c_general, c_serious]
cfg.threshold_m = 42.5
cfg.enabled = True
check('配置保存成功', cfg.save(cfg_path))
loaded = BridgeAlertConfig.load(cfg_path)
check('阈值读回一致', approx(loaded.threshold_m, 42.5))
check('启用状态读回一致', loaded.enabled is True)
check('联系人读回一致', len(loaded.contacts) == 2
      and loaded.contacts[0].name == '张三'
      and loaded.contacts[1].min_level == '三级')
check('等级阈值读回一致', loaded.levels == cfg.levels, str(loaded.levels))
check('损坏的配置文件不会崩',
      BridgeAlertConfig.load(os.path.join(tmp_dir, 'nonexistent.json')) is not None)
bad = os.path.join(tmp_dir, 'bad.json')
with open(bad, 'w', encoding='utf-8') as fh:
    fh.write('{ this is not json')
check('损坏的 JSON 退回默认配置', BridgeAlertConfig.load(bad).threshold_m == 30.0)

# 旧版配置（"超阈倍数"）读取时要自动换算成绝对高度
legacy = os.path.join(tmp_dir, 'legacy.json')
with open(legacy, 'w', encoding='utf-8') as fh:
    json.dump({'enabled': True, 'threshold_m': 30.0,
               'levels': {'一般': 1.0, '注意': 1.2, '严重': 1.5},
               'contacts': []}, fh, ensure_ascii=False)
legacy_cfg = BridgeAlertConfig.load(legacy)
check('旧版倍数配置被换算成绝对高度',
      legacy_cfg.levels == {'一般': 30.0, '注意': 36.0, '严重': 45.0},
      str(legacy_cfg.levels))

# 邮件参数也要能存取
cfg.email = EmailSettings(enabled=True, smtp_host='smtp.qq.com',
                           smtp_port=465, use_ssl=True,
                           sender='sender@example.com', password='secret',
                           recipients=['a@example.com', 'b@example.com'])
check('配置（含邮件）保存成功', cfg.save(cfg_path))
loaded2 = BridgeAlertConfig.load(cfg_path)
check('邮件参数读回一致',
      loaded2.email.enabled and loaded2.email.sender == 'sender@example.com'
      and loaded2.email.recipients == ['a@example.com', 'b@example.com'],
      str(loaded2.email.to_dict()))
check('邮件参数齐备时 is_ready 为真', loaded2.email.is_ready())
check('邮件参数缺失时能列出缺什么',
      EmailSettings().missing() == ['发件邮箱', '邮箱授权码', '收件人'],
      str(EmailSettings().missing()))

# ----------------------------------------------------------------------
section('4. 事件落库与检索')
from Core.database import DatabaseManager  # noqa: E402

db_path = os.path.join(tmp_dir, 'alert.db')
db = DatabaseManager(db_path=db_path)

eid = db.insert_over_height_event(row)
check('事件写入成功并返回 id', eid > 0, f'id={eid}')

row2 = dict(row)
row2['event_time'] = '2026-01-02 10:00:00'
row2['mmsi'] = '987654321'
row2['height_m'] = 33.0
row2['alert_level'] = '一级'
db.insert_over_height_event(row2)

rows = db.query_over_height_events()
check('事件能读回', len(rows) == 2, f'{len(rows)} 行')
check('按时间倒序', rows[0]['event_time'] > rows[1]['event_time'])
check('触发高度一并入库',
      any(abs(float(r.get('level_threshold_m') or 0) - 30.0) < 1e-6
          for r in rows),
      str([r.get('level_threshold_m') for r in rows]))

found = db.query_over_height_events(mmsi='413123')
check('MMSI 前缀检索命中', len(found) == 1 and found[0]['mmsi'] == '413123456')
check('MMSI 精确值也能命中', len(db.query_over_height_events(mmsi='413123456')) == 1)
check('MMSI 不匹配返回空', len(db.query_over_height_events(mmsi='000')) == 0)
check('按等级检索', len(db.query_over_height_events(alert_level='三级')) == 1)

summ = db.over_height_summary()
check('汇总总数正确', summ['total'] == 2)
check('汇总待处理数正确', summ['pending'] == 2)
check('汇总最高等级正确', summ['max_level'] == '三级', summ['max_level'])
check('汇总各级别数量正确', summ['by_level'].get('一级') == 1
      and summ['by_level'].get('三级') == 1)

n = db.acknowledge_over_height_events(event_id=eid)
check('复位单条事件', n == 1)
check('复位后待处理数减少', db.over_height_summary()['pending'] == 1)
n_all = db.acknowledge_over_height_events()
check('批量复位剩余事件', n_all == 1)
check('全部复位后待处理为 0', db.over_height_summary()['pending'] == 0)

deleted = db.clear_over_height_events(acknowledged_only=True)
check('清空已复位事件', deleted == 2, f'{deleted}')
check('清空后无残留', len(db.query_over_height_events()) == 0)

# ----------------------------------------------------------------------
section('5. 检测器集成')
from Core.measurement.types import ShipDetectionResult  # noqa: E402

try:
    from Core.measurement.detector import ShipDetector
    # 用一个不加载模型的假对象来测阈值逻辑（不碰 YOLO，秒级完成）
    class _FakeDetector:
        pass

    det = ShipDetector.__new__(ShipDetector)      # 绕过 __init__（不加载模型）
    det.alert_enabled = True
    det.bridge_threshold_m = 30.0
    det.bridge_levels = {}
    det.target_mmsi = '413123456'
    det.track_store = None
    det._frame_index = 7
    det.source_context = {'source_type': 'video', 'source_path': 'D:/clip.mp4'}
    received = []
    det.alert_callback = received.append

    # 22 m 低于一级触发高度（净空 30 → 一级 25 m），不该报警
    ship_ok = ShipDetectionResult(bbox=(0, 0, 10, 10), confidence=0.9,
                                   height=22.0, y_water=10, y_top=0,
                                   used_distance=100.0)
    ship_bad = ShipDetectionResult(bbox=(0, 0, 10, 10), confidence=0.9,
                                    height=45.0, y_water=10, y_top=0,
                                    used_distance=100.0)

    events = det._check_over_height([ship_ok], {})
    check('未超高的船不触发', len(events) == 0)

    events = det._check_over_height([ship_bad], {})
    check('超高的船触发回调', len(events) == 1 and len(received) == 1,
          f'{len(events)}')
    if events:
        e = events[0]
        check('事件带 MMSI', e['mmsi'] == '413123456', e['mmsi'])
        check('事件带来源类型', e['source_type'] == 'video', e['source_type'])
        check('事件带来源路径', e['source_path'] == 'D:/clip.mp4')
        check('事件带帧号', e['frame_index'] == 7, str(e['frame_index']))
        check('事件等级为三级', e['alert_level'] == '三级', e['alert_level'])

    # 自定义等级阈值要能下发到检测器
    det.set_bridge_threshold(30.0, True, {'一级': 40.0})
    events = det._check_over_height([ship_bad], {})
    check('下发自定义等级后 45 m 变成一级',
          len(events) == 1 and events[0]['alert_level'] == '一级',
          events[0]['alert_level'] if events else '无事件')
    det.set_bridge_threshold(30.0, True, {'一级': 25.0, '二级': 28.0,
                                           '三级': 30.0})

    det.bridge_threshold_m = 0.0
    check('阈值 0 时不触发', len(det._check_over_height([ship_bad], {})) == 0)

    det.bridge_threshold_m = 30.0
    det.alert_enabled = False
    check('关闭预警后不触发', len(det._check_over_height([ship_bad], {})) == 0)
except Exception as exc:
    import traceback
    traceback.print_exc()
    check('检测器集成', False, repr(exc))

# ----------------------------------------------------------------------
section('6. MMSI 统一标识')
from Core.database import TrackStore  # noqa: E402

store = TrackStore(db=db)
check('未设 MMSI 时 UID 用会话号',
      store.track_uid(1).startswith(store.session_id), store.track_uid(1))
uid_before = store.track_uid(1)

store.set_target_mmsi('413123456')
uid_after = store.track_uid(1)
check('设了 MMSI 后 UID 变成 mmsi:<MMSI>', uid_after == 'mmsi:413123456', uid_after)

# 换会话（模拟换一段视频）→ UID 不变
store.begin_session()
check('换会话后 UID 仍不变（ID 不再乱跳）',
      store.track_uid(1) == uid_after, store.track_uid(1))
check('换会话后 UID 与旧的确实不同', uid_before != uid_after)

store.set_target_mmsi('')
check('清除 MMSI 后退回会话内编号', store.track_uid(1).startswith(store.session_id))
store.set_target_mmsi('0')
check('MMSI=0 视为未设置', store.track_uid(1).startswith(store.session_id))

# ----------------------------------------------------------------------
section('7. MMSI 写入测量记录')
db.insert_measurement(raw_height=20.0, corrected_height=21.0,
                       confidence=0.9, laser_distance=100.0,
                       focal_length_mm=12.0, fov_deg=45.0,
                       pan_deg=0.0, tilt_deg=10.0,
                       mmsi='413123456',
                       custom_timestamp='2026-01-01 12:00:00')
rows = db.search_measurements(mmsi='413123')
check('测量记录按 MMSI 检索命中', len(rows) == 1, f'{len(rows)} 行')
check('测量记录按 MMSI 检索不误配', len(db.search_measurements(mmsi='999')) == 0)
check('MMSI 留空查全部', len(db.search_measurements()) >= 1)

import shutil  # noqa: E402
shutil.rmtree(tmp_dir, ignore_errors=True)

# ----------------------------------------------------------------------
section('8. AIS 距离 → 综合测量 的联动')
#
# 回归项：以前「执行综合测量与高度计算」只在 `_ais_tracking_active`
# 为真时才用 AIS 距离，而填 MMSI 触发的自动同步**并不**置这个标志，
# 于是界面上明明显示着"✅ 距离: 1001.7 m"，点测量按钮却被判成
# "缺乏有效距离"直接拒绝 —— 主测量按钮在这一条路径上是坏的。
from UI.mixins.ais_ops import AisOpsMixin  # noqa: E402


class _StubLabel:
    def __init__(self):
        self.text_value = ''

    def setText(self, text):
        self.text_value = text

    def text(self):
        return self.text_value


class _StubWindow(AisOpsMixin):
    """只提供 _on_main_measure_clicked 用到的那些属性"""

    def __init__(self):
        self.current_image_path = 'dummy.jpg'
        self.distance_m = 0.0
        self._ais_tracking_active = False
        self._extracted_params = {}
        self.status_label = _StubLabel()
        self.ais_result_label = _StubLabel()
        self.laser_distance_label = _StubLabel()
        self.calls = []

    def _detect_with_distance(self, file_path, distance_m, distance_source=None):
        self.calls.append((file_path, distance_m, distance_source))

    def _format_distance(self, d):
        return f'{float(d):.1f} m'


stub = _StubWindow()

# 8.1 距离已自动同步但追踪锁没置位 → 仍应采用该距离
stub.distance_m = 1001.7
stub._ais_tracking_active = False
stub._on_main_measure_clicked()
check('自动同步出距离后可直接测量（不再被误判为缺距离）',
      len(stub.calls) == 1 and abs(stub.calls[0][1] - 1001.7) < 1e-6,
      f'calls={stub.calls} status={stub.status_label.text()}')

# 8.2 完全没有距离 → 明确拒绝，且不触发检测
stub.calls.clear()
stub.distance_m = 0.0
stub._extracted_params = {}
stub._on_main_measure_clicked()
check('确实没有距离时明确拒绝测量',
      not stub.calls and '距离' in stub.status_label.text(),
      f'calls={stub.calls} status={stub.status_label.text()}')

# 8.3 回退到图中激光距离
stub.calls.clear()
stub.distance_m = 0.0
stub._extracted_params = {'laser_distance': 850.0}
stub._on_main_measure_clicked()
check('没有 AIS 距离时回退到图中激光距离',
      len(stub.calls) == 1 and abs(stub.calls[0][1] - 850.0) < 1e-6,
      f'calls={stub.calls}')

# 8.4 AIS 距离优先于图中激光距离
stub.calls.clear()
stub.distance_m = 1001.7
stub._extracted_params = {'laser_distance': 850.0}
stub._on_main_measure_clicked()
check('AIS 距离优先于图中激光距离',
      len(stub.calls) == 1 and abs(stub.calls[0][1] - 1001.7) < 1e-6,
      f'calls={stub.calls}')

# ----------------------------------------------------------------------
section('9. 邮件通知（真实 SMTP 协议，本地模拟服务器）')
#
# 这一节**不依赖任何真实邮箱、不涉及任何凭据**：
# 起一个本地 SMTP 服务器，把 :mod:`Core.alerting.notifier` 的发信链路
# 完整跑一遍（EHLO / STARTTLS / AUTH / MAIL / RCPT / DATA / QUIT）。
import sys as _sys  # noqa: E402
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mock_smtp import MockSMTPServer  # noqa: E402
from Core.alerting.notifier import (build_alert_email, collect_recipients,  # noqa: E402
                                    send_email, send_test_email)

# 9.1 收件人汇总：设置里的 + 联系人表里填了邮箱的，去重
mail_cfg = EmailSettings(enabled=True, smtp_host='smtp.qq.com', smtp_port=465,
                          use_ssl=True, sender='sender@example.com',
                          password='auth-code',
                          recipients=['ops@example.com'])
mail_contacts = [
    AlertContact('张三', '13800000000', 'zhang@example.com', '一级'),
    AlertContact('李四', '13900000000', 'ops@example.com', '二级'),   # 与设置重复
    AlertContact('王五', '13700000000', '', '三级'),                  # 没填邮箱
]
targets = collect_recipients(mail_cfg, mail_contacts)
check('收件人合并并去重',
      targets == ['ops@example.com', 'zhang@example.com'], str(targets))

# 9.2 邮件正文包含关键信息
subject, body = build_alert_email(ev, mail_cfg)
check('邮件标题含等级与高度',
      '三级' in subject and '30.50' in subject, subject)
check('邮件正文含船号/实测高度/触发高度/净空',
      '413123456' in body and '30.50' in body and '30.00' in body, body[:120])

# 9.3 明文 SMTP 通道（服务器不宣告 STARTTLS）
def _decode_mail(raw: str) -> str:
    """把 mock 收到的原始 DATA 载荷还原成可读正文

    中文邮件按 RFC 2045 用 base64 传输（Content-Transfer-Encoding），
    直接在原始字节里找中文是找不到的，必须先解码。
    """
    import base64 as _b64
    text = (raw or '').replace('\r\n', '\n')
    head, _sep, payload = text.partition('\n\n')
    enc = ''
    for line in head.split('\n'):
        if line.lower().startswith('content-transfer-encoding:'):
            enc = line.split(':', 1)[1].strip().lower()
    if enc == 'base64':
        try:
            return _b64.b64decode(payload.strip()).decode('utf-8', 'replace')
        except Exception:
            return payload
    return payload


with MockSMTPServer(use_ssl=False, require_auth=False) as server:
    cfg_local = EmailSettings(enabled=True, smtp_host='127.0.0.1',
                              smtp_port=server.port, use_ssl=False,
                              sender='sender@example.com', password='x',
                              recipients=['to@example.com'])
    ok, msg = send_email(cfg_local, subject, body)
    check('明文 SMTP 发信成功', ok, msg)
    check('服务器确实收到 1 封', server.count == 1, str(server.count))
    if server.count:
        rcpts, raw = server.last_message()
        check('收件人正确', any('to@example.com' in r for r in rcpts), str(rcpts))
        text = _decode_mail(raw)
        check('正文里有实测高度', '30.50' in text, text[:120])
        check('正文里有船号与等级',
              '413123456' in text and '三级' in text, text[:160])

# 9.3b 明文握手后升级 TLS（模拟 587 端口的 STARTTLS）
import ssl as _ssl  # noqa: E402
_ctx = _ssl.create_default_context()
_ctx.check_hostname = False
_ctx.verify_mode = _ssl.CERT_NONE      # 模拟服务器用的是自签证书
with MockSMTPServer(use_ssl=False, require_auth=False, starttls=True) as server:
    cfg_tls = EmailSettings(enabled=True, smtp_host='127.0.0.1',
                            smtp_port=server.port, use_ssl=False,
                            sender='sender@example.com', password='x',
                            recipients=['to@example.com'])
    ok, msg = send_email(cfg_tls, subject, body, ssl_context=_ctx)
    check('STARTTLS 升级后发信成功', ok, msg)
    check('STARTTLS 通道服务器收到 1 封', server.count == 1, str(server.count))

# 9.4 隐式 SSL + 授权码登录
# 模拟服务器用的是自签证书，所以这里显式关掉证书校验
with MockSMTPServer(use_ssl=True, require_auth=True,
                    user='sender@example.com', password='auth-code') as server:
    cfg_ssl = EmailSettings(enabled=True, smtp_host='127.0.0.1',
                            smtp_port=server.port, use_ssl=True,
                            verify_ssl=False,
                            sender='sender@example.com', password='auth-code',
                            recipients=['to@example.com'])
    ok, msg = send_email(cfg_ssl, subject, body)
    check('SSL + 授权码登录发信成功', ok, msg)
    check('服务器收到 1 封（SSL）', server.count == 1, str(server.count))

# 9.4b 默认应当校验证书（自签证书应当被拒绝）
with MockSMTPServer(use_ssl=True, require_auth=True,
                    user='sender@example.com', password='auth-code') as server:
    cfg_strict = EmailSettings(enabled=True, smtp_host='127.0.0.1',
                               smtp_port=server.port, use_ssl=True,
                               sender='sender@example.com',
                               password='auth-code',
                               recipients=['to@example.com'])
    ok, msg = send_email(cfg_strict, subject, body)
    check('默认校验证书，自签证书被拒绝并给出提示',
          not ok and ('证书' in msg or 'certificate' in msg.lower()), msg)

# 9.5 授权码错误 → 明确报错，不抛异常
with MockSMTPServer(use_ssl=True, require_auth=True,
                    user='sender@example.com', password='right-code') as server:
    cfg_bad = EmailSettings(enabled=True, smtp_host='127.0.0.1',
                            smtp_port=server.port, use_ssl=True,
                            # 跳过证书校验：本用例要验证的是**授权码错误**的分支，
                            # 若保持默认校验，自签证书会先一步被拒，测不到 AUTH。
                            verify_ssl=False,
                            sender='sender@example.com', password='wrong-code',
                            recipients=['to@example.com'])
    ok, msg = send_email(cfg_bad, subject, body)
    check('授权码错误时返回失败而不是崩溃', not ok and '登录失败' in msg, msg)

# 9.6 服务器不可达 → 返回失败，不抛异常
cfg_dead = EmailSettings(enabled=True, smtp_host='127.0.0.1', smtp_port=1,
                          use_ssl=False, sender='sender@example.com',
                          password='x', recipients=['to@example.com'])
ok, msg = send_email(cfg_dead, subject, body)
check('服务器不可达时返回失败而不是崩溃', not ok, msg)

# 9.7 没有收件人 / 没配发件人 → 明确提示
ok, msg = send_email(EmailSettings(sender='a@b.c', password='x'),
                      's', 'b')
check('没有收件人时提示清楚', not ok and '收件人' in msg, msg)
ok, msg = send_email(EmailSettings(recipients=['x@y.z']), 's', 'b')
check('没有发件人时提示清楚', not ok and '发件' in msg, msg)

# 9.8 测试发送
with MockSMTPServer(use_ssl=False) as server:
    cfg_local = EmailSettings(enabled=True, smtp_host='127.0.0.1',
                              smtp_port=server.port, use_ssl=False,
                              sender='sender@example.com', password='x')
    ok, msg = send_test_email(cfg_local, 'to@example.com')
    check('测试发送成功', ok and server.count == 1, f'{msg} / {server.count}')

# 9.9 源码里不许出现任何写死的邮箱地址
_src = ''
for _root, _dirs, _files in os.walk(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'Core')):
    for _f in _files:
        if _f.endswith('.py'):
            with open(os.path.join(_root, _f), encoding='utf-8') as _fh:
                _src += _fh.read()
check('Core 里没有硬编码 qq.com 邮箱', '@qq.com' not in _src)

# ----------------------------------------------------------------------
print('\n' + '=' * 60)
print(f'通过 {PASS} 项，失败 {FAIL} 项')
print('全部通过 ✔' if FAIL == 0 else '存在失败项 ✘')
print('=' * 60)
sys.exit(0 if FAIL == 0 else 1)
