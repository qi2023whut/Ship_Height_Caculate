# Core/alerting/notifier.py
"""
预警邮件通知

上一版"邮件通知"其实只有一行 ``notify_mode = 'email'``，
既没有 SMTP 参数、也没有发送代码 —— 界面上选了"邮件"什么都不会发生。
这一版把它真正做出来：

* SMTP 服务器 / 端口 / 是否 SSL 全部可配（QQ 邮箱 = smtp.qq.com:465 + SSL）
* 密码字段填的是**客户端授权码**，不是邮箱登录密码
* 收件人来自"邮件设置"里的收件人列表，**外加**联系人表中填了邮箱的联系人
* 发信失败只记录并提示，**绝不打断测量主流程**

**没有任何地址被写死在代码里** —— 发件人、收件人都来自配置。
"""
from __future__ import annotations

import smtplib
import socket
import ssl
from email.header import Header
from email.mime.text import MIMEText
from typing import Iterable, List, Optional, Sequence, Tuple

from .config import AlertContact, EmailSettings

#: 默认连接超时（秒）
DEFAULT_TIMEOUT = 15


class MailError(Exception):
    """发信失败（消息已本地化，可直接展示给用户）"""


def collect_recipients(settings: EmailSettings,
                      contacts: Optional[Sequence[AlertContact]] = None
                      ) -> List[str]:
    """
    汇总收件人

    = 邮件设置里的收件人 + 联系人表里填了邮箱的联系人（去重）

    :return: 收件人邮箱列表
    """
    out: List[str] = []
    for item in settings.recipients:
        text = str(item or '').strip()
        if text and text not in out:
            out.append(text)
    for contact in contacts or []:
        text = str(getattr(contact, 'email', '') or '').strip()
        if text and text not in out:
            out.append(text)
    return out


def build_alert_email(event, settings: EmailSettings) -> Tuple[str, str]:
    """
    由一条超高事件生成邮件标题与正文

    :param event: :class:`Core.alerting.evaluator.OverHeightEvent`
    :param settings: 邮件设置（用到标题前缀）
    :return: ``(标题, 正文)``
    """
    prefix = settings.subject_prefix or '【船舶超高预警】'
    who = getattr(event, 'mmsi', '') or '未知船'
    level = getattr(event, 'alert_level', '') or ''
    height = float(getattr(event, 'height_m', 0.0) or 0.0)
    level_threshold = float(getattr(event, 'level_threshold_m', 0.0) or 0.0)
    clearance = float(getattr(event, 'threshold_m', 0.0) or 0.0)
    distance = float(getattr(event, 'distance_m', 0.0) or 0.0)
    confidence = float(getattr(event, 'confidence', 0.0) or 0.0)
    event_time = getattr(event, 'event_time', '') or ''
    source_type = getattr(event, 'source_type', '') or ''
    source_path = getattr(event, 'source_path', '') or ''

    subject = (f'{prefix}{level}预警 · 船舶 {who} '
               f'水上高度 {height:.2f} m')

    body = (
        f'船舶水上高度超高预警\n'
        f'--------------------------------------------\n'
        f'预警等级：{level}\n'
        f'触发高度：{level_threshold:.2f} m（该等级的告警线）\n'
        f'实测高度：{height:.2f} m\n'
        f'桥梁净空：{clearance:.2f} m\n'
        f'MMSI：{who}\n'
        f'发生时刻：{event_time}\n'
        f'测距距离：{distance:.2f} m\n'
        f'检测置信度：{confidence * 100:.1f}%\n'
        f'数据来源：{source_type}　{source_path}\n'
        f'--------------------------------------------\n'
        f'本邮件由「智测千帆」船舶水上高度测量软件自动发出。\n'
    )
    return subject, body


def build_ssl_context(settings: EmailSettings) -> ssl.SSLContext:
    """
    按配置生成 TLS 上下文

    默认**校验**服务器证书（``CERT_REQUIRED`` + 校验主机名）；
    只有用户显式勾了「跳过证书校验」才关闭校验 —— 那只适用于
    用自签证书的内网邮件服务器。
    """
    ctx = ssl.create_default_context()
    if not settings.verify_ssl:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _connect(settings: EmailSettings,
             timeout: int = DEFAULT_TIMEOUT,
             ssl_context: Optional[ssl.SSLContext] = None):
    """
    建立 SMTP 连接并登录

    :param ssl_context: 自定义 TLS 上下文；None 时按 ``settings.verify_ssl`` 生成
    """
    host = (settings.smtp_host or '').strip()
    if not host:
        raise MailError('未配置 SMTP 服务器地址')
    if not settings.sender:
        raise MailError('未配置发件邮箱')
    if not settings.password:
        raise MailError('未配置邮箱授权码')

    if ssl_context is None:
        ssl_context = build_ssl_context(settings)

    try:
        if settings.use_ssl:
            server = smtplib.SMTP_SSL(host, int(settings.smtp_port),
                                      timeout=timeout, context=ssl_context)
        else:
            server = smtplib.SMTP(host, int(settings.smtp_port), timeout=timeout)
    except (socket.timeout, TimeoutError):
        raise MailError(f'连接 {host}:{settings.smtp_port} 超时')
    except smtplib.SMTPException as exc:
        raise MailError(f'连接 {host}:{settings.smtp_port} 失败：{exc}')
    except ssl.SSLCertVerificationError as exc:
        raise MailError(
            f'TLS 证书校验失败：{exc}\n'
            f'（内网自签证书服务器可在界面上勾选「跳过证书校验」）')
    except ssl.SSLError as exc:
        raise MailError(f'TLS 握手失败：{exc}')
    except OSError as exc:
        raise MailError(f'无法连接 {host}:{settings.smtp_port}：{exc}')

    try:
        # 服务器只支持 HELO 时不要硬发 EHLO
        server.ehlo_or_helo_if_needed()
        if not settings.use_ssl and server.has_extn('starttls'):
            # 587 端口：明文握手后升级成 TLS（服务器没声明 starttls 就别硬升）
            try:
                server.starttls(context=ssl_context)
                server.ehlo()
            except (smtplib.SMTPException, ssl.SSLError, OSError) as exc:
                raise MailError(f'STARTTLS 升级失败：{exc}')
        server.login(settings.sender, settings.password)
    except smtplib.SMTPAuthenticationError as exc:
        raise MailError(f'登录失败：{exc}（请确认填的是**授权码**而不是登录密码）')
    except smtplib.SMTPException as exc:
        raise MailError(f'SMTP 握手失败：{exc}')
    except socket.timeout:
        raise MailError('SMTP 握手超时')
    return server


def send_email(settings: EmailSettings,
               subject: str,
               body: str,
               recipients: Optional[Iterable[str]] = None,
               timeout: int = DEFAULT_TIMEOUT,
               ssl_context: Optional[ssl.SSLContext] = None) -> Tuple[bool, str]:
    """
    发一封邮件

    :param settings: 邮件设置
    :param subject: 标题
    :param body: 正文（纯文本）
    :param recipients: 收件人；None 表示用 ``settings.recipients``
    :param ssl_context: 自定义 TLS 上下文（默认校验系统证书）
    :return: ``(是否成功, 说明)`` —— 失败不抛异常，主流程不受影响
    """
    targets = [str(r or '').strip() for r in (recipients
                                              if recipients is not None
                                              else settings.recipients)]
    targets = [r for r in targets if r]
    if not targets:
        return False, '没有收件人'
    if not settings.sender:
        return False, '未配置发件邮箱'

    message = MIMEText(body or '', 'plain', 'utf-8')
    message['Subject'] = Header(subject or '', 'utf-8')
    message['From'] = settings.sender
    message['To'] = ', '.join(targets)

    server = None
    try:
        server = _connect(settings, timeout, ssl_context)
        server.sendmail(settings.sender, targets, message.as_string())
        return True, f'已发送至 {", ".join(targets)}'
    except MailError as exc:
        return False, str(exc)
    except smtplib.SMTPRecipientsRefused as exc:
        return False, f'收件人被拒绝：{exc}'
    except smtplib.SMTPException as exc:
        return False, f'发送失败：{exc}'
    except Exception as exc:
        return False, f'发送失败：{exc}'
    finally:
        if server is not None:
            try:
                server.quit()
            except Exception:
                pass


def send_test_email(settings: EmailSettings,
                    to: str,
                    timeout: int = DEFAULT_TIMEOUT,
                    ssl_context: Optional[ssl.SSLContext] = None) -> Tuple[bool, str]:
    """
    发一封测试邮件（界面上的「测试发送」按钮）

    :param to: 测试收件人
    """
    subject = '【智测千帆】邮件通知测试'
    body = ('这是一封来自「智测千帆 —— 基于视觉感知的船舶水上高度测量软件」'
            '的测试邮件。\n\n'
            '收到这封邮件，说明 SMTP 配置（服务器 / 端口 / 发件邮箱 / 授权码）'
            '已经可用，船舶超高预警可以正常送达。\n')
    return send_email(settings, subject, body, recipients=[to],
                      timeout=timeout, ssl_context=ssl_context)
