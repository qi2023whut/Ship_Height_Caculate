# tools/mock_smtp.py
"""
一个最小可用的本地 SMTP 服务器（只给自检用）

用途：在**不依赖真实邮箱、不泄露任何凭据**的前提下，
把 :mod:`Core.alerting.notifier` 的发信链路完整跑一遍 ——
EHLO / MAIL FROM / RCPT TO / DATA / QUIT 全都走真实协议。

支持明文（端口 A）与隐式 SSL（端口 B）两种启动方式。
"""
from __future__ import annotations

import base64
import os
import socket
import ssl
import sys
import tempfile
import threading
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _selfsigned_cert import make_selfsigned_pem  # noqa: E402


#: 服务端 TLS 上下文（懒加载，全进程只生成一次证书）
_SERVER_CTX: Optional[ssl.SSLContext] = None
_SERVER_CTX_LOCK = threading.Lock()


def _server_tls_context() -> ssl.SSLContext:
    """
    取得带自签证书的服务端 TLS 上下文

    证书由 :mod:`tools._selfsigned_cert` 现场生成（纯 Python，无外部依赖），
    落盘到临时目录只是为了满足 ``load_cert_chain`` 只收文件的限制。
    """
    global _SERVER_CTX
    with _SERVER_CTX_LOCK:
        if _SERVER_CTX is None:
            cert_pem, key_pem = make_selfsigned_pem()
            tmp_dir = tempfile.mkdtemp(prefix='mock_smtp_cert_')
            cert_path = os.path.join(tmp_dir, 'server.pem')
            key_path = os.path.join(tmp_dir, 'server.key')
            with open(cert_path, 'w', encoding='utf-8') as fh:
                fh.write(cert_pem)
            with open(key_path, 'w', encoding='utf-8') as fh:
                fh.write(key_pem)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert_path, key_path)
            _SERVER_CTX = ctx
        return _SERVER_CTX


class _LineSocket:
    """
    基于原始 socket 的行协议读写器

    刻意**不用** ``socket.makefile()``：STARTTLS 之后要把同一个 socket
    升级成 TLS，``makefile`` 的缓冲会在换层时丢数据（或者直接让旧文件对象
    绑在已被 detach 的 fd 上）。自己管缓冲最省事，也最可控。
    """

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._buf = b''

    def readline_raw(self) -> str:
        """
        读一行，**保留**行尾 CRLF

        DATA 段落的正文必须原样拼接（换行也是正文的一部分），
        所以这里不能像 :meth:`readline` 那样把行尾吃掉。
        """
        while b'\n' not in self._buf:
            try:
                chunk = self._sock.recv(4096)
            except (OSError, ssl.SSLError):
                chunk = b''
            if not chunk:
                data, self._buf = self._buf, b''
                return data.decode('utf-8', 'replace')
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b'\n')
        return (line + b'\n').decode('utf-8', 'replace')

    def readline(self) -> str:
        """读一行（去掉行尾 CRLF）；对端关闭时返回空串"""
        return self.readline_raw().rstrip('\r\n')

    def send(self, text: str) -> None:
        self._sock.sendall((text + '\r\n').encode('utf-8'))

    @property
    def has_buffered(self) -> bool:
        """换 TLS 层之前必须确认没有残留数据"""
        return bool(self._buf)


def _parse_plain(payload: str) -> tuple:
    """解析 AUTH PLAIN 的 base64 载荷 → (用户名, 密码)"""
    try:
        raw = base64.b64decode(payload + '=' * (-len(payload) % 4))
        parts = raw.decode('utf-8', 'replace').split('\0')
        if len(parts) >= 3:
            return parts[1], parts[2]
        if len(parts) == 2:
            return parts[0], parts[1]
    except Exception:
        pass
    return '', ''


class MockSMTPServer:
    """本地 SMTP 服务器（一次连接一条会话）"""

    def __init__(self, host: str = '127.0.0.1', port: int = 0,
                 use_ssl: bool = False, require_auth: bool = False,
                 user: str = '', password: str = '',
                 starttls: bool = False):
        self.host = host
        self.use_ssl = use_ssl
        self.require_auth = require_auth
        self.user = user
        self.password = password
        #: 明文连接后是否宣告 STARTTLS（模拟 587 端口）
        self.starttls = bool(starttls) and not use_ssl

        #: 收到的邮件（每个元素是 (收件人列表, 正文)）
        self.messages: List[tuple] = []
        self._lock = threading.Lock()
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]

    # ------------------------------------------------------------------
    def start(self) -> 'MockSMTPServer':
        """后台线程开始收信"""
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """停止服务器"""
        self._stop.set()
        try:
            if self._server is not None:
                self._server.close()
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass

    def __enter__(self) -> 'MockSMTPServer':
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------------
    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _addr = self._sock.accept()
            except OSError:
                break
            if self._stop.is_set():
                break
            try:
                self._handle(conn)
            except Exception as exc:
                # 不要静默吞掉：服务端异常在客户端看只是"连接被重置"，
                # 排查起来非常痛苦，这里直接打出来。
                print(f"[mock_smtp] 会话异常: {type(exc).__name__}: {exc}")
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    def _handle(self, conn: socket.socket) -> None:
        state = {'chan': _LineSocket(conn)}
        if self.use_ssl:
            state['chan'] = self._wrap_tls(state['chan'])

        chan = state['chan']

        def send(line: str) -> None:
            chan.send(line)

        def readline() -> str:
            return chan.readline()

        send('220 mock.smtp.local ESMTP ready')
        recipients: List[str] = []
        authenticated = not self.require_auth

        while True:
            line = readline().strip()
            if not line:
                break
            upper = line.upper()

            if upper.startswith('EHLO') or upper.startswith('HELO'):
                send('250-mock.smtp.local')
                if self.starttls:
                    send('250-STARTTLS')
                send('250-AUTH PLAIN LOGIN')
                send('250 8BITMIME')
            elif upper.startswith('STARTTLS'):
                send('220 Ready to start TLS')
                try:
                    chan = self._wrap_tls(chan)
                except Exception:
                    break
                state['chan'] = chan
            elif upper.startswith('AUTH'):
                parts = line.split(None, 2)
                mech = parts[1].upper() if len(parts) > 1 else ''
                payload = parts[2].strip() if len(parts) > 2 else ''

                if mech == 'PLAIN':
                    if not payload:
                        send('334 ')
                        payload = readline().strip()
                    user, pwd = _parse_plain(payload)
                elif mech == 'LOGIN':
                    if not payload:
                        send('334 VXNlcm5hbWU6')
                        user = readline().strip()
                        send('334 UGFzc3dvcmQ6')
                        pwd = readline().strip()
                    else:
                        user = payload
                        send('334 UGFzc3dvcmQ6')
                        pwd = readline().strip()
                else:
                    send('504 unsupported mechanism')
                    continue

                # 不要求认证时，任意账号密码都放行（模拟开放中继）
                if (not self.require_auth) or (user == self.user
                                               and pwd == self.password):
                    authenticated = True
                    send('235 Authentication successful')
                else:
                    send('535 Authentication failed')
            elif upper.startswith('MAIL FROM'):
                if not authenticated:
                    send('530 Authentication required')
                    continue
                send('250 OK')
            elif upper.startswith('RCPT TO'):
                recipients.append(line.split(':', 1)[1].strip())
                send('250 OK')
            elif upper.startswith('DATA'):
                send('354 End data with <CR><LF>.<CR><LF>')
                chunks = []
                while True:
                    text = chan.readline_raw()
                    if not text:
                        break
                    if text.strip() == '.':
                        break
                    chunks.append(text)
                with self._lock:
                    self.messages.append((list(recipients), ''.join(chunks)))
                recipients = []
                send('250 Message accepted')
            elif upper.startswith('RSET'):
                recipients = []
                send('250 OK')
            elif upper.startswith('QUIT'):
                send('221 Bye')
                break
            else:
                send('250 OK')

    @staticmethod
    def _wrap_tls(chan: _LineSocket) -> _LineSocket:
        """把连接升级成 TLS（自签证书，测试用不校验）"""
        if chan.has_buffered:
            # 换层前必须没有残留数据，否则会被 TLS 层吞掉
            raise RuntimeError('TLS 升级前缓冲区不为空')
        wrapped = _server_tls_context().wrap_socket(chan._sock, server_side=True)
        return _LineSocket(wrapped)

    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        """收到的邮件数"""
        with self._lock:
            return len(self.messages)

    def last_message(self) -> tuple:
        """最后一封邮件 (收件人列表, 正文)"""
        with self._lock:
            return self.messages[-1] if self.messages else ([], '')


def decode_auth(value: str) -> str:
    """解析 base64 授权串（调试用）"""
    try:
        return base64.b64decode(value).decode('utf-8', 'replace')
    except Exception:
        return value
