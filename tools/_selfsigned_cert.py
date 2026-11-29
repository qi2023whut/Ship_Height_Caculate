# tools/_selfsigned_cert.py
"""
自签名证书生成（**纯 Python**，不依赖 cryptography / openssl 命令行）

用途：给 :mod:`tools.mock_smtp` 的本地 SMTP 服务器提供一张自签证书，
这样隐式 SSL（465）与 STARTTLS（587）两条发信链路都能在**完全离线、
不涉及任何真实邮箱与凭据**的前提下被真实地跑一遍。

为什么自己写
------------
项目运行环境里没有 ``cryptography``，也不保证有 ``openssl`` 命令行，
而 ``ssl`` 模块本身只��**读**证书、不会**生成**证书。
所以这里用纯 Python 实现：

* ECDSA over P-256（椭圆曲线，密钥短、运算快、手写实现可控）
* X.509 v3 DER 编码（自签名，含 basicConstraints / keyUsage /
  extKeyUsage / subjectAltName）
* SEC1（"EC PRIVATE KEY"）PEM 私钥

生成结果由 :func:`make_selfsigned_pem` 返回两个 PEM 文本，
用 :meth:`ssl.SSLContext.load_cert_chain` 加载即可。

本模块只用于自检，**不用于任何生产环境**。
"""
from __future__ import annotations

import base64
import hashlib
import os
import time
from typing import Tuple

# ----------------------------------------------------------------------
# NIST P-256 (secp256r1) 曲线参数
# ----------------------------------------------------------------------
_P = 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff
_A = _P - 3
_B = 0x5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b
_GX = 0x6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296
_GY = 0x4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5
_N = 0xffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551
_G = (_GX, _GY)


# ----------------------------------------------------------------------
# 椭圆曲线点运算（仿射坐标）
# ----------------------------------------------------------------------
def _point_add(P, Q):
    """P + Q（None 表示无穷远点）"""
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % _P == 0:
            return None                      # P = -Q
        if y1 % _P == 0:
            return None                      # 2P = O（退化）
        lam = (3 * x1 * x1 + _A) * pow(2 * y1, -1, _P) % _P
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, _P) % _P
    x3 = (lam * lam - x1 - x2) % _P
    y3 = (lam * (x1 - x3) - y1) % _P
    return (x3, y3)


def _scalar_mul(k: int, P):
    """k * P（双标量倍点用朴素倍增即可，P-256 上耗时可忽略）"""
    R = None
    Q = P
    while k:
        if k & 1:
            R = _point_add(R, Q)
        Q = _point_add(Q, Q)
        k >>= 1
    return R


def _point_on_curve(P) -> bool:
    """校验点是否在曲线上（自签证书前的自检，避免生成废证书）"""
    if P is None:
        return False
    x, y = P
    if not (0 <= x < _P and 0 <= y < _P):
        return False
    return (y * y - (x * x * x + _A * x + _B)) % _P == 0


# ----------------------------------------------------------------------
# DER 编码
# ----------------------------------------------------------------------
def _der_len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    raw = n.to_bytes((n.bit_length() + 7) // 8, 'big')
    return bytes([0x80 | len(raw)]) + raw


def _tlv(tag: int, content: bytes) -> bytes:
    """DER 的 tag-length-value"""
    return bytes([tag]) + _der_len(len(content)) + content


def _der_int(value: int) -> bytes:
    """INTEGER（始终编码为正数，最高位补 0）"""
    if value < 0:
        raise ValueError('只支持非负整数')
    raw = value.to_bytes(max(1, (value.bit_length() + 8) // 8), 'big')
    return _tlv(0x02, raw)


def _der_oid(dotted: str) -> bytes:
    """OBJECT IDENTIFIER"""
    parts = [int(x) for x in dotted.split('.')]
    body = bytes([parts[0] * 40 + parts[1]])
    for part in parts[2:]:
        chunk = [part & 0x7F]
        part >>= 7
        while part:
            chunk.append((part & 0x7F) | 0x80)
            part >>= 7
        body += bytes(reversed(chunk))
    return _tlv(0x06, body)


def _der_seq(*items: bytes) -> bytes:
    return _tlv(0x30, b''.join(items))


def _der_set(*items: bytes) -> bytes:
    return _tlv(0x31, b''.join(items))


def _der_bitstring(data: bytes, unused_bits: int = 0) -> bytes:
    return _tlv(0x03, bytes([unused_bits]) + data)


def _der_octetstring(data: bytes) -> bytes:
    return _tlv(0x04, data)


def _der_utf8(text: str) -> bytes:
    return _tlv(0x0C, text.encode('utf-8'))


def _der_utctime(text: str) -> bytes:
    return _tlv(0x17, text.encode('ascii'))


def _der_ctx(num: int, content: bytes) -> bytes:
    """[n] EXPLICIT 上下文标签"""
    return _tlv(0xA0 | num, content)


def _pem(label: str, der: bytes) -> str:
    """DER → PEM 文本"""
    b64 = base64.b64encode(der).decode('ascii')
    lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
    return f'-----BEGIN {label}-----\n' + '\n'.join(lines) + \
           f'\n-----END {label}-----\n'


# ----------------------------------------------------------------------
# ECDSA 签名
# ----------------------------------------------------------------------
def _ecdsa_sign(message: bytes, d: int) -> bytes:
    """对消息做 ECDSA-SHA256 签名，返回 DER 的 SEQUENCE{r, s}"""
    digest = hashlib.sha256(message).digest()
    z = int.from_bytes(digest, 'big')
    while True:
        k = int.from_bytes(os.urandom(32), 'big') % (_N - 1) + 1
        point = _scalar_mul(k, _G)
        if point is None:
            continue
        r = point[0] % _N
        if r == 0:
            continue
        s = pow(k, -1, _N) * (z + r * d) % _N
        if s == 0:
            continue
        if s > _N // 2:                       # 规范化成 low-S
            s = _N - s
        return _der_seq(_der_int(r), _der_int(s))


# ----------------------------------------------------------------------
# 证书生成
# ----------------------------------------------------------------------
def _make_keypair() -> Tuple[int, bytes, bytes]:
    """生成一对 P-256 密钥，返回 (私钥 d, 未压缩公钥点, 坐标元组)"""
    while True:
        d = int.from_bytes(os.urandom(32), 'big') % (_N - 1) + 1
        point = _scalar_mul(d, _G)
        if point is None:
            continue
        if not _point_on_curve(point):
            continue
        x, y = point
        public = b'\x04' + x.to_bytes(32, 'big') + y.to_bytes(32, 'big')
        return d, public, point


def _build_certificate(common_name: str = 'localhost') -> Tuple[bytes, bytes]:
    """生成 (证书 DER, 私钥 DER)"""
    d, public_point, _ = _make_keypair()

    # ── 名称（CN=localhost）──
    name = _der_seq(_der_set(_der_seq(_der_oid('2.5.4.3'),
                                       _der_utf8(common_name))))

    # ── 有效期：现在 → 一年后 ──
    now = time.gmtime()
    not_before = time.strftime('%y%m%d%H%M%SZ', now)
    not_after = time.strftime('%y%m%d%H%M%SZ',
                              time.gmtime(time.time() + 365 * 86400))
    validity = _der_seq(_der_utctime(not_before), _der_utctime(not_after))

    # ── 算法标识 ──
    ecdsa_sha256 = _der_seq(_der_oid('1.2.840.10045.4.3.2'))
    ec_public_key = _der_seq(_der_oid('1.2.840.10045.2.1'),
                             _der_oid('1.2.840.10045.3.1.7'))
    spki = _der_seq(ec_public_key, _der_bitstring(public_point))

    # ── 扩展 ──
    san = _der_seq(
        _tlv(0x82, b'localhost'),                       # dNSName
        _tlv(0x87, bytes([127, 0, 0, 1])),              # iPAddress
    )
    extensions = _der_seq(
        # basicConstraints: CA:FALSE
        _der_seq(_der_oid('2.5.29.19'), _tlv(0x01, b'\xff'),
                 _der_octetstring(_der_seq(_tlv(0x01, b'\x00')))),
        # keyUsage: digitalSignature | keyEncipherment | keyCertSign
        _der_seq(_der_oid('2.5.29.15'), _tlv(0x01, b'\xff'),
                 _der_octetstring(_der_bitstring(bytes([0xA4]), 2))),
        # extKeyUsage: serverAuth
        _der_seq(_der_oid('2.5.29.37'),
                 _der_octetstring(_der_seq(_der_oid('1.3.6.1.5.5.7.3.1')))),
        # subjectAltName
        _der_seq(_der_oid('2.5.29.17'), _der_octetstring(san)),
    )

    tbs = _der_seq(
        _der_ctx(0, _der_int(2)),          # version v3
        _der_int(int.from_bytes(os.urandom(16), 'big') >> 1),   # serial
        ecdsa_sha256,                      # signature algorithm
        name,                              # issuer
        validity,
        name,                              # subject
        spki,
        _der_ctx(3, extensions),
    )

    signature = _ecdsa_sign(tbs, d)
    cert = _der_seq(tbs, ecdsa_sha256, _der_bitstring(signature))

    # ── SEC1 私钥 ──
    private_key = _der_seq(
        _der_int(1),
        _der_octetstring(d.to_bytes(32, 'big')),
        _der_ctx(0, _der_oid('1.2.840.10045.3.1.7')),
        _der_ctx(1, _der_bitstring(public_point)),
    )
    return cert, private_key


def make_selfsigned_pem(common_name: str = 'localhost') -> Tuple[str, str]:
    """
    生成一对自签名证书（**仅供本地自检**）

    :return: ``(证书 PEM, 私钥 PEM)``
    """
    cert_der, key_der = _build_certificate(common_name)
    return _pem('CERTIFICATE', cert_der), _pem('EC PRIVATE KEY', key_der)
