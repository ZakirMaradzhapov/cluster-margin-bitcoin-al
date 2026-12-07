"""Проверка и разбор адресов Bitcoin (mainnet): Base58Check и Bech32/Bech32m.

Без внешних зависимостей. Возвращает нормализованный адрес и тип скрипта:
p2pkh (1...), p2sh (3...), p2wpkh / p2wsh (bc1q...), p2tr (bc1p...).
"""
import hashlib

B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
B58_IDX = {c: i for i, c in enumerate(B58)}
BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
BECH32_IDX = {c: i for i, c in enumerate(BECH32_CHARSET)}
BECH32_CONST, BECH32M_CONST = 1, 0x2BC830A3


def _b58decode_check(s):
    n = 0
    for c in s:
        if c not in B58_IDX:
            return None
        n = n * 58 + B58_IDX[c]
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    raw = b"\x00" * (len(s) - len(s.lstrip("1"))) + raw
    if len(raw) < 5:
        return None
    payload, checksum = raw[:-4], raw[-4:]
    if hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4] != checksum:
        return None
    return payload


def _polymod(values):
    gen = [0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3]
    chk = 1
    for v in values:
        b = chk >> 25
        chk = (chk & 0x1FFFFFF) << 5 ^ v
        for i in range(5):
            chk ^= gen[i] if ((b >> i) & 1) else 0
    return chk


def _convertbits(data, frombits, tobits):
    acc = bits = 0
    out = []
    maxv = (1 << tobits) - 1
    for v in data:
        acc = (acc << frombits) | v
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            out.append((acc >> bits) & maxv)
    if bits >= frombits or ((acc << (tobits - bits)) & maxv):
        return None
    return out


def _bech32_decode(addr):
    if addr.lower() != addr and addr.upper() != addr:
        return None
    addr = addr.lower()
    pos = addr.rfind("1")
    if pos < 1 or pos + 7 > len(addr) or len(addr) > 90:
        return None
    hrp, data_part = addr[:pos], addr[pos + 1:]
    if hrp != "bc" or any(c not in BECH32_IDX for c in data_part):
        return None
    data = [BECH32_IDX[c] for c in data_part]
    const = _polymod([ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp] + data)
    if const not in (BECH32_CONST, BECH32M_CONST):
        return None
    witver = data[0]
    prog = _convertbits(data[1:-6], 5, 8)
    if prog is None or witver > 16 or not 2 <= len(prog) <= 40:
        return None
    # BIP350: v0 использует Bech32, v1+ — Bech32m
    if (witver == 0) != (const == BECH32_CONST):
        return None
    return addr, witver, len(prog)


def parse(addr):
    """Вернуть (нормализованный_адрес, тип) или (None, причина_ошибки)."""
    if not isinstance(addr, str):
        return None, "not_a_string"
    a = addr.strip()
    if not a:
        return None, "empty"
    if a[:3].lower() == "bc1":
        r = _bech32_decode(a)
        if r is None:
            return None, "bad_bech32"
        norm, ver, plen = r
        if ver == 0:
            return norm, {20: "p2wpkh", 32: "p2wsh"}.get(plen, "witness_unknown")
        if ver == 1 and plen == 32:
            return norm, "p2tr"
        return norm, f"witness_v{ver}"
    if a[0] in "13":
        p = _b58decode_check(a)
        if p is None or len(p) != 21:
            return None, "bad_base58"
        return a, {0x00: "p2pkh", 0x05: "p2sh"}.get(p[0], "base58_unknown")
    return None, "not_bitcoin_mainnet"


if __name__ == "__main__":
    for t in ["1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy",
              "BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4", "bc1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3qccfmv3",
              "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0", "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNb"]:
        print(t, parse(t))
