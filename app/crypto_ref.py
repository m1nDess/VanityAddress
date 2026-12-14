"""Reference (CPU, pure Python + hashlib) implementation of the whole pipeline:

    entropy(32 bytes) -> BIP39 mnemonic (24 words) -> PBKDF2 seed -> BIP32/BIP44 key -> address

Every hit the GPU reports is re-derived here from its entropy before it is saved,
so a GPU bug can never produce a seed phrase that does not own the shown address.
"""
import hashlib
import hmac
import os
import struct
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
WORDLIST_SHA256 = "2f5eed53a4727b4bf8880d8f3f199efc90e58503646d9ff8eff3a2ed3b24dbda"


def load_wordlist():
    path = os.path.join(HERE, "wordlist_en.txt")
    raw = open(path, "rb").read().replace(b"\r\n", b"\n")    # (a checkout may have turned the line ends into CRLF)
    if hashlib.sha256(raw).hexdigest() != WORDLIST_SHA256:
        raise RuntimeError("wordlist_en.txt does not match the official BIP39 English list")
    words = raw.decode().split()
    assert len(words) == 2048
    return words


WORDS = load_wordlist()
WORD_INDEX = {w: i for i, w in enumerate(WORDS)}

# ---------------------------------------------------------------- BIP39

def entropy_to_mnemonic(entropy: bytes) -> str:
    assert len(entropy) in (16, 20, 24, 28, 32)
    cs_bits = len(entropy) * 8 // 32
    h = hashlib.sha256(entropy).digest()
    n = int.from_bytes(entropy, "big") << cs_bits | (h[0] >> (8 - cs_bits))
    total = len(entropy) * 8 + cs_bits
    idx = [(n >> (total - 11 * (i + 1))) & 2047 for i in range(total // 11)]
    return " ".join(WORDS[i] for i in idx)


def mnemonic_to_entropy(mnemonic: str) -> bytes:
    ws = mnemonic.split()
    n = 0
    for w in ws:
        n = n << 11 | WORD_INDEX[w]
    total = 11 * len(ws)
    cs_bits = total // 33
    ent_bits = total - cs_bits
    entropy = (n >> cs_bits).to_bytes(ent_bits // 8, "big")
    if entropy_to_mnemonic(entropy) != " ".join(ws):
        raise ValueError("bad mnemonic checksum")
    return entropy


def mnemonic_to_seed(mnemonic: str, passphrase: str = "") -> bytes:
    return hashlib.pbkdf2_hmac("sha512", mnemonic.encode(), ("mnemonic" + passphrase).encode(), 2048)

# ---------------------------------------------------------------- secp256k1

P = 2**256 - 2**32 - 977
N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
G = (GX, GY)


def point_add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a[0] == b[0]:
        if (a[1] + b[1]) % P == 0:
            return None
        lam = 3 * a[0] * a[0] * pow(2 * a[1], -1, P) % P
    else:
        lam = (b[1] - a[1]) * pow(b[0] - a[0], -1, P) % P
    x = (lam * lam - a[0] - b[0]) % P
    return x, (lam * (a[0] - x) - a[1]) % P


def _jac_double(X, Y, Z):
    if Y == 0:
        return 0, 1, 0
    S = 4 * X * Y * Y % P
    M = 3 * X * X % P
    X3 = (M * M - 2 * S) % P
    Y3 = (M * (S - X3) - 8 * Y**4) % P
    return X3, Y3, 2 * Y * Z % P


def _jac_add_affine(X1, Y1, Z1, x2, y2):
    if Z1 == 0:
        return x2, y2, 1
    Z1Z1 = Z1 * Z1 % P
    U2 = x2 * Z1Z1 % P
    S2 = y2 * Z1 * Z1Z1 % P
    H = (U2 - X1) % P
    R = (S2 - Y1) % P
    if H == 0:
        return _jac_double(X1, Y1, Z1) if R == 0 else (0, 1, 0)
    HH = H * H % P
    HHH = H * HH % P
    V = X1 * HH % P
    X3 = (R * R - HHH - 2 * V) % P
    Y3 = (R * (V - X3) - Y1 * HHH) % P
    return X3, Y3, Z1 * H % P


def point_mul_binary(k, pt=G):
    """Original double-and-add, independent of the fixed-base table."""
    X, Y, Z = 0, 1, 0
    for bit in bin(k)[2:]:
        X, Y, Z = _jac_double(X, Y, Z)
        if bit == "1":
            X, Y, Z = _jac_add_affine(X, Y, Z, pt[0], pt[1])
    if Z == 0:
        return None
    zi = pow(Z, -1, P)
    return X * zi * zi % P, Y * zi * zi * zi % P


_WINDOW = 10


@lru_cache(maxsize=1)
def _generator_table():
    """CPU-only rows [j][d] = d * 2**(j * _WINDOW) * G, for signed digits.

    Compute solely from G, with no files, device memory or input keys involved.
    """
    rows = []
    base = G
    for bit in range(0, 257, _WINDOW):  # include the possible final carry
        row = [None, base]
        limit = 1 << min(_WINDOW - 1, 256 - bit)
        for _ in range(2, limit + 1):
            row.append(point_add(row[-1], base))
        rows.append(tuple(row))
        base = point_add(row[-1], row[-1])
    return tuple(rows)


def point_mul(k, pt=G):
    """Use signed digits to halve the fixed-base table. Support other bases as before."""
    if pt != G or k < 0 or k >= N:
        return point_mul_binary(k, pt)
    X, Y, Z = 0, 1, 0
    radix = 1 << _WINDOW
    half = radix >> 1
    mask = radix - 1
    for row in _generator_table():
        digit = k & mask
        k >>= _WINDOW
        if digit > half:
            k += 1
            x, y = row[radix - digit]
            y = P - y
        elif digit:
            x, y = row[digit]
        else:
            continue
        X, Y, Z = _jac_add_affine(X, Y, Z, x, y)
    if Z == 0:
        return None
    zi = pow(Z, -1, P)
    zz = zi * zi % P
    return X * zz % P, Y * (zz * zi % P) % P


# secp256k1 endomorphism: LAMBDA * (x, y) = (BETA * x mod P, y). Together with negation every point
# gives the public keys of six private keys, which the private-key search uses (see keysearch.cu).
BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
KEY_VARIANTS = 6


def key_variant(k: int, v: int) -> int:
    """Private key of variant v (0..5) of the point k*G: LAMBDA^(v % 3) * k, negated when v >= 3."""
    k = k * pow(LAMBDA, v % 3, N) % N
    return (N - k) % N if v >= 3 else k


def pub_compressed(pt):
    return bytes([2 | (pt[1] & 1)]) + pt[0].to_bytes(32, "big")


def pub_uncompressed(pt):
    return pt[0].to_bytes(32, "big") + pt[1].to_bytes(32, "big")

# ---------------------------------------------------------------- BIP32

HARDENED = 0x80000000


def bip32_master(seed: bytes):
    I = hmac.new(b"Bitcoin seed", seed, hashlib.sha512).digest()
    return int.from_bytes(I[:32], "big"), I[32:]


def bip32_ckd_priv(k: int, c: bytes, index: int):
    if index & HARDENED:
        data = b"\x00" + k.to_bytes(32, "big") + index.to_bytes(4, "big")
    else:
        data = pub_compressed(point_mul(k)) + index.to_bytes(4, "big")
    I = hmac.new(c, data, hashlib.sha512).digest()
    il = int.from_bytes(I[:32], "big")
    child = (il + k) % N
    if il >= N or child == 0:
        raise ValueError("invalid child key (probability 2^-127)")
    return child, I[32:]


def derive_path(seed: bytes, path):
    k, c = bip32_master(seed)
    for i in path:
        k, c = bip32_ckd_priv(k, c, i)
    return k

# ---------------------------------------------------------------- Keccak-256 (Ethereum, not SHA3)

_RC = [0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
       0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
       0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
       0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
       0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
       0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]


def _keccak_flat(state):
    """Local lanes aXY by column X and row Y. Keep the 24 rounds in a loop."""
    (a00, a10, a20, a30, a40,
     a01, a11, a21, a31, a41,
     a02, a12, a22, a32, a42,
     a03, a13, a23, a33, a43,
     a04, a14, a24, a34, a44) = state
    mask = (1 << 64) - 1
    for rc in _RC:
        c0 = a00 ^ a01 ^ a02 ^ a03 ^ a04
        c1 = a10 ^ a11 ^ a12 ^ a13 ^ a14
        c2 = a20 ^ a21 ^ a22 ^ a23 ^ a24
        c3 = a30 ^ a31 ^ a32 ^ a33 ^ a34
        c4 = a40 ^ a41 ^ a42 ^ a43 ^ a44
        d0 = c4 ^ (((c1 << 1) & mask) | (c1 >> 63))
        d1 = c0 ^ (((c2 << 1) & mask) | (c2 >> 63))
        d2 = c1 ^ (((c3 << 1) & mask) | (c3 >> 63))
        d3 = c2 ^ (((c4 << 1) & mask) | (c4 >> 63))
        d4 = c3 ^ (((c0 << 1) & mask) | (c0 >> 63))

        # Rho and pi. Lane (x, y) goes to (y, (2*x + 3*y) % 5).
        b00 = a00 ^ d0
        t = a11 ^ d1
        b10 = ((t << 44) & mask) | (t >> 20)
        t = a22 ^ d2
        b20 = ((t << 43) & mask) | (t >> 21)
        t = a33 ^ d3
        b30 = ((t << 21) & mask) | (t >> 43)
        t = a44 ^ d4
        b40 = ((t << 14) & mask) | (t >> 50)
        t = a30 ^ d3
        b01 = ((t << 28) & mask) | (t >> 36)
        t = a41 ^ d4
        b11 = ((t << 20) & mask) | (t >> 44)
        t = a02 ^ d0
        b21 = ((t << 3) & mask) | (t >> 61)
        t = a13 ^ d1
        b31 = ((t << 45) & mask) | (t >> 19)
        t = a24 ^ d2
        b41 = ((t << 61) & mask) | (t >> 3)
        t = a10 ^ d1
        b02 = ((t << 1) & mask) | (t >> 63)
        t = a21 ^ d2
        b12 = ((t << 6) & mask) | (t >> 58)
        t = a32 ^ d3
        b22 = ((t << 25) & mask) | (t >> 39)
        t = a43 ^ d4
        b32 = ((t << 8) & mask) | (t >> 56)
        t = a04 ^ d0
        b42 = ((t << 18) & mask) | (t >> 46)
        t = a40 ^ d4
        b03 = ((t << 27) & mask) | (t >> 37)
        t = a01 ^ d0
        b13 = ((t << 36) & mask) | (t >> 28)
        t = a12 ^ d1
        b23 = ((t << 10) & mask) | (t >> 54)
        t = a23 ^ d2
        b33 = ((t << 15) & mask) | (t >> 49)
        t = a34 ^ d3
        b43 = ((t << 56) & mask) | (t >> 8)
        t = a20 ^ d2
        b04 = ((t << 62) & mask) | (t >> 2)
        t = a31 ^ d3
        b14 = ((t << 55) & mask) | (t >> 9)
        t = a42 ^ d4
        b24 = ((t << 39) & mask) | (t >> 25)
        t = a03 ^ d0
        b34 = ((t << 41) & mask) | (t >> 23)
        t = a14 ^ d1
        b44 = ((t << 2) & mask) | (t >> 62)

        # Chi and iota.
        a00 = b00 ^ (~b10 & b20)
        a10 = b10 ^ (~b20 & b30)
        a20 = b20 ^ (~b30 & b40)
        a30 = b30 ^ (~b40 & b00)
        a40 = b40 ^ (~b00 & b10)
        a01 = b01 ^ (~b11 & b21)
        a11 = b11 ^ (~b21 & b31)
        a21 = b21 ^ (~b31 & b41)
        a31 = b31 ^ (~b41 & b01)
        a41 = b41 ^ (~b01 & b11)
        a02 = b02 ^ (~b12 & b22)
        a12 = b12 ^ (~b22 & b32)
        a22 = b22 ^ (~b32 & b42)
        a32 = b32 ^ (~b42 & b02)
        a42 = b42 ^ (~b02 & b12)
        a03 = b03 ^ (~b13 & b23)
        a13 = b13 ^ (~b23 & b33)
        a23 = b23 ^ (~b33 & b43)
        a33 = b33 ^ (~b43 & b03)
        a43 = b43 ^ (~b03 & b13)
        a04 = b04 ^ (~b14 & b24)
        a14 = b14 ^ (~b24 & b34)
        a24 = b24 ^ (~b34 & b44)
        a34 = b34 ^ (~b44 & b04)
        a44 = b44 ^ (~b04 & b14)
        a00 ^= rc
    return [a00, a10, a20, a30, a40,
            a01, a11, a21, a31, a41,
            a02, a12, a22, a32, a42,
            a03, a13, a23, a33, a43,
            a04, a14, a24, a34, a44]


_RATE = struct.Struct("<17Q")
_DIGEST = struct.Struct("<4Q")


def keccak256(data: bytes) -> bytes:
    # Ethereum's Keccak-256 domain byte is 0x01, including the 0x81 one-byte pad.
    rate = _RATE.size
    msg = bytearray(data) + b"\x01"
    msg.extend(bytes(-len(msg) % rate))
    msg[-1] |= 0x80
    state = [0] * 25
    for off in range(0, len(msg), rate):
        for i, word in enumerate(_RATE.unpack_from(msg, off)):
            state[i] ^= word
        state = _keccak_flat(state)
    return _DIGEST.pack(*state[:4])

# ---------------------------------------------------------------- addresses

B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def b58encode(b: bytes) -> str:
    n = int.from_bytes(b, "big")
    s = ""
    while n:
        n, r = divmod(n, 58)
        s = B58[r] + s
    pad = len(b) - len(b.lstrip(b"\x00"))
    return "1" * pad + s


def b58decode(s: str) -> bytes:
    n = 0
    for ch in s:
        n = n * 58 + B58.index(ch)
    pad = len(s) - len(s.lstrip("1"))
    body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
    return b"\x00" * pad + body


def eth_checksum(addr_hex_lower: str) -> str:
    h = keccak256(addr_hex_lower.encode()).hex()
    return "".join(c.upper() if c.isalpha() and int(h[i], 16) >= 8 else c for i, c in enumerate(addr_hex_lower))


def pubkey_to_addr20(pt) -> bytes:
    return keccak256(pub_uncompressed(pt))[12:]


def eth_address(addr20: bytes) -> str:
    return "0x" + eth_checksum(addr20.hex())


def tron_address(addr20: bytes) -> str:
    payload = b"\x41" + addr20
    chk = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    return b58encode(payload + chk)


NETWORKS = {
    "eth": {"coin": 60, "path": "m/44'/60'/0'/0/0"},
    "tron": {"coin": 195, "path": "m/44'/195'/0'/0/0"},
}


def bip44_path(coin, index=0):
    return [44 | HARDENED, coin | HARDENED, 0 | HARDENED, 0, index]


def path_str(network: str, index=0) -> str:
    """m/44'/coin'/0'/0/index: account number index + 1 of the phrase in MetaMask (ETH) / TronLink (TRON)."""
    return f"m/44'/{NETWORKS[network]['coin']}'/0'/0/{index}"


def wallet_from_mnemonic(mnemonic: str, network: str, index: int = 0):
    seed = mnemonic_to_seed(mnemonic)
    k = derive_path(seed, bip44_path(NETWORKS[network]["coin"], index))
    addr20 = pubkey_to_addr20(point_mul(k))
    addr = eth_address(addr20) if network == "eth" else tron_address(addr20)
    return {"mnemonic": mnemonic, "address": addr, "private_key": k.to_bytes(32, "big").hex(),
            "path": path_str(network, index), "index": index, "network": network}


def wallet_from_privkey(k: int, network: str):
    if not 0 < k < N:
        raise ValueError("private key out of range")
    addr20 = pubkey_to_addr20(point_mul(k))
    addr = eth_address(addr20) if network == "eth" else tron_address(addr20)
    return {"mnemonic": None, "address": addr, "private_key": k.to_bytes(32, "big").hex(),
            "path": None, "network": network}


def wallet_from_entropy(entropy: bytes, network: str, index: int = 0):
    return wallet_from_mnemonic(entropy_to_mnemonic(entropy), network, index)


def address_body(address: str, network: str) -> str:
    """The part of the address the search patterns are matched against."""
    if network == "eth":
        return address[2:]          # 40 hex chars (EIP-55 cased)
    return address[1:]              # 33 base58 chars after the fixed leading 'T'

# ---------------------------------------------------------------- self-test

def self_test():
    assert keccak256(b"").hex() == "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470"
    assert entropy_to_mnemonic(bytes(32)) == " ".join(["abandon"] * 23 + ["art"])
    assert entropy_to_mnemonic(b"\x7f" * 16) == "legal winner thank year wave sausage worth useful legal winner thank yellow"
    assert entropy_to_mnemonic(b"\xff" * 32) == " ".join(["zoo"] * 23 + ["vote"])
    assert mnemonic_to_seed("abandon " * 11 + "about", "TREZOR").hex() == (
        "c55257c360c07c72029aebc1b53c05ed0362ada38ead3e3e9efa3708e53495531f09a6987599d18264c1e1c92f2cf141630c7a3c4ab7c81b2f001698e7463b04")
    assert tron_address(bytes(20)) == "T9yD14Nj9j7xAB4dbGeiX9h8unkKHxuWwb"
    w = wallet_from_mnemonic("abandon " * 11 + "about", "eth")
    assert w["address"] == "0x9858EfFD232B4033E47d90003D41EC34EcaEda94", w
    w = wallet_from_mnemonic("test test test test test test test test test test test junk", "eth")
    assert w["address"] == "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266", w
    # further accounts of the same phrase (Hardhat's well-known accounts #1 and #2)
    w = wallet_from_mnemonic("test test test test test test test test test test test junk", "eth", 1)
    assert w["address"] == "0x70997970C51812dc3A010C7d01b50e0d17dc79C8" and w["path"] == "m/44'/60'/0'/0/1", w
    w = wallet_from_mnemonic("test test test test test test test test test test test junk", "eth", 2)
    assert w["address"] == "0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC", w
    # endomorphism used by the private-key search: every variant must be the stated key's public key
    assert pow(BETA, 3, P) == 1 and BETA != 1 and pow(LAMBDA, 3, N) == 1 and LAMBDA != 1
    k = 0x0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF
    x, y = point_mul(k)
    for v in range(KEY_VARIANTS):
        exp = (x * pow(BETA, v % 3, P) % P, (P - y) if v >= 3 else y)
        assert point_mul(key_variant(k, v)) == exp, v
    return True


if __name__ == "__main__":
    self_test()
    print("crypto_ref self-test OK")
    for net in ("eth", "tron"):
        print(net, wallet_from_mnemonic("abandon " * 11 + "about", net)["address"])
