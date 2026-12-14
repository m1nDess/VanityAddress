"""CPU regression tests, no GPU or wallet files required. All inputs are synthetic."""
import random
from contextlib import contextmanager

import crypto_ref as ref
from crypto_ref import _RC


# The previous scalar permutation and byte handling, as an independent cross-check.
_ROT = [[0, 36, 3, 41, 18], [1, 44, 10, 45, 2], [62, 6, 43, 15, 61], [28, 55, 25, 21, 56], [27, 20, 39, 8, 14]]
_M64 = (1 << 64) - 1


def _rol(x, n):
    return ((x << n) | (x >> (64 - n))) & _M64 if n else x


def _keccak_f(A):
    for rc in _RC:
        C = [A[x][0] ^ A[x][1] ^ A[x][2] ^ A[x][3] ^ A[x][4] for x in range(5)]
        D = [C[(x - 1) % 5] ^ _rol(C[(x + 1) % 5], 1) for x in range(5)]
        A = [[A[x][y] ^ D[x] for y in range(5)] for x in range(5)]
        B = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                B[y][(2 * x + 3 * y) % 5] = _rol(A[x][y], _ROT[x][y])
        A = [[B[x][y] ^ ((~B[(x + 1) % 5][y]) & B[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]
        A[0][0] ^= rc
    return A


def keccak256_ref(data: bytes) -> bytes:
    rate = 136
    msg = bytearray(data) + b"\x01"
    while len(msg) % rate:
        msg += b"\x00"
    msg[-1] |= 0x80
    A = [[0] * 5 for _ in range(5)]
    for off in range(0, len(msg), rate):
        block = msg[off:off + rate]
        for i in range(rate // 8):
            x, y = i % 5, i // 5
            A[x][y] ^= int.from_bytes(block[8 * i:8 * i + 8], "little")
        A = _keccak_f(A)
    out = b"".join(A[i % 5][i // 5].to_bytes(8, "little") for i in range(4))
    return out


@contextmanager
def original_cpu():
    """Run the original paths in this single-threaded test/benchmark only."""
    mul, keccak = ref.point_mul, ref.keccak256
    try:
        ref.point_mul, ref.keccak256 = ref.point_mul_binary, keccak256_ref
        yield
    finally:
        ref.point_mul, ref.keccak256 = mul, keccak


def test_point_mul():
    rng = random.Random(512)
    scalars = [0, 1, 2, ref.N - 2, ref.N - 1, ref.N, ref.N + 1, 2**256 - 1]
    # Carry boundaries in every row, including the shortened top window.
    for bit in range(0, 256, ref._WINDOW):
        half = 1 << (min(ref._WINDOW, 256 - bit) - 1)
        for digit in (1, half - 1, half, half + 1, 2 * half - 1):
            scalars.extend([digit << bit, (digit << bit) - 1])
    scalars.extend(rng.randrange(1, ref.N) for _ in range(256))
    for k in scalars:
        assert ref.point_mul(k) == ref.point_mul_binary(k)
    other = ref.point_add(ref.G, ref.G)
    for k in (0, 1, 7, ref.N - 1):
        assert ref.point_mul(k, other) == ref.point_mul_binary(k, other)


def test_keccak():
    rng = random.Random(1600)
    lengths = [0, 1, 40, 64, 135, 136, 137, 271, 272, 273, 4096]
    for length in lengths + [rng.randrange(512) for _ in range(128)]:
        msg = rng.randbytes(length)
        assert ref.keccak256(msg) == keccak256_ref(msg)


def test_wallets():
    rng = random.Random(2048)
    for net in ("eth", "tron"):
        for idx in (0, 1, 2, 9, 19, 49, 99):
            entropy, key = rng.randbytes(32), rng.randrange(1, ref.N)
            with original_cpu():
                seed_result = ref.wallet_from_entropy(entropy, net, idx)
                key_result = ref.wallet_from_privkey(key, net)
            assert seed_result == ref.wallet_from_entropy(entropy, net, idx)
            assert key_result == ref.wallet_from_privkey(key, net)
    for bad in (0, -1, ref.N, ref.N + 1):
        try:
            ref.wallet_from_privkey(bad, "eth")
        except ValueError:
            continue
        raise AssertionError("invalid scalar accepted")


if __name__ == "__main__":
    ref.self_test()
    test_point_mul()
    test_keccak()
    test_wallets()
    print("ALL OK")
