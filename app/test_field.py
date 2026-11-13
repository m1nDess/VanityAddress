"""Field arithmetic test: GPU fe_mul / fe_add / fe_sub / fe_inv (mod p) against Python integers.

Random pairs never reach the cold fix-up path (a result >= p after the cheap reduction, probability
~2^-190), so the test also builds inputs that land exactly there: products and sums equal to p + d
and values next to 0, p and the limb boundaries. Run with FE_ASM=0 to check the plain C reference:
    python test_field.py [FE_ASM=0]"""
import ctypes
import random
import struct
import sys

import cuda
import crypto_ref as ref
from gpu_engine import GpuEngine

P = ref.P
C = (1 << 256) - P            # 2^32 + 977


def cases(nrandom=60000):
    rnd = random.Random(20261113)
    edge = [0, 1, 2, 3, C - 1, C, C + 1, P - 1, P - 2, P - 3, P - C, P - C - 1, P - C + 1, (P + 1) // 2, (P - 1) // 2,
            (1 << 255), (1 << 255) - 1, (1 << 128) - 1, 1 << 128, (1 << 32) - 1, 1 << 32, 0xFFFFFFFF << 224]
    edge += [(1 << s) % P for s in range(0, 256, 17)] + [P - (1 << s) for s in range(0, 250, 19)]
    edge += [int("ffffffff00000000" * 4, 16), int("00000000ffffffff" * 4, 16), int("ffffffff" * 7 + "00000000", 16)]
    edge = sorted({e % P for e in edge})      # the field functions take fully reduced inputs only
    pairs = [(a, b) for a in edge for b in edge]
    # products that are exactly p + d as integers: the reduction must bring them back below p
    for d in range(1, 400):
        for f in (2, 3, 5, 7, 11, 13, 977, 65537):
            if (P + d) % f == 0:
                pairs.append((f, (P + d) // f))
                pairs.append(((P + d) // f, f))
    # sums that are exactly p + d (no carry out of 2^256) and 2^256 + d (carry)
    for d in list(range(0, 40)) + [C - 2, C - 1]:
        for a in (1, C, 1 << 200, P - 1, rnd.randrange(P)):
            b = (P + d - a) % (1 << 256)
            if b < P and a < P:
                pairs.append((a, b))
    for d in range(0, 40):
        a = P - 1 - rnd.randrange(1 << 20)
        b = (1 << 256) + d - a
        if b < P:
            pairs.append((a, b))
    # limbs of all ones / zeros in random positions: long carry runs
    for _ in range(4000):
        a = sum((rnd.choice((0, 0xFFFFFFFF, rnd.getrandbits(32)))) << (32 * i) for i in range(8)) % P
        b = sum((rnd.choice((0, 0xFFFFFFFF, rnd.getrandbits(32)))) << (32 * i) for i in range(8)) % P
        pairs.append((a, b))
    pairs += [(rnd.randrange(P), rnd.randrange(P)) for _ in range(nrandom)]
    return pairs


def main(options=None):
    eng = GpuEngine(options=options)
    f = eng.mod.function("fe_test")
    pairs = cases()
    n = len(pairs)
    ab = [b"".join(v.to_bytes(32, "little") for v in col) for col in zip(*pairs)]
    da, db, dout = cuda.Buffer(n * 32), cuda.Buffer(n * 32), cuda.Buffer(n * 128)
    da.upload(ab[0]); db.upload(ab[1])
    f.launch((n + 127) // 128, 128, [da.arg, db.arg, dout.arg, ctypes.c_uint32(n)])
    eng.dev.synchronize()
    raw = dout.download()
    bad = {"mul": 0, "add": 0, "sub": 0, "inv": 0}
    fixups = 0
    for i, (a, b) in enumerate(pairs):
        got = [int.from_bytes(raw[i * 128 + 32 * k:i * 128 + 32 * k + 32], "little") for k in range(4)]
        exp = [a * b % P, (a + b) % P, (a - b) % P, pow(a, P - 2, P)]
        fixups += (a * b < (1 << 256) and a * b >= P) or (P <= a + b < (1 << 256))
        for name, g, e in zip(bad, got, exp):
            if g != e:
                bad[name] += 1
                if sum(bad.values()) <= 5:
                    print(f"  MISMATCH {name}: a={a:064x} b={b:064x}\n     got {g:064x}\n     exp {e:064x}")
    print(f"FE_ASM={eng.options['FE_ASM']}: {n} pairs ({fixups} of them need the cold fix-up), mismatches {bad}")
    ok = not any(bad.values())
    print("ALL OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    opts = {k: int(v) for k, v in (kv.split("=") for kv in sys.argv[1:])}
    sys.exit(0 if main(opts) else 1)
