"""CPU re-derivation of synthetic hits, without I/O or GPU. Run: python bench_cpu.py"""
import random
from statistics import median
from time import perf_counter

import crypto_ref as ref
from test_cpu import original_cpu


def measure(fn, data):
    start = perf_counter()
    for args in data:
        fn(*args)
    return (perf_counter() - start) / len(data)


def bench(name, attr, data, rounds=7):
    before, after = [], []
    for r in range(rounds + 1):   # warmup pair, then alternate order
        for orig in (bool(r % 2), not r % 2):
            if orig:
                with original_cpu():
                    seconds = measure(getattr(ref, attr), data)
            else:
                seconds = measure(getattr(ref, attr), data)
            if r:
                (before if orig else after).append(seconds)
    a, b = median(before), median(after)
    print(f"{name:16s} {1e6*a:8.1f} -> {1e6*b:8.1f} us    {1/a:7.1f} -> {1/b:7.1f}/s   {a/b:5.2f}x", flush=True)
    print("  base /s", [round(1 / x, 2) for x in before])
    print("  new  /s", [round(1 / x, 2) for x in after])


if __name__ == "__main__":
    rng = random.Random(2026)
    keys = [rng.randrange(1, ref.N) for _ in range(64)]
    inputs = [rng.randbytes(32) for _ in range(16)]
    start = perf_counter()
    rows = ref._generator_table()
    print(f"One-time CPU table: {1000*(perf_counter()-start):.1f} ms, {sum(map(len,rows))} slots")
    ref.self_test()
    print("Medians of 7 paired rounds, original -> optimized")
    bench("kG", "point_mul", [(key,) for key in keys])
    bench("Keccak 64 bytes", "keccak256", [(rng.randbytes(64),) for _ in range(256)])
    for net in ("eth", "tron"):
        bench(f"keys {net}", "wallet_from_privkey", [(key, net) for key in keys])
        bench(f"seeds {net}", "wallet_from_entropy", [(entropy, net, i) for i, entropy in enumerate(inputs)])
