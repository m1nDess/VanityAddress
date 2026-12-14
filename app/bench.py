"""Benchmark build variants of the seed-phrase kernels: python bench.py [preset | KEY=VAL,KEY=VAL] ...

Measures the PBKDF2 seed kernel alone and the full pipeline (seed + derive, one address per phrase)
in phrases/s. Presets: baseline (default), sched, round.
"""
import os
import sys
import time

import cuda
from gpu_engine import GpuEngine


def measure(eng, network="eth", waves=6, reps=3, seed_only=False):
    batch = max(eng.wave_size(), 1) * waves
    eng.alloc(batch, nsets=1)
    eng.set_rules([], False)
    ent = os.urandom(32 * batch)
    eng.launch(0, ent, network, seed_only=seed_only)   # warm-up
    eng.collect(0)
    best = 0.0
    for _ in range(reps):
        t = time.perf_counter()
        eng.launch(0, ent, network, seed_only=seed_only)
        eng.collect(0)
        dt = time.perf_counter() - t
        best = max(best, batch / dt)
    return best, batch


def run(variants, network="eth"):
    results = []
    for name, opts in variants:
        try:
            eng = GpuEngine(options=opts)
        except cuda.CudaError as e:
            print(f"{name:34s} COMPILE FAIL {str(e)[:200]}")
            continue
        info = eng.info()
        seed_rate, batch = measure(eng, network, seed_only=True)
        full_rate, _ = measure(eng, network)
        occ = eng.k_seed.occupancy_blocks(eng.options["SEED_THREADS"]) * eng.options["SEED_THREADS"]
        row = {"variant": name, "seed_rate": round(seed_rate), "full_rate": round(full_rate),
               "regs": info["seed_regs"], "local": info["seed_local"], "threads_per_sm": occ, "batch": batch}
        results.append(row)
        print(f"{name:34s} seed {seed_rate/1e3:8.1f} k/s  full {full_rate/1e3:8.1f} k/s  "
              f"regs {info['seed_regs']:3d} local {info['seed_local']:4d} thr/SM {occ:4d}", flush=True)
        eng.unload_modules()
    return results


def _v(name, **kw):
    return (name, dict({"SEED_THREADS": 128, "SEED_MINBLOCKS": 4}, **kw))


PRESETS = {
    # the shipped build against the same code with native 64-bit adds and against the compiler's own SHA-512
    "baseline": [("default", {}), ("native 64-bit adds", {"GEN_XADD": 0.0}),
                 ("compiler SHA-512", {"PBKDF2_GEN": 0})],
    # wide-multiply forms of adds / rotations / shifts (all slower on Blackwell, see sha512_gen.py)
    "sched": [_v(f"sched add={a} rot={r} shr={h}", GEN_XADD=0.0, GEN_SADD=a, GEN_SROT=r, GEN_SSHR=h)
              for a, r, h in ((1, 0, 0), (0, 0, 1), (1, 0, 1), (1, .25, 1), (1, .5, 1), (1, .75, 1), (1, 1, 1), (0, .5, 0))],
    "round": [_v(f"sched all + round rot={r}", GEN_XADD=0.0, GEN_SADD=1, GEN_SROT=1, GEN_SSHR=1, GEN_RROT=r)
              for r in (0.05, 0.1, 0.2)],
}

if __name__ == "__main__":
    names = sys.argv[1:] or ["baseline"]
    variants = []
    for n in names:
        if n in PRESETS:
            variants += PRESETS[n]
        else:   # inline spec: KEY=VAL,KEY=VAL
            variants.append((n, {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in n.split(","))}))
    run(variants)
