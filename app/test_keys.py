"""Correctness test for private-key mode: GPU addresses vs the CPU reference at random chain points
(all six endomorphism / negation variants of a point are covered)."""
import os
import random
import sys

import cuda
import crypto_ref as ref
from gpu_engine import GpuEngine, KEY_VARIANTS


def main(nthreads=256, nbatch=2, samples=96, options=None):
    ref.self_test()
    eng = GpuEngine(options=options)
    print("GPU:", eng.info())
    eng.alloc(1024, nsets=1)
    eng.set_rules([], False)
    nthreads = min(nthreads, eng.key_threads())
    span = eng.key_span
    per = nbatch * eng.keys_per_batch          # codes per thread
    dbg = cuda.Buffer(nthreads * per * 20)
    ok = True
    for net in ("eth", "tron"):
        base = os.urandom(32 * nthreads)
        eng.launch_keys(0, base, net, nbatch, dbg=dbg)
        eng.collect(0)
        out = dbg.download()
        H = eng.options["KEY_BATCH"]
        offs = [0, H - 1, H, H + 1, span - 1, span, span + H, nbatch * span - 1]
        picks = [(g, o * KEY_VARIANTS + v) for g in (0, nthreads - 1) for o in offs for v in range(KEY_VARIANTS)]
        picks += [(random.randrange(nthreads), random.randrange(per)) for _ in range(samples)]
        bad = 0
        for gid, code in picks:
            k = eng.key_of(base, gid, code)
            a20 = out[(gid * per + code) * 20:(gid * per + code + 1) * 20]
            got = ref.eth_address(a20) if net == "eth" else ref.tron_address(a20)
            exp = ref.wallet_from_privkey(k, net)["address"]
            if got != exp:
                bad += 1
                if bad < 4:
                    print("  MISMATCH", gid, divmod(code, KEY_VARIANTS), got, exp)
        # every address of the run must be distinct (no point or variant visited twice)
        uniq = len({out[i * 20:(i + 1) * 20] for i in range(min(nthreads, 16) * per)})
        dup = min(nthreads, 16) * per - uniq
        print(f"[{net}] {nthreads} threads x {per} keys, checked {len(picks)}, mismatches {bad}, duplicates {dup}")
        ok &= bad == 0 and dup == 0
    print("ALL OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
