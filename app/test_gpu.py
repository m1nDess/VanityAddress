"""Correctness test: GPU pipeline vs the CPU reference implementation (seeds, the addresses of several
account indexes per phrase, and the hits reported for rules in seed mode)."""
import os
import random
import struct
import sys
import time

import cuda
import crypto_ref as ref
import patterns
from gpu_engine import GpuEngine


def main(n=8192, check_seeds=512, check_addr=64, naddr=5, options=None):
    ref.self_test()
    eng = GpuEngine(options=options)
    print("GPU:", eng.info())
    eng.alloc(n, nsets=1)
    special = [bytes(32), b"\xff" * 32, b"\x7f" * 32, b"\x80" * 32]
    entropy = b"".join(special) + os.urandom(32 * (n - len(special)))
    dbg = cuda.Buffer(n * naddr * 20)
    ok = True
    for net in ("eth", "tron"):
        for na in dict.fromkeys((1, naddr)):
            eng.set_rules([], False)
            t = time.time()
            eng.launch(0, entropy, net, dbg=dbg, naddr=na)
            eng.collect(0)
            dt = time.time() - t
            seeds = eng.sets[0]["seeds"].download()
            addrs = dbg.download()
            print(f"[{net}] batch {n} x {na} addresses in {dt:.3f}s")
            idx = list(range(len(special))) + random.sample(range(len(special), n), check_seeds - len(special))
            if na == 1:
                # seeds: GPU stores big-endian words natively as u64 -> bytes per word must be byte-swapped
                bad = 0
                for i in idx:
                    gpu_seed = b"".join(struct.unpack_from("<Q", seeds, i * 64 + 8 * k)[0].to_bytes(8, "big") for k in range(8))
                    mn = ref.entropy_to_mnemonic(entropy[i * 32:(i + 1) * 32])
                    if gpu_seed != ref.mnemonic_to_seed(mn):
                        bad += 1
                        if bad < 4:
                            print("  SEED MISMATCH", i)
                print(f"  seeds checked {len(idx)}, mismatches {bad}")
                ok &= bad == 0
            bad = 0
            picks = [(i, j) for i in idx[:4] for j in range(na)]
            picks += [(i, random.randrange(na)) for i in idx[4:check_addr]]
            for i, j in picks:
                w = ref.wallet_from_entropy(entropy[i * 32:(i + 1) * 32], net, j)
                a20 = addrs[(i * na + j) * 20:(i * na + j + 1) * 20]
                exp = ref.eth_address(a20) if net == "eth" else ref.tron_address(a20)
                if exp != w["address"]:
                    bad += 1
                    if bad < 4:
                        print("  ADDR MISMATCH", i, j, w["address"], exp)
            print(f"  addresses checked {len(picks)}, mismatches {bad}")
            ok &= bad == 0
            # The single-address kernel has its own reporting path.
            ok &= check_rules(eng, net, entropy, n, na, dbg)
    print("ALL OK" if ok else "FAILED")
    return ok


def check_rules(eng, net, entropy, n, naddr, dbg):
    """Rules in seed mode: the hits the GPU reports must be exactly the ones the CPU finds among the
    addresses of the batch. The rules are cut from addresses of the batch itself (among them TRON
    endings of 7+ characters, which go through the modular test), so each has at least one match."""
    eng.set_rules([], False)
    eng.launch(0, entropy, net, dbg=dbg, naddr=naddr)
    eng.collect(0)
    raw = dbg.download()
    a20s = [raw[i * 20:(i + 1) * 20] for i in range(n * naddr)]
    texts = ["0x" + a.hex() for a in a20s] if net == "eth" else [ref.tron_address(a) for a in a20s]
    t = random.sample(texts, 6)
    if net == "eth":
        specs = [{"type": "pattern", "value": t[0][2:7], "position": "start"},
                 {"type": "pattern", "value": t[1][-5:], "position": "end"},
                 {"type": "pattern", "value": t[2][2:5] + "?" + t[2][6:8], "position": "start"},
                 {"type": "run", "value": t[3][2:4] + t[3][5], "position": "start", "min": 4},      # a character set
                 {"type": "count", "value": "8b", "min": 12},
                 {"type": "run", "position": "start", "min": 3}]
    else:
        specs = [{"type": "pattern", "value": t[0][-7:], "position": "end"},
                 {"type": "pattern", "value": t[1][-8:], "position": "end"},
                 {"type": "pattern", "value": "?" + t[2][-10:], "position": "end", "min": 8},
                 {"type": "pattern", "value": t[3][:4], "position": "start"},
                 {"type": "run", "value": t[4][1:3] + "XY", "position": "start", "min": 2},          # a character set
                 {"type": "run", "position": "start", "min": 2}]     # (nothing unfilterable: keeps the ending test on)
    rules = [patterns.parse_rule(s, net) for s in specs]
    thr = [patterns.threshold(r, 0) for r in rules]
    flt = patterns.pack_filters([patterns.prefilter(r, net, x) for r, x in zip(rules, thr)])
    eng.set_rules([patterns.pack(r, x) for r, x in zip(rules, thr)], patterns.need_checksum(rules, net), flt)
    eng.launch(0, entropy, net, naddr=naddr)
    _, hits, cnt = eng.collect(0)
    got = {(g, ri, sc, idx) for g, ri, sc, idx in hits}
    exp = set()
    for i, text in enumerate(texts):
        for ri, r in enumerate(rules):
            sc = patterns.score(r, text, net)[0]
            if sc and sc >= thr[ri]:
                exp.add((i // naddr, ri, sc, i % naddr))
    good = got == exp and cnt == len(hits) and all(any(h[1] == ri for h in exp) for ri in range(4))
    print(f"  rules: gpu {len(got)} hits, cpu {len(exp)}, per rule {[sum(1 for h in exp if h[1] == ri) for ri in range(len(rules))]}, "
          f"ending test {'on' if flt['tmod'] else 'off'}: {'ok' if good else 'MISMATCH'}")
    if not good:
        print("   only gpu:", sorted(got - exp)[:5], " only cpu:", sorted(exp - got)[:5])
    return good


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
