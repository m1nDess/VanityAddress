"""Exhaustive scoring test: every (address, rule) hit reported by the GPU (through the level-0 maps, the
TRON ending test and the prefilters) must equal the set computed on the CPU from the same addresses
without any filter. Rules for TRON endings are built from addresses of the run itself, so that the
filter has real matches to let through."""
import os
import random
import sys

import cuda
import crypto_ref as ref
import patterns
from gpu_engine import GpuEngine

# (rule spec, best score so far or None); every group is one run with all its rules active
GROUPS = {
    "eth": [
        [   # selective rules only: the level-0 maps really filter
            ({"type": "pattern", "value": "a?c", "position": "start", "min": 3}, None),
            ({"type": "pattern", "value": "00", "position": "end"}, None),
            ({"type": "run", "position": "start", "min": 3}, None),
            ({"type": "run", "value": "7", "position": "end", "min": 2}, None),
            ({"type": "pattern", "value": "Ab", "position": "start", "case_sensitive": True}, None),
            ({"type": "run", "position": "end", "min": 3}, None),
            ({"type": "pattern", "value": "?e?d", "position": "end"}, None),
            ({"type": "pattern", "value": "0x1?3", "position": "start"}, None),
        ],
        [   # with rules that cannot be prefiltered
            ({"type": "pattern", "value": "a?c", "position": "start", "min": 3}, None),
            ({"type": "pattern", "value": "00", "position": "end"}, None),
            ({"type": "pattern", "value": "beef", "position": "any"}, None),
            ({"type": "run", "position": "start", "min": 3}, None),
            ({"type": "run", "value": "7", "position": "end", "min": 2}, None),
            ({"type": "run", "position": "any", "min": 4}, None),
            ({"type": "count", "class": "digits", "min": 31}, None),
            ({"type": "pattern", "value": "Ab", "position": "start", "case_sensitive": True}, None),
        ],
        [   # masks that do not touch the first / last 16 bits, and a both-ends run
            ({"type": "pattern", "value": "????1", "position": "start"}, None),
            ({"type": "pattern", "value": "f????", "position": "end"}, None),
            ({"type": "run", "position": "both", "min": 3}, None),
        ],
        [   # runs of a character set at the start / end: filtered by the maps and the digit-set prefilter
            ({"type": "run", "value": "8b", "position": "start", "min": 3}, None),
            ({"type": "run", "value": "0f", "position": "end", "min": 3}, None),
            ({"type": "run", "value": "aB4", "position": "start", "min": 3, "case_sensitive": True}, None),
            ({"type": "run", "value": "c, d e", "position": "end", "min": 5, "mode": "improve"}, 5),   # needs >= 6
            ({"type": "run", "value": "12345", "position": "start", "min": 5}, None),
        ],
        [   # character sets where nothing can be filtered
            ({"type": "run", "value": "8b", "position": "any", "min": 4}, None),
            ({"type": "run", "value": "123", "position": "both", "min": 4}, None),
            ({"type": "count", "value": "8b", "min": 10}, None),
            ({"type": "count", "value": "aBc1", "min": 9, "case_sensitive": True}, None),
            ({"type": "run", "value": "Ab9", "position": "any", "min": 3, "case_sensitive": True}, None),
            ({"type": "count", "value": "0123456789abcde", "min": 39}, None),
        ],
    ],
    "tron": [
        [
            ({"type": "pattern", "value": "TR", "position": "start"}, None),
            ({"type": "pattern", "value": "tq?", "position": "start", "case_sensitive": False, "min": 2}, None),
            ({"type": "run", "value": "L", "position": "start", "min": 2}, None),
            ({"type": "run", "value": "Q", "position": "start", "mode": "improve"}, 33),  # threshold 34 > body -> never
            ({"type": "pattern", "value": "TQQQQQQQQ", "position": "start", "mode": "improve"}, 8),  # a pattern has no modes: >= 8
            ({"type": "pattern", "value": "TXy", "position": "start"}, None),
        ],
        [
            ({"type": "pattern", "value": "TR", "position": "start"}, None),
            ({"type": "pattern", "value": "tq?", "position": "start", "case_sensitive": False, "min": 2}, None),
            ({"type": "run", "position": "start", "min": 2}, None),
            ({"type": "run", "value": "L", "position": "start", "min": 2}, None),
            ({"type": "pattern", "value": "xy", "position": "end"}, None),
            ({"type": "pattern", "value": "Tz", "position": "any"}, None),
            ({"type": "run", "position": "any", "min": 3}, None),
            ({"type": "run", "value": "Q", "position": "start", "mode": "improve"}, 33),
        ],
        [   # runs of a character set at the start: ranges of all prefixes over the set
            ({"type": "run", "value": "XY", "position": "start", "min": 2}, None),
            ({"type": "run", "value": "ab", "position": "start", "min": 2, "case_sensitive": False}, None),
            ({"type": "run", "value": "RSTUVW", "position": "start", "min": 3}, None),
        ],
        [   # character sets where nothing can be filtered
            ({"type": "run", "value": "XY", "position": "end", "min": 2}, None),
            ({"type": "run", "value": "XYZ", "position": "any", "min": 3}, None),
            ({"type": "run", "value": "abc", "position": "both", "min": 3, "case_sensitive": False}, None),
            ({"type": "count", "value": "XY", "min": 5}, None),
            ({"type": "count", "value": "xyz", "min": 7, "case_sensitive": False}, None),
        ],
    ],
}


def tron_ending_groups(addr20s, rnd):
    """Rule groups whose endings are taken from addresses of the run, so each has known matches."""
    a = [ref.tron_address(x) for x in rnd.sample(addr20s, 400)]
    few_cases = next(s for s in a if sum(c.isdigit() or c in "ilo" for c in s[-7:]) >= 3)   # <= 16 case variants
    return [
        [   # the modular test at work: endings of 7..10 characters, one of them next to a prefix rule
            ({"type": "pattern", "value": a[0][-7:], "position": "end"}, None),
            ({"type": "pattern", "value": a[1][-8:], "position": "end"}, None),
            ({"type": "pattern", "value": "zz" + a[2][-9:], "position": "end", "min": 7}, None),   # only 7 required
            ({"type": "pattern", "value": "?" + a[3][-8:], "position": "end"}, None),
            ({"type": "pattern", "value": few_cases[-7:], "position": "end", "case_sensitive": False}, None),
            ({"type": "pattern", "value": a[4][:3], "position": "start"}, None),
            ({"type": "pattern", "value": a[5][-10:], "position": "end"}, None),
            ({"type": "pattern", "value": a[6][-12:], "position": "end", "min": 9}, None),  # 9 of the 12 characters
        ],
        [   # runs at the end: 58 possible endings for "any character"
            ({"type": "run", "position": "end", "min": 7}, None),
            ({"type": "run", "value": a[7][-1], "position": "end", "min": 8}, None),
            ({"type": "pattern", "value": a[8][-7:], "position": "end"}, None),
        ],
        [   # a 2-character ending cannot be filtered: the test must switch itself off
            ({"type": "pattern", "value": a[9][-7:], "position": "end"}, None),
            ({"type": "pattern", "value": a[10][-2:], "position": "end"}, None),
        ],
    ]


def main(nthreads=12, nbatch=1):
    eng = GpuEngine(max_hits=1 << 18)
    eng.alloc(1024, nsets=1)
    per = nbatch * eng.keys_per_batch
    dbg = cuda.Buffer(nthreads * per * 20)
    rnd = random.Random()
    ok = True
    for net, groups in GROUPS.items():
        base = os.urandom(32 * nthreads)     # the same keys for every group of the network
        eng.set_rules([], False)
        eng.launch_keys(0, base, net, nbatch, dbg=dbg)
        eng.collect(0)
        raw = dbg.download()
        addr20s = [raw[i * 20:(i + 1) * 20] for i in range(nthreads * per)]
        texts = ["0x" + a.hex() for a in addr20s] if net == "eth" else [ref.tron_address(a) for a in addr20s]
        if net == "tron":
            groups = groups + tron_ending_groups(addr20s, rnd)
        for gi, specs in enumerate(groups):
            rules = [patterns.parse_rule(s, net) for s, _ in specs]
            thr = [patterns.threshold(r, best or 0) for r, (_, best) in zip(rules, specs)]
            pfs = [patterns.prefilter(r, net, t) for r, t in zip(rules, thr)]
            flt = patterns.pack_filters(pfs)
            eng.set_rules([patterns.pack(r, t) for r, t in zip(rules, thr)], patterns.need_checksum(rules, net), flt)
            eng.launch_keys(0, base, net, nbatch, dbg=dbg)
            _, hits, cnt = eng.collect(0)
            got = {(g, ri, sc, code) for g, ri, sc, code in hits}
            ok &= dbg.download() == raw      # the same keys again
            exp = set()
            passed = filtered_hits = 0
            for i, a20 in enumerate(addr20s):
                l0 = patterns.filters_pass(flt, a20)
                passed += l0
                low = texts[i]
                cased = None if net == "eth" else low
                for ri, r in enumerate(rules):
                    if net == "eth" and not r["icase"]:
                        if patterns.score(dict(r, icase=True, value=r["value"].lower()), low, net)[0] < thr[ri]:
                            continue
                        cased = cased or ref.eth_address(a20)
                        sc = patterns.score(r, cased, net)[0]
                    else:
                        sc = patterns.score(r, low, net)[0]
                    if sc and sc >= thr[ri]:
                        exp.add((i // per, ri, sc, i % per))
                        filtered_hits += not l0
            per_rule = [sum(1 for h in exp if h[1] == ri) for ri in range(len(rules))]
            print(f"[{net} #{gi}] gpu {len(got)} (count {cnt}) cpu {len(exp)}  per rule {per_rule}  "
                  f"prefilters {[p[0] for p in pfs]}  ending test {'on' if flt['tmod'] else 'off'}  "
                  f"passed on {100 * passed / (nthreads * per):.3f}%")
            if got != exp or filtered_hits or cnt != len(hits):
                ok = False
                print("   only gpu:", sorted(got - exp)[:5], " only cpu:", sorted(exp - got)[:5],
                      " hits lost by the CPU mirror of the filters:", filtered_hits)
    print("ALL OK" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
