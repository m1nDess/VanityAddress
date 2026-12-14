"""Benchmark private-key mode (one stream, kernel only) for different kinds of rules:

    python bench_keys.py                       the two headline cases
    python bench_keys.py all                   every case below
    python bench_keys.py eth_any tron_suffix   chosen cases
    python bench_keys.py --opts KEY_BATCH=256,KEY_PROFILE=1 eth_prefix    with build options
"""
import os
import sys
import time

import patterns
from gpu_engine import GpuEngine

CASES = {
    "eth_prefix": ("eth", [{"type": "pattern", "value": "deadbeef", "position": "start"}]),
    "eth_suffix": ("eth", [{"type": "pattern", "value": "deadbeef", "position": "end"}]),
    "eth_cased": ("eth", [{"type": "pattern", "value": "DeadBe", "position": "start", "case_sensitive": True}]),
    "eth_8rules": ("eth", [{"type": "pattern", "value": f"{k:x}eadbeef", "position": "start"} for k in range(8)]),
    "eth_runstart": ("eth", [{"type": "run", "position": "start", "min": 9}]),
    "eth_runboth": ("eth", [{"type": "run", "position": "both", "min": 10}]),
    "eth_runany": ("eth", [{"type": "run", "position": "any", "min": 10}]),
    "eth_any": ("eth", [{"type": "pattern", "value": "deadbeef00", "position": "any"}]),
    "eth_count": ("eth", [{"type": "count", "class": "digits", "min": 38}]),
    "tron_prefix": ("tron", [{"type": "pattern", "value": "TRXXXXX", "position": "start"}]),
    "tron_nocase": ("tron", [{"type": "pattern", "value": "Tronxx", "position": "start", "case_sensitive": False}]),
    "tron_runstart": ("tron", [{"type": "run", "position": "start", "min": 7}]),
    "tron_suffix6": ("tron", [{"type": "pattern", "value": "XXXXXX", "position": "end"}]),     # ~11% pass
    "tron_suffix7": ("tron", [{"type": "pattern", "value": "XXXXXXX", "position": "end"}]),
    "tron_suffix8": ("tron", [{"type": "pattern", "value": "XXXXXXXX", "position": "end"}]),
    "tron_suffix_x4": ("tron", [{"type": "pattern", "value": v, "position": "end"}
                                for v in ("AAAAAAAA", "TRoN1234", "zzzzzzzzz", "Lucky777")]),
    "tron_runend": ("tron", [{"type": "run", "position": "end", "min": 8}]),                  # any char: 58 endings
    "tron_both": ("tron", [{"type": "pattern", "value": "TRXXXXX", "position": "start"},
                           {"type": "pattern", "value": "XXXXXXXX", "position": "end"}]),
    "tron_runany": ("tron", [{"type": "run", "position": "any", "min": 8}]),
}
DEFAULT = ["eth_prefix", "tron_prefix"]


def bench(eng, net, specs, seconds=2.5):
    rules = [patterns.parse_rule(s, net) for s in specs]
    thr = [patterns.threshold(r, 0) for r in rules]
    pfs = [patterns.prefilter(r, net, t) for r, t in zip(rules, thr)]
    eng.set_rules([patterns.pack(r, t) for r, t in zip(rules, thr)], patterns.need_checksum(rules, net),
                  patterns.pack_filters(pfs))
    base = os.urandom(32 * eng.key_threads())
    nb, dt = 1, 0.0
    eng.launch_keys(0, base, net, nb); eng.collect(0)
    limit = eng.key_batch_limit(len(rules))
    while dt < 0.25 and nb < limit:   # size one launch to ~0.25 s
        nb = min(nb * 2, limit)
        t = time.perf_counter(); eng.launch_keys(0, base, net, nb); eng.collect(0); dt = time.perf_counter() - t
    n = 0
    t = time.perf_counter()
    while time.perf_counter() - t < seconds:
        eng.launch_keys(0, base, net, nb)
        eng.collect(0)
        n += eng.sets[0]["n"]
    return n / (time.perf_counter() - t)


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    if args[:1] == ["--opts"]:
        opts = {k: int(v) for k, v in (kv.split("=") for kv in args[1].split(",") if kv)}
        args = args[2:]
    names = list(CASES) if args == ["all"] else (args or DEFAULT)
    eng = GpuEngine(options=opts)
    eng.alloc(1024, nsets=1)
    k = eng.k_key["eth"]
    print(f"options {opts}  regs {k.num_regs} local {k.local_bytes} threads {eng.key_threads()} "
          f"x {eng.keys_per_batch} keys per batch", flush=True)
    for name in names:
        net, specs = CASES[name]
        print(f"  {name:14s} {bench(eng, net, specs) / 1e6:9.1f} M keys/s", flush=True)
