"""Paired GPU benchmarks. Supply a trusted reference checkout; both copies run in this process.

    python app/bench_compare.py ../reference --csv samples.csv
    python app/bench_compare.py ../reference --cases eth_prefix tron_suffix6 seed_eth_100

Full batches with fresh OS entropy, two streams, transfers and hit download. No saving of keys.
Rates are counted at batch boundaries. The test deliberately excludes re-derivation and disk I/O.
"""
import argparse
import csv
import importlib
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import bench_keys
import gpu_engine
import patterns


def load_reference(root):
    path = (root / "app").resolve()
    if not (path / "gpu_engine.py").is_file() or path == Path(__file__).resolve().parent:
        raise ValueError("Supply the root of a different reference checkout")
    names = ("gpu_engine", "patterns", "crypto_ref", "sha512_gen", "fe_gen", "cuda")
    current = {name: sys.modules.pop(name) for name in names}
    sys.path.insert(0, str(path))
    try:
        return importlib.import_module("gpu_engine"), importlib.import_module("patterns")
    finally:
        sys.path.pop(0)
        sys.modules.update(current)


CASES = {name: (net, rules, 0) for name, (net, rules) in bench_keys.CASES.items()}
for net in ("eth", "tron"):
    for n in (1, 5, 10, 20, 50, 100):
        spec = {"position": "start", "value": "0123456789abcdef" if net == "eth" else "TXXXXXXXXXXXXX"}
        CASES[f"seed_{net}_{n}"] = (net, [spec], n)
DEFAULT = ["seed_eth_1", "seed_eth_20", "seed_eth_100", "seed_tron_1", "seed_tron_100",
           "eth_prefix", "eth_8rules", "eth_any", "eth_runany", "eth_runboth", "eth_count",
           "tron_prefix", "tron_suffix6", "tron_suffix7", "tron_suffix8", "tron_runany"]


def measure(eng, parser, case, batches):
    net, specs, naddr = CASES[case]
    rules = [parser.parse_rule(s, net) for s in specs]
    thr = [parser.threshold(r, 0) for r in rules]
    filters = [parser.prefilter(r, net, t) for r, t in zip(rules, thr)]
    eng.set_rules([parser.pack(r, t) for r, t in zip(rules, thr)], parser.need_checksum(rules, net),
                  parser.pack_filters(filters))
    if naddr:
        wave = eng.wave_size()
        phrases = max(1, round(90000 / wave)) * wave
        def submit(si):
            eng.launch(si, os.urandom(32 * phrases), net, n=phrases, naddr=naddr)
    else:
        nt = eng.key_threads()
        nb = max(1, round(222000000 / (nt * eng.keys_per_batch)))
        def submit(si):
            eng.launch_keys(si, os.urandom(32 * nt), net, nb)
    # Drain both streams at each timing boundary. A queued batch may be
    # anywhere between not started and already finished on a desktop GPU.
    submit(0)
    submit(1)
    eng.collect(0)
    eng.collect(1)
    count = 0
    start = perf_counter()
    for i in range(batches):
        if i >= 2:
            eng.collect(i & 1)
        submit(i & 1)
        count += eng.sets[i & 1]["n"]
    eng.collect(batches & 1)
    eng.collect((batches + 1) & 1)
    dt = perf_counter() - start
    return count, dt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=DEFAULT)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()
    if args.rounds < 1 or args.batches < 2:
        parser.error("Use positive rounds and at least two batches")
    prior = load_reference(args.reference)
    engines = [(mod.GpuEngine(), p) for mod, p in (prior, (gpu_engine, patterns))]
    for eng, _ in engines:
        eng.alloc(max(1, round(90000 / eng.wave_size())) * eng.wave_size())
        print(eng.info(), flush=True)
    file = args.csv.open("x", encoding="utf-8", newline="") if args.csv else None
    if file:
        writer = csv.writer(file)
        writer.writerow(["case", "round", "order", "version", "addresses", "seconds", "addresses_per_second"])
    try:
        for i, case in enumerate(args.cases):
            data = [[], []]
            for j in range(args.rounds):
                for order, v in enumerate(((i+j) % 2, (i+j+1) % 2)):
                    count, dt = measure(*engines[v], case, args.batches)
                    data[v].append(count / dt)
                    if file:
                        writer.writerow([case, j+1, order+1, ("base", "new")[v], count, dt, count/dt])
                        file.flush()
            a, b = map(median, data)
            print(f"{case:18} {a:15,.0f} -> {b:15,.0f} addr/s   {100*(b/a-1):+6.2f}%", flush=True)
    finally:
        if file:
            file.close()


if __name__ == "__main__":
    main()
