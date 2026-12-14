"""Continuous, two-stream search with disjoint windows of completed batches.

    python benchmark_sustained.py --windows 12 --batches 28 --energy --csv sustained.csv

Includes fresh OS randomness, transfers, address derivation, filtering and hit
download. No keys, seed phrases or hit details are printed or saved. The CPU
verifier and disk writes are outside this benchmark. Use an unused CSV path.
"""
import argparse
import csv
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import benchmark_seed
import cuda
import gpu_engine
import patterns


CASES = {"ETH1": ("eth", False), "TRON1": ("tron", False),
         "ETHKEY": ("eth", True), "TRONKEY": ("tron", True)}


def run(eng, meter, case, args):
    network, keys = CASES[case]
    value = "deadbeef" if network == "eth" else "TRXXXXX"
    rule = patterns.parse_rule({"position": "start", "value": value}, network)
    threshold = patterns.threshold(rule, 0)
    eng.set_rules([patterns.pack(rule, threshold)], patterns.need_checksum([rule], network),
                  patterns.pack_filters([patterns.prefilter(rule, network, threshold)]))
    if keys:
        nt = eng.key_threads()
        nb = max(1, round(args.keys / (nt * eng.keys_per_batch)))
        batch = nt * nb * eng.keys_per_batch

        def submit(si):
            eng.launch_keys(si, os.urandom(32 * nt), network, nb)
    else:
        batch = eng.batch

        def submit(si):
            eng.launch(si, os.urandom(32 * batch), network, n=batch, naddr=1)

    def series(total, interval):
        rows = []
        initial = meter.read()
        start = perf_counter()
        count = hits = 0
        submit(0)
        submit(1)
        for i in range(total):
            si = i & 1
            _, reports, n = eng.collect(si)
            if n != len(reports):
                raise RuntimeError("Hit buffer overflow")
            count += eng.sets[si]["n"]
            hits += n
            if (i + 1) % interval == 0:
                # The other stream may be in flight, but count only completions.
                # Between the first and last boundaries no queue is drained.
                stop = perf_counter()
                energy = meter.read()
                joules = ((energy - initial) / 1000 if initial is not None and energy is not None
                          and energy > initial else None)
                rows.append([case, len(rows) + 1, interval, batch, count, hits, stop - start,
                             count / (stop - start), joules, count / joules if joules else None])
                start, initial = stop, energy
                count = hits = 0
            if i + 2 < total:
                submit(si)
        return rows

    series(args.warmup, args.warmup)
    return series(args.windows * args.batches, args.batches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=CASES, type=str.upper, default=list(CASES))
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--energy", action="store_true")
    p.add_argument("--windows", type=int, default=12)
    p.add_argument("--batches", type=int, default=28)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--phrases", type=int, default=179200, help="Target per seed batch, rounded to waves")
    p.add_argument("--keys", type=int, default=550000000, help="Target per key batch, rounded to full chains")
    args = p.parse_args()
    if min(args.windows, args.phrases, args.keys) < 1 or min(args.batches, args.warmup) < 2:
        p.error("Use positive targets and windows, at least two batches per window and two for warmup")
    if len(set(args.cases)) != len(args.cases) or args.csv.exists():
        p.error("Use distinct cases and a new CSV filename")
    eng = gpu_engine.GpuEngine(args.device)
    wave = eng.wave_size()
    eng.alloc(max(1, round(args.phrases / wave)) * wave)
    meter = benchmark_seed.Energy([(eng, patterns, cuda)] * 2, args.energy)
    print(eng.info(), "NVRTC", cuda.nvrtc_version(), flush=True)
    try:
        with args.csv.open("x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["case", "window", "batches", "batch", "completed", "hits", "seconds",
                             "rate_s", "gpu_joules", "per_gpu_joule"])
            for case in args.cases:
                rows = run(eng, meter, case, args)
                writer.writerows(rows)
                out.flush()
                rates = [r[7] for r in rows]
                total = sum(r[4] for r in rows) / sum(r[6] for r in rows)
                goal = 3e9 if CASES[case][1] else 1e6
                unit = "keys/s" if CASES[case][1] else "phrases/s"
                print(f"{case} {unit} overall {total:,.0f}, median {median(rates):,.0f}, "
                      f"min {min(rates):,.0f}, max {max(rates):,.0f}, "
                      f"above {goal:,.0f} in {sum(v > goal for v in rates)}/{len(rates)} windows", flush=True)
    finally:
        meter.close()


if __name__ == "__main__":
    main()
