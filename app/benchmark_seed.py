"""Pair two trusted VanitySeed app directories. The second defaults to this script's directory.

    python benchmark_seed.py ../old/app . --cases ETH1 TRON1 ETH20 ETH100 --csv test.csv --energy
    python benchmark_seed.py --kernel-control --cases ETH1 TRON1 --csv control.csv

Each sample includes the OS RNG, transfers, BIP39, BIP32, address filters and hit retrieval.
It excludes compilation, CPU re-verification of hits and storage. No wallet data is logged.
NVML optionally measures whole-device energy, including concurrent desktop activity.
The kernel control compares only the previous Blackwell settings, using today's host code on both sides.
"""
import argparse
import csv
import ctypes as C
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from uuid import UUID

CASES = {"ETH1": ("eth", 1), "TRON1": ("tron", 1), "ETH20": ("eth", 20), "ETH100": ("eth", 100),
         "TRON100": ("tron", 100), "SEED": ("eth", 0)}
CONTROL = {"PBKDF2_XOR": 0, "SEED_PTXAS_O1": 0, "GEN_BALANCE": 0, "DERIVE_FAST": 0,
           "DERIVE_MINBLOCKS": 3}


def load_app(path, device, overrides=None):
    # Keep module objects referenced by each engine, independent of the other checkout.
    sys.path.insert(0, str(path))
    try:
        import gpu_engine as g
        import patterns
        if Path(g.__file__).resolve().parent != path:
            raise RuntimeError("Unexpected engine import")
        return g.GpuEngine(device=device, options=overrides), patterns, g.cuda
    finally:
        sys.path.pop(0)
        for name in ("gpu_engine", "patterns", "crypto_ref", "sha512_gen", "fe_gen", "cuda"):
            sys.modules.pop(name, None)


def uuid_of(app):
    eng, _, cuda = app
    raw = C.create_string_buffer(16)
    if cuda._drv.cuDeviceGetUuid_v2(raw, eng.dev.dev):
        raise ValueError("CUDA UUID unavailable")
    return f"GPU-{UUID(bytes=raw.raw)}".encode()


class Energy:
    """Read the hardware energy counter only after an exact CUDA/NVML UUID match."""
    lib = None

    def __init__(self, apps, enabled):
        if not enabled:
            return
        try:
            a, b = map(uuid_of, apps)
            if a != b:
                raise ValueError("different CUDA devices")
            lib = C.WinDLL("nvml.dll") if os.name == "nt" else C.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2():
                raise ValueError("NVML unavailable")
            self.lib, self.handle = lib, C.c_void_p()
            name = C.create_string_buffer(96)
            if (lib.nvmlDeviceGetHandleByUUID(a, C.byref(self.handle))
                    or lib.nvmlDeviceGetUUID(self.handle, name, len(name)) or name.value != a):
                raise ValueError("unverified NVML device")
            if self.read() is None:
                raise ValueError("energy counter unavailable")
        except (AttributeError, OSError, ValueError) as exc:
            self.close()
            print(f"Energy disabled ({exc})", file=sys.stderr)

    def read(self):
        mj = C.c_uint64()
        if self.lib and not self.lib.nvmlDeviceGetTotalEnergyConsumption(self.handle, C.byref(mj)):
            return mj.value
        return None

    def close(self):
        if self.lib:
            self.lib.nvmlShutdown()
            self.lib = None


def measure(app, case, args, meter):
    eng, rules, _ = app
    net, naddr = CASES[case]
    value = "0123456789abcdef" if net == "eth" else "TXXXXXXXXXXXXX"
    r = rules.parse_rule({"position": "start", "value": value}, net)
    t = rules.threshold(r, 0)
    eng.dev.make_current()
    eng.set_rules([rules.pack(r, t)], rules.need_checksum([r], net),
                  rules.pack_filters([rules.prefilter(r, net, t)]))

    def run(batches):
        for i in range(batches):
            if i >= 2:
                eng.collect(i & 1)
            eng.launch(i & 1, os.urandom(eng.batch * 32), net, n=eng.batch, naddr=naddr or 1,
                       seed_only=naddr == 0)
        eng.collect(batches & 1)
        eng.collect((batches + 1) & 1)

    run(args.warmup)    # both streams drained at each boundary
    before = meter.read()
    start = perf_counter()
    run(args.batches)
    dt = perf_counter() - start
    after = meter.read()
    j = (after-before)/1000 if before is not None and after is not None and after > before else None
    n = eng.batch * args.batches
    return [eng.batch, n, n*naddr, dt, j, n/dt, n*naddr/dt, n/j if j else None, n*naddr/j if j else None]


def report(case, samples, index, unit):
    pairs = [(a[index], b[index]) for a, b in samples if a[index] and b[index]]
    if not pairs:
        return
    old, new = map(median, zip(*pairs))
    gains = [100*(b/a - 1) for a, b in pairs]
    print(f"{case:7s} {old:,.1f} -> {new:,.1f} {unit}, medians {100*(new/old-1):+.2f}%, "
          f"paired median {median(gains):+.2f}%, wins {sum(x > 0 for x in gains)}/{len(gains)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, nargs="?")
    p.add_argument("candidate", type=Path, nargs="?", default=Path(__file__).parent)
    p.add_argument("--kernel-control", action="store_true",
                   help="Compare the previous Blackwell GPU settings within this checkout")
    p.add_argument("--cases", nargs="+", type=str.upper, choices=CASES, default=list(CASES))
    p.add_argument("--csv", type=Path, required=True, help="New CSV path, existing files are preserved")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--batches", type=int, default=12)
    p.add_argument("--warmup", type=int, default=2, help="Warm-up batches before every timed interval")
    p.add_argument("--target", type=int, default=179200, help="Approximate phrases per batch")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--energy", action="store_true")
    args = p.parse_args()
    if args.kernel_control == bool(args.reference):
        p.error("Supply either the previous app directory or --kernel-control")
    paths = [path.resolve() for path in (args.reference or args.candidate, args.candidate)]
    if not all((path / "gpu_engine.py").is_file() for path in paths):
        p.error("Expected app directories containing gpu_engine.py")
    if paths[0] == paths[1] and not args.kernel_control:
        p.error("The reference and candidate must be different app directories")
    if min(args.batches, args.warmup) < 2 or min(args.target, args.rounds) < 1:
        p.error("Require >=2 warm-up and timed batches, positive target and rounds")
    if args.csv.exists():
        p.error("CSV already exists")
    apps = [load_app(paths[0], args.device, CONTROL if args.kernel_control else None),
            load_app(paths[1], args.device)]
    if args.kernel_control and apps[0][0].dev.cc[0] != 12:
        p.error("The historical settings are specific to Blackwell")
    common = math.lcm(*(eng.wave_size() for eng, _, _ in apps))
    batch = common * max(1, round(args.target / common)) if common <= 2*args.target else args.target
    for label, (eng, _, cuda) in zip(("base", "new"), apps):
        eng.alloc(batch, nsets=2)
        print(label, eng.info(), "NVRTC", cuda.nvrtc_version(), "batch", batch, flush=True)
    meter = Energy(apps, args.energy)
    try:
        with args.csv.open("x", encoding="utf-8", newline="") as out:
            w = csv.writer(out)
            w.writerow(["case", "round", "order", "version", "batch", "phrases", "addresses", "seconds",
                        "joules", "phrases_s", "addresses_s", "phrases_j", "addresses_j"])
            for case in args.cases:
                samples = []
                for i in range(args.rounds):
                    pair = [None, None]
                    for order, v in enumerate((i % 2, 1 - i % 2), 1):
                        pair[v] = measure(apps[v], case, args, meter)
                        w.writerow([case, i+1, order, ("base", "new")[v], *pair[v]])
                        out.flush()
                    samples.append(pair)
                report(case, samples, 5, "phrases/s")
                if CASES[case][1] > 1:
                    report(case, samples, 6, "addresses/s")
                report(case, samples, 7, "phrases/J")
    finally:
        meter.close()


if __name__ == "__main__":
    main()
