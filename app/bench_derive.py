"""Time the derive kernel alone (seed -> addresses -> score) for a few build options:
    python bench_derive.py [KEY=VAL,...] ...        (NADDR=n in a spec: addresses per seed, default 1 and 20)"""
import ctypes, os, sys, time
import cuda
from gpu_engine import GpuEngine


def time_derive(opts, n=1 << 19, reps=4):
    naddrs = [int(opts.pop("NADDR"))] if "NADDR" in opts else [1, 20]
    eng = GpuEngine(options=opts)
    eng.alloc(n, nsets=1)
    eng.set_rules([], False)
    s = eng.sets[0]
    s["seeds"].upload(os.urandom(64 * n))
    bd = eng.options["DERIVE_THREADS"]
    out = []
    for naddr in naddrs:
        res = {}
        for net in ("eth", "tron"):
            f = (eng.k_single if naddr == 1 else eng.k_derive)[net]
            args = [s["seeds"].arg, eng.table.arg, ctypes.c_uint32(n), ctypes.c_uint32(naddr), s["hits"].arg,
                    s["count"].arg, ctypes.c_uint32(eng.max_hits), ctypes.c_uint64(0)]
            f.launch((n + bd - 1) // bd, bd, args); eng.dev.synchronize()
            t = time.perf_counter()
            for _ in range(reps):
                f.launch((n + bd - 1) // bd, bd, args)
            eng.dev.synchronize()
            res[net] = n * reps / (time.perf_counter() - t)
        out.append(f"x{naddr}: eth {res['eth']/1e6:6.2f} tron {res['tron']/1e6:6.2f} M seeds/s "
                   f"({1e9/res['eth']:.1f} ns/seed, {res['eth']*naddr/1e6:.1f} M addr/s) "
                   f"regs {f.num_regs} local {f.local_bytes}")
    print(f"{str(opts):44s} " + " | ".join(out), flush=True)
    eng.unload_modules()


if __name__ == "__main__":
    for spec in sys.argv[1:] or [""]:
        opts = {k: int(v) for k, v in (kv.split("=") for kv in spec.split(",") if kv)}
        time_derive(opts)
