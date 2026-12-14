"""Dev tool: disassemble the PBKDF2 kernel and print the instruction mix of its hot loop.

Needs the dev-only pip package nvidia-cuda-cuobjdump. Usage: python sass_stats.py [KEY=VAL ...]
"""
import collections
import tempfile
import glob
import os
import re
import subprocess
import sys

import cuda
from gpu_engine import build_source, default_options, seed_compile_options


def sass(options, func="bip39_seed"):
    dev = cuda.Device(0)
    opts = default_options(dev.cc[0], options)
    flags = seed_compile_options(opts) if func == "bip39_seed" else ()
    part = ("seed" if flags else "addresses") if seed_compile_options(opts) else "all"
    cubin, _ = cuda.compile_cubin(build_source(opts, part), dev.arch, flags)
    # Windows CreateProcess fails with long paths/cwd, so run from the tool's own (short) folder.
    exe = os.environ.get("CUOBJDUMP") or os.path.normpath(glob.glob(os.path.join(os.path.dirname(cuda._nvrtc_path), "..", "cuobjdump.exe"))[0])
    with tempfile.TemporaryDirectory() as wd:
        with open(os.path.join(wd, "dump.cubin"), "wb") as file:
            file.write(cubin)
        return subprocess.run([exe, "-sass", "-fun", func, "dump.cubin"], capture_output=True,
                              text=True, cwd=wd, check=True).stdout


def loop_mix(text):
    lines = []
    for ln in text.splitlines():
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", ln)
        if m:
            lines.append((int(m.group(1), 16), m.group(2).strip()))
    # biggest backward branch = hot loop
    best = None
    for addr, ins in lines:
        m = re.search(r"BRA\s+(?:`\(\.L_x_\d+\)|0x([0-9a-f]+))", ins)
        t = re.search(r"0x([0-9a-f]+)", ins) if "BRA" in ins else None
        if t:
            tgt = int(t.group(1), 16)
            if tgt < addr and (best is None or addr - tgt > best[1] - best[0]):
                best = (tgt, addr)
    body = [ins for a, ins in lines if best and best[0] <= a <= best[1]]
    mix = collections.Counter()
    for ins in body:
        op = re.sub(r"^@!?U?P\w+\s+", "", ins).split()[0]
        mix[op] += 1
    return len(body), mix


if __name__ == "__main__":
    opts = {k: (float(v) if "." in v else int(v)) for k, v in (kv.split("=") for kv in sys.argv[1:])}
    n, mix = loop_mix(sass(opts))
    print(f"hot loop: {n} static instructions (one or two SHA-512 compressions per loop)")
    for op, c in mix.most_common(25):
        print(f"  {op:22s} {c:6d}")
