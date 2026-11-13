"""Dev tool: measure per-SM throughput (lane-ops/clock) of the integer instructions SHA-512 is built
from, alone and in pairs, to find out which execution pipes they share on this GPU."""
import ctypes
import struct

import cuda

OPS = {
    # name: (vars type, statement using x (dst/src chain) and y (other chain), extra decls)
    "SHF":       ("u32", 'asm volatile("shf.r.wrap.b32 %0, %0, %1, 5;" : "+r"(x) : "r"(y));'),
    "LOP3":      ("u32", 'asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(x) : "r"(y), "r"(m1));'),
    "IADD3":     ("u32", 'asm volatile("add.u32 %0, %0, %1;" : "+r"(x) : "r"(y));'),
    "IADD64":    ("u64", 'asm volatile("add.u64 %0, %0, %1;" : "+l"(x) : "l"(y));'),
    "IMAD":      ("u32", 'asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(x) : "r"(m1), "r"(y));'),
    "IMAD.HI":   ("u32", 'asm volatile("mad.hi.u32 %0, %0, %1, %2;" : "+r"(x) : "r"(m1), "r"(y));'),
    "IMAD.WIDE": ("u64", 'asm volatile("mad.wide.u32 %0, %1, %2, %0;" : "+l"(x) : "r"((u32)y), "r"(m1));'),
    "PRMT":      ("u32", 'asm volatile("prmt.b32 %0, %0, %1, 0x4321;" : "+r"(x) : "r"(y));'),
    # 64-bit add as a 32-bit multiply-add carry chain (x*1 + y)
    "ADD64.MADCC": ("u64", 'asm volatile("{.reg .u32 a,b,c,d; mov.b64 {a,b}, %0; mov.b64 {c,d}, %1; '
                           'mad.lo.cc.u32 a, a, %2, c; madc.lo.u32 b, b, %2, d; mov.b64 %0, {a,b};}" '
                           ': "+l"(x) : "l"(y), "r"(m1));'),
    # 64-bit add as widening multiply-add (carry handled inside the wide product) + 32-bit madd for hi
    "ADD64.WIDE": ("u64", 'asm volatile("{.reg .u32 a,b,c,d; .reg .u64 R; mov.b64 {a,b}, %1; '
                          'mad.wide.u32 R, a, %2, %0; mov.b64 {c,d}, R; mad.lo.u32 d, b, %2, d; mov.b64 %0, {c,d};}" '
                          ': "+l"(x) : "l"(y), "r"(m1));'),
    # x = x + y + m1 (3-operand 64-bit add as one carry chain -> hopefully IADD3 + IADD3.X)
    "ADD3.64": ("u64", 'asm volatile("{.reg .u32 a,b,c,d; mov.b64 {a,b}, %0; mov.b64 {c,d}, %1; '
                       'add.cc.u32 a, a, c; addc.u32 b, b, d; add.cc.u32 a, a, %2; addc.u32 b, b, %2; mov.b64 %0, {a,b};}" '
                       ': "+l"(x) : "l"(y), "r"(m1));'),
    "2xIADD64": ("u64", 'asm volatile("add.u64 %0, %0, %1;" : "+l"(x) : "l"(y)); '
                        'asm volatile("add.u64 %0, %0, %1;" : "+l"(x) : "l"((u64)m1 * 3));'),
    "ADD64.ADDCC":("u64",'asm volatile("{.reg .u32 a,b,c,d; mov.b64 {a,b}, %0; mov.b64 {c,d}, %1; '
                           'add.cc.u32 a, a, c; addc.u32 b, b, d; mov.b64 %0, {a,b};}" : "+l"(x) : "l"(y));'),
    # 64-bit rotate via two widening multiplies by 2^(32-n) (second one adds the swapped first product)
    "ROT.WIDE":  ("u64", 'asm volatile("{.reg .u32 l,h,p,q; .reg .u64 P,Q; mov.b64 {l,h}, %0; '
                         'mul.wide.u32 P, h, %1; mov.b64 {p,q}, P; mov.b64 Q, {q,p}; mad.wide.u32 Q, l, %1, Q; '
                         'mov.b64 {p,q}, Q; mov.b64 %0, {q,p};}" : "+l"(x) : "r"(m1));'),
    "ROT.SHF":   ("u64", 'asm volatile("{.reg .u32 l,h,a,b; mov.b64 {l,h}, %0; shf.r.wrap.b32 a, l, h, 5; '
                         'shf.r.wrap.b32 b, h, l, 5; mov.b64 %0, {a,b};}" : "+l"(x));'),
}


def kernel_src(name, ops):
    """ops: list of op names executed in an interleaved round-robin on independent chains."""
    lines = ["typedef unsigned u32; typedef unsigned long long u64;",
             f'extern "C" __global__ void k(u32 *out, u32 iters, u32 m1) {{']
    chains = 8
    for oi, op in enumerate(ops):
        ty = OPS[op][0]
        for c in range(chains):
            lines.append(f"  {ty} v{oi}_{c} = threadIdx.x * {c + 3} + {oi * 17 + c};")
    lines.append("  long long t0 = clock64();")
    lines.append("  for (u32 i = 0; i < iters; i++) {")
    lines.append("#pragma unroll")
    lines.append("    for (int r = 0; r < 8; r++) {")
    for c in range(chains):
        for oi, op in enumerate(ops):
            stmt = OPS[op][1].replace("(x)", f"(v{oi}_{c})").replace("(y)", f"(v{oi}_{(c + 1) % chains})")
            stmt = stmt.replace("((u32)y)", f"((u32)v{oi}_{(c + 1) % chains})")
            lines.append("      " + stmt)
    lines.append("    }")
    lines.append("  }")
    lines.append("  long long t1 = clock64();")
    acc = " ^ ".join(f"(u32)v{oi}_{c}" for oi in range(len(ops)) for c in range(chains))
    lines.append(f"  out[blockIdx.x * blockDim.x + threadIdx.x] = {acc};")
    lines.append("  if (threadIdx.x == 0) out[gridDim.x * blockDim.x + blockIdx.x] = (u32)(t1 - t0);")
    lines.append("}")
    return "\n".join(lines)


def run(dev, ops, iters=2000, block=1024):
    src = kernel_src("k", ops)
    cubin, _ = cuda.compile_cubin(src, dev.arch)
    mod = cuda.Module(cubin)
    f = mod.function("k")
    blocks = dev.sm_count
    out = cuda.Buffer((blocks * block + blocks) * 4)
    args = [out.arg, ctypes.c_uint32(iters), ctypes.c_uint32(0x9E3779B1)]
    f.launch(blocks, block, args); dev.synchronize()
    f.launch(blocks, block, args); dev.synchronize()
    raw = out.download()
    cycles = struct.unpack_from(f"<{blocks}I", raw, blocks * block * 4)
    cyc = sum(cycles) / len(cycles)
    lane_ops = iters * 8 * 8 * len(ops) * block      # per SM (one block per SM)
    mod.unload()
    return lane_ops / cyc


if __name__ == "__main__":
    import sys
    dev = cuda.Device(0)
    if len(sys.argv) > 1:
        for spec in sys.argv[1:]:
            print(f"  {spec:28s} {run(dev, spec.split('+')):7.1f}")
        sys.exit()
    print(f"{dev.name}: lane-ops per SM per clock (128 = one warp-instruction per clock on each of 4 schedulers)")
    singles = ["SHF", "LOP3", "IADD3", "IADD64", "IMAD", "IMAD.HI", "IMAD.WIDE", "PRMT"]
    for op in singles:
        print(f"  {op:22s} {run(dev, [op]):7.1f}")
    pairs = [("SHF", "IMAD"), ("SHF", "IADD64"), ("LOP3", "IMAD"), ("IADD64", "IMAD"), ("SHF", "LOP3"),
             ("SHF", "IMAD.HI"), ("IADD64", "IMAD.WIDE"), ("SHF", "IMAD.WIDE"), ("SHF", "PRMT")]
    for p in pairs:
        print(f"  {'+'.join(p):22s} {run(dev, list(p)):7.1f}")
