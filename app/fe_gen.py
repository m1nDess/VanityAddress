"""Code generator for the secp256k1 field arithmetic (mod p = 2^256 - 2^32 - 977) of the GPU kernels.

The straightforward C version (`c += (u64)a[i] * b[j] + t[i + j]`) compiles to a 64-bit multiply-add
plus a 64-bit add per partial product, and every step shuffles 32-bit values in and out of register
pairs: about 470 instructions per multiplication, most of them on the integer pipe that Keccak and
SHA-512 need. Here every function is one PTX block of explicit carry chains instead: 64 widening
multiplies, then plain 32-bit adds with carry (about 245 instructions per multiplication).

All values are 8 little-endian 32-bit limbs and always fully reduced (< p). A result >= p after the
cheap reduction has probability ~2^-190; that case is detected and fixed in a cold, out-of-line path
(fe_fix), so the arithmetic is exact.
"""

C977 = 977          # 2^256 = 2^32 + 977 (mod p)


def _fn(name, n_in, lines, flag):
    """C wrapper: `void name(u32 r[8], const u32 a[8][, const u32 b[8]])` around one asm block.
    Operands: %0..%7 = result limbs, %8 = flag (set when the rare fix-up may be needed), then inputs."""
    outs = [f'"=r"(r{i})' for i in range(8)] + ['"=r"(fl)']
    ins = [f'"r"(a[{i}])' for i in range(8)]
    if n_in == 2:
        ins += [f'"r"(b[{i}])' for i in range(8)]
    body = "\n".join(f'        "{ln}"' for ln in lines)
    sig = "const u32 a[8], const u32 b[8]" if n_in == 2 else "const u32 a[8]"
    return (f"__device__ __forceinline__ void {name}(u32 r[8], {sig}) {{\n"
            f"    u32 r0, r1, r2, r3, r4, r5, r6, r7, fl;\n"
            f"    asm(\"{{\"\n{body}\n        \"}}\"\n"
            f"        : {', '.join(outs)}\n        : {', '.join(ins)});\n"
            + flag +
            "    r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3; r[4] = r4; r[5] = r5; r[6] = r6; r[7] = r7;\n"
            "}\n")


# cold path: taken when the limbs r2..r7 are all ones (the value may be >= p) or a carry is pending
_FIX = """    if (__builtin_expect((fl | ((r2 & r3 & r4 & r5 & r6 & r7) == 0xFFFFFFFFu)) != 0, 0)) {
        u32 tmp[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
        fe_fix(tmp, fl);
        r0 = tmp[0]; r1 = tmp[1]; r2 = tmp[2]; r3 = tmp[3]; r4 = tmp[4]; r5 = tmp[5]; r6 = tmp[6]; r7 = tmp[7];
    }
"""

HELPERS = r"""
// r += 2^32 + 977 when r >= p, or when `carry` says the true value is r + 2^256 (then r is tiny).
__device__ __noinline__ void fe_fix(u32 r[8], u32 carry) {
    u32 t[8];
    u32 c2 = add_pc(t, r);
    if (carry | c2) {
#pragma unroll
        for (int i = 0; i < 8; i++) r[i] = t[i];
    }
}
"""


def _chain(emit, op, dst, a, b):
    """dst[k] = a[k] op b[k] with the carry/borrow rippling through; the last one drops the flag."""
    n = len(dst)
    for k in range(n):
        ins = (f"{op}.cc.u32" if k == 0 else f"{op}c.cc.u32") if k < n - 1 else (f"{op}c.u32" if n > 1 else f"{op}.u32")
        emit(f"{ins} {dst[k]}, {a[k]}, {b[k]};")


def gen_mul(wide=True, square=False, mode=0):
    L = []
    emit = L.append
    A = [f"%{9 + i}" for i in range(8)]
    B = [f"%{17 + i}" for i in range(8)]
    t = [f"t{i}" for i in range(16)]
    pl = [f"pl{i}" for i in range(8)]
    ph = [f"ph{i}" for i in range(8)]
    emit(".reg .u32 " + ", ".join(t + pl + ph + ["z", "e", "f", "n1", "n2", "g"]) + ";")
    emit(".reg .u64 p;")
    emit("mov.u32 z, 0;")

    def products(x, ys):
        for j, y in enumerate(ys):
            if wide:
                emit(f"mul.wide.u32 p, {x}, {y}; mov.b64 {{{pl[j]}, {ph[j]}}}, p;")
            else:
                emit(f"mul.lo.u32 {pl[j]}, {x}, {y}; mul.hi.u32 {ph[j]}, {x}, {y};")

    def row_pair(x, ys, start):
        # Even and odd columns are two carry chains of disjoint 64-bit products.
        n = len(ys)
        emit(f"mov.u32 {t[start+n]}, z;")
        for parity in (0, 1):
            for j in range(parity, n, 2):
                op = "mad" if j == parity else "madc"
                lo, hi = t[start+j:start+j+2]
                cc = ".cc" if j + 1 < n else ""
                emit(f"{op}.lo.cc.u32 {lo}, {x}, {ys[j]}, {lo};")
                emit(f"madc.hi{cc}.u32 {hi}, {x}, {ys[j]}, {hi};")
            if n > 1 and (n & 1) == parity:
                emit(f"addc.u32 {t[start+n]}, {t[start+n]}, z;")

    # For a square first sum i < j only, then double the result and add the diagonal.
    # A row still ends at limb i+8, so the carry chains and reduction are shared.
    for i in range(7 if square else 8):
        j0 = i + 1 if square else 0
        n = 8 - j0
        start = i + j0
        ys = A[j0:] if square else B
        if i and mode == 2:
            row_pair(A[i], ys, start)
            continue
        products(A[i], ys)
        if i == 0:
            for j in range(n):
                emit(f"mov.u32 {t[start + j]}, {pl[j]};")
            _chain(emit, "add", t[start+1:9], t[start+1:8] + [ph[n-1]], ph[:n-1] + ["z"])
        else:
            _chain(emit, "add", t[start:i+9], t[start:i+8] + ["z"], pl[:n] + ["z"])
            _chain(emit, "add", t[start+1:i+9], t[start+1:i+9], ph[:n])
    if square:
        # Sum_{i < j} a_i a_j B^(i+j) < B^15 (B = 2^32). Keep limb 15 on doubling.
        _chain(emit, "add", t[1:], t[1:15] + ["z"], t[1:15] + ["z"])
        diag = []
        for i in range(8):
            emit(f"mul.wide.u32 p, {A[i]}, {A[i]}; mov.b64 {{{pl[i]}, {ph[i]}}}, p;")
            diag.extend((pl[i], ph[i]))
        emit(f"mov.u32 {t[0]}, {diag[0]};")
        _chain(emit, "add", t[1:], t[1:], diag[1:])
    # ---- fold the high half: H * 2^256 = H * 2^32 + H * 977
    products_977 = [t[8 + j] for j in range(8)]
    for j, y in enumerate(products_977):
        if wide:
            emit(f"mul.wide.u32 p, {y}, {C977}; mov.b64 {{{pl[j]}, {ph[j]}}}, p;")
        else:
            emit(f"mul.lo.u32 {pl[j]}, {y}, {C977}; mul.hi.u32 {ph[j]}, {y}, {C977};")
    _chain(emit, "add", t[0:8] + ["e"], t[0:8] + ["z"], pl + ["z"])            # + lo(H * 977); e = limb 8
    _chain(emit, "add", t[1:8] + ["e"], t[1:8] + ["e"], ph)                    # + hi(H * 977) << 32
    _chain(emit, "add", t[1:8] + ["e", "f"], t[1:8] + ["e", "z"], t[8:16] + ["z"])   # + H << 32; (f:e) = limbs 8, 9
    # ---- fold (f:e) < 2^33 the same way: limbs (lo(e*977), hi(e*977) + f*977 + e, f + carry)
    emit(f"mul.wide.u32 p, e, {C977}; mov.b64 {{pl0, ph0}}, p;" if wide else
         f"mul.lo.u32 pl0, e, {C977}; mul.hi.u32 ph0, e, {C977};")
    emit(f"mad.lo.u32 n1, f, {C977}, ph0;")
    emit("add.cc.u32 n1, n1, e; addc.u32 n2, f, z;")
    _chain(emit, "add", t[0:8] + ["g"], t[0:8] + ["z"], ["pl0", "n1", "n2"] + ["z"] * 6)
    for i in range(8):
        emit(f"mov.u32 %{i}, {t[i]};")
    emit("mov.u32 %8, g;")
    return _fn("fe_sqr" if square else "fe_mul", 1 if square else 2, L, _FIX)


def gen_add():
    L = []
    emit = L.append
    A = [f"%{9 + i}" for i in range(8)]
    B = [f"%{17 + i}" for i in range(8)]
    t = [f"t{i}" for i in range(8)]
    emit(".reg .u32 " + ", ".join(t + ["z", "k", "c0"]) + ";")
    emit("mov.u32 z, 0;")
    _chain(emit, "add", t + ["k"], A + ["z"], B + ["z"])                       # k = carry: the sum is t + 2^256
    emit(f"mul.lo.u32 c0, k, {C977};")
    _chain(emit, "add", t, t, ["c0", "k"] + ["z"] * 6)                         # ... = t + 2^32 + 977 (mod p)
    for i in range(8):
        emit(f"mov.u32 %{i}, {t[i]};")
    emit("mov.u32 %8, z;")
    return _fn("fe_add", 2, L, _FIX)


def gen_sub():
    L = []
    emit = L.append
    A = [f"%{9 + i}" for i in range(8)]
    B = [f"%{17 + i}" for i in range(8)]
    t = [f"t{i}" for i in range(8)]
    emit(".reg .u32 " + ", ".join(t + ["z", "m", "k", "c0"]) + ";")
    emit("mov.u32 z, 0;")
    _chain(emit, "sub", t + ["m"], A + ["z"], B + ["z"])                       # m = -borrow
    emit("neg.s32 k, m;")
    emit(f"mul.lo.u32 c0, k, {C977};")
    _chain(emit, "sub", t, t, ["c0", "k"] + ["z"] * 6)                         # + p  <=>  - (2^32 + 977)
    for i in range(8):
        emit(f"mov.u32 %{i}, {t[i]};")
    emit("mov.u32 %8, z;")
    # a, b < p: the result is already in [0, p), no fix-up needed
    return _fn("fe_sub", 2, L, "    (void)fl;\n")


def generate(wide=True):
    mul = ("#if FE_MAD == 2\n" + gen_mul(wide, mode=2) +
           "#else\n" + gen_mul(wide) + "#endif\n")
    return (HELPERS + mul + gen_add() + gen_sub() +
            "#if FE_SQR\n" + gen_mul(wide, square=True) + "#endif\n")


if __name__ == "__main__":
    print(generate())
