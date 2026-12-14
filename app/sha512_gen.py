"""Code generator for the PBKDF2 hot path: SHA-512 compression of one 64-byte message
(+ fixed padding, length 1536 bits) on top of a precomputed HMAC midstate.

Why generate code: on this GPU the integer ALU pipe (SHF/LOP3/IADD.64) is the bottleneck while the
FMA pipe idles. The generator emits every 64-bit addition and rotation explicitly and can steer a
chosen fraction of them onto the FMA pipe (IMAD-based carry chains / widening multiplies), and it
constant-folds the padding words of the message schedule.

What the measurements say (RTX 5070 Ti, microbench.py): shifts and logic run on the ALU pipe only;
a plain multiply-add (x*1 + y) runs on the FMA pipe only; the native 64-bit add and the widening /
high multiplies occupy both pipes; a plain 32-bit add may go to either. So the only profitable move
is the split add (add_x): low halves with carry-out, high halves on the multiplier.
"""

M64 = (1 << 64) - 1
K512 = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc, 0x3956c25bf348b538,
    0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118, 0xd807aa98a3030242, 0x12835b0145706fbe,
    0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2, 0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235,
    0xc19bf174cf692694, 0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5, 0x983e5152ee66dfab,
    0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4, 0xc6e00bf33da88fc2, 0xd5a79147930aa725,
    0x06ca6351e003826f, 0x142929670a0e6e70, 0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df, 0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30, 0xd192e819d6ef5218,
    0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8, 0x19a4c116b8d2d0c8, 0x1e376c085141ab53,
    0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8, 0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3, 0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b, 0xca273eceea26619c,
    0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178, 0x06f067aa72176fba, 0x0a637dc5a2c898a6,
    0x113f9804bef90dae, 0x1b710b35131c471b, 0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c, 0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817]


def _rotr(x, n):
    return ((x >> n) | (x << (64 - n))) & M64


def s0c(x):
    return _rotr(x, 1) ^ _rotr(x, 8) ^ (x >> 7)


def s1c(x):
    return _rotr(x, 19) ^ _rotr(x, 61) ^ (x >> 6)


class _Spread:
    """Deterministically picks `frac` of a sequence of events, spread evenly."""
    def __init__(self, frac):
        self.frac, self.acc = frac, 0.5

    def __call__(self):
        self.acc += self.frac
        if self.acc >= 1.0:
            self.acc -= 1.0
            return True
        return False


HELPERS = r"""
// ---- generated-code helpers: FMA-pipe arithmetic (values in __constant__ so ptxas cannot
// strength-reduce the multiplies back into ALU shifts/adds)
__constant__ u32 c_one = 1;
__constant__ u32 c_pow2[33] = {1u,2u,4u,8u,16u,32u,64u,128u,256u,512u,1024u,2048u,4096u,8192u,16384u,32768u,
    65536u,131072u,262144u,524288u,1048576u,2097152u,4194304u,8388608u,16777216u,33554432u,67108864u,
    134217728u,268435456u,536870912u,1073741824u,2147483648u,0u};

// a + b through a wide multiply-add: a.lo*1 + b carries into the high word by itself, then hi += a.hi.
// Kept for experiments (GEN_RADD / GEN_SADD); on Blackwell it is slower than add_x below, because
// IMAD.WIDE occupies the ALU pipe as well.
__device__ __forceinline__ u64 add_f(u64 a, u64 b) {
    u64 r;
    asm("{.reg .u32 al,ah,rl,rh; .reg .u64 R; mov.b64 {al,ah}, %1;"
        "mad.wide.u32 R, al, %3, %2; mov.b64 {rl,rh}, R; mad.lo.u32 rh, ah, %3, rh; mov.b64 %0, {rl,rh};}"
        : "=l"(r) : "l"(a), "l"(b), "r"(c_one));
    return r;
}
// a + b as two 32-bit halves: add with carry-out, then high half + carry on the multiplier
// (ah * 1 + bh + carry -> IMAD.X, FMA pipe only). On Blackwell the native 64-bit add (IADD.64) needs
// the ALU and the FMA pipe at the same time, and the ALU pipe is the one SHA-512 saturates with shifts
// and logic; this form frees about a third of that cost (measured: +9% on the whole PBKDF2 loop).
__device__ __forceinline__ u64 add_x(u64 a, u64 b) {
    u64 r;
    asm("{.reg .u32 al,ah,bl,bh; mov.b64 {al,ah}, %1; mov.b64 {bl,bh}, %2;"
        "add.cc.u32 al, al, bl; madc.lo.u32 ah, ah, %3, bh; mov.b64 %0, {al,ah};}"
        : "=l"(r) : "l"(a), "l"(b), "r"(c_one));
    return r;
}
// Let ptxas combine two carry chains into IADD3 + IADD3.X (if available).
__device__ __forceinline__ u64 add3_x(u64 a, u64 b, u64 c) {
    u64 r;
    asm("{.reg .u32 al,ah,bl,bh,cl,ch; mov.b64 {al,ah}, %1; mov.b64 {bl,bh}, %2; mov.b64 {cl,ch}, %3;"
        "add.cc.u32 al, al, bl; addc.u32 ah, ah, bh;"
        "add.cc.u32 al, al, cl; addc.u32 ah, ah, ch; mov.b64 %0, {al,ah};}"
        : "=l"(r) : "l"(a), "l"(b), "l"(c));
    return r;
}
// x >> n with the high half on the FMA pipe (hi32(h * 2^(32-n)) == h >> n)
__device__ __forceinline__ u64 shr64_f(u64 x, const int n) {
    u32 l, h, r;
    split64(x, l, h);
    asm("mul.hi.u32 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(c_pow2[32 - n]));
    return mk64(__funnelshift_r(l, h, n), r);
}
// rotr(x, n) with two widening multiplies by 2^(32-m) (FMA pipe)
__device__ __forceinline__ u64 rotr64_f(u64 x, const int n) {
    u32 l, h;
    split64(x, l, h);
    if (n > 32) { u32 t = l; l = h; h = t; }
    const int m = n & 31;
    u32 M = c_pow2[32 - m];
    u64 P, Q;
    asm("mul.wide.u32 %0, %1, %2;" : "=l"(P) : "r"(h), "r"(M));
    u32 p0, p1;
    split64(P, p0, p1);
    asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(Q) : "r"(l), "r"(M), "l"(mk64(p1, p0)));
    u32 q0, q1;
    split64(Q, q0, q1);
    return mk64(q1, q0);
}
"""


PRE_HELPER = r"""
// Per-seed constants of rounds 0..3 for a fixed (HMAC midstate) initial state s:
// round 0 only adds W0; rounds 1..3 start from h + K.
__device__ __forceinline__ void sha512_pre(const u64 s[8], u64 pre[5]) {
    u64 p0 = s[7] + 0x428a2f98d728ae22ULL + SHA_CH(s[4], s[5], s[6])
             + (rotr64(s[4], 14) ^ rotr64(s[4], 18) ^ rotr64(s[4], 41));
    u64 t2 = (rotr64(s[0], 28) ^ rotr64(s[0], 34) ^ rotr64(s[0], 39)) + SHA_MAJ(s[0], s[1], s[2]);
    pre[0] = s[3] + p0;
    pre[1] = p0 + t2;
    pre[2] = s[6] + 0x7137449123ef65cdULL;
    pre[3] = s[5] + 0xb5c0fbcfec4d3b2fULL;
    pre[4] = s[4] + 0xe9b5dba58189dbbcULL;
}
"""


def generate(knobs=None, name="sha512_64_gen", precompute=True):
    """Returns (CUDA source of `void name(const u64 st[8], u64 m[8])`, stats).

    knobs - fractions in 0..1 of operations moved from the ALU pipe to the FMA pipe:
      xadd: additions done as add-with-carry + multiply-add (add_x) instead of the native 64-bit add
      kadd: split the additions of 64-bit constants too (add_x)
      add3: bitmask, 1=round constants, 2=round Ch/Maj sums, 4=message schedule
      balance: add the four nonconstant schedule terms in independent pairs
      round0_only: load only pre[0:2] and add the constants for rounds 1..3 here
      radd/rrot: wide-multiply additions and rotations of the 80 rounds
      sadd/srot/sshr: wide-multiply additions, rotations and shifts of the message schedule
    Measured on Blackwell (RTX 50): xadd = 1 gives +9%; every wide-multiply form is slower, because
    IMAD.WIDE / IMAD.HI also occupy the ALU pipe.
    """
    k = {"xadd": 0.0, "radd": 0.0, "rrot": 0.0, "sadd": 0.0, "srot": 0.0, "sshr": 0.0}
    k.update(kadd=0.0, add3=0, balance=0)
    k.update(knobs or {})
    pick = {name_: _Spread(v) for name_, v in k.items()}
    out = []
    emit = out.append
    stats = {"add_f": 0, "add_x": 0, "add_n": 0, "add3_x": 0,
             "rot_f": 0, "rot_s": 0, "shr_f": 0}
    triple = int(k["add3"])

    def add3(x, y, z):
        stats["add3_x"] += 1
        return f"add3_x({x}, {y}, {z})"

    def add(x, y, where):
        if pick[where + "add"]():
            stats["add_f"] += 1
            return f"add_f({x}, {y})"
        if pick["xadd"]():
            stats["add_x"] += 1
            return f"add_x({x}, {y})"
        stats["add_n"] += 1
        return f"({x} + {y})"

    def addk(x, kv):
        kv &= M64
        if kv == 0:
            return x
        if pick["kadd"]():
            stats["add_x"] += 1
            return f"add_x({x}, 0x{kv:016x}ULL)"
        stats["add_n"] += 1
        return f"({x} + 0x{kv:016x}ULL)"

    def rot(x, n, where):
        if pick[where + "rot"]():
            stats["rot_f"] += 1
            return f"rotr64_f({x}, {n})"
        stats["rot_s"] += 1
        return f"rotr64({x}, {n})"

    def shr(x, n):
        if pick["sshr"]():
            stats["shr_f"] += 1
            return f"shr64_f({x}, {n})"
        return f"shr64({x}, {n})"

    def S0(x):
        return f"({rot(x, 28, 'r')} ^ {rot(x, 34, 'r')} ^ {rot(x, 39, 'r')})"

    def S1(x):
        return f"({rot(x, 14, 'r')} ^ {rot(x, 18, 'r')} ^ {rot(x, 41, 'r')})"

    def s0(x):
        return f"({rot(x, 1, 's')} ^ {rot(x, 8, 's')} ^ {shr(x, 7)})"

    def s1(x):
        return f"({rot(x, 19, 's')} ^ {rot(x, 61, 's')} ^ {shr(x, 6)})"

    sig = "const u64 st[8], const u64 pre[5], u64 m[8]" if precompute else "const u64 st[8], u64 m[8]"
    emit(f"__device__ __forceinline__ void {name}({sig}) {{")
    W = [("v", f"m[{i}]") for i in range(8)] + [("c", 0x8000000000000000), *[("c", 0)] * 6, ("c", 1536)]
    S = [f"st[{i}]" for i in range(8)]
    for t in range(80):
        if t >= 16:
            const = 0
            terms = []
            for fn, src in ((s1, W[t - 2]), (None, W[t - 7]), (s0, W[t - 15]), (None, W[t - 16])):
                if src[0] == "c":
                    const += (s1c if fn is s1 else s0c if fn is s0 else (lambda v: v))(src[1])
                else:
                    terms.append(fn(src[1]) if fn else src[1])
            if not terms:
                W.append(("c", const & M64))
            else:
                if triple & 4 and len(terms) >= 3:
                    terms[:3] = [add3(*terms[:3])]
                elif k["balance"] and len(terms) == 4:
                    # The 48 full schedule words (rounds 32..79) can use a
                    # depth-two addition tree without changing the carries.
                    terms = [add(terms[0], terms[1], "s"), add(terms[2], terms[3], "s")]
                expr = terms[0]
                for tm in terms[1:]:
                    expr = add(expr, tm, "s")
                expr = addk(expr, const)
                emit(f"  const u64 w{t} = {expr};")
                W.append(("v", f"w{t}"))
        a, b, c, d, e, f, g, h = S
        w = W[t]
        if precompute and t == 0:
            emit(f"  const u64 e0 = {add('pre[0]', w[1], 'r')};")
            emit(f"  const u64 a0 = {add('pre[1]', w[1], 'r')};")
            S = ["a0", a, b, c, "e0", e, f, g]
            continue
        if precompute and t <= 3 and not k.get("round0_only"):
            x = add(f"pre[{t + 1}]", w[1], "r")
        elif w[0] == "c":
            x = addk(h, K512[t] + w[1])
        elif triple & 1:
            x = add3(w[1], h, f"0x{K512[t]:016x}ULL")
        else:
            x = add(addk(w[1], K512[t]), h, "r")
        emit(f"  u64 x{t} = {x};")
        ch, maj = f"SHA_CH({e}, {f}, {g})", f"SHA_MAJ({a}, {b}, {c})"
        if triple & 2:
            emit(f"  x{t} = {add3(f'x{t}', ch, S1(e))};")
            emit(f"  const u64 e{t} = {add(d, f'x{t}', 'r')};")
            emit(f"  const u64 a{t} = {add3(f'x{t}', S0(a), maj)};")
        else:
            emit(f"  x{t} = {add(f'x{t}', ch, 'r')};")
            emit(f"  x{t} = {add(f'x{t}', S1(e), 'r')};")
            emit(f"  const u64 e{t} = {add(d, f'x{t}', 'r')};")
            emit(f"  const u64 a{t} = {add(f'x{t}', add(S0(a), maj, 'r'), 'r')};")
        S = [f"a{t}", a, b, c, f"e{t}", e, f, g]
    for i in range(8):
        emit(f"  m[{i}] = {add(f'st[{i}]', S[i], 'r')};")
    emit("}")
    return HELPERS + (PRE_HELPER if precompute else "") + "\n".join(out) + "\n", stats


if __name__ == "__main__":
    src, st = generate({"sadd": 1.0, "srot": 0.5})
    print(st)
    print(src[-1500:])
