// secp256k1 field arithmetic. Field elements: 8 x u32 little-endian limbs, always fully reduced.
// p = 2^256 - 0x1000003D1.
// fe_add / fe_sub / fe_mul come from fe_gen.py (explicit carry chains) when FE_ASM is set; the plain C
// versions below are the reference they were checked against.

__device__ __forceinline__ void fe_copy(u32 r[8], const u32 a[8]) {
#pragma unroll
    for (int i = 0; i < 8; i++) r[i] = a[i];
}

// r = s + 0x1000003D1 (mod 2^256); returns carry out
__device__ __forceinline__ u32 add_pc(u32 r[8], const u32 s[8]) {
    u64 d = (u64)s[0] + 0x3D1u; r[0] = (u32)d; d >>= 32;
    d += (u64)s[1] + 1u; r[1] = (u32)d; d >>= 32;
#pragma unroll
    for (int i = 2; i < 8; i++) { d += s[i]; r[i] = (u32)d; d >>= 32; }
    return (u32)d;
}

#if !FE_ASM
__device__ __forceinline__ void fe_add(u32 r[8], const u32 a[8], const u32 b[8]) {
    u32 s[8], t[8];
    u64 c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { c += (u64)a[i] + b[i]; s[i] = (u32)c; c >>= 32; }
    u32 c2 = add_pc(t, s);
    bool use_t = (c | c2) != 0;
#pragma unroll
    for (int i = 0; i < 8; i++) r[i] = use_t ? t[i] : s[i];
}

__device__ __forceinline__ void fe_sub(u32 r[8], const u32 a[8], const u32 b[8]) {
    u32 s[8];
    u32 bw = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 d = (u64)a[i] - b[i] - bw;
        s[i] = (u32)d;
        bw = (u32)(d >> 63);
    }
    if (bw) {  // s += p  <=>  s -= 0x1000003D1 (mod 2^256)
        u64 d = (u64)s[0] - 0x3D1u; s[0] = (u32)d; u32 b2 = (u32)(d >> 63);
        d = (u64)s[1] - 1u - b2; s[1] = (u32)d; b2 = (u32)(d >> 63);
#pragma unroll
        for (int i = 2; i < 8; i++) { d = (u64)s[i] - b2; s[i] = (u32)d; b2 = (u32)(d >> 63); }
    }
    fe_copy(r, s);
}

__device__ __forceinline__ void fe_mul(u32 r[8], const u32 a[8], const u32 b[8]) {
    u32 t[16];
#pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 c = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            c += (u64)a[i] * b[j] + t[i + j];
            t[i + j] = (u32)c;
            c >>= 32;
        }
        t[i + 8] = (u32)c;
    }
    // t = H*2^256 + L  ==  L + H*(2^32 + 977)  (mod p)
    u32 s[8];
    u64 c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (u64)t[i] + (u64)t[8 + i] * 977u;
        if (i > 0) c += t[7 + i];
        s[i] = (u32)c;
        c >>= 32;
    }
    c += t[15];
    // second fold: c < 2^34
    u64 d = (u64)s[0] + c * 977u; s[0] = (u32)d; d >>= 32;
    d += (u64)s[1] + c; s[1] = (u32)d; d >>= 32;
#pragma unroll
    for (int i = 2; i < 8; i++) { d += s[i]; s[i] = (u32)d; d >>= 32; }
    if (d) {  // wrapped past 2^256: add 0x1000003D1 once more (s is tiny now, no carry)
        u32 tt[8];
        add_pc(tt, s);
        fe_copy(s, tt);
    }
    u32 tt[8];
    u32 c2 = add_pc(tt, s);   // s >= p  <=>  s + 0x1000003D1 overflows
#pragma unroll
    for (int i = 0; i < 8; i++) r[i] = c2 ? tt[i] : s[i];
}
#endif
