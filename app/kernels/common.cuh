// Basic types and bit helpers. Compiled by NVRTC, so no system headers.
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

#ifndef ROT_MODE
#define ROT_MODE 1   // 0: plain C shifts, 1: explicit 32-bit funnel shifts (SHF.R.W)
#endif

__device__ __forceinline__ u32 lo32(u64 x) { return (u32)x; }
__device__ __forceinline__ u32 hi32(u64 x) { return (u32)(x >> 32); }

__device__ __forceinline__ u64 mk64(u32 lo, u32 hi) {
    u64 r;
    asm("mov.b64 %0, {%1,%2};" : "=l"(r) : "r"(lo), "r"(hi));
    return r;
}

__device__ __forceinline__ void split64(u64 x, u32 &lo, u32 &hi) {
    asm("mov.b64 {%0,%1}, %2;" : "=r"(lo), "=r"(hi) : "l"(x));
}

// n must be a compile-time constant in 1..63 after inlining
__device__ __forceinline__ u64 rotr64(u64 x, const int n) {
#if ROT_MODE == 0
    return (x >> n) | (x << (64 - n));
#else
    u32 l, h;
    split64(x, l, h);
    if (n < 32) return mk64(__funnelshift_r(l, h, n), __funnelshift_r(h, l, n));
    if (n == 32) return mk64(h, l);
    return mk64(__funnelshift_r(h, l, n - 32), __funnelshift_r(l, h, n - 32));
#endif
}

__device__ __forceinline__ u64 rotl64(u64 x, const int n) {
#if ROT_MODE == 0
    return (x << n) | (x >> (64 - n));
#else
    return rotr64(x, 64 - n);
#endif
}

// logical shift right, n < 32
__device__ __forceinline__ u64 shr64(u64 x, const int n) {
#if ROT_MODE == 0
    return x >> n;
#else
    u32 l, h;
    split64(x, l, h);
    return mk64(__funnelshift_r(l, h, n), h >> n);
#endif
}

__device__ __forceinline__ u32 rotr32(u32 x, const int n) { return __funnelshift_r(x, x, n); }
__device__ __forceinline__ u32 bswap32(u32 x) { return __byte_perm(x, 0, 0x0123); }
__device__ __forceinline__ u64 bswap64(u64 x) { return mk64(bswap32(hi32(x)), bswap32(lo32(x))); }
