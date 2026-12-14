// Private-key batches only. Represent a 64-bit lane as its 32 even bits
// followed by its 32 odd bits. A one-bit rotate in theta now takes one
// 32-bit rotate and a swap. Rho subtracts two bits per round from the frame.
// Theta, pi and chi commute with a common rotation of all 25 lanes.
#if KEY_INTERLEAVE && KECCAK_FUSE && !KEY_PROFILE
#define USE_KEY_PLANES 1

__device__ __forceinline__ u32 swap_groups(u32 x, int n, u32 mask) {
    u32 t = (x ^ (x >> n)) & mask;
    return x ^ t ^ (t << n);
}

// Split each byte into its even and odd nibbles. Exchange outer nibbles
// of each 16-bit pair, then select bytes in big-endian coordinate order.
__device__ __forceinline__ u32 split_be_bits(u32 x) {
    x = swap_groups(x, 1, 0x22222222u);
    x = swap_groups(x, 2, 0x0c0c0c0cu);
    return swap_groups(x, 12, 0x000f000fu);
}

__device__ __forceinline__ void key_lanes(const u32 x[8], u32 L[8]) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        u32 l = split_be_bits(x[7 - i]), h = split_be_bits(x[6 - i]);
        L[i] = __byte_perm(l, h, 0x5713);
        L[i + 1] = __byte_perm(l, h, 0x4602);
    }
}

// Restore the ordinary Keccak byte order after pairing even and odd bytes.
__device__ __forceinline__ u32 join_bits(u32 x) {
    x = swap_groups(x, 4, 0x00f000f0u);
    x = swap_groups(x, 2, 0x0c0c0c0cu);
    return swap_groups(x, 1, 0x22222222u);
}

__device__ __forceinline__ u64 plane_rot(u64 v, int r) {
    const u32 l = lo32(v), h = hi32(v);
    const int q = (r & 63) >> 1;
    if (r & 1) return mk64(__funnelshift_l(h, h, q + 1), __funnelshift_l(l, l, q));
    return mk64(__funnelshift_l(l, l, q), __funnelshift_l(h, h, q));
}

// KECCAK_RC[r] rotated right by 2*(r+1), then separated into bit planes.
// Iota of the last round does not affect output lanes 1..3.
__constant__ u64 KEY_RC[23] = {
    0x0000000080000000ULL, 0x4000002200000000ULL, 0x7000001100000000ULL, 0x0800080800000000ULL,
    0x5800000408000000ULL, 0x0000020004000000ULL, 0x1100010102000000ULL, 0x8280000001000000ULL,
    0x0580000000000000ULL, 0x0280000000000000ULL, 0x1040001000200000ULL, 0x0030000800000000ULL,
    0x0458000400080000ULL, 0x002e000000040000ULL, 0x0115000000020000ULL, 0x0081800000010000ULL,
    0x0040c00000000000ULL, 0x0002200000000000ULL, 0x0010600000000000ULL, 0x0800380000000000ULL,
    0x0404440000000800ULL, 0x0002220000000000ULL, 0x0100000000000200ULL};

template <bool FIRST, bool LAST>
__device__ __forceinline__ void plane_round(u64 s[25], u64 rc) {
    constexpr int rho[25] = {0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39,
                            41, 45, 15, 21, 8, 18, 2, 61, 56, 14};
    u64 c[5], b[25];
#pragma unroll
    for (int i = 0; i < 5; ++i) c[i] = s[i] ^ s[i+5] ^ s[i+10] ^ s[i+15] ^ s[i+20];
#pragma unroll
    for (int j = 0; j < (LAST ? 5 : 25); ++j) {
        const int y = j % 5, x = (y + 3 * (j / 5)) % 5;  // inverse pi
        const int i = x + 5 * y;
        const u64 p = c[(x + 4) % 5], q = plane_rot(c[(x + 1) % 5], 1);
        const u64 t = FIRST ? s[i] ^ (p ^ q) : theta_xor3(s[i], p, q);
        // Undo all 23 previous shifts on the last row.
        b[j] = plane_rot(t, rho[i] + (LAST ? 46 : -2));
    }
#pragma unroll
    for (int j = LAST ? 1 : 0; j < (LAST ? 4 : 25); ++j) {
        const int row = j - j % 5;
        s[j] = b[j] ^ (~b[row + (j + 1) % 5] & b[row + (j + 2) % 5]);
    }
    if (!LAST) s[0] ^= rc;
}

template <int NET>
__device__ __forceinline__ bool key_address(const u32 X[8], const u32 Y[8], u32 a[5],
                                            const u32 *filt, bool debug) {
    u64 s[25] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] = mk64(X[2*i], X[2*i + 1]);
        s[4 + i] = mk64(Y[2*i], Y[2*i + 1]);
    }
    // Padding bits 0 and 63 stay in place under the even/odd permutation.
    s[8] = 1;
    s[16] = 0x8000000000000000ULL;
    plane_round<true, false>(s, KEY_RC[0]);
    constexpr int first = 1 + 22 % KECCAK_UNROLL;
#pragma unroll
    for (int i = 1; i < first; ++i) plane_round<false, false>(s, KEY_RC[i]);
#pragma unroll KECCAK_UNROLL
    for (int i = first; i < 23; ++i) plane_round<false, false>(s, KEY_RC[i]);
    plane_round<false, true>(s, 0);

    a[0] = join_bits(__byte_perm(lo32(s[1]), hi32(s[1]), 0x7362));
    a[4] = join_bits(__byte_perm(lo32(s[3]), hi32(s[3]), 0x7362));
    const bool look = level0_pass(filt, a);
    // TRON endings have a separate modular filter, even on a level-0 miss.
    if (look || debug || (NET == 1 && g_tmod.n)) {
        a[1] = join_bits(__byte_perm(lo32(s[2]), hi32(s[2]), 0x5140));
        a[2] = join_bits(__byte_perm(lo32(s[2]), hi32(s[2]), 0x7362));
        a[3] = join_bits(__byte_perm(lo32(s[3]), hi32(s[3]), 0x5140));
    }
    return look;
}
#else
#define USE_KEY_PLANES 0
#define key_lanes coord_lanes
#endif
