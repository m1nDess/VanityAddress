// Kernel B: seed -> BIP32 m/44'/coin'/0'/0/i for i = 0 .. naddr-1 -> addresses -> score against the
// search rules (address.cuh). Everything up to m/44'/coin'/0'/0 is done once per seed; each address
// then costs one HMAC-SHA512 (two compressions, the key midstates are shared) and one k*G.

#ifndef DERIVE_THREADS
#define DERIVE_THREADS 128
#endif
#ifndef DERIVE_MINBLOCKS
#define DERIVE_MINBLOCKS 1   // blocks per SM the register budget is sized for (2 x 256 threads: <= 128 registers)
#endif
#ifndef DERIVE_CHUNK
#define DERIVE_CHUNK 16      // addresses of one phrase that share a field inversion (128 bytes of stack each)
#endif
#ifndef DERIVE_PROFILE
#define DERIVE_PROFILE 0     // benchmarking only, bit mask: 1 = no per-address HMAC, 2 = no k*G, 4 = no Keccak
#endif

// ipad / opad midstates of HMAC-SHA512 for a key of at most 32 bytes (key[4], zero padded), plus the
// per-key constants of the generated outer compression.
struct HmacKey { u64 ist[8], ost[8], opre[5]; };

__device__ __noinline__ void hmac512_init(HmacKey &h, const u64 key[4]) {
    u64 K[16];
    sha512_init(h.ist);
#pragma unroll
    for (int k = 0; k < 16; k++) K[k] = (k < 4 ? key[k] : 0) ^ HMAC_IPAD;
    sha512_compress_rolled(h.ist, K);
    sha512_init(h.ost);
#pragma unroll
    for (int k = 0; k < 16; k++) K[k] = (k < 4 ? key[k] : 0) ^ HMAC_OPAD;
    sha512_compress_rolled(h.ost, K);
#if PBKDF2_GEN
    sha512_pre(h.ost, h.opre);
#endif
}

// out = HMAC-SHA512(key, message) for one already padded message block W (which is clobbered)
__device__ __noinline__ void hmac512_final(const HmacKey &h, u64 W[16], u64 out[8]) {
    u64 st[8];
#pragma unroll
    for (int k = 0; k < 8; k++) st[k] = h.ist[k];
    sha512_compress_rolled(st, W);
    SHA512_64(h.ost, h.opre, st);   // the outer hash is the PBKDF2 step: 64-byte message on a midstate
#pragma unroll
    for (int k = 0; k < 8; k++) out[k] = st[k];
}

// padded message block of a BIP32 child derivation: prefix(1) || x(32 bytes, be64 words) || index(4)
__device__ __forceinline__ void bip32_block(u64 W[16], u32 prefix, const u64 x[4], u32 index) {
    W[0] = ((u64)prefix << 56) | (x[0] >> 8);
    W[1] = (x[0] << 56) | (x[1] >> 8);
    W[2] = (x[1] << 56) | (x[2] >> 8);
    W[3] = (x[2] << 56) | (x[3] >> 8);
    W[4] = (x[3] << 56) | ((u64)index << 24) | (0x80ULL << 16);
#pragma unroll
    for (int i = 5; i < 15; i++) W[i] = 0;
    W[15] = (128 + 37) * 8;
}

// (k, chain) -> child (k, chain)
#if DERIVE_FAST
__noinline__
#endif
__device__ void bip32_step(u32 k[8], u64 chain[4], u32 prefix, const u64 x[4], u32 index) {
#if DERIVE_FAST
    // Single-use key. Hash inner first, keep the 8-word result and reuse W.
    u64 W[16], inner[8], I[8];
    sha512_init(inner);
#pragma unroll
    for (int i = 0; i < 16; ++i) W[i] = HMAC_IPAD ^ (i < 4 ? chain[i] : 0);
    sha512_compress_rolled(inner, W);
    bip32_block(W, prefix, x, index);
    sha512_compress_rolled(inner, W);
    sha512_init(I);
#pragma unroll
    for (int i = 0; i < 16; ++i) W[i] = HMAC_OPAD ^ (i < 4 ? chain[i] : 0);
    sha512_compress_rolled(I, W);
#pragma unroll
    for (int i = 0; i < 8; ++i) W[i] = inner[i];
    W[8] = 0x8000000000000000ULL;
#pragma unroll
    for (int i = 9; i < 15; ++i) W[i] = 0;
    W[15] = 1536;
    sha512_compress_rolled(I, W);
#else
    u64 W[16], I[8];
    HmacKey h;
    hmac512_init(h, chain);
    bip32_block(W, prefix, x, index);
    hmac512_final(h, W, I);
#endif
    u32 il[8];
    be64_to_limbs(I, il);
    scalar_add_n(k, il, k);
#pragma unroll
    for (int i = 0; i < 4; i++) chain[i] = I[4 + i];
}

__device__ void ckd_hardened(u32 k[8], u64 chain[4], u32 index) {
    u64 kw[4];
    limbs_to_be64(k, kw);
    bip32_step(k, chain, 0, kw, index | 0x80000000u);
}

__device__ void ckd_normal(u32 k[8], u64 chain[4], u32 index, const uint4 *table) {
    u32 x[8], y[8];
    u64 xw[4];
    ec_mul_g(x, y, k, table);
    limbs_to_be64(x, xw);
    bip32_step(k, chain, 2 | (y[0] & 1), xw, index);
}

// Each thread reports its own address only after all block-wide inversions.
template <int NET>
__device__ __forceinline__ void report_point(const u32 x[8], const u32 y[8], bool active,
    u32 gid, u32 naddr, u32 idx, Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{
    // public key -> Keccak-256 -> last 20 bytes -> rules
    u32 X[8], Y[8], a[5], w[5];
#if DERIVE_PROFILE & 4      // benchmarking only: no Keccak
#pragma unroll
    for (int i = 0; i < 5; i++) a[i] = x[i] ^ y[i + 1];
#else
    coord_lanes(x, X);
    coord_lanes(y, Y);
    keccak_addr(X, Y, a);
#endif
    if (active) {
        if (dbg) {
            u32 *o = dbg + ((size_t)gid * naddr + idx) * 5;
#pragma unroll
            for (int i = 0; i < 5; i++) o[i] = a[i];
        }
#pragma unroll
        for (int i = 0; i < 5; i++) w[i] = bswap32(a[i]);
        match_address<NET>(w, gid, idx, hits, hit_count, max_hits);
    }
}

// ------------------------------------------------------------------ kernel
template <int NET, bool SINGLE = false>   // 0 = ETH (coin 60), 1 = TRON (coin 195)
__device__ void derive_match(const u64 *__restrict__ seeds, const uint4 *__restrict__ table, u32 n, u32 naddr,
                             Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{
    // No early exit: with EC_BATCH_INV all threads of a block take part in the shared inversions,
    // so out-of-range threads run on a dummy (all-zero) seed and just don't report.
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = gid < n;

    // master key = HMAC-SHA512("Bitcoin seed", seed)
    u64 W[16], I[8];
    const u64 *sd = seeds + (u64)(active ? gid : 0) * 8;
#pragma unroll
    for (int k = 0; k < 8; k++) W[k] = active ? sd[k] : 0;
    W[8] = 0x8000000000000000ULL;
#pragma unroll
    for (int k = 9; k < 15; k++) W[k] = 0;
    W[15] = 1536;
#if DERIVE_FAST
    // SHA512-compress(IV, ("Bitcoin seed" padded to 128 bytes) XOR ipad/opad),
    // followed by sha512_pre(ost). The original hmac512_final still hashes the entire seed.
    HmacKey h = {
        {0x2e2af459060c1873ULL, 0x7894b868dc88433aULL, 0xdd1a797ef1a1933aULL, 0xe6486d04fcb412a7ULL,
         0xfbcc67b9a396caa0ULL, 0xa2970b146f49b65eULL, 0xfdf1daabc66f6248ULL, 0x2ff99c812ada6dc3ULL},
        {0xbbd27bac212e9dbdULL, 0xdd0bc55e7e4037c1ULL, 0xdfdd3d6890bd6424ULL, 0x2902de663032b34cULL,
         0xa30f8aa6f67899fcULL, 0x69a566c30f88378fULL, 0x0500247985ecb694ULL, 0xf6d70307c6b2d337ULL},
        {0x9a5fd0930bfe4feaULL, 0x94189128b49c5321ULL, 0x7637690aa9dc1c61ULL,
         0x1f666292fbd572beULL, 0x8cc5664c780275b8ULL}
    };
#else
    const u64 bitcoin_seed[4] = {0x426974636f696e20ULL, 0x7365656400000000ULL, 0, 0};
    HmacKey h;
    hmac512_init(h, bitcoin_seed);
#endif
    hmac512_final(h, W, I);
    u32 k[8];
    u64 chain[4];
    be64_to_limbs(I, k);
#pragma unroll
    for (int i = 0; i < 4; i++) chain[i] = I[4 + i];

    ckd_hardened(k, chain, 44);
    ckd_hardened(k, chain, NET == 0 ? 60 : 195);
    ckd_hardened(k, chain, 0);
    ckd_normal(k, chain, 0, table);

#if DERIVE_FAST && !DERIVE_PROFILE
    // Index zero needs neither the chunk arrays nor the per-thread prefix
    // products. All threads, including the final inactive lanes, must still
    // participate in both block-wide inversions.
    if (SINGLE) {
        ckd_normal(k, chain, 0, table);
        u32 x[8], y[8];
        ec_mul_g(x, y, k, table);
        report_point<NET>(x, y, active, gid, 1, 0, hits, hit_count, max_hits, dbg);
        return;
    }
#endif

    // (k, chain) is now m/44'/coin'/0'/0; the addresses are its children 0 .. naddr-1. They share the
    // parent public key and the HMAC key, so only the index in the message block changes.
    u32 px[8], py[8];
    u64 pw[4];
    ec_mul_g(px, py, k, table);
    limbs_to_be64(px, pw);
    const u32 prefix = 2 | (py[0] & 1);
    hmac512_init(h, chain);

    // The addresses are done in chunks: the Jacobian points of a chunk share one field inversion
    // (Montgomery's trick inside the thread, on top of the block-wide one), which otherwise costs
    // about a quarter of an address.
    u32 JX[DERIVE_CHUNK][8], JY[DERIVE_CHUNK][8], JZ[DERIVE_CHUNK][8], PR[DERIVE_CHUNK][8];
#pragma unroll 1
    for (u32 base = 0; base < naddr; base += DERIVE_CHUNK) {
        const u32 cnt = min(naddr - base, (u32)DERIVE_CHUNK);
        u32 acc[8], inv[8];
#pragma unroll 1
        for (u32 j = 0; j < cnt; j++) {
            const u32 idx = base + j;
            u32 il[8], kc[8];
#if DERIVE_PROFILE & 1      // benchmarking only: no HMAC
            fe_copy(kc, k); kc[0] ^= idx; kc[3] += idx * 0x9E3779B1u;
#else
            bip32_block(W, prefix, pw, idx);
            hmac512_final(h, W, I);
            be64_to_limbs(I, il);
            scalar_add_n(kc, il, k);
#endif
#if DERIVE_PROFILE & 2      // benchmarking only: no k*G
            fe_copy(JX[j], kc); fe_copy(JY[j], kc); fe_copy(JZ[j], kc);
#else
            ec_mul_jac<EC_WBITS>(JX[j], JY[j], JZ[j], kc, table);
#endif
            if (j == 0) fe_copy(acc, JZ[0]);
            else fe_mul(acc, acc, JZ[j]);
            fe_copy(PR[j], acc);       // PR[j] = Z_0 * ... * Z_j
        }
        fe_inv_shared(inv, acc);
#pragma unroll 1
        for (u32 j = cnt; j-- > 0; ) {
            // 1/Z_j = inv * PR[j-1]; then inv = 1 / PR[j-1]
            u32 zi[8], x[8], y[8];
            if (j > 0) {
                fe_mul(zi, inv, PR[j - 1]);
                fe_mul(inv, inv, JZ[j]);
            } else {
                fe_copy(zi, inv);
            }
            jac_to_affine(x, y, JX[j], JY[j], zi);

            report_point<NET>(x, y, active, gid, naddr, base + j, hits, hit_count, max_hits, dbg);
        }
    }
}

extern "C" __global__ void __launch_bounds__(DERIVE_THREADS, DERIVE_MINBLOCKS)
derive_eth(const u64 *__restrict__ seeds, const uint4 *__restrict__ table, u32 n, u32 naddr,
           Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{ derive_match<0>(seeds, table, n, naddr, hits, hit_count, max_hits, dbg); }

extern "C" __global__ void __launch_bounds__(DERIVE_THREADS, DERIVE_MINBLOCKS)
derive_tron(const u64 *__restrict__ seeds, const uint4 *__restrict__ table, u32 n, u32 naddr,
            Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{ derive_match<1>(seeds, table, n, naddr, hits, hit_count, max_hits, dbg); }

#if DERIVE_FAST && !DERIVE_PROFILE
extern "C" __global__ void __launch_bounds__(DERIVE_THREADS, DERIVE_SINGLE_MINBLOCKS)
derive_eth_single(const u64 *__restrict__ seeds, const uint4 *__restrict__ table, u32 n, u32 naddr,
           Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{ derive_match<0, true>(seeds, table, n, 1, hits, hit_count, max_hits, dbg); }

extern "C" __global__ void __launch_bounds__(DERIVE_THREADS, DERIVE_SINGLE_MINBLOCKS)
derive_tron_single(const u64 *__restrict__ seeds, const uint4 *__restrict__ table, u32 n, u32 naddr,
            Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{ derive_match<1, true>(seeds, table, n, 1, hits, hit_count, max_hits, dbg); }
#endif
