// Private-key mode. Each thread gets its own random base key k0 (256 bits from the host's CSPRNG)
// and walks a contiguous range of keys around it in batches. A batch is centred on key c (point C)
// and covers c-H .. c+H (H = KEY_BATCH): C+jG and C-jG share the denominator x_jG - x_C, so one
// Montgomery batch inversion yields two points per element. The batch also produces the next
// centre C + (2H+1)G.
//
// Every point (x, y) with key k is then hashed six times: secp256k1 has the endomorphism
// lambda*(x, y) = (beta*x, y), and -(x, y) = (x, -y), so (beta^i * x, +-y) are the public keys of
// +-lambda^i * k. That is one field multiplication for five more addresses, which leaves Keccak as
// practically the only cost per key.
//
// A hit reports code = offset * 6 + v:
//   offset = batch*(2H+1) + H + j  (j in -H..H)  ->  k = k0 - H + offset
//   v = 0..5: key = lambda^(v % 3) * k, negated when v >= 3.

#ifndef KEY_THREADS
#define KEY_THREADS 256
#endif
#ifndef KEY_MINBLOCKS
#define KEY_MINBLOCKS 2
#endif
#ifndef KEY_BATCH
#define KEY_BATCH 512
#endif
#ifndef KEY_PROFILE
#define KEY_PROFILE 0       // benchmarking only: 1 = skip rule matching, 2 = also skip Keccak,
                            // 3 = only count the keys that pass the level-0 filters (in the hit counter)
#endif
#define KEY_SPAN (2 * KEY_BATCH + 1)
#define KEY_VARIANTS 6

__constant__ u32 c_jG[KEY_BATCH][16];   // affine j*G for j = 1..KEY_BATCH: x limbs then y limbs (filled by host)
__constant__ u32 c_stepG[16];           // affine (2H+1)*G: moves the centre to the next batch

// beta: a primitive cube root of unity mod p (beta*x is the x coordinate of lambda*P)
__device__ __forceinline__ void fe_mul_beta(u32 r[8], const u32 a[8]) {
    const u32 beta[8] = {0x719501eeu, 0xc1396c28u, 0x12f58995u, 0x9cf04975u,
                         0xac3434e9u, 0x6e64479eu, 0x657c0710u, 0x7ae96a2bu};
    fe_mul(r, a, beta);
}

#if TRON_PACK
// For six-character TRON endings about 11% of lanes pass the modular test, so
// almost every warp would execute SHA256d. Buffer at most 31 candidates per
// warp and score them 32 at a time. Keep the original chain and key code.
struct Candidate { u32 w[5], gid, code; };

__device__ __forceinline__ void pack_tron(Candidate *queue, u32 &used, bool look,
                                          const u32 adr[5], u32 gid, u32 code,
                                          Hit *hits, u32 *hit_count, u32 max_hits) {
    const u32 mask = __ballot_sync(0xffffffffu, look);
    const u32 lane = threadIdx.x & 31;
    const u32 slot = used + __popc(mask & ((1u << lane) - 1));
    used += __popc(mask);
    Candidate c;
#pragma unroll
    for (int i = 0; i < 5; i++) c.w[i] = bswap32(adr[i]);
    c.gid = gid;
    c.code = code;
    if (look && slot < 32) queue[slot] = c;
    if (used >= 32) {
        __syncwarp();
        const Candidate x = queue[lane];
        __syncwarp();
        match_address<1>(x.w, x.gid, x.code, hits, hit_count, max_hits);
        if (look && slot >= 32) queue[slot - 32] = c;
        used -= 32;
    }
}
#endif

template <int NET>
__device__ void key_search(const uint4 *__restrict__ base, const uint4 *__restrict__ table,
                           const u32 *__restrict__ filt, u32 nthreads, u32 nbatch,
                           Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{
    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= nthreads) return;
#if TRON_PACK && KEY_PROFILE == 0
    __shared__ Candidate queue[KEY_THREADS];
    Candidate *pending = queue + (threadIdx.x & ~31u);
    u32 used = 0;
    const bool pack = NET == 1 && g_tmod.n
                      && KEY_THREADS % 32 == 0 && (gid | 31u) < nthreads;
#endif
    const u32 per_thread = nbatch * KEY_SPAN * KEY_VARIANTS;
    const u32 zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint4 q0 = base[gid * 2], q1 = base[gid * 2 + 1];
    u32 k[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    u32 cx[8], cy[8];
    {
        u32 X[8], Y[8], Z[8], zi[8];
        ec_mul_jac<EC_WBITS>(X, Y, Z, k, table);
        fe_inv(zi, Z);
        jac_to_affine(cx, cy, X, Y, zi);
    }
    u32 acc[KEY_BATCH + 1][8];   // prefix products of d_j = x_Qj - cx  (Q_j = (j+1)G, Q_H = (2H+1)G)
#pragma unroll 1
    for (u32 b = 0; b < nbatch; b++) {
        const u32 mid = b * KEY_SPAN + KEY_BATCH;   // offset of the centre key
        u32 a[8], d[8];
#pragma unroll 1
        for (int j = 0; j <= KEY_BATCH; j++) {
            fe_sub(d, j < KEY_BATCH ? c_jG[j] : c_stepG, cx);
            if (j == 0) fe_copy(a, d);
            else fe_mul(a, a, d);
            fe_copy(acc[j], a);
        }
        u32 inv[8], ij[8], prev[8], lam[8], t[8], ncx[8], ncy[8];
        fe_inv(inv, a);

        // next centre: C + (2H+1)G
        fe_copy(prev, acc[KEY_BATCH - 1]);
        fe_mul(ij, inv, prev);
        fe_sub(d, c_stepG, cx);
        fe_mul(inv, inv, d);
        fe_sub(t, c_stepG + 8, cy);
        fe_mul(lam, t, ij);
        fe_sqr(ncx, lam);
        fe_sub(ncx, ncx, cx);
        fe_sub(ncx, ncx, c_stepG);
        fe_sub(t, cx, ncx);
        fe_mul(ncy, lam, t);
        fe_sub(ncy, ncy, cy);

        // j = H-1 .. 0: the points C + (j+1)G and C - (j+1)G;  j = -1: C itself
#pragma unroll 1
        for (int j = KEY_BATCH - 1; j >= -1; j--) {
            u32 px[2][8], py[2][8], off[2];
            u32 npts = 1;
            if (j >= 0) {
                const u32 *gx = c_jG[j], *gy = c_jG[j] + 8;
                if (j > 0) {               // 1/d_j = inv * acc[j-1]; then inv = 1/acc[j-1]
                    fe_copy(prev, acc[j - 1]);
                    fe_mul(ij, inv, prev);
                    fe_sub(d, gx, cx);
                    fe_mul(inv, inv, d);
                } else {
                    fe_copy(ij, inv);
                }
                u32 sx[8], x[8], y[8];
                fe_add(sx, cx, gx);
                // C + (j+1)G:  lam = (gy - cy) / (gx - cx)
                fe_sub(t, gy, cy);
                fe_mul(lam, t, ij);
                fe_sqr(x, lam);
                fe_sub(x, x, sx);
                fe_sub(t, cx, x);
                fe_mul(y, lam, t);
                fe_sub(y, y, cy);
                fe_copy(px[0], x); fe_copy(py[0], y);
                off[0] = mid + j + 1;
                // C - (j+1)G = C + (gx, -gy):  lam = -(gy + cy) / (gx - cx); the sign is folded into y
                fe_add(t, gy, cy);
                fe_mul(lam, t, ij);
                fe_sqr(x, lam);
                fe_sub(x, x, sx);
                fe_sub(t, x, cx);
                fe_mul(y, lam, t);
                fe_sub(y, y, cy);
                fe_copy(px[1], x); fe_copy(py[1], y);
                off[1] = mid - j - 1;
                npts = 2;
            } else {
                fe_copy(px[0], cx); fe_copy(py[0], cy);
                off[0] = mid;
            }

#pragma unroll 1
            for (u32 s = 0; s < npts; s++) {
                // lanes of x, beta*x, beta^2*x = -(x + beta*x), y, -y
                u32 L[5][8], bx[8], b2x[8], ny[8];
                fe_mul_beta(bx, px[s]);
                fe_add(b2x, px[s], bx);
                fe_sub(b2x, zero, b2x);
                fe_sub(ny, zero, py[s]);
                key_lanes(px[s], L[0]);
                key_lanes(bx, L[1]);
                key_lanes(b2x, L[2]);
                key_lanes(py[s], L[3]);
                key_lanes(ny, L[4]);
                const u32 code0 = off[s] * KEY_VARIANTS;
#pragma unroll 1
                for (u32 v = 0; v < KEY_VARIANTS; v++) {
                    const u32 *X = L[v < 3 ? v : v - 3];
                    const u32 *Y = L[v < 3 ? 3 : 4];
                    u32 adr[5] = {};
#if KEY_PROFILE == 2
#pragma unroll
                    for (int i = 0; i < 5; i++) adr[i] = X[i] ^ Y[i + 1];
#elif USE_KEY_PLANES
                    bool look = key_address<NET>(X, Y, adr, filt, dbg != nullptr);
#else
                    keccak_addr(X, Y, adr);
#endif
                    if (dbg) {
                        u32 *o = dbg + ((size_t)gid * per_thread + code0 + v) * 5;
#pragma unroll
                        for (int i = 0; i < 5; i++) o[i] = adr[i];
                    }
#if KEY_PROFILE == 1 || KEY_PROFILE == 2
                    if (adr[0] == 0x12345678u && adr[4] == 0x9abcdef0u) atomicAdd(hit_count, 1u);
#else
#if !USE_KEY_PLANES
                    bool look = level0_pass(filt, adr);
#endif
                    if (NET == 1 && g_tmod.n) {     // TRON endings; the same for every thread of the grid
                        const u64 sm = tron_mod_sum<false>(adr);
#pragma unroll 1
                        for (u32 q = 0; q < g_tmod.n; q++) look |= tron_mod_fits(sm, g_tmod.K[q]);
                    }
#if TRON_PACK && KEY_PROFILE == 0
                    if (pack) {
                        pack_tron(pending, used, look, adr, gid, code0 + v, hits, hit_count, max_hits);
                        continue;
                    }
#endif
                    if (look) {
#if KEY_PROFILE == 3
                        atomicAdd(hit_count, 1u);
#else
                        u32 w[5];
#pragma unroll
                        for (int i = 0; i < 5; i++) w[i] = bswap32(adr[i]);
                        match_address<NET>(w, gid, code0 + v, hits, hit_count, max_hits);
#endif
                    }
#endif
                }
            }
        }
        fe_copy(cx, ncx);
        fe_copy(cy, ncy);
    }
#if TRON_PACK && KEY_PROFILE == 0
    if (pack) {
        __syncwarp();
        const u32 lane = threadIdx.x & 31;
        if (lane < used) {
            Candidate x = pending[lane];
            match_address<1>(x.w, x.gid, x.code, hits, hit_count, max_hits);
        }
    }
#endif
}

extern "C" __global__ void __launch_bounds__(KEY_THREADS, KEY_MINBLOCKS)
key_eth(const uint4 *__restrict__ base, const uint4 *__restrict__ table, const u32 *__restrict__ filt,
        u32 nthreads, u32 nbatch, Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{ key_search<0>(base, table, filt, nthreads, nbatch, hits, hit_count, max_hits, dbg); }

extern "C" __global__ void __launch_bounds__(KEY_THREADS, KEY_MINBLOCKS)
key_tron(const uint4 *__restrict__ base, const uint4 *__restrict__ table, const u32 *__restrict__ filt,
         u32 nthreads, u32 nbatch, Hit *hits, u32 *hit_count, u32 max_hits, u32 *dbg)
{ key_search<1>(base, table, filt, nthreads, nbatch, hits, hit_count, max_hits, dbg); }
