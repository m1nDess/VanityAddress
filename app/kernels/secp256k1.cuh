// secp256k1: inversion and point arithmetic on top of field.cuh. Scalars: 8 x u32 little-endian limbs.
// n = group order.

#if !FE_ASM || !FE_SQR
__device__ __forceinline__ void fe_sqr(u32 r[8], const u32 a[8]) { fe_mul(r, a, a); }
#endif

__device__ __forceinline__ void fe_sqr_n(u32 r[8], const u32 a[8], int n) {
    fe_copy(r, a);
#pragma unroll 1
    for (int i = 0; i < n; i++) fe_sqr(r, r);
}

// r = a^(p-2) using the libsecp256k1 addition chain
__device__ __noinline__ void fe_inv(u32 r[8], const u32 a[8]) {
    u32 x2[8], x3[8], x6[8], x9[8], x11[8], x22[8], x44[8], x88[8], x176[8], x220[8], x223[8], t[8];
    fe_sqr(x2, a); fe_mul(x2, x2, a);
    fe_sqr(x3, x2); fe_mul(x3, x3, a);
    fe_sqr_n(x6, x3, 3); fe_mul(x6, x6, x3);
    fe_sqr_n(x9, x6, 3); fe_mul(x9, x9, x3);
    fe_sqr_n(x11, x9, 2); fe_mul(x11, x11, x2);
    fe_sqr_n(x22, x11, 11); fe_mul(x22, x22, x11);
    fe_sqr_n(x44, x22, 22); fe_mul(x44, x44, x22);
    fe_sqr_n(x88, x44, 44); fe_mul(x88, x88, x44);
    fe_sqr_n(x176, x88, 88); fe_mul(x176, x176, x88);
    fe_sqr_n(x220, x176, 44); fe_mul(x220, x220, x44);
    fe_sqr_n(x223, x220, 3); fe_mul(x223, x223, x3);
    fe_sqr_n(t, x223, 23); fe_mul(t, t, x22);
    fe_sqr_n(t, t, 5); fe_mul(t, t, a);
    fe_sqr_n(t, t, 3); fe_mul(t, t, x2);
    fe_sqr_n(t, t, 2); fe_mul(r, t, a);
}

// Jacobian (X,Y,Z) += affine (x2,y2). Caller guarantees the points are distinct and not inverse.
__device__ __noinline__ void ec_madd(u32 X[8], u32 Y[8], u32 Z[8], const u32 x2[8], const u32 y2[8]) {
    u32 z1z1[8], u2[8], s2[8], h[8], hh[8], hhh[8], r[8], v[8], t[8];
    fe_sqr(z1z1, Z);
    fe_mul(u2, x2, z1z1);
    fe_mul(s2, y2, Z);
    fe_mul(s2, s2, z1z1);
    fe_sub(h, u2, X);
    fe_sub(r, s2, Y);
    fe_sqr(hh, h);
    fe_mul(hhh, h, hh);
    fe_mul(v, X, hh);
    fe_sqr(t, r);
    fe_sub(t, t, hhh);
    fe_sub(t, t, v);
    fe_sub(t, t, v);          // X3
    fe_sub(v, v, t);
    fe_mul(v, r, v);
    fe_mul(r, Y, hhh);
    fe_sub(Y, v, r);          // Y3
    fe_copy(X, t);
    fe_mul(Z, Z, h);          // Z3
}

#ifndef EC_WBITS
#define EC_WBITS 16      // fixed-base window: 2^W-1 points per row, top row shortened
#endif
#ifndef EC_BATCH_INV
#define EC_BATCH_INV 1   // one field inversion per thread block (Montgomery's trick) instead of per thread
#endif
#ifndef EC_PROFILE
#define EC_PROFILE 0     // benchmarking only, bit mask: 1 = no inversion, 2 = no point additions
#endif

// bits [off, off+W) of the 256-bit little-endian limb array k (W <= 32)
template <int W>
__device__ __forceinline__ u32 scalar_window(const u32 k[8], int off) {
    int q = off >> 5, r = off & 31;
    u32 lo = k[0], hi = 0;
#pragma unroll
    for (int i = 1; i < 8; i++) if (q == i) lo = k[i];
#pragma unroll
    for (int i = 0; i < 7; i++) if (q == i) hi = k[i + 1];
    u64 v = ((u64)hi << 32 | lo) >> r;
    return (u32)v & ((1u << W) - 1);
}

// Jacobian k*G from table[j*(2^W-1) + b-1] = b * 2^(W*j) * G (16 limbs: x then y).
// For 0 < k < n all partial sums are distinct non-inverse points, so no special cases arise.
template <int W>
__device__ void ec_mul_jac(u32 X[8], u32 Y[8], u32 Z[8], const u32 k[8], const uint4 *__restrict__ table) {
    const int NW = (256 + W - 1) / W;
    const u32 TSZ = (1u << W) - 1;
    bool init = false;
#pragma unroll 1
    for (int j = 0; j < NW; j++) {
        u32 b = scalar_window<W>(k, j * W);
        if (!b) continue;
        const uint4 *p = table + (size_t)(j * TSZ + b - 1) * 4;
        uint4 p0 = __ldg(p), p1 = __ldg(p + 1), p2 = __ldg(p + 2), p3 = __ldg(p + 3);
        u32 qx[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        u32 qy[8] = {p2.x, p2.y, p2.z, p2.w, p3.x, p3.y, p3.z, p3.w};
        if (!init) {
            fe_copy(X, qx); fe_copy(Y, qy);
#pragma unroll
            for (int i = 0; i < 8; i++) Z[i] = 0;
            Z[0] = 1;
            init = true;
        } else {
#if !(EC_PROFILE & 2)       // benchmarking only: 2 = no point additions
            ec_madd(X, Y, Z, qx, qy);
#endif
        }
    }
}

__device__ __forceinline__ void jac_to_affine(u32 x[8], u32 y[8], const u32 X[8], const u32 Y[8], const u32 zi[8]) {
    u32 zi2[8];
    fe_sqr(zi2, zi);
    fe_mul(x, X, zi2);
    fe_mul(zi2, zi2, zi);
    fe_mul(y, Y, zi2);
}

#if EC_BATCH_INV
#if EC_TREE_INV && ((DERIVE_THREADS & (DERIVE_THREADS - 1)) == 0)
// Montgomery inversion using a balanced product tree. At each level, sibling
// nodes occupy two contiguous halves, for conflict-free shared-memory access.
// The reverse pass replaces each product with its inverse in place. In total
// the whole block performs 3*(B-1) multiplications and one inversion.
__device__ void fe_inv_block(u32 r[8], const u32 z[8]) {
    constexpr int B = DERIVE_THREADS;
    __shared__ u32 tree[8][2 * B];
    const int t = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 8; i++) tree[i][B + t] = z[i];
    __syncthreads();
#pragma unroll 1
    for (int w = B / 2; w > 0; w >>= 1) {
        if (t < w) {
            u32 a[8], b[8], p[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                a[i] = tree[i][2 * w + t];
                b[i] = tree[i][3 * w + t];
            }
            fe_mul(p, a, b);
#pragma unroll
            for (int i = 0; i < 8; i++) tree[i][w + t] = p[i];
        }
        __syncthreads();
    }
    if (t == 0) {
        u32 tot[8], inv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) tot[i] = tree[i][1];
        fe_inv(inv, tot);
#pragma unroll
        for (int i = 0; i < 8; i++) tree[i][1] = inv[i];
    }
    __syncthreads();
#pragma unroll 1
    for (int w = 1; w < B; w <<= 1) {
        if (t < w) {
            u32 a[8], b[8], ip[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                ip[i] = tree[i][w + t];
                a[i] = tree[i][2 * w + t];
                b[i] = tree[i][3 * w + t];
            }
            fe_mul(b, ip, b);
            fe_mul(a, ip, a);
#pragma unroll
            for (int i = 0; i < 8; i++) {
                tree[i][2 * w + t] = b[i];  // b / (a*b) = 1/a
                tree[i][3 * w + t] = a[i];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) r[i] = tree[i][B + t];
    __syncthreads();
}
#else
// r = 1/z for every thread of the block with a single field inversion: prefix and suffix products
// (Hillis-Steele scans in shared memory), one inversion of the total by thread 0, then
// 1/z_i = prefix_{i-1} * suffix_{i+1} / total. Must be called by all threads of the block.
__device__ void fe_inv_block(u32 r[8], const u32 z[8]) {
    __shared__ u32 sp[DERIVE_THREADS][8], ss[DERIVE_THREADS][8], sinv[8];
    const int t = threadIdx.x, B = blockDim.x;
    u32 pre[8], suf[8], o[8];
    fe_copy(pre, z);
    fe_copy(suf, z);
#pragma unroll 1
    for (int off = 1; off < B; off <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; i++) { sp[t][i] = pre[i]; ss[t][i] = suf[i]; }
        __syncthreads();
        if (t >= off) {
#pragma unroll
            for (int i = 0; i < 8; i++) o[i] = sp[t - off][i];
            fe_mul(pre, pre, o);
        }
        if (t + off < B) {
#pragma unroll
            for (int i = 0; i < 8; i++) o[i] = ss[t + off][i];
            fe_mul(suf, suf, o);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) { sp[t][i] = pre[i]; ss[t][i] = suf[i]; }
    __syncthreads();
    if (t == 0) {
        u32 tot[8], inv[8];
#pragma unroll
        for (int i = 0; i < 8; i++) tot[i] = sp[B - 1][i];
        fe_inv(inv, tot);
#pragma unroll
        for (int i = 0; i < 8; i++) sinv[i] = inv[i];
    }
    __syncthreads();
    u32 a[8], b[8], c[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        a[i] = t > 0 ? sp[t - 1][i] : (i == 0);
        b[i] = t + 1 < B ? ss[t + 1][i] : (i == 0);
        c[i] = sinv[i];
    }
    __syncthreads();   // the shared buffers are reused by the next call
    fe_mul(r, a, b);
    fe_mul(r, r, c);
}
#endif
#endif

// r = 1/z. With EC_BATCH_INV every thread of the block must call it (uniform control flow).
__device__ __forceinline__ void fe_inv_shared(u32 r[8], const u32 z[8]) {
#if EC_PROFILE & 1          // benchmarking only: 1 = no inversion
    fe_copy(r, z);
#elif EC_BATCH_INV
    fe_inv_block(r, z);
#else
    fe_inv(r, z);
#endif
}

// affine k*G. With EC_BATCH_INV every thread of the block must call it (uniform control flow).
__device__ void ec_mul_g(u32 x[8], u32 y[8], const u32 k[8], const uint4 *__restrict__ table) {
    u32 X[8], Y[8], Z[8], zi[8];
    ec_mul_jac<EC_WBITS>(X, Y, Z, k, table);
    fe_inv_shared(zi, Z);
    jac_to_affine(x, y, X, Y, zi);
}

// Builds the EC_WBITS table on the GPU from the small 8-bit table made on the host.
extern "C" __global__ void ec_gen_table(uint4 *__restrict__ out, const uint4 *__restrict__ base8, u32 total) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const u32 TSZ = (1u << EC_WBITS) - 1;
    u32 j = t / TSZ, b = t % TSZ + 1;
    u32 k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    u32 off = j * EC_WBITS, q = off >> 5, r = off & 31;
    u64 v = (u64)b << r;
    if (q < 8) k[q] = (u32)v;
    if (q + 1 < 8) k[q + 1] = (u32)(v >> 32);
    u32 X[8], Y[8], Z[8], zi[8], x[8], y[8];
    ec_mul_jac<8>(X, Y, Z, k, base8);
    fe_inv(zi, Z);
    jac_to_affine(x, y, X, Y, zi);
    uint4 *p = out + (size_t)t * 4;
    p[0] = make_uint4(x[0], x[1], x[2], x[3]);
    p[1] = make_uint4(x[4], x[5], x[6], x[7]);
    p[2] = make_uint4(y[0], y[1], y[2], y[3]);
    p[3] = make_uint4(y[4], y[5], y[6], y[7]);
}

// Test hook (test_field.py): out[24 i ..] = a*b, a+b, a-b, 1/a (mod p) for the i-th pair of field elements.
extern "C" __global__ void fe_test(const u32 *__restrict__ a, const u32 *__restrict__ b, u32 *__restrict__ out, u32 n) {
    u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    u32 x[8], y[8], r[8];
#pragma unroll
    for (int k = 0; k < 8; k++) { x[k] = a[i * 8 + k]; y[k] = b[i * 8 + k]; }
    u32 *o = out + (size_t)i * 32;
    fe_mul(r, x, y);
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] = r[k];
    fe_add(r, x, y);
#pragma unroll
    for (int k = 0; k < 8; k++) o[8 + k] = r[k];
    fe_sub(r, x, y);
#pragma unroll
    for (int k = 0; k < 8; k++) o[16 + k] = r[k];
    fe_inv(r, x);
#pragma unroll
    for (int k = 0; k < 8; k++) o[24 + k] = r[k];
}

// r = a + b mod n (a, b < n)
__device__ void scalar_add_n(u32 r[8], const u32 a[8], const u32 b[8]) {
    const u32 N[8] = {0xD0364141u, 0xBFD25E8Cu, 0xAF48A03Bu, 0xBAAEDCE6u,
                      0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    u32 s[8], t[8];
    u64 c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { c += (u64)a[i] + b[i]; s[i] = (u32)c; c >>= 32; }
    u32 bw = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        u64 d = (u64)s[i] - N[i] - bw;
        t[i] = (u32)d;
        bw = (u32)(d >> 63);
    }
    bool use_t = c || !bw;
#pragma unroll
    for (int i = 0; i < 8; i++) r[i] = use_t ? t[i] : s[i];
}

// big-endian u64 words (w[0] most significant) <-> little-endian u32 limbs
__device__ __forceinline__ void be64_to_limbs(const u64 w[4], u32 l[8]) {
#pragma unroll
    for (int i = 0; i < 4; i++) { l[7 - 2 * i] = hi32(w[i]); l[6 - 2 * i] = lo32(w[i]); }
}
__device__ __forceinline__ void limbs_to_be64(const u32 l[8], u64 w[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) w[i] = mk64(l[6 - 2 * i], l[7 - 2 * i]);
}
