// SHA-256 and SHA-512 compression functions.

// ------------------------------------------------------------------ SHA-256
__constant__ u32 K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define SHA256_IV0 0x6a09e667u
#define SHA256_IV1 0xbb67ae85u
#define SHA256_IV2 0x3c6ef372u
#define SHA256_IV3 0xa54ff53au
#define SHA256_IV4 0x510e527fu
#define SHA256_IV5 0x9b05688cu
#define SHA256_IV6 0x1f83d9abu
#define SHA256_IV7 0x5be0cd19u

__device__ __forceinline__ void sha256_init(u32 st[8]) {
    st[0] = SHA256_IV0; st[1] = SHA256_IV1; st[2] = SHA256_IV2; st[3] = SHA256_IV3;
    st[4] = SHA256_IV4; st[5] = SHA256_IV5; st[6] = SHA256_IV6; st[7] = SHA256_IV7;
}

#define S256_S0(a) (rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22))
#define S256_S1(e) (rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25))
#define S256_s0(w) (rotr32(w, 7) ^ rotr32(w, 18) ^ ((w) >> 3))
#define S256_s1(w) (rotr32(w, 17) ^ rotr32(w, 19) ^ ((w) >> 10))
#define SHA_CH(e, f, g) ((g) ^ ((e) & ((f) ^ (g))))
#define SHA_MAJ(a, b, c) (((a) & (b)) | ((c) & ((a) | (b))))

#define SHA256_RND(a, b, c, d, e, f, g, h, j) {                                          \
    if (i) W[j] += S256_s1(W[(j + 14) & 15]) + W[(j + 9) & 15] + S256_s0(W[(j + 1) & 15]); \
    u32 t1 = h + S256_S1(e) + SHA_CH(e, f, g) + K256[i + j] + W[j];                     \
    d += t1; h = t1 + S256_S0(a) + SHA_MAJ(a, b, c); }

// st += compress(st, W); W is clobbered
__device__ __forceinline__ void sha256_compress(u32 st[8], u32 W[16]) {
    u32 a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma unroll 1
    for (int i = 0; i < 64; i += 16) {
        SHA256_RND(a, b, c, d, e, f, g, h, 0);  SHA256_RND(h, a, b, c, d, e, f, g, 1);
        SHA256_RND(g, h, a, b, c, d, e, f, 2);  SHA256_RND(f, g, h, a, b, c, d, e, 3);
        SHA256_RND(e, f, g, h, a, b, c, d, 4);  SHA256_RND(d, e, f, g, h, a, b, c, 5);
        SHA256_RND(c, d, e, f, g, h, a, b, 6);  SHA256_RND(b, c, d, e, f, g, h, a, 7);
        SHA256_RND(a, b, c, d, e, f, g, h, 8);  SHA256_RND(h, a, b, c, d, e, f, g, 9);
        SHA256_RND(g, h, a, b, c, d, e, f, 10); SHA256_RND(f, g, h, a, b, c, d, e, 11);
        SHA256_RND(e, f, g, h, a, b, c, d, 12); SHA256_RND(d, e, f, g, h, a, b, c, 13);
        SHA256_RND(c, d, e, f, g, h, a, b, 14); SHA256_RND(b, c, d, e, f, g, h, a, 15);
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// ------------------------------------------------------------------ SHA-512
__constant__ u64 K512[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL};

#define SHA512_IV0 0x6a09e667f3bcc908ULL
#define SHA512_IV1 0xbb67ae8584caa73bULL
#define SHA512_IV2 0x3c6ef372fe94f82bULL
#define SHA512_IV3 0xa54ff53a5f1d36f1ULL
#define SHA512_IV4 0x510e527fade682d1ULL
#define SHA512_IV5 0x9b05688c2b3e6c1fULL
#define SHA512_IV6 0x1f83d9abfb41bd6bULL
#define SHA512_IV7 0x5be0cd19137e2179ULL

__device__ __forceinline__ void sha512_init(u64 st[8]) {
    st[0] = SHA512_IV0; st[1] = SHA512_IV1; st[2] = SHA512_IV2; st[3] = SHA512_IV3;
    st[4] = SHA512_IV4; st[5] = SHA512_IV5; st[6] = SHA512_IV6; st[7] = SHA512_IV7;
}

#define S512_S0(a) (rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39))
#define S512_S1(e) (rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41))
#define S512_s0(w) (rotr64(w, 1) ^ rotr64(w, 8) ^ shr64(w, 7))
#define S512_s1(w) (rotr64(w, 19) ^ rotr64(w, 61) ^ shr64(w, 6))

#define SHA512_RND(a, b, c, d, e, f, g, h, j) {                                          \
    if (i) W[j] += S512_s1(W[(j + 14) & 15]) + W[(j + 9) & 15] + S512_s0(W[(j + 1) & 15]); \
    u64 t1 = h + S512_S1(e) + SHA_CH(e, f, g) + K512[i + j] + W[j];                     \
    d += t1; h = t1 + S512_S0(a) + SHA_MAJ(a, b, c); }

#define SHA512_16ROUNDS                                                                       \
    SHA512_RND(a, b, c, d, e, f, g, h, 0);  SHA512_RND(h, a, b, c, d, e, f, g, 1);           \
    SHA512_RND(g, h, a, b, c, d, e, f, 2);  SHA512_RND(f, g, h, a, b, c, d, e, 3);           \
    SHA512_RND(e, f, g, h, a, b, c, d, 4);  SHA512_RND(d, e, f, g, h, a, b, c, 5);           \
    SHA512_RND(c, d, e, f, g, h, a, b, 6);  SHA512_RND(b, c, d, e, f, g, h, a, 7);           \
    SHA512_RND(a, b, c, d, e, f, g, h, 8);  SHA512_RND(h, a, b, c, d, e, f, g, 9);           \
    SHA512_RND(g, h, a, b, c, d, e, f, 10); SHA512_RND(f, g, h, a, b, c, d, e, 11);          \
    SHA512_RND(e, f, g, h, a, b, c, d, 12); SHA512_RND(d, e, f, g, h, a, b, c, 13);          \
    SHA512_RND(c, d, e, f, g, h, a, b, 14); SHA512_RND(b, c, d, e, f, g, h, a, 15);

// Small-code variant (rounds in a loop of 5 x 16), used for one-off hashes.
__device__ __forceinline__ void sha512_compress_rolled(u64 st[8], u64 W[16]) {
    u64 a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma unroll 1
    for (int i = 0; i < 80; i += 16) { SHA512_16ROUNDS }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// Fully unrolled variant: lets the compiler fold the constant padding words.
__device__ __forceinline__ void sha512_compress_full(u64 st[8], u64 W[16]) {
    u64 a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
#pragma unroll
    for (int i = 0; i < 80; i += 16) { SHA512_16ROUNDS }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

#ifndef PBKDF2_UNROLL
#define PBKDF2_UNROLL 1
#endif

// m = SHA512-compress(st, m || 0x80 || 0.. || len=1536 bits): the HMAC-SHA512 step
// for a 64-byte message when st is a precomputed ipad/opad midstate.
#if PBKDF2_GEN
#define SHA512_64(st, pre, m) sha512_64_gen(st, pre, m)
#else
#define SHA512_64(st, pre, m) sha512_64(st, m)
#endif
__device__ __forceinline__ void sha512_64(const u64 st[8], u64 m[8]) {
    u64 W[16] = {m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
                 0x8000000000000000ULL, 0, 0, 0, 0, 0, 0, 1536};
    u64 s[8] = {st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]};
#if PBKDF2_UNROLL
    sha512_compress_full(s, W);
#else
    sha512_compress_rolled(s, W);
#endif
#pragma unroll
    for (int k = 0; k < 8; k++) m[k] = s[k];
}

#define HMAC_IPAD 0x3636363636363636ULL
#define HMAC_OPAD 0x5c5c5c5c5c5c5c5cULL
