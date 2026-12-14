// Public key -> address -> score against the search rules. Shared by the seed-phrase and the
// private-key search kernels.
//
// An address travels in two forms:
//   a[0..4] - its 20 bytes exactly as they sit in the Keccak output lanes (a[0] & 0xff is byte 0);
//   w[0..4] - the same bytes as big-endian words (w[0] >> 24 is byte 0), used by the rules.

#define MAX_RULES 8

enum { KIND_PATTERN = 1, KIND_RUN = 2, KIND_COUNT = 3 };
enum { POS_START = 0, POS_END = 1, POS_ANY = 2, POS_BOTH = 3 };
enum { CLASS_DIGIT = 1, CLASS_LETTER = 2, CLASS_SET = 3 };   // values of Rule.ch besides a character code

struct Rule {
    u32 kind, pos, icase, len, ch, thr, pad0, pad1;
    u8 pat[48];           // pattern ('?' = any char); lowercased by the host when icase.
                          // ch == CLASS_SET (run / count of several characters): two 128-bit maps, bit =
                          // character code: pat[0..15] as given, pat[16..31] folded by | 0x20
};

// The character map of a CLASS_SET rule in registers. Address characters are 0x30..0x7a, so only the
// words for the codes 32..63, 64..95 and 96..127 are needed, and the lookup is two selects and a shift -
// no memory access per character (the threads of a warp look at different characters).
struct SetMap { u32 w1, w2, w3; };
__device__ __forceinline__ SetMap set_map(const Rule &R, bool fold) {
    const u32 *q = (const u32 *)R.pat + (fold ? 4 : 0);
    SetMap m = {q[1], q[2], q[3]};
    return m;
}
// is character c (already folded when the map is the folded one) in the set?
__device__ __forceinline__ bool in_set(const SetMap &m, u8 c) {
    const u32 w = (c & 0x40) ? ((c & 0x20) ? m.w3 : m.w2) : m.w1;
    return (w >> (c & 31)) & 1;
}
// step: private-key mode only - which key of the thread's chain (see keysearch.cu)
struct Hit { u32 gid, rule, score, step; };

__constant__ Rule g_rules[MAX_RULES];
__constant__ u32 g_nrules;
__constant__ u32 g_need_checksum;   // ETH: some rule compares EIP-55 mixed case

// Cheap necessary condition per rule, evaluated on the raw 20-byte address (5 big-endian words)
// before any string is built; computed by the host for the rule's current threshold.
#define PF_MAXIV 32
enum { PF_NONE = 0, PF_MASK = 1, PF_RANGES = 2, PF_NEVER = 3, PF_EQ_HEAD = 4, PF_EQ_TAIL = 5, PF_TMOD = 6,
       PF_SET_HEAD = 7, PF_SET_TAIL = 8, PF_HEX_ANY = 9, PF_HEX_RUN = 10, PF_HEX_COUNT = 11,
       PF_TRON_RUN = 12, PF_HEX_BOTH = 13 };
struct Prefilter {
    u32 type, n, pad0, pad1;
    u32 mask[5], val[5];              // PF_MASK: (w & mask) == val  (ETH nibbles)
                                      // PF_SET_HEAD / TAIL: val[4] = the allowed hex digits, one bit each
    u32 lo[PF_MAXIV][5], hi[PF_MAXIV][5];   // PF_RANGES: w in [lo, hi] for some k < n  (TRON prefixes)
                                            // PF_TMOD: n 64-bit K values packed from lo on (TRON endings)
};
__constant__ Prefilter g_pf[MAX_RULES];

// TRON endings (see "TRON endings" in patterns.py): the last k characters of an address are N mod 58^k,
// N = (0x41 * 2^160 + A) * 2^32 + checksum. With M = 58^k and s = (A * 2^32) mod M, a wanted ending can
// only come out if (s + K) mod M < 2^32 for its constant K - a test on the raw address, no SHA-256.
#define TMOD_MAXT 64
struct TronMod {
    u64 M[5];             // 16M, 8M, 4M, 2M, M
    u32 n, pad;           // endings of all rules together; 0 = no rule uses the test
    u64 K[TMOD_MAXT];
};
__constant__ TronMod g_tmod;
__device__ u64 g_tmod_tab[20 * 256];      // [byte position * 256 + byte value] = (byte * 256^(19-pos) * 2^32) mod M

// s = (A * 2^32) mod M. BE: the address as big-endian words, else as it sits in the Keccak lanes.
template <bool BE>
__device__ __forceinline__ u64 tron_mod_sum(const u32 a[5]) {
    u64 s = 0;
#pragma unroll
    for (int j = 0; j < 20; j++) {
        const int sh = BE ? 24 - 8 * (j & 3) : 8 * (j & 3);
        s += g_tmod_tab[j * 256 + ((a[j >> 2] >> sh) & 0xff)];
    }
#pragma unroll
    for (int i = 0; i < 5; i++) {         // s < 20 M: subtract 16M, 8M, .. M where it fits (d wraps if not)
        u64 d = s - g_tmod.M[i];
        s = d < s ? d : s;
    }
    return s;
}

__device__ __forceinline__ bool tron_mod_fits(u64 s, u64 K) {
    u64 t = s + K, d = t - g_tmod.M[4];
    t = d < t ? d : t;                    // (s + K) mod M
    return hi32(t) == 0;
}

__device__ __forceinline__ bool le160(const u32 a[5], const u32 b[5]) {
#pragma unroll
    for (int i = 0; i < 5; i++) if (a[i] != b[i]) return a[i] < b[i];
    return true;
}

__device__ __forceinline__ u32 nibble160(const u32 w[5], int k) {
    u32 word = w[0];
#pragma unroll
    for (int i = 1; i < 5; i++) if ((k >> 3) == i) word = w[i];
    return (word >> (28 - 4 * (k & 7))) & 15;
}

// Accumulate the next base-58 digit group with one carry from the previous group.
// Even at width 5 the sum is below 5*2^32*58^5 + 6*2^32 < 2^64.
__device__ __forceinline__ u64 tron_group(const u32 w[5], const u32 weights[6], u64 carry) {
    u64 sum = carry + weights[0];
#pragma unroll
    for (int i = 0; i < 5; i++) sum += (u64)w[i] * weights[i + 1];
    return sum;
}

// Any run of >=8 equal base58 digits contains a full aligned quartet at positions
// 4..7, 8..11, ... or 28..31, counted from the right. With checksum set to 0
// the quartet can rise by at most ceil((2^32-1)/58^(4*j)) when the real checksum
// is added. Repeated quartets are exactly the multiples of 1+58+58^2+58^3.
__device__ __forceinline__ bool tron_run_possible(const u32 w[5]) {
    constexpr u32 base = 58*58*58*58, step = (base - 1) / 57;
    u64 carry = 0;
    bool possible = false;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        u64 sum = tron_group(w, b58_w4[j], carry);
        carry = sum / base;
        if (j) {
            u32 digit = (u32)(sum % base);
            u32 delta = j == 1 ? 1 + 0xfffffffeu / base : 1;
            possible |= (digit + delta) % step <= delta;
        }
    }
    return possible;
}

__device__ bool prefilter_pass(const Prefilter &P, const u32 w[5]) {
    switch (P.type) {
    case PF_HEX_BOTH:  // level0_pass checked the necessary condition in key mode
        return true;
    case PF_TRON_RUN:
        return tron_run_possible(w);
    case PF_HEX_ANY: {
        bool ok = false;
#pragma unroll
        for (int i = 0; i < 5; i++) {
            u32 next = i < 4 ? w[i + 1] : 0;
#pragma unroll
            for (int j = 0; j < 8; j++)
                ok |= (__funnelshift_l(next, w[i], 4 * j) & P.mask[4]) == P.val[4];
        }
        return ok;
    }
    case PF_HEX_RUN: {
        // A run of >=7 contains four identical nibbles aligned on a halfword.
        bool ok = false;
#pragma unroll
        for (int i = 0; i < 5; i++) {
            u32 diff = w[i] ^ (w[i] >> 4);
            ok |= !(diff & 0x0fffu) | !(diff & 0x0fff0000u);
        }
        return ok;
    }
    case PF_HEX_COUNT: {
        u32 count = 0;
#pragma unroll
        for (int i = 0; i < 5; i++) {
            u32 x = w[i], q = x ^ P.val[4];
            // Hex letters have bit 3 and at least one of bits 1,2 set.
            u32 letters = x & ((x << 1) | (x << 2));
            u32 equal = ~(((q & 0x77777777u) + 0x77777777u) | q);
            count += __popc((P.mask[4] <= CLASS_LETTER ? letters : equal) & 0x88888888u);
        }
        return (P.mask[4] == CLASS_DIGIT ? 40 - count : count) >= P.n;
    }
    case PF_MASK:
#pragma unroll
        for (int i = 0; i < 5; i++) if ((w[i] & P.mask[i]) != P.val[i]) return false;
        return true;
    case PF_RANGES:
        for (u32 k = 0; k < P.n; k++) if (le160(P.lo[k], w) && le160(w, P.hi[k])) return true;
        return false;
    case PF_EQ_HEAD: {
        u32 f = w[0] >> 28;
        for (u32 k = 1; k < P.n; k++) if (nibble160(w, k) != f) return false;
        return true;
    }
    case PF_EQ_TAIL: {
        u32 l = w[4] & 15;
        for (u32 k = 1; k < P.n; k++) if (nibble160(w, 39 - k) != l) return false;
        return true;
    }
    case PF_SET_HEAD: {
        for (u32 k = 0; k < P.n; k++) if (!((P.val[4] >> nibble160(w, k)) & 1)) return false;
        return true;
    }
    case PF_SET_TAIL: {
        for (u32 k = 0; k < P.n; k++) if (!((P.val[4] >> nibble160(w, 39 - k)) & 1)) return false;
        return true;
    }
    case PF_TMOD: {
        const u64 s = tron_mod_sum<true>(w);
        const u32 *q = (const u32 *)P.lo;
        for (u32 k = 0; k < P.n; k++) if (tron_mod_fits(s, mk64(q[2 * k], q[2 * k + 1]))) return true;
        return false;
    }
    case PF_NEVER:
        return false;
    default:
        return true;
    }
}

// Level-0 filter of the private-key kernel, evaluated for every key: two 65536-bit maps indexed by the
// first and by the last 16 bits of the address. The host sets a bit for every value that some rule's
// prefilter could accept, so a key that misses both maps cannot match any rule.
#define L0_WORDS 2048
__device__ __forceinline__ bool level0_pass(const u32 *__restrict__ filt, const u32 a[5]) {
    u32 hd = __byte_perm(a[0], 0, 0x4401);     // bytes 0,1 as a big-endian number
    u32 tl = __byte_perm(a[4], 0, 0x4423);     // bytes 18,19
    u32 h = filt[hd >> 5] >> (hd & 31);
    u32 t = filt[L0_WORDS + (tl >> 5)] >> (tl & 31);
    return ((h | t) & 1) != 0;
}

// ------------------------------------------------------------------ Keccak-256 of a public key

#ifndef KECCAK_FUSE
#define KECCAK_FUSE 0
#endif
#ifndef KECCAK_UNROLL
#define KECCAK_UNROLL 23
#endif

#if KECCAK_FUSE
// Each lane's theta is a 3-input XOR. Force it to stay in one instruction per
// half instead of hoisting C[x-1] ^ rot(C[x+1]) and using two-input XORs.
__device__ __forceinline__ u64 theta_xor3(u64 a, u64 b, u64 c) {
    u32 lo, hi;
    asm("lop3.b32 %0,%1,%2,%3,0x96;" : "=r"(lo) : "r"(lo32(a)), "r"(lo32(b)), "r"(lo32(c)));
    asm("lop3.b32 %0,%1,%2,%3,0x96;" : "=r"(hi) : "r"(hi32(a)), "r"(hi32(b)), "r"(hi32(c)));
    return mk64(lo, hi);
}
#define KECCAK_APPLY_THETA() {                                                                \
    u64 R0 = rotl64(C1, 1), R1 = rotl64(C2, 1), R2 = rotl64(C3, 1);                          \
    u64 R3 = rotl64(C4, 1), R4 = rotl64(C0, 1);                                               \
    _Pragma("unroll") for (int y = 0; y < 25; y += 5) {                                       \
        s[y]     = theta_xor3(s[y],     C4, R0);                                              \
        s[y + 1] = theta_xor3(s[y + 1], C0, R1);                                              \
        s[y + 2] = theta_xor3(s[y + 2], C1, R2);                                              \
        s[y + 3] = theta_xor3(s[y + 3], C2, R3);                                              \
        s[y + 4] = theta_xor3(s[y + 4], C3, R4); } }
#endif
#define KECCAK_SPARSE_THETA() {                                                                \
    u64 D0 = C4 ^ rotl64(C1, 1), D1 = C0 ^ rotl64(C2, 1), D2 = C1 ^ rotl64(C3, 1);            \
    u64 D3 = C2 ^ rotl64(C4, 1), D4 = C3 ^ rotl64(C0, 1);                                     \
    _Pragma("unroll") for (int y = 0; y < 25; y += 5) {                                        \
        s[y] ^= D0; s[y + 1] ^= D1; s[y + 2] ^= D2; s[y + 3] ^= D3; s[y + 4] ^= D4; } }
#if !KECCAK_FUSE
#define KECCAK_APPLY_THETA() KECCAK_SPARSE_THETA()
#endif

#define KECCAK_THETA_RHO_PI_CHI_IOTA(rc, theta) {                                                     \
    u64 C0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20], C1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];    \
    u64 C2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22], C3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];    \
    u64 C4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];                                              \
    theta();                                                                                  \
    u64 tt = s[1];                                                                             \
    KECCAK_RP(10, 1);  KECCAK_RP(7, 3);   KECCAK_RP(11, 6);  KECCAK_RP(17, 10);                \
    KECCAK_RP(18, 15); KECCAK_RP(3, 21);  KECCAK_RP(5, 28);  KECCAK_RP(16, 36);                \
    KECCAK_RP(8, 45);  KECCAK_RP(21, 55); KECCAK_RP(24, 2);  KECCAK_RP(4, 14);                 \
    KECCAK_RP(15, 27); KECCAK_RP(23, 41); KECCAK_RP(19, 56); KECCAK_RP(13, 8);                 \
    KECCAK_RP(12, 25); KECCAK_RP(2, 43);  KECCAK_RP(20, 62); KECCAK_RP(14, 18);                \
    KECCAK_RP(22, 39); KECCAK_RP(9, 61);  KECCAK_RP(6, 20);  KECCAK_RP(1, 44);                 \
    _Pragma("unroll") for (int y = 0; y < 25; y += 5) {                                        \
        u64 b0 = s[y], b1 = s[y + 1], b2 = s[y + 2], b3 = s[y + 3], b4 = s[y + 4];             \
        s[y] = b0 ^ (~b1 & b2); s[y + 1] = b1 ^ (~b2 & b3); s[y + 2] = b2 ^ (~b3 & b4);        \
        s[y + 3] = b3 ^ (~b4 & b0); s[y + 4] = b4 ^ (~b0 & b1); }                              \
    s[0] ^= (rc); }

// The 32 big-endian bytes of a coordinate (8 little-endian limbs) as the halves of four Keccak lanes:
// lane i = L[2i] (low half) | L[2i+1] << 32.
__device__ __forceinline__ void coord_lanes(const u32 x[8], u32 L[8]) {
#pragma unroll
    for (int i = 0; i < 4; i++) { L[2 * i] = bswap32(x[7 - 2 * i]); L[2 * i + 1] = bswap32(x[6 - 2 * i]); }
}

// a = last 20 bytes of Keccak-256(x || y), with x and y given as lanes (coord_lanes). Kept in registers;
// the last round only computes the three output lanes the address needs.
__device__ __forceinline__ void keccak_addr(const u32 X[8], const u32 Y[8], u32 a[5]) {
    u64 s[25];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        s[i] = mk64(X[2 * i], X[2 * i + 1]);
        s[4 + i] = mk64(Y[2 * i], Y[2 * i + 1]);
    }
#pragma unroll
    for (int i = 8; i < 25; i++) s[i] = 0;
    s[8] = 0x01;
    s[16] = 0x8000000000000000ULL;
    // Most input lanes are zero. Let ptxas fold repeated terms before using
    // explicit XOR3 for the dense rounds. Peel to an exact multiple of the
    // unroll factor to keep branch checks outside all unrolled groups.
    KECCAK_THETA_RHO_PI_CHI_IOTA(KECCAK_RC[0], KECCAK_SPARSE_THETA)
#if KECCAK_UNROLL >= 22
#pragma unroll
    for (int r = 1; r < 23; r++) KECCAK_THETA_RHO_PI_CHI_IOTA(KECCAK_RC[r], KECCAK_APPLY_THETA)
#else
    constexpr int first = 1 + 22 % KECCAK_UNROLL;
#pragma unroll
    for (int r = 1; r < first; r++) KECCAK_THETA_RHO_PI_CHI_IOTA(KECCAK_RC[r], KECCAK_APPLY_THETA)
#pragma unroll KECCAK_UNROLL
    for (int r = first; r < 23; r++) KECCAK_THETA_RHO_PI_CHI_IOTA(KECCAK_RC[r], KECCAK_APPLY_THETA)
#endif
    u64 C0 = s[0] ^ s[5] ^ s[10] ^ s[15] ^ s[20], C1 = s[1] ^ s[6] ^ s[11] ^ s[16] ^ s[21];
    u64 C2 = s[2] ^ s[7] ^ s[12] ^ s[17] ^ s[22], C3 = s[3] ^ s[8] ^ s[13] ^ s[18] ^ s[23];
    u64 C4 = s[4] ^ s[9] ^ s[14] ^ s[19] ^ s[24];
    u64 B0 = s[0] ^ C4 ^ rotl64(C1, 1);
    u64 B1 = rotl64(s[6] ^ C0 ^ rotl64(C2, 1), 44);
    u64 B2 = rotl64(s[12] ^ C1 ^ rotl64(C3, 1), 43);
    u64 B3 = rotl64(s[18] ^ C2 ^ rotl64(C4, 1), 21);
    u64 B4 = rotl64(s[24] ^ C3 ^ rotl64(C0, 1), 14);
    u64 o1 = B1 ^ (~B2 & B3), o2 = B2 ^ (~B3 & B4), o3 = B3 ^ (~B4 & B0);
    a[0] = hi32(o1); a[1] = lo32(o2); a[2] = hi32(o2); a[3] = lo32(o3); a[4] = hi32(o3);
}

// ------------------------------------------------------------------ address bodies
__device__ __forceinline__ u8 b58_char(u32 d) {
    if (d < 9) return '1' + d;
    if (d < 17) return 'A' + (d - 9);
    if (d < 22) return 'J' + (d - 17);
    if (d < 33) return 'P' + (d - 22);
    if (d < 44) return 'a' + (d - 33);
    return 'm' + (d - 44);
}

__device__ __forceinline__ void eth_lower(const u32 w[5], u8 low[40]) {
#pragma unroll
    for (int i = 0; i < 40; i++) {
        u32 nib = (w[i >> 3] >> (28 - 4 * (i & 7))) & 15;
        low[i] = nib < 10 ? '0' + nib : 'a' + nib - 10;
    }
}

// EIP-55 mixed case: keccak of the lowercase hex string
__device__ void eth_cased(const u8 low[40], u8 cas[40]) {
    u64 st[25];
#pragma unroll
    for (int i = 0; i < 25; i++) st[i] = 0;
#pragma unroll
    for (int j = 0; j < 5; j++) {
        u64 v = 0;
#pragma unroll
        for (int b = 0; b < 8; b++) v |= (u64)low[8 * j + b] << (8 * b);
        st[j] = v;
    }
    st[5] = 0x01;
    st[16] = 0x8000000000000000ULL;
    keccakf(st);
#pragma unroll
    for (int i = 0; i < 40; i++) {
        u32 hb = (u32)(st[(i >> 1) >> 3] >> (((i >> 1) & 7) * 8)) & 0xff;
        u32 hn = (i & 1) ? (hb & 15) : (hb >> 4);
        cas[i] = (low[i] >= 'a' && hn >= 8) ? low[i] - 32 : low[i];
    }
}

// TRON: base58check(0x41 || addr20 || sha256d[0..4]); body = the 33 chars after the leading 'T'
__device__ void tron_body(const u32 w[5], u8 cas[33]) {
    u32 h1[8], Wd[16];
    sha256_init(h1);
    Wd[0] = 0x41000000u | (w[0] >> 8);
#pragma unroll
    for (int j = 1; j < 5; j++) Wd[j] = (w[j - 1] << 24) | (w[j] >> 8);
    Wd[5] = (w[4] << 24) | 0x00800000u;
#pragma unroll
    for (int j = 6; j < 15; j++) Wd[j] = 0;
    Wd[15] = 21 * 8;
    sha256_compress(h1, Wd);
    u32 h2[8];
    sha256_init(h2);
#pragma unroll
    for (int j = 0; j < 8; j++) Wd[j] = h1[j];
    Wd[8] = 0x80000000u;
#pragma unroll
    for (int j = 9; j < 15; j++) Wd[j] = 0;
    Wd[15] = 256;
    sha256_compress(h2, Wd);

    u32 L[7];
    L[0] = 0x41;
#pragma unroll
    for (int j = 0; j < 5; j++) L[1 + j] = w[j];
    L[6] = h2[0];
    u8 dig[35];
#pragma unroll
    for (int r = 0; r < 7; r++) {
        u64 rem = 0;
#pragma unroll
        for (int j = 0; j < 7; j++) {
            u64 cur = (rem << 32) | L[j];
            L[j] = (u32)(cur / 656356768ULL);   // 58^5
            rem = cur % 656356768ULL;
        }
        u32 rr = (u32)rem;
#pragma unroll
        for (int d = 0; d < 5; d++) { dig[r * 5 + d] = rr % 58; rr /= 58; }
    }
    // address = dig[33..0] (dig[33] is always 'T')
#pragma unroll
    for (int i = 0; i < 33; i++) cas[i] = b58_char(dig[32 - i]);
}

// ------------------------------------------------------------------ scoring
// fold: compare case-insensitively (x | 0x20 maps letters to lowercase and leaves digits alone)
template <int BL>
__device__ u32 score_one(const Rule &R, const u8 *s, bool fold) {
    const u8 F = fold ? 0x20 : 0;
    u32 sc = 0;
    if (R.kind == KIND_PATTERN) {
        int len = R.len;
        if (R.pos == POS_START) {
            for (int k = 0; k < len; k++) { u8 p = R.pat[k]; if (p != '?' && (p | F) != (s[k] | F)) break; sc++; }
        } else if (R.pos == POS_END) {
            int off = BL - len;
            for (int k = len - 1; k >= 0; k--) { u8 p = R.pat[k]; if (p != '?' && (p | F) != (s[off + k] | F)) break; sc++; }
        } else {
            for (int off = 0; off + len <= BL && !sc; off++) {
                int k = 0;
                for (; k < len; k++) { u8 p = R.pat[k]; if (p != '?' && (p | F) != (s[off + k] | F)) break; }
                if (k == len) sc = len;
            }
        }
    } else if (R.kind == KIND_RUN) {
        if (R.pos == POS_START || R.pos == POS_END || R.pos == POS_BOTH) {
            // lead(c) + trail(c); START/END use one side only
            u32 best = 0;
            for (int side = 0; side < 2; side++) {
                u8 c = (R.ch ? (u8)R.ch : (side == 0 ? s[0] : s[BL - 1])) | F;
                u32 lead = 0, trail = 0;
                if (R.pos != POS_END) while (lead < BL && (s[lead] | F) == c) lead++;
                if (R.pos != POS_START) while (trail < BL && (s[BL - 1 - trail] | F) == c) trail++;
                u32 v = lead + trail;
                if (v > BL) v = BL;
                if (v > best) best = v;
                if (R.ch) break;
            }
            sc = best;
        } else {
            u32 cur = 0;
            u8 prev = 0;
            const u8 want = (u8)R.ch | F;
            for (int k = 0; k < BL; k++) {
                u8 c = s[k] | F;
                if (R.ch && c != want) { cur = 0; prev = 0; continue; }
                cur = (c == prev) ? cur + 1 : 1;
                prev = c;
                if (cur > sc) sc = cur;
            }
        }
    } else if (R.kind == KIND_COUNT) {
        const u8 want = (u8)R.ch | F;
        for (int k = 0; k < BL; k++) {
            u8 c = s[k] | F;
            bool m = R.ch == CLASS_DIGIT ? (c >= '0' && c <= '9')
                   : R.ch == CLASS_LETTER ? (c >= 'A')
                   : (c == want);
            sc += m;
        }
    }
    return sc;
}

// Run / count rules over a set of characters (Rule.ch == CLASS_SET): any mix of the characters counts.
// Kept apart from score_one and out of line on purpose: with this code inside score_one the compiler
// laid the other rule kinds out worse and they ran 5-15% slower.
template <int BL>
__device__ __noinline__ u32 score_set(u32 r, const u8 *s, bool fold) {
    const Rule &R = g_rules[r];
    const u8 F = fold ? 0x20 : 0;
    const SetMap m = set_map(R, fold);
    u32 sc = 0;
    if (R.kind == KIND_COUNT) {
        for (int k = 0; k < BL; k++) sc += in_set(m, s[k] | F);
    } else if (R.pos == POS_ANY) {
        u32 cur = 0;
        for (int k = 0; k < BL; k++) {
            cur = in_set(m, s[k] | F) ? cur + 1 : 0;
            if (cur > sc) sc = cur;
        }
    } else {
        u32 lead = 0, trail = 0;
        if (R.pos != POS_END) while (lead < BL && in_set(m, s[lead] | F)) lead++;
        if (R.pos != POS_START) while (trail < BL && in_set(m, s[BL - 1 - trail] | F)) trail++;
        sc = lead + trail;
        if (sc > BL) sc = BL;
    }
    return sc;
}

// score of rule r for the address body s
template <int BL>
__device__ __forceinline__ u32 score_rule(u32 r, const u8 *s, bool fold) {
    const Rule &R = g_rules[r];
    if (R.kind != KIND_PATTERN && R.ch == CLASS_SET) return score_set<BL>(r, s, fold);
    return score_one<BL>(R, s, fold);
}

// Append the hits of one address (rule, score pairs) to the result buffer.
// This is the only code with an atomic, and it is kept out of every loop and out of match_address on
// purpose: the compiler puts a YIELD next to an atomic (into the loop around it, else at the function
// entry), and a YIELD executed by a few threads of a warp parks the whole warp for a long time. With
// the atomic inside the rule loop, four rules that each let 0.003% of the keys through ran 5x slower.
__device__ __noinline__ void report_hits(const u32 *hrule, const u32 *hscore, u32 nh, u32 gid, u32 step,
                                         Hit *hits, u32 *hit_count, u32 max_hits) {
    const u32 slot = atomicAdd(hit_count, nh);
#pragma unroll
    for (u32 i = 0; i < MAX_RULES; i++) {
        if (i < nh && slot + i < max_hits) { Hit h = {gid, hrule[i], hscore[i], step}; hits[slot + i] = h; }
    }
}

// Score every rule for a 20-byte address (big-endian words) and report hits. For ETH the EIP-55
// casing (a second Keccak) is only computed when a case-sensitive rule already passes
// case-insensitively - its case-sensitive score can never be higher.
template <int NET>
__device__ __noinline__ void match_address(const u32 w[5], u32 gid, u32 step, Hit *hits, u32 *hit_count, u32 max_hits) {
    u32 pass = 0;
#pragma unroll 1
    for (u32 r = 0; r < g_nrules; r++) if (prefilter_pass(g_pf[r], w)) pass |= 1u << r;
    if (!pass) return;   // the common case: no string building, no base58, no second Keccak

    u32 nh = 0, hrule[MAX_RULES], hscore[MAX_RULES];
    if (NET == 0) {
        u8 low[40], cas[40];
        bool have_cas = false;
        eth_lower(w, low);
#pragma unroll 1
        for (u32 r = 0; r < g_nrules; r++) {
            if (!(pass >> r & 1)) continue;
            const Rule &R = g_rules[r];
            u32 sc = score_rule<40>(r, low, true);
            if (!R.icase && sc && sc >= R.thr) {
                if (!have_cas) { eth_cased(low, cas); have_cas = true; }
                sc = score_rule<40>(r, cas, false);
            }
            if (sc && sc >= R.thr) { hrule[nh] = r; hscore[nh] = sc; nh++; }
        }
    } else {
        u8 cas[33];
        tron_body(w, cas);
#pragma unroll 1
        for (u32 r = 0; r < g_nrules; r++) {
            if (!(pass >> r & 1)) continue;
            const Rule &R = g_rules[r];
            u32 sc = score_rule<33>(r, cas, R.icase);
            if (sc && sc >= R.thr) { hrule[nh] = r; hscore[nh] = sc; nh++; }
        }
    }
    if (nh) report_hits(hrule, hscore, nh, gid, step, hits, hit_count, max_hits);
}
