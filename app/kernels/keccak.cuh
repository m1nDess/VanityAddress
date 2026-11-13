// Keccak-f[1600] (Ethereum's Keccak-256 uses rate 136, pad 0x01..0x80).
__constant__ u64 KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL, 0x8000000080008000ULL,
    0x000000000000808BULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008AULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

#define KECCAK_RP(j, r) { u64 bb = s[j]; s[j] = rotl64(tt, r); tt = bb; }

__device__ __noinline__ void keccakf(u64 *st) {
    u64 s[25];
#pragma unroll
    for (int k = 0; k < 25; k++) s[k] = st[k];
#pragma unroll 1
    for (int r = 0; r < 24; r++) {
        u64 C[5];
#pragma unroll
        for (int x = 0; x < 5; x++) C[x] = s[x] ^ s[x + 5] ^ s[x + 10] ^ s[x + 15] ^ s[x + 20];
#pragma unroll
        for (int x = 0; x < 5; x++) {
            u64 D = C[(x + 4) % 5] ^ rotl64(C[(x + 1) % 5], 1);
#pragma unroll
            for (int y = 0; y < 25; y += 5) s[x + y] ^= D;
        }
        u64 tt = s[1];
        KECCAK_RP(10, 1);  KECCAK_RP(7, 3);   KECCAK_RP(11, 6);  KECCAK_RP(17, 10);
        KECCAK_RP(18, 15); KECCAK_RP(3, 21);  KECCAK_RP(5, 28);  KECCAK_RP(16, 36);
        KECCAK_RP(8, 45);  KECCAK_RP(21, 55); KECCAK_RP(24, 2);  KECCAK_RP(4, 14);
        KECCAK_RP(15, 27); KECCAK_RP(23, 41); KECCAK_RP(19, 56); KECCAK_RP(13, 8);
        KECCAK_RP(12, 25); KECCAK_RP(2, 43);  KECCAK_RP(20, 62); KECCAK_RP(14, 18);
        KECCAK_RP(22, 39); KECCAK_RP(9, 61);  KECCAK_RP(6, 20);  KECCAK_RP(1, 44);
#pragma unroll
        for (int y = 0; y < 25; y += 5) {
            u64 b0 = s[y], b1 = s[y + 1], b2 = s[y + 2], b3 = s[y + 3], b4 = s[y + 4];
            s[y] = b0 ^ (~b1 & b2); s[y + 1] = b1 ^ (~b2 & b3); s[y + 2] = b2 ^ (~b3 & b4);
            s[y + 3] = b3 ^ (~b4 & b0); s[y + 4] = b4 ^ (~b0 & b1);
        }
        s[0] ^= KECCAK_RC[r];
    }
#pragma unroll
    for (int k = 0; k < 25; k++) st[k] = s[k];
}
