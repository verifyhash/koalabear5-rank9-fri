#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <vector>
#include <chrono>
#include <immintrin.h>

// ============================================================================
// VerifyHash: KoalaBear^5 (F_p[x] / (x^5 + x^2 - 1)) FRI Dot-Product Shootout
// Scalar + Real AVX2 (8-lane u32 __m256i) Benchmark:
//   1. SB25-Canon  : 25M canonical schoolbook + deferred 9-add reduction
//   2. SB25-Del4   : 25M delayed-u64 schoolbook (6.25 branchless mont_red_4prod/iter)
//   3. M13-Alt-Del4: 13M Montgomery Full Alt-Basis Delayed-4R + hoisted W13
//   4. R9-Onl-Del4 : Rank-9 Two-Sided Online U9 + Delayed-4R + hoisted W9 (neg control)
//   5. R9-Alt-Del4 : Rank-9 Full Alt-Basis Delayed-4R + hoisted W9 (Horner vs par-cmul)
//   6. R9-Alt-Del2 : Rank-9 Full Alt-Basis Delayed-2R (additive mont_red_2prod, zero underflow!)
// ============================================================================

static constexpr uint32_t P          = 2130706433u; // 0x7F000001 = 127 * 2^24 + 1
static constexpr uint64_t P_U64      = P;
static constexpr uint32_t MU         = 0x81000001u; //  P^-1 mod 2^32 (subtractive mont_red_4prod)
static constexpr uint32_t QINVNEG    = 0x7EFFFFFFu; // -P^-1 mod 2^32 (additive mont_red_2prod)
static constexpr uint32_t R_MOD_P    = 0x01FFFFFEu; // 2^32 mod P
static constexpr uint32_t R2         = 0x17F7EFE4u; // 2^64 mod P

// Precomputed Montgomery-form constants for structured W9 = R * E9^-1 decode:
static constexpr uint32_t MONT_INV2    = 0x00FFFFFFu;
static constexpr uint32_t MONT_INV45   = 0x000B60B6u;
static constexpr uint32_t MONT_INV12   = 0x3FAAAAABu;
static constexpr uint32_t MONT_INV2835 = 0x0E1CA003u;
static constexpr uint32_t MONT_63      = 0x7DFFFF82u;
static constexpr uint32_t MONT_65      = 0x02FFFF7Du;
static constexpr uint32_t MONT_256     = 0x03FFFDFCu;
static constexpr uint32_t MONT_16      = 0x1FFFFFE0u;
static constexpr uint32_t MONT_4096    = 0x3FFFDFC0u;
static constexpr uint32_t MONT_65536   = 0x07FDFBF8u;

// ---- Scalar KoalaBear Montgomery ops ----
static inline uint32_t kb_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    uint32_t d = s - P;
    return (s >= P) ? d : s;
}
static inline uint32_t kb_sub(uint32_t a, uint32_t b) {
    uint32_t d = a - b;
    return (a < b) ? (d + P) : d;
}
static inline uint32_t kb_dbl(uint32_t a) { return kb_add(a, a); }
static inline uint32_t kb_halve(uint32_t a) {
    return (a + ((a & 1u) ? P : 0u)) >> 1;
}
static inline uint32_t kb_div4(uint32_t a) { return kb_halve(kb_halve(a)); }
static inline uint32_t kb_mul4(uint32_t a) { return kb_dbl(kb_dbl(a)); }
static inline uint32_t kb_mul16(uint32_t a) { return kb_mul4(kb_mul4(a)); }

// Branchless 4-product subtractive Montgomery reduction: exact for x <= 4*(P-1)^2 < 2^64!
static inline uint32_t mont_red_4prod(uint64_t x) {
    uint32_t q = (uint32_t)x * MU;
    uint64_t qp = (uint64_t)q * P_U64;
    uint32_t hi = (uint32_t)((x - qp) >> 32);
    uint32_t r_under = hi + P;
    uint32_t r_over  = (hi >= P) ? (hi - P) : hi;
    return (x < qp) ? r_under : r_over;
}
// Overflow-free additive 2-product Montgomery reduction: exact for x <= 2*(P-1)^2!
static inline uint32_t mont_red_2prod(uint64_t x) {
    uint32_t q = (uint32_t)x * QINVNEG;
    uint32_t r = (uint32_t)((x + (uint64_t)q * P_U64) >> 32);
    return (r >= P) ? (r - P) : r;
}
static inline uint32_t kb_mul(uint32_t a, uint32_t b) {
    return mont_red_2prod((uint64_t)a * b);
}

// ---- Scalar Encoders & Decoders ----
static inline std::array<uint32_t, 9> encode_u9_scalar(const std::array<uint32_t, 5>& a) {
    uint32_t a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4];
    uint32_t s04 = kb_add(a0, a4);
    uint32_t e1  = kb_add(s04, a2);
    uint32_t o1  = kb_add(a1, a3);
    uint32_t u1  = kb_add(e1, o1);
    uint32_t u2  = kb_sub(e1, o1);

    uint32_t q4  = kb_mul4(a4);
    uint32_t e2  = kb_add(kb_mul4(kb_add(q4, a2)), a0);
    uint32_t q3  = kb_mul4(a3);
    uint32_t o2  = kb_dbl(kb_add(q3, a1));
    uint32_t u3  = kb_add(e2, o2);
    uint32_t u4  = kb_sub(e2, o2);

    uint32_t q0  = kb_mul4(a0);
    uint32_t eh  = kb_add(kb_mul4(kb_add(q0, a2)), a4);
    uint32_t q1  = kb_mul4(a1);
    uint32_t oh  = kb_dbl(kb_add(q1, a3));
    uint32_t u5  = kb_add(eh, oh);
    uint32_t u6  = kb_sub(eh, oh);

    uint32_t s0  = kb_add(a0, q1);
    uint32_t s2  = kb_add(a2, kb_mul4(kb_add(a3, q4)));
    uint32_t u7  = kb_add(s0, kb_mul16(s2));
    return {a0, u1, u2, u3, u4, u5, u6, u7, a4};
}

template<bool PAR_CMUL>
static inline std::array<uint32_t, 5> decode_w9_scalar(const std::array<uint32_t, 9>& y,
                                                        uint32_t m16, uint32_t m256, uint32_t m4096, uint32_t m65536) {
    uint32_t c0 = y[0], c8 = y[8];
    uint32_t e1 = kb_sub(kb_sub(kb_halve(kb_add(y[1], y[2])), c0), c8);
    uint32_t c8_256 = kb_mul(c8, m256);
    uint32_t c0_256 = kb_mul(c0, m256);
    uint32_t e2_t = kb_div4(kb_sub(kb_sub(kb_halve(kb_add(y[3], y[4])), c0), c8_256));
    uint32_t eh_t = kb_div4(kb_sub(kb_sub(kb_halve(kb_add(y[5], y[6])), c0_256), c8));

    uint32_t e1_4 = kb_mul4(e1);
    uint32_t qa = kb_sub(e2_t, e1_4);
    uint32_t qb = kb_sub(eh_t, e1_4);
    uint32_t c2 = kb_mul(kb_add(kb_mul4(qb), qa), MONT_INV45);
    uint32_t c6 = kb_mul(kb_add(kb_mul4(qa), qb), MONT_INV45);
    uint32_t c4 = kb_sub(kb_sub(e1, c2), c6);

    uint32_t o1 = kb_halve(kb_sub(y[1], y[2]));
    uint32_t o2 = kb_div4(kb_sub(y[3], y[4]));
    uint32_t oh = kb_div4(kb_sub(y[5], y[6]));
    uint32_t even_at_4;
    if constexpr (PAR_CMUL) {
        // 4 parallel cmuls!
        uint32_t t2 = kb_mul(c2, m16);
        uint32_t t4 = kb_mul(c4, m256);
        uint32_t t6 = kb_mul(c6, m4096);
        uint32_t t8 = kb_mul(c8, m65536);
        even_at_4 = kb_add(kb_add(c0, t2), kb_add(kb_add(t4, t6), t8));
    } else {
        even_at_4 = kb_add(c0, kb_mul16(kb_add(c2, kb_mul16(kb_add(c4, kb_mul16(kb_add(c6, kb_mul16(c8))))))));
    }
    uint32_t o4 = kb_div4(kb_sub(y[7], even_at_4));

    uint32_t s35 = kb_mul(kb_sub(kb_sub(kb_mul(o1, MONT_65), o2), oh), MONT_INV45);
    uint32_t u1  = kb_sub(o2, o1);
    uint32_t u2  = kb_sub(o4, o1);
    uint32_t s35_3  = kb_add(kb_dbl(s35), s35);
    uint32_t w1     = kb_sub(u1, s35_3);
    uint32_t s35_15 = kb_add(kb_mul4(s35_3), s35_3);
    uint32_t w2     = kb_sub(u2, s35_15);
    uint32_t w1_20  = kb_mul4(kb_add(kb_mul4(w1), w1));
    uint32_t c7 = kb_mul(kb_sub(w2, w1_20), MONT_INV2835);
    uint32_t c5 = kb_mul(kb_sub(w1, kb_mul(c7, MONT_63)), MONT_INV12);
    uint32_t c3 = kb_sub(s35, c5);
    uint32_t c1 = kb_sub(kb_sub(o1, s35), c7);

    return {
        kb_sub(kb_add(c0, c5), c8),
        kb_add(c1, c6),
        kb_add(kb_add(kb_sub(c2, c5), c7), c8),
        kb_add(kb_sub(c3, c6), c8),
        kb_sub(c4, c7)
    };
}

static inline std::array<uint32_t, 13> encode_u13_scalar(const std::array<uint32_t, 5>& a) {
    uint32_t a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4];
    uint32_t t01  = kb_add(a0, a1);
    uint32_t t34  = kb_add(a3, a4);
    uint32_t t04  = kb_add(a0, a4);
    uint32_t t02  = kb_add(a0, a2);
    uint32_t tA   = kb_sub(t02, a3);
    uint32_t tD   = kb_add(tA, a4);
    uint32_t tF   = kb_add(tD, a1);
    uint32_t t014 = kb_add(t04, a1);
    uint32_t tE   = kb_sub(t014, a3);
    uint32_t tC   = kb_add(t014, a2);
    uint32_t tB   = kb_sub(tC, a0);
    return {a0, a1, a3, a4, t01, t34, t04, tA, tB, tC, tD, tE, tF};
}

static inline std::array<uint32_t, 5> decode_w13_scalar(const std::array<uint32_t, 13>& m) {
    uint32_t P0=m[0], P1=m[1], P3=m[2], P4=m[3], P01=m[4], P34=m[5], P04=m[6];
    uint32_t A=m[7], B=m[8], C=m[9], D=m[10], E=m[11], F=m[12];
    uint32_t c0 = P0, c8 = P4;
    uint32_t c1 = kb_sub(kb_sub(P01, P0), P1);
    uint32_t c7 = kb_sub(kb_sub(P34, P3), P4);
    uint32_t s04 = kb_sub(kb_sub(P04, P0), P4);
    uint32_t s02 = kb_sub(kb_sub(kb_sub(kb_sub(C, B), P0), c1), s04);
    uint32_t c2 = kb_add(s02, P1);
    uint32_t s24 = kb_sub(kb_add(kb_sub(kb_sub(D, A), P4), c7), s04);
    uint32_t c6 = kb_add(s24, P3);
    uint32_t cf = kb_sub(C, F);
    uint32_t c4 = kb_add(kb_sub(kb_sub(kb_sub(kb_add(A, cf), P0), s02), c7), s04);
    uint32_t c3 = kb_sub(kb_add(kb_add(kb_sub(kb_sub(F, D), E), P04), P3), c7);
    uint32_t c5 = kb_add(kb_sub(kb_sub(kb_add(cf, E), P01), P04), P0);
    return {
        kb_sub(kb_add(c0, c5), c8),
        kb_add(c1, c6),
        kb_add(kb_add(kb_sub(c2, c5), c7), c8),
        kb_add(kb_sub(c3, c6), c8),
        kb_sub(c4, c7)
    };
}

// ============================================================================
// REAL AVX2 (8-lane u32 __m256i) KoalaBear Primitives
// ============================================================================
static inline __m256i avx2_add(__m256i a, __m256i b, __m256i vP) {
    __m256i s = _mm256_add_epi32(a, b);
    __m256i d = _mm256_sub_epi32(s, vP);
    return _mm256_min_epu32(s, d);
}
static inline __m256i avx2_sub(__m256i a, __m256i b, __m256i vP) {
    __m256i d = _mm256_sub_epi32(a, b);
    __m256i s = _mm256_add_epi32(d, vP);
    return _mm256_min_epu32(d, s);
}
static inline __m256i avx2_dbl(__m256i a, __m256i vP) { return avx2_add(a, a, vP); }
static inline __m256i avx2_mul4(__m256i a, __m256i vP) { return avx2_dbl(avx2_dbl(a, vP), vP); }
static inline __m256i avx2_mul16(__m256i a, __m256i vP) { return avx2_mul4(avx2_mul4(a, vP), vP); }

// Branchless AVX2 4-product subtractive Montgomery reduction for (acc_evn, acc_odd) holding 4+4 u64 sums!
static inline __m256i avx2_mont_red_4prod(__m256i evn, __m256i odd, __m256i vP, __m256i vMU, __m256i vSign) {
    // Even 4 lanes (u64)
    __m256i q_e  = _mm256_mul_epu32(evn, vMU);
    __m256i qp_e = _mm256_mul_epu32(q_e, vP);
    __m256i df_e = _mm256_sub_epi64(evn, qp_e);
    __m256i hi_e = _mm256_srli_epi64(df_e, 32);
    // Unsigned compare: qp_e > evn via XOR sign bit
    __m256i und_e = _mm256_cmpgt_epi64(_mm256_xor_si256(qp_e, vSign), _mm256_xor_si256(evn, vSign));
    __m256i r_e   = _mm256_add_epi32(hi_e, _mm256_and_si256(und_e, vP));

    // Odd 4 lanes (u64)
    __m256i q_o  = _mm256_mul_epu32(odd, vMU);
    __m256i qp_o = _mm256_mul_epu32(q_o, vP);
    __m256i df_o = _mm256_sub_epi64(odd, qp_o);
    __m256i hi_o = _mm256_srli_epi64(df_o, 32);
    __m256i und_o = _mm256_cmpgt_epi64(_mm256_xor_si256(qp_o, vSign), _mm256_xor_si256(odd, vSign));
    __m256i r_o   = _mm256_add_epi32(hi_o, _mm256_and_si256(und_o, vP));

    // Interleave even (low 32) and odd (shifted to high 32) into 8x u32, then canonicalize r >= P -> r - P!
    __m256i r_o_hi = _mm256_slli_epi64(r_o, 32);
    __m256i packed = _mm256_blend_epi32(r_e, r_o_hi, 0xAA);
    // Canonicalize: if underflow happened, packed is in [0, P); if no underflow, packed is in [0, 2P).
    // Wait: hi_e + P can be < P, while without underflow hi_e in [0, 2P) -> min_epu32(packed, packed - P) works for BOTH!
    return _mm256_min_epu32(packed, _mm256_sub_epi32(packed, vP));
}

// Overflow-free AVX2 additive 2-product Montgomery reduction (ZERO unsigned 64-bit compare!)
static inline __m256i avx2_mont_red_2prod(__m256i evn, __m256i odd, __m256i vP, __m256i vQINVNEG) {
    __m256i q_e  = _mm256_mul_epu32(evn, vQINVNEG);
    __m256i s_e  = _mm256_add_epi64(evn, _mm256_mul_epu32(q_e, vP));
    __m256i r_e  = _mm256_srli_epi64(s_e, 32);

    __m256i q_o  = _mm256_mul_epu32(odd, vQINVNEG);
    __m256i s_o  = _mm256_add_epi64(odd, _mm256_mul_epu32(q_o, vP));
    // s_o already has result in high 32 bits of each 64-bit lane!
    __m256i packed = _mm256_blend_epi32(r_e, s_o, 0xAA);
    return _mm256_min_epu32(packed, _mm256_sub_epi32(packed, vP));
}

static inline __m256i avx2_mul(__m256i a, __m256i b, __m256i vP, __m256i vQINVNEG) {
    __m256i evn = _mm256_mul_epu32(a, b);
    __m256i odd = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
    return avx2_mont_red_2prod(evn, odd, vP, vQINVNEG);
}

static inline void avx2_encode_u9(const __m256i a[5], __m256i u[9], __m256i vP) {
    __m256i a0=a[0], a1=a[1], a2=a[2], a3=a[3], a4=a[4];
    __m256i s04 = avx2_add(a0, a4, vP);
    __m256i e1  = avx2_add(s04, a2, vP);
    __m256i o1  = avx2_add(a1, a3, vP);
    u[0] = a0; u[8] = a4;
    u[1] = avx2_add(e1, o1, vP);
    u[2] = avx2_sub(e1, o1, vP);
    __m256i q4 = avx2_mul4(a4, vP);
    __m256i e2 = avx2_add(avx2_mul4(avx2_add(q4, a2, vP), vP), a0, vP);
    __m256i o2 = avx2_dbl(avx2_add(avx2_mul4(a3, vP), a1, vP), vP);
    u[3] = avx2_add(e2, o2, vP);
    u[4] = avx2_sub(e2, o2, vP);
    __m256i eh = avx2_add(avx2_mul4(avx2_add(avx2_mul4(a0, vP), a2, vP), vP), a4, vP);
    __m256i q1 = avx2_mul4(a1, vP);
    __m256i oh = avx2_dbl(avx2_add(q1, a3, vP), vP);
    u[5] = avx2_add(eh, oh, vP);
    u[6] = avx2_sub(eh, oh, vP);
    __m256i s0 = avx2_add(a0, q1, vP);
    __m256i s2 = avx2_add(a2, avx2_mul4(avx2_add(a3, q4, vP), vP), vP);
    u[7] = avx2_add(s0, avx2_mul16(s2, vP), vP);
}

// ============================================================================
// AVX2 8-Lane FRI Dot-Product Kernels (Noinline to inspect spills via objdump!)
// ============================================================================

struct alignas(32) Vec8 { uint32_t v[8]; };

// 1. SB25-Canon (25M canonical schoolbook per term, deferred 9-add mod reduction)
__attribute__((noinline))
void dot_sb25_canon_avx2(const Vec8* A, const Vec8* B, int N, Vec8 out[5]) {
    const __m256i vP = _mm256_set1_epi32((int)P);
    const __m256i vQI = _mm256_set1_epi32((int)QINVNEG);
    __m256i c[9];
    for (int k = 0; k < 9; k++) c[k] = _mm256_setzero_si256();
    for (int t = 0; t < N; t++) {
        __m256i a[5], b[5];
        for (int i = 0; i < 5; i++) {
            a[i] = _mm256_load_si256((const __m256i*)&A[t*5 + i]);
            b[i] = _mm256_load_si256((const __m256i*)&B[t*5 + i]);
        }
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
                c[i+j] = avx2_add(c[i+j], avx2_mul(a[i], b[j], vP, vQI), vP);
    }
    __m256i r0 = avx2_sub(avx2_add(c[0], c[5], vP), c[8], vP);
    __m256i r1 = avx2_add(c[1], c[6], vP);
    __m256i r2 = avx2_add(avx2_add(avx2_sub(c[2], c[5], vP), c[7], vP), c[8], vP);
    __m256i r3 = avx2_add(avx2_sub(c[3], c[6], vP), c[8], vP);
    __m256i r4 = avx2_sub(c[4], c[7], vP);
    _mm256_store_si256((__m256i*)&out[0], r0);
    _mm256_store_si256((__m256i*)&out[1], r1);
    _mm256_store_si256((__m256i*)&out[2], r2);
    _mm256_store_si256((__m256i*)&out[3], r3);
    _mm256_store_si256((__m256i*)&out[4], r4);
}

// 2. SB25-Del4 (25M delayed-u64 schoolbook with K=4 branchless mont_red_4prod -> 6.25 reds/iter)
__attribute__((noinline))
void dot_sb25_del4_avx2(const Vec8* A, const Vec8* B, int N, Vec8 out[5]) {
    const __m256i vP = _mm256_set1_epi32((int)P);
    const __m256i vMU = _mm256_set1_epi32((int)MU);
    const __m256i vSign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i tot[9];
    for (int k = 0; k < 9; k++) tot[k] = _mm256_setzero_si256();
    // For each term t, accumulate per-degree products (degree 0..8 has 1,2,3,4,5,4,3,2,1 products;
    // accumulate across terms in blocks of K=4 for degrees <=1, etc. — cleanest exact stride:
    // accumulate 4 terms into u64 for degrees with <=1 prod/term, 2 terms for <=2, 1 term for <=4, and split deg 4 (4+1)!
    // Even faster: accumulate 9 degrees, flushing whenever count + deg_prods > 4!)
    __m256i evn[9], odd[9];
    int cnt[9] = {};
    for (int k = 0; k < 9; k++) { evn[k] = _mm256_setzero_si256(); odd[k] = _mm256_setzero_si256(); }

    auto mac = [&](int k, __m256i ai, __m256i bj, __m256i ai_hi, __m256i bj_hi) {
        evn[k] = _mm256_add_epi64(evn[k], _mm256_mul_epu32(ai, bj));
        odd[k] = _mm256_add_epi64(odd[k], _mm256_mul_epu32(ai_hi, bj_hi));
        if (++cnt[k] == 4) {
            tot[k] = avx2_add(tot[k], avx2_mont_red_4prod(evn[k], odd[k], vP, vMU, vSign), vP);
            evn[k] = _mm256_setzero_si256();
            odd[k] = _mm256_setzero_si256();
            cnt[k] = 0;
        }
    };

    for (int t = 0; t < N; t++) {
        __m256i a[5], b[5], ah[5], bh[5];
        for (int i = 0; i < 5; i++) {
            a[i] = _mm256_load_si256((const __m256i*)&A[t*5 + i]);
            b[i] = _mm256_load_si256((const __m256i*)&B[t*5 + i]);
            ah[i] = _mm256_srli_epi64(a[i], 32);
            bh[i] = _mm256_srli_epi64(b[i], 32);
        }
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 5; j++)
                mac(i + j, a[i], b[j], ah[i], bh[j]);
    }
    for (int k = 0; k < 9; k++) {
        if (cnt[k] > 0) tot[k] = avx2_add(tot[k], avx2_mont_red_4prod(evn[k], odd[k], vP, vMU, vSign), vP);
    }
    _mm256_store_si256((__m256i*)&out[0], avx2_sub(avx2_add(tot[0], tot[5], vP), tot[8], vP));
    _mm256_store_si256((__m256i*)&out[1], avx2_add(tot[1], tot[6], vP));
    _mm256_store_si256((__m256i*)&out[2], avx2_add(avx2_add(avx2_sub(tot[2], tot[5], vP), tot[7], vP), tot[8], vP));
    _mm256_store_si256((__m256i*)&out[3], avx2_add(avx2_sub(tot[3], tot[6], vP), tot[8], vP));
    _mm256_store_si256((__m256i*)&out[4], avx2_sub(tot[4], tot[7], vP));
}

// Generic AVX2 Full Alt-Basis Delayed-4R dot product (K=4 stride) over R pre-encoded channels!
// Tiled in strips of 4 channels (8 ymm accs + 3 consts + 4 temps = 15 ymm -> ZERO SPILLS on AVX2!)
template<int R>
__attribute__((noinline))
void dot_alt_del4_avx2(const Vec8* Ahat, const Vec8* Bhat, int N, Vec8 y_out[R]) {
    const __m256i vP = _mm256_set1_epi32((int)P);
    const __m256i vMU = _mm256_set1_epi32((int)MU);
    const __m256i vSign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);

    // Tile across channels in chunks of 4 (or 3) so accumulators stay 100% in ymm registers!
    for (int c0 = 0; c0 < R; c0 += 3) {
        int cend = (c0 + 3 < R) ? (c0 + 3) : R;
        int nc = cend - c0;
        __m256i tot[3], evn[3], odd[3];
        for (int k = 0; k < 3; k++) {
            tot[k] = _mm256_setzero_si256();
            evn[k] = _mm256_setzero_si256();
            odd[k] = _mm256_setzero_si256();
        }
        int t = 0;
        for (; t + 3 < N; t += 4) {
            for (int u = 0; u < 4; u++) {
                const Vec8* ap = &Ahat[(t + u) * R + c0];
                const Vec8* bp = &Bhat[(t + u) * R + c0];
                for (int k = 0; k < nc; k++) {
                    __m256i av = _mm256_load_si256((const __m256i*)&ap[k]);
                    __m256i bv = _mm256_load_si256((const __m256i*)&bp[k]);
                    evn[k] = _mm256_add_epi64(evn[k], _mm256_mul_epu32(av, bv));
                    odd[k] = _mm256_add_epi64(odd[k], _mm256_mul_epu32(_mm256_srli_epi64(av, 32), _mm256_srli_epi64(bv, 32)));
                }
            }
            for (int k = 0; k < nc; k++) {
                tot[k] = avx2_add(tot[k], avx2_mont_red_4prod(evn[k], odd[k], vP, vMU, vSign), vP);
                evn[k] = _mm256_setzero_si256();
                odd[k] = _mm256_setzero_si256();
            }
        }
        if (t < N) {
            for (; t < N; t++) {
                const Vec8* ap = &Ahat[t * R + c0];
                const Vec8* bp = &Bhat[t * R + c0];
                for (int k = 0; k < nc; k++) {
                    __m256i av = _mm256_load_si256((const __m256i*)&ap[k]);
                    __m256i bv = _mm256_load_si256((const __m256i*)&bp[k]);
                    evn[k] = _mm256_add_epi64(evn[k], _mm256_mul_epu32(av, bv));
                    odd[k] = _mm256_add_epi64(odd[k], _mm256_mul_epu32(_mm256_srli_epi64(av, 32), _mm256_srli_epi64(bv, 32)));
                }
            }
            for (int k = 0; k < nc; k++)
                tot[k] = avx2_add(tot[k], avx2_mont_red_4prod(evn[k], odd[k], vP, vMU, vSign), vP);
        }
        for (int k = 0; k < nc; k++) _mm256_store_si256((__m256i*)&y_out[c0 + k], tot[k]);
    }
}

// Same for K=2 additive mont_red_2prod (zero underflow compare!)
template<int R>
__attribute__((noinline))
void dot_alt_del2_avx2(const Vec8* Ahat, const Vec8* Bhat, int N, Vec8 y_out[R]) {
    const __m256i vP = _mm256_set1_epi32((int)P);
    const __m256i vQI = _mm256_set1_epi32((int)QINVNEG);
    for (int c0 = 0; c0 < R; c0 += 3) {
        int cend = (c0 + 3 < R) ? (c0 + 3) : R;
        int nc = cend - c0;
        __m256i tot[3], evn[3], odd[3];
        for (int k = 0; k < 3; k++) {
            tot[k] = _mm256_setzero_si256();
            evn[k] = _mm256_setzero_si256();
            odd[k] = _mm256_setzero_si256();
        }
        int t = 0;
        for (; t + 1 < N; t += 2) {
            for (int u = 0; u < 2; u++) {
                const Vec8* ap = &Ahat[(t + u) * R + c0];
                const Vec8* bp = &Bhat[(t + u) * R + c0];
                for (int k = 0; k < nc; k++) {
                    __m256i av = _mm256_load_si256((const __m256i*)&ap[k]);
                    __m256i bv = _mm256_load_si256((const __m256i*)&bp[k]);
                    evn[k] = _mm256_add_epi64(evn[k], _mm256_mul_epu32(av, bv));
                    odd[k] = _mm256_add_epi64(odd[k], _mm256_mul_epu32(_mm256_srli_epi64(av, 32), _mm256_srli_epi64(bv, 32)));
                }
            }
            for (int k = 0; k < nc; k++) {
                tot[k] = avx2_add(tot[k], avx2_mont_red_2prod(evn[k], odd[k], vP, vQI), vP);
                evn[k] = _mm256_setzero_si256();
                odd[k] = _mm256_setzero_si256();
            }
        }
        if (t < N) {
            const Vec8* ap = &Ahat[t * R + c0];
            const Vec8* bp = &Bhat[t * R + c0];
            for (int k = 0; k < nc; k++) {
                __m256i av = _mm256_load_si256((const __m256i*)&ap[k]);
                __m256i bv = _mm256_load_si256((const __m256i*)&bp[k]);
                evn[k] = _mm256_mul_epu32(av, bv);
                odd[k] = _mm256_mul_epu32(_mm256_srli_epi64(av, 32), _mm256_srli_epi64(bv, 32));
                tot[k] = avx2_add(tot[k], avx2_mont_red_2prod(evn[k], odd[k], vP, vQI), vP);
            }
        }
        for (int k = 0; k < nc; k++) _mm256_store_si256((__m256i*)&y_out[c0 + k], tot[k]);
    }
}

// Negative control: R9 Two-Sided Online U9 inside loop!
__attribute__((noinline))
void dot_r9_online_del4_avx2(const Vec8* A, const Vec8* B, int N, Vec8 y_out[9]) {
    const __m256i vP = _mm256_set1_epi32((int)P);
    const __m256i vMU = _mm256_set1_epi32((int)MU);
    const __m256i vSign = _mm256_set1_epi64x((long long)0x8000000000000000ULL);
    __m256i tot[9], evn[9], odd[9];
    for (int k = 0; k < 9; k++) {
        tot[k] = _mm256_setzero_si256();
        evn[k] = _mm256_setzero_si256();
        odd[k] = _mm256_setzero_si256();
    }
    int cnt = 0;
    for (int t = 0; t < N; t++) {
        __m256i a[5], b[5], ua[9], ub[9];
        for (int i = 0; i < 5; i++) {
            a[i] = _mm256_load_si256((const __m256i*)&A[t*5 + i]);
            b[i] = _mm256_load_si256((const __m256i*)&B[t*5 + i]);
        }
        avx2_encode_u9(a, ua, vP);
        avx2_encode_u9(b, ub, vP);
        for (int k = 0; k < 9; k++) {
            evn[k] = _mm256_add_epi64(evn[k], _mm256_mul_epu32(ua[k], ub[k]));
            odd[k] = _mm256_add_epi64(odd[k], _mm256_mul_epu32(_mm256_srli_epi64(ua[k], 32), _mm256_srli_epi64(ub[k], 32)));
        }
        if (++cnt == 4) {
            for (int k = 0; k < 9; k++) {
                tot[k] = avx2_add(tot[k], avx2_mont_red_4prod(evn[k], odd[k], vP, vMU, vSign), vP);
                evn[k] = _mm256_setzero_si256();
                odd[k] = _mm256_setzero_si256();
            }
            cnt = 0;
        }
    }
    if (cnt > 0) {
        for (int k = 0; k < 9; k++)
            tot[k] = avx2_add(tot[k], avx2_mont_red_4prod(evn[k], odd[k], vP, vMU, vSign), vP);
    }
    for (int k = 0; k < 9; k++) _mm256_store_si256((__m256i*)&y_out[k], tot[k]);
}

// Helper: decode 8 lanes of y[9] -> out[5] (hoisted O(1) once per dot product!)
template<bool PAR_CMUL>
static inline void decode_w9_vec8(const Vec8 y[9], Vec8 out[5], uint32_t m16, uint32_t m256, uint32_t m4096, uint32_t m65536) {
    for (int lane = 0; lane < 8; lane++) {
        std::array<uint32_t, 9> yl;
        for (int k = 0; k < 9; k++) yl[k] = y[k].v[lane];
        auto r = decode_w9_scalar<PAR_CMUL>(yl, m16, m256, m4096, m65536);
        for (int i = 0; i < 5; i++) out[i].v[lane] = r[i];
    }
}
static inline void decode_w13_vec8(const Vec8 m[13], Vec8 out[5]) {
    for (int lane = 0; lane < 8; lane++) {
        std::array<uint32_t, 13> ml;
        for (int k = 0; k < 13; k++) ml[k] = m[k].v[lane];
        auto r = decode_w13_scalar(ml);
        for (int i = 0; i < 5; i++) out[i].v[lane] = r[i];
    }
}

int main() {
    auto to_mont = [](uint64_t x) -> uint32_t { return kb_mul((uint32_t)(x % P), R2); };
    uint32_t m16 = to_mont(16), m256 = to_mont(256), m4096 = to_mont(4096), m65536 = to_mont(65536);

    // 1. Exact verification across N in {1, 2, 4, 5, 7, 8, 9, 15, 16, 64, 257} + all-(P-1) corner!
    uint64_t rng = 0xCAFEBABE12345678ULL;
    auto nxt = [&]() -> uint32_t {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        return (uint32_t)(rng % P);
    };

    for (int mode = 0; mode < 2; mode++) {
        int test_Ns[] = {1, 2, 4, 5, 7, 8, 9, 15, 16, 64, 257};
        for (int N : test_Ns) {
            if (mode == 1 && N != 64) continue;
            std::vector<Vec8> A(N * 5), B(N * 5), A9(N * 9), B9(N * 9), A13(N * 13), B13(N * 13);
            for (int t = 0; t < N; t++) {
                for (int lane = 0; lane < 8; lane++) {
                    std::array<uint32_t, 5> av, bv;
                    for (int i = 0; i < 5; i++) {
                        av[i] = (mode == 1) ? (P - 1) : nxt();
                        bv[i] = (mode == 1) ? (P - 1) : nxt();
                        A[t*5 + i].v[lane] = av[i];
                        B[t*5 + i].v[lane] = bv[i];
                    }
                    auto u9a = encode_u9_scalar(av), u9b = encode_u9_scalar(bv);
                    for (int k = 0; k < 9; k++) { A9[t*9+k].v[lane] = u9a[k]; B9[t*9+k].v[lane] = u9b[k]; }
                    auto u13a = encode_u13_scalar(av), u13b = encode_u13_scalar(bv);
                    for (int k = 0; k < 13; k++) { A13[t*13+k].v[lane] = u13a[k]; B13[t*13+k].v[lane] = u13b[k]; }
                }
            }
            Vec8 ref[5], o_del4[5], o_m13[5], o_r9h[5], o_r9p[5], o_r9d2[5], o_r9onl[5];
            Vec8 y9[9], y13[13];
            dot_sb25_canon_avx2(A.data(), B.data(), N, ref);
            dot_sb25_del4_avx2(A.data(), B.data(), N, o_del4);
            dot_alt_del4_avx2<13>(A13.data(), B13.data(), N, y13); decode_w13_vec8(y13, o_m13);
            dot_alt_del4_avx2<9>(A9.data(), B9.data(), N, y9);
            decode_w9_vec8<false>(y9, o_r9h, m16, m256, m4096, m65536);
            decode_w9_vec8<true>(y9, o_r9p, m16, m256, m4096, m65536);
            dot_alt_del2_avx2<9>(A9.data(), B9.data(), N, y9);
            decode_w9_vec8<true>(y9, o_r9d2, m16, m256, m4096, m65536);
            dot_r9_online_del4_avx2(A.data(), B.data(), N, y9);
            decode_w9_vec8<true>(y9, o_r9onl, m16, m256, m4096, m65536);

            auto eq5 = [&](const Vec8 x[5], const char* tag) {
                for (int i = 0; i < 5; i++) for (int l = 0; l < 8; l++) {
                    if (x[i].v[l] != ref[i].v[l]) {
                        printf("FAIL %s at N=%d mode=%d i=%d lane=%d: got %u ref %u\n", tag, N, mode, i, l, x[i].v[l], ref[i].v[l]);
                        std::exit(1);
                    }
                }
            };
            eq5(o_del4, "SB25-Del4"); eq5(o_m13, "M13-Alt"); eq5(o_r9h, "R9-Horner");
            eq5(o_r9p, "R9-ParCmul"); eq5(o_r9d2, "R9-Del2"); eq5(o_r9onl, "R9-Online");
        }
    }
    printf("[VERIFY PASS: ALL 6 AVX2 KERNELS BIT-EXACT across N=1..257 + all-(P-1) corner!]\n\n");

    // 2. Wall-Clock Sweep across N in {1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096}
    printf("%5s | %8s | %8s | %8s | %8s | %8s | %8s | vs SB25-D4 | vs M13-Alt\n",
           "N", "SB25-Can", "SB25-D4", "M13-Alt", "R9-Onl", "R9-Alt4", "R9-Alt2");
    printf("------+----------+----------+----------+----------+----------+----------+------------+-----------\n");

    int sweep_Ns[] = {1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096};
    for (int N : sweep_Ns) {
        std::vector<Vec8> A(N * 5), B(N * 5), A9(N * 9), B9(N * 9), A13(N * 13), B13(N * 13);
        for (int t = 0; t < N; t++) {
            for (int lane = 0; lane < 8; lane++) {
                std::array<uint32_t, 5> av, bv;
                for (int i = 0; i < 5; i++) { av[i] = nxt(); bv[i] = nxt(); A[t*5+i].v[lane]=av[i]; B[t*5+i].v[lane]=bv[i]; }
                auto u9a = encode_u9_scalar(av), u9b = encode_u9_scalar(bv);
                for (int k = 0; k < 9; k++) { A9[t*9+k].v[lane]=u9a[k]; B9[t*9+k].v[lane]=u9b[k]; }
                auto u13a = encode_u13_scalar(av), u13b = encode_u13_scalar(bv);
                for (int k = 0; k < 13; k++) { A13[t*13+k].v[lane]=u13a[k]; B13[t*13+k].v[lane]=u13b[k]; }
            }
        }
        int reps = std::max(200, 200000 / N);
        auto run_bm = [&](auto fn) -> double {
            Vec8 out[5];
            // warmup
            for (int w = 0; w < 20; w++) { fn(out); asm volatile("" : "+m"(out[0])); }
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; r++) { fn(out); asm volatile("" : "+m"(out[0])); }
            return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps;
        };

        Vec8 y9[9], y13[13];
        double t_sb_c = run_bm([&](Vec8 o[5]){ dot_sb25_canon_avx2(A.data(), B.data(), N, o); });
        double t_sb_4 = run_bm([&](Vec8 o[5]){ dot_sb25_del4_avx2(A.data(), B.data(), N, o); });
        double t_m13  = run_bm([&](Vec8 o[5]){ dot_alt_del4_avx2<13>(A13.data(), B13.data(), N, y13); decode_w13_vec8(y13, o); });
        double t_r9on = run_bm([&](Vec8 o[5]){ dot_r9_online_del4_avx2(A.data(), B.data(), N, y9); decode_w9_vec8<true>(y9, o, m16, m256, m4096, m65536); });
        double t_r9_4 = run_bm([&](Vec8 o[5]){ dot_alt_del4_avx2<9>(A9.data(), B9.data(), N, y9); decode_w9_vec8<true>(y9, o, m16, m256, m4096, m65536); });
        double t_r9_2 = run_bm([&](Vec8 o[5]){ dot_alt_del2_avx2<9>(A9.data(), B9.data(), N, y9); decode_w9_vec8<true>(y9, o, m16, m256, m4096, m65536); });

        double best_r9 = std::min(t_r9_4, t_r9_2);
        printf("%5d | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f |   %5.2fx   |   %5.2fx\n",
               N, t_sb_c, t_sb_4, t_m13, t_r9on, t_r9_4, t_r9_2, t_sb_4 / best_r9, t_m13 / best_r9);
    }
    return 0;
}
