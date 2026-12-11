#!/usr/bin/env python3
"""
Independent Pure-Python Algebraic & Concrete Verifier for VerifyHash 014:
KoalaBear^5 (F_p[x] / (x^5 + x^2 - 1), P = 127 * 2^24 + 1 = 2130706433)
Full Alt-Basis Rank-9 (2n-1 = 9) Evaluation-Interpolation FRI Dot-Product.
"""
import random

P = 2130706433  # 127 * 2^24 + 1 = 0x7F000001
R = (1 << 32) % P
INV2 = pow(2, P - 2, P)
INV4 = pow(4, P - 2, P)
INV12 = pow(12, P - 2, P)
INV45 = pow(45, P - 2, P)
INV2835 = pow(2835, P - 2, P)


def poly_mul_exact(a, b):
    c = [0] * 9
    for i in range(5):
        for j in range(5):
            c[i + j] = (c[i + j] + a[i] * b[j]) % P
    return c


def red_quintic(c):
    # Mod x^5 + x^2 - 1  =>  x^5 = 1 - x^2
    # x^6 = x - x^3
    # x^7 = x^2 - x^4
    # x^8 = x^3 - x^5 = x^3 - 1 + x^2 = -1 + x^2 + x^3
    return [
        (c[0] + c[5] - c[8]) % P,
        (c[1] + c[6]) % P,
        (c[2] - c[5] + c[7] + c[8]) % P,
        (c[3] - c[6] + c[8]) % P,
        (c[4] - c[7]) % P,
    ]


def encode_u9(a):
    a0, a1, a2, a3, a4 = a
    e1 = (a0 + a2 + a4) % P
    o1 = (a1 + a3) % P
    u1 = (e1 + o1) % P
    u2 = (e1 - o1) % P

    e2 = (a0 + 4 * a2 + 16 * a4) % P
    o2 = (2 * a1 + 8 * a3) % P
    u3 = (e2 + o2) % P
    u4 = (e2 - o2) % P

    eh = (16 * a0 + 4 * a2 + a4) % P
    oh = (8 * a1 + 2 * a3) % P
    u5 = (eh + oh) % P
    u6 = (eh - oh) % P

    u7 = (a0 + 4 * a1 + 16 * a2 + 64 * a3 + 256 * a4) % P
    return [a0, u1, u2, u3, u4, u5, u6, u7, a4]


def decode_w9_poly(y):
    c0, c8 = y[0], y[8]
    e1 = (((y[1] + y[2]) * INV2) - c0 - c8) % P
    e2_t = ((((y[3] + y[4]) * INV2) - c0 - 256 * c8) * INV4) % P
    eh_t = ((((y[5] + y[6]) * INV2) - 256 * c0 - c8) * INV4) % P

    qa = (e2_t - 4 * e1) % P
    qb = (eh_t - 4 * e1) % P
    c2 = ((4 * qb + qa) * INV45) % P
    c6 = ((4 * qa + qb) * INV45) % P
    c4 = (e1 - c2 - c6) % P

    o1 = ((y[1] - y[2]) * INV2) % P
    o2 = ((y[3] - y[4]) * INV4) % P
    oh = ((y[5] - y[6]) * INV4) % P
    even_at_4 = (c0 + 16 * c2 + 256 * c4 + 4096 * c6 + 65536 * c8) % P
    o4 = ((y[7] - even_at_4) * INV4) % P

    s35 = ((65 * o1 - o2 - oh) * INV45) % P
    u1 = (o2 - o1) % P
    u2 = (o4 - o1) % P
    w1 = (u1 - 3 * s35) % P
    w2 = (u2 - 15 * s35) % P
    c7 = ((w2 - 20 * w1) * INV2835) % P
    c5 = ((w1 - 63 * c7) * INV12) % P
    c3 = (s35 - c5) % P
    c1 = (o1 - s35 - c7) % P
    return [c0, c1, c2, c3, c4, c5, c6, c7, c8]


def main():
    # 1. Exact u64 overflow bounds for delayed Montgomery reductions
    max_2prod = 2 * (P - 1) ** 2 + ((1 << 32) - 1) * P
    assert max_2prod < (1 << 64), "mont_red_2prod u64 overflow!"
    assert (max_2prod >> 32) < 2 * P, "mont_red_2prod post-shift >= 2P!"

    max_4prod = 4 * (P - 1) ** 2
    assert max_4prod < (1 << 64), "mont_red_4prod u64 overflow!"
    assert (max_4prod >> 32) < 2 * P, "mont_red_4prod post-shift >= 2P!"

    # 2. Verify all Montgomery constants match exact field values * 2^32 mod P
    def to_mont(v):
        return (v * R) % P

    assert to_mont(INV2) == 0x00FFFFFF
    assert to_mont(INV45) == 0x000B60B6
    assert to_mont(INV12) == 0x3FAAAAAB
    assert to_mont(INV2835) == 0x0E1CA003
    assert to_mont(63) == 0x7DFFFF82
    assert to_mont(65) == 0x02FFFF7D
    assert to_mont(256) == 0x03FFFDFC
    assert to_mont(16) == 0x1FFFFFE0
    assert to_mont(4096) == 0x3FFFDFC0
    assert to_mont(65536) == 0x07FDFBF8

    # 3. Exhaustive basis-monomial proof (all 25 pairs x^i * x^j, proving bilinear identity symbolically!)
    for i in range(5):
        for j in range(5):
            a = [1 if k == i else 0 for k in range(5)]
            b = [1 if k == j else 0 for k in range(5)]
            ua, ub = encode_u9(a), encode_u9(b)
            y = [(ua[k] * ub[k]) % P for k in range(9)]
            got_poly = decode_w9_poly(y)
            exp_poly = poly_mul_exact(a, b)
            assert got_poly == exp_poly, f"Basis mismatch at x^{i} * x^{j}"

    # 4. Random + all-(P-1) corner FRI dot-products (N = 1..64, 500 trials)
    rng = random.Random(20261211)
    for trial in range(500):
        N = (trial % 64) + 1
        if trial == 0:
            As = [[P - 1] * 5 for _ in range(N)]
            Bs = [[P - 1] * 5 for _ in range(N)]
        elif trial == 1:
            As = [[0] * 5 for _ in range(N)]
            Bs = [[P - 1] * 5 for _ in range(N)]
        else:
            As = [[rng.randrange(P) for _ in range(5)] for _ in range(N)]
            Bs = [[rng.randrange(P) for _ in range(5)] for _ in range(N)]

        # Reference schoolbook dot-product mod (x^5 + x^2 - 1)
        ref = [0] * 5
        for a, b in zip(As, Bs):
            prod = red_quintic(poly_mul_exact(a, b))
            ref = [(ref[k] + prod[k]) % P for k in range(5)]

        # Rank-9 Alt-Basis dot-product (single hoisted decode W9!)
        acc9 = [0] * 9
        for a, b in zip(As, Bs):
            ua, ub = encode_u9(a), encode_u9(b)
            for k in range(9):
                acc9[k] = (acc9[k] + ua[k] * ub[k]) % P
        got = red_quintic(decode_w9_poly(acc9))
        assert got == ref, f"Dot-product mismatch at trial {trial}, N={N}"

    print(
        "[PASS] KoalaBear^5 Rank-9 FRI verified: exact 25/25 bilinear basis proof + "
        "u64 overflow bounds + Montgomery constants + 500/500 dot-products (incl. all-(P-1) corner)"
    )


if __name__ == "__main__":
    main()
