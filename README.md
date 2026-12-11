# KoalaBear⁵ Full Alt-Basis Rank-9 FRI Dot-Product (AVX2)

**Published by [VerifyHash](https://verifyhash.com)**

Minimum-rank (**rank $2d - 1 = 9$**) full alternative-basis evaluation–interpolation schedule for degree-5 `KoalaBear` extension-field ($\mathbb{F}_p[x]/(x^5 + x^2 - 1)$, $p = 127 \cdot 2^{24} + 1 = 2{,}130{,}706{,}433$) FRI dot-products / inner products on x86-64 AVX2 (`8`-lane `u32`).

## Prior Work & Attribution

- **Evaluation–interpolation & bilinear rank:** Optimal $2d - 1 = 9$ point evaluation–interpolation builds directly on classical Toom–Cook multiplication (A. L. Toom, 1963; S. A. Cook, 1966) and Winograd bilinear-rank theory.
- **13-multiplication quintic baseline (`M13-Alt`):** P. L. Montgomery, *"Five, Six, and Seven-Term Karatsuba-Like Formulae"*, IEEE Transactions on Computers 54(3), 2005.
- **Field & FRI context:** The KoalaBear prime $p = 127 \cdot 2^{24} + 1$ and degree-5 extension FRI inner-product workload follow [Plonky3](https://github.com/Plonky3/Plonky3).

## Core Idea & Assumptions

1. **Rank-9 Evaluation (`encode_u9`):** Maps degree-4 polynomials to 9 evaluation points $\{0, \pm 1, \pm 2, \pm \tfrac{1}{2}, 4, \infty\}$ (`9` base-field multiplications per term vs `25` for schoolbook and `13` for Montgomery's quintic split).
2. **Pre-Encoded Alt-Basis Assumption & Hoisted Interpolation (`decode_w9`):** The **`2.31×–2.80×`** speedups below apply when input vectors are **already stored in the 9-slot evaluation basis** (`encode_u9` runs outside the timed dot-product loop, which increases vector storage by **$9/5 = 1.8\times$** — vs $13/5 = 2.6\times$ for `M13-Alt`). Accumulation occurs entirely in the 9-slot evaluation domain and `decode_w9` executes **once** at the end (`O(1)` amortized cost). Note that `encode_u9` + `decode_w9` compute the exact unreduced degree-8 polynomial product, so the final 5-line reduction adapts trivially to any irreducible degree-5 modulus over the chosen base field (here $x^5 + x^2 - 1$ over KoalaBear, where $\gcd(5, p - 1) = 1$ rules out binomial moduli $x^5 - \beta$). For comparison, the **online** two-sided encoding control (`R9-Onl`, which runs `encode_u9` inside the loop) is included in the table below.
3. **Overflow-Free Additive 2-Product Delayed Montgomery Reduction (`R9-Alt2`):** Because
   $$2(p - 1)^2 + (2^{32} - 1)p = 18{,}231{,}134{,}243{,}713{,}449{,}983 < 18{,}446{,}744{,}073{,}709{,}551{,}616 = 2^{64},$$
   additive 2-product delayed reduction never overflows `u64` and avoids unsigned 64-bit underflow checks (which AVX2 lacks natively), outperforming subtractive 4-product reduction (`R9-Alt4`) on AVX2.

## Measured AVX2 Performance (`koalabear5_rank9_fri_bench.cpp`, Intel AVX2)

Bit-exact verified across all 6 AVX2 kernels on **11 representative lengths** $N \in \{1, 2, 4, 5, 7, 8, 9, 15, 16, 64, 257\}$ plus the all-$(p-1)$ overflow corner at $N = 64$ (and independently in Python across all 25 basis monomials plus 500 random/corner dot-products for $N = 1..64$):

| Length `N` | `SB25-Canon` (ns) | `SB25-Del4` (ns) | `M13-Alt` (ns) | `R9-Onl` (ns, w/ encode) | **`R9-Alt2` (ns, pre-encoded)** | `R9-Alt2` vs `SB25-Del4` | `R9-Alt2` vs `M13-Alt` |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `64` | 2,826.8 | 2,229.2 | 1,202.6 | 2,811.5 | **1,148.2** | **1.94×** | **1.05×** |
| `256` | 11,297.5 | 9,167.7 | 4,567.0 | 9,561.5 | **3,330.8** | **2.75×** | **1.37×** |
| `1,024` | 42,778.5 | 34,998.5 | 18,056.5 | 37,611.6 | **12,499.5** | **2.80×** | **1.44×** |
| `4,096` | 185,000.3 | 153,963.9 | 147,179.9 | 149,520.4 | **66,645.6** | **2.31×** | **2.21×** |

*(Takeaway: When operands are kept in alt-basis form across repeated FRI folds/openings, `R9-Alt2` crosses over `SB25-Del4` at `N = 16` and `M13-Alt` at `N = 64`, avoiding the L2 cache spill hit by 13-slot `M13-Alt` at `N = 4096`. When operands are NOT pre-encoded, `R9-Onl` is roughly parity with `SB25-Del4` at large `N` and slower than `M13-Alt` for `N <= 1024`.)*

## Reproduce & Verify

```bash
# 1. Exact algebraic proof (all 25 basis monomials x^i*x^j, u64 overflow bounds, 500 dot-products N=1..64)
python3 verify_koalabear5_rank9.py

# 2. Native AVX2 bit-exactness check (11 lengths N in {1..257} + N=64 all-(p-1) corner) + benchmark
g++ -O3 -march=native -std=c++20 koalabear5_rank9_fri_bench.cpp -o koalabear5_rank9_fri_bench
./koalabear5_rank9_fri_bench

# 3. Verify integrity checksums
sha256sum -c SHA256SUMS
```

## License

MIT — Copyright (c) 2026 VerifyHash (`https://verifyhash.com`).
