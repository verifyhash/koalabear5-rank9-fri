# KoalaBear⁵ Full Alt-Basis Rank-9 FRI Dot-Product (AVX2)

**Published by [VerifyHash](https://verifyhash.com)**

Minimum-rank (**bilinear rank $2d - 1 = 9$**) full alternative-basis evaluation–interpolation schedule for degree-5 `KoalaBear` extension-field ($\mathbb{F}_p[x]/(x^5 + x^2 - 1)$, $p = 127 \cdot 2^{24} + 1 = 2{,}130{,}706{,}433$) FRI dot-products / inner products on x86-64 AVX2 (`8`-lane `u32`).

## Core Idea

1. **Rank-9 Evaluation (`encode_u9`):** Evaluates degree-4 polynomials at 9 points $\{0, \pm 1, \pm 2, \pm \tfrac{1}{2}, 4, \infty\}$ (9 base-field products per dot-product term vs 25 for schoolbook and 13 for Montgomery's 5-term Karatsuba-like split).
2. **Hoisted Structured Interpolation (`decode_w9`):** For an $N$-term inner product $\sum_{i=0}^{N-1} a_i b_i$, accumulation runs entirely in the 9-slot evaluation basis and `decode_w9` executes **once** at the end (`O(1)` amortized overhead). Because `encode_u9` + `decode_w9` compute the exact unreduced degree-8 polynomial product, the final 5-line modular reduction adapts directly to any degree-5 irreducible modulus (e.g., $x^5 + x^2 - 1$ or $x^5 - 3$).
3. **Overflow-Free Additive 2-Product Delayed Montgomery Reduction (`R9-Alt2`):** Because
   $$2(p - 1)^2 + (2^{32} - 1)p = 18{,}237{,}149{,}392{,}453{,}517{,}313 < 2^{64},$$
   additive 2-product delayed reduction never overflows `u64` and avoids unsigned 64-bit underflow checks (which AVX2 lacks natively), outperforming subtractive 4-product reduction on AVX2.

## Measured AVX2 Performance (`koalabear5_rank9_fri_bench.cpp`, Intel AVX2)

All 6 AVX2 kernels are bit-exact verified across `N = 1..257` plus the all-`(P-1)` corner. Representative reference timings (absolute latency depends on CPU microarchitecture and clock):

| Length `N` | `SB25-Canon` (ns) | `SB25-Del4` (ns) | `M13-Alt` (ns) | **`R9-Alt2` (ns)** | Speedup vs `SB25-Del4` | Speedup vs `M13-Alt` |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `64` | 2,826.8 | 2,229.2 | 1,202.6 | **1,148.2** | **1.94×** | **1.05×** |
| `256` | 11,297.5 | 9,167.7 | 4,567.0 | **3,330.8** | **2.75×** | **1.37×** |
| `1,024` | 42,778.5 | 34,998.5 | 18,056.5 | **12,499.5** | **2.80×** | **1.44×** |
| `4,096` | 185,000.3 | 153,963.9 | 147,179.9 | **66,645.6** | **2.31×** | **2.21×** |

*(Notes: For small `N < 16`, `decode_w9` overhead dominates; crossover vs `SB25-Del4` occurs around `N = 16–32` and vs `M13-Alt` around `N = 64`, with additional cache-footprint gains at `N = 4096` where the 9-slot working set fits in L1/L2 more compactly than 13 slots. `R9-Onl` is included as a negative control showing that online two-sided encoding without an alternative basis is slower than pre-encoded alt-basis accumulation.)*

## Prior Work & Baselines

- **KoalaBear & AVX2 delayed-reduction dot products:** [Plonky3](https://github.com/Plonky3/Plonky3) defines the 31-bit KoalaBear prime field ($p = 2^{31} - 2^{24} + 1$), degree-5 quintic extensions for FRI/WHIR security, and AVX2 delayed-reduction inner-product patterns.
- **13-multiplication degree-5 baseline (`M13-Alt`):** P. L. Montgomery, *Five, six, and seven-term Karatsuba-like formulae*, IEEE Trans. Computers 54(3):362–369, 2005 (`doi:10.1109/TC.2005.49`).
- **Evaluation–interpolation (Toom–Cook) polynomial multiplication:** Classical bilinear rank $2d - 1$ evaluation–interpolation over fields of characteristic $\ge 2d - 1$, adapted here with hoisted single-decode accumulation and AVX2-friendly overflow-free additive 2-product Montgomery reduction.

To the best of our knowledge, this is the first standalone bit-exact AVX2 rank-9 full alt-basis FRI dot-product schedule combining hoisted structured interpolation with overflow-free additive 2-product delayed Montgomery reduction for KoalaBear⁵.

## Reproduce & Verify

```bash
# 1. Exact algebraic proof (all 25 basis monomials x^i*x^j, u64 overflow bounds, 500 dot-products)
python3 verify_koalabear5_rank9.py

# 2. Native AVX2 bit-exactness check + benchmark
g++ -O3 -march=native -std=c++17 koalabear5_rank9_fri_bench.cpp -o koalabear5_rank9_fri_bench
./koalabear5_rank9_fri_bench

# 3. Verify integrity checksums
sha256sum -c SHA256SUMS
```

## License

MIT — Copyright (c) 2026 VerifyHash (`https://verifyhash.com`).
