# Prime-Field Minimal Recurrence Synthesis & Multi-Horizon Forecast

## Problem Background

Recovering minimal linear recurrences (shift-register synthesis) and extrapolating to astronomical horizons `t ~ 10^{17}` over prime fields is a foundational primitive in algebraic coding (BCH/Reed–Solomon decoding), sparse polynomial interpolation, and Wiedemann Krylov linear algebra:

- **Massey (1969)**, *"Shift-register synthesis and BCH decoding"*, *IEEE Transactions on Information Theory* 15(1):122–127 (`doi:10.1109/TIT.1969.1054260`).
- **Bostan & Mori (2021)**, *"A Simple and Fast Algorithm for Computing the N-th Term of a Linearly Recurrent Sequence"*, *SIAM Symposium on Simplicity in Algorithms (SOSA)*, pp. 293–307 (`doi:10.1137/1.9781611976496.32`).

## Mathematical Certificate

`verify(inp, out, ref_out)` checks the exact algebraic recurrence annihilator invariant `(∑_{j=0}^L poly[j] * seq[i - L + j]) mod p == 0` across every window `i = L .. 2d - 1`, confirms minimal degree `L` and canonical `[0, p-1]` monic normalization, and verifies exact equality of all `K` extrapolated field elements modulo `p`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already eliminates all Python inner dot/convolution loops: it recovers `M(x)` via **15-bit limb-split vectorized `np.dot` Berlekamp–Massey** and evaluates all `K` queries together along **one shared squaring chain `x^{2^k} mod M(x)` using exact limb-split dense Toeplitz + Krylov BLAS matrix multiplications (`O(K d^2 log T)`)**. At high recurrence degrees (`d` up to `1,050`), quadratic `O(d^2)` dense Toeplitz/Krylov reductions become asymptotically expensive; replacing quadratic ring multiplication with **`O(d log d)` 15-bit limb-split FFT polynomial arithmetic**—via **batched Bostan–Mori rational generating-function parity halving `P(x)/Q(x)`** or **precomputed Newton reciprocal modular polynomial division**—unlocks `O((K + 1) d log d log T)` acceleration.
