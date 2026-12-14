# Prime-Field Minimal Recurrence Synthesis & Multi-Horizon Forecast

## Problem Background

Recovering minimal linear recurrences (shift-register synthesis) and jumping to astronomical horizons `t ~ 10^{17}` over prime fields is a foundational primitive in algebraic coding (BCH/Reed–Solomon decoding), sparse polynomial interpolation, and Wiedemann Krylov solvers.

## Mathematical Certificate

`verify(inp, out, ref_out)` checks the exact algebraic recurrence invariant `(∑_{j=0}^L poly[j] * seq[i - L + j]) mod p == 0` across every window `i = L .. 2d - 1`, confirms minimal degree `L` and canonical `[0, p-1]` monic normalization, and verifies exact equality of all `K` extrapolated field elements modulo `p`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` computes the minimal polynomial via overflow-safe Berlekamp–Massey and evaluates each horizon `x^t mod M(x)` via Fiduccia `O(L^2 log t)` polynomial binary exponentiation. Replacing `O(L^2)` schoolbook remainder reduction with limb-split FFT polynomial multiplication and precomputed Newton power-series reciprocals (or Bostan–Mori even/odd halving batched across all `K` queries) reduces complexity to `O(K L log L log t)`.
