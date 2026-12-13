# Near-Coincident Sinkhorn Divergence II: Cancellation-Free Asymptotic Acceleration

## Problem Background

Debiased Sinkhorn divergence `S_ε(a, b) = OT_ε(a, b) - ½(OT_ε(a, a) + OT_ε(b, b))` vanishes quadratically as two measures approach coincidence (`δ = 2^-16` to `2^-20`), causing severe catastrophic cancellation in standard IEEE-754 `float64` arithmetic (`S_ε ≈ 10^-10` subtracted from `O(1)` potentials).

## Mathematical Certificate

Outside the timing loop, `tests/task.py` computes the ground-truth divergence in 49-digit `decimal.Decimal` arithmetic with Newton-refined potentials (`marginal residual ≤ 10^-37`) and certifies that every returned scalar has **relative error `≤ 5 × 10^-12`** with zero denominator floor across both `delta-16` and `delta-20` timing groups.

## Baseline & Algorithmic Headroom

`environment/baseline.py` is already a highly optimized vectorized **double-double (`float64` pair) Schur-complement Newton solver** (`~62 ms` batch runtime) that conquered the first-generation naive baseline by `15.1×`. Achieving a further `10×+` speedup requires eliminating extended-precision kernel sweeps altogether via proximity-recovered anchor clustering, Sterbenz-exact local offsets, and cancellation-free analytical second-order dual perturbation expansions in native `float64`.
