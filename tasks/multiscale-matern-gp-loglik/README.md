# Multiscale Micro-Burst Matérn-3/2 GP Log-Likelihood

## Problem Background

Evaluating exact marginal log-likelihoods of multi-timescale Matérn Gaussian processes on bursty sensor or high-frequency financial timestamps is notoriously ill-conditioned when consecutive readings coalesce (`Δt ≪ 1`) under small observation noise: `O(Δt^2)` and `O(Δt^3)` innovations vanish below standard `float64` subtraction precision.

## Mathematical Certificate

`verify(inp, out, ref_out)` evaluates an independent out-of-clock **60-digit `Decimal` state-space oracle** (cached outside both timing clocks) and requires both `ln det(K)` and `y^T K^{-1} y` to achieve relative error `<= 2e-11`. Naive `float64` dense Cholesky (`~10^{-8}` error) and unstabilized covariance updates (`~10^{-7}` error) are rejected cleanly.

## Baseline & Algorithmic Headroom

`environment/baseline.py` evaluates `K` and runs vectorized outer-product Cholesky in compensated double-double arithmetic (`~106`-bit precision, `O(N^3)`). Discovering Whittle's continuous-time Gauss–Markov SDE representation of 1D Matérn-3/2 sums—combined with cancellation-free Taylor/hyperbolic innovation factorization and square-root (`QR` / Cholesky-factor) filtering—reduces complexity from `O(N^3)` compensated arithmetic to `O(N M^3)` in standard `float64`.
