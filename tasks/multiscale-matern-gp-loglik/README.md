# Multiscale Micro-Burst Matérn-3/2 GP Log-Likelihood

## Problem Background

Evaluating exact marginal log-likelihoods of multi-timescale Matérn Gaussian processes on bursty sensor or high-frequency financial timestamps is notoriously ill-conditioned when consecutive readings coalesce (`Δt ≈ 2^{-18}`) under small observation noise (`nugget ≈ 2^{-28}`): `O(Δt^2)` and `O(Δt^3)` innovations vanish below standard `float64` subtraction precision.

## Mathematical Certificate

`verify(inp, out, ref_out)` evaluates an independent out-of-clock **56-digit `Decimal` state-space oracle** (cached outside both timing clocks) and requires both `ln det(K)` and `y^T K^{-1} y` to achieve relative error `<= 2e-11`. Naive `float64` dense Cholesky (`~10^{-8}` error) and unstabilized standard `float64` covariance Kalman filters (`~10^{-6}` error) are rejected cleanly.

## Baseline & Algorithmic Headroom

`environment/baseline.py` **already exploits the `O(N)` continuous-time CAR(2) Gauss–Markov state-space representation** (`2 × 2` block transitions per Matérn-3/2 component), evaluating the exact state-space Kalman filter in compensated 106-bit double-double arithmetic (`O(N M^2)`). Accelerating beyond this `O(N)` double-double Kalman baseline requires eliminating compensated double-double overhead entirely via analytical cancellation-free `float64` reformulations—such as square-root (`QR` / Potter) state-space filtering with series-stabilized innovation factors or analytically differenced covariance factorizations.
