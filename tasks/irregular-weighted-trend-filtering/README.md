# Irregular Heteroscedastic L1 Trend Filtering

## Problem Background

Irregularly-sampled heteroscedastic `ℓ_1` trend filtering recovers continuous piecewise-linear signals (such as astronomical light curves, sensor telemetry, and volatility regimes) with adaptive knot discovery. Unlike uniform-grid denoising, irregular time steps `dt_i` and varying weights `w_i` create an ill-conditioned second-order operator `D W^{-1} D^T` with condition number `O(T^4)`.

## Mathematical Certificate

`verify(inp, out, ref_out)` clamps `u` onto the dual box `[-lam, lam]^{T-2}` (guaranteeing strict dual feasibility `D(u_proj) <= P(x*)` for any finite vector) and verifies `0 <= P(x) - D(u_proj) <= 1e-9 * scale` in `O(T)` operations.

## Baseline & Algorithmic Headroom

`environment/baseline.py` runs vectorized adaptive-restart Nesterov Dual FISTA (O'Donoghue–Candès gradient restart) with an exact Gershgorin Lipschitz step size and primal-dual gap termination. Because `D W^{-1} D^T` has `O(T^4)` conditioning, first-order methods require thousands of sweeps, whereas second-order primal-dual interior-point or semismooth active-set methods can exploit the exact bandwidth-2 pentadiagonal structure of `D W^{-1} D^T` in `O(T)` work per Newton step.
