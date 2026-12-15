# Multi-Channel Irregular Heteroscedastic L1 Trend Filtering

## Problem Background

Multi-channel irregularly-sampled heteroscedastic `ℓ_1` trend filtering recovers continuous piecewise-linear trajectories across sensor arrays, multi-band astronomical light curves, and high-frequency telemetry with adaptive knot discovery. Irregular timestamps `dt_i` combined with channel-specific heteroscedastic precision weights `W_{i,c}` induce `C` distinct ill-conditioned second-order operators `D diag(W_{:,c})^{-1} D^T` with `O(T^4)` spectral conditioning.

## Mathematical Certificate

`verify(inp, out, ref_out)` clamps `U` onto `[-lam, lam]^{(T-2) × C}` (guaranteeing strict dual feasibility `D_c(u_c) <= P_c(x_c*)` on every channel) and certifies `0 <= P_c(X[:, c]) - D_c(U_proj[:, c]) <= 1e-9 * scale_c` simultaneously across all `C` channels in `O(T C)` operations.

## Baseline & Algorithmic Headroom

`environment/baseline.py` runs a fully vectorized multi-channel **Jacobi Diagonal-Preconditioned Adaptive-Restart Nesterov Dual FISTA** solver (normalizing each channel's diagonal curvature `m0` to unit scale with an exact preconditioned Gershgorin step size and O'Donoghue–Candès gradient restarts). Accelerating beyond preconditioned first-order duality requires second-order primal-dual interior-point (Mehrotra predictor-corrector) or semismooth active-set methods exploiting the exact bandwidth-2 pentadiagonal structure across all `C` channels in `O(T C)` operations per Newton step.
