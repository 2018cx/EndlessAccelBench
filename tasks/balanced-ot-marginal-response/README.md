# Balanced Tensor-Grid Entropic Transport with Implicit Marginal Response

## Problem Background

Differentiating through equilibrium operators requires solving both a nonlinear scaling system and a coupled singular saddle-point / Schur-complement linear system with multiple right-hand sides. On non-identical `32 × 32` warped tensor grids (`1,024` states per side), small `ε ∈ [0.0045, 0.009]` makes the implicit differentiation operator ill-conditioned.

## Mathematical Certificate

`tests/task.py` reconstructs the exact separable Kronecker kernel factors `(K_x, K_y)` independently and checks gauge fixing (`|mean(lv)| ≤ 10^-8`, `|mean(tv_k)| ≤ 10^-8`), nonlinear marginal relative residual `≤ 3 × 10^-9`, and first-order KKT tangent equation relative residual `≤ 2 × 10^-8` across all three perturbation directions.

## Baseline & Algorithmic Headroom

`environment/baseline.py` already uses separable axial Kronecker products (`K_x U K_y^T`), over-relaxed log-domain scaling, and diagonally whitened implicit Conjugate Gradient (`~42 ms` batch). Accelerating beyond this strong baseline requires spectral/cosine coarse-subspace Schur-complement preconditioning and joint primal + multi-RHS tangent iteration (`~7.9×` verified speedup).
