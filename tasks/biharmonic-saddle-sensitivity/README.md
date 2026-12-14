# Biharmonic Clamped-Plate Saddle-Point & Implicit Sensitivity

## Problem Background

PDE-constrained structural and inverse design frequently couples a fourth-order biharmonic plate/shell operator `A = kappa L^2 + beta L + alpha I` with localized actuator/stiffness patches `V diag(W theta) V^T` and global conservation constraints `C u = g`, requiring both the primal-dual equilibrium `(u, lam)` and the exact Jacobian `(∂u/∂theta, ∂lam/∂theta)`.

## Mathematical Certificate

`verify(inp, out, ref_out)` evaluates `L u` and `L^2 u` directly in `O(N)` grid stencil operations (without matrix factorization) and certifies both the primal-dual KKT equilibrium residuals and all `p` implicit-differentiation KKT residuals to `<= 1e-10 * scale` in `ℓ_∞` norm.

## Baseline & Algorithmic Headroom

`environment/baseline.py` forms the augmented sparse KKT matrix (introducing `z = D V^T u` to preserve sparsity) and factorizes it once via `scipy.sparse.linalg.splu`, scaling as `O(N^{3/2})` due to 2D biharmonic fill-in. Deeper mathematical structure—simultaneous spectral diagonalization of `A` on the 2D Dirichlet grid combined with a tiny `(r + m) × (r + m)` bordered Woodbury–Schur reduction—eliminates sparse LU fill-in altogether.
