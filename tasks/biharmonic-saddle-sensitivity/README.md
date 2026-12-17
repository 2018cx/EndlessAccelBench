# Variable-Rigidity Biharmonic Saddle-Point & Implicit Sensitivity

## Problem Background

Structural mechanics of variable-thickness Kirchhoff–Love plates and PDE-constrained inverse design couple a fourth-order variable-rigidity plate operator `A = L diag(kappa) L + beta L + diag(alpha)` with localized actuator/stiffness patches `V diag(W theta) V^T` and linear deflection/flux constraints `C u = g`, requiring both the primal-dual equilibrium `(u, lam)` and the exact parameter Jacobian `(∂u/∂theta, ∂lam/∂theta)`:

- **Timoshenko & Woinowsky-Krieger (1959)**, *Theory of Plates and Shells*, McGraw-Hill (variable flexural rigidity biharmonic plate equation).
- **Benzi, Golub & Liesen (2005)**, *"Numerical solution of saddle point problems"*, *Acta Numerica* 14:1–137 (`doi:10.1017/S0962492904000212`).

Because `kappa(x, y)` and `alpha(x, y)` vary spatially across the 2D plate (including ribbed stiffeners), `A` is not diagonalized by a constant-coefficient 2D discrete sine transform.

## Mathematical Certificate

`verify(inp, out, ref_out)` applies `L` and `L diag(kappa) L` directly in `O(N p)` matrix-free 2D stencil operations (without forming or factoring `A`) and certifies both the primal-dual KKT equilibrium residuals and all `p` implicit-differentiation KKT residuals to `<= 1e-10 * scale` in `ℓ_∞` norm.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already eliminates dense border fill-in completely: it factors only the pure sparse 13-point SPD plate matrix `A` once via `scipy.sparse.linalg.splu`, applies `A^{-1}` to `[f, C^T, V]`, reduces the low-rank patches and constraints via exact `r × r` Woodbury and `m × m` Schur complements, and exploits `M^{-1} V = A^{-1} V S^{-1} D^{-1}` so `(du, dlam)` requires zero extra PDE solves. Accelerating beyond general sparse LU on the 13-point biharmonic stencil unlocks substantial gains via **2D DST-I constant-coefficient spectral preconditioned Block-CG** (inverting `mean(kappa) L^2 + beta L + mean(alpha) I` in `O(N log N)` across all `1 + m + r` right-hand sides simultaneously) or **grid-reoriented LAPACK banded Cholesky / Block-`LDL^T`** (`bandwidth = 2 * min(nx, ny)`).
