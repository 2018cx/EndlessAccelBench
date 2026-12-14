# Multi-Factor Constrained Convex QP & Implicit Shock Sensitivity

## Problem Background

Large-scale portfolio construction, resource allocation, and differentiable optimization layers repeatedly solve strictly convex quadratic programs with diagonal-plus-low-rank factor covariances `H = diag(d) + F F^T` (`K ≪ N`), budget/neutrality equalities `A x = b`, and box constraints `0 ≤ x ≤ u`, together with the implicit Jacobian `(∂x* / ∂c) dC` needed for bilevel risk attribution and gradient-based policy learning.

## Mathematical Certificate

`tests/task.py` evaluates the exact matrix-free primal-dual KKT conditions (box feasibility, linear equality feasibility, dual nonnegativity, stationarity, and complementary slackness) alongside the differentiated KKT tangent system on the active and free sets to `1e-10` tolerance in `O(N K)` operations.

## Baseline & Algorithmic Headroom

`environment/baseline.py` implements a clean second-order Primal-Dual Interior-Point Newton method using compiled LAPACK dense Cholesky factorizations (`scipy.linalg.cho_factor` / `cho_solve`) on `H + Σ` and the reduced free-variable Hessian (`O(N^3)` per factorization). Exploiting the Woodbury capacitance identity `(diag(w) + F F^T)^{-1}` (or semismooth active-set Newton with rank-`K` Woodbury updates) reduces every linear solve from `N × N` to a `K × K` Cholesky factorization in `O(N K^2)` work.
