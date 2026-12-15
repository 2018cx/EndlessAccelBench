# Multi-Factor Constrained Convex QP & Implicit Shock Sensitivity

## Problem Background

Large-scale portfolio construction, resource allocation, and differentiable optimization layers repeatedly solve strictly convex quadratic programs with diagonal-plus-low-rank multiscale factor covariances `H = diag(d) + F F^T` (`K ≪ N`), budget/sector-neutrality equalities `A x = b`, and box constraints `0 ≤ x ≤ u`, together with the implicit Jacobian `(∂x* / ∂c) dC` across `P` simultaneous linear objective perturbations.

## Mathematical Certificate

`tests/task.py` evaluates the exact matrix-free primal-dual KKT conditions (box feasibility, linear equality feasibility, dual nonnegativity, stationarity, and complementary slackness) alongside the differentiated KKT tangent system on the active and free sets to `1e-10` tolerance in `O(N (K + P))` operations.

## Baseline & Algorithmic Headroom

`environment/baseline.py` **never forms any `N × N` matrix**: it implements a strictly matrix-free `O(N K)` Primal-Dual Interior-Point Newton method solving each barrier KKT system and the reduced free-variable sensitivity system via symmetrically diagonal-scaled batched Conjugate Gradients (`(I + D_aug^{-1/2} F F^T D_aug^{-1/2}) Y = D_aug^{-1/2} B`, whose condition number stays bounded across all barrier slacks `s → 0`). Accelerating beyond iterative matrix-free PCG requires exact `K × K` Woodbury capacitance Cholesky factorizations combined with Mehrotra predictor-corrector steps or semismooth active-set Newton restricted to the free asset subset.
