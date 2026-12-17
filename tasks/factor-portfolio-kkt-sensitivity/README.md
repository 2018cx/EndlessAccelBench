# Multi-Factor Constrained Convex QP & Implicit Shock Sensitivity

## Problem Background

Institutional multi-factor portfolio construction and differentiable optimization layers repeatedly solve strictly convex quadratic programs with low-rank-plus-diagonal factor covariances `H = diag(d) + F F^T` (`K ≪ N`), budget and sector/style-neutrality equalities `A x = b`, and position/turnover box bounds `0 ≤ x ≤ u`, together with the implicit Jacobian `(∂x* / ∂c) dC` across `P` simultaneous alpha shocks:

- **Markowitz (1952)**, *"Portfolio Selection"*, *The Journal of Finance* 7(1):77–91 (`doi:10.2307/2975974`).
- **Grinold & Kahn (1999)**, *Active Portfolio Management*, 2nd ed., McGraw-Hill (multi-factor risk model QP).
- **Amos & Kolter (2017)**, *"OptNet: Differentiable Optimization as a Layer in Neural Networks"*, *ICML*, `arXiv:1703.00443`.

## Mathematical Certificate

`tests/task.py` evaluates the exact matrix-free primal-dual KKT conditions (box feasibility, linear equality feasibility, dual nonnegativity, stationarity, and complementary slackness) alongside the differentiated KKT tangent system on the active and free sets to `1e-10` tolerance in `O(N (K + P))` operations.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already implements a **Mehrotra Predictor-Corrector Primal-Dual Interior-Point Method** using **exact `K × K` Woodbury Cholesky factorizations** (`I_K + F^T D_aug^{-1} F`, zero `N × N` allocation and zero iterative CG slack), followed by an exact free-set Woodbury Cholesky solve for `(J, dnu)`. Under strong systematic market/sector factor correlation (`concentrated_beta_turnover`), naive un-damped primal active-set flipping oscillates across coupled factor modes, whereas **reduced `(K + M)`-dimensional Dual Semismooth Newton** (eliminating `x(z, nu) = clip(D^{-1}(c - F z - A^T nu), 0, u)` with globalized line search, incremental rank-`k` active-set Hessian updates, and direct `(K + M) × (K + M)` Cholesky reuse for `(J, dnu)`) achieves substantial algorithmic acceleration.
