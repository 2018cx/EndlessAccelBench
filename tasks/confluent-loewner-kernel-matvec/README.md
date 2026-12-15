# Near-Confluent Kramers–Kronig Divided-Difference Loewner Operator & Adjoint Matvec

## Problem Background

Loewner divided-difference operators `L_{i,j} = (h(x_i) - h(y_j)) / (x_i - y_j)` arise in data-driven rational tangential interpolation (Antoulas–Anderson Loewner framework), Kramers–Kronig Hilbert-dispersion integral equations, and Fréchet derivatives of logarithmic matrix functions. When `h(z)` carries complex branch points `a_m ± i η_m` close to the real axis (`η_m ≈ 0.02`) AND the node sets mix exact collisions `x_i = y_j` with tight micro-clusters `|x_i - y_j| ≈ 2^{-28}`, both naive `float64` difference quotients (catastrophic cancellation) and global polynomial approximations on `[-1, 1]` (divergent/high-degree Bernstein ellipse) fail.

## Mathematical Certificate

`tests/task.py` verifies `Lv = L v` and `LTu = L^T u` against an out-of-clock **60-digit `decimal.Decimal` arbitrary-precision oracle** evaluated on the tightest near-coincident rows and columns, alongside full-vector `2e-12` relative `ℓ_∞` consistency and exact bilinear adjointness `u^T (L v) = v^T (L^T u)`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` eliminates catastrophic cancellation analytically in pure real arithmetic via the exact midpoint identities `(ln((x-a)^2+η^2) - ln((y-a)^2+η^2)) / (2(x-y)) = (μ / S) (arctanh(q) / q)` and `(arctan((x-a)/η) - arctan((y-a)/η)) / (x-y) = atan2(2ηδ, μ^2 - δ^2 + η^2) / (2δ)` with 6th-order Taylor transitions (`O(M N^2)` vectorized NumPy). Accelerating beyond `O(M N^2)` requires spatial 1D hierarchical/multipole decomposition—separating far-field pairs `|x_i - y_j| ≥ τ` into two `1 / (x_i - y_j)` Cauchy Fast Multipole / Chebyshev-panel passes (`h(x) (C v) - C(h(y) v)`) while evaluating the exact cancellation-free kernel only on near-field neighbor bins.
