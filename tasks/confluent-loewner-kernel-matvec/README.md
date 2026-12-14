# Near-Confluent Divided-Difference Loewner Operator & Adjoint Matvec

## Problem Background

Loewner divided-difference operators `L_{i,j} = (h(x_i) - h(y_j)) / (x_i - y_j)` arise in data-driven rational tangential interpolation (Antoulas–Anderson Loewner framework), Fréchet derivatives of matrix functions `Df(A)[E] = F ∘ (U^T E U)`, and confluent Cauchy-like singular integral discretizations. When evaluation grids mix exact node collisions `x_i = y_j` with tight micro-clusters `|x_i - y_j| ≈ 2^{-27}`, naive `float64` difference quotients suffer severe catastrophic cancellation while dense stabilized kernel evaluation costs `O(M N^2)` transcendental evaluations.

## Mathematical Certificate

`tests/task.py` verifies `Lv = L v` and `LTu = L^T u` against an out-of-clock **65-digit `decimal.Decimal` arbitrary-precision oracle** evaluated on the tightest near-coincident rows and columns (plus strided coordinates across the domain), alongside full-vector `2e-12` relative `ℓ_∞` consistency and exact bilinear adjointness `u^T (L v) = v^T (L^T u)`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` eliminates catastrophic cancellation analytically via the complex midpoint identity `(e^{w x} - e^{w y}) / (x - y) = w e^{w (x+y)/2} sinh(w(x-y)/2) / (w(x-y)/2)` with a 6th-order Taylor branch near zero (`O(M N^2)` vectorized NumPy). Because `h(z)` is entire analytic with bounded exponential-trigonometric Bandwidth on `[-1, 1]`, expanding `h(z)` in Chebyshev polynomials `T_k(z)` and factoring the exact polynomial divided difference `(T_k(x) - T_k(y)) / (x - y)` collapses `L` into a smooth, division-free low-rank operator `Φ(x) C Ψ(y)^T` applied in `O(N P)` BLAS work.
