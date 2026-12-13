# Certified Asymmetric Unbalanced Optimal Transport

## Problem Background

Unbalanced optimal transport with large asymmetric KL marginal penalties (`ρ_a / ε ≈ 300–600`, `ρ_b / ε ≈ 400–1000`) and pair-specific non-Euclidean cost jitter (`128 × 144` dense cost matrices) exhibits severe first-order scaling slowdown: contraction factors `ρ / (ρ + ε)` approach `1`, causing standard generalized Sinkhorn iterations to require hundreds of log-domain sweeps to reach `10^-11` duality gap.

## Mathematical Certificate

Rather than comparing against a reference solver's floating-point trajectory, `tests/task.py` evaluates the exact closed-form Fenchel-Rockafellar primal-dual gap `ρ_a KL(P 1 ‖ a e^{-f/ρ_a}) + ρ_b KL(P^T 1 ‖ b e^{-g/ρ_b})` using cancellation-safe Taylor evaluation near `log p ≈ log q`, requiring `gap ≤ 10^-12 + 10^-11 (ρ_a ∑a + ρ_b ∑b)`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` implements stabilized log-domain generalized Sinkhorn (`~115 ms` batch). Warm-starting via coarse temperature continuation and switching to a safeguarded reduced Schur-complement Newton solve (`spotrf`/`ssyrk` Hessian with `float64` exact residuals) achieves `18.36×` verified single-thread speedup.
