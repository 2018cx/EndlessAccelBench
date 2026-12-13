# Decaying Causal Attention v2: Exact RoPE Gated Second-Order Taylor Kernel

## Problem Background

Linearizing quadratic `O(L^2)` sequence operators without sacrificing numerical fidelity is a central problem in modern sequence modeling. In this task, each token pair `(t, s)` combines Rotary Position Embeddings (`RoPE`), data-dependent prefix log-decay gates `g_t ∈ [-0.015, -0.0003]`, and strictly positive second-order Taylor exponential weights `1 + S_{t,s} + ½ S_{t,s}^2` normalized causally over `L = 3,584` tokens (`d = 16`). Slow decay regimes keep full-prefix interactions numerically active, ruling out sliding-window or low-precision approximations.

## Mathematical Certificate

The verifier checks exact `float64` operator equivalence (`max |out - ref_out| ≤ 1e-9` with finite `float64` shape `(3584, 16)`) across public and hidden holdout sequences. Dropping second-order cross terms, truncating causal prefixes, or downcasting accumulation to `float32` fails the `1e-9` uniform residual gate.

## Baseline & Algorithmic Headroom

`environment/baseline.py` implements a clean vectorized `float64` reference that applies exact complex-plane rotary embeddings, forms the causal decay and Gram matrices via BLAS matrix multiplication, and normalizes rows (`~880 ms` per batch on single-thread CPU). Exploiting the exact finite-rank tensor structure of `(1 + ⟨q_t, k_s⟩ + ½⟨q_t, k_s⟩^2)` under tile-local exponential rescaling reduces complexity from `O(L^2 d)` to `O(L d^2)` batched prefix scans, unlocking over `50×` single-thread speedup.
