# High-Dimensional Certified Discrete Optimal Transport

## Problem Background

Exact unregularized discrete optimal transport on `n = 2,048–4,096` points in `8D` and `16D` involves dense `n × n` bipartite graphs (`~1.6 × 10^7` edges per instance) where spatial k-d tree pruning degrades and approximate entropic Sinkhorn plans cannot satisfy exact vertex optimality.

## Mathematical Certificate

The verifier checks **exact integer marginal feasibility** in units of `2^-42` on at most `n + m - 1` positive tree/forest arcs, conservatively repairs dual potentials `(u, v)` against all `n × m` pairwise squared Euclidean costs with IEEE-754 directed rounding (`np.nextafter`), and requires certified relative primal-dual optimality gap `0 ≤ (U - L) / max(|U|, 10^-12) ≤ 10^-12`. Approximate or uncertified solvers fail unconditionally.

## Baseline & Algorithmic Headroom

`environment/baseline.py` implements an active-set sparse dual/primal refinement baseline (`~6.4 s` batch). Combining coarse-to-fine entropic dual pricing for candidate graph sparsification with a custom primal network simplex over exact `int64` binary-rational flows and blockwise full-matrix violation repair achieves `8×+` certified acceleration across all four timing groups.
