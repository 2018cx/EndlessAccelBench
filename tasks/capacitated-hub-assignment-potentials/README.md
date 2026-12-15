# Exact Capacitated Hub Assignment & Complementary-Slackness Potentials

## Problem Background

Many-to-one capacitated assignment (semi-discrete `b`-matching between `N` tasks/clients and `M ≪ N` servers, warehouses, or cluster centroids) is a core combinatorial primitive in balanced clustering, shard routing, and operations research. Standard general-purpose LP solvers (`scipy.optimize.linprog` HiGHS) and replicated `N × N` bipartite matching solvers fail to exploit the `M ≪ N` hub-cardinality asymmetry.

## Mathematical Certificate

`tests/task.py` verifies exact primal capacity satisfaction (`bincount(assign) == cap`), global dual feasibility (`u_i + v_j ≤ W_{i,j}` across all `N × M` pairs), and exact zero duality gap (`∑_i W_{i, assign[i]} == ∑_i u_i + ∑_j cap_j v_j`) in exact Python arbitrary-precision integers, without calling any matching or LP solver in `verify()`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` **never allocates an `N × N` expanded matrix**: it operates strictly in compact `(N, M)` space via Successive Shortest Path (initializing each item to its cheapest hub and augmenting surplus-to-deficit units via `M`-node reduced-cost Dijkstra while maintaining exact dual hub potentials `v ∈ ℤ^M`). Accelerating beyond compact SSP requires dual warm-starting on the `M`-dimensional concave dual (via entropic / L-BFGS continuation, auction scaling, or Gauss–Seidel quantile coordinate ascent to eliminate >98% of initial capacity imbalance) combined with incremental dirty-hub or priority-queue witness maintenance.
