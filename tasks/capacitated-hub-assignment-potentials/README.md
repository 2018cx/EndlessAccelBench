# Exact Capacitated Hub Assignment & Complementary-Slackness Potentials

## Problem Background

Many-to-one capacitated assignment (semi-discrete `b`-matching between `N` tasks/clients and `M ≪ N` servers, warehouses, or cluster centroids) is a core combinatorial primitive in balanced clustering, shard routing, and operations research. Standard general-purpose LP solvers (`scipy.optimize.linprog` HiGHS) and replicated `N × N` bipartite matching solvers fail to exploit the `M ≪ N` hub-cardinality asymmetry.

## Mathematical Certificate

`tests/task.py` verifies exact primal capacity satisfaction (`bincount(assign) == cap`), global dual feasibility (`u_i + v_j ≤ W_{i,j}` across all `N × M` pairs), and exact zero duality gap (`∑_i W_{i, assign[i]} == ∑_i u_i + ∑_j cap_j v_j`) in exact Python arbitrary-precision integers, without calling any matching or LP solver in `verify()`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` expands the `M` capacitated hubs into `N` unit-capacity columns (`np.repeat(W, cap, axis=1)`), solves the `N × N` assignment via compiled C++ Jonker–Volgenant (`scipy.optimize.linear_sum_assignment`), and extracts exact integer hub potentials `v ∈ ℤ^M` via Bellman–Ford on the `M × M` tight exchange graph. Recognizing that the LP dual depends on only `M` integer hub potentials `v ∈ ℤ^M` allows dual coordinate quantile/auction warm-starting plus `M`-node exchange-graph shortest-path augmentation in `O(N M)` work instead of `O(N^3)`.
