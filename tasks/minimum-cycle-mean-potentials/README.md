# Exact Minimum Directed Cycle Mean & Dual Potentials

## Problem Background

Computing the exact minimum mean-weight directed cycle and its dual potential certificate arises in synchronous circuit clock-period optimization, max-plus ergodic control, and arbitrage detection. Approximate floating-point binary search without exact rational/potential certification fails on graphs with near-tied rational cycle means disguised by large node potential shifts.

## Mathematical Certificate

`verify(inp, out, ref_out)` checks exact LP complementary slackness in pure arbitrary-precision integer arithmetic: (1) `cycle` is a valid simple directed cycle in `G` whose exact rational mean equals `num / den` (`den > 0`), and (2) `den * w[e] + pi[src[e]] - pi[dst[e]] >= num` holds identically across all `m` edges. No floating-point tolerance or reference solver is needed.

## Baseline & Algorithmic Headroom

`environment/baseline.py` implements Karp's `O(n · m)` dynamic programming theorem using vectorized NumPy `np.minimum.at` edge relaxations followed by exact rational ratio minimization and vectorized Bellman–Ford potential extraction. Deeper combinatorial methods—such as multi-component Howard policy iteration or parametric shortest-path tree pivoting—converge in a handful of sparse passes instead of `2n` full sweeps.
