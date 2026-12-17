# Exact Minimum Directed Cycle Mean & Dual Potentials

## Problem Background

Computing the exact minimum mean-weight directed cycle and its dual potential certificate arises in synchronous circuit clock-period optimization, max-plus ergodic control, and discrete-event system performance analysis:

- **Karp (1978)**, *"A characterization of the minimum cycle mean in a digraph"*, *Discrete Mathematics* 23(3):309–311 (`doi:10.1016/0012-365X(78)90011-0`).
- **Dasdan & Gupta (1998)**, *"Faster maximum and minimum mean cycle algorithms for system-performance analysis"*, *IEEE Transactions on Computer-Aided Design* 17(10):889–899 (`doi:10.1109/43.728912`).

Approximate floating-point binary search without exact rational/potential certification fails on graphs with near-tied long rational cycle means disguised by large node potential shifts.

## Mathematical Certificate

`verify(inp, out, ref_out)` checks exact LP complementary slackness in pure arbitrary-precision integer arithmetic: (1) `cycle` is a valid simple directed cycle in `G` whose exact rational mean equals `num / den` (`den > 0`), and (2) `den * w[e] + pi[src[e]] - pi[dst[e]] >= num` holds identically across all `m` edges.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already deduplicates parallel arcs, seeds `(P, Q)` from the minimum-outgoing-edge policy cycle via pointer doubling, and runs contiguous CSR `np.minimum.reduceat` Bellman–Ford with predecessor negative-cycle extraction. Across high-diameter layered networks (`n` up to `5,200`, `diameter ~ 180`) and long near-tied critical cycles (`long_critical_cycle_chain`), single-hop Bellman–Ford sweeps propagate potentials one hop per `O(m)` pass, whereas **true Howard's Policy Iteration** (evaluating exact tree potentials on the `n`-edge policy subgraph via `O(n log n)` pointer doubling / sparse reverse-BFS component updates instead of `O(m)` graph sweeps) or **Young–Tarjan–Orlin parametric shortest-path pivoting** converges in a dozen policy updates.
