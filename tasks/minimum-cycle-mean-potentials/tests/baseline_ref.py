from fractions import Fraction
import numpy as np


def solve(inp):
    n = int(inp["n"])
    src = inp["src"]
    dst = inp["dst"]
    w = inp["w"]
    inf = 10**16

    D = np.full((n + 1, n), inf, dtype=np.int64)
    D[0, :] = 0
    for k in range(1, n + 1):
        prev = D[k - 1]
        cand = np.where(prev[src] < inf // 2, prev[src] + w, inf)
        nxt = np.full(n, inf, dtype=np.int64)
        np.minimum.at(nxt, dst, cand)
        D[k] = nxt

    ks = np.arange(n, dtype=np.int64)
    denoms = n - ks
    valid_d = D[:n, :] < inf // 2
    diffs = D[n, None, :] - D[:n, :]
    ratios = np.where(valid_d, diffs / denoms[:, None], -1e30)

    best_num = 10**18
    best_den = 1
    for v in range(n):
        if D[n, v] >= inf // 2:
            continue
        col_num = diffs[:, v]
        col_ok = valid_d[:, v]
        k0 = int(np.argmax(ratios[:, v]))
        mn = int(col_num[k0])
        md = int(denoms[k0])
        better = np.flatnonzero(col_ok & (col_num * md > mn * denoms))
        for kk in better:
            k_idx = int(kk)
            num, den = int(col_num[k_idx]), int(denoms[k_idx])
            if num * md > mn * den:
                mn, md = num, den
        if mn * best_den < best_num * md:
            best_num, best_den = mn, md

    fr = Fraction(best_num, best_den)
    P, Q = int(fr.numerator), int(fr.denominator)

    ws = Q * w - P
    pi = np.zeros(n, dtype=np.int64)
    for _ in range(n):
        nxt = pi.copy()
        np.minimum.at(nxt, dst, pi[src] + ws)
        if np.array_equal(nxt, pi):
            break
        pi = nxt

    tight_mask = (Q * w + pi[src] - pi[dst]) == P
    t_src = src[tight_mask]
    t_dst = dst[tight_mask]
    active = np.ones(n, dtype=bool)
    for _ in range(n):
        keep_edges = active[t_src] & active[t_dst]
        has_out = np.zeros(n, dtype=bool)
        has_out[t_src[keep_edges]] = True
        next_active = active & has_out
        if np.array_equal(next_active, active):
            break
        active = next_active

    keep_edges = active[t_src] & active[t_dst]
    succ = np.full(n, -1, dtype=np.int64)
    succ[t_src[keep_edges]] = t_dst[keep_edges]
    u = int(np.flatnonzero(active)[0])
    seen = {}
    seq = []
    while u not in seen:
        seen[u] = len(seq)
        seq.append(u)
        u = int(succ[u])
    return {
        "num": P,
        "den": Q,
        "cycle": seq[seen[u]:],
        "potentials": pi,
    }
