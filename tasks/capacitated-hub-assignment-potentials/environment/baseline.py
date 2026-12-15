import numpy as np


def solve(inp):
    """Compact (N, M) Successive Shortest Path directly on the M-hub exchange graph (zero N x N expansion)."""
    W = inp["W"]
    cap = inp["cap"]
    ni, nh = W.shape
    inf_cost = 10**18
    idx_n = np.arange(ni)
    idx_h = np.arange(nh)

    assign = np.argmin(W, axis=1).astype(np.int64)
    v = np.zeros(nh, dtype=np.int64)
    counts = np.bincount(assign, minlength=nh).astype(np.int64)
    exch = np.empty((nh, nh), dtype=np.int64)
    wit = np.empty((nh, nh), dtype=np.int64)

    while True:
        surplus = np.flatnonzero(counts > cap)
        if len(surplus) == 0:
            break
        wa = W[idx_n, assign]
        diff = W - wa[:, None]
        for a in range(nh):
            items = np.flatnonzero(assign == a)
            if len(items) == 0:
                exch[a, :] = inf_cost
                wit[a, :] = -1
            else:
                da = diff[items]
                pos = np.argmin(da, axis=0)
                exch[a, :] = da[pos, idx_h]
                wit[a, :] = items[pos]

        dist = np.full(nh, inf_cost, dtype=np.int64)
        parent = np.full(nh, -1, dtype=np.int64)
        used = np.zeros(nh, dtype=bool)
        dist[surplus] = 0
        sink = -1
        for _ in range(nh):
            cand = np.where(used, inf_cost, dist)
            u_hub = int(np.argmin(cand))
            du = int(cand[u_hub])
            if du >= inf_cost:
                break
            used[u_hub] = True
            if counts[u_hub] < cap[u_hub]:
                sink = u_hub
                break
            nd = du + exch[u_hub] + int(v[u_hub]) - v
            imp = (~used) & (exch[u_hub] < inf_cost) & (nd < dist)
            if np.any(imp):
                dist[imp] = nd[imp]
                parent[imp] = u_hub

        v[used] -= int(dist[sink]) - dist[used]
        cur = sink
        while parent[cur] != -1:
            prv = int(parent[cur])
            assign[int(wit[prv, cur])] = cur
            cur = prv
        counts[cur] -= 1
        counts[sink] += 1

    u = W[idx_n, assign] - v[assign]
    return {"assign": assign, "u": u, "v": v}
