import numpy as np
from scipy.optimize import linear_sum_assignment


def solve(inp):
    W = inp["W"]
    cap = inp["cap"]
    ni, nh = W.shape

    col_to_hub = np.repeat(np.arange(nh, dtype=np.int64), cap)
    _, c_ind = linear_sum_assignment(np.repeat(W, cap, axis=1))
    assign = col_to_hub[c_ind]

    inf_cost = 10**18
    exch = np.full((nh, nh), inf_cost, dtype=np.int64)
    wa = W[np.arange(ni), assign]
    diff = W - wa[:, None]
    for a in range(nh):
        mask = assign == a
        if np.any(mask):
            exch[a] = np.min(diff[mask], axis=0)

    v = np.zeros(nh, dtype=np.int64)
    for _ in range(nh - 1):
        v = np.minimum(v, np.min(v[:, None] + exch, axis=0))
    u = wa - v[assign]
    return {"assign": assign, "u": u, "v": v}
