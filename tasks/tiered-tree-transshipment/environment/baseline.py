"""Level-batched convex resource allocation on a tree."""

import numpy as np


def _step(q, rate, extra, tier):
    # E(q) - E(q-1), for a unit increment of signed flow.
    return np.where(q > 0, np.where(q > tier[:, 0], rate[:, 0] + extra[:, 0], rate[:, 0]),
                    np.where(q <= -tier[:, 1], -rate[:, 1] - extra[:, 1], -rate[:, 1]))


def solve(inp):
    parent, demand = inp["parent"], inp["demand"]
    # All individual slopes fit in int32; counts and balances use int64.
    buy, discard, cap, tier, rate, extra = (
        np.asarray(inp[name], dtype=np.int32)
        for name in ("buy", "discard", "cap", "tier", "rate", "surcharge")
    )
    inf = 1 << 30
    n = len(parent)
    first = np.searchsorted(parent, np.arange(n + 1))
    degree = np.diff(first)
    levels = [(0, 1)]
    while levels[-1][1] < n:
        lo = levels[-1][1]
        levels.append((lo, first[lo]))
    width = cap.sum(axis=1)
    lower = -cap[:, 1]
    shift = demand.copy()
    np.subtract.at(shift, parent[1:], lower[1:])

    # msg[i] stores the ordered unit marginal costs of exporting from i,
    # inclusive of the arc toll. Pad only the unused tail of each row.
    cols = np.arange(width.max(), dtype=np.int32)
    msg = np.empty((n, len(cols)), dtype=np.int32)
    for lo, hi in reversed(levels):
        nodes = np.arange(lo, hi)
        for k in np.unique(degree[lo:hi]):
            rows = nodes[degree[lo:hi] == k]
            q = cols + (lower[rows, None] + 1)
            rank = q + shift[rows, None].astype(np.int32)
            if k:
                children = first[rows, None] + np.arange(k)
                pool = msg[children].reshape(len(rows), -1)
                pool.sort(axis=1)
                inc = np.take_along_axis(pool, np.clip(rank - 1, 0, pool.shape[1] - 1), 1)
                inc[rank <= 0] = -inf
                inc[rank > pool.shape[1]] = inf
                np.clip(inc, -discard[rows, None], buy[rows, None], out=inc)
            else:
                inc = np.where(rank <= 0, -discard[rows, None], buy[rows, None])
            if lo == 0:
                root_price = inc[0, 0]
                break
            inc += _step(q, rate[rows, :, None], extra[rows, :, None], tier[rows, :, None])
            inc[cols >= width[rows, None]] = inf
            msg[rows] = inc

    # Recover a primal schedule and supporting prices. Allocate increments
    # tied at the parent price in sibling order, respecting the node balance.
    flow = np.zeros(n, dtype=np.int64)
    price = np.empty(n, dtype=np.int64)
    price[0] = root_price
    for lo, hi in levels[1:]:
        par = parent[lo:hi]
        z = price[par].astype(np.int32)
        rows = msg[lo:hi]
        less = (rows < z[:, None]).sum(axis=1)
        ties = (rows == z[:, None]).sum(axis=1)
        prefix = np.concatenate(([0], less.cumsum()))
        start = first[par] - lo
        count = prefix[first[par + 1] - lo] - prefix[start]
        before = ties.cumsum() - ties
        need = flow[par] + shift[par] - count - (before - before[start])
        taken = less + np.clip(need, 0, ties)
        flow[lo:hi] = lower[lo:hi] + taken

        # At either boundary use the nearest available subtree marginal.
        last = np.maximum(taken, 1) - 1
        next_col = np.minimum(taken, width[lo:hi] - 1)
        ids = np.arange(hi - lo)
        prev_step = _step(lower[lo:hi] + last + 1, rate[lo:hi], extra[lo:hi], tier[lo:hi])
        next_step = _step(lower[lo:hi] + next_col + 1, rate[lo:hi], extra[lo:hi], tier[lo:hi])
        price[lo:hi] = np.clip(z - prev_step, rows[ids, last] - prev_step,
                               rows[ids, next_col] - next_step)
    return {"flow": flow, "price": price}
