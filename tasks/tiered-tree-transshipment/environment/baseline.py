"""Batched min-sum convolution of piecewise linear subtree costs."""
import numpy as np


def solve(inp):
    parent = inp["parent"]
    n = len(parent)
    first = np.searchsorted(parent, np.arange(n + 1))
    levels = [(0, 1)]
    while levels[-1][1] < n:
        lo = levels[-1][1]
        levels.append((lo, first[lo]))
    up, down = inp["cap"].T
    tu, td = inp["tier"].T
    ru, rd = inp["rate"].T
    su, sd = inp["surcharge"].T
    shift = inp["demand"].copy()
    np.add.at(shift, parent[1:], down[1:])
    floor, ceiling = -inp["discard"], inp["buy"]
    messages = []
    ids = np.empty(0, dtype=np.int64)
    for lo, hi in reversed(levels):
        nodes = np.arange(lo, hi)
        # Encode the coordinate (node, number of increments) with stride
        # larger than the sum of the two directional capacities.
        start = nodes * 2048
        finish = start + down[nodes] + up[nodes] + (nodes == 0)
        origin = start + down[nodes] - shift[nodes]
        if ids.size:
            # Sort runs by parent and slope. Signed slopes fit in 20 bits;
            # a run is at most 1024 units long.
            key = (parent[ids] << 31) + (price << 11) + length
            key.sort()
            p = (key + (1 << 30)) >> 31
            slope = (key - (p << 31)) >> 11
            count = key & 2047
            ends = count.cumsum()
            offset = np.zeros(hi - lo, dtype=np.int64)
            boundary = np.r_[True, p[1:] != p[:-1]]
            offset[p[boundary] - lo] = (ends - count)[boundary]
            ends += (origin - offset)[p - lo]
            # Boundary runs account for disposal and purchase. Clip the
            # pooled cumulative counts to the outgoing capacity interval.
            index = p - lo
            ends = np.clip(ends, start[index], finish[index])
            slope = np.clip(slope, floor[p], ceiling[p])
            k = np.bincount(index, minlength=hi-lo)
            last = k.cumsum() + 2*np.arange(hi-lo) + 1
            head = last - k - 1
            bounds = np.empty(last[-1]+1, dtype=np.int64)
            costs = np.empty_like(bounds)
            mid = np.arange(len(p)) + 2*index + 1
            bounds[mid], costs[mid] = ends, slope
            bounds[head] = np.clip(origin, start, finish)
            costs[head] = floor[nodes]
            bounds[last], costs[last] = finish, ceiling[nodes]
        else:
            bounds = np.column_stack((np.clip(origin, start, finish), finish)).ravel()
            costs = np.column_stack((floor[nodes], ceiling[nodes])).ravel()
        keep = (bounds > (bounds // 2048)*2048) & np.r_[True, bounds[1:] != bounds[:-1]]
        bounds, costs = bounds[keep], costs[keep]
        if lo == 0:
            root = costs[0]
            break
        # Coalesce equal slopes before splitting at the three toll changes.
        keep = np.r_[(costs[1:] != costs[:-1]) | (bounds[1:]//2048 != bounds[:-1]//2048), True]
        bounds, costs = bounds[keep], costs[keep]
        zero = start + down[nodes]
        end = np.unique(np.concatenate((bounds, zero - td[nodes], zero, zero + tu[nodes])))
        base = costs[np.searchsorted(bounds, end)]
        ids = end // 2048
        pos = end % 2048
        length = np.diff(pos, prepend=0)
        reset = np.r_[True, ids[1:] != ids[:-1]]
        length[reset] = pos[reset]
        q = pos - down[ids]
        toll = np.where(q > 0, ru[ids] + su[ids]*(q > tu[ids]),
                        -rd[ids] - sd[ids]*(q <= -td[ids]))
        price = base + toll
        messages.append((lo, hi, ids, end, length, price, base))

    flow = np.zeros(n, dtype=np.int64)
    prices = np.empty(n, dtype=np.int64)
    prices[0] = root
    for lo, hi, ids, end, length, price, base in reversed(messages):
        nodes = np.arange(lo, hi)
        par = parent[nodes]
        z = prices[par]
        ref = z[ids-lo]
        # All weighted counts are small integers, exactly representable in float64.
        less = np.bincount(ids-lo, length*(price < ref)).astype(np.int64)
        ties = np.bincount(ids-lo, length*(price == ref)).astype(np.int64)
        prefix = np.r_[0, less.cumsum()]
        start = first[par] - lo
        count = prefix[first[par + 1] - lo] - prefix[start]
        before = ties.cumsum() - ties
        need = flow[par] + shift[par] - count - (before - before[start])
        taken = less + np.clip(need, 0, ties)
        flow[nodes] = taken - down[nodes]
        # Intersect adjacent supporting slopes at the chosen export.
        coord = nodes*2048 + taken
        left = np.searchsorted(end, coord)
        right = np.searchsorted(end, coord + (taken < up[nodes]+down[nodes]))
        prices[nodes] = np.clip(z - price[left] + base[left], base[left], base[right])
    return {"flow": flow, "price": prices}
