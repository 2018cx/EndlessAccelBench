import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("layered_ring_digraph", "long_critical_cycle_chain")


def worked_sample():
    """Exact 3-node, 4-edge worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "n": 3,
        "src": np.array([0, 1, 2, 1], dtype=np.int64),
        "dst": np.array([1, 2, 0, 0], dtype=np.int64),
        "w": np.array([3, 2, 2, 2], dtype=np.int64),
    }
    expected_out = {
        "num": 7,
        "den": 3,
        "cycle": [0, 1, 2],
        "potentials": np.array([0, 2, 1], dtype=np.int64),
    }
    return inp, expected_out


def _make_graph(seed, n, avg_deg, regime):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # High-diameter layered band graph: edges jump forward 1..(avg_deg+2) steps along perm (diameter ~ n / avg_deg)
    u_parts = [perm.astype(np.int64)]
    v_parts = [np.roll(perm, -1).astype(np.int64)]
    w_parts = [rng.integers(290, 950, size=n, dtype=np.int64)]

    max_jump = max(6, avg_deg * 2)
    m_band = n * (avg_deg - 1)
    pos_u = rng.integers(0, n, size=m_band, dtype=np.int64)
    jumps = rng.integers(1, max_jump + 1, size=m_band, dtype=np.int64)
    # Mix 5% backward local arcs to create rich intersecting local cycles without collapsing global diameter
    back_mask = rng.random(m_band) < 0.08
    jumps = np.where(back_mask, -rng.integers(1, 6, size=m_band, dtype=np.int64), jumps)
    pos_v = (pos_u + jumps) % n
    u_parts.append(perm[pos_u].astype(np.int64))
    v_parts.append(perm[pos_v].astype(np.int64))
    w_parts.append(rng.integers(265, 3800, size=m_band, dtype=np.int64))

    if regime == "long_critical_cycle_chain":
        # Cascade of progressively slightly-better long cycles so single-hop Bellman-Ford must propagate across large diameter
        n_layers = max(40, n // 45)
        stride = max(1, n // n_layers)
        for idx_c, (clen, extra) in enumerate(((29, 11), (43, 9), (61, 7), (83, 3))):
            if clen < n:
                offsets = (np.arange(clen) * max(1, n // clen) + idx_c * 7) % n
                cyc = perm[offsets].astype(np.int64)
                u_parts.append(cyc)
                v_parts.append(np.roll(cyc, -1))
                cw = np.full(clen, 241, dtype=np.int64)
                cw[: min(extra, clen)] += 1
                w_parts.append(cw)
        _ = stride
    else:
        for idx_c, (clen, base_w) in enumerate(((19, 243), (31, 242), (47, 241))):
            if clen < n:
                offsets = (np.arange(clen) * max(1, n // clen) + idx_c * 11) % n
                cyc = perm[offsets].astype(np.int64)
                u_parts.append(cyc)
                v_parts.append(np.roll(cyc, -1))
                w_parts.append(base_w + rng.integers(0, 3, size=clen, dtype=np.int64))

    src_all = np.concatenate(u_parts)
    dst_all = np.concatenate(v_parts)
    w_raw = np.concatenate(w_parts)

    keys = src_all * n + dst_all
    order = np.argsort(w_raw, kind="mergesort")
    keys_sorted = keys[order]
    _, first_idx = np.unique(keys_sorted, return_index=True)
    keep = order[first_idx]
    src = src_all[keep]
    dst = dst_all[keep]
    w_base = w_raw[keep]

    # Smooth + random node-potential disguise hides true edge slacks from greedy 1-step min-edge selection
    rank_of = np.empty(n, dtype=np.int64)
    rank_of[perm] = np.arange(n, dtype=np.int64)
    pot = (22000.0 * np.sin(2.0 * np.pi * rank_of / n)).astype(np.int64) + rng.integers(-18000, 18000, size=n, dtype=np.int64)
    w_shifted = w_base + pot[dst] - pot[src]
    shift = int(-np.min(w_shifted) + 100)
    return {
        "n": int(n),
        "src": np.ascontiguousarray(src, dtype=np.int64),
        "dst": np.ascontiguousarray(dst, dtype=np.int64),
        "w": np.ascontiguousarray(w_shifted + shift, dtype=np.int64),
    }


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((1200, 12), (2200, 13), (3400, 14))
    n, deg = specs[scale]
    return _make_graph(seed + scale * 73, n=n, avg_deg=deg, regime=group)


def generate_holdout_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((1800, 13), (3400, 14), (5200, 15))
    n, deg = specs[scale]
    return _make_graph(seed + 450_047 + scale * 163, n=n, avg_deg=deg, regime=group)


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, dict):
        return False
    num = out.get("num")
    den = out.get("den")
    cyc = out.get("cycle")
    pi = out.get("potentials")
    if isinstance(num, bool) or isinstance(den, bool):
        return False
    if not isinstance(num, (int, np.integer)) or not isinstance(den, (int, np.integer)):
        return False
    P, Q = int(num), int(den)
    if Q <= 0:
        return False
    if not isinstance(cyc, (list, tuple, np.ndarray)) or not isinstance(pi, np.ndarray):
        return False
    n = int(inp["n"])
    if pi.shape != (n,) or not np.issubdtype(pi.dtype, np.integer):
        return False
    k = len(cyc)
    if not (1 <= k <= n):
        return False
    cyc_ints = []
    for v in cyc:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            return False
        vi = int(v)
        if not (0 <= vi < n):
            return False
        cyc_ints.append(vi)
    if len(set(cyc_ints)) != k:
        return False

    src, dst, w = inp["src"], inp["dst"], inp["w"]
    edge_map = {}
    for u, v, wt in zip(src.tolist(), dst.tolist(), w.tolist()):
        key = (u, v)
        if key not in edge_map or wt < edge_map[key]:
            edge_map[key] = wt

    cyc_sum = 0
    for i in range(k):
        key = (cyc_ints[i], cyc_ints[(i + 1) % k])
        if key not in edge_map:
            return False
        cyc_sum += edge_map[key]
    if P * k != Q * cyc_sum:
        return False

    pi64 = np.asarray(pi, dtype=np.int64)
    if Q <= (1 << 20) and int(np.max(np.abs(pi64))) <= (1 << 52) and int(np.max(np.abs(w))) <= (1 << 35):
        return bool(np.all(Q * w + pi64[src] - pi64[dst] >= P))

    pi_list = [int(x) for x in pi.tolist()]
    for u, v, wt in zip(src.tolist(), dst.tolist(), w.tolist()):
        if Q * wt + pi_list[u] - pi_list[v] < P:
            return False
    return True
