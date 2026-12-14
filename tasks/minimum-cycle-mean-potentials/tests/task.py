import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 4
ROUNDS = 5
TIME_LIMIT_S = 35.0


def _make_graph(seed, n, avg_deg):
    rng = np.random.default_rng(seed)
    m_rand = n * avg_deg
    rs = rng.integers(0, n, size=m_rand, dtype=np.int64)
    rd = rng.integers(0, n - 1, size=m_rand, dtype=np.int64)
    rd = np.where(rd >= rs, rd + 1, rd)
    rw = rng.integers(260, 4500, size=m_rand, dtype=np.int64)

    perm = rng.permutation(n)
    hs = perm.astype(np.int64)
    hd = np.roll(perm, -1).astype(np.int64)
    hw = rng.integers(320, 1400, size=n, dtype=np.int64)

    c_src, c_dst, c_w = [], [], []
    for clen, base_w in ((13, 242), (19, 241), (23, 241)):
        cyc = rng.choice(n, size=clen, replace=False)
        c_src.append(cyc.astype(np.int64))
        c_dst.append(np.roll(cyc, -1).astype(np.int64))
        c_w.append(base_w + rng.integers(0, 4, size=clen, dtype=np.int64))

    src_all = np.concatenate([rs, hs, *c_src])
    dst_all = np.concatenate([rd, hd, *c_dst])
    w_raw = np.concatenate([rw, hw, *c_w])

    # Deduplicate directed (u, v) keeping minimum edge weight, then disguise with large potential shifts
    keys = src_all * n + dst_all
    order = np.argsort(w_raw, kind="mergesort")
    keys_sorted = keys[order]
    _, first_idx = np.unique(keys_sorted, return_index=True)
    keep = order[first_idx]
    src = src_all[keep]
    dst = dst_all[keep]
    w_base = w_raw[keep]

    pot = rng.integers(-12000, 12000, size=n, dtype=np.int64)
    w_shifted = w_base + pot[dst] - pot[src]
    shift = int(-np.min(w_shifted) + 100)
    return {
        "n": n,
        "src": np.ascontiguousarray(src, dtype=np.int64),
        "dst": np.ascontiguousarray(dst, dtype=np.int64),
        "w": np.ascontiguousarray(w_shifted + shift, dtype=np.int64),
    }


def generate(seed):
    n = 480 if int(seed) % 2 == 0 else 520
    return _make_graph(seed, n=n, avg_deg=12)


def generate_holdout(seed):
    n = 680 if int(seed) % 2 == 0 else 740
    return _make_graph(seed, n=n, avg_deg=14)


def verify(inp, out, ref_out):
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

    # Use Python object/arbitrary-precision ints if Q is large so dual check cannot overflow int64
    pi_list = [int(x) for x in pi.tolist()]
    for u, v, wt in zip(src.tolist(), dst.tolist(), w.tolist()):
        if Q * wt + pi_list[u] - pi_list[v] < P:
            return False
    return True
