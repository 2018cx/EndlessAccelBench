import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 3
ROUNDS = 5
TIME_LIMIT_S = 35.0
MOD = 1_000_000_007


def _make_recurrence(seed, deg, k_queries):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MOD, size=deg, dtype=np.int64)
    seq = np.empty(2 * deg, dtype=np.int64)
    seq[:deg] = rng.integers(1, MOD, size=deg, dtype=np.int64)
    a_rev = a[::-1]
    for i in range(deg, 2 * deg):
        win = seq[i - deg:i]
        acc = 0
        for s in range(0, deg, 8):
            acc = (acc + int(np.sum(win[s:s + 8] * a_rev[s:s + 8]))) % MOD
        seq[i] = acc
    queries = rng.integers(10**14, 10**17, size=k_queries, dtype=np.int64)
    return {"seq": seq, "queries": queries, "mod": MOD}


def generate(seed):
    deg = 170 if int(seed) % 2 == 0 else 190
    return _make_recurrence(seed, deg=deg, k_queries=12)


def generate_holdout(seed):
    deg = 240 if int(seed) % 2 == 0 else 260
    return _make_recurrence(seed, deg=deg, k_queries=16)


def verify(inp, out, ref_out):
    if not isinstance(out, dict):
        return False
    poly = out.get("poly")
    vals = out.get("values")
    if not isinstance(poly, np.ndarray) or not isinstance(vals, np.ndarray):
        return False
    if not (np.issubdtype(poly.dtype, np.integer) and np.issubdtype(vals.dtype, np.integer)):
        return False
    ref_poly = ref_out["poly"]
    ref_vals = ref_out["values"]
    if poly.shape != ref_poly.shape or vals.shape != ref_vals.shape:
        return False
    mod = int(inp["mod"])
    if bool(np.any((poly < 0) | (poly >= mod))) or bool(np.any((vals < 0) | (vals >= mod))):
        return False
    if int(poly[-1]) != 1:
        return False

    seq = inp["seq"]
    deg = len(poly) - 1
    for i in range(deg, len(seq)):
        win = seq[i - deg:i + 1]
        acc = 0
        for s in range(0, deg + 1, 8):
            acc = (acc + int(np.sum(win[s:s + 8] * poly[s:s + 8]))) % mod
        if acc != 0:
            return False

    return bool(np.array_equal(poly, ref_poly) and np.array_equal(vals, ref_vals))
