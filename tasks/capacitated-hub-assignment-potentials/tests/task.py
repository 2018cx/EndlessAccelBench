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


def _make_hub_instance(seed, n_items, n_hubs):
    rng = np.random.default_rng(seed)
    pts = rng.integers(-6000, 6001, size=(n_items, 3))
    hubs = rng.integers(-5000, 5001, size=(n_hubs, 3))
    jitter = rng.integers(0, 1600, size=(n_items, n_hubs))
    W = (np.sum(np.abs(pts[:, None, :] - hubs[None, :, :]), axis=2) + jitter).astype(np.int64)
    raw = rng.uniform(0.55, 1.55, size=n_hubs)
    caps = np.maximum(2, np.floor(raw / raw.sum() * n_items).astype(np.int64))
    diff = n_items - int(caps.sum())
    if diff >= 0:
        caps[0] += diff
    else:
        for j in np.argsort(-caps):
            take = min(-diff, int(caps[j]) - 2)
            caps[j] -= take
            diff += take
            if diff == 0:
                break
    return {"W": W, "cap": caps}


def generate(seed):
    n = 1520 if int(seed) % 2 == 0 else 1660
    return _make_hub_instance(seed, n_items=n, n_hubs=14)


def generate_holdout(seed):
    n = 2160 if int(seed) % 2 == 0 else 2340
    return _make_hub_instance(seed, n_items=n, n_hubs=18)


def verify(inp, out, ref_out):
    if not isinstance(out, dict) or set(out.keys()) != {"assign", "u", "v"}:
        return False
    W = inp["W"]
    cap = inp["cap"]
    ni, nh = W.shape

    assign = out.get("assign")
    u = out.get("u")
    v = out.get("v")
    if not (isinstance(assign, np.ndarray) and isinstance(u, np.ndarray) and isinstance(v, np.ndarray)):
        return False
    if assign.shape != (ni,) or u.shape != (ni,) or v.shape != (nh,):
        return False
    if not (
        np.issubdtype(assign.dtype, np.integer)
        and np.issubdtype(u.dtype, np.integer)
        and np.issubdtype(v.dtype, np.integer)
    ):
        return False

    a64 = np.asarray(assign, dtype=np.int64)
    u64 = np.asarray(u, dtype=np.int64)
    v64 = np.asarray(v, dtype=np.int64)
    if int(np.min(a64)) < 0 or int(np.max(a64)) >= nh:
        return False
    if not bool(np.array_equal(np.bincount(a64, minlength=nh), cap)):
        return False

    # Guard against int64 overflow in u_i + v_j by bounding magnitude, then check exact feasibility & zero gap
    max_bound = 10**15
    if int(np.max(np.abs(u64))) > max_bound or int(np.max(np.abs(v64))) > max_bound:
        return False
    if bool(np.any(u64[:, None] + v64[None, :] > W)):
        return False

    primal_cost = sum(int(W[i, int(a64[i])]) for i in range(ni))
    dual_obj = sum(int(x) for x in u64) + sum(int(c) * int(val) for c, val in zip(cap, v64))
    return primal_cost == dual_obj
