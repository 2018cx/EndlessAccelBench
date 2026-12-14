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


def _make_signal(seed, n, dt_low, lam):
    rng = np.random.default_rng(seed)
    dt = rng.uniform(dt_low, 2.2, size=n - 1)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    w = rng.uniform(0.4, 3.5, size=n)
    knots = [0] + sorted(rng.choice(np.arange(60, n - 60), size=9, replace=False).tolist()) + [n - 1]
    x0 = np.zeros(n, dtype=np.float64)
    val = float(rng.standard_normal())
    for a, b in zip(knots[:-1], knots[1:]):
        slope = float(rng.uniform(-1.7, 1.7))
        x0[a:b + 1] = val + slope * (t[a:b + 1] - t[a])
        val = float(x0[b])
    y = x0 + rng.standard_normal(n) * (0.28 / np.sqrt(w))
    return {"t": t, "y": y, "w": w, "lam": float(lam)}


def generate(seed):
    n = 1500 if int(seed) % 2 == 0 else 1700
    return _make_signal(seed, n=n, dt_low=0.45, lam=9.5)


def generate_holdout(seed):
    n = 2100 if int(seed) % 2 == 0 else 2400
    return _make_signal(seed, n=n, dt_low=0.35, lam=11.0)


def verify(inp, out, ref_out):
    if not isinstance(out, dict):
        return False
    t, y, w, lam = inp["t"], inp["y"], inp["w"], float(inp["lam"])
    n = len(y)
    x = out.get("x")
    u = out.get("u")
    if not isinstance(x, np.ndarray) or not isinstance(u, np.ndarray):
        return False
    if x.shape != (n,) or u.shape != (n - 2,):
        return False
    if not np.issubdtype(x.dtype, np.floating) or not np.issubdtype(u.dtype, np.floating):
        return False
    if not (bool(np.all(np.isfinite(x))) and bool(np.all(np.isfinite(u)))):
        return False

    xf = np.asarray(x, dtype=np.float64)
    uf = np.clip(np.asarray(u, dtype=np.float64), -lam, lam)
    dt = np.diff(t)
    d0 = 1.0 / dt[:-1]
    d2 = 1.0 / dt[1:]
    d1 = -(d0 + d2)
    dx = d0 * xf[:-2] + d1 * xf[1:-1] + d2 * xf[2:]

    dtu = np.zeros(n, dtype=np.float64)
    dtu[:-2] += d0 * uf
    dtu[1:-1] += d1 * uf
    dtu[2:] += d2 * uf

    primal = 0.5 * float(np.sum(w * (xf - y) ** 2)) + lam * float(np.sum(np.abs(dx)))
    dual = float(np.dot(y, dtu)) - 0.5 * float(np.sum((dtu * dtu) / w))
    scale = 0.5 * float(np.sum(w * y * y)) + 1.0
    gap = primal - dual
    return gap >= -1e-11 * scale and gap <= 1e-9 * scale
