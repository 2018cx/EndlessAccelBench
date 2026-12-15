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


def _make_signals(seed, n, c_ch, dt_low, lam):
    rng = np.random.default_rng(seed)
    dt = rng.uniform(dt_low, 2.0, size=n - 1)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    W = rng.uniform(0.50, 3.0, size=(n, c_ch))
    Y = np.zeros((n, c_ch), dtype=np.float64)
    for ch in range(c_ch):
        knots = [0] + sorted(rng.choice(np.arange(35, n - 35), size=7, replace=False).tolist()) + [n - 1]
        x0 = np.zeros(n, dtype=np.float64)
        val = float(rng.standard_normal())
        for a, b in zip(knots[:-1], knots[1:]):
            slope = float(rng.uniform(-1.7, 1.7))
            x0[a : b + 1] = val + slope * (t[a : b + 1] - t[a])
            val = float(x0[b])
        Y[:, ch] = x0 + rng.standard_normal(n) * (0.28 / np.sqrt(W[:, ch]))
    return {"t": t, "Y": Y, "W": W, "lam": float(lam)}


def generate(seed):
    n = 340 if int(seed) % 2 == 0 else 380
    return _make_signals(seed, n=n, c_ch=4, dt_low=0.70, lam=5.0)


def generate_holdout(seed):
    n = 440 if int(seed) % 2 == 0 else 500
    return _make_signals(seed, n=n, c_ch=6, dt_low=0.65, lam=5.8)


def verify(inp, out, ref_out):
    if not isinstance(out, dict) or set(out.keys()) != {"X", "U"}:
        return False
    t, Y, W, lam = inp["t"], inp["Y"], inp["W"], float(inp["lam"])
    n, c_ch = Y.shape
    X = out.get("X")
    U = out.get("U")
    if not isinstance(X, np.ndarray) or not isinstance(U, np.ndarray):
        return False
    if X.shape != (n, c_ch) or U.shape != (n - 2, c_ch):
        return False
    if not np.issubdtype(X.dtype, np.floating) or not np.issubdtype(U.dtype, np.floating):
        return False
    if not (bool(np.all(np.isfinite(X))) and bool(np.all(np.isfinite(U)))):
        return False

    Xf = np.asarray(X, dtype=np.float64)
    Uf = np.clip(np.asarray(U, dtype=np.float64), -lam, lam)
    dt = np.diff(t)
    d0 = (1.0 / dt[:-1])[:, None]
    d2 = (1.0 / dt[1:])[:, None]
    d1 = -(d0 + d2)
    dx = d0 * Xf[:-2] + d1 * Xf[1:-1] + d2 * Xf[2:]

    dtu = np.zeros((n, c_ch), dtype=np.float64)
    dtu[:-2] += d0 * Uf
    dtu[1:-1] += d1 * Uf
    dtu[2:] += d2 * Uf

    primal = 0.5 * np.sum(W * (Xf - Y) ** 2, axis=0) + lam * np.sum(np.abs(dx), axis=0)
    dual = np.sum(Y * dtu, axis=0) - 0.5 * np.sum((dtu * dtu) / W, axis=0)
    scale = 0.5 * np.sum(W * Y * Y, axis=0) + 1.0
    gap = primal - dual
    return bool(np.all(gap >= -1e-11 * scale) and np.all(gap <= 1e-9 * scale))
