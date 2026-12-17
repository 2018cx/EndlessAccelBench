"""Clean 1.00x baseline for Graded-Mesh Damped Power-Law Volterra Memory Resolvent.

Streams cache-resident block-row product-integration weight slabs (`O(B N)` footprint) with
cancellation-free degree-8 Horner binomial evaluation for far-field ratios `dt / tau <= 1/128`,
exact `expm1((1-alpha)*log1p(dt/tau))` near the diagonal, separable rank-1 exponential tempering,
and BLAS-3 Block-Marching (`scipy.linalg.solve_triangular` + `dgemm`).
"""

import numpy as np
from scipy.linalg import solve_triangular


def solve(inp):
    t = np.asarray(inp["t"], dtype=np.float64)
    alpha = float(inp["alpha"])
    gamma = float(inp["gamma"])
    lam = np.asarray(inp["lam"], dtype=np.float64)
    f = np.asarray(inp["f"], dtype=np.float64)

    n, c_ch = f.shape
    U = np.empty_like(f)
    U[0] = f[0]
    if n <= 1:
        return U

    m = n - 1
    om = 1.0 - alpha
    dt = np.diff(t)
    Y = f[1:].copy()

    thr = 0.0078125
    deg = 8
    coef = [0.0] * (deg + 1)
    coef[1] = om
    cc = om
    for k in range(2, deg + 1):
        cc = cc * (om - (k - 1)) / float(k)
        coef[k] = cc

    temper = gamma != 0.0
    if temper:
        ehi = np.exp(-gamma * t[1:])
        elo = np.exp(gamma * t[1:])

    blk = 96
    sb = np.empty(blk * m, dtype=np.float64)
    rb = np.empty(blk * m, dtype=np.float64)
    gb = np.empty(blk * m, dtype=np.float64)
    wb = np.empty(blk * m, dtype=np.float64)

    for s in range(0, m, blk):
        e = min(m, s + blk)
        nb = e - s
        st = sb[: nb * e].reshape(nb, e)
        np.subtract(t[s + 1 : e + 1, None], t[None, 1 : e + 1], out=st)
        strict = st > 0.0
        st[~strict] = 1.0
        r = rb[: nb * e].reshape(nb, e)
        np.divide(dt[:e], st, out=r)
        G = gb[: nb * e].reshape(nb, e)
        G.fill(coef[deg])
        for k in range(deg - 1, 1, -1):
            G *= r
            G += coef[k]
        G *= r
        G += om
        G *= r
        big = r > thr
        if bool(np.any(big)):
            G[big] = np.expm1(om * np.log1p(r[big]))
        W = wb[: nb * e].reshape(nb, e)
        np.power(st, om, out=W)
        W *= G
        W /= om
        if temper:
            W *= ehi[s:e, None]
            W *= elo[None, :e]
        if not bool(np.all(strict)):
            W[~strict] = 0.0
        di = np.arange(nb)
        W[di, di + s] = (dt[s:e] ** om) / om
        if s > 0:
            Y[s:e] -= (W[:, :s] @ Y[:s]) * lam[None, :]
        w_diag = W[:, s:e].copy()
        for c in range(c_ch):
            ac = w_diag * float(lam[c])
            ac[di, di] += 1.0
            Y[s:e, c] = solve_triangular(ac, Y[s:e, c], lower=True, check_finite=False)

    U[1:] = Y
    return U
