import math
import numpy as np


def _fill_dt(out, u, d0, d1, d2):
    out.fill(0.0)
    out[:-2] += d0 * u
    out[1:-1] += d1 * u
    out[2:] += d2 * u


def solve(inp):
    t = inp["t"]
    y = inp["y"]
    w = inp["w"]
    lam = float(inp["lam"])
    n = len(y)
    dt = np.diff(t)
    d0 = 1.0 / dt[:-1]
    d2 = 1.0 / dt[1:]
    d1 = -(d0 + d2)
    inv_w = 1.0 / w

    m0 = d0 * d0 * inv_w[:-2] + d1 * d1 * inv_w[1:-1] + d2 * d2 * inv_w[2:]
    m1 = d1[:-1] * d0[1:] * inv_w[1:-2] + d2[:-1] * d1[1:] * inv_w[2:-1]
    m2 = d2[:-2] * d0[2:] * inv_w[2:-2]
    gersh = m0.copy()
    gersh[:-1] += np.abs(m1)
    gersh[1:] += np.abs(m1)
    gersh[:-2] += np.abs(m2)
    gersh[2:] += np.abs(m2)
    inv_L = 1.0 / (float(np.max(gersh)) * 1.01)

    u = np.zeros(n - 2, dtype=np.float64)
    v = np.zeros(n - 2, dtype=np.float64)
    dtu = np.zeros(n, dtype=np.float64)
    tk = 1.0
    scale = 0.5 * float(np.sum(w * y * y)) + 1.0
    tol = 5e-10 * scale

    for it in range(32000):
        _fill_dt(dtu, v, d0, d1, d2)
        xv = y - dtu * inv_w
        g = d0 * xv[:-2] + d1 * xv[1:-1] + d2 * xv[2:]
        u_next = np.clip(v + inv_L * g, -lam, lam)
        du = u_next - u
        if float(np.dot(v - u_next, du)) > 0.0:
            tk = 1.0
            v = u_next.copy()
        else:
            tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            v = u_next + ((tk - 1.0) / tn) * du
            tk = tn
        u = u_next
        if it % 80 == 79:
            _fill_dt(dtu, u, d0, d1, d2)
            x = y - dtu * inv_w
            dx = d0 * x[:-2] + d1 * x[1:-1] + d2 * x[2:]
            gap = lam * float(np.sum(np.abs(dx))) - float(np.dot(dx, u))
            if gap <= tol:
                return {"x": x, "u": u}

    _fill_dt(dtu, u, d0, d1, d2)
    x = y - dtu * inv_w
    return {"x": x, "u": u}
