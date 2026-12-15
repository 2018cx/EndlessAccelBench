import numpy as np


def solve(inp):
    t = inp["t"]
    Y = inp["Y"]
    W = inp["W"]
    lam = float(inp["lam"])
    n, c_ch = Y.shape
    dt = np.diff(t)
    d0 = (1.0 / dt[:-1])[:, None]
    d2 = (1.0 / dt[1:])[:, None]
    d1 = -(d0 + d2)
    inv_W = 1.0 / W

    # Jacobi diagonal preconditioning on each channel's dual normal operator M_c = D diag(W_{:,c}^{-1}) D^T
    m0 = d0 * d0 * inv_W[:-2] + d1 * d1 * inv_W[1:-1] + d2 * d2 * inv_W[2:]
    m1 = d1[:-1] * d0[1:] * inv_W[1:-2] + d2[:-1] * d1[1:] * inv_W[2:-1]
    m2 = d2[:-2] * d0[2:] * inv_W[2:-2]
    s_diag = np.sqrt(m0)
    inv_s = 1.0 / s_diag
    gersh = np.ones_like(m0)
    p1 = np.abs(m1) * inv_s[:-1] * inv_s[1:]
    p2 = np.abs(m2) * inv_s[:-2] * inv_s[2:]
    gersh[:-1] += p1
    gersh[1:] += p1
    gersh[:-2] += p2
    gersh[2:] += p2
    step = (1.0 / (np.max(gersh, axis=0) * 1.01))[None, :]
    box = lam * s_diag

    z = np.zeros((n - 2, c_ch), dtype=np.float64)
    v = np.zeros((n - 2, c_ch), dtype=np.float64)
    dtu = np.zeros((n, c_ch), dtype=np.float64)
    tk = np.ones(c_ch, dtype=np.float64)
    scales = 0.5 * np.sum(W * Y * Y, axis=0) + 1.0
    tols = 5e-10 * scales

    for it in range(16000):
        uv = v * inv_s
        dtu.fill(0.0)
        dtu[:-2] += d0 * uv
        dtu[1:-1] += d1 * uv
        dtu[2:] += d2 * uv
        xv = Y - dtu * inv_W
        g = (d0 * xv[:-2] + d1 * xv[1:-1] + d2 * xv[2:]) * inv_s
        z_next = np.clip(v + step * g, -box, box)
        dz = z_next - z
        dots = np.sum((v - z_next) * dz, axis=0)
        tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        beta = np.where(dots > 0.0, 0.0, (tk - 1.0) / tn)
        tk = np.where(dots > 0.0, 1.0, tn)
        v = z_next + beta[None, :] * dz
        z = z_next
        if it % 50 == 49:
            u = z * inv_s
            dtu.fill(0.0)
            dtu[:-2] += d0 * u
            dtu[1:-1] += d1 * u
            dtu[2:] += d2 * u
            X = Y - dtu * inv_W
            dx = d0 * X[:-2] + d1 * X[1:-1] + d2 * X[2:]
            gaps = lam * np.sum(np.abs(dx), axis=0) - np.sum(dx * u, axis=0)
            if bool(np.all(gaps <= tols)):
                return {"X": X, "U": u}

    u = z * inv_s
    dtu.fill(0.0)
    dtu[:-2] += d0 * u
    dtu[1:-1] += d1 * u
    dtu[2:] += d2 * u
    return {"X": Y - dtu * inv_W, "U": u}
