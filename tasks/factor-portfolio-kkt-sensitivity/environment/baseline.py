import numpy as np


def _scaled_batched_cg(diag_vec, F_mat, B, tol, max_iter=180):
    """Symmetrically scaled matrix-free CG on (I + G G^T) Y = D^{-1/2} B (zero N x N allocation)."""
    inv_sqrt = 1.0 / np.sqrt(diag_vec)
    G = inv_sqrt[:, None] * F_mat
    Bs = inv_sqrt[:, None] * B
    Y = np.zeros_like(Bs)
    R = Bs.copy()
    P = R.copy()
    rr = np.sum(R * R, axis=0)
    b_norm = np.maximum(1e-30, np.max(np.abs(Bs), axis=0))
    for _ in range(max_iter):
        AP = P + G @ (G.T @ P)
        pAp = np.maximum(np.sum(P * AP, axis=0), 1e-300)
        alpha = rr / pAp
        Y += P * alpha[None, :]
        R -= AP * alpha[None, :]
        if bool(np.all(np.max(np.abs(R), axis=0) <= tol * b_norm)):
            break
        rr_new = np.sum(R * R, axis=0)
        beta = rr_new / np.maximum(rr, 1e-300)
        P = R + P * beta[None, :]
        rr = rr_new
    return inv_sqrt[:, None] * Y


def solve(inp):
    d = inp["d"]
    F = inp["F"]
    c = inp["c"]
    A = inp["A"]
    b = inp["b"]
    u = inp["u"]
    dC = inp["dC"]

    n = len(d)
    m = A.shape[0]
    x = 0.5 * u.copy()
    nu = np.zeros(m, dtype=np.float64)
    m_lo = np.ones(n, dtype=np.float64)
    m_hi = np.ones(n, dtype=np.float64)

    c_scale = 1.0 + float(np.max(np.abs(c)))
    b_scale = 1.0 + float(np.max(np.abs(b)))
    AT = A.T

    for _ in range(32):
        s_lo = x
        s_hi = u - x
        Hx = d * x + F @ (F.T @ x)
        r_d = Hx - c + AT @ nu - m_lo + m_hi
        r_p = A @ x - b
        mu = (float(np.dot(s_lo, m_lo)) + float(np.dot(s_hi, m_hi))) / (2.0 * n)
        if (
            mu <= 1e-13
            and float(np.max(np.abs(r_d))) <= 1e-11 * c_scale
            and float(np.max(np.abs(r_p))) <= 1e-12 * b_scale
        ):
            break
        tau = (0.15 if mu > 1e-4 else 0.01) * mu
        d_aug = d + m_lo / s_lo + m_hi / s_hi
        rhs_x = -r_d + (tau - s_lo * m_lo) / s_lo - (tau - s_hi * m_hi) / s_hi
        cg_tol = 1e-12 if mu < 1e-4 else 1e-10
        sol_blk = _scaled_batched_cg(d_aug, F, np.column_stack([AT, rhs_x]), tol=cg_tol)
        Hinv_AT = sol_blk[:, :m]
        Hinv_rhs = sol_blk[:, m]
        dnu_step = np.linalg.solve(A @ Hinv_AT, A @ Hinv_rhs + r_p)
        dx = Hinv_rhs - Hinv_AT @ dnu_step
        dm_lo = (tau - s_lo * m_lo - m_lo * dx) / s_lo
        dm_hi = (tau - s_hi * m_hi + m_hi * dx) / s_hi

        alpha = 1.0
        for step_v, slack in ((-dx, s_lo), (dx, s_hi), (-dm_lo, m_lo), (-dm_hi, m_hi)):
            mask = step_v > 0.0
            if np.any(mask):
                alpha = min(alpha, 0.995 * float(np.min(slack[mask] / step_v[mask])))
        x = np.clip(x + alpha * dx, 1e-18 * u, (1.0 - 1e-18) * u)
        nu = nu + alpha * dnu_step
        m_lo = np.maximum(1e-18, m_lo + alpha * dm_lo)
        m_hi = np.maximum(1e-18, m_hi + alpha * dm_hi)

    free = (m_lo <= 1e-5) & (m_hi <= 1e-5)
    f_idx = np.flatnonzero(free)
    Af = A[:, f_idx]
    sol_f = _scaled_batched_cg(d[f_idx], F[f_idx], np.column_stack([Af.T, dC[f_idx]]), tol=1e-13)
    Hinv_AfT = sol_f[:, :m]
    Hinv_dC = sol_f[:, m:]
    dnu_sens = np.linalg.solve(Af @ Hinv_AfT, Af @ Hinv_dC)
    J = np.zeros_like(dC)
    J[f_idx] = Hinv_dC - Hinv_AfT @ dnu_sens

    return {"x": x, "nu": nu, "mu_lo": m_lo, "mu_hi": m_hi, "J": J, "dnu": dnu_sens}
