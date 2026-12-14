import numpy as np
from scipy.linalg import cho_factor, cho_solve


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
    H = np.diag(d) + F @ F.T

    # Strictly-interior box initialization (equality residual r_p = A x - b is driven to 0 by Newton steps)
    x = 0.5 * u.copy()
    nu = np.zeros(m, dtype=np.float64)
    m_lo = np.ones(n, dtype=np.float64)
    m_hi = np.ones(n, dtype=np.float64)

    c_scale = 1.0 + float(np.max(np.abs(c)))
    b_scale = 1.0 + float(np.max(np.abs(b)))

    for _ in range(32):
        s_lo = x
        s_hi = u - x
        r_d = H @ x - c + A.T @ nu - m_lo + m_hi
        r_p = A @ x - b
        mu = (float(np.dot(s_lo, m_lo)) + float(np.dot(s_hi, m_hi))) / (2.0 * n)
        if (
            mu <= 1e-13
            and float(np.max(np.abs(r_d))) <= 1e-11 * c_scale
            and float(np.max(np.abs(r_p))) <= 1e-12 * b_scale
        ):
            break
        tau = (0.12 if mu > 1e-4 else 0.01) * mu
        H_aug = H.copy()
        H_aug.flat[:: n + 1] += m_lo / s_lo + m_hi / s_hi
        cf = cho_factor(H_aug, lower=True)
        rhs_x = -r_d + (tau - s_lo * m_lo) / s_lo - (tau - s_hi * m_hi) / s_hi
        Hinv_AT = cho_solve(cf, A.T)
        Hinv_rhs = cho_solve(cf, rhs_x)
        dnu_step = np.linalg.solve(A @ Hinv_AT, A @ Hinv_rhs + r_p)
        dx = Hinv_rhs - Hinv_AT @ dnu_step
        dm_lo = (tau - s_lo * m_lo - m_lo * dx) / s_lo
        dm_hi = (tau - s_hi * m_hi + m_hi * dx) / s_hi

        alpha = 1.0
        for step, slack in ((-dx, s_lo), (dx, s_hi), (-dm_lo, m_lo), (-dm_hi, m_hi)):
            mask = step > 0.0
            if np.any(mask):
                alpha = min(alpha, 0.995 * float(np.min(slack[mask] / step[mask])))
        x = x + alpha * dx
        nu = nu + alpha * dnu_step
        m_lo = m_lo + alpha * dm_lo
        m_hi = m_hi + alpha * dm_hi

    free = (m_lo <= 1e-5) & (m_hi <= 1e-5)
    f_idx = np.flatnonzero(free)
    Hf = H[np.ix_(f_idx, f_idx)]
    Af = A[:, f_idx]
    cf_f = cho_factor(Hf, lower=True)
    Hinv_AfT = cho_solve(cf_f, Af.T)
    Hinv_dC = cho_solve(cf_f, dC[f_idx])
    dnu_sens = np.linalg.solve(Af @ Hinv_AfT, Af @ Hinv_dC)
    J = np.zeros_like(dC)
    J[f_idx] = Hinv_dC - Hinv_AfT @ dnu_sens

    return {"x": x, "nu": nu, "mu_lo": m_lo, "mu_hi": m_hi, "J": J, "dnu": dnu_sens}
