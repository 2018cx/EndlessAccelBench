"""Clean 1.00x baseline for Multi-Factor Constrained Convex QP & Implicit KKT Sensitivity.

Implements Mehrotra Predictor-Corrector Primal-Dual Interior-Point Method with exact K x K Woodbury
Cholesky solves (zero N x N allocation, zero iterative CG loops), followed by an exact active-set
Woodbury Cholesky solve for the implicit shock sensitivities (J, dnu).
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _woodbury_solve(diag_vec, F, B):
    """Exact solve of (diag(diag_vec) + F F^T) X = B via K x K Woodbury Cholesky."""
    inv_d = 1.0 / diag_vec
    WF = inv_d[:, None] * F
    cap = np.eye(F.shape[1], dtype=np.float64) + (F.T @ WF)
    cf = cho_factor(cap, lower=True, check_finite=False)
    WB = inv_d[:, None] * B
    return WB - WF @ cho_solve(cf, F.T @ WB, check_finite=False)


def _max_step(val, dval):
    mask = dval < 0.0
    if not bool(np.any(mask)):
        return 1.0
    return min(1.0, float(np.min(-val[mask] / dval[mask])))


def solve(inp):
    d = np.asarray(inp["d"], dtype=np.float64)
    F = np.asarray(inp["F"], dtype=np.float64)
    c = np.asarray(inp["c"], dtype=np.float64)
    A = np.asarray(inp["A"], dtype=np.float64)
    b = np.asarray(inp["b"], dtype=np.float64)
    u = np.asarray(inp["u"], dtype=np.float64)
    dC = np.asarray(inp["dC"], dtype=np.float64)

    n = d.size
    m = A.shape[0]
    AT = A.T

    x = 0.5 * u.copy()
    nu = np.zeros(m, dtype=np.float64)
    m_lo = np.ones(n, dtype=np.float64)
    m_hi = np.ones(n, dtype=np.float64)

    c_scale = 1.0 + float(np.max(np.abs(c)))
    b_scale = 1.0 + float(np.max(np.abs(b)))

    for _ in range(36):
        s_lo = x
        s_hi = u - x
        Hx = d * x + F @ (F.T @ x)
        r_d = Hx - c + (AT @ nu) - m_lo + m_hi
        r_p = (A @ x) - b
        mu = (float(np.dot(s_lo, m_lo)) + float(np.dot(s_hi, m_hi))) / (2.0 * n)
        if (
            mu <= 1e-13
            and float(np.max(np.abs(r_d))) <= 1e-11 * c_scale
            and float(np.max(np.abs(r_p))) <= 1e-12 * b_scale
        ):
            break

        inv_slo = 1.0 / s_lo
        inv_shi = 1.0 / s_hi
        d_aug = d + m_lo * inv_slo + m_hi * inv_shi

        # Affine predictor solve (reusing one batched Woodbury solve for [A^T, rhs_aff])
        rhs_aff = -r_d - m_lo + m_hi
        sol_aff = _woodbury_solve(d_aug, F, np.column_stack((AT, rhs_aff)))
        Hinv_AT = sol_aff[:, :m]
        Hinv_aff = sol_aff[:, m]
        schur_A = A @ Hinv_AT
        cf_schur = cho_factor(schur_A, lower=True, check_finite=False)

        dnu_aff = cho_solve(cf_schur, (A @ Hinv_aff) + r_p, check_finite=False)
        dx_aff = Hinv_aff - (Hinv_AT @ dnu_aff)
        dmlo_aff = (-s_lo * m_lo - m_lo * dx_aff) * inv_slo
        dmhi_aff = (-s_hi * m_hi + m_hi * dx_aff) * inv_shi

        ap_aff = min(_max_step(s_lo, dx_aff), _max_step(s_hi, -dx_aff))
        ad_aff = min(_max_step(m_lo, dmlo_aff), _max_step(m_hi, dmhi_aff))
        mu_aff = (
            float(np.dot(s_lo + ap_aff * dx_aff, m_lo + ad_aff * dmlo_aff))
            + float(np.dot(s_hi - ap_aff * dx_aff, m_hi + ad_aff * dmhi_aff))
        ) / (2.0 * n)
        sigma = min(0.5, max(1e-4, (mu_aff / max(mu, 1e-30)) ** 3))
        tau = sigma * mu

        # Mehrotra centering + second-order corrector RHS
        rhs_cor = (tau - dx_aff * dmlo_aff) * inv_slo - (tau + dx_aff * dmhi_aff) * inv_shi
        Hinv_cor = _woodbury_solve(d_aug, F, rhs_cor[:, None])[:, 0]
        dnu_cor = cho_solve(cf_schur, A @ Hinv_cor, check_finite=False)
        dx = dx_aff + Hinv_cor - (Hinv_AT @ dnu_cor)
        dnu_step = dnu_aff + dnu_cor
        dm_lo = (tau - s_lo * m_lo - dx_aff * dmlo_aff - m_lo * dx) * inv_slo
        dm_hi = (tau - s_hi * m_hi + dx_aff * dmhi_aff + m_hi * dx) * inv_shi

        ap = 0.995 * min(_max_step(s_lo, dx), _max_step(s_hi, -dx))
        ad = 0.995 * min(_max_step(m_lo, dm_lo), _max_step(m_hi, dm_hi))
        x = np.clip(x + ap * dx, 1e-18 * u, (1.0 - 1e-18) * u)
        nu = nu + ad * dnu_step
        m_lo = np.maximum(1e-18, m_lo + ad * dm_lo)
        m_hi = np.maximum(1e-18, m_hi + ad * dm_hi)

    free = (m_lo <= 1e-5) & (m_hi <= 1e-5)
    f_idx = np.flatnonzero(free)
    Af = A[:, f_idx]
    df_free = d[f_idx]
    Ff_free = F[f_idx]
    rhs_f = np.column_stack((Af.T, dC[f_idx]))
    sol_f = _woodbury_solve(df_free, Ff_free, rhs_f)
    res_f = rhs_f - (df_free[:, None] * sol_f + Ff_free @ (Ff_free.T @ sol_f))
    sol_f = sol_f + _woodbury_solve(df_free, Ff_free, res_f)
    Hinv_AfT = sol_f[:, :m]
    Hinv_dC = sol_f[:, m:]
    dnu_sens = np.linalg.solve(Af @ Hinv_AfT, Af @ Hinv_dC)
    J = np.zeros_like(dC)
    J[f_idx] = Hinv_dC - (Hinv_AfT @ dnu_sens)

    return {"x": x, "nu": nu, "mu_lo": m_lo, "mu_hi": m_hi, "J": J, "dnu": dnu_sens}
