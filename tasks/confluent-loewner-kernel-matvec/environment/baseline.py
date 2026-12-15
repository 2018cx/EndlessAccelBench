import numpy as np


def solve(inp):
    x = np.asarray(inp["x"], dtype=np.float64)
    y = np.asarray(inp["y"], dtype=np.float64)
    u = np.asarray(inp["u"], dtype=np.float64)
    v = np.asarray(inp["v"], dtype=np.float64)

    mid = 0.5 * (x[:, None] + y[None, :])
    half = 0.5 * (x[:, None] - y[None, :])
    half2 = half * half
    L = np.zeros((len(x), len(y)), dtype=np.float64)

    for a_p, eta_p, wl, wa in zip(inp["pole_a"], inp["pole_eta"], inp["weight_ln"], inp["weight_at"]):
        af = float(a_p)
        ef = float(eta_p)
        wlf = float(wl)
        waf = float(wa)
        ef2 = ef * ef
        mu = mid - af
        mu2 = mu * mu

        # Cancellation-free divided difference of 0.5 * wl * ln((z - a)^2 + eta^2)
        S = mu2 + half2 + ef2
        q = (2.0 * mu * half) / S
        small_q = np.abs(q) < 1e-3
        q2 = q * q
        atanhc = 1.0 + q2 * (1.0 / 3.0 + q2 * (1.0 / 5.0 + q2 / 7.0))
        safe_q = np.where(small_q, 0.5, q)
        L += wlf * (mu / S) * np.where(small_q, atanhc, np.arctanh(safe_q) / safe_q)

        # Cancellation-free divided difference of wa * arctan((z - a) / eta)
        denom = mu2 - half2 + ef2
        num = 2.0 * ef * half
        small_h = np.abs(half) < 1e-3 * ef
        tau = num / np.where(small_h, denom, 1.0)
        tau2 = tau * tau
        atanc = 1.0 - tau2 * (1.0 / 3.0 - tau2 * (1.0 / 5.0 - tau2 / 7.0))
        safe_half = np.where(small_h, 1.0, 2.0 * half)
        L += waf * np.where(small_h, (ef / denom) * atanc, np.arctan2(num, denom) / safe_half)

    return {"Lv": L @ v, "LTu": L.T @ u}
