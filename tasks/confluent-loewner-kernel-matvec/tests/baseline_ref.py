import numpy as np


def solve(inp):
    x = np.asarray(inp["x"], dtype=np.float64)
    y = np.asarray(inp["y"], dtype=np.float64)
    u = np.asarray(inp["u"], dtype=np.float64)
    v = np.asarray(inp["v"], dtype=np.float64)
    amps = inp["amps"]
    alpha = inp["alpha"]
    beta = inp["beta"]
    phase = inp["phase"]

    mid = 0.5 * (x[:, None] + y[None, :])
    half = 0.5 * (x[:, None] - y[None, :])
    L = np.zeros((len(x), len(y)), dtype=np.float64)

    for c, a, b, ph in zip(amps, alpha, beta, phase):
        rate = complex(float(a), float(b))
        w = rate * half
        small = np.abs(w) < 1e-2
        w2 = w * w
        taylor = 1.0 + w2 * (1.0 / 6.0 + w2 * (1.0 / 120.0 + w2 / 5040.0))
        safe_w = np.where(small, 1.0 + 0.0j, w)
        sinhc = np.where(small, taylor, np.sinh(safe_w) / safe_w)
        L += float(c) * np.real(np.exp(1j * float(ph) + rate * mid) * rate * sinhc)

    return {"Lv": L @ v, "LTu": L.T @ u}
