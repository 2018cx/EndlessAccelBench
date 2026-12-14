import numpy as np


def _dot_mod(a, b, mod):
    n = len(a)
    acc = 0
    for s in range(0, n, 8):
        acc = (acc + int(np.sum(a[s:s + 8] * b[s:s + 8]))) % mod
    return acc


def _poly_mul_mod(p, q, mod):
    m, n = len(p), len(q)
    res = np.zeros(m + n - 1, dtype=np.int64)
    for i in range(m):
        res[i:i + n] = (res[i:i + n] + int(p[i]) * q) % mod
    return res


def _poly_rem_monic(a, c_monic, mod):
    d = len(c_monic) - 1
    r = a.copy()
    low = c_monic[:d]
    for i in range(len(r) - 1, d - 1, -1):
        coef = int(r[i])
        if coef:
            r[i - d:i] = (r[i - d:i] - coef * low) % mod
    return r[:d]


def _eval_horizon(t_int, m_asc, init, mod):
    deg = len(m_asc) - 1
    if t_int < deg:
        return int(init[t_int]) % mod
    res = np.zeros(deg, dtype=np.int64)
    res[0] = 1
    for bit in bin(t_int)[2:]:
        sq = _poly_mul_mod(res, res, mod)
        res = _poly_rem_monic(sq, m_asc, mod)
        if bit == "1":
            sh = np.zeros(deg + 1, dtype=np.int64)
            sh[1:] = res
            res = _poly_rem_monic(sh, m_asc, mod)
    return _dot_mod(res, init, mod)


def solve(inp):
    seq = np.asarray(inp["seq"], dtype=np.int64)
    queries = np.asarray(inp["queries"], dtype=np.int64)
    mod = int(inp["mod"])
    n2 = len(seq)

    C = np.array([1], dtype=np.int64)
    B = np.array([1], dtype=np.int64)
    L, m, b = 0, 1, 1
    for n in range(n2):
        sub_s = seq[n - L:n + 1][::-1] if L > 0 else seq[n:n + 1]
        disc = _dot_mod(C[:L + 1], sub_s, mod)
        if disc == 0:
            m += 1
        else:
            T_old = C.copy()
            coef = (disc * pow(int(b), mod - 2, mod)) % mod
            need = len(B) + m
            if len(C) < need:
                C = np.pad(C, (0, need - len(C)))
            C[m:m + len(B)] = (C[m:m + len(B)] - coef * B) % mod
            if 2 * L <= n:
                L = n + 1 - L
                B = T_old
                b = disc
                m = 1
            else:
                m += 1

    m_asc = C[:L + 1][::-1].copy() % mod
    init = seq[:L]
    vals = np.array([_eval_horizon(int(t), m_asc, init, mod) for t in queries], dtype=np.int64)
    return {"poly": m_asc, "values": vals}
