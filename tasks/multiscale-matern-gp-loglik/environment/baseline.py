import math
import numpy as np


def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _split_dd(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split_dd(a)
    bh, bl = _split_dd(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_add(ah, al, bh, bl):
    sh, sl = _two_sum(ah, bh)
    return _two_sum(sh, sl + al + bl)


def _dd_sub(ah, al, bh, bl):
    return _dd_add(ah, al, -bh, -bl)


def _dd_mul(ah, al, bh, bl):
    ph, pl = _two_prod(ah, bh)
    return _two_sum(ph, pl + ah * bl + al * bh)


def _dd_div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = _two_prod(q1, bh)
    rh, rl = _dd_sub(ah, al, ph, pl)
    rh, rl = _dd_sub(rh, rl, 0.0, q1 * bl)
    return _two_sum(q1, (rh + rl) / bh)


def _dd_sqrt(ah, al):
    x = np.sqrt(ah)
    ph, pl = _two_prod(x, x)
    rh, rl = _dd_sub(ah, al, ph, pl)
    return _two_sum(x, (rh + rl) / (2.0 * x))


def _dd_exp_neg(xh, xl):
    ln2_hi = 0.6931471805599453
    ln2_lo = 2.3190468138462996e-17
    k = np.rint(xh / ln2_hi)
    ph, pl = _two_prod(k, ln2_hi)
    rh, rl = _dd_sub(xh, xl, ph, pl)
    rh, rl = _dd_sub(rh, rl, 0.0, k * ln2_lo)
    sh = np.ones_like(rh)
    sl = np.zeros_like(rh)
    for deg in range(18, 0, -1):
        sh, sl = _dd_mul(sh, sl, -rh / deg, -rl / deg)
        sh, sl = _dd_add(sh, sl, 1.0, 0.0)
    sc = np.exp2(-k)
    return sh * sc, sl * sc


def solve(inp):
    t = inp["t"]
    y = inp["y"]
    ells = inp["ells"]
    sigs2 = inp["sigs2"]
    nug = inp["nugget"]
    n = len(t)

    dt_h = np.abs(t[:, None] - t[None, :])
    dt_l = np.zeros_like(dt_h)
    Kh = np.diag(nug.copy())
    Kl = np.zeros((n, n), dtype=np.float64)
    for s2, ell in zip(sigs2, ells):
        rh, rl = _dd_div(dt_h, dt_l, float(ell), 0.0)
        eh, el = _dd_exp_neg(rh, rl)
        oh, ol = _dd_add(1.0, 0.0, rh, rl)
        ph, pl = _dd_mul(oh, ol, eh, el)
        th, tl = _dd_mul(ph, pl, float(s2), 0.0)
        Kh, Kl = _dd_add(Kh, Kl, th, tl)

    Lh = Kh.copy()
    Ll = Kl.copy()
    vh = y.copy()
    vl = np.zeros(n, dtype=np.float64)
    logdet = 0.0
    for j in range(n):
        ljj_h, ljj_l = _dd_sqrt(float(Lh[j, j]), float(Ll[j, j]))
        Lh[j, j], Ll[j, j] = ljj_h, ljj_l
        logdet += 2.0 * (math.log(ljj_h) + ljj_l / ljj_h)
        vh[j], vl[j] = _dd_div(float(vh[j]), float(vl[j]), ljj_h, ljj_l)
        if j + 1 < n:
            col_h, col_l = _dd_div(Lh[j + 1:, j], Ll[j + 1:, j], ljj_h, ljj_l)
            Lh[j + 1:, j], Ll[j + 1:, j] = col_h, col_l
            op_h, op_l = _dd_mul(col_h[:, None], col_l[:, None], col_h[None, :], col_l[None, :])
            Lh[j + 1:, j + 1:], Ll[j + 1:, j + 1:] = _dd_sub(
                Lh[j + 1:, j + 1:], Ll[j + 1:, j + 1:], op_h, op_l
            )
            vp_h, vp_l = _dd_mul(col_h, col_l, float(vh[j]), float(vl[j]))
            vh[j + 1:], vl[j + 1:] = _dd_sub(vh[j + 1:], vl[j + 1:], vp_h, vp_l)

    sq_h, sq_l = _dd_mul(vh, vl, vh, vl)
    qh, ql = 0.0, 0.0
    for j in range(n):
        qh, ql = _dd_add(qh, ql, float(sq_h[j]), float(sq_l[j]))
    return (float(logdet), float(qh + ql))
