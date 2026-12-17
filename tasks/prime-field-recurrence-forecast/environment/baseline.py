"""Clean 1.00x baseline for Prime-Field Minimal Recurrence Synthesis & Multi-Horizon Forecast.

Uses 15-bit limb-split vectorized `np.dot` Berlekamp-Massey to recover the minimal monic polynomial,
followed by one shared binary-powering squaring chain x^(2^k) mod M(x) across all K queries via
exact limb-split dense Toeplitz + Krylov BLAS matrix multiplications (`O(K d^2 log T)`).
"""

import numpy as np
import scipy.linalg as sla


def _minimal_poly_bm(seq, mod):
    n2 = seq.shape[0]
    sh = 15
    mask = (1 << sh) - 1
    hi = seq >> sh
    lo = seq & mask
    C = np.array([1], dtype=np.int64)
    B = np.array([1], dtype=np.int64)
    L = 0
    m = 1
    b = 1
    for n in range(n2):
        c = C[: L + 1]
        d1 = int(np.dot(c, hi[n - L : n + 1][::-1]))
        d2 = int(np.dot(c, lo[n - L : n + 1][::-1]))
        disc = ((d1 % mod) * (1 << sh) + d2) % mod
        if disc == 0:
            m += 1
        else:
            coef = (disc * pow(int(b), mod - 2, mod)) % mod
            T_old = C.copy()
            k = len(B)
            need = k + m
            if len(C) < need:
                C = np.pad(C, (0, need - len(C)))
            C[m : m + k] = (C[m : m + k] - coef * B) % mod
            if 2 * L <= n:
                L = n + 1 - L
                B = T_old
                b = disc
                m = 1
            else:
                m += 1
    return C[: L + 1]


def _build_krylov_reducer(poly, d, mod):
    K = np.zeros((d, max(d - 1, 0)), dtype=np.int64)
    if d < 2:
        return K
    v = (-poly[:d]) % mod
    w = v.copy()
    K[:, 0] = w
    for j in range(1, d - 1):
        nw = np.empty(d, dtype=np.int64)
        nw[0] = 0
        nw[1:] = w[: d - 1]
        nw = (nw + w[d - 1] * v) % mod
        w = nw
        K[:, j] = w
    return K


def _split_limbs(x, sh, mask, ns):
    out = []
    y = x
    for _ in range(ns):
        out.append((y & mask).astype(np.float64))
        y = y >> sh
    return out


def _mul_rows_mod(a, cur_vec, kstack, pw, sh, mask, mod, ns):
    dim = a.shape[1]
    m_rows = a.shape[0]
    col = np.zeros(2 * dim - 1, dtype=np.float64)
    col[:dim] = cur_vec.astype(np.float64)
    row = np.zeros(dim, dtype=np.float64)
    row[0] = float(cur_vec[0])
    tk = sla.toeplitz(col, row)

    at = np.ascontiguousarray(a.T)
    big = np.hstack(_split_limbs(at, sh, mask, ns))
    cc = (tk @ big).astype(np.int64) % mod
    c = (cc[:, :m_rows] * pw[0]) % mod
    for i in range(1, ns):
        c = (c + (cc[:, i * m_rows : (i + 1) * m_rows] * pw[i]) % mod) % mod

    acc = c[:dim].copy()
    if dim > 1:
        hbig = np.hstack(_split_limbs(np.ascontiguousarray(c[dim:]), sh, mask, ns))
        rr = (kstack @ hbig).astype(np.int64) % mod
        for i in range(ns):
            for j in range(ns):
                blk = rr[i * dim : (i + 1) * dim, j * m_rows : (j + 1) * m_rows]
                acc = (acc + (blk * pw[i + j]) % mod) % mod
    return acc.T


def solve(inp):
    seq = np.asarray(inp["seq"], dtype=np.int64)
    queries = np.asarray(inp["queries"], dtype=np.int64)
    mod = int(inp["mod"])
    desc = _minimal_poly_bm(seq, mod)
    dim = desc.shape[0] - 1
    poly = desc[::-1].copy() % mod
    nq = queries.shape[0]
    if dim == 0:
        return {"poly": poly, "values": np.zeros(nq, dtype=np.int64)}

    init = seq[:dim]
    kmat = _build_krylov_reducer(poly, dim, mod)
    sh = max(1, 53 - dim.bit_length() - mod.bit_length())
    mask = (1 << sh) - 1
    ns = max(1, -(-mod.bit_length() // sh))
    kstack = np.vstack(_split_limbs(kmat, sh, mask, ns)) if dim > 1 else kmat.astype(np.float64)
    pw = [(1 << (e * sh)) % mod for e in range(2 * ns)]

    qs = [int(t) for t in queries]
    nbits = max([t.bit_length() for t in qs] + [1])
    levels = [[] for _ in range(nbits)]
    for i, t in enumerate(qs):
        if t >= dim:
            tt = t
            k = 0
            while tt:
                if tt & 1:
                    levels[k].append(i)
                tt >>= 1
                k += 1

    runs = np.zeros((nq, dim), dtype=np.int64)
    have = np.zeros(nq, dtype=bool)
    cur = np.zeros(dim, dtype=np.int64)
    if dim > 1:
        cur[1] = 1
    else:
        cur[0] = (-int(poly[0])) % mod

    for k in range(nbits):
        todo = []
        for i in levels[k]:
            if have[i]:
                todo.append(i)
            else:
                runs[i] = cur
                have[i] = True
        batch = cur.reshape(1, dim) if not todo else np.vstack((cur, runs[todo]))
        out = _mul_rows_mod(batch, cur, kstack, pw, sh, mask, mod, ns)
        cur = out[0]
        if todo:
            runs[todo] = out[1:]

    vals = np.empty(nq, dtype=np.int64)
    for i, t in enumerate(qs):
        if t < dim:
            vals[i] = seq[t] % mod
        else:
            r = runs[i]
            d1 = int(np.dot(r >> 15, init)) % mod
            d0 = int(np.dot(r & 32767, init)) % mod
            vals[i] = (d1 * 32768 + d0) % mod
    return {"poly": poly, "values": vals}
