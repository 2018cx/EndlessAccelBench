"""Clean 1.00x baseline for Exact Minimum Cycle Mean & Dual Potentials.

Deduplicates parallel edges, seeds an upper bound (P, Q) via minimum-outgoing-edge policy cycle
extraction (pointer doubling), and runs CSR-grouped `np.minimum.reduceat` Bellman-Ford with
predecessor negative-cycle updates (falling back to Karp's O(n m) DP if needed).
"""

import math
import numpy as np


def _dedupe_edges(n, src, dst, w):
    key = src * n + dst
    order = np.lexsort((w, key))
    ks = key[order]
    first = np.ones(ks.size, dtype=bool)
    first[1:] = ks[1:] != ks[:-1]
    keep = order[first]
    return src[keep], dst[keep], w[keep]


def _seed_min_policy_cycle(n, s, d, wt, log_n):
    s_ord = np.argsort(s, kind="stable")
    ss, sd, sw = s[s_ord], d[s_ord], wt[s_ord]
    su, s_starts = np.unique(ss, return_index=True)
    gid = np.searchsorted(su, ss)
    gmin = np.minimum.reduceat(sw, s_starts)
    is_best = sw == gmin[gid]
    bpos = np.flatnonzero(is_best)
    bg = gid[is_best]
    first = np.ones(bg.size, dtype=bool)
    first[1:] = bg[1:] != bg[:-1]
    pol = np.empty(n, dtype=np.int64)
    pol[su[bg[first]]] = bpos[first]
    succ = sd[pol].copy()
    wpol = sw[pol].copy()

    p = succ.copy()
    for _ in range(log_n + 1):
        p = p[p]
    cyc_nodes = np.flatnonzero(np.bincount(p, minlength=n))
    ids = np.arange(n, dtype=np.int64)
    q = succ.copy()
    for _ in range(log_n + 1):
        ids = np.minimum(ids, ids[q])
        q = q[q]
    cc = ids[cyc_nodes]
    comp = np.flatnonzero(np.bincount(cc, minlength=n))
    cnt = np.bincount(cc, minlength=n).astype(np.int64)
    ssw = np.bincount(cc, weights=wpol[cyc_nodes].astype(np.float64), minlength=n)
    cid = int(comp[int(np.argmin(ssw[comp] / cnt[comp]))])
    cn = cyc_nodes[cc == cid]
    k = int(cnt[cid])
    tot = int(wpol[cn].sum())
    u0 = int(cn[0])
    ordered = [u0]
    u = int(succ[u0])
    while u != u0 and len(ordered) <= n:
        ordered.append(u)
        u = int(succ[u])
    g = math.gcd(abs(tot), k)
    return tot // g, k // g, (ordered if (u == u0 and len(ordered) == k) else None)


def _extract_pred_neg_cycle(n, pred, predw, P, Q, log_n):
    p = pred.copy()
    for _ in range(log_n + 1):
        p = p[p]
    cyc_nodes = np.flatnonzero(np.bincount(p, minlength=n))
    if cyc_nodes.size == 0:
        return None, 0, 0
    ids = np.arange(n, dtype=np.int64)
    q = pred.copy()
    for _ in range(log_n + 1):
        ids = np.minimum(ids, ids[q])
        q = q[q]
    cc = ids[cyc_nodes]
    comp = np.flatnonzero(np.bincount(cc, minlength=n))
    cnt = np.bincount(cc, minlength=n).astype(np.int64)
    ssw = np.bincount(cc, weights=predw[cyc_nodes].astype(np.float64), minlength=n)
    slack = Q * ssw[comp] - P * cnt[comp]
    neg = np.flatnonzero(slack < -0.5)
    if neg.size == 0:
        return None, 0, 0
    cid = int(comp[int(neg[int(np.argmin(slack[neg]))])])
    c2 = cyc_nodes[cc == cid]
    k = int(cnt[cid])
    tot = int(predw[c2].sum())
    if Q * tot >= P * k:
        return None, 0, 0
    v0 = int(c2[0])
    seq = [v0]
    v = int(pred[v0])
    while v != v0 and len(seq) <= n:
        seq.append(v)
        v = int(pred[v])
    if v == v0 and len(seq) == k:
        return seq[::-1], tot, k
    return None, 0, 0


def _karp_fallback(n, s_csr, d_csr, w_csr, d_uniq, d_starts, full_dst):
    inf = np.int64(10**16)
    D = np.full((n + 1, n), inf, dtype=np.int64)
    D[0, :] = 0
    for k in range(1, n + 1):
        prev_s = D[k - 1][s_csr]
        cand = np.where(prev_s < inf // 2, prev_s + w_csr, inf)
        gmin = np.minimum.reduceat(cand, d_starts)
        if full_dst:
            D[k] = gmin
        else:
            D[k, d_uniq] = gmin
    denoms = n - np.arange(n, dtype=np.int64)
    valid_d = D[:n, :] < inf // 2
    diffs = D[n, None, :] - D[:n, :]
    ratios = np.where(valid_d, diffs / denoms[:, None], -1e30)
    k0 = np.argmax(ratios, axis=0)
    cols = np.arange(n)
    mn = diffs[k0, cols].copy()
    md = denoms[k0].copy()
    for _ in range(4):
        better = valid_d & (diffs * md[None, :] > mn[None, :] * denoms[:, None])
        if not bool(np.any(better)):
            break
        kb = np.argmax(np.where(better, diffs / denoms[:, None], -1e30), axis=0)
        has_b = np.any(better, axis=0)
        mn = np.where(has_b, diffs[kb, cols], mn)
        md = np.where(has_b, denoms[kb], md)
    v_ok = np.flatnonzero(D[n, :] < inf // 2)
    best_num, best_den = int(mn[v_ok[0]]), int(md[v_ok[0]])
    for v in v_ok[1:]:
        nv, dv = int(mn[v]), int(md[v])
        if nv * best_den < best_num * dv:
            best_num, best_den = nv, dv
    g = math.gcd(abs(best_num), best_den)
    P, Q = best_num // g, best_den // g
    ws_csr = Q * w_csr - P
    pi = np.zeros(n, dtype=np.int64)
    for _ in range(n):
        gmin = np.minimum.reduceat(pi[s_csr] + ws_csr, d_starts)
        nxt = np.minimum(pi, gmin) if full_dst else pi.copy()
        if not full_dst:
            nxt[d_uniq] = np.minimum(nxt[d_uniq], gmin)
        if np.array_equal(nxt, pi):
            break
        pi = nxt
    tight = (Q * w_csr + pi[s_csr] - pi[d_csr]) == P
    ts, td = s_csr[tight], d_csr[tight]
    active = np.ones(n, dtype=bool)
    for _ in range(n):
        ke = active[ts] & active[td]
        ho = np.zeros(n, dtype=bool)
        ho[ts[ke]] = True
        na = active & ho
        if np.array_equal(na, active):
            break
        active = na
    ke = active[ts] & active[td]
    succ = np.full(n, -1, dtype=np.int64)
    succ[ts[ke]] = td[ke]
    u = int(np.flatnonzero(active)[0])
    seen = {}
    seq = []
    while u not in seen:
        seen[u] = len(seq)
        seq.append(u)
        u = int(succ[u])
    return P, Q, seq[seen[u] :], pi


def solve(inp):
    n = int(inp["n"])
    src = np.asarray(inp["src"], dtype=np.int64)
    dst = np.asarray(inp["dst"], dtype=np.int64)
    w = np.asarray(inp["w"], dtype=np.int64)
    s_u, d_u, w_u = _dedupe_edges(n, src, dst, w)
    log_n = int(math.ceil(math.log2(max(n, 2))))

    P, Q, cyc = _seed_min_policy_cycle(n, s_u, d_u, w_u, log_n)

    d_ord = np.argsort(d_u, kind="stable")
    s_csr = np.ascontiguousarray(s_u[d_ord])
    d_csr = np.ascontiguousarray(d_u[d_ord])
    w_csr = np.ascontiguousarray(w_u[d_ord])
    d_uniq, d_starts = np.unique(d_csr, return_index=True)
    gd = np.searchsorted(d_uniq, d_csr)
    full_dst = d_uniq.size == n

    pi = np.zeros(n, dtype=np.int64)
    conv = False
    total_passes = 0
    limit = 16 * n + 2000

    while total_passes < limit:
        ws_csr = Q * w_csr - P
        pred = np.arange(n, dtype=np.int64)
        predw = np.full(n, np.int64(10**15), dtype=np.int64)
        steps_since = 0
        restarted = False
        while total_passes < limit:
            total_passes += 1
            cand = pi[s_csr] + ws_csr
            if full_dst:
                gmin = np.minimum.reduceat(cand, d_starts)
            else:
                gmin = np.full(n, np.int64(10**18), dtype=np.int64)
                np.minimum.at(gmin, d_uniq, cand)
            upd = gmin < pi[d_uniq]
            if not bool(np.any(upd)):
                conv = True
                break
            is_b = cand == gmin[gd]
            bpos = np.flatnonzero(is_b)
            bg = gd[is_b]
            f_mask = np.ones(bg.size, dtype=bool)
            f_mask[1:] = bg[1:] != bg[:-1]
            pk = bpos[f_mask]
            nd = d_uniq[bg[f_mask]]
            sel = upd[np.searchsorted(d_uniq, nd)]
            pred[nd[sel]] = s_csr[pk[sel]]
            predw[nd[sel]] = w_csr[pk[sel]]
            pi[d_uniq[upd]] = gmin[upd]
            steps_since += 1
            if steps_since % 4 == 0:
                oc, tot_w, k_len = _extract_pred_neg_cycle(n, pred, predw, P, Q, log_n)
                if oc is not None:
                    gn = math.gcd(abs(tot_w), k_len)
                    Pn, Qn = tot_w // gn, k_len // gn
                    pi = np.floor(pi * (Qn / Q)).astype(np.int64)
                    P, Q, cyc = Pn, Qn, oc
                    restarted = True
                    break
        if conv or not restarted:
            break

    if not conv or cyc is None:
        P, Q, cyc, pi = _karp_fallback(n, s_csr, d_csr, w_csr, d_uniq, d_starts, full_dst)

    return {"num": int(P), "den": int(Q), "cycle": [int(x) for x in cyc], "potentials": pi.astype(np.int64)}
