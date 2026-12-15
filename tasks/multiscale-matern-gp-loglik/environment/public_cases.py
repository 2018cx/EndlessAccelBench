"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

from decimal import Context, Decimal, ROUND_HALF_EVEN
import math
import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 4
ROUNDS = 5
TIME_LIMIT_S = 35.0


def _make_gp(seed, n, m_comp):
    rng = np.random.default_rng(seed)
    steps = np.empty(n - 1, dtype=np.int64)
    for i in range(n - 1):
        if i % 3 == 0:
            steps[i] = int(rng.integers(1, 9))
        elif i % 3 == 1:
            steps[i] = int(rng.integers(16, 128))
        else:
            steps[i] = int(rng.integers(8192, 65536))
    t = np.concatenate([[0.0], np.cumsum(steps, dtype=np.float64)]) * (2.0 ** -18)
    if m_comp == 3:
        ells = np.array([0.25, 0.90, 2.20], dtype=np.float64)
        sigs2 = np.array([0.65, 0.50, 0.35], dtype=np.float64)
    else:
        ells = np.array([0.20, 0.65, 1.50, 3.20], dtype=np.float64)
        sigs2 = np.array([0.60, 0.48, 0.36, 0.26], dtype=np.float64)
    nug_exp = rng.choice([-28, -27, -26], size=n)
    nugget = np.exp2(nug_exp.astype(np.float64))
    y = np.sin(2.3 * t) + 0.4 * np.cos(7.1 * t) + rng.standard_normal(n) * 1e-4
    return {"t": t, "y": y, "ells": ells, "sigs2": sigs2, "nugget": nugget}


def generate(seed):
    n = 380 if int(seed) % 2 == 0 else 440
    return _make_gp(seed, n=n, m_comp=3)




def _oracle_decimal(inp, digits=56):
    ctx = Context(prec=digits, rounding=ROUND_HALF_EVEN)
    y, ells, sigs2, nug = inp["y"], inp["ells"], inp["sigs2"], inp["nugget"]
    dts = np.diff(inp["t"])
    n = len(y)
    mc = len(ells)
    dim = 2 * mc
    zero, one, two = Decimal(0), Decimal(1), Decimal(2)
    lams = [ctx.divide(one, Decimal(float(e))) for e in ells]
    lam2s = [ctx.multiply(l, l) for l in lams]
    s2s = [Decimal(float(s)) for s in sigs2]
    s2l2s = [ctx.multiply(s2, l2) for s2, l2 in zip(s2s, lam2s)]
    s2ls = [ctx.multiply(s2, l) for s2, l in zip(s2s, lams)]

    m = [zero] * dim
    P = [[zero] * dim for _ in range(dim)]
    for c in range(mc):
        P[2 * c][2 * c] = s2s[c]
        P[2 * c + 1][2 * c + 1] = s2l2s[c]

    logdet = zero
    quad = zero
    mul = ctx.multiply
    add = ctx.add
    sub = ctx.subtract
    for i in range(n):
        if i > 0:
            dt = Decimal(float(dts[i - 1]))
            a00, a01, a10, a11, q00, q01, q11 = [], [], [], [], [], [], []
            for c in range(mc):
                lam = lams[c]
                x = mul(lam, dt)
                em = ctx.exp(ctx.minus(x))
                em2 = mul(em, em)
                a00.append(mul(em, add(one, x)))
                a01.append(mul(em, dt))
                a10.append(ctx.minus(mul(em, mul(lam2s[c], dt))))
                a11.append(mul(em, sub(one, x)))
                tx = mul(two, x)
                tx2 = mul(two, mul(x, x))
                q00.append(mul(s2s[c], sub(one, mul(em2, add(one, add(tx, tx2))))))
                q11.append(mul(s2l2s[c], sub(one, mul(em2, add(sub(one, tx), tx2)))))
                q01.append(mul(s2ls[c], mul(tx2, em2)))

            for c in range(mc):
                e, o = 2 * c, 2 * c + 1
                me, mo = m[e], m[o]
                m[e] = add(mul(a00[c], me), mul(a01[c], mo))
                m[o] = add(mul(a10[c], me), mul(a11[c], mo))
                pe, po = P[e], P[o]
                c00, c01, c10, c11 = a00[c], a01[c], a10[c], a11[c]
                P[e] = [add(mul(c00, pe[j]), mul(c01, po[j])) for j in range(dim)]
                P[o] = [add(mul(c10, pe[j]), mul(c11, po[j])) for j in range(dim)]
            for r in range(dim):
                pr = P[r]
                for c in range(mc):
                    e, o = 2 * c, 2 * c + 1
                    ve, vo = pr[e], pr[o]
                    pr[e] = add(mul(ve, a00[c]), mul(vo, a01[c]))
                    pr[o] = add(mul(ve, a10[c]), mul(vo, a11[c]))
            for c in range(mc):
                e, o = 2 * c, 2 * c + 1
                P[e][e] = add(P[e][e], q00[c])
                P[o][o] = add(P[o][o], q11[c])
                P[e][o] = add(P[e][o], q01[c])
                P[o][e] = add(P[o][e], q01[c])

        PH = [zero] * dim
        hm = zero
        for c in range(mc):
            ec = 2 * c
            hm = add(hm, m[ec])
            for r in range(dim):
                PH[r] = add(PH[r], P[r][ec])
        S = Decimal(float(nug[i]))
        for c in range(mc):
            S = add(S, PH[2 * c])
        v = sub(Decimal(float(y[i])), hm)
        logdet = add(logdet, ctx.ln(S))
        quad = add(quad, ctx.divide(mul(v, v), S))
        Kg = [ctx.divide(ph, S) for ph in PH]
        for r in range(dim):
            m[r] = add(m[r], mul(Kg[r], v))
            kr = Kg[r]
            pr = P[r]
            for col in range(dim):
                pr[col] = sub(pr[col], mul(kr, PH[col]))
    return logdet, quad


_ORACLE_CACHE = {}


def verify(inp, out, ref_out):
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False
    try:
        ld = float(out[0])
        qf = float(out[1])
    except (TypeError, ValueError, OverflowError):
        return False
    if not (math.isfinite(ld) and math.isfinite(qf)) or qf <= 0.0:
        return False

    key = (
        inp["t"].tobytes(),
        inp["y"].tobytes(),
        inp["ells"].tobytes(),
        inp["sigs2"].tobytes(),
        inp["nugget"].tobytes(),
    )
    if key not in _ORACLE_CACHE:
        _ORACLE_CACHE[key] = _oracle_decimal(inp)
    ref_ld, ref_qf = _ORACLE_CACHE[key]
    ctx = Context(prec=56)
    err_ld = ctx.divide(abs(ctx.subtract(Decimal(ld), ref_ld)), ctx.add(abs(ref_ld), Decimal(1)))
    err_qf = ctx.divide(abs(ctx.subtract(Decimal(qf), ref_qf)), ctx.add(abs(ref_qf), Decimal(1)))
    tol = Decimal("2e-11")
    return err_ld <= tol and err_qf <= tol


def _load_fn(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solve


def run_public_check(candidate_path: str = '/app/solution.py', baseline_path: str = '/app/baseline.py') -> None:
    cases = int(globals().get('CASES', 6))
    groups = tuple(globals().get('TIMING_GROUPS') or ())
    seeds = [101 + i * 17 for i in range(cases)]
    if groups:
        w = len(groups)
        inputs = [generate_group(s, groups[i % w], i // w) for i, s in enumerate(seeds)]
    else:
        inputs = [generate(s) for s in seeds]
    base_fn = _load_fn(Path(baseline_path))
    cand_fn = _load_fn(Path(candidate_path))
    t0 = time.perf_counter()
    refs = [base_fn(copy.deepcopy(x)) for x in inputs]
    base_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    outs = [cand_fn(copy.deepcopy(x)) for x in inputs]
    cand_ms = (time.perf_counter() - t1) * 1000.0
    for idx, (x, out, ref) in enumerate(zip(inputs, outs, refs)):
        if not verify(copy.deepcopy(x), copy.deepcopy(out), copy.deepcopy(ref)):
            raise SystemExit(f'[FAIL] Public case {idx} failed mathematical certificate.')
    ratio = base_ms / max(cand_ms, 1e-6)
    print(f'[PASS] {len(inputs)} public cases verified | baseline={base_ms:.2f} ms, candidate={cand_ms:.2f} ms ({ratio:.2f}x)')


if __name__ == '__main__':
    _here = Path(__file__).resolve().parent
    _def_cand = str(_here / 'solution.py') if (_here / 'solution.py').is_file() else '/app/solution.py'
    _def_base = str(_here / 'baseline.py') if (_here / 'baseline.py').is_file() else '/app/baseline.py'
    cand = sys.argv[1] if len(sys.argv) > 1 else _def_cand
    base = sys.argv[2] if len(sys.argv) > 2 else _def_base
    run_public_check(cand, base)
