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
    if m_comp == 2:
        ells = np.array([0.35, 1.40], dtype=np.float64)
        sigs2 = np.array([0.85, 0.55], dtype=np.float64)
    else:
        ells = np.array([0.25, 0.90, 2.20], dtype=np.float64)
        sigs2 = np.array([0.65, 0.50, 0.35], dtype=np.float64)
    nug_exp = rng.choice([-28, -27, -26], size=n)
    nugget = np.exp2(nug_exp.astype(np.float64))
    y = np.sin(2.3 * t) + 0.4 * np.cos(7.1 * t) + rng.standard_normal(n) * 1e-4
    return {"t": t, "y": y, "ells": ells, "sigs2": sigs2, "nugget": nugget}


def generate(seed):
    n = 130 if int(seed) % 2 == 0 else 150
    return _make_gp(seed, n=n, m_comp=2)




def _oracle_decimal(inp, digits=60):
    ctx = Context(prec=digits, rounding=ROUND_HALF_EVEN)
    y, ells, sigs2, nug = inp["y"], inp["ells"], inp["sigs2"], inp["nugget"]
    dts = np.diff(inp["t"])
    n = len(y)
    mc = len(ells)
    dim = 2 * mc
    zero, one = Decimal(0), Decimal(1)
    lams = [ctx.divide(one, Decimal(float(e))) for e in ells]
    s2s = [Decimal(float(s)) for s in sigs2]
    m = [zero] * dim
    P = [[zero] * dim for _ in range(dim)]
    for c in range(mc):
        P[2 * c][2 * c] = s2s[c]
        P[2 * c + 1][2 * c + 1] = ctx.multiply(s2s[c], ctx.multiply(lams[c], lams[c]))
    logdet = zero
    quad = zero
    for i in range(n):
        if i > 0:
            dt = Decimal(float(dts[i - 1]))
            A = [[zero] * dim for _ in range(dim)]
            Q = [[zero] * dim for _ in range(dim)]
            for c in range(mc):
                lam, s2 = lams[c], s2s[c]
                x = ctx.multiply(lam, dt)
                em = ctx.exp(ctx.minus(x))
                em2 = ctx.multiply(em, em)
                A[2 * c][2 * c] = ctx.multiply(em, ctx.add(one, x))
                A[2 * c][2 * c + 1] = ctx.multiply(em, dt)
                A[2 * c + 1][2 * c] = ctx.minus(ctx.multiply(em, ctx.multiply(ctx.multiply(lam, lam), dt)))
                A[2 * c + 1][2 * c + 1] = ctx.multiply(em, ctx.subtract(one, x))
                tx = ctx.multiply(Decimal(2), x)
                tx2 = ctx.multiply(Decimal(2), ctx.multiply(x, x))
                Q[2 * c][2 * c] = ctx.multiply(s2, ctx.subtract(one, ctx.multiply(em2, ctx.add(one, ctx.add(tx, tx2)))))
                Q[2 * c + 1][2 * c + 1] = ctx.multiply(
                    ctx.multiply(s2, ctx.multiply(lam, lam)),
                    ctx.subtract(one, ctx.multiply(em2, ctx.add(ctx.subtract(one, tx), tx2))),
                )
                q01 = ctx.multiply(ctx.multiply(s2, lam), ctx.multiply(tx2, em2))
                Q[2 * c][2 * c + 1] = q01
                Q[2 * c + 1][2 * c] = q01
            m = [sum((ctx.multiply(A[r][k], m[k]) for k in range(dim)), zero) for r in range(dim)]
            AP = [[sum((ctx.multiply(A[r][k], P[k][col]) for k in range(dim)), zero) for col in range(dim)] for r in range(dim)]
            P = [
                [ctx.add(Q[r][col], sum((ctx.multiply(AP[r][k], A[col][k]) for k in range(dim)), zero)) for col in range(dim)]
                for r in range(dim)
            ]
        PH = [sum((P[r][2 * c] for c in range(mc)), zero) for r in range(dim)]
        S = ctx.add(sum((PH[2 * c] for c in range(mc)), zero), Decimal(float(nug[i])))
        hm = sum((m[2 * c] for c in range(mc)), zero)
        v = ctx.subtract(Decimal(float(y[i])), hm)
        logdet = ctx.add(logdet, ctx.ln(S))
        quad = ctx.add(quad, ctx.divide(ctx.multiply(v, v), S))
        Kg = [ctx.divide(ph, S) for ph in PH]
        m = [ctx.add(m[r], ctx.multiply(Kg[r], v)) for r in range(dim)]
        P = [[ctx.subtract(P[r][col], ctx.multiply(Kg[r], PH[col])) for col in range(dim)] for r in range(dim)]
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
    ctx = Context(prec=60)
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
