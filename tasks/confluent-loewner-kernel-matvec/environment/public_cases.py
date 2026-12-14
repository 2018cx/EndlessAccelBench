"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import decimal
import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 4
ROUNDS = 5
TIME_LIMIT_S = 30.0


def _make_instance(seed, n, m, min_log2_gap):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.98, 0.98, size=n)
    y = rng.uniform(-0.98, 0.98, size=n)
    n_micro = n // 4
    n_exact = n // 16
    for k in range(n_micro):
        sgn = float(rng.choice([-1.0, 1.0]))
        delta = sgn * (2.0 ** float(rng.uniform(min_log2_gap, -18.0)))
        y[k] = float(np.clip(x[k] + delta, -0.99, 0.99))
    for k in range(n_micro, n_micro + n_exact):
        y[k] = x[k]
    rng.shuffle(y)
    amps = rng.uniform(-1.5, 1.5, size=m)
    alpha = rng.uniform(-3.1, 3.1, size=m)
    beta = rng.uniform(0.5, 3.7, size=m)
    phase = rng.uniform(-2.2, 2.2, size=m)
    u = rng.standard_normal(n)
    v = rng.standard_normal(n)
    return {"x": x, "y": y, "amps": amps, "alpha": alpha, "beta": beta, "phase": phase, "u": u, "v": v}


def generate(seed):
    n = 760 if int(seed) % 2 == 0 else 840
    return _make_instance(seed, n=n, m=5, min_log2_gap=-27.0)




def _dec_sin_cos(ctx, theta):
    t2 = ctx.multiply(theta, theta)
    c_term = decimal.Decimal(1)
    s_term = theta
    c_sum = c_term
    s_sum = s_term
    for r in range(1, 46):
        c_term = ctx.divide(ctx.multiply(c_term, ctx.minus(t2)), decimal.Decimal((2 * r - 1) * (2 * r)))
        s_term = ctx.divide(ctx.multiply(s_term, ctx.minus(t2)), decimal.Decimal((2 * r) * (2 * r + 1)))
        c_sum = ctx.add(c_sum, c_term)
        s_sum = ctx.add(s_sum, s_term)
    return s_sum, c_sum


def _dec_h_and_hp(ctx, z_vals, amps, alpha, beta, phase):
    d_amps = [decimal.Decimal(float(v)) for v in amps]
    d_alpha = [decimal.Decimal(float(v)) for v in alpha]
    d_beta = [decimal.Decimal(float(v)) for v in beta]
    d_phase = [decimal.Decimal(float(v)) for v in phase]
    h_list = []
    hp_list = []
    for zf in z_vals:
        zd = decimal.Decimal(float(zf))
        hv = decimal.Decimal(0)
        hpv = decimal.Decimal(0)
        for c, a, b, ph in zip(d_amps, d_alpha, d_beta, d_phase):
            ez = ctx.exp(ctx.multiply(a, zd))
            ang = ctx.add(ctx.multiply(b, zd), ph)
            sn, cs = _dec_sin_cos(ctx, ang)
            ce = ctx.multiply(c, ez)
            hv = ctx.add(hv, ctx.multiply(ce, cs))
            deriv_trig = ctx.subtract(ctx.multiply(a, cs), ctx.multiply(b, sn))
            hpv = ctx.add(hpv, ctx.multiply(ce, deriv_trig))
        h_list.append(hv)
        hp_list.append(hpv)
    return h_list, hp_list


def verify(inp, out, ref_out):
    if not isinstance(out, dict) or set(out.keys()) != {"Lv", "LTu"}:
        return False
    x, y, u, v = inp["x"], inp["y"], inp["u"], inp["v"]
    n = len(x)
    lv = out.get("Lv")
    ltu = out.get("LTu")
    if not isinstance(lv, np.ndarray) or not isinstance(ltu, np.ndarray):
        return False
    if lv.shape != (n,) or ltu.shape != (n,):
        return False
    if lv.dtype != np.float64 or ltu.dtype != np.float64:
        return False
    if not (bool(np.all(np.isfinite(lv))) and bool(np.all(np.isfinite(ltu)))):
        return False

    ref_lv = ref_out["Lv"]
    ref_ltu = ref_out["LTu"]
    scale_lv = max(1.0, float(np.max(np.abs(ref_lv))))
    scale_ltu = max(1.0, float(np.max(np.abs(ref_ltu))))
    if float(np.max(np.abs(lv - ref_lv))) > 2e-12 * scale_lv:
        return False
    if float(np.max(np.abs(ltu - ref_ltu))) > 2e-12 * scale_ltu:
        return False

    # Bilinear adjointness invariant: u^T (L v) == v^T (L^T u)
    adj_gap = abs(float(np.dot(u, lv)) - float(np.dot(v, ltu)))
    if adj_gap > 5e-12 * max(1.0, float(np.linalg.norm(u) * np.linalg.norm(v))):
        return False

    # Independent 65-digit Decimal oracle on worst-case near-coincident rows & columns
    diff_abs = np.abs(x[:, None] - y[None, :])
    pos_diff = np.where(diff_abs > 0.0, diff_abs, np.inf)
    row_min = np.min(pos_diff, axis=1)
    col_min = np.min(pos_diff, axis=0)
    worst_rows = [int(i) for i in np.argsort(row_min)[:3]] + [0, n // 2, n - 1]
    worst_cols = [int(j) for j in np.argsort(col_min)[:3]] + [0, n // 2, n - 1]
    worst_rows = list(dict.fromkeys(worst_rows))
    worst_cols = list(dict.fromkeys(worst_cols))

    ctx = decimal.Context(prec=65)
    hx_all, hpx_all = _dec_h_and_hp(ctx, x, inp["amps"], inp["alpha"], inp["beta"], inp["phase"])
    hy_all, _ = _dec_h_and_hp(ctx, y, inp["amps"], inp["alpha"], inp["beta"], inp["phase"])
    xd_all = [decimal.Decimal(float(val)) for val in x]
    yd_all = [decimal.Decimal(float(val)) for val in y]
    ud_all = [decimal.Decimal(float(val)) for val in u]
    vd_all = [decimal.Decimal(float(val)) for val in v]

    for i in worst_rows:
        acc = decimal.Decimal(0)
        xi = xd_all[i]
        hxi = hx_all[i]
        hpxi = hpx_all[i]
        for j in range(n):
            dx = ctx.subtract(xi, yd_all[j])
            lij = hpxi if dx == 0 else ctx.divide(ctx.subtract(hxi, hy_all[j]), dx)
            acc = ctx.add(acc, ctx.multiply(lij, vd_all[j]))
        if abs(float(lv[i]) - float(acc)) > 2e-12 * scale_lv:
            return False

    for j in worst_cols:
        acc = decimal.Decimal(0)
        yj = yd_all[j]
        hyj = hy_all[j]
        for i in range(n):
            dx = ctx.subtract(xd_all[i], yj)
            lij = hpx_all[i] if dx == 0 else ctx.divide(ctx.subtract(hx_all[i], hyj), dx)
            acc = ctx.add(acc, ctx.multiply(lij, ud_all[i]))
        if abs(float(ltu[j]) - float(acc)) > 2e-12 * scale_ltu:
            return False

    return True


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
