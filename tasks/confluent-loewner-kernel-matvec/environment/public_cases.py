"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

from decimal import Context, Decimal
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


def _make_instance(seed, n, m_poles, min_log2_gap):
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
    pole_a = np.linspace(-0.82, 0.82, m_poles) + rng.uniform(-0.07, 0.07, size=m_poles)
    pole_eta = rng.uniform(0.020, 0.055, size=m_poles)
    weight_ln = rng.uniform(-1.3, 1.3, size=m_poles)
    weight_at = rng.uniform(-1.3, 1.3, size=m_poles)
    u = rng.standard_normal(n)
    v = rng.standard_normal(n)
    return {
        "x": x,
        "y": y,
        "pole_a": pole_a,
        "pole_eta": pole_eta,
        "weight_ln": weight_ln,
        "weight_at": weight_at,
        "u": u,
        "v": v,
    }


def generate(seed):
    n = 680 if int(seed) % 2 == 0 else 760
    return _make_instance(seed, n=n, m_poles=5, min_log2_gap=-27.0)




def _dec_atan(ctx, t, half_pi):
    if t == 0:
        return Decimal(0)
    neg = t < 0
    z = ctx.minus(t) if neg else t
    inv_flag = z > Decimal(1)
    if inv_flag:
        z = ctx.divide(Decimal(1), z)
    one = Decimal(1)
    for _ in range(2):
        z = ctx.divide(z, ctx.add(one, ctx.sqrt(ctx.add(one, ctx.multiply(z, z)))))
    z2 = ctx.multiply(z, z)
    pw = z
    acc = z
    for k in range(1, 13):
        pw = ctx.multiply(pw, ctx.minus(z2))
        acc = ctx.add(acc, ctx.divide(pw, Decimal(2 * k + 1)))
    res = ctx.multiply(Decimal(4), acc)
    if inv_flag:
        res = ctx.subtract(half_pi, res)
    return ctx.minus(res) if neg else res


_ORACLE_CACHE = {}


def _oracle_loewner_spots(inp):
    x, y, u, v = inp["x"], inp["y"], inp["u"], inp["v"]
    n = len(x)
    diff_abs = np.abs(x[:, None] - y[None, :])
    pos_diff = np.where(diff_abs > 0.0, diff_abs, np.inf)
    worst_rows = list(dict.fromkeys([int(i) for i in np.argsort(np.min(pos_diff, axis=1))[:2]] + [0]))
    worst_cols = list(dict.fromkeys([int(j) for j in np.argsort(np.min(pos_diff, axis=0))[:2]] + [0]))

    ctx = Context(prec=60)
    half_pi = Decimal("1.570796326794896619231321691639751442098584699687552910487472296")
    half_d = Decimal("0.5")
    d_pa = [Decimal(float(val)) for val in inp["pole_a"]]
    d_pe = [Decimal(float(val)) for val in inp["pole_eta"]]
    d_pe2 = [ctx.multiply(e, e) for e in d_pe]
    d_wl = [ctx.multiply(half_d, Decimal(float(val))) for val in inp["weight_ln"]]
    d_wa = [Decimal(float(val)) for val in inp["weight_at"]]

    def eval_h_pt(zf, need_deriv=False):
        zd = Decimal(float(zf))
        hv = Decimal(0)
        hpv = Decimal(0)
        for pa, pe, pe2, wl_h, wa in zip(d_pa, d_pe, d_pe2, d_wl, d_wa):
            dz = ctx.subtract(zd, pa)
            s_val = ctx.add(ctx.multiply(dz, dz), pe2)
            hv = ctx.add(hv, ctx.multiply(wl_h, ctx.ln(s_val)))
            hv = ctx.add(hv, ctx.multiply(wa, _dec_atan(ctx, ctx.divide(dz, pe), half_pi)))
            if need_deriv:
                num_d = ctx.add(ctx.multiply(Decimal(2), ctx.multiply(wl_h, dz)), ctx.multiply(wa, pe))
                hpv = ctx.add(hpv, ctx.divide(num_d, s_val))
        return (hv, hpv) if need_deriv else hv

    need_hp = set(worst_rows)
    y_wcols = {float(y[j]) for j in worst_cols}
    for idx_i, xf in enumerate(x):
        if float(xf) in y_wcols:
            need_hp.add(idx_i)

    hx_all = []
    hpx_map = {}
    for idx_i, zf in enumerate(x):
        if idx_i in need_hp:
            hv, hpv = eval_h_pt(zf, True)
            hx_all.append(hv)
            hpx_map[idx_i] = hpv
        else:
            hx_all.append(eval_h_pt(zf, False))
    hy_all = [eval_h_pt(zf, False) for zf in y]

    xd = [Decimal(float(val)) for val in x]
    yd = [Decimal(float(val)) for val in y]
    ud = [Decimal(float(val)) for val in u]
    vd = [Decimal(float(val)) for val in v]

    row_vals = {}
    for i in worst_rows:
        acc = Decimal(0)
        xi, hxi, hpxi = xd[i], hx_all[i], hpx_map[i]
        for j in range(n):
            dx = ctx.subtract(xi, yd[j])
            lij = hpxi if dx == 0 else ctx.divide(ctx.subtract(hxi, hy_all[j]), dx)
            acc = ctx.add(acc, ctx.multiply(lij, vd[j]))
        row_vals[i] = float(acc)

    col_vals = {}
    for j in worst_cols:
        acc = Decimal(0)
        yj, hyj = yd[j], hy_all[j]
        for i in range(n):
            dx = ctx.subtract(xd[i], yj)
            lij = hpx_map[i] if dx == 0 else ctx.divide(ctx.subtract(hx_all[i], hyj), dx)
            acc = ctx.add(acc, ctx.multiply(lij, ud[i]))
        col_vals[j] = float(acc)
    return row_vals, col_vals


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

    # Independent 60-digit Decimal oracle on worst-case near-coincident rows & columns
    key = (
        x.tobytes(),
        y.tobytes(),
        inp["pole_a"].tobytes(),
        inp["pole_eta"].tobytes(),
        inp["weight_ln"].tobytes(),
        inp["weight_at"].tobytes(),
        u.tobytes(),
        v.tobytes(),
    )
    if key not in _ORACLE_CACHE:
        _ORACLE_CACHE[key] = _oracle_loewner_spots(inp)
    row_vals, col_vals = _ORACLE_CACHE[key]
    for i, target in row_vals.items():
        if abs(float(lv[i]) - target) > 2e-12 * scale_lv:
            return False
    for j, target in col_vals.items():
        if abs(float(ltu[j]) - target) > 2e-12 * scale_ltu:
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
