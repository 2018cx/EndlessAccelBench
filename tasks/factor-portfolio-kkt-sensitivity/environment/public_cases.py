"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("balanced_factor_risk", "concentrated_beta_turnover")


def worked_sample():
    """Exact 3-asset, 1-factor worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "d": np.array([1.0, 1.0, 1.0], dtype=np.float64),
        "F": np.array([[0.0], [1.0], [-1.0]], dtype=np.float64),
        "c": np.array([-1.0, 0.5, 0.5], dtype=np.float64),
        "A": np.array([[1.0, 1.0, 1.0]], dtype=np.float64),
        "b": np.array([1.0], dtype=np.float64),
        "u": np.array([1.0, 1.0, 1.0], dtype=np.float64),
        "dC": np.array([[1.0], [1.0], [-1.0]], dtype=np.float64),
    }
    expected_out = {
        "x": np.array([0.0, 0.5, 0.5], dtype=np.float64),
        "nu": np.array([0.0], dtype=np.float64),
        "mu_lo": np.array([1.0, 0.0, 0.0], dtype=np.float64),
        "mu_hi": np.array([0.0, 0.0, 0.0], dtype=np.float64),
        "J": np.array([[0.0], [1.0 / 3.0], [-1.0 / 3.0]], dtype=np.float64),
        "dnu": np.array([[0.0]], dtype=np.float64),
    }
    return inp, expected_out


def _make_qp(seed, n, k, m_eq, p_shocks, regime):
    rng = np.random.default_rng(seed)
    if regime == "concentrated_beta_turnover":
        # Strong systematic market + sector factors over small idiosyncratic risk (realistic equity risk model)
        d = np.exp(rng.uniform(np.log(0.003), np.log(0.055), size=n))
        f_scales = np.geomspace(3.4, 0.18, k)
        F = (rng.standard_normal((n, k)) * f_scales[None, :]) / np.sqrt(k / 8.0)
        F[:, 0] = rng.uniform(0.65, 1.55, size=n) * 1.4
        u = rng.uniform(1.8 / n, 3.8 / n, size=n)
        lo_frac, hi_frac = 0.34, 0.28
        dual_lo_min = 0.08
    else:
        d = np.exp(rng.uniform(np.log(0.02), np.log(0.35), size=n))
        f_scales = np.geomspace(2.2, 0.20, k)
        F = (rng.standard_normal((n, k)) * f_scales[None, :]) / np.sqrt(k / 10.0)
        u = rng.uniform(2.2 / n, 5.0 / n, size=n)
        lo_frac, hi_frac = 0.26, 0.22
        dual_lo_min = 0.15

    A = np.zeros((m_eq, n), dtype=np.float64)
    A[0] = 1.0
    for r in range(1, m_eq):
        A[r] = rng.standard_normal(n) * 0.55

    # Planted strictly-complementary primal-dual KKT equilibrium guarantees smooth unique sensitivity
    perm = rng.permutation(n)
    n_lo = int(n * lo_frac)
    n_hi = int(n * hi_frac)
    lo_idx = perm[:n_lo]
    hi_idx = perm[n_lo : n_lo + n_hi]
    fr_idx = perm[n_lo + n_hi :]

    x_star = np.zeros(n, dtype=np.float64)
    x_star[hi_idx] = u[hi_idx]
    x_star[fr_idx] = u[fr_idx] * rng.uniform(0.12, 0.88, size=len(fr_idx))

    mu_lo_star = np.zeros(n, dtype=np.float64)
    mu_hi_star = np.zeros(n, dtype=np.float64)
    mu_lo_star[lo_idx] = rng.uniform(dual_lo_min, 1.25, size=n_lo)
    mu_hi_star[hi_idx] = rng.uniform(dual_lo_min, 1.25, size=n_hi)
    nu_star = rng.standard_normal(m_eq) * 0.65

    b = A @ x_star
    Hx_star = d * x_star + F @ (F.T @ x_star)
    c = Hx_star + A.T @ nu_star - mu_lo_star + mu_hi_star
    dC = rng.standard_normal((n, p_shocks)) * 0.35
    return {"d": d, "F": F, "c": c, "A": A, "b": b, "u": u, "dC": dC}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (2000, 36, 7, 14),
        (3400, 48, 9, 18),
        (5200, 60, 11, 22),
    )
    n, k, m_eq, p_shocks = specs[scale]
    return _make_qp(seed + scale * 89, n=n, k=k, m_eq=m_eq, p_shocks=p_shocks, regime=group)




def verify(inp, out, ref_out):
    _ = ref_out
    req_keys = {"x", "nu", "mu_lo", "mu_hi", "J", "dnu"}
    if not isinstance(out, dict) or set(out.keys()) != req_keys:
        return False

    d, F, c, A, b, u, dC = inp["d"], inp["F"], inp["c"], inp["A"], inp["b"], inp["u"], inp["dC"]
    n = len(d)
    m = A.shape[0]
    p = dC.shape[1]
    expected_shapes = {
        "x": (n,),
        "nu": (m,),
        "mu_lo": (n,),
        "mu_hi": (n,),
        "J": (n, p),
        "dnu": (m, p),
    }
    for key, shp in expected_shapes.items():
        arr = out.get(key)
        if not isinstance(arr, np.ndarray) or arr.shape != shp or arr.dtype != np.float64:
            return False
        if not bool(np.all(np.isfinite(arr))):
            return False

    x = out["x"]
    nu = out["nu"]
    mu_lo = out["mu_lo"]
    mu_hi = out["mu_hi"]
    J = out["J"]
    dnu = out["dnu"]

    b_scale = 1.0 + float(np.max(np.abs(b)))
    c_scale = 1.0 + float(np.max(np.abs(c)))
    dc_scale = 1.0 + float(np.max(np.abs(dC)))

    # 1. Primal & dual feasibility
    if float(np.min(x)) < -1e-11 or float(np.max(x - u)) > 1e-11:
        return False
    if float(np.max(np.abs(A @ x - b))) > 1e-11 * b_scale:
        return False
    if float(np.min(mu_lo)) < -1e-11 or float(np.min(mu_hi)) < -1e-11:
        return False

    # 2. KKT stationarity & complementary slackness (evaluated in O(N K) without forming dense N x N H)
    Hx = d * x + F @ (F.T @ x)
    stat = Hx - c + A.T @ nu - mu_lo + mu_hi
    if float(np.max(np.abs(stat))) > 1e-10 * c_scale:
        return False
    if float(np.max(np.abs(x * mu_lo))) > 1e-11:
        return False
    if float(np.max(np.abs((u - x) * mu_hi))) > 1e-11:
        return False

    # 3. Implicit differentiated KKT system on active and free sets
    active = (mu_lo > 1e-5) | (mu_hi > 1e-5)
    free = ~active
    if np.any(active) and float(np.max(np.abs(J[active]))) > 1e-10 * dc_scale:
        return False
    if float(np.max(np.abs(A @ J))) > 1e-10 * dc_scale:
        return False
    HJ = d[:, None] * J + F @ (F.T @ J)
    tang_stat = HJ - dC + A.T @ dnu
    if np.any(free) and float(np.max(np.abs(tang_stat[free]))) > 1e-10 * dc_scale:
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
