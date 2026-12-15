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
CASES = 4
ROUNDS = 5
TIME_LIMIT_S = 35.0


def _make_instance(seed, nx, ny, r, m, p):
    rng = np.random.default_rng(seed)
    n = nx * ny
    kappa = float(rng.uniform(0.7, 1.5))
    beta = float(rng.uniform(0.8, 1.8))
    alpha = float(rng.uniform(0.25, 0.85))
    V = rng.standard_normal((n, r)) * 0.11
    C = rng.standard_normal((m, n)) * 0.07
    f = rng.standard_normal(n)
    g = rng.standard_normal(m)
    theta = rng.uniform(0.5, 1.6, size=p)
    W = rng.uniform(0.2, 1.1, size=(r, p))
    return {
        "nx": nx,
        "ny": ny,
        "kappa": kappa,
        "beta": beta,
        "alpha": alpha,
        "V": V,
        "C": C,
        "f": f,
        "g": g,
        "theta": theta,
        "W": W,
    }


def generate(seed):
    dims = [(74, 70), (78, 74)]
    nx, ny = dims[int(seed) % 2]
    return _make_instance(seed, nx, ny, r=10, m=6, p=8)




def _apply_laplacian_2d(X, nx, ny):
    cols = X.shape[1]
    G = X.reshape(nx, ny, cols)
    out = 4.0 * G
    out[1:, :, :] -= G[:-1, :, :]
    out[:-1, :, :] -= G[1:, :, :]
    out[:, 1:, :] -= G[:, :-1, :]
    out[:, :-1, :] -= G[:, 1:, :]
    return out.reshape(nx * ny, cols)


def verify(inp, out, ref_out):
    if not isinstance(out, dict) or set(out.keys()) != {"u", "lam", "du", "dlam"}:
        return False
    nx, ny = int(inp["nx"]), int(inp["ny"])
    n = nx * ny
    V, C, f, g, W, theta = inp["V"], inp["C"], inp["f"], inp["g"], inp["W"], inp["theta"]
    r, m, p = V.shape[1], C.shape[0], W.shape[1]
    for key, shp in (("u", (n,)), ("lam", (m,)), ("du", (n, p)), ("dlam", (m, p))):
        arr = out.get(key)
        if not isinstance(arr, np.ndarray) or arr.shape != shp or not np.issubdtype(arr.dtype, np.floating):
            return False
        if not bool(np.all(np.isfinite(arr))):
            return False

    u = np.asarray(out["u"], dtype=np.float64)
    lam = np.asarray(out["lam"], dtype=np.float64)
    du = np.asarray(out["du"], dtype=np.float64)
    dlam = np.asarray(out["dlam"], dtype=np.float64)
    d = W @ theta

    U_all = np.column_stack([u, du])
    LU = _apply_laplacian_2d(U_all, nx, ny)
    L2U = _apply_laplacian_2d(LU, nx, ny)
    AU = float(inp["kappa"]) * L2U + float(inp["beta"]) * LU + float(inp["alpha"]) * U_all
    patch_U = V @ (d[:, None] * (V.T @ U_all))
    HU = AU + patch_U

    eq_res = float(np.max(np.abs(HU[:, 0] + C.T @ lam - f)))
    con_res = float(np.max(np.abs(C @ u - g)))
    eq_scale = max(float(np.max(np.abs(f))), float(np.max(np.abs(g))), 1.0)
    if max(eq_res, con_res) > 1e-10 * eq_scale:
        return False

    vt_u = V.T @ u
    rhs_du = -V @ (W * vt_u[:, None])
    sens_res = float(np.max(np.abs(HU[:, 1:] + C.T @ dlam - rhs_du)))
    sens_con = float(np.max(np.abs(C @ du)))
    sens_scale = max(float(np.max(np.abs(rhs_du))), float(np.max(np.abs(u))), 1.0)
    return max(sens_res, sens_con) <= 1e-10 * sens_scale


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
