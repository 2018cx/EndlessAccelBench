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
TIMING_GROUPS = ("smooth_tapered_plate", "ribbed_stiffened_plate")


def worked_sample():
    """Exact 2x1 worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "nx": 2,
        "ny": 1,
        "kappa": np.array([1.0, 1.0], dtype=np.float64),
        "beta": 0.0,
        "alpha": np.array([1.0, 1.0], dtype=np.float64),
        "V": np.array([[1.0], [0.0]], dtype=np.float64),
        "C": np.array([[1.0, 1.0]], dtype=np.float64),
        "f": np.array([11.0, 10.0], dtype=np.float64),
        "g": np.array([2.0], dtype=np.float64),
        "theta": np.array([1.0], dtype=np.float64),
        "W": np.array([[1.0]], dtype=np.float64),
    }
    expected_out = {
        "u": np.array([1.0, 1.0], dtype=np.float64),
        "lam": np.array([0.0], dtype=np.float64),
        "du": np.array([[-1.0 / 53.0], [1.0 / 53.0]], dtype=np.float64),
        "dlam": np.array([[-26.0 / 53.0]], dtype=np.float64),
    }
    return inp, expected_out


def _make_instance(seed, nx, ny, r, m, p, regime):
    rng = np.random.default_rng(seed)
    n = nx * ny
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny), indexing="ij")
    if regime == "smooth_tapered_plate":
        k_grid = 1.05 * np.exp(0.38 * xs - 0.28 * ys + 0.22 * np.cos(np.pi * xs) * np.sin(np.pi * ys))
        a_grid = 0.45 + 0.25 * (xs * xs + ys * ys) + rng.uniform(0.0, 0.08, size=(nx, ny))
    else:
        ribs_x = np.exp(-((np.sin(3.0 * np.pi * xs)) ** 2) / 0.14)
        ribs_y = np.exp(-((np.cos(2.0 * np.pi * ys)) ** 2) / 0.18)
        k_grid = 0.70 + 1.35 * ribs_x + 0.85 * ribs_y + 0.15 * xs * ys
        a_grid = 0.35 + 0.40 * ribs_x + rng.uniform(0.0, 0.12, size=(nx, ny))

    kappa = np.ascontiguousarray(k_grid.ravel(), dtype=np.float64)
    alpha = np.ascontiguousarray(a_grid.ravel(), dtype=np.float64)
    beta = float(rng.uniform(0.85, 1.75))
    V = rng.standard_normal((n, r)) * 0.11
    C = rng.standard_normal((m, n)) * 0.07
    f = rng.standard_normal(n)
    g = rng.standard_normal(m)
    theta = rng.uniform(0.5, 1.6, size=p)
    W = rng.uniform(0.2, 1.1, size=(r, p))
    return {
        "nx": int(nx),
        "ny": int(ny),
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


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (48, 44, 8, 5, 6),
        (68, 60, 10, 6, 8),
        (88, 76, 12, 8, 10),
    )
    nx, ny, r, m, p = specs[scale]
    if group == "ribbed_stiffened_plate":
        nx, ny = ny + 4, nx
    return _make_instance(seed + scale * 71, nx, ny, r, m, p, regime=group)




def _apply_laplacian_2d(X, nx, ny):
    cols = X.shape[1]
    G = X.reshape(nx, ny, cols)
    out = 4.0 * G
    if nx > 1:
        out[1:, :, :] -= G[:-1, :, :]
        out[:-1, :, :] -= G[1:, :, :]
    if ny > 1:
        out[:, 1:, :] -= G[:, :-1, :]
        out[:, :-1, :] -= G[:, 1:, :]
    return out.reshape(nx * ny, cols)


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, dict) or set(out.keys()) != {"u", "lam", "du", "dlam"}:
        return False
    nx, ny = int(inp["nx"]), int(inp["ny"])
    n = nx * ny
    V, C, f, g, W, theta = inp["V"], inp["C"], inp["f"], inp["g"], inp["W"], inp["theta"]
    kappa = np.asarray(inp["kappa"], dtype=np.float64)
    alpha = np.asarray(inp["alpha"], dtype=np.float64)
    beta = float(inp["beta"])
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
    L_k_LU = _apply_laplacian_2d(kappa[:, None] * LU, nx, ny)
    AU = L_k_LU + beta * LU + alpha[:, None] * U_all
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
