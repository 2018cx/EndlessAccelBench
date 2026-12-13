"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
MODE = "speedup"
CASES = 5
ROUNDS = 5
TIME_LIMIT_S = 20.0
N = 32
RHS = 3

def generate(seed):
    rng = np.random.default_rng(seed)
    g = (np.arange(N, dtype=np.float64) + 0.5) / N
    ax = g ** rng.uniform(0.78, 1.11)
    ay = g ** rng.uniform(0.92, 1.22)
    bx = g ** rng.uniform(0.92, 1.22)
    by = g ** rng.uniform(0.78, 1.11)
    eps = float(rng.uniform(0.0045, 0.0090))
    wt = rng.uniform(0.82, 1.25, size=2)
    def grid_mixture(x, y):
        c = rng.uniform(0.11, 0.89, size=(5, 2))
        s = rng.uniform(0.065, 0.19, size=(5, 2))
        w = rng.uniform(0.35, 1.0, size=5)
        z = np.exp(-0.5 * (((x[:, None, None] - c[:, 0]) / s[:, 0]) ** 2
                            + ((y[None, :, None] - c[:, 1]) / s[:, 1]) ** 2))
        z = z @ w
        return (z/z.sum())*0.995 + 0.005/(N*N)
    def directions(x, y, p):
        bands = rng.integers(1, 6, size=(RHS, 2))
        phases = rng.uniform(-np.pi, np.pi, size=(RHS, 2))
        z = np.sin(x[None, :, None]*bands[:, 0, None, None]*np.pi + phases[:, 0, None, None])
        z = z * np.cos(y[None, None, :]*bands[:, 1, None, None]*np.pi + phases[:, 1, None, None])
        return p * (z - (p*z).sum(axis=(1, 2), keepdims=True))
    a = grid_mixture(ax, ay)
    b = grid_mixture(bx, by)
    return {"ax": ax, "ay": ay, "bx": bx, "by": by, "eps": eps, "metric": wt,
            "a": a, "b": b, "da": directions(ax, ay, a), "db": directions(bx, by, b)}

def certification(inp, out):
    if not isinstance(out, dict):
        return None
    for name, shape in [("lu", (N, N)), ("lv", (N, N)),
                        ("tu", (RHS, N, N)), ("tv", (RHS, N, N))]:
        z = out.get(name)
        if not isinstance(z, np.ndarray) or z.shape != shape or z.dtype != np.float64:
            return None
        if not bool(np.all(np.isfinite(z))):
            return None
    lu, lv, tu, tv = [out[k] for k in ("lu", "lv", "tu", "tv")]
    if max(np.max(np.abs(lu)), np.max(np.abs(lv))) > 200.0:
        return None
    if max(np.max(np.abs(tu)), np.max(np.abs(tv))) > 1.0e5:
        return None
    if abs(np.mean(lv)) > 1.e-8 or np.max(np.abs(np.mean(tv, axis=(1, 2)))) > 1.e-8:
        return None
    # Reconstruct the two positive kernel factors from the original coordinates.
    kx = np.exp(-inp["metric"][0]*(inp["ax"][:, None]-inp["bx"][None, :])**2/inp["eps"])
    ky = np.exp(-inp["metric"][1]*(inp["ay"][:, None]-inp["by"][None, :])**2/inp["eps"])
    u = np.exp(lu)
    v = np.exp(lv)
    rr = u*(kx@v@ky.T)
    cc = v*(kx.T@u@ky)
    mr = max(float(np.max(np.abs(rr/inp["a"]-1.0))), float(np.max(np.abs(cc/inp["b"]-1.0))))
    # dP = P * (tu_i + tv_j). Recompute row and column tangent equations.
    dr = rr*tu + u*(kx@(v*tv)@ky.T)
    dc = cc*tv + v*(kx.T@(u*tu)@ky)
    tr = max(float(np.max(np.abs((dr-inp["da"])/inp["a"]))),
             float(np.max(np.abs((dc-inp["db"])/inp["b"]))))
    return mr, tr

def verify(inp, out, ref_out):
    cert = certification(inp, out)
    return cert is not None and cert[0] <= 3.0e-9 and cert[1] <= 2.0e-8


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
    cand = sys.argv[1] if len(sys.argv) > 1 else '/app/solution.py'
    base = sys.argv[2] if len(sys.argv) > 2 else '/app/baseline.py'
    run_public_check(cand, base)
