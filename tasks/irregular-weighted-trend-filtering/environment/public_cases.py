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


def _make_signal(seed, n, dt_low, lam):
    rng = np.random.default_rng(seed)
    dt = rng.uniform(dt_low, 2.2, size=n - 1)
    t = np.concatenate([[0.0], np.cumsum(dt)])
    w = rng.uniform(0.4, 3.5, size=n)
    knots = [0] + sorted(rng.choice(np.arange(60, n - 60), size=9, replace=False).tolist()) + [n - 1]
    x0 = np.zeros(n, dtype=np.float64)
    val = float(rng.standard_normal())
    for a, b in zip(knots[:-1], knots[1:]):
        slope = float(rng.uniform(-1.7, 1.7))
        x0[a:b + 1] = val + slope * (t[a:b + 1] - t[a])
        val = float(x0[b])
    y = x0 + rng.standard_normal(n) * (0.28 / np.sqrt(w))
    return {"t": t, "y": y, "w": w, "lam": float(lam)}


def generate(seed):
    n = 1500 if int(seed) % 2 == 0 else 1700
    return _make_signal(seed, n=n, dt_low=0.45, lam=9.5)




def verify(inp, out, ref_out):
    if not isinstance(out, dict):
        return False
    t, y, w, lam = inp["t"], inp["y"], inp["w"], float(inp["lam"])
    n = len(y)
    x = out.get("x")
    u = out.get("u")
    if not isinstance(x, np.ndarray) or not isinstance(u, np.ndarray):
        return False
    if x.shape != (n,) or u.shape != (n - 2,):
        return False
    if not np.issubdtype(x.dtype, np.floating) or not np.issubdtype(u.dtype, np.floating):
        return False
    if not (bool(np.all(np.isfinite(x))) and bool(np.all(np.isfinite(u)))):
        return False

    xf = np.asarray(x, dtype=np.float64)
    uf = np.clip(np.asarray(u, dtype=np.float64), -lam, lam)
    dt = np.diff(t)
    d0 = 1.0 / dt[:-1]
    d2 = 1.0 / dt[1:]
    d1 = -(d0 + d2)
    dx = d0 * xf[:-2] + d1 * xf[1:-1] + d2 * xf[2:]

    dtu = np.zeros(n, dtype=np.float64)
    dtu[:-2] += d0 * uf
    dtu[1:-1] += d1 * uf
    dtu[2:] += d2 * uf

    primal = 0.5 * float(np.sum(w * (xf - y) ** 2)) + lam * float(np.sum(np.abs(dx)))
    dual = float(np.dot(y, dtu)) - 0.5 * float(np.sum((dtu * dtu) / w))
    scale = 0.5 * float(np.sum(w * y * y)) + 1.0
    gap = primal - dual
    return gap >= -1e-11 * scale and gap <= 1e-9 * scale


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
