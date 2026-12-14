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
CASES = 3
ROUNDS = 5
TIME_LIMIT_S = 35.0
MOD = 1_000_000_007


def _make_recurrence(seed, deg, k_queries):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MOD, size=deg, dtype=np.int64)
    seq = np.empty(2 * deg, dtype=np.int64)
    seq[:deg] = rng.integers(1, MOD, size=deg, dtype=np.int64)
    a_rev = a[::-1]
    for i in range(deg, 2 * deg):
        win = seq[i - deg:i]
        acc = 0
        for s in range(0, deg, 8):
            acc = (acc + int(np.sum(win[s:s + 8] * a_rev[s:s + 8]))) % MOD
        seq[i] = acc
    queries = rng.integers(10**14, 10**17, size=k_queries, dtype=np.int64)
    return {"seq": seq, "queries": queries, "mod": MOD}


def generate(seed):
    deg = 170 if int(seed) % 2 == 0 else 190
    return _make_recurrence(seed, deg=deg, k_queries=12)




def verify(inp, out, ref_out):
    if not isinstance(out, dict):
        return False
    poly = out.get("poly")
    vals = out.get("values")
    if not isinstance(poly, np.ndarray) or not isinstance(vals, np.ndarray):
        return False
    if not (np.issubdtype(poly.dtype, np.integer) and np.issubdtype(vals.dtype, np.integer)):
        return False
    ref_poly = ref_out["poly"]
    ref_vals = ref_out["values"]
    if poly.shape != ref_poly.shape or vals.shape != ref_vals.shape:
        return False
    mod = int(inp["mod"])
    if bool(np.any((poly < 0) | (poly >= mod))) or bool(np.any((vals < 0) | (vals >= mod))):
        return False
    if int(poly[-1]) != 1:
        return False

    seq = inp["seq"]
    deg = len(poly) - 1
    for i in range(deg, len(seq)):
        win = seq[i - deg:i + 1]
        acc = 0
        for s in range(0, deg + 1, 8):
            acc = (acc + int(np.sum(win[s:s + 8] * poly[s:s + 8]))) % mod
        if acc != 0:
            return False

    return bool(np.array_equal(poly, ref_poly) and np.array_equal(vals, ref_vals))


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
