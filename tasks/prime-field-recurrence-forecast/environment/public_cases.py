"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
from scipy.fft import irfft, rfft

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("dense_random_recurrence", "sparse_tapped_lfsr_burst")
MOD = 1_000_000_007


def worked_sample():
    """Exact Fibonacci worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "seq": np.array([1, 1, 2, 3], dtype=np.int64),
        "queries": np.array([0, 5, 10], dtype=np.int64),
        "mod": MOD,
    }
    expected_out = {
        "poly": np.array([MOD - 1, MOD - 1, 1], dtype=np.int64),
        "values": np.array([1, 8, 89], dtype=np.int64),
    }
    return inp, expected_out


def _make_recurrence(seed, deg, k_queries, regime):
    rng = np.random.default_rng(seed)
    if regime == "sparse_tapped_lfsr_burst":
        # Sparse multi-tap LFSR + localized burst taps (still minimal degree = deg via nonzero trailing tap)
        a = np.zeros(deg, dtype=np.int64)
        a[-1] = int(rng.integers(1, MOD))
        n_taps = min(deg - 1, max(12, deg // 8))
        tap_idx = rng.choice(deg - 1, size=n_taps, replace=False)
        a[tap_idx] = rng.integers(1, MOD, size=n_taps, dtype=np.int64)
    else:
        a = rng.integers(1, MOD, size=deg, dtype=np.int64)

    seq = np.empty(2 * deg, dtype=np.int64)
    seq[:deg] = rng.integers(1, MOD, size=deg, dtype=np.int64)
    a_rev = a[::-1]
    a_hi = a_rev >> 15
    a_lo = a_rev & 32767
    for i in range(deg, 2 * deg):
        win = seq[i - deg : i]
        d1 = int(np.dot(win, a_hi)) % MOD
        d0 = int(np.dot(win, a_lo)) % MOD
        seq[i] = (d1 * 32768 + d0) % MOD

    queries = rng.integers(10**14, 10**17, size=k_queries, dtype=np.int64)
    return {"seq": seq, "queries": queries, "mod": MOD}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((260, 16), (440, 22), (660, 28))
    deg, kq = specs[scale]
    return _make_recurrence(seed + scale * 97, deg=deg, k_queries=kq, regime=group)




def _poly_conv_mod(a, b, mod):
    """Exact 15-bit limb-split FFT polynomial convolution modulo `mod`."""
    m = a.size + b.size - 1
    nfft = 1
    while nfft < m:
        nfft <<= 1
    a0, a1 = (a & 32767).astype(np.float64), (a >> 15).astype(np.float64)
    b0, b1 = (b & 32767).astype(np.float64), (b >> 15).astype(np.float64)
    fa0, fa1 = rfft(a0, nfft), rfft(a1, nfft)
    fb0, fb1 = rfft(b0, nfft), rfft(b1, nfft)
    c00 = np.rint(irfft(fa0 * fb0, nfft)[:m]).astype(np.int64) % mod
    c01 = np.rint(irfft(fa0 * fb1 + fa1 * fb0, nfft)[:m]).astype(np.int64) % mod
    c11 = np.rint(irfft(fa1 * fb1, nfft)[:m]).astype(np.int64) % mod
    return (c00 + (c01 * 32768) % mod + (c11 * 1073741824) % mod) % mod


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
    if deg > 0:
        conv = _poly_conv_mod(seq, poly[::-1], mod)
        if bool(np.any(conv[deg : len(seq)] != 0)):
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
