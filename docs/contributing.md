# Contributing tasks

EndlessAccelBench collects algorithmic problems that are **fast to run, easy to reproduce on 1 CPU core, and genuinely hard for mathematical reasons**.

## 1. What fits (and what doesn't)

- **In scope — Algorithmic & mathematical headroom**: Problems where a clean, vectorized `1.00×` NumPy/SciPy solver can still be accelerated `2×–50×+` by a better mathematical formulation or algorithm, checked by an exact mathematical condition.
- **Out of scope — GPU kernels & training/serving infra**: Multi-GPU training pipelines, serving frameworks (`vLLM`, `SGLang`), and low-level GPU/C++ kernels (`CUDA`, `Triton`, `Cython`, `Numba`) belong in infra or kernel benchmarks, not here.
- **Out of scope — Slow toy loops or textbook one-liners**: Do not submit deliberately unvectorized Python `for` loops, artificial `sleep` delays, or standard textbook routines that a single `scipy` function call already solves optimally.

## 2. You mainly write 3 files

Running `eab new` generates the Harbor container scaffold (`Dockerfile`, `solve.sh`, `test.sh`, `evaluate.py`, `public_cases.py`) for you. You only need to complete:

1. **Clean `1.00×` baseline (`environment/baseline.py`, copied to `tests/baseline_ref.py`)**
   - Defines `def solve(inp): ...` using normal, idiomatic vectorized `NumPy / SciPy`.
   - Total single-thread runtime across test cases should be **`15 ms – 10 s`**.
2. **Input generator & math check (`tests/task.py`)**
   - `generate(seed)` builds public test inputs; define `generate_holdout(seed)` (or `generate_holdout_group`) with **larger sizes or tighter conditioning** so agents cannot overfit fixed iteration counts or hardcoded tile shapes on `public_cases.py` (`generate_holdout*` is stripped automatically from `/app/public_cases.py`).
   - `verify(inp, out, ref_out) -> bool` checks a strict mathematical condition — such as a primal-dual gap (`primal-dual-gap`), exact LP conservation and slackness (`exact-lp-slackness`), KKT residual (`kkt-implicit-residual`), operator/algebraic invariant (`operator-invariant`), or high-precision reference (`arbitrary-precision-oracle`).
   - Loose `np.allclose(out, ref_out)` is rejected automatically.
3. **Problem description (`instruction.md` & `README.md`)**
   - `instruction.md` tells the agent the exact input/output contract and target check without giving away the trick.
   - `README.md` covers `## Problem Background`, `## Mathematical Certificate`, and `## Baseline & Algorithmic Headroom` (why faster algorithms exist beyond `baseline.py`).

*(Optional)* If you already have a faster verified solver, include it at `solution/solution.py` to set the initial record `S*`.

## 3. Local checks & credit

Before opening a Pull Request, synchronize derived lock files and run both local checks:

```bash
eab sync my-task
eab check my-task --require-science
eab redteam my-task --require-science
```

- `eab sync` synchronizes `tests/baseline_ref.py`, `environment/public_cases.py` (with `generate_holdout*` stripped), and the tamper-proof container verifier `tests/evaluate.py`.
- `eab check` verifies the 1-CPU sandbox (blocking multi-threading `workers=`, private submodule imports, and loose `allclose`), mandatory OOD `generate_holdout`, baseline runtime, security rules, duplicate AST check, and AI/human attribution (`harness`, `model`, `reasoning_effort`, or `agent = "human"`).
- `eab redteam` runs **8 adversarial fault-injection probes** (wrong types, zeros/constants, `NaN`/`Inf`, `10⁻³` and `10⁻⁵` noise, single-field `10⁻²` corruption across multi-output returns, and seed determinism / OOD distinctness) to confirm `verify()` rejects bad approximations and dead output fields.
- Accepted tasks enter **Staging** for multi-agent calibration before joining the **Verified** leaderboard. Every verified task carries permanent proposer credit on the site and in `benchmark.json`; **Technical Report co-authorship** versus **contributor acknowledgment** is finalized during the v1.0 release review based on overall verified contribution scope and calibration quality.
