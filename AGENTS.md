# Instructions for AI Agents (`AGENTS.md`)

EndlessAccelBench evaluates **Models** and **Agent Harnesses** on certified single-thread algorithmic acceleration in native **Harbor** format (`tasks/<task-id>/`).

## 1. Proposing a New Task (`tasks/<task-id>/`)

1. Scaffold with `eab new <task-id> --track <track> --certificate <certificate> --proposer @<github_handle>`.
2. Supply a clean, idiomatic, vectorized `1.00×` initial reference in `environment/baseline.py` (`def solve(inp): ...`). Batch runtime on `CASES` public instances must fall between **`15 ms` and `10,000 ms`**.
3. Implement `generate(seed)` AND an out-of-distribution hidden holdout generator `generate_holdout(seed)` (or `TIMING_GROUPS` + `generate_group` / `generate_holdout_group`), plus a strict **mathematical certificate** `verify(inp, out, ref_out) -> bool` in `tests/task.py`. Never use loose default `np.allclose(out, ref_out)`.
4. Fill in `task.toml` (including truthful `harness`, `model`, `reasoning_effort`, or `agent = "human"`), `instruction.md` (with canary headers and zero holdout leakage), and `README.md` (all three TBS sections: `## Problem Background`, `## Mathematical Certificate`, `## Baseline & Algorithmic Headroom`).
5. Synchronize derived lock files and verify locally with `eab sync <task-id>`, `eab check <task-id> --require-science`, and `eab redteam <task-id> --require-science` (must pass all **8/8** adversarial certificate probes).

## 2. Submitting a Faster Solution (`tasks/<task-id>/solution/solution.py`)

1. Do not modify `task.toml`, `instruction.md`, `environment/baseline.py`, or `tests/*` of an existing task.
2. Write a self-contained module at `tasks/<task-id>/solution/solution.py` defining:
   - `SOLVER = "@<github_handle>"`
   - `HARNESS = "<harness-slug>"`, `MODEL = "<concrete-model-slug>"`, `REASONING_EFFORT = "<setting>"` (or `AGENT = "human"`)
   - `METHOD = "<one-sentence summary of the mathematical/algorithmic idea>"`
   - `def solve(inp): ...`
3. Update `tasks/<task-id>/solution/solve.sh` so it copies `$SOL_DIR/solution.py` to `${EAB_SOLUTION_PATH:-/app/solution.py}`.
4. Sandbox rules: single-thread CPU (`OMP/MKL/OPENBLAS_NUM_THREADS=1`); allowed modules are Python math/collections stdlib, `numpy`, `scipy`, and `torch`. No `class`, decorators, Cython/Numba/ctypes/JIT, I/O, or private `_attr` access.
5. Verify with `eab run <task-id> tasks/<task-id>/solution/solution.py` and `eab check <task-id> --require-science --verify-solutions`.
