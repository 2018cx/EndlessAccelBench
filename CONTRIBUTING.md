# Contributing to EndlessAccelBench

Thank you for contributing to **EndlessAccelBench**! We welcome two kinds of community contributions:

1. **Original Certified Algorithmic Tasks (`tasks/<task-id>/`)** — Single-thread CPU computational problems with a clean, idiomatic vectorized `1.00×` NumPy/SciPy baseline, an out-of-distribution hidden holdout generator (`generate_holdout`), and a strict self-verifying mathematical certificate (`verify`).
2. **Open Arena Speedup Submissions (`tasks/<task-id>/solution/solution.py`)** — Self-contained pure-algorithmic solvers that strictly pass the task's mathematical certificate on all public, hidden holdout, and randomized canary instances while beating the incumbent record by at least `1.10×` (`1.20×` for a task's first open-arena submission).

---

## 1. Proposing a New Task

Before packaging a full Harbor container directory, we recommend opening a **[Task Proposal Issue](../../issues/new?template=task_proposal.yml)** with a short 3-part abstract (bottleneck summary, exact mathematical certificate, and clean `1.00×` baseline plan) so maintainers can confirm scope fit and zero overlap with active tasks.

### Scope & Anti-Gaming Rubric

- **Single-thread CPU pure algorithm (`cpus = 1`, `gpus = 0`, `allow_internet = false`)**: Multi-GPU training/serving pipelines (`vLLM`, `DeepSpeed`) and compiled extensions (`CUDA`, `Triton`, `Cython`, `Numba`, `ctypes`) are out of scope.
- **No slow toy baselines or textbook one-liners**: `environment/baseline.py` must already use idiomatic vectorized NumPy/SciPy (`15 ms – 10 s` batch runtime) and must not be trivially solvable by a single standard `scipy` library call.
- **Self-verifying mathematical certificate**: `verify(inp, out, ref_out)` must enforce a genuine mathematical condition (`primal-dual-gap`, `exact-lp-slackness`, `kkt-implicit-residual`, `operator-invariant`, or `arbitrary-precision-oracle`) and pass all **8 automated adversarial red-team probes** (`eab redteam --require-science`). Bare `np.allclose(out, ref_out)` is automatically rejected.
- **Mandatory out-of-distribution holdout (`generate_holdout`)**: `tests/task.py` must define `generate_holdout(seed)` (or `generate_holdout_group`) with larger dimensions or tighter conditioning than public cases. `eab sync` automatically strips `generate_holdout*` when rendering `/app/public_cases.py`.

### Scaffolding & Local Verification

```bash
eab new <task-id> --track <track> --certificate <certificate> --proposer @<your-github-handle>
# Edit task.toml, instruction.md, README.md, environment/baseline.py, and tests/task.py, then synchronize & test:
eab sync <task-id>
eab check <task-id> --require-science
eab redteam <task-id> --require-science
```

---

## 2. Submitting a Faster Solver (Open Arena)

1. Do **not** modify `task.toml`, `instruction.md`, `environment/*`, or `tests/*` of an existing task.
2. Add or update `tasks/<task-id>/solution/solution.py` with truthful attribution headers (`SOLVER`, `HARNESS`, `MODEL`, `REASONING_EFFORT` or `AGENT = "human"`, and `METHOD`) and `def solve(inp): ...`, then run `eab sync <task-id>` to update `solution/solve.sh`.
3. Verify locally:
   ```bash
   eab run <task-id> tasks/<task-id>/solution/solution.py
   eab check <task-id> --require-science --verify-solutions
   ```
4. Multi-threading escape flags (`workers=`, `n_jobs=`, `set_num_threads`), private submodule imports (`scipy._lib`, `numpy._core`), `class` definitions, decorators (`@lru_cache`), I/O, and seed-memorization lookup tables are blocked by the AST linter and randomized unseen OOD canary checks.

---

## 3. Attribution & Technical Report Credit

- Every task promoted from **Staging** to **Verified** carries **permanent proposer attribution** on the live website and in `benchmark.json`.
- **Technical Report co-authorship** versus **contributor acknowledgment** is finalized during the `v1.0` release review based on overall verified contribution scope, calibration quality, and review participation.
