# Contributing Tasks to EndlessAccelBench (TBS-Style Quality Rubric)

EndlessAccelBench follows a high-bar, **Terminal-Bench-Science (TBS)** inspired multi-gate review process in native **Harbor** format (`tasks/<task-id>/`). Our goal is to curate genuine scientific and algorithmic bottlenecks—**hard for interesting mathematical reasons**, never because of obscure instructions, toy baselines, or brittle edge cases.

---

## 1. What Proposers Provide

To propose a new task, you only need to provide a clean, self-contained Harbor task folder (`eab new <task-id> ...`) with:

1. **Initial Clean Baseline (`environment/baseline.py` & identical `tests/baseline_ref.py`)**:
   - Defines `def solve(inp): ...` establishing the `1.00×` reference runtime.
   - Must be idiomatic, vectorized `NumPy / SciPy / PyTorch` or clean standard algorithmic Python—**artificial `sleep`, redundant copies, or deliberately unvectorized toy Python `for` loops are rejected**.
   - Single-thread batch runtime over `CASES` instances must lie in **`25 ms – 10,000 ms`** (tasks under `25 ms` are dominated by Python/LAPACK dispatch overhead and are rejected automatically).
2. **Instance Generator & Mathematical Certificate (`tests/task.py`)**:
   - `generate(seed)` or stratified `TIMING_GROUPS` + `generate_group(seed, group, index)`.
   - `verify(inp, out, ref_out) -> bool` checking an objective **mathematical certificate**:
     - `primal-dual-gap`: closed-form convex / Fenchel–Rockafellar duality gap $\le \varepsilon$;
     - `exact-lp-slackness`: exact rational / integer flow conservation + complementary slackness;
     - `kkt-implicit-residual`: nonlinear equilibrium + linearized KKT residual bounds;
     - `arbitrary-precision-oracle`: out-of-clock `Decimal` / exact arithmetic reference check;
     - `operator-invariant`: exact algebraic operator residual, conservation law, or uniform $\ell_\infty \le 10^{-9}$ identity.
   - Bare loose `np.allclose(out, ref_out)` is automatically rejected by `eab check`.
3. **Clear Agent Prompt (`instruction.md`) & Scientific Documentation (`README.md`)**:
   - `instruction.md` states the mathematical contract upfront without giving away a step-by-step recipe.
   - `README.md` documents `## Problem Background`, `## Mathematical Certificate`, and `## Baseline & Algorithmic Headroom` (explaining why deeper mathematical structure—such as rank decomposition, FFT/FMM, multiscale pricing, or Schur-complement preconditioning—exists beyond `baseline.py`).

*(Optional)* If you already have a faster verified implementation, you may include it at `solution/solution.py` as an initial best-known limit; otherwise `solution/solve.sh` validates the Harbor container pipeline using `baseline.py` (`1.00×`).

---

## 2. Automated Security & Quality Gates (`eab check` & `eab review`)

Every Pull Request is audited automatically before human maintainer review:

- **Harbor Isolation**: `cpus = 1`, `gpus = 0`, `allow_internet = false` in `task.toml`; tamper-proof `tests/baseline_ref.py` outside `/app`.
- **TBS Security Rubric**: zero outbound network utilities (`curl`, `wget`, `requests`, `socket`), no host/Docker socket mounts, no obfuscated payloads (`base64`), and strict AST sandbox enforcement (no file I/O, `eval`/`exec`, Cython/Numba/ctypes, or cross-round memoization).
- **Duplicate AST Fingerprint Gate**: tasks structurally identical to an existing task are rejected.
- **Truthful Attribution**: every task and solution discloses `harness`, `model`, and `reasoning_effort` (or `agent = "human"`).

---

## 3. Contributor Attribution & Technical Report Co-Authorship

- Every accepted task credits its proposer and affiliation permanently on the **Contributors Leaderboard** and in `benchmark.json`.
- Contributors whose accepted tasks meet the v1.0 release bar across our six domain tracks are invited as co-authors or core acknowledged contributors on the **EndlessAccelBench Technical Report**.
