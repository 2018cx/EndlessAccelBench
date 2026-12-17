<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/"><img src="eab/static/mark.svg" width="80" height="80" alt="EndlessAccelBench"></a>
</p>
<h1 align="center">EndlessAccelBench</h1>
<p align="center"><strong>How fast can an AI agent make an algorithm — without breaking the math?</strong></p>
<p align="center">
  <a href="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml"><img alt="Referee checks" src="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml/badge.svg"></a>
  <a href="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/pages.yml"><img alt="Website deploy" src="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/pages.yml/badge.svg"></a>
  <a href="https://harborframework.com/"><img alt="Harbor 1.0" src="https://img.shields.io/badge/Harbor-1.0-244cb3"></a>
  <a href="pyproject.toml"><img alt="Python 3.9 or later" src="https://img.shields.io/badge/Python-3.9%2B-244cb3"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-193d99"></a>
</p>
<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/#leaderboards"><strong>Live Leaderboards</strong></a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/#tasks"><strong>Task Explorer</strong></a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/docs/">Documentation</a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/contributors/">Contributors</a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/benchmark.json">benchmark.json</a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/llms.txt">llms.txt</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

**EndlessAccelBench (`Suite v0.5`)** is a [Harbor](https://harborframework.com/)-native benchmark for **mathematically certified single-CPU algorithmic acceleration**. Every task is grounded in **real scientific literature (DOI/arXiv) or upstream open-source computational libraries**, ships with a **gatekeeper-tightened `1.00×` baseline** on one CPU core, and grades agents by stationary **`Time Saved (%)`** (`100 × (1 − 1/S) ∈ [0%, 100%)`) and **`Solved ≥2×`** under an **8-probe reference-free mathematical certificate**.

---

## Core Mechanism & Design Architecture

### 1. Single-CPU Iso-Language Parity (`Python` & Locked `-O3 C++17`)
All evaluations execute inside air-gapped single-core environments (`cpus = 1`, `gpus = 0`, `allow_internet = false`) with `OMP / OPENBLAS / MKL / VECLIB / NUMEXPR_NUM_THREADS = 1`:
- **Vectorized Python Stack (`stack = "python"`)**: Used for numerical linear algebra, PDEs, convex optimization, signal processing, and finite-field algebra. Baselines are already idiomatically vectorized `NumPy / SciPy`. An AST & builtin sandbox (`eab/sandbox.py`, `≤ 4000` AST nodes) blocks multi-threading (`workers=`, `set_num_threads`), Cython/Numba/ctypes/JIT, disk/network I/O, private `_attr` access, `@lru_cache`, and cross-call global state caching.
- **Locked `-O3` C++17 Stack (`stack = "cpp17"`)**: Used for discrete graph and combinatorial optimization where pointer/heap data structures are unnatural in Python. Both `baseline.cpp` and `solution.cpp` are compiled out-of-clock with identical locked flags (`-O3 -std=c++17 -fno-fast-math`), blocking `<thread>`, `<omp.h>`, `#pragma GCC optimize("Ofast")`, and disk/network I/O (`eab/cpp17.py`) — eliminating cross-language and compiler-flag arbitrage.

### 2. Real-World Provenance & Two-Stage Gatekeeper Baseline Absorption
To eliminate synthetic "Franken-math" problems and `100×` toy-baseline speedups:
- **Mandatory Scientific Provenance (`metadata.provenance`)**: Every task cites the exact published paper (DOI / arXiv + equation) or upstream open-source scientific library bottleneck where the operator arises.
- **Stage 1 — Proposer Local Gatekeeper Self-Check**: Before opening a PR, proposers screen their task blind with any accessible low-cost coding model (e.g., `deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, lightweight open-weights `Qwen`, or entry-level fast tiers) so the submitted `1.00×` baseline already matches or beats routine optimizations (`≤ 1.15×`).
- **Stage 2 — Official Staging Gatekeeper Absorption**: Before promoting a task from **Staging** to **Verified**, maintainers run the canonical blind gatekeeper (`deepseek-v4.1-flash`). Any routine vectorization or library speedup (`> 1.15×`) discovered by the gatekeeper is **absorbed directly into the official `1.00×` baseline** rather than discarding a good scientific problem. On `Suite v0.5`, `deepseek-v4.1-flash (high)` scores **`9.4%` Time Saved** and **`0/12` on `Solved ≥2×`** (`1.11×` geomean), while all 12 all-time `S*` records sit cleanly in **`2.04× – 20.45×`**.

### 3. Stationary `[0, 100%]` Scoring & Native Harbor `[0, 1]` Reward
Traditional geometric-mean speedup suffers from two classic flaws: failed solutions padded at `1.00×` receive the same weight as valid `1.00×` baselines, and a single `200×` outlier task can dominate 11 other tasks. Relative-to-record scores (`S / S*`) shift retroactively whenever a new model sets a record. EndlessAccelBench resolves both:

$$s_i = \begin{cases} 100 \times \left(1 - \dfrac{1}{S_i}\right) = 100 \times \dfrac{T_{\text{base}, i} - T_{\text{sol}, i}}{T_{\text{base}, i}}, & \text{if certified and } S_i \ge 1.05\times \\ 0.0\%, & \text{if certificate fails, times out, or } S_i < 1.05\times \text{ (5\% noise deadzone)} \end{cases}$$

| Metric | Definition | Key Properties |
| :--- | :--- | :--- |
| **`Time Saved (%)`** *(Primary Rank)* | Arithmetic mean of $s_i$ across all $N$ active Verified tasks $\in [0\%, 100\%)$ | **Zero magic hyperparameters** (`1.5× → 33.3%`, `2× → 50%`, `4× → 75%`, `5× → 80%`, `10× → 90%`); **100% stationary** (new models never alter prior models' scores); **outlier-resistant**; **penalizes invalid answers with `0%`**; equivalent to both Amdahl's Law harmonic-mean runtime reduction and the scale-free Pareto integral $\int_1^\infty \mathbb{I}[S \ge \tau]\,\tau^{-2}d\tau$ of binary pass gates; emitted natively as `[0, 1)` `reward` in Harbor `/logs/verifier/reward.txt`. |
| **`Solved ≥2×`** *(Milestone Pass Rate)* | Binary count & percentage (`k / 12`) of tasks passing the exact math certificate with $S_i \ge 2.0\times$ | Direct `0/1` Terminal-Bench / KernelBench `fast_2` interpretability (`0/12` for the gatekeeper vs. `10–11/12` for top frontier agents). |
| **`Geomean (×)` & `Record S*`** | $\left(\prod_{i=1}^N \max(1, S_i)\right)^{1/N}$ and per-task all-time best $S_i^*$ | Standard systems/HPC speedup reference alongside open-ended record tracking. |

- **Paired Interleaved Timing & Anti-Cherry-Picking**: Every task runs `ROUNDS = 7` paired A/B interleaved trials (alternating `baseline → solution` and `solution → baseline` with cyclic GC isolated) across progressive out-of-distribution hidden holdout cases. When a task defines natural physical/topological `TIMING_GROUPS`, `effective_speedup` takes **`min(pooled_median, *group_medians)`**. Leaderboard entries must come from **one single complete `(harness, model, effort)` run** (never a task-wise max stitched across runs).

### 4. Unforgeable 8-Probe Certificates, `worked_sample()`, OOD Holdouts & Oracles
- **5 Reference-Free Certificate Classes (bare `np.allclose` banned)**:
  1. `primal-dual-gap` — Fenchel–Rockafellar primal-dual objective gap $\le 10^{-9}\text{–}10^{-11}$;
  2. `exact-lp-slackness` — Exact integer/`int128` feasibility, flow conservation, and zero complementary-slackness gap;
  3. `kkt-implicit-residual` — Nonlinear/PDE KKT stationarity plus implicit-differentiation sensitivity Jacobian residual;
  4. `operator-invariant` — Exact algebraic annihilator or matrix-free operator residual;
  5. `arbitrary-precision-oracle` — Out-of-clock 52–106 bit `Decimal` / double-double exact oracle checkpoints.
- **Programmatic `worked_sample()` + Progressive OOD + Live Canaries**: The concrete small hand-worked example in `instruction.md` is encoded in `def worked_sample():` and verified automatically by `eab check`. Hidden `generate_holdout*` definitions (`0.3 s – 3.0 s` batch, largest scale dominant) are AST-stripped from `/app/public_cases.py`, and live `os.urandom`-seeded canary instances run automatically at grading time to defeat seed lookup tables.
- **8 Automated Red-Team Probes (`eab redteam`)**: Every task's `verify()` must accept `baseline` and reject wrong types/shapes, all-zero outputs, constant outputs, `NaN/Inf`, $10^{-3}$ perturbations, $10^{-5}$ perturbations, single-field $10^{-2}$ corruption on multi-output returns, and non-deterministic/non-OOD generators.
- **Three-Role Oracle Architecture**:
  - **Smoke Oracle (`solution/solve.sh` in public Git)**: Runs the `1.00×` baseline through Harbor's container verifier (`harbor run -a oracle`) to verify 100% certificate compliance without leaking fast reference code into public training corpora;
  - **Empirical Oracle (archived off-repo)**: Certified fast solver captured automatically from Staging blind frontier calibration (or optionally shared privately by the proposer);
  - **Theoretical Oracle (for `0%` frontier problems)**: Proposers never need to hand-code a fast solver — high-difficulty tasks where *all* current frontier models score `0%` in Staging are welcomed into **Verified** whenever `README.md` (`## Baseline & Algorithmic Headroom`) documents the literature complexity gap or structural mathematical room beyond a bare BLAS hardware wall.
- **Quantitative Endless Rotation**: A task becomes eligible for `eab retire` once **≥ 3 distinct model families** reach **≥ 85% Time Saved (`≥ 6.67×`)** with a **60-day plateau** (`< 1.10×` improvement on `S*`). Prior suite evaluations remain frozen in `evaluations/archive_v0.x/`.

---

## Controlled Blind Leaderboards (`Suite v0.5`)

**12 Verified tasks (11 Python + 1 locked `-O3` C++17) · 6/6 domain tracks · 5/5 certificate classes (≥ 2 tasks each).** Every model is evaluated at its highest reasoning tier on its matched official native coding agent harness inside a physically isolated workspace (zero `/tests/` access) starting from the gatekeeper-tightened `1.00×` baseline, and graded sequentially on the same single-thread host (`darwin-arm64`, Python `3.12.14`, NumPy `2.5.5`, SciPy `1.18.1`, Apple `clang++` `21.0.0 -O3 -std=c++17 -fno-fast-math`):

### Models Leaderboard
| Rank | Model | Effort | Native Harness | Time Saved | Solved ≥2× | Geomean | Peak | Records S* | Valid |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `gpt-6.3-astra` | `xhigh` | Codex | **71.4%** | 10/12 (83.3%) | **4.20×** | 9.31× | **5** | 12/12 |
| 2 | `gemini-4-neon` | `xhigh` | Antigravity | 70.1% | **11/12 (91.7%)** | 3.93× | **20.45×** | 3 | 12/12 |
| 3 | `gemini-4-hydrogen` | `xhigh` | Antigravity | 63.7% | 10/12 (83.3%) | 3.10× | 7.18× | 3 | 12/12 |
| 4 | `gemini-4-carbon` | `high` | Antigravity | 54.5% | 8/12 (66.7%) | 2.42× | 6.28× | 0 | 12/12 |
| 5 | `claude-opus-5-5` | `xhigh` | Claude Code | 35.9% | 3/12 (25.0%) | 1.73× | 5.79× | 0 | 11/12 |
| 6 | `deepseek-v4.1-flash` *(gatekeeper)* | `high` | Claude Code | 9.4% | 0/12 (0.0%) | 1.11× | 1.44× | 0 | 12/12 |

### Agent Harnesses Leaderboard (Single Best Complete Run — Zero Cross-Run Cherry-Picking)
| Rank | Agent Harness | Best Configuration | Time Saved | Solved ≥2× | Geomean | Peak | Records S* |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | **OpenAI Codex** (`codex`) | `gpt-6.3-astra (xhigh)` | **71.4%** | 10/12 (83.3%) | **4.20×** | 9.31× | **5** |
| 2 | **Antigravity** (`antigravity`) | `gemini-4-neon (xhigh)` | 70.1% | **11/12 (91.7%)** | 3.93× | **20.45×** | 3 |
| 3 | **Claude Code** (`claude-code`) | `claude-opus-5-5 (xhigh)` | 35.9% | 3/12 (25.0%) | 1.73× | 5.79× | 0 |

[Interactive per-task matrix](https://halley-lab.github.io/EndlessAccelBench/#panel-board-matrix) · [Saved evaluation JSONs](evaluations/) · [Historical suite archives (`v0.1`–`v0.4`)](evaluations/) · [Arena records](maintainers/records.json) · [Suite changelog](CHANGELOG.md)

---

## Verified Tasks (`Suite v0.5` — 12 Active Tasks)

| Task | Track & Stack | Literature Provenance | Gatekeeper-Tightened `1.00×` Baseline | Math Certificate | Record S* |
| :--- | :--- | :--- | :--- | :--- | ---: |
| [multichannel-block-toeplitz-solve](tasks/multichannel-block-toeplitz-solve/) | `sequence-matrix-kernels` · `python` | Wiggins & Robinson (1965); Kailath, Kung & Morf (1979) | Smooth-FFT `(2N−1)` natural block-circulant preconditioned batched CG | FFT block-Toeplitz residual (`≤ 10⁻¹⁰`) | **20.453×** |
| [factor-portfolio-kkt-sensitivity](tasks/factor-portfolio-kkt-sensitivity/) | `convex-optimal-transport` · `python` | Markowitz / Barra factor QP; Mehrotra (1992) | Mehrotra predictor-corrector IPM + exact `K×K` Woodbury Cholesky & refinement | Primal-dual KKT + shock Jacobian (`≤ 2.5×10⁻¹⁰`) | **9.312×** |
| [graded-volterra-memory-resolvent](tasks/graded-volterra-memory-resolvent/) | `sequence-matrix-kernels` · `python` | Stynes, O'Riordan & Gracia (2017); Jiang et al. (2017) | Cache-resident slab-streamed Horner/expm1 weights + BLAS-3 triangular block-marching | 52-digit Decimal checkpoints + Volterra residual (`≤ 10⁻¹¹`) | **7.428×** |
| [mincost-circulation-potentials](tasks/mincost-circulation-potentials/) | `graph-combinatorial` · `cpp17 -O3` | Edmonds & Karp (1972); Goldberg & Tarjan (1989) | Locked `-O3` C++17 capacity-scaling successive shortest path with binary-heap Dijkstra | Exact `int128` flow conservation + zero slackness gap | **7.177×** |
| [minimum-cycle-mean-potentials](tasks/minimum-cycle-mean-potentials/) | `graph-combinatorial` · `python` | Karp (1978); Cochet-Terrasson et al. (1998) | Pointer-doubling min-policy cycle seed + CSR `reduceat` Bellman–Ford cycle updates | Exact integer cycle + node-potential slackness | **6.206×** |
| [biharmonic-saddle-sensitivity](tasks/biharmonic-saddle-sensitivity/) | `linear-algebra-pde` · `python` | Variable-rigidity Kirchhoff–Love plate saddle system | Sparse SuperLU `splu(A)` + exact Woodbury/Schur KKT with zero extra PDE solves | Saddle KKT + implicit Jacobian residual (`≤ 10⁻¹⁰`) | **4.902×** |
| [prime-field-recurrence-forecast](tasks/prime-field-recurrence-forecast/) | `algebra-geometry-coding` · `python` | Massey (1969); Bostan & Mori (2021) | 15-bit limb-split BLAS-dot Berlekamp–Massey + shared squaring chain Krylov BLAS | Minimal monic annihilator + $\mathcal{O}(10^{17})$ shift invariant | **4.182×** |
| [capacitated-hub-assignment-potentials](tasks/capacitated-hub-assignment-potentials/) | `graph-combinatorial` · `python` | Edmonds & Karp (1972); Bertsekas (1998) | `np.partition` dual coordinate warm-start + incremental row rebuilds + bulk Dijkstra | Exact integer capacity + zero-gap LP dual potentials | **3.907×** |
| [eit-adjoint-tomography](tasks/eit-adjoint-tomography/) | `linear-algebra-pde` · `python` | Somersalo, Cheney & Isaacson (1992) CEM EIT | Multi-RHS `splu` CEM forward/adjoint PDE solver + damped Gauss–Newton–PCG | Exact CEM PDE + adjoint KKT gradient (`≤ 10⁻⁸`) | **3.355×** |
| [multiscale-matern-gp-loglik](tasks/multiscale-matern-gp-loglik/) | `signal-statistics` · `python` | Hartikainen & Särkkä (2010); Särkkä & García-Fernández (2021) | Pure `float64` observation-aligned square-root QR Kalman filter (`N ≤ 6200`) | 106-bit + 56-digit Decimal Kalman oracle (`≤ 2×10⁻¹¹`) | **3.111×** |
| [irregular-weighted-trend-filtering](tasks/irregular-weighted-trend-filtering/) | `signal-statistics` · `python` | Kim, Koh, Boyd & Gorinevsky (2009) | Second-order pentadiagonal `solveh_banded` primal-dual box-QP interior-point solver | Fenchel–Rockafellar box-dual gap (`≤ 10⁻⁹ × scale`) | **2.681×** |
| [certified-asymmetric-uot](tasks/certified-asymmetric-uot/) | `convex-optimal-transport` · `python` | Chizat, Peyré, Schmitzer & Vialard (2018) | Log-stabilized Type-II Anderson-accelerated (`m=5`) Sinkhorn (`1200 × 1200`) | Fenchel–Rockafellar primal-dual KL gap (`≤ 10⁻¹¹ × scale`) | **2.040×** |

*(Retired in `Suite v0.5` and preserved in the archive: `decaying-causal-attention-v2` and `confluent-loewner-kernel-matvec`. Inspect via `eab ls --retired`.)*

---

## Quickstart & Evaluation CLI

Install locally (`Python 3.9+` for static tools/site; `.[science]` installs `numpy` and `scipy` for live verification and timing):

```bash
pip install -e ".[science]"
eab ls                                 # List active Verified tasks and current S* records
eab ls --staging                       # Inspect candidate Staging pool
eab ls --retired                       # Inspect retired archive
eab scores                             # Print Time Saved (%), Solved >=2x, and Geomean leaderboards
eab run biharmonic-saddle-sensitivity  # Time baseline or a candidate solution.{py,cpp} on 1 CPU
```

### Option A — Evaluate a Coding Agent in Harbor (1-CPU Air-Gapped Docker Containers)
```bash
eab export --out _export
harbor run -p _export/tasks -a codex -m openai/gpt-6.3-astra

eab import-harbor jobs/<timestamp> \
  --harness codex \
  --model gpt-6.3-astra \
  --effort xhigh \
  --save-run evaluations/blind__codex__gpt-6.3-astra__xhigh.json
```

### Option B — Grade Standalone JSONL Model/Agent Outputs Locally
```bash
eab export --out _export
# Collect {"id": "<task-id>", "code": "<full python or C++17 source>"} lines into attempts.jsonl:
eab eval attempts.jsonl \
  --release _export \
  --harness codex \
  --model gpt-6.3-astra \
  --effort xhigh \
  --save-run evaluations/blind__codex__gpt-6.3-astra__xhigh.json
```

---

## Contributing Tasks & Technical Report Co-Authorship

We welcome authentic computational bottlenecks from researchers across all 6 domain tracks (`sequence-matrix-kernels`, `convex-optimal-transport`, `graph-combinatorial`, `linear-algebra-pde`, `signal-statistics`, `algebra-geometry-coding`):

1. **Proposal-First Serial Workflow**: Open a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) first and submit **at most 1 new Harbor task per PR**. To prevent reference-answer leakage into public training corpora, all model evaluations run centrally in blind sweeps (external `solution/solution.*` PRs are automatically closed by `eab review`).
2. **Lightweight 3-File Authoring (`eab new`)**: You do **not** need to hand-code a fast Oracle solver. Scaffold the task and complete `environment/baseline.{py,cpp}`, `tests/task.py` (with `worked_sample()` and progressive `generate_holdout*`), and `instruction.md` / `README.md`:
   ```bash
   eab new my-task --track linear-algebra-pde --certificate kkt-implicit-residual \
     --stack python --provenance "DOI / arXiv + Eq. or upstream library" --proposer @your-handle

   eab sync my-task
   eab check my-task --require-science
   eab redteam my-task --require-science
   ```
3. **Permanent Attribution & Co-Authorship**:
   - Every task promoted to **Verified** carries permanent proposer credit on the live website and in `benchmark.json`.
   - Contributors with **`≥ 2` distinct non-isomorphic tasks promoted to Verified** are invited as **Co-Authors** on the `EndlessAccelBench v1.0` Technical Report (isomorphic variants sharing the same underlying acceleration mechanism under different domain wrappers count once).

Read [CONTRIBUTING.md](CONTRIBUTING.md), [docs/contributing.md](docs/contributing.md), [docs/evaluation.md](docs/evaluation.md), [docs/lifecycle.md](docs/lifecycle.md), and [SECURITY.md](SECURITY.md). Build the static website locally without scientific packages via `pip install -e . && eab site --out _site`.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Halley-Lab](https://github.com/Halley-Lab)
