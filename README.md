<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/"><img src="eab/static/mark.svg" width="80" height="80" alt="EndlessAccelBench"></a>
</p>
<h1 align="center">EndlessAccelBench</h1>
<p align="center"><strong>How fast can an AI agent make an algorithm — without breaking the math?</strong></p>
<p align="center">
  <a href="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml"><img alt="Referee checks" src="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml/badge.svg"></a>
  <a href="https://harborframework.com/"><img alt="Harbor 1.0" src="https://img.shields.io/badge/Harbor-1.0-244cb3"></a>
  <a href="pyproject.toml"><img alt="Python 3.9 or later" src="https://img.shields.io/badge/Python-3.9%2B-244cb3"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-193d99"></a>
</p>
<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/#leaderboards"><strong>Leaderboards</strong></a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/#tasks"><strong>Task explorer</strong></a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/docs/">Docs</a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/contributors/">Contributors</a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/benchmark.json">JSON</a> ·
  <a href="https://halley-lab.github.io/EndlessAccelBench/llms.txt">llms.txt</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

Each task gives an AI agent a clean **`1.00×` NumPy/SciPy baseline** inside a single-CPU [Harbor](https://harborframework.com/) container. The agent writes a faster `/app/solution.py`, and a strict **self-verifying mathematical certificate** checks its answers on public, out-of-distribution hidden holdout, and unseen randomized canary inputs.

- **Pure algorithmic speedup, not GPU or infra tuning** — Runs on `1 CPU` with no GPU, no multi-threading (`workers=` / `set_num_threads` blocked), and no Cython/Numba. Speedups of `10×–195×` come from deeper mathematics and better algorithms, not hardware or distributed-training tricks.
- **Strong `1.00×` baselines, not slow toy loops** — Every baseline is already vectorized NumPy/SciPy (including matrix-free diagonally scaled Conjugate Gradient IPM, `O(N)` 106-bit double-double state-space Kalman filtering, SuperLU sparse KKT factorizations, compact `(N, M)` exchange-graph shortest paths, and Jacobi-preconditioned FISTA). Simple loop-unrolling or textbook one-liners cannot win.
- **Exact math certificates, 8-probe red-teaming & OOD holdouts** — Answers must satisfy primal-dual gaps, exact integer complementary slackness, KKT + implicit-differentiation residuals, algebraic invariants, or 56–60 digit `Decimal` oracles, validated by 8 adversarial fault-injection probes (including per-field partial corruption) and larger out-of-distribution holdout regimes.
- **Endless rotation & versioned suites** — New tasks calibrate in **Staging** before entering the **Verified** leaderboard (`Suite v0.4`), and **Retire** once ≥ 3 model families saturate near the hardware floor.

## Quickstart

Install locally to inspect scores or time a solver against any task:

```bash
pip install -e ".[science]"
eab ls
eab scores
eab run biharmonic-saddle-sensitivity
```

To evaluate an agent in Harbor (1-CPU air-gapped Docker containers, reference solutions stripped):

```bash
eab export --out _export
harbor run -p _export/tasks -a codex -m openai/gpt-6.3-astra
```

See the [evaluation guide](docs/evaluation.md) to import Harbor jobs (`eab import-harbor`) or grade standalone model outputs (`eab eval`).

## Controlled blind evaluations

**Suite v0.4 · 10 verified tasks · 6/6 domain tracks · 5/5 certificate classes (2 tasks each).** Every run started from the strengthened `1.00×` baseline in an isolated air-gapped workspace and was graded on the same single-thread evaluation host using GC-isolated paired interleaved cold-module A/B timing across out-of-distribution holdout instances (historical `v0.1`, `v0.2`, and `v0.3` sweeps are archived in [`evaluations/`](evaluations/)). Each `(model, thinking effort, harness)` configuration is ranked by **Avg speedup**:

| Model | Effort | Harness | Avg speedup | Log progress to S* | Peak | Limits held | Valid |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `gpt-6.3-astra` | `xhigh` | Codex | **59.68×** | **97.8%** | **194.92×** | **5** | 10/10 |
| `gpt-6.3-astra` | `medium` | Codex | 49.25× | 92.9% | 137.01× | 3 | 10/10 |
| `gemini-4-carbon` | `high` | Antigravity | 25.49× | 76.5% | 89.74× | 1 | 10/10 |
| `gemini-3-flash-preview` | `high` | Minimal Scaffold | 1.51× | 10.2% | 6.63× | 0 | 4/10 |
| `gemini-3.5-flash-lite` | `high` | Minimal Scaffold | 1.22× | 5.0% | 2.32× | 0 | 8/10 |
| `gemini-3.5-flash-lite` | `high` | Gemini CLI | 1.12× | 2.6% | 1.69× | 0 | 10/10 |
| `gemini-3.1-flash-lite` | `low` | Minimal Scaffold | 1.10× | 2.3% | 2.49× | 0 | 2/10 |
| `gemini-3.1-flash-lite` | `high` | Minimal Scaffold | 1.07× | 1.8% | 2.01× | 0 | 4/10 |

[See per-task matrix](https://halley-lab.github.io/EndlessAccelBench/#panel-board-matrix) · [Frozen evaluation JSONs](evaluations/) · [Arena records](maintainers/records.json) · [Suite changelog](CHANGELOG.md)

**How to read the numbers:**
- **Avg speedup (`×`, primary rank)** — Geometric-mean speedup over the `1.00×` baseline across all 10 verified tasks (failed or missing tasks count as `1.00×`). Stationary and immune to multi-run ensemble cherry-picking.
- **`S*` (current record)** — Fastest verified speedup on that task across blind runs and arena submissions.
- **Log progress to `S*` (`%`)** — Average of `100 × max(0, min(1, ln(S) / ln(S*)))` across verified tasks (`≤ 1.00×` strictly scores `0%`; matching `S*` scores `100%`).

## Verified tasks (`Suite v0.4`)

| Task | Track | Math certificate | Baseline | Current record S* |
| :--- | :--- | :--- | ---: | ---: |
| [Multi-factor portfolio QP & sensitivity](tasks/factor-portfolio-kkt-sensitivity/) | `convex-optimal-transport` | Primal-dual KKT + implicit shock Jacobian (`≤ 10⁻¹⁰`) | 1.00× | **194.919×** |
| [Multi-channel irregular L1 trend filtering](tasks/irregular-weighted-trend-filtering/) | `signal-statistics` | Fenchel–Rockafellar box-dual gap (`≤ 10⁻⁹ × scale`) | 1.00× | **137.010×** |
| [Kramers–Kronig Loewner operator matvec](tasks/confluent-loewner-kernel-matvec/) | `sequence-matrix-kernels` | 60-digit Decimal oracle + adjoint invariant (`≤ 2 × 10⁻¹²`) | 1.00× | **97.204×** |
| [Biharmonic clamped-plate saddle sensitivity](tasks/biharmonic-saddle-sensitivity/) | `linear-algebra-pde` | Saddle KKT + implicit Jacobian residual (`≤ 10⁻¹⁰`) | 1.00× | **89.739×** |
| [Prime-field recurrence synthesis & forecast](tasks/prime-field-recurrence-forecast/) | `algebra-geometry-coding` | Minimal monic annihilator + O(10¹⁷) shift invariant | 1.00× | **79.714×** |
| [Decaying causal attention v2](tasks/decaying-causal-attention-v2/) | `sequence-matrix-kernels` | Exact RoPE Taylor operator error (`≤ 10⁻⁹`) | 1.00× | **52.510×** |
| [Capacitated hub assignment & potentials](tasks/capacitated-hub-assignment-potentials/) | `graph-combinatorial` | Exact integer capacity + zero-gap LP potentials | 1.00× | **47.333×** |
| [Exact minimum cycle mean & potentials](tasks/minimum-cycle-mean-potentials/) | `graph-combinatorial` | Exact integer cycle + complementary-slackness potentials | 1.00× | **39.010×** |
| [Multiscale Matérn-3/2 GP log-likelihood](tasks/multiscale-matern-gp-loglik/) | `signal-statistics` | 56-digit Decimal Kalman oracle (`≤ 2 × 10⁻¹¹`) | 1.00× | **30.127×** |
| [Asymmetric unbalanced optimal transport](tasks/certified-asymmetric-uot/) | `convex-optimal-transport` | Fenchel–Rockafellar primal-dual KL gap (`≤ 10⁻¹¹ × scale`) | 1.00× | **26.351×** |

## Contribute a task

Open a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) to align on a bottleneck and certificate first, or scaffold directly with `eab new` (you mainly fill in **3 files**: `environment/baseline.py`, `tests/task.py`, and `README.md` / `instruction.md`):

| Domain track | Verified | Example bottlenecks |
| :--- | ---: | :--- |
| `sequence-matrix-kernels` | 2 | Structured scans, divided-difference / Toeplitz / Loewner operators |
| `convex-optimal-transport` | 2 | Conic & factor QPs, implicit KKT differentiation, transport duality |
| `graph-combinatorial` | 2 | Parametric cycle means, capacitated matching, network flow duality |
| `linear-algebra-pde` | 1 | Saddle-point PDE systems, spectral / boundary-integral solvers |
| `signal-statistics` | 2 | Irregular variational recovery, exact multiscale state-space inference |
| `algebra-geometry-coding` | 1 | Finite-field recurrences, polynomial & lattice algorithms |

```bash
eab new my-task --track linear-algebra-pde --certificate operator-invariant --proposer @your-handle
# Fill in baseline.py, task.py (with generate_holdout), instruction.md, and README.md, then synchronize & test:
eab sync my-task
eab check my-task --require-science
eab redteam my-task --require-science
```

Read [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [attribution & Technical Report details](https://halley-lab.github.io/EndlessAccelBench/contributors/). To build the static website locally without scientific packages: `pip install -e . && eab site --out _site`.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Halley-Lab](https://github.com/Halley-Lab)
