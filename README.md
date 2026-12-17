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

Each task comes from **real scientific literature (DOI/arXiv) or open-source computational libraries** and gives an AI agent a **gatekeeper-tightened `1.00×` single-CPU baseline** (vectorized `NumPy / SciPy` or locked `-O3 -std=c++17 -fno-fast-math`) inside a [Harbor](https://harborframework.com/) container. The agent writes a faster `/app/solution.{py,cpp}`, and an exact **reference-free mathematical certificate** checks every public, progressive out-of-distribution hidden holdout, and live randomized canary instance.

- **Two-Stage Gatekeeper Baseline Absorption (`baseline ≥ Gatekeeper`)** — Every `1.00×` baseline absorbs routine vectorization and library optimizations found by low-cost gatekeeper models (`deepseek-v4.1-flash`, scoring `9.4%` Time Saved and `0/12` on `Solved ≥2×`), eliminating `100×` toy-baseline foam so substantial speedups (`2×–20×`) require genuine algorithmic reformulations.
- **Stationary `[0, 100%]` Time Saved & `Solved ≥2×` scoring** — Ranked primarily by **Time Saved (`%`)** = mean of `100 × (1 − 1/S)` across verified tasks (`0.0%` on any failed certificate or `< 1.05×` timing-noise deadzone; stationary when new models join, immune to single-task outliers, and drop-in native as a `[0, 1]` Harbor reward), paired with binary **`Solved ≥2×`** pass rate (`k / 12`) and **`Geomean (×)`**.
- **Iso-language single-CPU parity** — Runs on `1 CPU` with zero GPUs, zero multi-threading (`workers=` / OpenMP / pthreads blocked), and zero cross-language or compiler-flag arbitrage (`python` vectorized NumPy/SciPy vs. `python`, locked `-O3` `cpp17` vs. locked `-O3` `cpp17`).
- **Auto-verified worked samples, `Reference Oracles`, 8-probe red-teaming & Endless rotation** — Every task encodes an auto-checked `worked_sample()`, progressive hidden OOD scales (`0.3 s – 3.0 s` batch), an 8-probe fault-injected certificate (`eab redteam`), and a **Reference Oracle** (an off-repo *Empirical Reference Oracle* from blind calibration or a *Theoretical Reference Oracle* for `0%` frontier problems, while public `solution/solve.sh` serves as Harbor's zero-leakage certificate *Smoke Oracle*), retiring once ≥ 3 model families exceed `85%` Time Saved (`Suite v0.5`).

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

**Suite v0.5 · 12 verified tasks (11 Python + 1 locked `-O3` C++17) · 6/6 domain tracks · 5/5 certificate classes (≥ 2 tasks each).** Every model is evaluated at its top reasoning tier on its matched native coding agent harness (`Codex`, `Antigravity`, or `Claude Code`) inside a physically isolated workspace (zero `/tests/` access) starting from the gatekeeper-tightened `1.00×` baseline, and graded sequentially on the same single-thread evaluation host using 7-round paired interleaved A/B timing across progressive hidden OOD and randomized canary instances (historical `v0.1`–`v0.4` sweeps are archived under [`evaluations/`](evaluations/)). Configurations are ranked by **Time saved (`%`)**:

| Model | Effort | Harness | Time saved | Solved ≥2× | Geomean | Peak | Records S* | Valid |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt-6.3-astra` | `xhigh` | Codex | **71.4%** | 10/12 (83%) | **4.20×** | 9.31× | **5** | 12/12 |
| `gemini-4-neon` | `xhigh` | Antigravity | 70.1% | **11/12 (92%)** | 3.93× | **20.45×** | 3 | 12/12 |
| `gemini-4-hydrogen` | `xhigh` | Antigravity | 63.7% | 10/12 (83%) | 3.10× | 7.18× | 3 | 12/12 |
| `gemini-4-carbon` | `high` | Antigravity | 54.5% | 8/12 (67%) | 2.42× | 6.28× | 0 | 12/12 |
| `claude-opus-5-5` | `xhigh` | Claude Code | 35.9% | 3/12 (25%) | 1.73× | 5.79× | 0 | 11/12 |
| `deepseek-v4.1-flash` *(gatekeeper)* | `high` | Claude Code | 9.4% | 0/12 (0%) | 1.11× | 1.44× | 0 | 12/12 |

[See per-task matrix](https://halley-lab.github.io/EndlessAccelBench/#panel-board-matrix) · [Frozen evaluation JSONs](evaluations/) · [Arena records](maintainers/records.json) · [Suite changelog](CHANGELOG.md)

**How to read the numbers:**
- **Time saved (`%`, primary rank)** — Stationary mean CPU runtime fraction eliminated over the `1.00×` gatekeeper baseline: `100 × (1 − 1/S)` when certified and `S ≥ 1.05×`, strictly `0.0%` on failed certificates or `< 1.05×` noise deadzone. Adding new models never alters historical scores, and single-task outliers cannot hijack the mean.
- **Solved ≥2× (`k / 12`)** — Binary count and percentage of verified tasks passing the exact mathematical certificate with `≥ 2.0×` algorithmic speedup.
- **Geomean (`×`) & `S*`** — Geometric-mean speedup over `1.00×` (`max(1.00, S)`) and all-time fastest verified speedup `S*` on each task.

## Verified tasks (`Suite v0.5`)

| Task | Track | Stack | Math certificate | Baseline | Current record S* |
| :--- | :--- | :--- | :--- | ---: | ---: |
| [Multichannel SPD block-Toeplitz Wiener–Hopf solve](tasks/multichannel-block-toeplitz-solve/) | `sequence-matrix-kernels` | `python` | Exact FFT block-Toeplitz operator residual (`≤ 10⁻¹⁰`) | 1.00× | **20.453×** |
| [Multi-factor portfolio QP & KKT sensitivity](tasks/factor-portfolio-kkt-sensitivity/) | `convex-optimal-transport` | `python` | Primal-dual KKT + implicit shock Jacobian (`≤ 2.5 × 10⁻¹⁰`) | 1.00× | **9.312×** |
| [Graded-mesh damped power-law Volterra resolvent](tasks/graded-volterra-memory-resolvent/) | `sequence-matrix-kernels` | `python` | 52-digit Decimal checkpoints + full Volterra residual (`≤ 10⁻¹¹`) | 1.00× | **7.428×** |
| [Exact minimum-cost circulation & node potentials](tasks/mincost-circulation-potentials/) | `graph-combinatorial` | `cpp17 -O3` | Exact `int128` conservation + zero complementary-slackness gap | 1.00× | **7.177×** |
| [Exact minimum cycle mean & potentials](tasks/minimum-cycle-mean-potentials/) | `graph-combinatorial` | `python` | Exact integer cycle + complementary-slackness potentials | 1.00× | **6.206×** |
| [Variable-rigidity biharmonic plate saddle sensitivity](tasks/biharmonic-saddle-sensitivity/) | `linear-algebra-pde` | `python` | Saddle KKT + implicit Jacobian residual (`≤ 10⁻¹⁰`) | 1.00× | **4.902×** |
| [Prime-field recurrence synthesis & forecast](tasks/prime-field-recurrence-forecast/) | `algebra-geometry-coding` | `python` | Minimal monic annihilator + O(10¹⁷) shift invariant | 1.00× | **4.182×** |
| [Capacitated hub assignment & potentials](tasks/capacitated-hub-assignment-potentials/) | `graph-combinatorial` | `python` | Exact integer capacity + zero-gap LP potentials | 1.00× | **3.907×** |
| [2D Complete-Electrode EIT adjoint tomography](tasks/eit-adjoint-tomography/) | `linear-algebra-pde` | `python` | Exact CEM PDE + adjoint KKT gradient (`≤ 10⁻⁸`) | 1.00× | **3.355×** |
| [Multiscale Matérn-3/2 GP log-likelihood](tasks/multiscale-matern-gp-loglik/) | `signal-statistics` | `python` | 106-bit + 56-digit Decimal Kalman oracle (`≤ 2 × 10⁻¹¹`) | 1.00× | **3.111×** |
| [Multi-channel irregular L1 trend filtering](tasks/irregular-weighted-trend-filtering/) | `signal-statistics` | `python` | Fenchel–Rockafellar box-dual gap (`≤ 10⁻⁹ × scale`) | 1.00× | **2.681×** |
| [Asymmetric unbalanced optimal transport](tasks/certified-asymmetric-uot/) | `convex-optimal-transport` | `python` | Fenchel–Rockafellar primal-dual KL gap (`≤ 10⁻¹¹ × scale`) | 1.00× | **2.040×** |

## Contribute a task

Open a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) first (serial review: **1 task per PR**; **≥ 2 non-isomorphic Verified tasks** earn `EndlessAccelBench v1.0` Technical Report **Co-Authorship**):

| Domain track | Verified | Example bottlenecks |
| :--- | ---: | :--- |
| `sequence-matrix-kernels` | 2 | Multichannel block-Toeplitz systems, non-uniform Volterra memory kernels |
| `convex-optimal-transport` | 2 | Strongly coupled factor QPs, implicit KKT differentiation, unbalanced OT |
| `graph-combinatorial` | 3 | Exact min-cost circulation (`cpp17`), parametric cycle means, capacitated matching |
| `linear-algebra-pde` | 2 | Variable-rigidity saddle PDEs, PDE-constrained EIT adjoint tomography |
| `signal-statistics` | 2 | Banded variational trend recovery, multiscale continuous-time GP inference |
| `algebra-geometry-coding` | 1 | Finite-field recurrences, polynomial & lattice algorithms |

```bash
eab new my-task --track linear-algebra-pde --certificate kkt-implicit-residual \
  --provenance "DOI / arXiv / upstream library" --proposer @your-handle
# Fill in baseline.{py,cpp}, tests/task.py (with worked_sample & generate_holdout*), instruction.md, README.md:
eab sync my-task
eab check my-task --require-science
eab redteam my-task --require-science
```

Read [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [attribution & Technical Report details](https://halley-lab.github.io/EndlessAccelBench/contributors/). To build the static website locally without scientific packages: `pip install -e . && eab site --out _site`.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Halley-Lab](https://github.com/Halley-Lab)
