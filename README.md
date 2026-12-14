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
  <a href="https://halley-lab.github.io/EndlessAccelBench/llms.txt">llms.txt</a>
</p>

Each task gives an AI agent a clean **`1.00×` NumPy/SciPy baseline** inside a single-CPU [Harbor](https://harborframework.com/) container. The agent writes a faster `/app/solution.py`, and a strict **mathematical check** verifies its answers on public and out-of-distribution hidden holdout inputs.

- **Pure algorithmic speedup, not GPU or infra tuning** — Runs on `1 CPU` with no GPU, no multi-threading, and no Cython/Numba. Speedups of `10×–500×+` come from better math and better algorithms, not hardware or distributed-training tricks.
- **Clean `1.00×` baselines, not slow toy loops** — Every baseline is already vectorized Python. Simple loop-unrolling is not enough.
- **Exact math checks, not `np.allclose`** — Answers must satisfy duality gaps, KKT/operator residuals, exact integer certificates, or high-precision references, tested against 6 adversarial probes.
- **Endless rotation** — New tasks calibrate in **Staging** before entering the **Verified** leaderboard, and **Retire** once multiple model families saturate near the hardware floor.

## Quickstart

Install locally to inspect scores or time a solver against any task:

```bash
pip install -e ".[science]"
eab ls
eab scores
eab run certified-asymmetric-uot
```

To evaluate an agent in Harbor (1-CPU air-gapped Docker containers, reference solutions stripped):

```bash
eab export --out _export
harbor run -p _export/tasks -a codex -m openai/gpt-6.3-astra
```

See the [evaluation guide](docs/evaluation.md) to import Harbor jobs (`eab import-harbor`) or grade standalone model outputs (`eab eval`).

## Controlled blind evaluations

**Suite v0.2 · 7 verified tasks · 6/6 domain tracks · 5/5 certificate classes.** Every run started from the `1.00×` baseline in an isolated air-gapped workspace and was graded on the same single-thread evaluation host using paired interleaved cold-module A/B timing across public and hidden OOD holdout instances (`100%` certificate pass rate across all runs; historical `Suite v0.1` JSONs are preserved in [`evaluations/archive_v0.1/`](evaluations/archive_v0.1/)). Each `(model, thinking effort)` configuration is ranked by **Avg speedup**:

| Model | Effort | Harness | Avg speedup | Log progress to S* | Peak | Limits held |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `gpt-6.3-astra` | `xhigh` | Codex | **81.04×** | **95.2%** | **545.84×** | **5** |
| `gpt-6.3-astra` | `medium` | Codex | 34.20× | 75.4% | 154.20× | 0 |
| `gemini-4-neon` | `high` | Antigravity | 28.76× | 74.3% | 170.57× | 0 |

[See per-task matrix](https://halley-lab.github.io/EndlessAccelBench/#panel-board-matrix) · [Frozen evaluation JSONs](evaluations/) · [All-time records](maintainers/records.json)

**How to read the numbers:**
- **Avg speedup (`×`, primary rank)** — Geometric-mean speedup over the `1.00×` baseline across all verified tasks (failed or missing tasks count as `1.00×`). Stationary: unaffected when future runs push `S*` higher.
- **`S*` (current record)** — Fastest verified speedup on that task across blind runs and arena submissions.
- **Log progress to `S*` (`%`)** — Average of `100 × max(0, min(1, ln(S) / ln(S*)))` across verified tasks (`≤ 1.00×` strictly scores `0%`; matching `S*` scores `100%`).

## Verified tasks (`Suite v0.2`)

| Task | Track | Math check | Baseline | Current record S* |
| :--- | :--- | :--- | ---: | ---: |
| [Multiscale Matérn-3/2 GP log-likelihood](tasks/multiscale-matern-gp-loglik/) | `signal-statistics` | 60-digit Decimal Kalman oracle, rel. error ≤ 2 × 10⁻¹¹ | 1.00× | **545.843×** |
| [Irregular weighted L1 trend filtering](tasks/irregular-weighted-trend-filtering/) | `signal-statistics` | Fenchel–Rockafellar box-dual gap ≤ 10⁻⁹ × scale | 1.00× | **245.488×** |
| [Biharmonic clamped-plate saddle sensitivity](tasks/biharmonic-saddle-sensitivity/) | `linear-algebra-pde` | Saddle KKT + implicit Jacobian residual ≤ 10⁻¹⁰ | 1.00× | **154.389×** |
| [Prime-field recurrence synthesis & forecast](tasks/prime-field-recurrence-forecast/) | `algebra-geometry-coding` | Minimal monic annihilator + O(10¹⁷) shift invariant | 1.00× | **92.050×** |
| [Decaying causal attention v2](tasks/decaying-causal-attention-v2/) | `sequence-matrix-kernels` | Max operator error ≤ 10⁻⁹ | 1.00× | **52.510×** |
| [Exact minimum cycle mean & potentials](tasks/minimum-cycle-mean-potentials/) | `graph-combinatorial` | Exact integer cycle + complementary-slackness potentials | 1.00× | **40.295×** |
| [Asymmetric unbalanced transport](tasks/certified-asymmetric-uot/) | `convex-optimal-transport` | Fenchel–Rockafellar primal-dual KL gap ≤ 10⁻¹¹ × scale | 1.00× | **18.365×** |

## Contribute a task

`eab new` generates the Harbor container scaffold automatically — you mainly fill in **3 files** (`environment/baseline.py`, `tests/task.py`, and `README.md` / `instruction.md`). All 6 domain tracks are seeded in `Suite v0.2`, and novel non-duplicate bottlenecks are welcome across every track:

| Domain track | Verified | Example bottlenecks |
| :--- | ---: | :--- |
| `sequence-matrix-kernels` | 1 | Structured scans, Toeplitz / Hankel operators |
| `convex-optimal-transport` | 1 | Conic solvers, transport duality |
| `graph-combinatorial` | 1 | Network flows, combinatorial optimization |
| `linear-algebra-pde` | 1 | Saddle-point systems, spectral / PDE solvers |
| `signal-statistics` | 2 | Non-uniform variational recovery, exact state-space inference |
| `algebra-geometry-coding` | 1 | Finite-field recurrences, polynomial & lattice algorithms |

```bash
eab new my-task --track algebra-geometry-coding --certificate operator-invariant --proposer @your-handle
# Fill in baseline.py, task.py, instruction.md and README.md, then check locally:
cp tasks/my-task/environment/baseline.py tasks/my-task/tests/baseline_ref.py
eab check my-task --require-science
eab redteam my-task --require-science
```

Read the [contributing guide](docs/contributing.md) and [attribution & Technical Report details](https://halley-lab.github.io/EndlessAccelBench/contributors/). To build the static website locally without scientific packages: `pip install -e . && eab site --out _site`.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Halley-Lab](https://github.com/Halley-Lab)
