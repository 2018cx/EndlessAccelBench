<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/"><img src="eab/static/mark.svg" width="80" height="80" alt="EndlessAccelBench"></a>
</p>
<h1 align="center">EndlessAccelBench</h1>
<p align="center"><strong>Certified algorithmic acceleration for AI agents</strong></p>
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

**How much faster can an agent make an algorithm while preserving its mathematical guarantees?**
EndlessAccelBench compares models and agent harnesses on a single CPU thread in [Harbor](https://harborframework.com/). Each task starts with a clean, vectorized `baseline.py` at **1.00×**. The agent writes a faster solver. A mathematical certificate checks its answers on hidden cases.

> **Clean baseline → Mathematical certificate + 6 red-team probes → Staging → Verified benchmark → Retirement at saturation**
>
> Only verified tasks count toward the standings. When multiple agents consistently approach the hardware floor, maintainers [retire the task](docs/lifecycle.md) and preserve its results in the archive.

## Quickstart

From a checkout of this repository, install the local referee and run a supplied solver.

```bash
pip install -e ".[science]"
eab ls
eab scores
eab run certified-asymmetric-uot
```

To evaluate an agent, install Harbor and Docker, configure the agent credentials, then export the verified tasks without reference solvers.

```bash
eab export --out _export
harbor run -p _export/tasks -a codex -m openai/gpt-6.3-astra
```

See the [evaluation guide](docs/evaluation.md) to import Harbor jobs or grade JSONL responses with `eab eval`. To time your own implementation, run `eab run certified-asymmetric-uot path/to/solution.py`.

## Controlled blind evaluations

**v0.1 · 5 verified tasks · 4 models · 3 harnesses.** Every run started with the proposer’s baseline and an isolated workspace. All four runs passed every certificate. The fastest single result and the strongest average result came from different runs.

| Model | Harness | Effort | Proximity to S* | Geometric mean | Peak | Limits held |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `gpt-6.3-astra` | Codex | xhigh | **58.0%** | **7.79×** | 30.88× | 0 |
| `gemini-4-carbon` | Antigravity | high | 41.2% | 4.54× | **53.88×** | **1** |
| `claude-opus-5-5` | Claude Code | xhigh | 18.2% | 2.46× | 12.05× | 0 |
| `qwen4-max` | Claude Code | xhigh | 13.7% | 1.88× | 12.98× | 0 |

[Compare every run and task](https://halley-lab.github.io/EndlessAccelBench/#panel-board-matrix) · [Inspect frozen evaluations](evaluations/) · [Inspect arena records](maintainers/records.json)

- **Raw speedup** is the median ratio of baseline time to solution time in paired trials. For stratified workloads, the lowest of the pooled and per-group medians counts.
- **S∗** is the best certified speedup on a task across arena submissions and saved evaluations, starting at 1.00×. A run can raise S\*, so the standings recompute proximity against the current limit.
- **Proximity** averages `100 × min(1, speedup / S*)` over all verified tasks. Missing and failed attempts earn 0%. The **geometric mean** uses a floor of 1.00× per task. The matrix shows raw slowdowns.

## Verified tasks

| Task | Mathematical certificate | Baseline | Best-known limit S* |
| :--- | :--- | ---: | ---: |
| [Decaying causal attention v2](tasks/decaying-causal-attention-v2/) | Maximum absolute operator error ≤ 10⁻⁹ | 1.00× | **53.875×** |
| [Asymmetric unbalanced transport](tasks/certified-asymmetric-uot/) | Fenchel–Rockafellar primal-dual gap | 1.00× | **18.365×** |
| [Near-coincident Sinkhorn divergence v2](tasks/near-coincident-sinkhorn-divergence-v2/) | 49-digit Decimal oracle, relative error ≤ 5 × 10⁻¹² | 1.00× | **10.331×** |
| [High-dimensional discrete transport](tasks/high-dimensional-certified-ot/) | Exact integer marginals and a certified duality gap | 1.00× | **8.041×** |
| [Balanced transport marginal response](tasks/balanced-ot-marginal-response/) | Marginal and implicit KKT tangent residuals | 1.00× | **7.885×** |

<details>
<summary><strong>Inside a Harbor task</strong></summary>

```text
tasks/<task-id>/
├── task.toml                 # Resources, domain, certificate and attribution
├── instruction.md            # Agent contract for /app/solution.py
├── README.md                 # Background, certificate and headroom
├── environment/
│   ├── Dockerfile            # One CPU, no GPU or internet
│   ├── baseline.py           # Locked 1.00× solve(inp)
│   └── public_cases.py       # Public profiler
├── solution/
│   ├── solve.sh              # Harbor oracle entry point
│   └── solution.py           # Optional arena solver, stripped on export
└── tests/
    ├── test.sh               # Harbor reward writer
    ├── evaluate.py           # Sandbox and paired timing
    ├── baseline_ref.py       # Independent copy of the baseline
    └── task.py               # Case generator and certificate
```

</details>

## Contribute a task

We welcome proposals across all six tracks. **Signal recovery and statistics** and **algebra, geometry and coding** are open for their first verified tasks.

| Domain track | Verified | Examples of useful problems |
| :--- | ---: | :--- |
| `sequence-matrix-kernels` | 1 | Structured scans, Toeplitz kernels |
| `convex-optimal-transport` | 2 | Conic optimization, transport duality |
| `graph-combinatorial` | 1 | Network flows, matching |
| `linear-algebra-pde` | 1 | Saddle-point systems, spectral solvers |
| `signal-statistics` | 0 | Compressed sensing, exact inference |
| `algebra-geometry-coding` | 0 | Polynomial algorithms, lattice decoding |

```bash
eab new my-task --track signal-statistics --certificate operator-invariant --proposer @your-handle
# Complete the generated task before running the checks.
eab check my-task --require-science
eab redteam my-task --require-science
```

Read the [proposal rubric](docs/contributing.md) and [Technical Report contributor guidelines](https://halley-lab.github.io/EndlessAccelBench/contributors/). For the website alone, install with `pip install -e .` and build with `eab site --out _site`. The generator uses only the Python standard library.

[MIT License](LICENSE) · [Citation](CITATION.cff) · [Halley-Lab](https://github.com/Halley-Lab)
