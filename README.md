<h1 align="center">EndlessAccelBench</h1>

<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/"><img src="eab/static/mark.svg" width="80" height="80" alt="EndlessAccelBench"></a>
</p>

<p align="center">
  <b>Benchmarking AI agents on single-CPU algorithmic acceleration with exact mathematical verification</b>
</p>

<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/#leaderboards"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-244cb3?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/docs/"><img alt="Docs" src="https://img.shields.io/badge/Docs-105864?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/contributors/"><img alt="Contribute" src="https://img.shields.io/badge/Contribute-f26b35?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml"><img alt="Referee CI" src="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml/badge.svg"></a>
  <a href="https://harborframework.com/"><img alt="Harbor 1.0" src="https://img.shields.io/badge/Harbor-1.0-244cb3"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-193d99"></a>
</p>

## Overview

[EndlessAccelBench](https://halley-lab.github.io/EndlessAccelBench/) evaluates AI models and coding agents on single-CPU algorithmic acceleration. Tasks are drawn from published research papers and open-source scientific libraries, and run inside isolated 1-CPU [Harbor](https://harborframework.com/) containers using either vectorized Python (`NumPy` / `SciPy`) or `C++17` (`-O3`). Given a clean `1.00×` reference implementation, an agent must produce a faster solver whose outputs satisfy an exact mathematical certificate—such as primal-dual optimality gaps, KKT residuals, or algebraic invariants—on unseen multi-scale test inputs.

Before a task enters the benchmark, we screen it with a fast, low-cost model (`deepseek-v4.1-flash`) and fold any routine vectorization or library-level improvements directly into the `1.00×` baseline. Agents are ranked primarily by **Time Saved**, the average percentage of baseline runtime eliminated across the suite (`1 − 1/S` for a speedup of `S×`, mapped directly to Harbor's `[0, 1)` reward), alongside **Solved ≥2×**, the share of tasks accelerated by at least `2×`. Submissions that fail verification or fall below the `1.05×` timing-noise floor receive `0%`.

Rather than remaining static as models improve, EndlessAccelBench rotates tasks through versioned suites. New submissions enter **Staging** for automated certificate red-teaming and blind calibration, advance to the active **Verified** suite once an empirical or theoretical oracle confirms genuine acceleration headroom, and retire once at least three model families save `85%` or more of baseline runtime.

## Leaderboard (`Suite v0.5`)

`Suite v0.5` comprises **12 verified tasks** across six computational domains, evaluated blind in each model's native agent harness on a locked single-thread CPU host:

| Model | Harness | Effort | Time Saved | Solved ≥2× | Geomean |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gpt-6.3-astra` | Codex | `xhigh` | **71.4%** | 10/12 | **4.20×** |
| `gemini-4-neon` | Antigravity | `xhigh` | 70.1% | **11/12** | 3.93× |
| `gemini-4-hydrogen` | Antigravity | `xhigh` | 63.7% | 10/12 | 3.10× |
| `gemini-4-carbon` | Antigravity | `high` | 54.5% | 8/12 | 2.42× |
| `claude-opus-5-5` | Claude Code | `xhigh` | 35.9% | 3/12 | 1.73× |
| `deepseek-v4.1-flash` *(baseline screen)* | Claude Code | `high` | 9.4% | 0/12 | 1.11× |

Explore per-task speedups, harness comparisons, and full task source files on the [live leaderboard](https://halley-lab.github.io/EndlessAccelBench/#leaderboards) and [task explorer](https://halley-lab.github.io/EndlessAccelBench/#tasks), or see the [documentation](https://halley-lab.github.io/EndlessAccelBench/docs/) for evaluation and lifecycle details.

## Quickstart

Install the `eab` package and export the active verified suite in [Harbor](https://harborframework.com/docs) format:

```bash
pip install -e ".[science]"
eab export --out _export
```

Verify container and certificate health with Harbor's `oracle` agent (which runs the `1.00×` baseline without exposing fast reference solutions), or evaluate an agent and model:

```bash
harbor run -p _export/tasks --agent oracle

harbor run -p _export/tasks \
  --agent codex \
  --model openai/gpt-6.3-astra \
  --n-concurrent 4
```

Import a completed Harbor job or inspect tasks and standings locally:

```bash
eab import-harbor jobs/<timestamp> --harness codex --model gpt-6.3-astra --effort xhigh
eab ls
eab scores
```

## Contributing Tasks

We welcome real computational bottlenecks from published research (DOI or arXiv) and open-source scientific software. Task authors provide a clean `1.00×` baseline and an exact mathematical verifier; you do **not** need to supply a fast solution.

Every task promoted to **Verified** carries permanent proposer attribution on the leaderboard. Contributors with **two or more distinct (non-isomorphic) Verified tasks** are invited to co-author the `EndlessAccelBench v1.0` Technical Report.

1. **Propose** — Open a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) to confirm provenance, baseline scope, and certificate design before writing code.
2. **Build** — Scaffold the task with `eab new` (one task per pull request), verify locally with `eab sync`, `eab check --require-science`, and `eab redteam --require-science`, and open a pull request following [CONTRIBUTING.md](CONTRIBUTING.md).
3. **Calibrate** — Maintainers run eight adversarial certificate probes, baseline screening, and blind frontier evaluations before promoting the task from **Staging** to **Verified**. All model evaluations run centrally in blind sweeps so fast solutions never leak into public training data.

## Citation

```bibtex
@software{EndlessAccelBench_2026,
  author = {{Halley-Lab and EndlessAccelBench Contributors}},
  title  = {{EndlessAccelBench: Benchmarking AI Agents on Certified Algorithmic Acceleration}},
  year   = {2026},
  url    = {https://github.com/Halley-Lab/EndlessAccelBench}
}
```
