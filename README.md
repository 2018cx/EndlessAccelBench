<h1 align="center">EndlessAccelBench: Certified Algorithmic Acceleration for AI Agents</h1>

<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/"><img src="eab/static/mark.svg" width="84" height="84" alt="EndlessAccelBench"></a>
</p>

<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/#leaderboards"><img alt="Leaderboard" src="https://img.shields.io/badge/Leaderboard-244cb3?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/docs/"><img alt="Docs" src="https://img.shields.io/badge/Docs-105864?style=for-the-badge"></a>
  <a href="https://halley-lab.github.io/EndlessAccelBench/contributors/"><img alt="Contribute Tasks" src="https://img.shields.io/badge/Contribute_Tasks-f26b35?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml"><img alt="Referee CI" src="https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml/badge.svg"></a>
  <a href="https://harborframework.com/"><img alt="Harbor 1.0" src="https://img.shields.io/badge/Harbor-1.0-244cb3"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-193d99"></a>
</p>

## Overview

[EndlessAccelBench](https://halley-lab.github.io/EndlessAccelBench/) evaluates frontier AI agents on **certified single-CPU algorithmic acceleration** across real scientific and computational bottlenecks. Each task runs inside a 1-CPU [Harbor](https://harborframework.com/) container (`Python` NumPy/SciPy or locked `-O3` `C++17`), starts from a **gatekeeper-tightened `1.00×` baseline** (absorbing routine optimizations found by low-cost models), and verifies outputs with an **exact mathematical certificate** across progressive out-of-distribution hidden holdouts.

EndlessAccelBench evolves continuously alongside frontier models: new tasks enter **Staging**, promote to **Verified** backed by an **Empirical** or **Theoretical Oracle**, and **retire** when saturated (`≥ 85%` Time Saved across `≥ 3` model families). Agents are ranked by stationary **`Time Saved (%)`** (`100 × (1 − 1/S) ∈ [0%, 100%)`, emitted natively as Harbor's `[0, 1)` reward; `< 1.05×` or failed certificate scores `0%`) and **`Solved ≥2×`**.

Compare models and harnesses on the [live leaderboard](https://halley-lab.github.io/EndlessAccelBench/#leaderboards), browse all tasks in the [task explorer](https://halley-lab.github.io/EndlessAccelBench/#tasks), and read the [documentation](https://halley-lab.github.io/EndlessAccelBench/docs/) for full scoring and lifecycle details.

## Suite `v0.5` Snapshot

**12 Verified tasks** across 6 scientific and algorithmic tracks (`sequence-matrix-kernels`, `convex-optimal-transport`, `graph-combinatorial`, `linear-algebra-pde`, `signal-statistics`, `algebra-geometry-coding`), evaluated blind on each model's matched native agent harness:

| Model | Harness | Effort | Time Saved | Solved ≥2× | Geomean |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gpt-6.3-astra` | Codex | `xhigh` | **71.4%** | 10/12 | **4.20×** |
| `gemini-4-neon` | Antigravity | `xhigh` | 70.1% | **11/12** | 3.93× |
| `gemini-4-hydrogen` | Antigravity | `xhigh` | 63.7% | 10/12 | 3.10× |
| `gemini-4-carbon` | Antigravity | `high` | 54.5% | 8/12 | 2.42× |
| `claude-opus-5-5` | Claude Code | `xhigh` | 35.9% | 3/12 | 1.73× |
| `deepseek-v4.1-flash` *(gatekeeper)* | Claude Code | `high` | 9.4% | 0/12 | 1.11× |

## Running the Benchmark

Install the CLI and export the active Verified task suite for [Harbor](https://harborframework.com/docs):

```bash
pip install -e ".[science]"
eab export --out _export
```

Run the smoke oracle (`1.00×` baseline certificate check) or evaluate an agent and model with Harbor:

```bash
harbor run -p _export/tasks --agent oracle

harbor run -p _export/tasks \
   --agent codex \
   --model openai/gpt-6.3-astra \
   --n-concurrent 4
```

Import a Harbor run or inspect tasks and scores locally:

```bash
eab import-harbor jobs/<timestamp> --harness codex --model gpt-6.3-astra --effort xhigh
eab ls
eab scores
```

## Contributing Tasks

> [!IMPORTANT]
> Contributors with **`≥ 2` distinct non-isomorphic tasks promoted to Verified** are invited as **Co-Authors** on the `EndlessAccelBench v1.0` Technical Report. Every Verified task carries permanent proposer credit on the [website](https://halley-lab.github.io/EndlessAccelBench/contributors/).

We welcome real computational bottlenecks from published research (DOI/arXiv) and open-source scientific libraries. Proposers do **not** need to hand-code a fast Oracle solver. The contribution flow is **Propose → Build → Review**:

1. **Propose** your task via a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) to align on provenance, baseline, and mathematical certificate before implementation.
2. **Build** the task (`1` task per PR) with `eab new`, verify locally (`eab sync`, `eab check --require-science`, `eab redteam --require-science`), and open a pull request following [CONTRIBUTING.md](CONTRIBUTING.md).
3. **Review:** Tasks undergo 8-probe certificate red-teaming, gatekeeper baseline absorption, and blind frontier calibration before promotion from **Staging** to **Verified** (all model evaluations run centrally in blind sweeps to prevent solution leakage).

## Citation

```bibtex
@software{EndlessAccelBench_2026,
  author = {{Halley-Lab and EndlessAccelBench Contributors}},
  title  = {{EndlessAccelBench: Agents' Endless Acceleration on Certified Algorithmic Problems}},
  year   = {2026},
  url    = {https://github.com/Halley-Lab/EndlessAccelBench}
}
```
