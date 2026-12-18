<h1 align="center">EndlessAccelBench</h1>

<p align="center">
  <a href="https://halley-lab.github.io/EndlessAccelBench/"><img src="eab/static/mark.svg" width="80" height="80" alt="EndlessAccelBench"></a>
</p>

<p align="center">
  <b>Where working code is the starting line—and algorithmic acceleration has no finish line</b>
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

Static pass/fail coding benchmarks stop the moment an agent produces *any* working implementation, and quickly saturate once frontier models solve the fixed test suite. In scientific computing, optimization, and systems engineering, working code is not `100%`—it is `0%`.

[EndlessAccelBench](https://halley-lab.github.io/EndlessAccelBench/) is designed to remain **endless** along two dimensions:

- **No ceiling on a task** — Every task starts from a clean, working `1.00×` implementation of a real computational bottleneck from published research or open-source software, pre-screened with a fast model (`deepseek-v4.1-flash`) so superficial tweaks score `0%`. Running in isolated single-core [Harbor](https://harborframework.com/) containers, submissions are ranked by **Time Saved** (`1 − 1/S` for an `S×` speedup, mapped directly to Harbor's `[0, 1)` reward, alongside **Solved ≥2×**). Deeper algorithmic discoveries—`2×`, `5×`, `20×`, and beyond—continue earning credit without a pass/fail cap, while exact mathematical certificates (duality gaps, KKT residuals, conservation invariants) enforce correctness on unseen multi-scale inputs.
- **No saturation over time** — Rather than freezing a fixed problem set until it becomes obsolete, EndlessAccelBench operates as a living benchmark. New community bottlenecks enter **Staging** for automated red-teaming and blind calibration, advance to the active **Verified** suite once an empirical or theoretical oracle confirms genuine headroom, and **retire** to the archive once at least three model families eliminate `85%` or more of baseline runtime.

## Leaderboard

Suite **v0.7** covers **8 verified tasks**. Each agent tackles one task per session. We verify the result on unseen inputs and time it against the baseline on one CPU thread.

| Model | Harness | Effort | Time Saved | Solved ≥2× | Geomean |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gpt-6.3-astra` | Codex | `xhigh` | **89.9%** | **8/8** | **12.74×** |
| `gemini-4-neon` | Antigravity | `xhigh` | 86.3% | **8/8** | 8.49× |
| `gemini-4-hydrogen` | Antigravity | `xhigh` | 77.7% | **8/8** | 5.13× |
| `gemini-4-carbon` | Antigravity | `high` | 75.8% | **8/8** | 4.78× |
| `claude-opus-5-5` | Claude Code | `xhigh` | 67.0% | 6/8 | 3.57× |
| `deepseek-v4.1-flash` | Claude Code | `high` | 49.0% | 4/8 | 2.18× |

Explore per-task speedups, harness standings, and full task definitions on the [live leaderboard](https://halley-lab.github.io/EndlessAccelBench/#leaderboards) and [task explorer](https://halley-lab.github.io/EndlessAccelBench/#tasks), or read the [documentation](https://halley-lab.github.io/EndlessAccelBench/docs/) for scoring and lifecycle details.

## Quickstart

Install `eab` and export the active verified tasks in [Harbor](https://harborframework.com/docs) format:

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

An endless benchmark relies on a steady stream of real computational bottlenecks from published research (DOI or arXiv) and open-source scientific software. Task authors provide a clean `1.00×` baseline and an exact mathematical verifier; you do **not** need to supply a fast solution.

Every task promoted to **Verified** carries permanent proposer attribution on the leaderboard. Contributors with **two or more distinct (non-isomorphic) Verified tasks** are invited to co-author the `EndlessAccelBench v1.0` Technical Report.

1. **Propose** — Open a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) to confirm provenance, baseline scope, and certificate design before writing code.
2. **Build** — Scaffold the task with `eab new` (one task per pull request), verify locally with `eab sync`, `eab check --require-science`, and `eab redteam --require-science`, and open a pull request following [CONTRIBUTING.md](CONTRIBUTING.md).
3. **Calibrate** — Maintainers run eight adversarial certificate probes, baseline screening, and blind frontier evaluations before promoting the task from **Staging** to **Verified**. All model evaluations run centrally in blind sweeps so fast solutions never leak into public training data.

## Citation

```bibtex
@software{EndlessAccelBench_2026,
  author = {{Halley-Lab and EndlessAccelBench Contributors}},
  title  = {{EndlessAccelBench: An Ever-Evolving Benchmark for Certified Algorithmic Acceleration}},
  year   = {2026},
  url    = {https://github.com/Halley-Lab/EndlessAccelBench}
}
```
