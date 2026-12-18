# EndlessAccelBench

[Leaderboard](https://halley-lab.github.io/EndlessAccelBench/#leaderboards) · [Tasks](https://halley-lab.github.io/EndlessAccelBench/#tasks) · [Quickstart](#quickstart) · [Documentation](https://halley-lab.github.io/EndlessAccelBench/docs/) · [Contribute](CONTRIBUTING.md)

**How much faster can an AI agent make a working algorithm?**

EndlessAccelBench challenges agents to speed up computations from research papers and open-source software. Each agent gets a working baseline and can redesign the algorithm. We check correctness with mathematical certificates on unseen inputs and measure speed on a single CPU thread.

Agents earn credit for the fraction of runtime they save. A 2× speedup earns 50%, a 10× speedup earns 90%, and faster solutions keep earning more. As tasks [reach saturation](docs/lifecycle.md), new challenges from the community take their place.

## Leaderboard

All six agents passed every correctness check across the eight tasks in [v0.7](CHANGELOG.md). Their average time savings ranged from **49.0% to 89.9%**.

| Model | Harness | Effort | Time Saved | Solved ≥2× | Geomean |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `gpt-6.3-astra` | Codex | `xhigh` | **89.9%** | **8/8** | **12.74×** |
| `gemini-4-neon` | Antigravity | `xhigh` | 86.3% | **8/8** | 8.49× |
| `gemini-4-hydrogen` | Antigravity | `xhigh` | 77.7% | **8/8** | 5.13× |
| `gemini-4-carbon` | Antigravity | `high` | 75.8% | **8/8** | 4.78× |
| `claude-opus-5-5` | Claude Code | `xhigh` | 67.0% | 6/8 | 3.57× |
| `deepseek-v4.1-flash` | Claude Code | `high` | 49.0% | 4/8 | 2.18× |

Each agent worked on one task per session. **Solved ≥2×** counts tasks where the agent cut runtime by at least half.

[Scoring details](docs/evaluation.md) · [Raw results](evaluations/)

## Quickstart

From the repository root, install `eab` and export the verified tasks in [Harbor](https://harborframework.com/docs) format.

```bash
pip install -e ".[science]"
eab export --out _export
```

Run the baseline to check the containers and verifiers.

```bash
harbor run -p _export/tasks --agent oracle
```

<details>
<summary>Evaluate an agent and inspect the results</summary>

```bash
harbor run -p _export/tasks \
  --agent codex \
  --model openai/gpt-6.3-astra \
  --n-concurrent 4
```

Replace `<timestamp>` with the directory name of the completed Harbor job.

```bash
eab import-harbor "jobs/<timestamp>" --harness codex --model gpt-6.3-astra --effort xhigh
eab ls
eab scores
```

</details>

## Contribute a task

Found a slow step in a paper or an open-source project? [Propose a task](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) with a working baseline and a way to verify the result. You can leave the faster algorithm for agents to discover.

We credit every verified task on the leaderboard. Contributors of two or more distinct, non-isomorphic verified tasks are invited to co-author the v1.0 technical report.

[Contribution guide](CONTRIBUTING.md) · [Contributors](https://halley-lab.github.io/EndlessAccelBench/contributors/) · [CI](https://github.com/Halley-Lab/EndlessAccelBench/actions/workflows/referee.yml) · [MIT license](LICENSE)

## Citation

```bibtex
@software{EndlessAccelBench_2026,
  author = {{Halley-Lab and EndlessAccelBench Contributors}},
  title  = {{EndlessAccelBench: An Ever-Evolving Benchmark for Certified Algorithmic Acceleration}},
  year   = {2026},
  url    = {https://github.com/Halley-Lab/EndlessAccelBench}
}
```
