# Evaluating models and agent harnesses

Run an agent in Harbor or submit model responses directly through the minimal scaffold. Both routes time a candidate against the proposer's locked `baseline.py` on one CPU thread.

## 1. Metrics

- **Raw speedup (×)** is the median ratio of baseline time to solution time over interleaved cold-module trials on hidden cases. For stratified tasks, the smallest of the pooled and individual timing-group medians determines the result. A failed mathematical certificate earns 0.00×.
- **Best-known limit (S*)** is the maximum of 1.00× and all certified arena and saved evaluation results on that task. A later run can raise this limit.
- **Proximity to best-known limit (%)** is `100 × min(1, speedup / S*)` averaged over all verified tasks. Missing and failed attempts receive 0%.
- **Geometric-mean speedup (×)** uses `max(1, speedup)` on each verified task. Missing and failed attempts count as 1.00×.
- **Limits held** counts verified tasks where an entry matches S* above 1.00×. Ties count for each holder.

The controlled blind Models board ranks each `(model, reasoning_effort)` configuration as a separate entry using its best certified saved result per task across harnesses, with a toggle to collapse to the best effort tier per base model. The Agent Harnesses board ranks each harness by its best certified result per task and discloses the contributing model and effort configurations. The matrix displays individual runs, including slowdowns. The all-time arena also includes maintained solution records segmented by `(harness, model, reasoning_effort)`. Rankings use proximity, then geometric-mean speedup, limits held and peak speedup.

## 2. Agent track with Harbor

Install Harbor separately and configure your agent credentials. From the repository root, export the active tasks, run the agent in Docker and import the resulting job. Replace `<timestamp>` with the job directory name.

```bash
# Export an active-only, oracle-stripped Harbor task suite
eab export --out _export

# Run any Agent Harness + Model inside air-gapped 1-CPU Docker containers via Harbor
harbor run -p _export/tasks -a codex -m openai/gpt-6.3-astra

# Import Harbor trial rewards (/logs/verifier/reward.json) into EndlessAccelBench
eab import-harbor jobs/<timestamp> \
  --harness codex \
  --model gpt-6.3-astra \
  --effort xhigh \
  --save-run evaluations/codex__gpt-6.3-astra__xhigh.json
```

---

## 3. Model track with the minimal scaffold

To compare base or reasoning models apples-to-apples without heavy agentic tooling:

1. Export prompts for all active tasks (optionally filtered by model knowledge cutoff `--after YYYY-MM-DD`):
   ```bash
   eab export --out _export --after 2026-01-01
   ```
2. Query your model on `_export/prompts.jsonl` and collect responses into `attempts.jsonl`:
   ```json
   {"id": "certified-asymmetric-uot", "code": "import numpy as np\n\ndef solve(inp):\n    ..."}
   ```
3. Grade in the isolated single-thread AST sandbox:
   ```bash
   eab eval attempts.jsonl \
     --release _export \
     --model gpt-6.3-astra \
     --harness minimal-scaffold \
     --effort xhigh \
     --save-run evaluations/minimal-scaffold__gpt-6.3-astra__xhigh.json
   ```

Saved JSON files under `evaluations/` are automatically aggregated into the **Models**, **Agent Harnesses**, and **Model × Harness** leaderboards by `eab scores` and `eab site`.
