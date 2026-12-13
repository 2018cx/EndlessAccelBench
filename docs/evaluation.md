# Evaluating All Models & All Agent Harnesses

EndlessAccelBench separates **Model capability** from **Agent Harness capability** using raw single-thread **Speedup (`×`)** over each task's `1.00×` `baseline.py` and **Proximity to Best-Known Limit (`%`)**.

---

## 1. Metrics (No `log2` Doublings)

For each active task $p \in \mathcal{P}_{\text{active}}$ with locked baseline runtime $T_{\text{base}, p}$ and current best-known verified speedup limit $S^\star_p \ge 1.0$:

- **Task Effective Speedup ($S_p$)**: paired cold-module interleaved median $T_{\text{base}, p} / T_{\text{sol}, p}$ on hidden holdout seeds (or $\min(\text{pooled median}, \min_{g \in \text{TIMING\_GROUPS}} \text{median}_g)$ when stratified groups are defined). Any submission that fails the mathematical certificate `verify()` receives $S_p = 0.0\times$.
- **Proximity to Best-Known Limit (%)**:
  $$\text{Proximity}_p = 100 \times \min\!\left(1.0,\; \frac{S_p}{S^\star_p}\right)$$
  averaged across all active tasks, measuring **which Model or Agent Harness gets closest to the frontier speedup limit**.
- **Benchmark Geometric-Mean Speedup (`×`)**: geometric mean of $\max(1.0, S_p)$ across all active tasks (unattempted or failed tasks receive no speedup credit above `1.00×`).

---

## 2. Agent Track: Native Harbor Container Evaluation

Because every task in `tasks/<id>/` conforms to Harbor `1.0`, you can evaluate any Harbor-supported Agent Harness (`codex`, `claude-code`, `gemini-cli`, `openhands`, `aider`, `terminus-2`, or custom agents) directly:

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
  --save-run evaluations/codex__gpt-6.3-astra.json
```

---

## 3. Model Track: Standardized Minimal Scaffold (`eab export` + `eab eval`)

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
     --save-run evaluations/minimal-scaffold__gpt-6.3-astra.json
   ```

Saved JSON files under `evaluations/` are automatically aggregated into the **Models**, **Agent Harnesses**, and **Model × Harness** leaderboards by `eab scores` and `eab site`.
