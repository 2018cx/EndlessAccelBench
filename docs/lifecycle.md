# Endless Dynamic Lifecycle: Retiring Saturated Tasks

Static code-optimization benchmarks inevitably saturate once frontier models memorize standard speedups or push tasks down to bare C/BLAS call overhead.

EndlessAccelBench prevents benchmark saturation through **dynamic lifecycle rotation** tracked transparently in `maintainers/lifecycle.json`:

1. **`active` (Active Benchmark)**:
   - Newly admitted Harbor tasks that pass all TBS quality, security, baseline-window (`25 ms – 10 s`), and mathematical certificate gates start in `active`.
   - Only `active` tasks are exported by `eab export` and counted in the **Models** and **Agent Harnesses** leaderboards.
2. **`retired` (Saturated Archive)**:
   - When multiple frontier models/agents consistently approach the single-thread hardware/BLAS physical floor on a task—leaving negligible remaining algorithmic headroom—maintainers retire it from the active benchmark:
     ```bash
     eab retire <task-id> \
       --reviewer @jweihe \
       --reason "Saturated near single-thread BLAS physical floor (~5 ms); superseded by harder multi-scale v2." \
       --superseded-by <task-id-v2>
     ```
   - Retired tasks are immediately excluded from `eab export` and active leaderboard rankings, while remaining browsable in the website's **Retired / Saturated Archive** for full reproducibility of earlier technical-report snapshots.
3. **`void` (Invalidated)**:
   - Tasks found to have a certificate loophole or unintended baseline defect are removed completely via `eab void`.
