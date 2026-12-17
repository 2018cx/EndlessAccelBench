# Evaluating models and agent harnesses

You can evaluate a full coding agent in Harbor (`1 CPU` Docker container) or test a model directly through the minimal scaffold. Both routes time the candidate against the gatekeeper-tightened `1.00×` `baseline.{py,cpp}` on one CPU thread.

## 1. How scoring works

- **Raw speedup (×)** — How many times faster `solution.{py,cpp}` runs than the locked `1.00×` `baseline.{py,cpp}` (median ratio across paired interleaved A/B trials on out-of-distribution hidden holdout inputs, with cyclic GC isolated between batches and interquartile dispersion `iqr_speedup` recorded). Tasks span progressive data scales (`4–12` public and larger hidden OOD cases, typically `6` each, where larger scales dominate batch runtime so small-$N$ startup overhead does not cap asymptotic gains). When a task defines distinct structural/physical `TIMING_GROUPS`, the slowest regime median counts (`min(pooled, *regimes)`). Every public, hidden OOD, and automatic live `os.urandom` canary instance must pass the math certificate (`0.00×` on any failure).
- **Time saved (%, primary rank)** — Stationary `[0%, 100%)` mean CPU runtime fraction eliminated across all verified tasks in the active suite (`Suite v0.5`): `s_i = 100 × (1 − 1 / S_i) = 100 × (T_base − T_sol) / T_base` when the mathematical certificate passes and `S_i ≥ 1.05×`, and `0.0%` on any failed certificate, timeout, or timing-noise fluctuation (`S_i < 1.05×`). Because `1.00×` baselines absorb all routine optimizations found by the cheap gatekeeper model (`deepseek-v4.1-flash`), cheap models score near `0%`, `2×` earns `50.0%`, `4×` earns `75.0%`, `5×` earns `80.0%`, and `10×` earns `90.0%`. Equivalently, `1 − 1/S` equals both Amdahl's Law harmonic-mean runtime reduction and the scale-free integral `∫₁^∞ 𝕀[S ≥ τ] τ⁻² dτ` of binary pass-rate thresholds — stationary (adding new models never alters prior models' scores), bounded against single-task `100×` outliers, and strictly monotonic for endless acceleration.
- **Solved ≥2× (binary milestone pass rate)** — Count and percentage (`k / N`) of verified tasks passing the exact mathematical certificate with at least `2.0×` speedup over the gatekeeper-tightened `1.00×` baseline.
- **Geomean speedup (×) & Current record (S*)** — Geometric mean of `max(1.00, speedup)` across verified tasks for systems/HPC reference, alongside the all-time fastest verified speedup `S*` on each task across blind sweeps and open-arena records.

**Hardware & thinking-effort discipline:**
- All models in a controlled sweep should be timed on the **same locked single-thread CPU host** (recorded automatically in each report's `environment` metadata) so BLAS/SIMD microarchitecture differences do not skew comparisons.
- Because higher thinking budgets (`low` → `medium` → `high` → `xhigh` / `max`) spend far more compute and find deeper algorithms, the **Models** and **All-Time Records** boards treat each `(model, reasoning_effort)` configuration as its own row, with a toggle to collapse to the best effort tier per base model.

## 2. Evaluate an agent with Harbor

Export the verified tasks (public `solution/solve.sh` acts as a zero-leakage certificate **Smoke Oracle**, while fast **Reference Oracles** stay archived off-repo), run your agent in Harbor, and import the rewards:

```bash
eab export --out _export
harbor run -p _export/tasks -a codex -m openai/gpt-6.3-astra

eab import-harbor jobs/<timestamp> \
  --harness codex \
  --model gpt-6.3-astra \
  --effort xhigh \
  --save-run evaluations/codex__gpt-6.3-astra__xhigh.json
```

## 3. Evaluate a model directly (minimal scaffold)

To test a model's raw single-shot or API responses without an external agent harness:

```bash
eab export --out _export

# Collect {"id": "<task-id>", "code": "def solve(inp): ..."} lines into attempts.jsonl, then grade:
eab eval attempts.jsonl \
  --release _export \
  --model gpt-6.3-astra \
  --harness minimal-scaffold \
  --effort xhigh \
  --save-run evaluations/minimal-scaffold__gpt-6.3-astra__xhigh.json
```

Saved reports under `evaluations/` automatically appear in `eab scores` and `eab site`.
