# Task lifecycle, suite versions, and retirement

EndlessAccelBench combines **Endless dynamic rotation** with **versioned suite snapshots (`Suite v0.1`, `v0.2`, ..., `v0.5`)** so historical model evaluations stay comparable when tasks rotate. All admission, promotion, and retirement rulings live in `maintainers/lifecycle.json`.

## Staging pool & Gatekeeper Absorption

A merged task without a maintainer ruling enters **Staging**. Reviewers run the eight adversarial certificate probes (`eab redteam`), verify `worked_sample()` and out-of-distribution `generate_holdout` scaling, and run the canonical blind gatekeeper (`deepseek-v4.1-flash`) plus frontier blind calibration:
- Any routine vectorization or library speedup (`> 1.15×`) found by the gatekeeper is absorbed directly into the official `1.00×` baseline before promotion.
- Tasks that are **already saturated on arrival** (`≥ 3` frontier model families reaching `≥ 85%` Time Saved on first blind sweep) are not promoted to `Verified`.
- **`Reference Oracle` (`Empirical Oracle` / `Theoretical Oracle`) & `0%` frontier tasks**: Every Verified task is backed by a **Reference Oracle** proving real single-core headroom above `1.00×`—either an **Empirical Oracle** (captured off-repo from Staging frontier blind runs or an optional private proposer solver, while public `solution/solve.sh` remains a zero-leakage certificate **Smoke Oracle**) or, when all current frontier models score `0%`, a **Theoretical Oracle** in `README.md` (`## Baseline & Algorithmic Headroom`) establishing known asymptotic/structural headroom beyond a bare BLAS hardware wall. Use `eab ls --staging` to inspect the queue.

## Verified benchmark (`Suite v0.5`)

Maintainers use `eab verify` to admit a calibrated task and assign Tier 1, 2, or 3. Verified tasks have status `active`. Only active tasks count toward current `Time Saved (%)` and `Solved ≥2×` rankings and appear in the default `eab export` release. When the active task set or baseline calibration changes, `suite_version` in `eab.json` advances (`v0.1` → `v0.2` → `v0.3` → `v0.4` → `v0.5`) and prior suite evaluations are preserved in `evaluations/archive_<version>/` so saved reports always record which exact task suite and hardware host they were scored on.

## Quantitative saturation retirement

Rather than retiring tasks subjectively, `eab.json` codifies an auditable retirement rule (`retirement_policy`): a task becomes eligible for retirement once **at least 3 distinct model families** eliminate **≥ 85% of baseline CPU runtime (`Time Saved ≥ 85%`, i.e. `≥ 6.67×` over the gatekeeper baseline)** and **60 days** pass with no new submission improving `S*` by **≥ 1.10×**. Retired tasks remain preserved in the archive (`eab ls --retired` / `eab export --include-retired --out _archive`).

```bash
eab retire <task-id> \
  --reviewer @jweihe \
  --reason "Saturated near the single-thread floor (>=3 model families >=85% Time Saved, 60d plateau)." \
  --superseded-by <task-id-v2>
```

## Invalidation

A certificate loophole or baseline defect can invalidate a task. Maintainers use `eab void` to remove it from rankings, exports, and the task explorer.
