# Task lifecycle, suite versions, and retirement

EndlessAccelBench combines **Endless dynamic rotation** with **versioned suite snapshots (`Suite v0.1`, `v0.2`, ...)** so historical model evaluations stay comparable when tasks rotate. All admission, promotion, and retirement rulings live in `maintainers/lifecycle.json`.

## Staging pool

A merged task without a maintainer ruling enters **Staging**. Reviewers run the eight adversarial certificate probes (`eab redteam`), verify that out-of-distribution `generate_holdout` instances block fixed-step or fixed-shape overfitting, and calibrate baseline timing. Use `eab ls --staging` to inspect the queue.

## Verified benchmark (`Suite v0.4`)

Maintainers use `eab verify` to admit a calibrated task and assign Tier 1, 2, or 3. Verified tasks have status `active`. Only active tasks count toward current rankings and appear in the default `eab export` release. When the active task set or baseline calibration changes, `suite_version` in `eab.json` advances (`v0.1` → `v0.2` → `v0.3` → `v0.4`) and prior suite evaluations are preserved in `evaluations/archive_<version>/` so saved reports always record which exact task suite and hardware host they were scored on.

## Quantitative saturation retirement

Rather than retiring tasks subjectively, `eab.json` codifies an auditable retirement rule (`retirement_policy`): a task becomes eligible for retirement once **at least 3 distinct model families** reach **≥ 85% log-scale progress toward S*** and **60 days** pass with no new submission improving `S*` by **≥ 1.10×**. Retired tasks remain preserved in the archive (`eab ls --retired` / `eab export --include-retired --out _archive`).

```bash
eab retire <task-id> \
  --reviewer @jweihe \
  --reason "Saturated near the single-thread BLAS floor (>=3 model families >=85% log-progress, 60d plateau)." \
  --superseded-by <task-id-v2>
```

## Invalidation

A certificate loophole or baseline defect can invalidate a task. Maintainers use `eab void` to remove it from rankings, exports, and the task explorer.
