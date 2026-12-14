# Task lifecycle and retirement

EndlessAccelBench keeps results comparable by recording admission, promotion and retirement decisions in `maintainers/lifecycle.json`. The task explorer shows three pools.

## Staging pool

A merged task without a maintainer ruling enters **Staging**. Reviewers run the six certificate probes and calibrate difficulty with multiple agents. Use `eab ls --staging` to inspect the queue.

## Verified benchmark

Maintainers use `eab verify` to admit a calibrated task and assign Tier 1, 2 or 3. Verified tasks have status `active`. Only these tasks count toward current rankings and appear in the default `eab export` release.

## Dynamic saturation retirement

Once multiple agents consistently approach the single-thread hardware or BLAS floor, maintainers can retire a task and link a harder successor. The archive preserves its contract and previous results. Use `eab ls --retired` to inspect it or `eab export --include-retired --out _archive` to include it in an export.

```bash
eab retire <task-id> \
  --reviewer @jweihe \
  --reason "Saturated near the single-thread BLAS floor." \
  --superseded-by <task-id-v2>
```

## Invalidation

A certificate loophole or baseline defect can invalidate a task. Maintainers use `eab void` to remove it from rankings, exports and the task explorer.
