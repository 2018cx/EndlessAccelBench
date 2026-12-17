# Task lifecycle, suite versions, and retirement

EndlessAccelBench pairs **continuous task rotation** with **versioned suite releases (`Suite v0.1` through `Suite v0.5`)** so published evaluations remain reproducible as older tasks saturate and new tasks enter. All lifecycle rulings are recorded in `maintainers/lifecycle.json`.

## Staging and baseline calibration

Newly merged tasks enter **Staging** prior to leaderboard admission. During Staging review, maintainers run the eight adversarial certificate probes (`eab redteam`), check `worked_sample()` and out-of-distribution `generate_holdout` scaling, and execute blind runs with both the baseline screening model (`deepseek-v4.1-flash`) and frontier agents:
- Any routine vectorization or library speedup (`> 1.15×`) found by `deepseek-v4.1-flash` is folded into the official `1.00×` baseline before promotion.
- Tasks that are already saturated on initial blind evaluation (`≥ 3` model families achieving `≥ 85%` Time Saved) are not promoted to `Verified`.
- **Reference Oracles (`Empirical Oracle` or `Theoretical Oracle`)**: Every task promoted to **Verified** has confirmed single-CPU headroom above `1.00×`—either an off-repo **Empirical Oracle** from blind calibration (or an optional private proposer solver, while public `solution/solve.sh` runs the `1.00×` baseline as a **Smoke Oracle**), or, for difficult tasks where all current frontier models score `0%`, a **Theoretical Oracle** in `README.md` (`## Baseline & Algorithmic Headroom`) documenting known asymptotic or structural headroom beyond an irreducible BLAS floor. Use `eab ls --staging` to inspect candidate tasks.

## Verified suite (`Suite v0.5`)

Maintainers run `eab verify` to promote a calibrated task and assign its difficulty tier (`tier-1`, `tier-2`, or `tier-3`). Only active Verified tasks count toward `Time Saved (%)` and `Solved ≥2×` standings and appear in default `eab export` releases. Whenever the active task set or baseline calibration changes, `suite_version` in `eab.json` increments (`v0.1` → `v0.5`) and earlier evaluation files move to `evaluations/archive_<version>/`, preserving exact suite and host provenance.

## Saturation retirement

`eab.json` defines an explicit, auditable retirement rule (`retirement_policy`): an active task becomes eligible for retirement once **at least 3 distinct model families** eliminate **85% or more of baseline runtime (`Time Saved ≥ 85%`, equivalent to `≥ 6.67×`)** and **60 days** elapse without any submission improving `S*` by at least **`1.10×`**. Retired tasks remain accessible in the repository archive (`eab ls --retired` and `eab export --include-retired --out _archive`).

```bash
eab retire <task-id> \
  --reviewer @jweihe \
  --reason "Saturated across >=3 model families (>=85% Time Saved, 60-day plateau)." \
  --superseded-by <task-id-v2>
```

## Invalidation

If a certificate flaw or baseline defect is discovered after release, maintainers run `eab void` to withdraw the task from active rankings, exports, and the task explorer.
