# Changelog & Versioned Suite History

EndlessAccelBench uses **versioned suite snapshots (`suite_version` in `eab.json`)** alongside **Endless dynamic saturation rotation** so model and harness evaluations remain strictly comparable across benchmark updates. Historical evaluation JSONs from earlier suites are preserved untouched under `evaluations/archive_<version>/`.

## Suite `v0.3` (2026-12-15) — 10 Verified Tasks · Balanced 6/6 Tracks & 5/5 Certificates

### Added
- **3 new cross-domain Harbor tasks** completing exact `2 × 5 = 10` balance across all 5 mathematical certificate classes and 6 domain tracks:
  - `confluent-loewner-kernel-matvec` (`sequence-matrix-kernels` · `arbitrary-precision-oracle`): Near-confluent divided-difference Loewner operator (`|x_i - y_j| ∈ {0} ∪ [2⁻²⁸, 2]`) verified against a 65-digit `Decimal` oracle.
  - `factor-portfolio-kkt-sensitivity` (`convex-optimal-transport` · `kkt-implicit-residual`): Multi-factor box- and equality-constrained convex QP equilibrium plus implicit multi-shock sensitivity Jacobian.
  - `capacitated-hub-assignment-potentials` (`graph-combinatorial` · `exact-lp-slackness`): Exact integer many-to-one capacitated bipartite assignment and zero-gap dual potentials benchmarked against compiled C++ Jonker–Volgenant (`scipy.optimize.linear_sum_assignment`).
- **`eab sync` CLI & tamper-proof file locks**: Enforces synchronization of `tests/evaluate.py`, `environment/public_cases.py`, and `tests/baseline_ref.py`, plus mandatory out-of-distribution `generate_holdout` generators across all 10/10 verified tasks.
- **8-probe adversarial red-team (`eab redteam`)**: Added `per_field_sensitivity` (single-field `10⁻²` corruption across multi-output dictionaries/tuples) and `generator_determinism_and_ood` checks.
- **Sandbox & anti-gaming hardening**: Blocked hidden multi-threading keyword arguments (`workers=`, `n_jobs=`, `num_threads=`, `threads=`), private submodule imports (`scipy._lib`, `numpy._core`), cyclic GC timing jitter, and seed-lookup tables (via unseen randomized OOD canary checks and `EAB_HOLDOUT_SALT` CI salting), plus recorded interquartile round dispersion (`iqr_speedup`).
- **Suite-wide integrity audit**: `eab check` now verifies AST duplicate fingerprints, lifecycle/records ledger integrity, and single-host `suite_version` consistency across `evaluations/*.json`.

## Suite `v0.2` (2026-12-14) — 7 Verified Tasks · Deduplicated Domain Expansion

### Changed
- Removed 3 redundant optimal-transport tasks (`balanced-ot-marginal-response`, `high-dimensional-certified-ot`, `near-coincident-sinkhorn-divergence-v2`; `v0.1` blind sweeps archived in `evaluations/archive_v0.1/`).
- Added 5 non-OT tasks across PDEs, combinatorial graphs, irregular variational signal recovery, exact finite-field algebra, and multiscale GP inference (`biharmonic-saddle-sensitivity`, `minimum-cycle-mean-potentials`, `irregular-weighted-trend-filtering`, `prime-field-recurrence-forecast`, `multiscale-matern-gp-loglik`).

## Suite `v0.1` (2026-12-13) — Initial 5-Task Seed Release

- Initial Harbor 1.0 benchmark framework, reasoning-effort-stratified leaderboards, stationary `Avg speedup` primary metric, and `Log progress to S*` companion metric.
