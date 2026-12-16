# Changelog & Versioned Suite History

EndlessAccelBench uses **versioned suite snapshots (`suite_version` in `eab.json`)** alongside **Endless dynamic saturation rotation** so model and harness evaluations remain strictly comparable across benchmark updates. Historical evaluation JSONs from earlier suites are preserved untouched under `evaluations/archive_<version>/`.

## Suite `v0.4` (2026-12-15) — Strong-Baseline & Timer-Jitter Recalibration

### Added
- **Expanded `Suite v0.4` official-native-harness blind evaluations (7 configurations across 6 base models & 3 first-party agent harnesses)**: Paired every evaluated model with its best-matched official native coding agent harness on the same single-thread evaluation host — `OpenAI Codex` (`gpt-6.3-astra` at `xhigh` `59.68×` and `medium` `49.25×`), `Antigravity` (`gemini-4-neon (xhigh)` `42.89×` setting two new `S*` records at `183.42×` and `100.57×`, `gemini-4-carbon (high)` `25.49×`, and `gemini-4-hydrogen (xhigh)` `24.13×`), and `Gemini CLI` (`gemini-3.1-flash-lite (high)` `1.42×` / peak `30.33×` and `gemini-3.5-flash-lite (high)` `1.12×` / `10/10` valid) — removing zero-tool single-shot `minimal-scaffold` runs from the main agent leaderboard.

### Changed
- **Eliminated baseline anti-patterns & sub-millisecond timer jitter across 6 tasks** (archiving `Suite v0.3` blind evaluations in `evaluations/archive_v0.3/`):
  - `confluent-loewner-kernel-matvec`: Replaced the globally smooth entire exponential-trigonometric transfer function (which admitted a `1.13 ms` global rank-34 polynomial shortcut) with a near-singular **Kramers–Kronig logarithmic-arctangent dispersion** kernel (`η_m ∈ [0.02, 0.055]`), requiring true 1D hierarchical/multipole far-field separation plus cancellation-free near-field evaluation.
  - `factor-portfolio-kkt-sensitivity`: Upgraded `baseline.py` from `O(N³)` dense LAPACK Cholesky to a strictly matrix-free `O(N K)` symmetrically diagonal-scaled batched Conjugate Gradient Primal-Dual Interior-Point solver (`N = 3400–3760, K = 56, P = 20`).
  - `capacitated-hub-assignment-potentials`: Replaced `np.repeat(W, cap)` `N × N` bipartite expansion in `baseline.py` with a compact `(N, M)` Successive Shortest Path solver directly on the `M`-hub exchange graph (`M = 30–42`).
  - `multiscale-matern-gp-loglik`: Upgraded `baseline.py` from `O(N³)` dense double-double Cholesky to an `O(N M²)` 106-bit double-double continuous-time CAR(2) state-space Kalman filter (`N = 560–640, M = 4`).
  - `irregular-weighted-trend-filtering`: Upgraded `baseline.py` to vectorized multi-channel **Jacobi diagonal-preconditioned** adaptive-restart Dual FISTA across `C = 4–6` heteroscedastic channels.
  - `biharmonic-saddle-sensitivity`: Rebalanced 2D plate dimensions (`94 × 90` / `98 × 94`) against patch/constraint/sensitivity ranks (`r = 13, m = 8, p = 10`) so fast spectral Schur solvers operate well above Python module-invocation noise (`> 15 ms` per batch).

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
