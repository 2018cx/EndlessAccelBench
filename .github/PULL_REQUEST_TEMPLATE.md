## New Harbor Task Submission (Max 1 Task per PR)

- [ ] **Single New Harbor Task** (`tasks/<task-id>/`) — linked to a prior Task Proposal Issue: `#___`

*(Note: External `solution/solution.*` solver PRs are closed; all model and harness evaluations run centrally in controlled blind sweeps to prevent reference-answer leakage.)*

## Real-World Provenance & Progressive-Scale Design

<!-- Cite the published paper (DOI/arXiv + equation) or upstream open-source library bottleneck in `metadata.provenance`, summarize the strong 1.00x baseline (`python` or locked `-O3` `cpp17`), progressive `TIMING_GROUPS` scales, worked sample, and mathematical certificate. -->

## Mandatory Pre-PR Checklist

- [ ] Authentic paper/library citation recorded in `task.toml` (`metadata.provenance`) and `README.md`.
- [ ] Auto-verified `worked_sample()` in `tests/task.py` (matching `instruction.md`) + progressive hidden OOD scales (`generate_holdout*`, `0.3 s – 3.0 s` baseline batch; optional `TIMING_GROUPS` when natural structural regimes exist).
- [ ] Baseline pre-checked against an accessible low-cost gatekeeper model (`deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, lightweight `Qwen`, etc.) so routine vectorization/library speedups are already folded into `1.00x` (ready for official Staging Gatekeeper Absorption).
- [ ] Truthful AI / human authorship disclosed (`harness`, `model`, `reasoning_effort`, or `agent = "human"`).
- [ ] Single-thread CPU discipline strictly respected (no `workers=`/OpenMP/pthreads, no GPU/Cython/Numba/I/O, no seed tables).
- [ ] Derived Harbor lock files synchronized via `eab sync <task-id>`.
- [ ] `eab check <task-id> --require-science` passes with `0` failures.
- [ ] `eab redteam <task-id> --require-science` passes all **8/8** adversarial certificate probes.
