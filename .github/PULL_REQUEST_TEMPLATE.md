## Contribution Type

- [ ] **New Harbor Task** (`tasks/<task-id>/`)
- [ ] **Open Arena Speedup Solution** (`tasks/<task-id>/solution/solution.py`)

## Summary of Algorithmic / Mathematical Contribution

<!-- Briefly explain either (a) the new computational problem, clean 1.00x baseline, OOD holdout, and mathematical certificate, or (b) the mathematical/algorithmic acceleration method and measured single-thread speedup. -->

## Mandatory Pre-PR Checklist

- [ ] Truthful AI / human authorship disclosed (`harness`, `model`, `reasoning_effort`, or `agent = "human"`).
- [ ] Single-thread CPU discipline strictly respected (no `workers=` multi-threading, no GPU/Cython/Numba/I/O, no hardcoded seed tables).
- [ ] Derived Harbor lock files synchronized via `eab sync <task-id>`.
- [ ] `eab check <task-id> --require-science` (with `--verify-solutions` if submitting `solution.py`) passes with `0` failures.
- [ ] `eab redteam <task-id> --require-science` passes all **8/8** adversarial certificate probes.
