# Contributing to EndlessAccelBench

Thank you for contributing to **EndlessAccelBench**. Community contributions focus on **real-world, mathematically certified algorithmic tasks (`tasks/<task-id>/`)**.

To keep fast reference solutions out of public training corpora, **all model and agent-harness evaluations (including `S*` records) are run centrally by maintainers in controlled blind sweeps**; external solver pull requests (`solution/solution.*`) are closed automatically.

---

## 1. Proposal-First Workflow

1. **Open a [Task Proposal Issue](../../issues/new?template=task_proposal.yml) first** outlining:
   - Published scientific or upstream open-source provenance (paper DOI / arXiv with equation numbers, or library slow path);
   - Exact self-verifying mathematical certificate (`verify`);
   - Clean `1.00×` baseline plan (`python` with vectorized NumPy/SciPy or `cpp17` compiled at `-O3`) and multi-scale holdout design.
2. **One task per pull request**: Submit at most **one new Harbor task per pull request** once the proposal scope is confirmed.

---

## 2. Quality & Admission Standards

- **Authentic provenance (`metadata.provenance`)**: Tasks must capture real computational bottlenecks from published research or established open-source libraries—not contrived puzzle combinations.
- **Single-thread CPU execution (`cpus = 1`, `gpus = 0`, `allow_internet = false`)**:
  - `stack = "python"` (default): `environment/baseline.py` is clean, idiomatically vectorized NumPy/SciPy (`15 ms – 10 s` batch runtime); Cython, Numba, `ctypes`, and compilers are disallowed.
  - `stack = "cpp17"` (discrete graph and combinatorial problems): `environment/baseline.cpp` is written in `-O3` C++17 and compiled out-of-clock with locked `-O3 -std=c++17 -fno-fast-math` flags (no OpenMP, threads, or custom optimization pragmas).
- **Test-case design and verified worked sample**:
  - **Worked sample (`worked_sample()` + `instruction.md`)**: Provide a small concrete example ($N \le 10$) in `instruction.md` and return `(sample_inp, sample_expected_out)` from `def worked_sample():` in `tests/task.py`. `eab check` verifies it automatically against `verify()` and the baseline.
  - **Progressive scales and hidden OOD holdouts (`CASES = 4..12`, typically `6`)**: Span `2..5` progressive sizes so larger inputs dominate the `0.3 s – 3.0 s` hidden batch runtime. Holdout generators (`generate_holdout*`) are stripped from `/app/public_cases.py`, and unseen `os.urandom` canary inputs are tested automatically during grading.
  - **Natural structural regimes (`TIMING_GROUPS`, optional `2..4` groups)**: Group cases only when the problem naturally exhibits distinct structural topologies or conditioning (`effective_speedup` takes the minimum across pooled and per-group medians).
- **8-probe mathematical certificate**: `verify(inp, out, ref_out)` must check an exact mathematical property (`primal-dual-gap`, `exact-lp-slackness`, `kkt-implicit-residual`, `operator-invariant`, or `arbitrary-precision-oracle`) and pass all **8 automated adversarial probes** (`eab redteam --require-science`).
- **Baseline screening**:
  - **Local pre-check**: Before opening a pull request, run any accessible low-cost coding model (e.g., `deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, or a lightweight open-weights `Qwen` / `DeepSeek` model) blind against your task and verify that your `1.00×` baseline matches or beats it (`<= 1.15×`), folding in any routine improvements.
  - **Staging calibration**: Prior to **Verified** promotion, maintainers run `deepseek-v4.1-flash` blind and fold any routine vectorization or library speedup (`> 1.15×`) directly into the official `1.00×` baseline.

---

## 3. Scaffolding & Local Checks

```bash
eab new <task-id> --track <track> --certificate <certificate> --stack <python|cpp17> \
  --provenance "<DOI / arXiv / upstream repo>" --proposer @<your-github-handle>

# Complete instruction.md, README.md, baseline.{py,cpp}, and tests/task.py, then run:
eab sync <task-id>
eab check <task-id> --require-science
eab redteam <task-id> --require-science
```

---

## 4. Promotion to `Verified` & Technical Report Co-Authorship

- **From `Staging` to `Verified`**:
  - Merged tasks enter **Staging** (`maintainers/lifecycle.json`) for calibration.
  - Promotion to **Verified** requires passing `deepseek-v4.1-flash` baseline screening without immediate multi-family saturation (`≥ 3` model families reaching `≥ 85%` Time Saved on first blind evaluation).
  - **Reference Oracle (`Empirical Oracle` or `Theoretical Oracle`)**: Task authors are **not** required to write a fast solver. Public `solution/solve.sh` runs the `1.00×` baseline as Harbor's certificate **Smoke Oracle**, while genuine acceleration headroom above `1.00×` is established either by an **Empirical Oracle** (a certified fast solution obtained during Staging blind calibration or shared privately by the author, archived off-repo) or, when a difficult task stumps all current frontier models (`0%` Time Saved), by a **Theoretical Oracle** in `README.md` (`## Baseline & Algorithmic Headroom`) documenting published asymptotic or structural headroom beyond an irreducible BLAS bound.
- **Attribution & Co-Authorship**:
  - Every **Verified** task carries permanent proposer credit on the live leaderboard and in `benchmark.json`.
  - Contributors with **2 or more distinct tasks promoted to Verified** are invited to co-author the `EndlessAccelBench v1.0` Technical Report.
  - **Non-isomorphic rule**: Tasks built on the same underlying acceleration mechanism under different domain wrappers (for example, multiple tree-DP variants or closely related banded-matrix formulations) count as at most **1** task toward co-authorship.
