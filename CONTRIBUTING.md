# Contributing to EndlessAccelBench

Thank you for contributing to **EndlessAccelBench**! Community contributions focus on **original, real-world certified algorithmic tasks (`tasks/<task-id>/`)**.

To prevent reference-answer leakage into public training corpora, **all model and agent-harness evaluations (and `S*` speedup records) are executed centrally by maintainers in controlled blind sweeps** — external solver PRs (`solution/solution.*`) are closed.

---

## 1. Serial Proposal-First Workflow

1. **Open a [Task Proposal Issue](../../issues/new?template=task_proposal.yml) first** with:
   - Real-world scientific or engineering provenance (published paper DOI/arXiv + equation, or concrete open-source library slow path);
   - Exact self-verifying mathematical certificate (`verify`);
   - Clean `1.00×` baseline plan (`python` vectorized NumPy/SciPy or locked `-O3` `cpp17`) and progressive multi-scale hidden OOD plan.
2. **One open PR at a time (serial review)**: Submit **at most 1 new Harbor task per Pull Request** after scope confirmation.

---

## 2. Quality & Admission Gates

- **Real problems only (`metadata.provenance`)**: Tasks must represent authentic computational bottlenecks from published research or real open-source scientific/algorithmic libraries — never contrived "Franken-math" combinations.
- **Single-thread CPU iso-language parity (`cpus = 1`, `gpus = 0`, `allow_internet = false`)**:
  - `stack = "python"` (default): `environment/baseline.py` is already clean, idiomatically vectorized NumPy/SciPy (`15 ms – 10 s` batch); Cython/Numba/ctypes/compilers are disallowed.
  - `stack = "cpp17"` (discrete graph/combinatorial tasks): `environment/baseline.cpp` is **already `-O3` C++17**, compiled out-of-clock by the verifier with locked `-O3 -std=c++17 -fno-fast-math` (zero OpenMP, threads, or compiler-flag gaming).
- **Test-case design principles & auto-verified worked sample**:
  - **Verified worked sample (`worked_sample()` + `instruction.md`)**: Include a small concrete example ($N \le 10$) in `instruction.md` and encode `(sample_inp, sample_expected_out)` in `def worked_sample():` inside `tests/task.py` — `eab check` automatically verifies it against `verify()` and the baseline so documented examples can never contain arithmetic errors.
  - **Progressive scales & hidden OOD holdout (`CASES = 4..12`, recommended `6`)**: Span `2..5` progressive sizes so the largest scale accounts for most of the `0.3 s – 3.0 s` hidden baseline batch runtime (letting asymptotic improvements dominate without small-$N$ startup-overhead distortion), with larger/harder `generate_holdout*` instances stripped from `/app/public_cases.py` and unseen `os.urandom` canary checks applied automatically by the evaluator.
  - **Natural structural regimes (`TIMING_GROUPS`, optional `1..4` regimes)**: Split into separate timing groups only when the problem naturally exhibits distinct input topologies or conditioning (`effective_speedup` takes the minimum across pooled and per-regime medians); single-regime problems need not invent artificial groups.
- **8-probe self-verifying mathematical certificate**: `verify(inp, out, ref_out)` must enforce an exact mathematical condition (`primal-dual-gap`, `exact-lp-slackness`, `kkt-implicit-residual`, `operator-invariant`, or `arbitrary-precision-oracle`) and pass all **8 automated adversarial red-team probes** (`eab redteam --require-science`).
- **Two-Stage Gatekeeper Baseline Absorption (`baseline >= Gatekeeper`)**:
  - **Proposer local self-check (accessible low-cost model pool)**: Before opening a PR, test your task blind with **any accessible low-cost coding model** (e.g., `deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, lightweight open-weights `Qwen` / `DeepSeek`, or any fast entry-level model tier). Ensure your submitted `1.00×` baseline matches or beats that model (`<= 1.15×`, or fold its clean optimizations into your baseline).
  - **Official Staging Gatekeeper Absorption**: Before Verified promotion, maintainers run the unified canonical gatekeeper (`deepseek-v4.1-flash`) blind. Any routine vectorization or library speedup (`> 1.15×`) discovered by the gatekeeper is absorbed directly into the official `1.00×` baseline so cheap models start at `~0%` Time Saved on Verified leaderboards.

---

## 3. Scaffolding & Local Verification

```bash
eab new <task-id> --track <track> --certificate <certificate> --stack <python|cpp17> \
  --provenance "<DOI / arXiv / upstream repo>" --proposer @<your-github-handle>

# Complete instruction.md (with a worked sample), README.md, baseline.{py,cpp}, and tests/task.py:
eab sync <task-id>
eab check <task-id> --require-science
eab redteam <task-id> --require-science
```

---

## 4. `Staging → Verified` Promotion & Technical Report Co-Authorship

- **Selective promotion from `Staging` to `Verified`**:
  - Merging a PR places the task in **Staging** (`maintainers/lifecycle.json`), not automatically on the main leaderboard.
  - To earn **Verified** promotion, a task must survive `deepseek-v4.1-flash` Gatekeeper Absorption and exhibit meaningful frontier headroom: tasks where `≥ 3` frontier model families immediately reach `≥ 85%` Time Saved on first blind evaluation are rejected as already saturated.
  - **`Reference Oracle` headroom guarantee (`Empirical Oracle` or `Theoretical Oracle`, zero mandatory fast-solver coding for proposers)**: Every Verified task is backed by a **Reference Oracle** confirming real single-core acceleration headroom above the `1.00×` Gatekeeper Baseline—satisfied either by an **Empirical Oracle** (a certified fast solution discovered automatically during official Staging frontier blind calibration, or optionally shared privately by the proposer, archived off-repo to prevent answer leakage while public `solution/solve.sh` acts as Harbor's certificate **Smoke Oracle**) or, when a high-difficulty task stumps all current frontier models (`0%` Time Saved across the board), a **Theoretical Oracle** in `README.md` (`## Baseline & Algorithmic Headroom`) documenting the published complexity gap or structural mathematical room beyond a bare BLAS hardware wall.
- **Attribution & Co-Authorship**:
  - Every task promoted to **Verified** carries **permanent proposer attribution** on the live leaderboard and in `benchmark.json`.
  - **`≥ 2` distinct accepted Verified tasks**: Invitation to join the `EndlessAccelBench v1.0` Technical Report as **Co-Author**.
  - **Non-isomorphic counting rule**: Multiple tasks built on the same underlying acceleration mechanism dressed in different domain shells (e.g., multiple tree-DP variants or similar banded-matrix tasks) count as at most **1** task toward Co-Authorship.
