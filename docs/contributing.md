# Contributing tasks

EndlessAccelBench collects **authentic scientific and algorithmic bottlenecks** that are fast to verify on 1 CPU core and genuinely hard for mathematical reasons.

All model and agent-harness evaluations (including `S*` records) are run centrally by maintainers in controlled blind sweeps so reference answers never leak into GitHub.

## 1. What fits (and what doesn't)

- **Real problems with provenance (`metadata.provenance`)**: Every task must cite a real published paper (DOI/arXiv + equation) or a real open-source scientific/algorithmic library bottleneck (`scipy`, `POT`, `networkx`, `statsmodels`, `LEMON`, `SimPEG`, etc.). Artificial "Franken-math" combinations are rejected.
- **Two single-CPU stacks (zero cross-language or compiler-flag arbitrage)**:
  - **Vectorized Python (`stack = "python"`)**: `environment/baseline.py` is already clean vectorized `NumPy / SciPy`; no Cython, Numba, or C extensions.
  - **Locked `-O3` C++17 (`stack = "cpp17"`)**: For discrete graph and combinatorial problems, `environment/baseline.cpp` is already `-O3` C++17, compiled by the verifier with locked `-O3 -std=c++17 -fno-fast-math` (no OpenMP, threads, or custom build flags).
- **Two-Stage Gatekeeper Baseline Absorption (`baseline >= Gatekeeper`)**:
  - **Stage 1 (Proposer local self-check — flexible accessible pool)**: Before opening a PR, run **any widely accessible low-cost coding model** (e.g., `deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, lightweight open-weights `Qwen` / `DeepSeek`, or any entry-level fast tier) blind against your task. Your submitted `1.00×` baseline must be at least as fast as that gatekeeper (`<= 1.15×`, or simply adopt its faster clean code as your baseline).
  - **Stage 2 (Official Staging Gatekeeper Absorption)**: Before promoting a task from **Staging** to **Verified**, maintainers run the canonical blind gatekeeper (`deepseek-v4.1-flash`). If the gatekeeper finds routine engineering or library optimizations (`> 1.15×`), those optimizations are **absorbed directly into the official `1.00×` baseline** rather than discarding a good scientific problem — guaranteeing that every Verified task starts at `~0%` Time Saved for cheap models.
- **Out of scope**: Multi-GPU training/serving pipelines (`vLLM`, `DeepSpeed`) and GPU kernels (`CUDA`, `Triton`).

## 2. Progressive-scale design & 3 files to write

Open a **Task Proposal Issue** first (serial review: **1 task per PR**). Running `eab new` scaffolds the Harbor container; you complete:

1. **Gatekeeper-tightened `1.00×` baseline (`environment/baseline.py` or `environment/baseline.cpp`)**
   - Idiomatic single-thread baseline (`15 ms – 10 s` batch runtime) free of trivial loops or surface slack.
2. **Progressive-scale generator, verified worked sample & math certificate (`tests/task.py`)**
   - **Auto-verified worked sample**: Define `def worked_sample():` returning `(sample_inp, sample_expected_out)` matching the small concrete example in `instruction.md`; `eab check` automatically runs `verify()` on it so hand-worked examples never drift or miscalculate.
   - **Flexible progressive scales & natural regimes**: Choose `CASES = 4..12` (recommended `6`) spanning `2..5` progressive sizes where the largest scale dominates the `0.3 s – 3.0 s` hidden `generate_holdout*` runtime (stripped from `/app/public_cases.py`, with live `os.urandom` canaries added automatically). When the problem naturally has `2..4` distinct structural/physical regimes, list them in `TIMING_GROUPS` (`effective_speedup` takes the minimum across pooled and per-regime medians); if the problem has a single natural structure, omit `TIMING_GROUPS`.
   - `verify(inp, out, ref_out) -> bool` checks an exact mathematical certificate (`primal-dual-gap`, `exact-lp-slackness`, `kkt-implicit-residual`, `operator-invariant`, or `arbitrary-precision-oracle`). Bare `np.allclose` is rejected.
3. **Problem description & worked sample (`instruction.md` & `README.md`)**
   - Include a clear small worked example in `instruction.md` and document `## Problem Background` (with citation), `## Mathematical Certificate`, and `## Baseline & Algorithmic Headroom` in `README.md`.

## 3. Local checks & co-authorship credit

```bash
eab sync my-task
eab check my-task --require-science
eab redteam my-task --require-science
```

- `eab check` audits the 1-CPU sandbox, provenance, `worked_sample()`, OOD holdout stripping, baseline runtime, and duplicate fingerprints.
- `eab redteam` runs **8 adversarial fault-injection probes** against `verify()`.
- **Selective `Staging → Verified` promotion & `Reference Oracle` (zero mandatory fast-solver burden)**:
  - Every Verified task has a **Reference Oracle** guaranteeing genuine acceleration headroom above the `1.00×` Gatekeeper Baseline (while public `solution/solve.sh` serves as Harbor's zero-leakage certificate **Smoke Oracle**):
    1. **Empirical Reference Oracle**: Produced automatically when any frontier agent achieves certified speedup during Staging blind calibration (or optionally supplied privately by the proposer), archived off-repo so reference solutions never leak into public corpora.
    2. **Theoretical Reference Oracle (for `0%` frontier tasks)**: Proposers never need to hand-code a fast solver. If a high-difficulty task stumps all current frontier models (`0%` Time Saved in Staging), it is gladly promoted to **Verified** whenever `## Baseline & Algorithmic Headroom` in `README.md` documents the literature complexity gap or structural mathematical headroom (distinguishing an open algorithmic bottleneck from an irreducible single-call BLAS hardware wall).
  - Tasks that are **already saturated on arrival** (`≥ 3` frontier model families reaching `≥ 85%` Time Saved on first blind sweep) are not promoted to `Verified`.
- **Attribution & Co-Authorship**: Every Verified task carries permanent proposer credit on the website and in `benchmark.json`. Contributors with **`≥ 2` distinct tasks promoted to Verified** are invited as **Co-Authors** on the `EndlessAccelBench v1.0` Technical Report (**non-isomorphic rule**: tasks sharing the same underlying acceleration mechanism under different domain wrappers—such as multiple tree-DP or banded-matrix variants—count as at most **1** task).
