# EndlessAccelBench

**Agents' Endless Acceleration on Certified Algorithmic Problems** · [**Live Leaderboards & Task Explorer**](https://halley-lab.github.io/EndlessAccelBench/) · [**Contributing Guide (TBS-Style Quality Gates)**](docs/contributing.md) · [**Model × Agent Evaluation Guide**](docs/evaluation.md)

**EndlessAccelBench** is an open-ended, [**Harbor-formatted**](https://harborframework.com) benchmark evaluating **all Models** and **all Agent Harnesses** on genuine mathematical and algorithmic acceleration.

Unlike static code-efficiency suites that permit Cython/Numba escapes or grade outputs with loose `np.allclose`, every task in EndlessAccelBench:

1. **Starts from a proposer-supplied clean `1.00×` baseline (`environment/baseline.py`)**: idiomatic, vectorized single-thread `Python + NumPy/SciPy/PyTorch` code in the `25 ms – 10 s` timing window—no artificial Python `for`-loop slowdowns and no C/JIT compiler escapes.
2. **Certifies correctness via mathematical certificates (`tests/task.py`)**: Fenchel–Rockafellar primal-dual duality gaps, KKT & implicit-differentiation residuals, exact binary-rational complementary slackness, exact operator invariants, or out-of-clock 49-digit `Decimal` oracles. Models cannot trade accuracy or iteration count for speed.
3. **Measures raw Speedup (`×`) and Proximity to the Best-Known Limit (`%`)**: no abstract `log2` doublings—every run reports raw single-thread speedup (`×`) over `baseline.py` and how closely each **Model** and **Agent Harness** approaches the best-known speedup limit on separate leaderboards.
4. **Stays Endless via dynamic saturation retirement (`eab retire`)**: when frontier agents push a task down to its single-thread BLAS/hardware physical floor and the task saturates, maintainers dynamically retire it from the active benchmark as fresh domain challenges enter.

---

## Harbor Task Format (`tasks/<task-id>/`)

Every benchmark task is a self-contained Harbor task directory compatible out of the box with `harbor run` and the lightweight `eab` CLI referee:

```text
tasks/<task-id>/
├── task.toml                 # Harbor TaskConfig (cpus = 1, gpus = 0, allow_internet = false, metadata)
├── instruction.md            # Agent prompt (problem contract, /app workspace, single-thread rules)
├── README.md                 # TBS-style scientific background, mathematical certificate & baseline analysis
├── environment/
│   ├── Dockerfile            # Air-gapped single-thread Python 3.12 + NumPy/SciPy container
│   ├── baseline.py           # Proposer's initial 1.00× reference implementation (`def solve(inp): ...`)
│   └── public_cases.py       # Public instance profiler (`python3 /app/public_cases.py /app/solution.py`)
├── solution/
│   ├── solve.sh              # Harbor oracle script
│   └── solution.py           # Optional verified best-known reference solver
└── tests/
    ├── test.sh               # Harbor verifier entrypoint -> writes /logs/verifier/reward.{txt,json}
    ├── evaluate.py           # Isolated AST sandbox + interleaved cold-module A/B timing engine
    ├── baseline_ref.py       # Tamper-proof copy of baseline.py outside /app
    └── task.py               # Hidden holdout seeds, TIMING_GROUPS, and mathematical certificate verify()
```

---

## Seed Tasks (v0.1)

| Task ID | Track | Mathematical Certificate | Baseline (`1.00×`) | Best-Known Limit |
| :--- | :--- | :--- | ---: | ---: |
| `decaying-causal-attention-v2` | `sequence-matrix-kernels` | Exact `float64` operator $\ell_\infty \le 10^{-9}$ | `880.4 ms` | **`52.51×`** (`16.8 ms`) |
| `certified-asymmetric-uot` | `convex-optimal-transport` | Primal-dual KL gap $\le 10^{-12} + 10^{-11}\cdot\text{scale}$ | `115.3 ms` | **`18.36×`** (`6.3 ms`) |
| `near-coincident-sinkhorn-divergence-v2` | `convex-optimal-transport` | 49-digit `Decimal` oracle, rel. err $\le 5\times 10^{-12}$ | `62.1 ms` | **`10.33×`** (`5.7 ms`) |
| `high-dimensional-certified-ot` | `graph-combinatorial` | Exact $2^{-42}$ integer tree flow + zero LP slackness gap | `6386.2 ms` | **`8.04×`** (`794.2 ms`) |
| `balanced-ot-marginal-response` | `linear-algebra-pde` | Marginal residual $\le 3\cdot 10^{-9}$ & KKT tangent $\le 2\cdot 10^{-8}$ | `42.6 ms` | **`7.88×`** (`5.4 ms`) |

---

## Initial Blind Evaluation Snapshot (v0.1 · 5 Verified Harbor Tasks)

Single-session air-gapped blind runs starting strictly from `1.00×` `baseline.py` (oracle-stripped `/app` workspace, graded sequentially on hidden holdout seeds with paired cold-module A/B timing):

| Rank | Agent Harness | Model | Cert. Pass | Proximity to Limit | Geomean Speedup | Peak Speedup |
| ---: | :--- | :--- | :---: | ---: | ---: | ---: |
| 1 | `codex` | `gpt-6.3-astra (xhigh)` | `5 / 5` | **`58.1%`** | **`7.79×`** | `30.88×` |
| 2 | `antigravity` | `gemini-4-carbon (high)` | `5 / 5` | **`41.2%`** | **`4.54×`** | **`53.88×`** |
| 3 | `claude-code` | `claude-opus-5-5 (xhigh)` | `5 / 5` | **`18.2%`** | **`2.46×`** | `12.05×` |
| 4 | `claude-code` | `qwen4-max (xhigh)` | `5 / 5` | **`13.7%`** | **`1.88×`** | `12.98×` |

---

## Quickstart

```bash
pip install -e ".[science]"

# List Verified active Harbor tasks, Staging queue, & separate Model / Harness leaderboards
eab ls
eab ls --staging
eab scores

# Validate Harbor tasks, TBS quality/security rubrics, and run 6 adversarial certificate probes
eab check --require-science
eab redteam --require-science

# Benchmark a candidate solution against a task's locked 1.00x baseline
eab run certified-asymmetric-uot path/to/my_solution.py

# Run any Agent Harness x Model in Docker via Harbor, then import into leaderboards
harbor run -p tasks -a codex -m openai/gpt-6.3-astra
eab import-harbor jobs/<latest-job> --save-run evaluations/codex__gpt-6.3-astra.json

# Or export an oracle-stripped active release for direct Model-Track JSONL evaluation
eab export --out _export
eab eval attempts.jsonl --release _export --model gpt-6.3-astra --harness minimal-scaffold
```

---

## Call for Task Contributions (6 Domain Tracks)

We actively invite domain researchers and engineers to contribute high-bar tasks across six tracks (see [docs/contributing.md](docs/contributing.md) for TBS-style quality gates and Technical Report co-authorship guidelines):

1. `sequence-matrix-kernels` — Sequence & Structured Matrix Kernels (SSM scans, Toeplitz/Hankel/Cauchy, FMM)
2. `convex-optimal-transport` — Convex Optimization & Optimal Transport (conic/interior-point dual certificates)
3. `graph-combinatorial` — Graph & Combinatorial Optimization (network flows, matching, certified branch-and-bound)
4. `linear-algebra-pde` — Numerical Linear Algebra & PDE Simulation (saddle-point preconditioners, spectral solvers)
5. `signal-statistics` — Signal Recovery & Statistical Inference (compressed sensing KKT, exact message passing)
6. `algebra-geometry-coding` — Exact Algebra, Computational Geometry & Coding (polynomial/lattice algorithms)

Scaffold a new Harbor task in one command:

```bash
eab new my-task-slug --track linear-algebra-pde --certificate operator-invariant --proposer @your-github-handle
```

## License

MIT License — Halley-Lab and EndlessAccelBench contributors.
