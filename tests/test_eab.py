"""Comprehensive test suite for EndlessAccelBench (Harbor format, TBS gates, raw speedup & Endless retirement)."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from eab.benchmark import load_benchmark_snapshot, log_progress_pct
from eab.cli import main as cli_main
from eab.config import CERTIFICATE_TYPES, DEFAULT_TRACKS
from eab.evaluation import evaluate_attempts, export_release, import_harbor_job
from eab.harbor import audit_tbs_quality_gates, parse_toml_simple
from eab.problem import discover_problem_dirs, load_problem, validate_problem
from eab.redteam import redteam_problem
from eab.sandbox import lint_sandbox_ast
from eab.site import build_site

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestEndlessAccelBench(unittest.TestCase):
    def test_seven_verified_harbor_tasks_cover_all_tracks_and_certificates(self) -> None:
        dirs = discover_problem_dirs(REPO_ROOT)
        self.assertEqual(len(dirs), 7)
        tracks_seen = set()
        certs_seen = set()
        for tdir in dirs:
            rec = load_problem(tdir)
            val = validate_problem(rec, run_bench=False)
            self.assertEqual(val["problem_id"], tdir.name)
            issues = audit_tbs_quality_gates(tdir, rec.toml_data)
            self.assertEqual(issues, [])
            tracks_seen.add(rec.track)
            certs_seen.add(rec.certificate)
        self.assertEqual(tracks_seen, set(DEFAULT_TRACKS))
        self.assertEqual(certs_seen, set(CERTIFICATE_TYPES))

    def test_tbs_gates_reject_bad_harbor_configs_and_loose_allclose(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(REPO_ROOT / "eab.json", root / "eab.json")
            with patch("eab.cli._find_repo_root", return_value=root):
                rc = cli_main([
                    "new", "sample-pde-task", "--track", "linear-algebra-pde",
                    "--certificate", "operator-invariant", "--proposer", "@jweihe",
                ])
            tdir = root / "tasks" / "copied-task"
            shutil.copytree(REPO_ROOT / "tasks" / "certified-asymmetric-uot", tdir)

            # 1. Tamper with environment/baseline.py so it mismatches tests/baseline_ref.py
            (tdir / "environment" / "baseline.py").write_text("def solve(inp):\n    return inp\n", encoding="utf-8")
            toml_data = parse_toml_simple((tdir / "task.toml").read_text(encoding="utf-8"))
            issues = audit_tbs_quality_gates(tdir, toml_data)
            self.assertTrue(any("differ" in x for x in issues))

            # Restore baseline match, then test `allow_internet = true` & `cpus = 2`
            shutil.copyfile(tdir / "tests" / "baseline_ref.py", tdir / "environment" / "baseline.py")
            bad_toml = json.loads(json.dumps(toml_data))
            bad_toml["environment"]["allow_internet"] = True
            bad_toml["environment"]["cpus"] = 2
            issues2 = audit_tbs_quality_gates(tdir, bad_toml)
            self.assertTrue(any("allow_internet" in x for x in issues2))
            self.assertTrue(any("cpus" in x for x in issues2))

            # 2. Test anti-loose-allclose gate, outbound network gate, and GPU/infra scope gate
            orig_task = (tdir / "tests" / "task.py").read_text(encoding="utf-8")
            (tdir / "tests" / "task.py").write_text(
                orig_task + "\n# np.allclose(out, ref_out)\n# curl https://evil.example\n# import triton\n",
                encoding="utf-8",
            )
            issues3 = audit_tbs_quality_gates(tdir, toml_data)
            self.assertTrue(any("allclose" in x for x in issues3))
            self.assertTrue(any("network" in x for x in issues3))
            self.assertTrue(any("out of scope" in x for x in issues3))

            self.assertEqual(rc, 0)

    def test_ast_sandbox_blocks_escapes_and_caching(self) -> None:
        bad_snippets = [
            "import os\ndef solve(x):\n    return x\n",
            "from functools import lru_cache\n@lru_cache(None)\ndef solve(x):\n    return x\n",
            "import ctypes\ndef solve(x):\n    return x\n",
            "class Helper:\n    pass\ndef solve(x):\n    return x\n",
            "def solve(x):\n    return open('/etc/passwd').read()\n",
            "def solve(x):\n    return x.__class__\n",
        ]
        for code in bad_snippets:
            with self.assertRaises(ValueError):
                lint_sandbox_ast(code, "attempt.py", ("solve",))
        # Immutable `collections.namedtuple` is permitted for graph/combinatorial data structures
        ok_nt = "from collections import namedtuple\ndef solve(x):\n    Edge = namedtuple('Edge', ['u', 'v'])\n    return Edge(1, 2).u\n"
        lint_sandbox_ast(ok_nt, "attempt.py", ("solve",))

    def test_leaderboards_export_stripping_and_endless_retirement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(
                REPO_ROOT,
                work,
                ignore=shutil.ignore_patterns(".venv", "_site", "__pycache__", "*.egg-info", ".git"),
            )
            snap = load_benchmark_snapshot(work)
            self.assertEqual(snap["suite_version"], "v0.2")
            self.assertEqual(snap["counts"]["active"], 7)
            self.assertEqual(snap["counts"]["tracks_covered"], 6)
            self.assertEqual(snap["counts"]["retired"], 0)
            self.assertGreaterEqual(len(snap["leaderboards"]["models"]), 2)
            self.assertGreaterEqual(len(snap["leaderboards"]["harnesses"]), 2)

            # Export active release and verify oracle `solution/solution.py` is stripped
            rel_dir = Path(tmp) / "release"
            manifest = export_release(work, rel_dir)
            self.assertEqual(manifest["active_exported"], 7)
            for tdir in (rel_dir / "tasks").iterdir():
                self.assertFalse((tdir / "solution" / "solution.py").exists())
                self.assertTrue((tdir / "solution" / "solve.sh").is_file())
                self.assertTrue((tdir / "tests" / "test.sh").is_file())

            # Dynamically retire one saturated task and verify it drops out of active benchmark & export
            life_path = work / "maintainers" / "lifecycle.json"
            life = json.loads(life_path.read_text(encoding="utf-8"))
            life["decisions"].append({
                "id": "certified-asymmetric-uot",
                "action": "retire",
                "reviewer": "@jweihe",
                "reason": "Saturated near single-thread BLAS floor.",
                "date": "2026-12-15T00:00:00Z",
            })
            life_path.write_text(json.dumps(life, indent=2) + "\n", encoding="utf-8")

            snap2 = load_benchmark_snapshot(work)
            self.assertEqual(snap2["counts"]["active"], 6)
            self.assertEqual(snap2["counts"]["retired"], 1)
            rel_dir2 = Path(tmp) / "release2"
            manifest2 = export_release(work, rel_dir2)
            self.assertEqual(manifest2["active_exported"], 6)
            self.assertEqual(manifest2["retired_excluded"], 1)
            self.assertFalse((rel_dir2 / "tasks" / "certified-asymmetric-uot").exists())

            # Build static website and verify key sections exist
            site_dir = Path(tmp) / "site"
            idx = build_site(work, site_dir)
            html_text = idx.read_text(encoding="utf-8")
            self.assertIn("EndlessAccelBench", html_text)
            self.assertIn("Agent Harnesses", html_text)
            self.assertIn("Retired / Saturated Archive", html_text)
            self.assertTrue((site_dir / "benchmark.json").is_file())

    def test_site_navigation_metrics_and_mirrors(self) -> None:
        class Page(HTMLParser):
            def __init__(self, path):
                super().__init__()
                self.ids = []
                self.refs = []
                self.feed(path.read_text(encoding="utf-8"))
                self.close()

            def handle_starttag(self, tag, attrs):
                for key, value in attrs:
                    if key == "id":
                        self.ids.append(value)
                    elif key in ("href", "src"):
                        self.refs.append(value)
                    elif key in ("aria-controls", "aria-labelledby"):
                        self.refs.append("#" + value)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp).resolve()
            home = build_site(REPO_ROOT, out).read_text(encoding="utf-8")
            docs = (out / "docs/index.html").read_text(encoding="utf-8")
            people = (out / "contributors/index.html").read_text(encoding="utf-8")
            pages = {path: Page(path) for path in out.rglob("*.html")}
            self.assertEqual(len(pages), 3)
            for path, page in pages.items():
                self.assertEqual(len(page.ids), len(set(page.ids)))
                for ref in page.refs:
                    if ref.startswith("https://"):
                        continue
                    target, _, fragment = ref.partition("#")
                    dest = (path.parent / target).resolve() if target else path
                    if dest.is_dir():
                        dest /= "index.html"
                    self.assertTrue(dest.is_file(), ref)
                    if fragment:
                        self.assertIn(fragment, pages[dest].ids, ref)
            self.assertNotIn("<text", (out / "mark.svg").read_text(encoding="utf-8"))
            self.assertIn("<strong>Raw speedup (×)</strong>", docs)
            self.assertIn("eab retire &lt;task-id&gt;", docs)
            for slug in ("contributing", "evaluation", "lifecycle"):
                self.assertIn(f'<article id="{slug}">', docs)
            for heading in ("Task Proposers", "Limit Holders", "What makes a good task?",
                            "5 automated checks", "6 red-team probes", "Technical Report co-authorship"):
                self.assertIn(heading, people)
            self.assertIn("overall verified contribution scope", people)
            for key in ("models", "harnesses", "matrix", "arena", "contributors"):
                self.assertIn(f'id="panel-board-{key}"', home)
            for key in ("track", "tier", "certificate", "pool"):
                self.assertIn(f'data-filter="{key}"', home)
            snap = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
            llms = (out / "llms.txt").read_text(encoding="utf-8")
            self.assertIn(snap["canary"], llms)
            self.assertIn("benchmark.json", llms)
            self.assertIn('class="winner"', home)
            self.assertIn('data-tier="xhigh">xhigh</span>', home)
            self.assertIn('data-tier="high">high</span>', home)
            self.assertIn('data-tier="standard">medium</span>', home)
            matern_limit = snap["task_limits"]["multiscale-matern-gp-loglik"]
            self.assertGreaterEqual(matern_limit, 545.843)
            self.assertIn(f"{matern_limit:.3f}×", home)
            pid = "decaying-causal-attention-v2"
            limit = snap["task_limits"][pid]
            self.assertGreaterEqual(limit, 52.51)
            self.assertIn(f"{limit:.3f}×", home)
            self.assertIn(f"25.434×<small>{log_progress_pct(25.434, limit):.1f}%</small>", home)
            for task in snap["problems"]:
                folder = out / task["dir"]
                for src in ("task.toml", "README.md", "instruction.md", "environment/baseline.py", "tests/task.py"):
                    name = Path(src).name
                    self.assertEqual((REPO_ROOT / task["dir"] / src).read_bytes(), (folder / name).read_bytes())
                    self.assertIn(f'{task["dir"]}/{name}', llms)
                self.assertFalse((folder / "solution.py").exists())

    def test_site_empty_blind_board_and_escaped_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid = "certified-asymmetric-uot"
            shutil.copytree(REPO_ROOT / "tasks" / pid, root / "tasks" / pid)
            shutil.copytree(REPO_ROOT / "docs", root / "docs")
            payload = "</code><script>alert(123)</script>"
            with (root / "tasks" / pid / "instruction.md").open("a", encoding="utf-8") as f:
                f.write(payload)
            with (root / "docs" / "evaluation.md").open("a", encoding="utf-8") as f:
                f.write(payload)
            out = root / "site"
            html = build_site(root, out).read_text(encoding="utf-8")
            self.assertIn("No results recorded yet.", html)
            for text in (html, (out / "docs/index.html").read_text(encoding="utf-8")):
                self.assertNotIn(payload, text)
                self.assertIn("&lt;script&gt;alert(123)&lt;/script&gt;", text)

    def test_harbor_job_import_and_eval_grading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp) / "harbor_job"
            trial_dir = job_dir / "certified-asymmetric-uot__001"
            trial_dir.mkdir(parents=True)
            (trial_dir / "result.json").write_text(
                json.dumps({
                    "task_name": "endless-accel-bench/certified-asymmetric-uot",
                    "agent_info": {
                        "name": "codex",
                        "model_info": {"name": "openai/gpt-6.3-astra"},
                    },
                    "verifier_result": {
                        "rewards": {
                            "reward": 15.0,
                            "effective_speedup": 15.0,
                            "pooled_speedup": 15.0,
                            "certificate_passed": 1,
                            "baseline_ms": 115.0,
                            "solution_ms": 7.67,
                        }
                    },
                }),
                encoding="utf-8",
            )
            rep = import_harbor_job(job_dir, REPO_ROOT, reasoning_effort="xhigh")
            self.assertEqual(rep["harness"], "codex")
            self.assertEqual(rep["model"], "gpt-6.3-astra")
            self.assertEqual(rep["summary"]["certificate_passed"], 1)
            self.assertEqual(rep["summary"]["peak_speedup"], 15.0)

            # Also test `evaluate_attempts` on a fast pure-NumPy synthetic Harbor task
            mini_root = Path(tmp) / "mini_repo"
            shutil.copyfile(REPO_ROOT / "eab.json", mini_root / "eab.json") if mini_root.mkdir() or True else None
            tdir = mini_root / "tasks" / "toy-prefix-kernel"
            shutil.copytree(REPO_ROOT / "tasks" / "decaying-causal-attention-v2", tdir)
            fast_task = (
                "import numpy as np\n"
                'MODE = "speedup"\n'
                "CASES = 3\n"
                "ROUNDS = 5\n"
                "TIME_LIMIT_S = 10.0\n"
                "def generate(seed):\n"
                "    rng = np.random.default_rng(seed)\n"
                "    return rng.standard_normal((180, 180))\n"
                "def verify(inp, out, ref_out):\n"
                "    return isinstance(out, np.ndarray) and out.shape == ref_out.shape and bool(np.max(np.abs(out - ref_out)) <= 1e-10)\n"
            )
            slow_base = (
                "import numpy as np\n"
                "def solve(x):\n"
                "    n = x.shape[0]\n"
                "    acc = np.zeros_like(x)\n"
                "    for k in range(12):\n"
                "        acc = acc + (x @ x.T) / (k + 1.0)\n"
                "    return acc\n"
            )
            fast_sol = (
                "import numpy as np\n"
                "def solve(x):\n"
                "    g = x @ x.T\n"
                "    s = sum(1.0 / (k + 1.0) for k in range(12))\n"
                "    return g * s\n"
            )
            (tdir / "tests" / "task.py").write_text(fast_task, encoding="utf-8")
            (tdir / "environment" / "baseline.py").write_text(slow_base, encoding="utf-8")
            (tdir / "tests" / "baseline_ref.py").write_text(slow_base, encoding="utf-8")
            attempts = Path(tmp) / "attempts.jsonl"
            attempts.write_text(json.dumps({"id": "toy-prefix-kernel", "code": fast_sol}) + "\n", encoding="utf-8")
            ev = evaluate_attempts(attempts, mini_root, model="gpt-6.3-astra", harness="minimal-scaffold")
            self.assertEqual(ev["summary"]["certificate_passed"], 1)
            self.assertGreater(ev["summary"]["geomean_speedup"], 2.0)

            # Red-team passes on the tight `1e-10` certificate
            rec_tight = load_problem(tdir)
            rt_tight = redteam_problem(rec_tight)
            self.assertTrue(rt_tight["ok"])
            self.assertEqual(len(rt_tight["probes_passed"]), 6)

            # Red-team catches a loose `1e-2` tolerance loophole
            loose_task = fast_task.replace("1e-10", "1e-2")
            (tdir / "tests" / "task.py").write_text(loose_task, encoding="utf-8")
            rt_loose = redteam_problem(load_problem(tdir))
            self.assertFalse(rt_loose["ok"])
            self.assertTrue(any("perturbation" in f for f in rt_loose["failures"]))

    def test_two_pool_staging_to_verified_promotion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(
                REPO_ROOT,
                work,
                ignore=shutil.ignore_patterns(".venv", "_site", "__pycache__", "*.egg-info", ".git"),
            )
            # Add an uncalibrated community task -> should land in `staging`, excluded from `active` and `export`
            stg_dir = work / "tasks" / "community-staging-task"
            shutil.copytree(work / "tasks" / "certified-asymmetric-uot", stg_dir)
            snap = load_benchmark_snapshot(work)
            self.assertEqual(snap["counts"]["active"], 7)
            self.assertEqual(snap["counts"]["staging"], 1)
            rel_dir = Path(tmp) / "rel"
            manifest = export_release(work, rel_dir)
            self.assertEqual(manifest["active_exported"], 7)
            self.assertFalse((rel_dir / "tasks" / "community-staging-task").exists())

            html = build_site(work, Path(tmp) / "site").read_text(encoding="utf-8")
            self.assertIn('data-pool="staging"', html)
            self.assertIn('id="task-community-staging-task"', html)

            # Promote to `verified`
            life_path = work / "maintainers" / "lifecycle.json"
            life = json.loads(life_path.read_text(encoding="utf-8"))
            life["decisions"].append({
                "id": "community-staging-task",
                "action": "verify",
                "tier": "tier-2",
                "reviewer": "@jweihe",
                "note": "Calibrated and promoted.",
                "date": "2026-12-15T00:00:00Z",
            })
            life_path.write_text(json.dumps(life, indent=2) + "\n", encoding="utf-8")
            snap2 = load_benchmark_snapshot(work)
            self.assertEqual(snap2["counts"]["active"], 8)
            self.assertEqual(snap2["counts"]["staging"], 0)

    def test_reasoning_effort_separates_model_and_pair_leaderboard_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(
                REPO_ROOT,
                work,
                ignore=shutil.ignore_patterns(".venv", "_site", "__pycache__", "*.egg-info", ".git"),
            )
            # Suite v0.2 already includes real `xhigh` and `medium` blind runs for `gpt-6.3-astra`;
            # add a third `low` tier to verify 3-way effort stratification and `best_for_model` deduplication.
            med_path = work / "evaluations" / "blind__codex__gpt-6.3-astra__medium.json"
            low_data = json.loads(med_path.read_text(encoding="utf-8"))
            low_data["reasoning_effort"] = "low"
            for row in low_data["results"]:
                row["effective_speedup"] = round(max(0.95, float(row["effective_speedup"]) * 0.4), 3)
            (work / "evaluations" / "blind__codex__gpt-6.3-astra__low.json").write_text(
                json.dumps(low_data, indent=2) + "\n", encoding="utf-8"
            )

            snap = load_benchmark_snapshot(work)
            blind_m = snap["leaderboards"]["blind_models"]
            astra_rows = [r for r in blind_m if r["model"] == "gpt-6.3-astra"]
            self.assertEqual([r["reasoning_effort"] for r in astra_rows], ["xhigh", "medium", "low"])
            self.assertEqual([r["best_for_model"] for r in astra_rows], [True, False, False])
            self.assertEqual(snap["counts"]["blind_models_ranked"], 2)
            self.assertEqual(snap["counts"]["blind_model_configs_ranked"], 4)

            site_dir = Path(tmp) / "site"
            home = build_site(work, site_dir).read_text(encoding="utf-8")
            self.assertIn('data-board-toggle', home)
            self.assertIn("Best per model", home)
            self.assertIn("Best per pair", home)
            self.assertIn('data-tier="xhigh">xhigh</span>', home)
            self.assertIn('data-tier="high">high</span>', home)
            self.assertIn('data-tier="standard">medium</span>', home)
            self.assertIn('data-tier="standard">low</span>', home)

    def test_log_progress_zero_floor_and_ood_holdout_stripping(self) -> None:
        # 1. Slowdowns and untouched 1.00x baselines strictly earn 0% log progress
        self.assertEqual(log_progress_pct(0.0, 10.0), 0.0)
        self.assertEqual(log_progress_pct(0.899, 8.041), 0.0)
        self.assertEqual(log_progress_pct(1.0, 2.0), 0.0)
        self.assertAlmostEqual(log_progress_pct(4.0, 16.0), 50.0, places=3)
        self.assertEqual(log_progress_pct(16.0, 16.0), 100.0)

        # 2. `eab new` scaffolds `generate_holdout`, strips it from `/app/public_cases.py`,
        #    and verifies candidate solvers on the hidden OOD holdout shape
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copyfile(REPO_ROOT / "eab.json", root / "eab.json")
            with patch("eab.cli._find_repo_root", return_value=root):
                rc = cli_main([
                    "new", "ood-holdout-test", "--track", "linear-algebra-pde",
                    "--certificate", "operator-invariant", "--proposer", "@jweihe",
                ])
            self.assertEqual(rc, 0)
            tdir = root / "tasks" / "ood-holdout-test"
            task_py = (tdir / "tests" / "task.py").read_text(encoding="utf-8")
            pub_py = (tdir / "environment" / "public_cases.py").read_text(encoding="utf-8")
            self.assertIn("def generate_holdout(", task_py)
            self.assertNotIn("generate_holdout", pub_py)
            for rel in ("task.toml", "instruction.md", "README.md", "environment/baseline.py", "tests/baseline_ref.py", "tests/task.py"):
                p = tdir / rel
                p.write_text(p.read_text(encoding="utf-8").replace("TODO", "Completed"), encoding="utf-8")

            # A solver hardcoded only for public shape (256) must fail hidden OOD holdout (384)
            rec = load_problem(tdir)
            val = validate_problem(rec, run_bench=True, min_baseline_batch_s=0.0)
            self.assertTrue(val["holdout_ood"])
            from eab.problem import evaluate_solution
            overfit_sol = (
                "import numpy as np\n"
                "def solve(inp):\n"
                "    if inp['A'].shape[0] != 256:\n"
                "        return np.zeros_like(inp['b'])\n"
                "    return np.linalg.solve(inp['A'], inp['b'])\n"
            )
            ev_bad = evaluate_solution(rec, overfit_sol, "overfit.py", min_step=0.0)
            self.assertFalse(ev_bad["certificate_passed"])


if __name__ == "__main__":
    unittest.main()
