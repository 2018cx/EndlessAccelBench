"""Static website & JSON API generator (`eab site`) for EndlessAccelBench."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from eab.benchmark import load_benchmark_snapshot
from eab.site_theme import FAVICON_TAGS, LOGO_SVG, SITE_CSS


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _render_models_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return '<p class="sec-sub">No model runs recorded yet.</p>'
    body = []
    for idx, r in enumerate(rows, start=1):
        pct = r["limit_proximity_pct"]
        body.append(
            "<tr>"
            f'<td class="num">{idx}</td>'
            f'<td><code>{_esc(r["model"])}</code></td>'
            f'<td class="num"><div class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:{min(100.0, pct):.1f}%"></div></div><span>{pct:.1f}%</span></div></td>'
            f'<td class="num"><strong>{r["geomean_speedup"]:.2f}×</strong></td>'
            f'<td class="num">{r["attempted_geomean_speedup"]:.2f}×</td>'
            f'<td class="num">{r["peak_speedup"]:.2f}×</td>'
            f'<td class="num">{r["limits_held"]}</td>'
            f'<td class="num">{r["tasks_accelerated"]}/{r["tasks_total"]}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="num">#</th><th>Model</th><th class="num">Proximity to Limit</th>'
        '<th class="num">Benchmark Geomean</th><th class="num">Attempted Geomean</th>'
        '<th class="num">Peak Speedup</th><th class="num">Limits Held</th><th class="num">Tasks &gt;1×</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def _render_harnesses_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return '<p class="sec-sub">No agent harness runs recorded yet.</p>'
    body = []
    for idx, r in enumerate(rows, start=1):
        pct = r["limit_proximity_pct"]
        body.append(
            "<tr>"
            f'<td class="num">{idx}</td>'
            f'<td><strong>{_esc(r["label"])}</strong> <span class="sec-sub">(<code>{_esc(r["harness"])}</code>)</span></td>'
            f'<td class="num"><div class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:{min(100.0, pct):.1f}%"></div></div><span>{pct:.1f}%</span></div></td>'
            f'<td class="num"><strong>{r["geomean_speedup"]:.2f}×</strong></td>'
            f'<td class="num">{r["attempted_geomean_speedup"]:.2f}×</td>'
            f'<td class="num">{r["peak_speedup"]:.2f}×</td>'
            f'<td class="num">{r["limits_held"]}</td>'
            f'<td class="num">{r["tasks_accelerated"]}/{r["tasks_total"]}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="num">#</th><th>Agent Harness</th><th class="num">Proximity to Limit</th>'
        '<th class="num">Benchmark Geomean</th><th class="num">Attempted Geomean</th>'
        '<th class="num">Peak Speedup</th><th class="num">Limits Held</th><th class="num">Tasks &gt;1×</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def _render_pairs_table(rows: List[Dict[str, Any]]) -> str:
    if not rows:
        return '<p class="sec-sub">No (Harness × Model) pair runs recorded yet.</p>'
    body = []
    for idx, r in enumerate(rows, start=1):
        pct = r["limit_proximity_pct"]
        body.append(
            "<tr>"
            f'<td class="num">{idx}</td>'
            f'<td><code>{_esc(r["harness"])}</code></td>'
            f'<td><code>{_esc(r["model"])}</code></td>'
            f'<td class="num"><div class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:{min(100.0, pct):.1f}%"></div></div><span>{pct:.1f}%</span></div></td>'
            f'<td class="num"><strong>{r["geomean_speedup"]:.2f}×</strong></td>'
            f'<td class="num">{r["peak_speedup"]:.2f}×</td>'
            f'<td class="num">{r["limits_held"]}</td>'
            f'<td class="num">{r["tasks_accelerated"]}/{r["tasks_total"]}</td>'
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="num">#</th><th>Harness</th><th>Model</th><th class="num">Proximity to Limit</th>'
        '<th class="num">Benchmark Geomean</th><th class="num">Peak Speedup</th>'
        '<th class="num">Limits Held</th><th class="num">Tasks &gt;1×</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def _render_contributors_table(proposers: List[Dict[str, Any]], solvers: List[Dict[str, Any]]) -> str:
    p_rows = []
    for idx, p in enumerate(proposers, start=1):
        aff = f' <span class="sec-sub">({_esc(p["affiliation"])})</span>' if p.get("affiliation") else ""
        p_rows.append(
            "<tr>"
            f'<td class="num">{idx}</td>'
            f'<td><strong>{_esc(p["proposer"])}</strong>{aff}</td>'
            f'<td class="num">{p["active_problems"]}</td>'
            f'<td class="num">{len(p["tracks"])}</td>'
            f'<td class="num">{p["max_unlocked_speedup"]:.2f}×</td>'
            "</tr>"
        )
    s_rows = []
    for idx, s in enumerate(solvers, start=1):
        agents = ", ".join(s.get("agents", ())[:2])
        s_rows.append(
            "<tr>"
            f'<td class="num">{idx}</td>'
            f'<td><strong>{_esc(s["solver"])}</strong></td>'
            f'<td class="num">{s["limits_held"]}</td>'
            f'<td class="num">{s["limit_proximity_pct"]:.1f}%</td>'
            f'<td class="num"><strong>{s["geomean_speedup"]:.2f}×</strong></td>'
            f'<td class="num">{s["peak_speedup"]:.2f}×</td>'
            f'<td><span class="sec-sub">{_esc(agents)}</span></td>'
            "</tr>"
        )
    p_html = (
        '<h3 style="font-size:15px;margin:4px 0 8px;">Task Proposers (Initial Baseline &amp; Certificate Authors)</h3>'
        '<div class="table-wrap" style="margin-bottom:18px;"><table><thead><tr>'
        '<th class="num">#</th><th>Contributor</th><th class="num">Active Tasks</th>'
        '<th class="num">Tracks</th><th class="num">Best Speedup Unlocked</th>'
        f'</tr></thead><tbody>{"".join(p_rows)}</tbody></table></div>'
    )
    s_html = (
        '<h3 style="font-size:15px;margin:4px 0 8px;">Limit Holders &amp; Speedup Contributors</h3>'
        '<div class="table-wrap"><table><thead><tr>'
        '<th class="num">#</th><th>Contributor</th><th class="num">Limits Held</th>'
        '<th class="num">Proximity</th><th class="num">Benchmark Geomean</th><th class="num">Peak Speedup</th><th>Harness / Model</th>'
        f'</tr></thead><tbody>{"".join(s_rows)}</tbody></table></div>'
    )
    return p_html + s_html


def _render_task_card(p: Dict[str, Any]) -> str:
    leader = p.get("leader")
    best_x = p["best_known_speedup"]
    timing_str = ""
    if p.get("baseline_ms") and p.get("best_solution_ms"):
        timing_str = f'{p["baseline_ms"]:.1f} ms → {p["best_solution_ms"]:.2f} ms'
    elif p.get("baseline_ms"):
        timing_str = f'baseline {p["baseline_ms"]:.1f} ms'
    else:
        timing_str = "baseline 1.00×"

    holder_str = f'by {leader["solver"]} ({leader["badge"]})' if leader else "awaiting first >1.0× record"
    pool_badge = (
        '<span class="badge badge-accent">Verified</span>'
        if p.get("pool") == "verified"
        else ('<span class="badge badge-amber">Staging</span>' if p.get("pool") == "staging" else "")
    )
    tier_badge = f'<span class="badge">{_esc(p.get("tier_label", ""))}</span>' if p.get("tier_label") else ""
    groups_badge = (
        f'<span class="badge">groups: {_esc(", ".join(p["timing_groups"]))}</span>'
        if p.get("timing_groups")
        else ""
    )
    method_html = ""
    if leader and leader.get("method"):
        method_html = (
            f'<div style="font-size:13px;color:var(--muted);">'
            f'<strong>Current Best-Known Limit ({best_x:.2f}×):</strong> {_esc(leader["method"])} '
            f'<span class="sec-sub">— {_esc(leader["solver"])} · <code>{_esc(leader["badge"])}</code></span></div>'
        )
    return (
        f'<details class="task-card" data-track="{_esc(p["track"])}">'
        "<summary>"
        '<div class="task-main">'
        f'<div class="task-id">{_esc(p["id"])}</div>'
        f'<div class="task-desc">{_esc(p["description"])}</div>'
        '<div class="task-tags">'
        f"{pool_badge}"
        f'<span class="badge badge-blue">{_esc(p["track_label"])}</span>'
        f'<span class="badge badge-accent">{_esc(p["certificate_label"])}</span>'
        f"{tier_badge}"
        f'<span class="badge">proposer: {_esc(p["proposer"])}</span>'
        f"{groups_badge}"
        "</div>"
        "</div>"
        '<div class="task-metrics">'
        "<div>"
        f'<div class="metric-big">{best_x:.2f}×</div>'
        f'<div class="metric-sub">best known ({_esc(timing_str)})</div>'
        f'<div class="metric-sub">{_esc(holder_str)}</div>'
        "</div>"
        "</div>"
        "</summary>"
        '<div class="task-body">'
        f"{method_html}"
        f'<div class="task-prose">{_esc(p["instruction"])}</div>'
        "<div>"
        '<div class="sec-sub" style="margin-bottom:6px;">Proposer\'s Initial Baseline (<code>environment/baseline.py</code>, 1.00× reference):</div>'
        f'<pre class="code">{_esc(p["baseline_code"])}</pre>'
        "</div>"
        "</div>"
        "</details>"
    )


def build_site(repo_root: Path, out_dir: Path) -> Path:
    snap = load_benchmark_snapshot(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark.json").write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    counts = snap["counts"]
    active = snap["active_problems"]
    staging = snap.get("staging_problems", [])
    retired = snap["retired_problems"]
    boards = snap["leaderboards"]
    blind_models = boards.get("blind_models") or boards["models"]
    blind_harnesses = boards.get("blind_harnesses") or boards["harnesses"]
    blind_pairs = boards.get("blind_pairs") or boards["pairs"]
    peak_overall = max(
        [*(p["best_known_speedup"] for p in active), *(r["peak_speedup"] for r in blind_pairs)],
        default=1.0,
    )

    tracks_html = "".join(
        '<div class="track-card">'
        f'<div class="track-title">{_esc(t["label"])}</div>'
        '<div class="track-meta">'
        f'<code>{_esc(t["slug"])}</code>'
        f'<span><strong>{t["active_count"]}</strong> active'
        + (f' · best {t["best_speedup"]:.2f}×' if t["active_count"] else " · open for tasks")
        + "</span></div></div>"
        for t in snap["tracks"]
    )

    tasks_html = "".join(_render_task_card(p) for p in active)
    staging_section = ""
    if staging:
        stg_cards = "".join(_render_task_card(p) for p in staging)
        staging_section = (
            "<section>"
            '<div class="sec-hdr"><h2>Staging / Candidate Queue</h2>'
            '<span class="sec-sub">Community PRs awaiting adversarial red-teaming &amp; multi-agent calibration before entering Verified</span></div>'
            f'<div class="task-list">{stg_cards}</div>'
            "</section>"
        )
    retired_section = ""
    if retired:
        ret_cards = "".join(_render_task_card(p) for p in retired)
        retired_section = (
            "<section>"
            '<div class="sec-hdr"><h2>Retired / Saturated Archive</h2>'
            '<span class="sec-sub">Dynamically removed from active evaluation once saturated near physical floor</span></div>'
            f'<div class="task-list">{ret_cards}</div>'
            "</section>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EndlessAccelBench — Agents' Endless Acceleration Benchmark</title>
  {FAVICON_TAGS}
  <style>{SITE_CSS}</style>
</head>
<body>
  <nav class="nav">
    <div class="nav-inner">
      <a class="brand" href="#">
        <span class="logo">{LOGO_SVG}</span>
        <span>EndlessAccelBench</span>
      </a>
      <div class="nav-links">
        <a href="#leaderboards">Leaderboards</a>
        <a href="#tasks">Active Tasks ({counts["active"]})</a>
        <a href="#tracks">6 Domain Tracks</a>
        <a href="#gates">TBS Quality Gates</a>
        <a href="benchmark.json">JSON</a>
        <a href="https://github.com/Halley-Lab/EndlessAccelBench" target="_blank" rel="noopener">GitHub</a>
      </div>
    </div>
  </nav>

  <main class="wrap">
    <header class="hero">
      <div class="eyebrow">Harbor Format · Mathematical Certificates · Dynamic Endless Rotation</div>
      <h1>EndlessAccelBench: Agents' Endless Acceleration on Certified Algorithmic Problems</h1>
      <p class="lead">
        An open-ended, Harbor-native benchmark evaluating <strong>all Models</strong> and <strong>all Agent Harnesses</strong>
        on single-thread algorithmic acceleration. Every task starts from a proposer-supplied clean vectorized
        <code>baseline.py</code> (<code>1.00×</code>) guarded by a mathematical certificate (primal-dual gap, KKT residual,
        exact discrete slackness, or arbitrary-precision oracle — never loose <code>allclose</code>). We measure raw
        <strong>Speedup (×)</strong> and how closely each model or agent approaches the best-known limit; tasks that truly
        saturate near the physical floor are dynamically retired as new challenges enter.
      </p>
      <div class="stats">
        <div class="stat"><div class="stat-val">{counts["active"]}</div><div class="stat-lbl">Active Harbor Tasks</div></div>
        <div class="stat"><div class="stat-val">{peak_overall:.2f}×</div><div class="stat-lbl">Highest Verified Speedup</div></div>
        <div class="stat"><div class="stat-val">{len(blind_models)}</div><div class="stat-lbl">Blind-Evaluated Models</div></div>
        <div class="stat"><div class="stat-val">{len(blind_harnesses)}</div><div class="stat-lbl">Blind-Evaluated Harnesses</div></div>
        <div class="stat"><div class="stat-val">{counts["tracks_covered"]}/{counts["tracks_total"]}</div><div class="stat-lbl">Domain Tracks Seeded</div></div>
      </div>
    </header>

    <section id="leaderboards">
      <div class="sec-hdr">
        <h2>Controlled Blind Leaderboards: Models &amp; Agent Harnesses</h2>
        <span class="sec-sub">Single-session air-gapped blind runs from <code>1.00×</code> baseline, ranked by Proximity to Best-Known Limit (%) &amp; Geomean Speedup (×)</span>
      </div>
      <div class="tabs" role="tablist">
        <button class="tab-btn active" onclick="switchTab('models', this)">Models ({len(blind_models)})</button>
        <button class="tab-btn" onclick="switchTab('harnesses', this)">Agent Harnesses ({len(blind_harnesses)})</button>
        <button class="tab-btn" onclick="switchTab('pairs', this)">Model × Harness ({len(blind_pairs)})</button>
        <button class="tab-btn" onclick="switchTab('arena', this)">All-Time Arena Limits ({len(boards["pairs"])})</button>
        <button class="tab-btn" onclick="switchTab('contributors', this)">Contributors ({len(boards["proposers"]) + len(boards["solvers"])})</button>
      </div>
      <div id="panel-models" class="panel active">{_render_models_table(blind_models)}</div>
      <div id="panel-harnesses" class="panel">{_render_harnesses_table(blind_harnesses)}</div>
      <div id="panel-pairs" class="panel">{_render_pairs_table(blind_pairs)}</div>
      <div id="panel-arena" class="panel">{_render_pairs_table(boards["pairs"])}</div>
      <div id="panel-contributors" class="panel">{_render_contributors_table(boards["proposers"], boards["solvers"])}</div>
    </section>

    <section id="tasks">
      <div class="sec-hdr">
        <h2>Active Benchmark Tasks (Harbor Format)</h2>
        <span class="sec-sub">Click any task to inspect its Harbor <code>instruction.md</code>, certificate, and proposer <code>baseline.py</code></span>
      </div>
      <div class="task-list">{tasks_html}</div>
    </section>

    <section id="tracks">
      <div class="sec-hdr">
        <h2>6 Domain Tracks — Call for Task Contributions</h2>
        <span class="sec-sub">Scaffold a Harbor task with <code>eab new &lt;task-id&gt; --track &lt;slug&gt; --certificate &lt;type&gt;</code></span>
      </div>
      <div class="tracks-grid">{tracks_html}</div>
    </section>

    <section id="gates">
      <div class="sec-hdr">
        <h2>TBS-Style Quality &amp; Security Gates</h2>
        <span class="sec-sub">Every task PR is audited automatically by <code>eab check</code> &amp; <code>eab review</code> and reviewed by maintainers</span>
      </div>
      <div class="gates-grid">
        <div class="gate-card">
          <div class="gate-num">Gate 1 · Harbor Isolation</div>
          <div class="gate-title">Air-Gapped 1-CPU Container</div>
          <div class="gate-text">Standard Harbor <code>task.toml</code> (<code>cpus = 1</code>, <code>allow_internet = false</code>). Hidden holdout seeds and tamper-proof <code>baseline_ref.py</code> stay strictly inside <code>/tests</code>.</div>
        </div>
        <div class="gate-card">
          <div class="gate-num">Gate 2 · Initial Baseline</div>
          <div class="gate-title">Clean Idiomatic 1.00× Reference</div>
          <div class="gate-text">Proposers supply a clean vectorized <code>baseline.py</code> in the <code>25 ms – 10 s</code> window. Artificial delays, toy Python loops, and Cython/Numba escapes are prohibited.</div>
        </div>
        <div class="gate-card">
          <div class="gate-num">Gate 3 · Math Certificate</div>
          <div class="gate-title">Zero Tolerance for Loose allclose</div>
          <div class="gate-text">Verifiers check primal-dual duality gaps, KKT/operator residuals, exact rational slackness, or 50-digit Decimal oracles so agents cannot trade accuracy for speed.</div>
        </div>
        <div class="gate-card">
          <div class="gate-num">Gate 4 · Endless Rotation</div>
          <div class="gate-title">Retire Saturated Tasks Dynamically</div>
          <div class="gate-text">Once frontier agents push a task to its single-thread BLAS/hardware floor, maintainers retire it via <code>eab retire</code> so the active benchmark never saturates.</div>
        </div>
      </div>
    </section>

    {staging_section}
    {retired_section}

    <footer>
      <span>EndlessAccelBench v{_esc(snap["version"])} · Built in Harbor format by <a class="link" href="https://github.com/Halley-Lab">Halley-Lab</a></span>
      <span>Run with Harbor: <code>harbor run -p tasks -a &lt;agent&gt; -m &lt;model&gt;</code> · Local referee: <code>eab check</code></span>
    </footer>
  </main>

  <script>
    function switchTab(name, btn) {{
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('panel-' + name).classList.add('active');
      btn.classList.add('active');
    }}
  </script>
</body>
</html>
"""
    index_path = out_dir / "index.html"
    index_path.write_text(page, encoding="utf-8")
    return index_path
