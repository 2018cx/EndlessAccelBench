"""Render the repository's documentation and contribution guide without dependencies."""

from __future__ import annotations

from html import escape
from pathlib import Path
import re
from typing import Any, Dict, List

from eab.site_theme import REPO, command, icon

GUIDES = {"contributing": "Contributing tasks", "evaluation": "Evaluation & metrics", "lifecycle": "Task lifecycle"}


def inline(text: str) -> str:
    """Escape raw HTML and protect code spans inside emphasis."""
    def replace(match: re.Match) -> str:
        token = match.group()
        if token.startswith("`"):
            return "<code>" + token[1:-1] + "</code>"
        if token.startswith("**"):
            return "<strong>" + render(token[2:-2]) + "</strong>"
        return "<em>" + render(token[1:-1]) + "</em>"

    def render(s: str) -> str:
        return re.sub(r"`[^`]+`|\*\*.+?\*\*|\*[^*\n]+\*", replace, s)

    return render(escape(text))


def _markdown(source: str) -> str:
    """Subset used by docs/*.md: headings, paragraphs, nested lists and fenced blocks."""
    lines = source.splitlines()
    parts: List[str] = []
    lists = []
    i = 0

    def close_to(indent: int) -> None:
        while lists and lists[-1][0] > indent:
            parts.append(f"</li></{lists.pop()[1]}>")

    while i < len(lines):
        line = lines[i]
        i += 1
        text = line.strip()
        if not text:
            continue
        indent = len(line) - len(line.lstrip())
        close_to(indent)
        if text.startswith("```"):
            code = []
            while i < len(lines) and lines[i].strip() != "```":
                code.append(lines[i][indent:])
                i += 1
            i += 1
            parts.append(command("\n".join(code)))
            continue
        item = re.match(r"(-|\d+\.)\s+(.+)", text)
        if item:
            tag = "ul" if item[1] == "-" else "ol"
            if lists and lists[-1] == (indent, tag):
                parts.append("</li>")
            else:
                close_to(indent - 1)
                parts.append(f"<{tag}>")
                lists.append((indent, tag))
            parts.append("<li>" + inline(item[2]))
            continue
        close_to(indent - 1)
        heading = re.match(r"(#{1,3})\s+(.+)", text)
        if heading:
            level = len(heading[1]) + 1
            parts.append(f"<h{level}>{inline(heading[2])}</h{level}>")
        elif text != "---":
            parts.append("<p>" + inline(text) + "</p>")
    close_to(-1)
    return "\n".join(parts)


def documentation(root: Path) -> str:
    nav, content = [], []
    for slug, name in GUIDES.items():
        nav.append(f'<a href="#{slug}">{escape(name)}</a>')
        path = root / "docs" / (slug + ".md")
        body = _markdown(path.read_text(encoding="utf-8"))
        content.append(
            f'<article id="{slug}">{body}<a class="link" href="{REPO}/blob/main/docs/{slug}.md">'
            f'View Markdown {icon("out")}</a></article>'
        )
    return f"""<div class="subhead"><p class="kicker">Field guide</p><h1>Documentation</h1></div>
    <div class="manual"><aside><nav aria-label="Documentation">{"".join(nav)}</nav></aside>
    <div class="prose">{"".join(content)}</div></div>"""


def contributors(snap: Dict[str, Any], people: str) -> str:
    counts = snap["counts"]
    tracks = []
    for t in snap["tracks"]:
        count = t["active_count"]
        status = f"{count} verified" if count else "0 verified · First task wanted"
        tracks.append(
            f'<li><strong>{escape(t["label"])}</strong><code>{escape(t["slug"])}</code><span>{status}</span></li>'
        )
    gates = [
        "Cites real literature (DOI/arXiv) or an upstream open-source library bottleneck (zero synthetic Franken-math).",
        "Runs on 1 CPU core under iso-language parity: clean vectorized NumPy/SciPy or locked -O3 C++17 (no OpenMP/Cython/Numba).",
        "Includes an auto-verified worked_sample(), progressive hidden OOD scales (4–12 cases, largest scale dominating runtime), and passes Two-Stage Gatekeeper Absorption (local accessible gatekeeper check + official deepseek-v4.1-flash absorption into 1.00×).",
        "Checks answers with an exact mathematical certificate — never loose np.allclose.",
        "Submits 1 task per PR after a Task Proposal Issue (all model runs are centralized blind sweeps; no external solution PRs).",
    ]
    probes = [
        "Accepts the 1.00× baseline’s own output.",
        "Rejects wrong types and shapes.",
        "Rejects all-zero and constant outputs.",
        "Rejects NaN and infinity.",
        "Rejects 10⁻³ noisy approximations.",
        "Rejects 10⁻⁵ noisy approximations.",
        "Rejects single-field 10⁻² corruption on multi-output returns.",
        "Verifies seed determinism and distinct OOD holdout scaling.",
    ]
    checks = command(
        "eab sync my-task\n"
        "eab check my-task --require-science\n"
        "eab redteam my-task --require-science"
    )
    return f"""<div class="subhead"><p class="kicker">Community</p><h1>Contributors</h1>
    <p class="intro">Propose a real scientific or algorithmic bottleneck with progressive hidden scales, a strong 1.00× baseline, and an unforgeable math certificate.</p></div>
    <h2 class="sr-only">Contribution records</h2>{people}
    <section class="section" id="scope"><h2>What makes a good task?</h2>
      <div class="duo rubric">
        <div><h3>What we look for</h3><ul>
          <li><b>Real-world provenance:</b> Grounded in a published paper (DOI/arXiv + eq.) or real scientific/algorithmic library slow path.</li>
          <li><b>Progressive data scales &amp; gatekeeper-tightened baseline:</b> Vectorized Python or locked <code>-O3</code> C++17 baseline pre-checked against an accessible fast gatekeeper (and absorbed against <code>deepseek-v4.1-flash</code> in Staging so cheap models score ~0% Time Saved), while deeper math unlocks 2×–15×+ across larger scales.</li>
          <li><b>Exact math check:</b> Duality gap, exact LP slackness, KKT/PDE residual, or algebraic invariant.</li>
        </ul></div>
        <div><h3>What we skip</h3><ul>
          <li><b>No synthetic Franken-math:</b> Artificially stitched constraints with no real scientific or systems origin.</li>
          <li><b>No external solution PRs:</b> All model &amp; harness evaluations run centrally in blind sweeps to prevent answer leakage.</li>
          <li><b>No GPU/training infra or slow toy loops:</b> Unvectorized Python loops, artificial delays, and multi-GPU infra are out of scope.</li>
        </ul></div>
      </div>
    </section>
    <section class="section" id="tracks"><h2>Domain tracks</h2>
      <p class="note">{counts["tracks_covered"]} of {counts["tracks_total"]} tracks have a verified task.
      Open a Task Proposal Issue first (serial review: 1 task per PR).</p>
      <ul class="tracks">{"".join(tracks)}</ul>
      <h3>Create a task in 3 commands</h3>
      {command('eab new my-task --track linear-algebra-pde --certificate kkt-implicit-residual --provenance "DOI / arXiv" --proposer @your-handle')}
      <p class="note">Complete <code>environment/baseline.py</code> (or <code>--stack cpp17</code> <code>baseline.cpp</code>), progressive-scale <code>tests/task.py</code>, and <code>README.md</code>, then verify locally:</p>
      {checks}
    </section>
    <section class="section"><h2>Automated PR checks</h2>
      <div class="duo rubric"><div><h3>5 admission gates</h3><ol>{"".join(f"<li>{s}</li>" for s in gates)}</ol></div>
      <div><h3>8 red-team probes</h3><ol>{"".join(f"<li>{s}</li>" for s in probes)}</ol></div></div>
    </section>
    <section class="section"><h2>Technical Report co-authorship</h2>
      <p class="intro">Every verified task carries permanent proposer credit on the leaderboard and in <code>benchmark.json</code>.
      Contributors with <b>2 or more distinct tasks promoted to Verified</b> are invited as <b>Co-Authors</b> on the EndlessAccelBench v1.0 Technical Report (isomorphic variants sharing the same underlying algorithmic mechanism count once; promotion from Staging to Verified requires surviving Gatekeeper Absorption without immediate multi-family saturation and having a verified <b>Reference Oracle</b> — either an Empirical Reference Oracle from Staging blind calibration or, for 0% frontier tasks, a Theoretical Reference Oracle documenting structural/asymptotic headroom beyond a bare BLAS hardware wall).</p>
      <a class="btn primary" href="../docs/#contributing">Read the full guide {icon("arrow")}</a>
    </section>"""
