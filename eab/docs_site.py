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
        "Runs on 1 CPU core with no GPU, no internet, and no Cython/Numba.",
        "Starts from a clean, vectorized 1.00× NumPy/SciPy baseline (15 ms – 10 s).",
        "Checks answers with a real mathematical condition — never loose np.allclose.",
        "Passes static security and sandbox checks with no leaked test seeds.",
        "Brings a new algorithmic bottleneck (not a one-line textbook library call) and discloses AI/human authorship.",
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
    <p class="intro">Propose an algorithmic bottleneck with a clean 1.00× baseline and a strict math check — or push the fastest known speedup higher.</p></div>
    <h2 class="sr-only">Contribution records</h2>{people}
    <section class="section" id="scope"><h2>What makes a good task?</h2>
      <div class="duo rubric">
        <div><h3>What we look for</h3><ul>
          <li><b>Pure algorithmic headroom:</b> A clean 1.00× NumPy/SciPy baseline that can still run 2×–50×+ faster with a smarter mathematical idea.</li>
          <li><b>Exact math check:</b> Duality gap, KKT/operator residual, conservation law, or high-precision reference.</li>
          <li><b>3 files to write:</b> <code>eab new</code> generates the Harbor container scaffold; you mainly write <code>baseline.py</code>, <code>task.py</code>, and the problem description.</li>
        </ul></div>
        <div><h3>What we skip</h3><ul>
          <li><b>No GPU or training infra:</b> Multi-GPU training, serving pipelines, and CUDA/Triton kernels belong in infra/kernel benchmarks, not here.</li>
          <li><b>No slow toy baselines:</b> Unvectorized Python loops or artificial delays are rejected.</li>
          <li><b>No textbook one-liners:</b> Problems already solved optimally by one standard <code>scipy</code> call.</li>
        </ul></div>
      </div>
    </section>
    <section class="section" id="tracks"><h2>Domain tracks</h2>
      <p class="note">{counts["tracks_covered"]} of {counts["tracks_total"]} tracks have a verified task.
      Novel non-duplicate bottlenecks are welcome across every track; there are no fixed per-track quotas.</p>
      <ul class="tracks">{"".join(tracks)}</ul>
      <h3>Create a task in 3 commands</h3>
      {command("eab new my-task --track signal-statistics --certificate operator-invariant --proposer @your-handle")}
      <p class="note">Fill in <code>environment/baseline.py</code>, <code>tests/task.py</code>, and <code>README.md</code>, then verify locally and open a pull request:</p>
      {checks}
    </section>
    <section class="section"><h2>Automated PR checks</h2>
      <div class="duo rubric"><div><h3>5 automated checks</h3><ol>{"".join(f"<li>{s}</li>" for s in gates)}</ol></div>
      <div><h3>8 red-team probes</h3><ol>{"".join(f"<li>{s}</li>" for s in probes)}</ol></div></div>
    </section>
    <section class="section"><h2>Technical Report co-authorship</h2>
      <p class="intro">Every verified task carries permanent proposer credit on the leaderboard and in <code>benchmark.json</code>.
      Technical Report co-authorship versus contributor acknowledgment is determined during the v1.0 release review based on overall verified contribution scope and calibration quality.</p>
      <a class="btn primary" href="../docs/#contributing">Read the full guide {icon("arrow")}</a>
    </section>"""
