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
        "Isolate Harbor on one CPU with no GPU or internet access.",
        "Lock an idiomatic 1.00× baseline with a 25 ms to 10 s batch time.",
        "Certify correctness on hidden cases with an explicit mathematical bound.",
        "Audit the sandbox, prompt, documentation and verifier for leaks or unsafe code.",
        "Check for duplicate tasks and disclose proposer, model, harness and effort.",
    ]
    probes = [
        "Accept the baseline’s own output.",
        "Reject malformed types and containers.",
        "Reject zero and constant answers.",
        "Reject NaN and infinity.",
        "Reject coarse perturbations at 10⁻³.",
        "Reject smaller perturbations at 10⁻⁵.",
    ]
    checks = command("eab check my-task --require-science\neab redteam my-task --require-science")
    return f"""<div class="subhead"><p class="kicker">Community</p><h1>Contributors</h1>
    <p class="intro">Proposers set the baseline and write the mathematical certificate.
    Solvers push the best-known speedup higher.</p></div>
    <h2 class="sr-only">Contribution records</h2>{people}
    <section class="section" id="tracks"><h2>Domain tracks</h2>
      <p class="note">{counts["tracks_covered"]} of {counts["tracks_total"]} tracks have a verified task.
      We welcome proposals in every track, especially those awaiting a first task. There are no fixed per-track quotas.</p>
      <ul class="tracks">{"".join(tracks)}</ul>
      <h3>Start a proposal</h3>
      {command("eab new my-task --track signal-statistics --certificate operator-invariant --proposer @your-handle")}
      <p class="note">Complete the task files, run both checks and open a pull request. New tasks enter staging for calibration.</p>
      {checks}
    </section>
    <section class="section"><h2>Review rubric</h2>
      <div class="duo rubric"><div><h3>5 TBS-inspired gates</h3><ol>{"".join(f"<li>{s}</li>" for s in gates)}</ol></div>
      <div><h3>6 red-team probes</h3><ol>{"".join(f"<li>{s}</li>" for s in probes)}</ol></div></div>
    </section>
    <section class="section"><h2>Technical Report co-authorship</h2>
      <p class="intro">Accepted tasks carry permanent proposer credit. Contributors whose tasks meet the v1.0 release bar
      are invited to co-author the EndlessAccelBench Technical Report or receive core contributor acknowledgment.</p>
      <a class="btn primary" href="../docs/#contributing">Read the contributing guide {icon("arrow")}</a>
    </section>"""
