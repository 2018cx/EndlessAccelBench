"""Render the unranked input challenge pilot independently of benchmark snapshots."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from html import escape
from typing import Any, Dict
from urllib.parse import urlencode

from eab.site_theme import REPO, command, icon, tabs

Row = Dict[str, Any]


def issue_link(template: str, title: str, **fields: str) -> str:
    query = urlencode({"template": template + ".yml", **fields})
    return f'<a class="link" href="{REPO}/issues/new?{escape(query)}">{escape(title)} {icon("out")}</a>'


def _value(case: Row, step: Row) -> str:
    speed = case["conditions"][step["input"]][step["solver"]]["speedup"]
    rounded = Decimal(str(speed)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f'<b class="{"slow" if speed < 1 else "fast"}">{rounded}×</b>'


def feature(pilot: Row) -> str:
    case = pilot["cases"][0]
    stages = "".join(
        f'<span><small>{escape(step["label"])}</small>{_value(case, step)}</span>'
        for step in case["steps"]
    )
    return f"""<a class="feature" href="challenges/">
      <div><p class="kicker">Challenge pilot · {escape(case["name"])}</p>
      <strong>How long does a speedup last? {icon("arrow")}</strong></div>
      <div class="sequence">{stages}</div></a>"""


def _trace(case: Row, trace: list) -> str:
    # The referee alternates two input groups at each of three increasing scales.
    rows = []
    for i, label in enumerate(case["groups"]):
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in trace[i::2])
        rows.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
    return f"""<table class="trace"><caption>{escape(case["diagnostic"])}</caption>
        <thead><tr><th>Input group</th><th>Small</th><th>Medium</th><th>Large</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table>"""


def _illustration(step: Row) -> str:
    if "example_grid" not in step:
        return ""
    numbers = step["example_grid"]
    if sorted(numbers) != list(range(1, 17)):
        raise ValueError("Expected a permutation of the 16 example cells")
    cells = "".join(f"<span>{n}</span>" for n in numbers)
    return f"""<figure class="numbering"><div aria-hidden="true">{cells}</div>
        <figcaption>4 × 4 example<span class="sr-only">. The highlighted neighbors have indices
        {numbers[0]} and {numbers[1]}.</span></figcaption></figure>"""


def _case(case: Row, number: int, pilot_id: str) -> str:
    slug, task = escape(case["id"]), case["task"]
    items, rows = [], []
    for i, step in enumerate(case["steps"], start=1):
        condition = case["conditions"][step["input"]]
        solver = "Original solver" if step["solver"] == "original" else "Repaired solver"
        title = f'<span><span class="step-no">{i:02} · </span>{escape(step["label"])}</span>{_value(case, step)}'
        body = f"""<div class="observation">
          <div class="finding"><div><p class="kicker">{solver} <span>/</span> {escape(condition["label"])}</p>
          <h3>{escape(step["title"])}</h3><p>{escape(step["text"])}</p></div>{_illustration(step)}</div>
          {_trace(case, condition[step["solver"]]["trace"])}</div>"""
        items.append((str(i), title, body))
    for condition in case["conditions"].values():
        rows.append(f'<tr><th scope="row">{escape(condition["label"])}</th>'
                    f'<td>{condition["original"]["speedup"]:.3f}×</td>'
                    f'<td>{condition["repair"]["speedup"]:.3f}×</td></tr>')
    return f"""<section class="section replay" id="{slug}">
      <div class="heading"><p class="kicker">Case {number:02} <span>/</span> {escape(case["name"])}</p>
        <a class="link" href="../#task-{escape(task)}">Task &amp; verifier {icon("arrow")}</a></div>
      <h2>{escape(case["question"])}</h2>
      {tabs(slug, case["name"] + " experiment steps", items)}
      <details class="paired"><summary>Compare all measurements {icon("plus")}</summary>
        <table><thead><tr><th>Inputs</th><th>Original</th><th>Repaired</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table></details>
      <div class="prompt"><p><b>Open question</b> {escape(case["next"])}</p>
        <div class="actions">{issue_link("input_challenge", "Challenge this task", task_id=task, reference=pilot_id + "/" + slug)}
        {issue_link("repair_idea", "Suggest a repair", task_id=task, reference=pilot_id + "/" + slug)}</div>
      </div></section>"""


def _records(records: list) -> str:
    """Only curated public fields belong in the downloadable issue register."""
    fields = {"task", "revision", "reference", "result", "credit", "kind"}
    seen, rows = set(), []
    for row in records:
        issue = row["issue"]
        if (set(row) != fields | {"issue"} or type(issue) is not int or issue <= 0 or issue in seen
                or row["kind"] not in ("challenge", "repair")
                or not all(isinstance(row[k], str) and row[k].strip() for k in fields)):
            raise ValueError(f"Invalid or duplicate challenge record for issue {issue}")
        seen.add(issue)
        item = {k: escape(row[k]) for k in fields}
        rows.append(f"""<li><a class="link" href="{REPO}/issues/{issue}">#{issue} · {item['kind'].title()} {icon("out")}</a>
          <b>{item['credit']}</b><p>{item['result']}</p>
          <small>{item['task']} · {item['revision']} · follows {item['reference']}</small></li>""")
    if not rows:
        return ""
    return f'<section class="section" id="records"><h2>Community results</h2><ol class="records">{"".join(rows)}</ol></section>'


def challenges(pilot: Row, records: list) -> str:
    example = command('pip install -e ".[science]"\npython challenges/public_cases.py')
    cases = "".join(_case(case, i, pilot["id"]) for i, case in enumerate(pilot["cases"], start=1))
    total = sum(c["certified_per_solver"] for case in pilot["cases"] for c in case["conditions"].values())
    revision = escape(pilot["revision"])
    return f"""<div class="subhead challenge-head">
      <p class="kicker">Input challenges <span>/</span> Pilot · {escape(pilot["suite"])} · Unranked</p>
      <h1>How long does a <em>speedup</em> last?</h1>
      <p class="intro">Two solvers lost their speed advantage on new inputs. Every answer still passed the same mathematical checks. We kept each challenging input as a test for the next repair.</p>
      <div class="actions"><a class="link" href="#toeplitz">Block Toeplitz {icon("down")}</a>
        <a class="link" href="#eit">Tomography {icon("down")}</a>
        <a class="link" href="#contribute">Join the next round {icon("down")}</a></div>
      </div>
      <p class="note">Select a step to inspect the recorded run. Each number compares a solver with the
      baseline on the same inputs. <b class="slow">Below 1×</b> means slower. The original and repaired solvers both passed on all {total} cases.</p>
      {cases}
      {_records(records)}
      <section class="section" id="contribute">
        <p class="kicker">Community</p><h2>Join the next round</h2>
        <p class="note">One public example is enough to start. You can participate without access to a private solver.</p>
        <div class="join">
          <div><h3>Challenge a speedup</h3><p>Change one feature of a public input. Explain what stays valid and which assumption might fail.</p>
          {issue_link("input_challenge", "Submit an input")}</div>
          <div><h3>Propose a repair</h3><p>Link a case or issue. Describe an algorithmic change and a new input that could disprove your idea. Keep solver code private.</p>
          {issue_link("repair_idea", "Share an idea")}</div>
          <div><h3>Bring a new problem</h3><p>Start from a bottleneck in published research or open-source software. Propose a baseline and a mathematical check.</p>
          {issue_link("task_proposal", "Propose a task")}</div>
        </div>
        <h3>What happens after submission?</h3>
        <p class="note">Maintainers check the input, rerun the baseline and solver on fresh cases, and report the outcome in the issue.
        Reproduced challenges join the regression set for that task. Later repairs face the original inputs, earlier challenges and a new test.
        The record credits the input author and the repair author separately. Pilot results stay off the leaderboard.</p>
        <div class="actions"><a class="link" href="{REPO}/blob/main/CONTRIBUTING.md#input-challenges">Review and credit rules {icon("out")}</a>
        <a class="link" href="records.json">Community records (JSON) {icon("down")}</a>
        {issue_link("certificate_challenge", "Report a verifier or baseline defect")}</div>
        <h3>Try the public inputs</h3>
        <p class="note">From a local checkout, run the baseline and unchanged verifier on the transformed examples.
        The private solvers and their timings are excluded from this check.</p>
        {example}
        <a class="link" href="{REPO}/blob/main/challenges/public_cases.py">View the transformations {icon("out")}</a>
      </section>
      <section class="section pilot-method" id="method">
        <h2>Measurement notes</h2>
        <p class="note">{escape(pilot["method"])} Each condition covers two groups at three sizes.
        The rounds measure timing variation on one sample. They do not establish a worst-case bound.</p>
        <p class="note">{escape(pilot["provenance"])} The repairs carry no model credit.
        These observations are separate from the blind evaluations.</p>
        <div class="actions"><a class="link" href="pilot.json" download>Download pilot data (JSON) {icon("down")}</a>
        <a class="link" href="{REPO}/tree/{revision}">Suite at {revision[:7]} {icon("out")}</a>
        <span class="fine">{escape(pilot["date"])} · {escape(pilot["environment"])}</span></div>
      </section>"""
