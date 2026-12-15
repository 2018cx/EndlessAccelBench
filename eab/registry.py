"""Canonical registry and attribution parser/validator for EndlessAccelBench harnesses and models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,47}$")
HANDLE_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
PROBLEM_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+){1,12}$")

RESERVED_MODELS = ("none", "undisclosed")
NON_TIER_EFFORTS = frozenset({"", "unavailable", "default", "none", "auto"})
EFFORT_SUFFIX_RE = re.compile(r"-(?:minimal|low|medium|high|xhigh|ultra|max|extended|persistent|ultrathink)$")
IDENTITY_FIELDS = ("harness", "model", "agent")
RUN_FIELDS = ("reasoning_effort", "primary_model", "run_parameters")
ATTRIBUTION_FIELDS = (*IDENTITY_FIELDS, *RUN_FIELDS, "runs")
ATTRIBUTION_SCHEMA = 1

_QUALIFIER_RE = re.compile(
    r"\s*\((?:ai[- ]assisted|human[- ](?:assisted|guided)|assisted)\)\s*$",
    re.IGNORECASE,
)
_PAREN_MODEL_RE = re.compile(r"^([^(]+?)\s*\(([^()]+)\)$")
_HUMAN_TOKENS = {"human", "pure human", "hand computation"}
_BAD_VALUES = {"", "?", "tbd", "n/a", "none", "null", "unknown", "model or human"}
_BAD_AFFILIATIONS = {"?", "tbd", "todo", "n/a", "none", "null", "unknown", "your university or lab"}

FORMS_HINT = (
    "use either 'agent: human' (if no AI was used) or report each AI harness/model pair "
    "(e.g. harness: \"codex\", model: \"gpt-6.3-astra\", reasoning_effort: \"xhigh\")"
)


def check_problem_id(problem_id: str) -> None:
    if not PROBLEM_ID_RE.fullmatch(problem_id or "") or len(problem_id) > 64:
        raise ValueError(
            f"invalid problem id {problem_id!r}: use lowercase kebab-case words (e.g. 'sparse-cholesky-preconditioner')."
        )


def check_handle(handle: str, field_name: str, where: str) -> None:
    clean = (handle or "").strip()
    if not HANDLE_RE.fullmatch(clean):
        raise ValueError(f"{where}: {field_name} must be a GitHub handle starting with '@' (got {handle!r}).")


def clean_affiliation(val: Any, where: str) -> str:
    if val is None or val == "":
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{where}: 'affiliation' must be a string (or omit it).")
    if "\n" in val or "\r" in val:
        raise ValueError(f"{where}: 'affiliation' must be a single line of at most 120 characters.")
    clean = " ".join(val.split())
    if not clean:
        return ""
    if len(clean) > 120:
        raise ValueError(f"{where}: 'affiliation' must be a single line of at most 120 characters.")
    low = clean.lower()
    if low in _BAD_AFFILIATIONS or "todo" in low or (clean.startswith("<") and clean.endswith(">")):
        raise ValueError(
            f"{where}: invalid placeholder affiliation {clean!r}; enter your institution or omit 'affiliation'."
        )
    return clean


def attribution_fields(source: Mapping[str, Any], *, python: bool = False) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    for key in ATTRIBUTION_FIELDS:
        value = source.get(key.upper() if python else key)
        if value not in ("", None):
            fields[key] = value
    return fields


def model_key(name: str) -> str:
    return re.sub(r"[\s._-]+", "", (name or "").strip().lower())


@lru_cache(maxsize=1)
def load_registry() -> Dict[str, Any]:
    path = Path(__file__).with_name("registry.json")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _lookup_tables() -> Tuple[Dict[str, str], Dict[str, str], frozenset]:
    reg = load_registry()
    h_map: Dict[str, str] = {}
    for slug, info in reg.get("harnesses", {}).items():
        for raw in (slug, info.get("label", ""), *info.get("aliases", ())):
            k = model_key(raw)
            if k:
                h_map[k] = slug
    m_map: Dict[str, str] = {}
    for slug, info in reg.get("models", {}).items():
        for raw in (slug, info.get("label", ""), *info.get("aliases", ())):
            k = model_key(raw)
            if k:
                m_map[k] = slug
    fams = frozenset(model_key(f) for f in reg.get("families", ()) if model_key(f))
    return h_map, m_map, fams


def canonical(kind: str, raw: str) -> Tuple[str, bool]:
    h_map, m_map, _ = _lookup_tables()
    clean = _QUALIFIER_RE.sub("", (raw or "").strip()).strip()
    if not clean:
        return "", False
    table = h_map if kind == "harness" else m_map
    k = model_key(clean)
    if k in table:
        return table[k], True
    return clean, False


def harness_info(slug: str) -> Dict[str, Any]:
    return dict(load_registry().get("harnesses", {}).get(slug, {}))


def harness_label(slug: str) -> str:
    return str(harness_info(slug).get("label") or slug)


def is_non_llm_harness(slug: str) -> bool:
    return harness_info(slug).get("llm") is False


def is_model_opaque_harness(slug: str) -> bool:
    return harness_info(slug).get("model_opaque") is True


def is_family_name(raw: str) -> bool:
    _, _, fams = _lookup_tables()
    k = model_key(raw)
    return bool(k and k in fams)


def is_scored_model(model: str) -> bool:
    m = (model or "").strip().lower()
    return bool(m) and m not in RESERVED_MODELS and m not in _HUMAN_TOKENS


def normalize_effort(effort: Optional[str]) -> str:
    return (effort or "").strip().lower()


def effort_rank(effort: Optional[str]) -> int:
    order = {
        "": 0,
        "none": 0,
        "unavailable": 1,
        "minimal": 2,
        "low": 3,
        "medium": 4,
        "auto": 5,
        "default": 5,
        "high": 6,
        "xhigh": 7,
        "extended": 8,
        "max": 8,
        "ultra": 9,
        "ultrathink": 9,
        "persistent": 10,
    }
    return order.get(normalize_effort(effort), 5)


def format_model_tier(model: str, effort: Optional[str]) -> str:
    e = normalize_effort(effort)
    if not model or not is_scored_model(model) or e in NON_TIER_EFFORTS:
        return model
    return f"{model} ({e})"


@dataclass(frozen=True)
class Attribution:
    human: bool
    harnesses: Tuple[str, ...] = ()
    models: Tuple[str, ...] = ()
    legacy: str = ""
    reasoning_efforts: Tuple[Optional[str], ...] = ()
    primary_model: str = ""
    run_parameters: Tuple[Dict[str, Any], ...] = ()

    def run_disclosure(self) -> Dict[str, Any]:
        slots = []
        for index, (harness, model) in enumerate(self.pairs):
            effort = self.reasoning_efforts[index] if index < len(self.reasoning_efforts) else None
            if effort:
                status = "unavailable" if effort == "unavailable" else "reported"
            elif is_model_opaque_harness(harness) or is_non_llm_harness(harness):
                status = "exempt"
            else:
                status = "not_reported"
            slot: Dict[str, Any] = {
                "harness": harness,
                "model": model,
                "reasoning_effort": effort,
                "effort_status": status,
            }
            if index < len(self.run_parameters) and self.run_parameters[index]:
                slot["run_parameters"] = self.run_parameters[index]
            slots.append(slot)
        return {"human": self.human, "runs": slots, "primary_model": self.primary_model or None}

    @property
    def pairs(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(zip(self.harnesses, self.models))

    @property
    def scored_pairs(self) -> List[Tuple[str, str]]:
        return [] if self.human else [(h, m) for h, m in self.pairs if h and is_scored_model(m)]

    @property
    def scored_triples(self) -> List[Tuple[str, str, str]]:
        if self.human:
            return []
        out: List[Tuple[str, str, str]] = []
        for idx, (h, m) in enumerate(self.pairs):
            if h and is_scored_model(m):
                eff = normalize_effort(self.reasoning_efforts[idx] if idx < len(self.reasoning_efforts) else None)
                out.append((h, m, eff))
        return out

    @property
    def scored_model_tiers(self) -> List[Tuple[str, str]]:
        if self.human:
            return []
        out: List[Tuple[str, str]] = []
        for idx, (_, m) in enumerate(self.pairs):
            if is_scored_model(m):
                eff = normalize_effort(self.reasoning_efforts[idx] if idx < len(self.reasoning_efforts) else None)
                out.append((m, eff))
        return list(dict.fromkeys(out))

    @property
    def display_pairs(self) -> List[Tuple[str, str]]:
        if self.human:
            return []
        out: List[Tuple[str, str]] = []
        for idx, (h, m) in enumerate(self.pairs):
            eff = self.reasoning_efforts[idx] if idx < len(self.reasoning_efforts) else None
            out.append((h, format_model_tier(m, eff)))
        return out

    @property
    def scored_models(self) -> List[str]:
        return list(dict.fromkeys(m for _, m in self.pairs if is_scored_model(m)))

    @property
    def scored_harnesses(self) -> List[str]:
        return list(dict.fromkeys(h for h, _ in self.pairs if h))

    def display(self) -> str:
        if self.human:
            return "human"
        if self.display_pairs:
            return " + ".join(f"{h}/{m}" if h and m else (h or m) for h, m in self.display_pairs)
        return self.legacy

    def badges(self) -> List[str]:
        if self.human:
            return ["human"]
        return [f"{h}/{m}" if h and m and h.lower() != m.lower() else (m or h) for h, m in self.display_pairs]


def _get_ci(fields: Mapping[str, Any], name: str) -> Any:
    for k in (name, name.upper(), name.lower()):
        if k in fields and fields[k] is not None:
            return fields[k]
    return ""


def _split_csv(raw: str) -> List[str]:
    return [p.strip() for p in raw.split(",")]


def _check_line_field(val: Any, name: str, where: str) -> str:
    if val == "" or val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{where}: '{name}' must be a string; {FORMS_HINT}.")
    clean = val.strip()
    if "\n" in clean or "\r" in clean or len(clean) > 120:
        raise ValueError(f"{where}: '{name}' must be a single line of at most 120 characters.")
    return clean


def _expand_runs(fields: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    raw = _get_ci(fields, "runs")
    if raw == "":
        return fields
    if any(_get_ci(fields, k) != "" for k in (*IDENTITY_FIELDS, "reasoning_effort", "run_parameters")):
        raise ValueError(f"{where}: put harness, model, reasoning_effort and run_parameters inside runs.")
    try:
        runs = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise ValueError(f"{where}: runs must be a JSON array: {exc}") from exc
    if not isinstance(runs, list) or not 1 <= len(runs) <= 3:
        raise ValueError(f"{where}: runs must contain one to three harness/model entries.")
    allowed = {"harness", "model", "reasoning_effort", "run_parameters"}
    for r in runs:
        if not isinstance(r, dict) or set(r) - allowed:
            raise ValueError(f"{where}: invalid run fields.")
        for k in ("harness", "model"):
            if not isinstance(r.get(k), str) or not r[k].strip() or "," in r[k]:
                raise ValueError(f"{where}: each run needs one {k}.")
    expanded: Dict[str, Any] = {k: ", ".join(r[k] for r in runs) for k in ("harness", "model")}
    expanded["primary_model"] = _get_ci(fields, "primary_model")
    expanded["reasoning_effort"] = ",".join(r.get("reasoning_effort", "") for r in runs)
    if any("run_parameters" in r for r in runs):
        expanded["run_parameters"] = [r.get("run_parameters", {}) for r in runs]
    return expanded


def _with_run_settings(attr: Attribution, fields: Mapping[str, Any], where: str, required: bool) -> Attribution:
    effort = _check_line_field(_get_ci(fields, "reasoning_effort"), "reasoning_effort", where)
    primary = _check_line_field(_get_ci(fields, "primary_model"), "primary_model", where)
    params = _get_ci(fields, "run_parameters")
    n = len(attr.pairs)
    if not n:
        if effort or primary or params != "":
            raise ValueError(f"{where}: run settings require an AI attribution.")
        return attr

    efforts = _split_csv(effort.lower()) if effort else []
    if efforts and len(efforts) != n:
        raise ValueError(f"{where}: reasoning_effort needs one value per harness/model pair, in the same order.")
    for i, (harness, model) in enumerate(attr.pairs):
        if not efforts or not efforts[i]:
            if required and not is_model_opaque_harness(harness) and not is_non_llm_harness(harness):
                raise ValueError(
                    f"{where}: reasoning_effort is required for {harness}/{model}. "
                    "Report the selected setting or 'unavailable' if the tool does not expose it."
                )
        elif not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", efforts[i]) or efforts[i] in {"unknown", "todo", "tbd"}:
            raise ValueError(f"{where}: invalid reasoning_effort {efforts[i]!r}.")

    if primary:
        primary, _ = canonical("model", primary)
        if primary not in [m for _, m in attr.pairs if is_scored_model(m)]:
            raise ValueError(f"{where}: primary_model must name a disclosed model in this contribution.")

    configs: List[Dict[str, Any]] = []
    if params != "":
        try:
            data = json.loads(params) if isinstance(params, str) else params
            configs = [data] if isinstance(data, dict) else data
            if not isinstance(configs, list) or len(configs) != n or not all(isinstance(c, dict) for c in configs):
                raise ValueError("expected one object per harness/model pair")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: invalid run_parameters: {exc}") from exc
    return replace(
        attr,
        reasoning_efforts=tuple(e or None for e in efforts),
        primary_model=primary,
        run_parameters=tuple(configs),
    )


def check_attribution(
    fields: Mapping[str, Any],
    where: str,
    *,
    strict: bool = False,
) -> Tuple[Attribution, List[str]]:
    fields = _expand_runs(fields, where)
    h_str = _check_line_field(_get_ci(fields, "harness"), "harness", where)
    m_str = _check_line_field(_get_ci(fields, "model"), "model", where)
    a_str = _check_line_field(_get_ci(fields, "agent"), "agent", where)
    warnings: List[str] = []

    if (h_str or m_str) and a_str:
        raise ValueError(f"{where}: cannot set both 'agent' and 'harness'/'model'; {FORMS_HINT}.")

    if a_str and not h_str and not m_str:
        if a_str.lower() == "human":
            return Attribution(human=True, legacy="human"), warnings
        raise ValueError(f"{where}: invalid 'agent' value {a_str!r}; {FORMS_HINT}.")

    if h_str or m_str:
        if not h_str or not m_str:
            raise ValueError(f"{where}: both 'harness' and 'model' are required together; {FORMS_HINT}.")
        for fname, val in (("harness", h_str), ("model", m_str)):
            if "/" in val or "+" in val:
                raise ValueError(f"{where}: '{fname}' must not contain '/' or '+' (use comma-separated slugs).")
        h_raws = _split_csv(h_str)
        m_raws = _split_csv(m_str)
        if any(not p for p in h_raws) or any(not p for p in m_raws):
            raise ValueError(f"{where}: empty item in comma-separated 'harness'/'model'.")
        if len(h_raws) > 3 or len(m_raws) > 3:
            raise ValueError(f"{where}: at most 3 comma-separated entries are allowed.")
        if len(h_raws) != len(m_raws):
            raise ValueError(f"{where}: 'harness' ({len(h_raws)}) and 'model' ({len(m_raws)}) counts must match.")

        hs: List[str] = []
        ms: List[str] = []
        for h_raw, m_raw in zip(h_raws, m_raws):
            if h_raw.lower() in _BAD_VALUES or "todo" in h_raw.lower():
                raise ValueError(f"{where}: invalid harness {h_raw!r}; {FORMS_HINT}.")
            h_slug, h_known = canonical("harness", h_raw)
            if not SLUG_RE.fullmatch(h_slug):
                raise ValueError(f"{where}: invalid harness slug {h_raw!r}.")
            if strict and not h_known:
                warnings.append(f"{where}: unknown harness `{h_slug}` — consider adding it to `eab/registry.json`.")

            m_low = m_raw.lower()
            if m_low == "none":
                if not is_non_llm_harness(h_slug):
                    raise ValueError(f"{where}: model 'none' is only valid for non-LLM harnesses, not {h_slug!r}.")
                hs.append(h_slug)
                ms.append("none")
                continue
            if m_low == "undisclosed":
                if not is_model_opaque_harness(h_slug):
                    raise ValueError(f"{where}: model 'undisclosed' is only valid for model-opaque harnesses.")
                hs.append(h_slug)
                ms.append("undisclosed")
                continue
            if m_low in _BAD_VALUES or "todo" in m_low:
                raise ValueError(f"{where}: invalid model {m_raw!r}; {FORMS_HINT}.")
            m_slug, m_known = canonical("model", m_raw)
            if is_family_name(m_raw) or is_family_name(m_slug) or len(model_key(m_slug)) < 2:
                raise ValueError(f"{where}: model {m_raw!r} is a bare family name; specify the concrete model slug.")
            if not SLUG_RE.fullmatch(m_slug):
                raise ValueError(f"{where}: invalid model slug {m_raw!r}.")
            if strict and EFFORT_SUFFIX_RE.search(m_slug):
                raise ValueError(
                    f"{where}: model {m_raw!r} embeds a reasoning-effort suffix; use 'reasoning_effort' instead."
                )
            if strict and not m_known:
                if not any(ch.isdigit() or ch == "-" for ch in m_slug):
                    raise ValueError(f"{where}: unknown model {m_slug!r} must include a version/variant.")
                warnings.append(f"{where}: unknown model `{m_slug}` — consider adding it to `eab/registry.json`.")
            hs.append(h_slug)
            ms.append(m_slug)

        attr = Attribution(human=False, harnesses=tuple(hs), models=tuple(ms))
        if strict and len(set(attr.pairs)) != len(attr.pairs):
            raise ValueError(f"{where}: list each harness/model pair once.")
        return _with_run_settings(attr, fields, where, required=strict), warnings

    raise ValueError(f"{where}: missing attribution; {FORMS_HINT}.")


def registry_summary_for_site() -> Dict[str, Any]:
    reg = load_registry()
    out_h: Dict[str, Dict[str, Any]] = {}
    for slug, info in reg.get("harnesses", {}).items():
        row: Dict[str, Any] = {}
        if info.get("label"):
            row["label"] = info["label"]
        if info.get("model_opaque"):
            row["model_opaque"] = True
        if info.get("documented_model"):
            row["documented_model"] = info["documented_model"]
        if row:
            out_h[slug] = row
    return {"harnesses": out_h}
