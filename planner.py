"""planner.py — LLM-driven RunPlan builder for make_demo.py.

Given the master prompt (whatever the user typed) and the list of TrueForge
agents actually available on the server, ask an LLM to produce an executable
RunPlan describing:

    - which agents to call, in what order, with what task text
    - which URLs the screen-recording should visit for each of the 4 beats
    - whether a synthetic local artifact page should be rendered, and from
      which stage's output

The planner runs in TWO phases:

    Phase A — plan_run()          runs BEFORE any stage. Picks intent,
                                  complexity, target_duration_s, stages,
                                  artifact spec, narration topic, and a
                                  PROVISIONAL set of beats. The beats are
                                  best-effort guesses; the reconciler pass
                                  will refine them once the stages have
                                  actually produced output.

    Phase B — reconcile_beats()   runs AFTER all stages complete and the
                                  artifact has been rendered. Given each
                                  stage's real reply_text plus the artifact
                                  contents, re-picks beats 1..3 with full
                                  knowledge of what the pipeline actually
                                  produced. Beat 0 is always trace_viewer.
                                  Hard-fails on parse errors — caller must
                                  handle. No silent fallback.

The rest of the pipeline in make_demo.py is generic and works off of the plan.
No book-specific / GitHub-specific / markdown-specific code lives here — those
are just examples of what a valid plan can describe.

Public API:
    plan_run(master_prompt, github_user, agents, model, openai_client) -> RunPlan
    reconcile_beats(plan, stage_records, artifact_text, model, openai_client) -> list[Beat]
    default_book_plan(github_user, max_books) -> RunPlan   # safety fallback
    render_plan_for_log(plan) -> str                        # pretty-print
    render_beats_for_log(beats, title) -> str               # pretty-print
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Public dataclass schema
# ---------------------------------------------------------------------------
@dataclass
class Stage:
    agent: str
    task: str
    output_role: str


@dataclass
class Artifact:
    filename: str            # e.g. "artifact.html"
    title: str
    source_role: str         # must match some stage's output_role
    renderer: str = "markdown"   # "markdown" | "raw"


@dataclass
class Beat:
    """
    kind:
      "trace_viewer"  → always http://localhost:8000/
      "artifact"      → always http://localhost:8000/{plan.artifact.filename}
      "external_url"  → real page on the internet.
                        If source == "planner": use `url` directly.
                        If source == "stage":   extract from stage_records[stage_index]
                                                using `url_hint` as a substring hint.
    """
    kind: str
    label: str = ""
    url: Optional[str] = None
    source: Optional[str] = None       # "planner" | "stage"
    stage_index: Optional[int] = None
    url_hint: Optional[str] = None     # e.g. "linkedin.com", "github.com"


@dataclass
class RunPlan:
    intent: str
    narration_topic: str
    stages: list[Stage] = field(default_factory=list)
    beats: list[Beat] = field(default_factory=list)
    artifact: Optional[Artifact] = None
    # NEW: complexity + planner-decided target duration for the finished demo.
    # complexity ∈ {"simple", "medium", "complex"}; target_duration_s is
    # clamped to [15.0, 45.0] by _validate_and_repair.
    complexity: str = "medium"
    target_duration_s: float = 25.0

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.artifact is None:
            d["artifact"] = None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "RunPlan":
        stages = [Stage(**s) for s in d.get("stages", [])]
        beats = [Beat(**b) for b in d.get("beats", [])]
        art_d = d.get("artifact")
        artifact = Artifact(**art_d) if art_d else None
        complexity = str(d.get("complexity") or "medium").strip().lower()
        if complexity not in ("simple", "medium", "complex"):
            complexity = "medium"
        try:
            target = float(d.get("target_duration_s") or 25.0)
        except (TypeError, ValueError):
            target = 25.0
        return cls(
            intent=d.get("intent") or "",
            narration_topic=d.get("narration_topic") or "",
            stages=stages,
            beats=beats,
            artifact=artifact,
            complexity=complexity,
            target_duration_s=target,
        )


# ---------------------------------------------------------------------------
# Well-known URL templates — used when the planner asks for a hint-based
# stage-extracted URL but the stage's reply text doesn't actually contain
# any URL matching the hint. We synthesize a plausible one so the video
# doesn't fall back to some random unrelated page.
# ---------------------------------------------------------------------------
KNOWN_HOST_TEMPLATES: dict[str, str] = {
    "linkedin.com":     "https://www.linkedin.com/in/{user}",
    "github.com":       "https://github.com/{user}",
    "twitter.com":      "https://twitter.com/{user}",
    "x.com":            "https://x.com/{user}",
    "news.ycombinator": "https://news.ycombinator.com/user?id={user}",
    "stackoverflow":    "https://stackoverflow.com/users/{user}",
    "amazon":           "https://www.amazon.com/",
    "oreilly":          "https://www.oreilly.com/",
    "bookshop":         "https://bookshop.org/",
}


def templated_url_for_hint(hint: str, github_user: str) -> Optional[str]:
    if not hint:
        return None
    hint_l = hint.lower()
    for key, tmpl in KNOWN_HOST_TEMPLATES.items():
        if key in hint_l:
            return tmpl.format(user=github_user)
    return None


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------
_SYSTEM_PROMPT = """You plan a short screen-recording demo of a multi-agent run.

You are given:
  - A MASTER PROMPT describing what the user wants the agents to accomplish.
  - A GITHUB_USER string (may or may not be relevant depending on the prompt).
  - A list of AGENTS actually configured on this TrueForge server. You may
    ONLY pick from these agent names. Each agent may include a short
    description; if not, infer capability from the name.

You MUST return strict JSON matching this schema exactly:

{
  "intent": "<one short kebab-case label, e.g. hiring-assessment, book-recs, hn-summary>",
  "narration_topic": "<one sentence describing what happens, present tense>",
  "complexity": "<simple | medium | complex>",
  "target_duration_s": <float, 15.0 .. 45.0>,
  "stages": [
    {
      "agent": "<one of the given agent names>",
      "task": "<the full instruction to send to that agent as a user message>",
      "output_role": "<short snake_case symbolic key for this stage's output>"
    },
    ...  1 to 3 stages
  ],
  "beats": [
    { "kind": "trace_viewer",  "label": "local trace log" },
    { "kind": "external_url",  "label": "<short label>",
      "source": "planner", "url": "https://..." },
    { "kind": "external_url",  "label": "<short label>",
      "source": "stage", "stage_index": <0-based index into stages>,
      "url_hint": "<substring like linkedin.com, or empty for first URL in reply>" },
    { "kind": "artifact",      "label": "<short label>" }
  ],
  "artifact": {
    "filename": "artifact.html",
    "title": "<H1 for the local artifact page>",
    "source_role": "<must match one of the output_role values above>",
    "renderer": "markdown"
  }
}

Complexity rubric — pick honestly based on the master prompt:
  - simple  → 15..20s, 1 stage. Single lookup or one-shot summary.
  - medium  → 22..30s, 2 stages. Gather then analyse/produce.
  - complex → 32..45s, 2 or 3 stages. Multiple external URLs, comparison,
              cross-referencing, or a judgment call.
Set target_duration_s inside the band that matches your chosen complexity.

Stage rules:
  - `stages` has 1..3 entries. Prefer 2 stages when the master prompt naturally
    splits into "gather" then "analyse/produce". Use 3 stages only when the
    prompt genuinely needs it (e.g. compare two sources then synthesise).
  - Later stage tasks MAY reference earlier stage outputs by writing
    `{<output_role>}` in the task string — those placeholders will be replaced
    at runtime with the earlier stage's reply text. Example: if stage 1 has
    output_role "profile", stage 2's task may contain "PROFILE:\\n{profile}".

Beat rules — pick URLs that VISUALLY PROVE what the agents did. Beats should
tell the story a viewer can watch:
  - `beats` MUST have exactly 4 entries. Beat 0 SHOULD be `trace_viewer`.
    The last beat SHOULD be `artifact` if you set an artifact, else another
    `external_url`. The middle beats are the story.
  - IMPORTANT: your beat list is PROVISIONAL. A second planner pass runs
    after the stages complete and re-selects beats 1..3 with full access to
    each stage's real output plus the rendered artifact. Emit reasonable
    defaults so a mid-pipeline abort still has a viewable plan, but do not
    over-invest in URL specifics you cannot verify yet. When in doubt,
    prefer topic-based search URLs (google.com/search?q=...) over guessing
    a specific canonical URL that may not appear in stage output.
  - ANY public URL is fair game. Do NOT default to books, GitHub, or LinkedIn
    unless the master prompt actually calls for them. Good examples:
      * Google search results: "https://www.google.com/search?q=<url-encoded query>"
      * Google Maps: "https://www.google.com/maps/place/<place>"
      * YouTube search or a specific video
      * Wikipedia articles
      * Hacker News threads / users
      * arXiv abstracts
      * Twitter/X profiles or tweets
      * Stack Overflow questions
      * Product pages, news articles, docs, blog posts
      * The developer's personal site
    Pick what a curious human would actually open to verify each stage.
  - `external_url` with `source: "planner"` needs a concrete `url` (full
    https URL). Use this when YOU already know the URL from the master prompt.
  - `external_url` with `source: "stage"` needs `stage_index` and `url_hint`.
    `url_hint` is a SUBSTRING match against URLs found in that stage's reply
    (e.g. "linkedin.com", "arxiv.org"). Empty string means "first URL in the
    reply". Use this when the agent's own output is expected to contain the
    URL to visit.
  - `artifact` beat may be null / omitted if the run doesn't produce a
    synthetic local page. In that case ALL 4 beats must be trace_viewer or
    external_url.

Artifact rules:
  - `artifact.source_role` MUST match one of the stages' output_role values.
  - The renderer "markdown" wraps the stage's reply_text with an H1 titled
    `artifact.title` and renders it as markdown. Use "raw" only when the stage
    already returns HTML.

Style:
  - Everything the user could care about — the developer, the topic, the
    verdict — should be reflected somewhere in the plan. Don't be generic;
    let the master prompt drive the specifics.
  - Return the JSON object only. No commentary.
"""


def _build_user_prompt(master_prompt: str, github_user: str,
                       agents: list[dict[str, Any]]) -> str:
    lines = [
        f"MASTER PROMPT:\n{master_prompt.strip()}",
        "",
        f"GITHUB_USER: {github_user}",
        "",
        "AGENTS AVAILABLE (JSON list; you MAY only pick names from here):",
    ]
    slim = []
    for a in agents:
        slim.append({
            "name": a.get("name", ""),
            "description": (a.get("description") or a.get("desc")
                            or a.get("summary") or "").strip()[:400],
        })
    lines.append(json.dumps(slim, indent=2, ensure_ascii=False))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lenient JSON parser (mirrors the one in make_demo.py, kept local so this
# module is self-contained).
# ---------------------------------------------------------------------------
def _escape_control_chars_in_strings(s: str) -> str:
    result: list[str] = []
    in_str = False
    escape = False
    for ch in s:
        if in_str:
            if escape:
                result.append(ch)
                escape = False
                continue
            if ch == "\\":
                result.append(ch)
                escape = True
                continue
            if ch == '"':
                in_str = False
                result.append(ch)
                continue
            if ch == "\n":
                result.append("\\n"); continue
            if ch == "\r":
                result.append("\\r"); continue
            if ch == "\t":
                result.append("\\t"); continue
            result.append(ch)
        else:
            if ch == '"':
                in_str = True
            result.append(ch)
    return "".join(result)


def _parse_json_lenient(content: str) -> dict[str, Any]:
    if not content:
        return {}
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.DOTALL)
    if fenced:
        content = fenced.group(1)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = content[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            try:
                return json.loads(_escape_control_chars_in_strings(candidate))
            except json.JSONDecodeError:
                pass
    return {}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class PlanValidationError(ValueError):
    pass


def _validate_and_repair(raw: dict[str, Any],
                         available_agent_names: list[str]) -> RunPlan:
    """Turn a raw JSON dict into a validated RunPlan. Raises on unrecoverable."""
    if not isinstance(raw, dict):
        raise PlanValidationError("plan is not a JSON object")

    intent = str(raw.get("intent") or "").strip() or "demo"
    narration_topic = str(raw.get("narration_topic") or "").strip() \
        or "The pipeline runs the requested task and shows its output."

    # Complexity: {simple, medium, complex}, default medium.
    complexity = str(raw.get("complexity") or "").strip().lower()
    if complexity not in ("simple", "medium", "complex"):
        complexity = "medium"

    # Target duration: clamp to [15, 45]; if missing, default by complexity.
    complexity_defaults = {"simple": 18.0, "medium": 25.0, "complex": 38.0}
    try:
        target_duration = float(raw.get("target_duration_s"))
    except (TypeError, ValueError):
        target_duration = complexity_defaults[complexity]
    if target_duration < 15.0:
        target_duration = 15.0
    if target_duration > 45.0:
        target_duration = 45.0

    stages_raw = raw.get("stages") or []
    if not isinstance(stages_raw, list) or not stages_raw:
        raise PlanValidationError("plan has no stages")

    stages: list[Stage] = []
    seen_roles: set[str] = set()
    for i, s in enumerate(stages_raw[:3]):
        if not isinstance(s, dict):
            raise PlanValidationError(f"stage {i} is not an object")
        agent = str(s.get("agent") or "").strip()
        task = str(s.get("task") or "").strip()
        role = str(s.get("output_role") or "").strip() or f"stage_{i+1}"
        if not agent:
            raise PlanValidationError(f"stage {i} has no agent")
        if agent not in available_agent_names:
            raise PlanValidationError(
                f"stage {i} picked unknown agent '{agent}'. "
                f"Available: {', '.join(available_agent_names)}"
            )
        if not task:
            raise PlanValidationError(f"stage {i} has no task text")
        # de-dupe roles
        base_role = role
        n = 1
        while role in seen_roles:
            n += 1
            role = f"{base_role}_{n}"
        seen_roles.add(role)
        stages.append(Stage(agent=agent, task=task, output_role=role))

    # Artifact (optional)
    art_raw = raw.get("artifact")
    artifact: Optional[Artifact] = None
    if isinstance(art_raw, dict) and art_raw:
        source_role = str(art_raw.get("source_role") or "").strip()
        if source_role and source_role not in seen_roles:
            # Try to remap to last stage's role rather than fail.
            source_role = stages[-1].output_role
        if source_role:
            filename = str(art_raw.get("filename") or "artifact.html").strip()
            if "/" in filename or "\\" in filename:
                filename = "artifact.html"
            if not filename.endswith(".html"):
                filename = filename + ".html"
            title = str(art_raw.get("title") or "Result").strip()
            renderer = str(art_raw.get("renderer") or "markdown").strip().lower()
            if renderer not in ("markdown", "raw"):
                renderer = "markdown"
            artifact = Artifact(
                filename=filename,
                title=title,
                source_role=source_role,
                renderer=renderer,
            )

    # Beats — clamp/pad to 4
    beats_raw = raw.get("beats") or []
    beats: list[Beat] = []
    if isinstance(beats_raw, list):
        for b in beats_raw[:4]:
            if not isinstance(b, dict):
                continue
            kind = str(b.get("kind") or "").strip()
            label = str(b.get("label") or "").strip()
            if kind == "trace_viewer":
                beats.append(Beat(kind="trace_viewer",
                                  label=label or "local trace log"))
            elif kind == "artifact":
                if artifact is None:
                    # Beat asks for artifact but plan has none → make one from
                    # the last stage so the beat isn't dead.
                    artifact = Artifact(
                        filename="artifact.html",
                        title=intent.replace("-", " ").title(),
                        source_role=stages[-1].output_role,
                        renderer="markdown",
                    )
                beats.append(Beat(kind="artifact",
                                  label=label or "local result page"))
            elif kind == "external_url":
                source = str(b.get("source") or "").strip()
                if source == "planner":
                    url = str(b.get("url") or "").strip()
                    if not url.startswith(("http://", "https://")):
                        continue  # skip garbage
                    beats.append(Beat(kind="external_url", label=label,
                                      source="planner", url=url))
                elif source == "stage":
                    si = b.get("stage_index")
                    try:
                        si_int = int(si)
                    except (TypeError, ValueError):
                        continue
                    if si_int < 0 or si_int >= len(stages):
                        continue
                    hint = str(b.get("url_hint") or "").strip()
                    beats.append(Beat(kind="external_url", label=label,
                                      source="stage", stage_index=si_int,
                                      url_hint=hint))
                else:
                    # unknown source → skip
                    continue

    # Pad to 4 beats if planner returned fewer.
    if not beats:
        beats.append(Beat(kind="trace_viewer", label="local trace log"))
    while len(beats) < 4:
        if artifact is not None and not any(b.kind == "artifact" for b in beats):
            beats.append(Beat(kind="artifact", label="local result page"))
        else:
            # Fill with a generic github profile beat as a safe default.
            beats.append(Beat(
                kind="external_url", label="context",
                source="planner",
                url="https://github.com/",
            ))
    beats = beats[:4]

    return RunPlan(
        intent=intent,
        narration_topic=narration_topic,
        stages=stages,
        beats=beats,
        artifact=artifact,
        complexity=complexity,
        target_duration_s=target_duration,
    )


# ---------------------------------------------------------------------------
# The planner call
# ---------------------------------------------------------------------------
def plan_run(
    master_prompt: str,
    github_user: str,
    agents: list[dict[str, Any]],
    model: str,
    openai_client: Any,
) -> RunPlan:
    """
    Ask the LLM to produce a RunPlan. Raises on unrecoverable failure — caller
    should catch and fall back to default_book_plan().
    """
    available = [a.get("name") for a in agents if a.get("name")]
    if not available:
        raise PlanValidationError("no agents available on TrueForge server")

    user_prompt = _build_user_prompt(master_prompt, github_user, agents)

    def _call(**extra: Any) -> str:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: list[dict[str, Any]] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.4},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.4},
        {},
    ]

    last_err: Optional[Exception] = None
    for extra in attempts:
        try:
            content = _call(**extra)
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
        if not content:
            continue
        try:
            raw = _parse_json_lenient(content)
            if not raw:
                raw = json.loads(content)  # last-ditch strict parse
            return _validate_and_repair(raw, available)
        except (json.JSONDecodeError, PlanValidationError) as e:
            last_err = e
            continue

    raise PlanValidationError(
        f"planner failed after all attempts; last error: {last_err}"
    )


# ---------------------------------------------------------------------------
# Phase B: post-run beat reconciliation
# ---------------------------------------------------------------------------
class ReconcilerError(RuntimeError):
    """Raised when the phase-B reconciler cannot produce a valid final beat list.

    Callers should treat this as a hard-fail — no silent fallback.
    """


_RECONCILE_SYSTEM_PROMPT = """You are the second-pass beat planner for a short
screen-recording demo of a multi-agent run.

Phase A already produced the plan (intent, stages, artifact spec, provisional
beats). The stages HAVE NOW EXECUTED. You are given their real reply text,
plus the rendered contents of the local artifact page. Your job is to pick
the FINAL four beats the screen recorder will visit, using that real evidence.

You MUST return strict JSON in this schema — nothing else, no commentary:

{
  "beats": [
    { "kind": "trace_viewer", "label": "local trace log" },
    { ... beat 1 ... },
    { ... beat 2 ... },
    { ... beat 3 ... }
  ],
  "notes": "<one short sentence explaining any change from the provisional beats>"
}

Beat schemas (identical to phase A):

  trace_viewer:
    { "kind": "trace_viewer", "label": "<short label>" }

  artifact:
    { "kind": "artifact", "label": "<short label>" }
    Only valid if the plan actually declares an artifact.

  external_url (planner-supplied URL, most common in phase B):
    { "kind": "external_url", "label": "<short label>",
      "source": "planner", "url": "https://..." }

  external_url (extracted from a stage's reply text at record time):
    { "kind": "external_url", "label": "<short label>",
      "source": "stage", "stage_index": <0-based>,
      "url_hint": "<substring, or empty for first URL in reply>" }

Hard rules:
  - Return EXACTLY 4 beats. No more, no fewer.
  - Beat 0 MUST be kind="trace_viewer". Never anything else. This is locked.
  - Beats 1..3 are yours to choose freely. You may keep the provisional
    picks, replace them, or reorder them.
  - Every external_url with source="planner" MUST have a fully-qualified
    https:// URL. No relative paths, no placeholders.
  - Every external_url with source="stage" MUST reference a valid
    stage_index (0..N-1 where N is the number of stages in the plan).

Choice guidance — you now know what each stage actually produced:
  - Prefer real, viewable URLs that appear in a stage's reply_text. If a
    stage output mentions "https://github.com/foo/bar" and that repo is
    publicly viewable, use it.
  - Use the `artifact` beat when the alternative would be a login wall,
    404, private repo, rate-limited page, or generally-unviewable URL.
    Signals of unviewable: the task said "create a PRIVATE repo", the
    URL is a paid product page requiring login, the domain is behind
    auth (internal tools, jira, notion, etc.).
  - If no stage produced a concrete URL for a beat's topic, fall back
    to a Google search URL for the most informative query you can build
    from the stage output. Format:
        https://www.google.com/search?q=<url-encoded query>
  - Distinct beats should show DISTINCT pages. Don't repeat the same URL
    across multiple beats.
  - Ordering matters — the beats will play in order over the narration.
    Put the "gather" beats before the "produce" / "verdict" beats.
  - Match beat labels to what the viewer will see (3-8 words each). Not
    "external_url" — something like "NVIDIA DGX Spark page" or
    "GitHub repo list".

Style:
  - Return the JSON object only. No prose outside the JSON.
"""


def _reconcile_beat_from_dict(
    b: dict[str, Any],
    n_stages: int,
    has_artifact: bool,
) -> Optional[Beat]:
    """
    Validate one raw beat dict from the reconciler. Returns None if the
    beat is malformed — caller will treat that as a hard error.
    """
    if not isinstance(b, dict):
        return None
    kind = str(b.get("kind") or "").strip()
    label = str(b.get("label") or "").strip()
    if kind == "trace_viewer":
        return Beat(kind="trace_viewer", label=label or "local trace log")
    if kind == "artifact":
        if not has_artifact:
            return None
        return Beat(kind="artifact", label=label or "local result page")
    if kind == "external_url":
        source = str(b.get("source") or "").strip()
        if source == "planner":
            url = str(b.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                return None
            return Beat(kind="external_url", label=label,
                        source="planner", url=url)
        if source == "stage":
            si = b.get("stage_index")
            try:
                si_int = int(si)
            except (TypeError, ValueError):
                return None
            if si_int < 0 or si_int >= n_stages:
                return None
            hint = str(b.get("url_hint") or "").strip()
            return Beat(kind="external_url", label=label,
                        source="stage", stage_index=si_int,
                        url_hint=hint)
    return None


def _truncate_for_prompt(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    head = text[: max_chars - 40]
    return head + f"\n... [truncated, {len(text) - len(head)} more chars]"


def _build_reconcile_user_prompt(
    plan: RunPlan,
    stage_records: list[dict[str, Any]],
    artifact_text: Optional[str],
) -> str:
    n_stages = len(plan.stages)
    lines: list[str] = []
    lines.append(f"PLAN INTENT     : {plan.intent}")
    lines.append(f"PLAN TOPIC      : {plan.narration_topic}")
    lines.append(f"COMPLEXITY      : {plan.complexity}")
    lines.append(f"TARGET DURATION : {plan.target_duration_s:.1f}s")
    lines.append(f"STAGE COUNT     : {n_stages}")

    if plan.artifact:
        lines.append(
            f"ARTIFACT        : {plan.artifact.filename} "
            f"(from role='{plan.artifact.source_role}', "
            f"renderer={plan.artifact.renderer}) "
            f"titled '{plan.artifact.title}'"
        )
        lines.append(
            "                  Local URL at record time: "
            f"http://localhost:8000/{plan.artifact.filename}"
        )
    else:
        lines.append("ARTIFACT        : (none — do NOT emit an 'artifact' beat)")

    lines.append("")
    lines.append("PROVISIONAL BEATS (from phase A — you may keep, change, or reorder):")
    for i, b in enumerate(plan.beats):
        lines.append(f"  [{i}] {_beat_to_summary(b)}")

    lines.append("")
    lines.append("STAGES + THEIR REAL OUTPUTS (verbatim, truncated):")
    for i, r in enumerate(stage_records):
        agent = r.get("agent") or ""
        role = r.get("output_role") or ""
        task = _truncate_for_prompt(r.get("task") or "", 400)
        reply = _truncate_for_prompt(r.get("reply_text") or "", 2000)
        lines.append(f"  --- stage {i} (agent={agent}, role={role}) ---")
        lines.append(f"  TASK: {task}")
        lines.append(f"  REPLY:\n{reply}")

    if artifact_text is not None:
        lines.append("")
        lines.append("RENDERED ARTIFACT CONTENTS (first ~1500 chars):")
        lines.append(_truncate_for_prompt(artifact_text, 1500))

    lines.append("")
    lines.append("Return the final beats now. Remember: exactly 4, beat 0 is trace_viewer.")
    return "\n".join(lines)


def _beat_to_summary(b: Beat) -> str:
    if b.kind == "trace_viewer":
        return f"trace_viewer '{b.label}'"
    if b.kind == "artifact":
        return f"artifact '{b.label}'"
    if b.kind == "external_url":
        if b.source == "planner":
            return f"external_url planner url={b.url} '{b.label}'"
        return (
            f"external_url from stage[{b.stage_index}] "
            f"hint='{b.url_hint}' '{b.label}'"
        )
    return f"unknown-kind={b.kind}"


def reconcile_beats(
    plan: RunPlan,
    stage_records: list[dict[str, Any]],
    artifact_text: Optional[str],
    model: str,
    openai_client: Any,
) -> list[Beat]:
    """
    Phase B — post-run beat reconciliation. Called AFTER every stage has
    executed and the artifact (if any) has been rendered.

    stage_records: list of dicts, one per stage, in stage-index order. Each
        must have at least the keys: agent, task, reply_text, output_role.
        (This is the same shape stored in the trace files.)
    artifact_text: rendered contents of the local artifact page (markdown
        source or HTML body text), or None if the plan has no artifact.
    Returns exactly 4 validated Beat objects.
    Raises ReconcilerError on any failure — caller must not silently
    fall back.
    """
    n_stages = len(plan.stages)
    if n_stages == 0:
        raise ReconcilerError("plan has no stages; nothing to reconcile from")

    system_prompt = _RECONCILE_SYSTEM_PROMPT
    user_prompt = _build_reconcile_user_prompt(plan, stage_records, artifact_text)

    def _call(**extra: Any) -> str:
        resp = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: list[dict[str, Any]] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.3},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.3},
    ]

    last_err: Optional[Exception] = None
    content = ""
    for extra in attempts:
        try:
            content = _call(**extra)
        except Exception as e:  # noqa: BLE001
            last_err = e
            content = ""
            continue
        if content:
            break

    if not content:
        raise ReconcilerError(
            f"reconciler API call returned no content "
            f"(last error: {last_err})"
        )

    raw = _parse_json_lenient(content)
    if not raw:
        try:
            raw = json.loads(content)
        except json.JSONDecodeError as e:
            raise ReconcilerError(
                f"reconciler reply is not valid JSON: {e}. "
                f"Raw content head: {content[:200]!r}"
            )

    beats_raw = raw.get("beats")
    if not isinstance(beats_raw, list):
        raise ReconcilerError(
            "reconciler reply missing 'beats' array "
            f"(got keys: {list(raw.keys())})"
        )
    if len(beats_raw) != 4:
        raise ReconcilerError(
            f"reconciler returned {len(beats_raw)} beats; must be exactly 4"
        )

    has_artifact = plan.artifact is not None
    final_beats: list[Beat] = []
    for i, b in enumerate(beats_raw):
        beat = _reconcile_beat_from_dict(b, n_stages, has_artifact)
        if beat is None:
            raise ReconcilerError(
                f"reconciler beat[{i}] is malformed or references invalid "
                f"stage/artifact: {b!r}"
            )
        final_beats.append(beat)

    if final_beats[0].kind != "trace_viewer":
        raise ReconcilerError(
            f"reconciler beat[0] must be kind='trace_viewer', "
            f"got kind='{final_beats[0].kind}'"
        )

    return final_beats


# ---------------------------------------------------------------------------
# Fallback: the historical book / GitHub / markdown-writer pipeline as a plan
# ---------------------------------------------------------------------------
def default_book_plan(github_user: str, max_books: int = 3) -> RunPlan:
    """
    Encodes the pre-existing hard-coded book pipeline as a RunPlan so callers
    have a working default when the planner LLM is unreachable or emits
    nonsense.
    """
    return RunPlan(
        intent="book-recs",
        narration_topic=(
            f"Read @{github_user}'s recent GitHub commits, recommend books "
            "targeting the biggest skill gaps, and save them to a local "
            "reading list."
        ),
        stages=[
            Stage(
                agent="github-manager",
                output_role="profile",
                task=(
                    f"Look up the GitHub user '{github_user}'. Read their most "
                    "recent public commits (aim for the last 50 commits across "
                    "all repos they authored). For each commit, note: repo, "
                    "message, primary file types changed, and rough additions/"
                    "deletions.\n\n"
                    "Then produce a short developer profile:\n"
                    "  - Languages and frameworks they use most\n"
                    "  - What kinds of work they ship\n"
                    "  - Commit-message and diff-size style\n"
                    "  - The 2-3 skill areas that would most improve their work\n\n"
                    "Return plain text under 250 words, no markdown headings."
                ),
            ),
            Stage(
                agent="product-scraper",
                output_role="books",
                task=(
                    "Given this developer profile and skill-gap analysis, "
                    f"recommend 1 to {max_books} books that target the "
                    "identified gaps. One book per distinct gap; prefer well-"
                    "known, in-print technical books. Rank most-important first.\n\n"
                    "For EACH book return:\n"
                    "  - Title\n"
                    "  - Author(s)\n"
                    "  - Price (with currency)\n"
                    "  - Direct product URL (Amazon, O'Reilly, or Bookshop)\n"
                    "  - The specific skill gap it targets\n\n"
                    "Return plain text, one book per block.\n\n"
                    "PROFILE:\n{profile}"
                ),
            ),
        ],
        beats=[
            Beat(kind="trace_viewer", label="local trace log"),
            Beat(kind="external_url", label="github profile",
                 source="planner",
                 url=f"https://github.com/{github_user}"),
            Beat(kind="external_url", label="book listing",
                 source="stage", stage_index=1,
                 url_hint="amazon.com"),
            Beat(kind="artifact", label="local reading list"),
        ],
        artifact=Artifact(
            filename="artifact.html",
            title=f"Reading list for @{github_user}",
            source_role="books",
            renderer="markdown",
        ),
        complexity="medium",
        target_duration_s=25.0,
    )


# ---------------------------------------------------------------------------
# Pretty-print for operator logs
# ---------------------------------------------------------------------------
def _format_beat_line(i: int, b: Beat) -> str:
    if b.kind == "trace_viewer":
        return f"  [{i}] trace_viewer ({b.label})"
    if b.kind == "artifact":
        return f"  [{i}] artifact ({b.label})"
    src = b.source or "?"
    if src == "planner":
        return f"  [{i}] external planner url={b.url} ({b.label})"
    return (
        f"  [{i}] external from stage[{b.stage_index}] "
        f"hint='{b.url_hint}' ({b.label})"
    )


def render_beats_for_log(beats: list[Beat], title: str = "Beats") -> str:
    """Pretty-print a list of beats under a titled section."""
    lines = [f"─── {title} ─────────────────────────────────────"]
    lines.append(f"beats            : {len(beats)}")
    for i, b in enumerate(beats):
        lines.append(_format_beat_line(i, b))
    lines.append("─────────────────────────────────────────────────")
    return "\n".join(lines)


def render_plan_for_log(plan: RunPlan, provisional: bool = False) -> str:
    beats_tag = " (provisional)" if provisional else ""
    header_tag = " (provisional)" if provisional else ""
    lines = []
    lines.append(f"─── RunPlan{header_tag} ─────────────────────────────────────")
    lines.append(f"intent           : {plan.intent}")
    lines.append(f"complexity       : {plan.complexity}")
    lines.append(f"target_duration  : {plan.target_duration_s:.1f}s")
    lines.append(f"narration_topic  : {plan.narration_topic}")
    lines.append(f"stages           : {len(plan.stages)}")
    for i, s in enumerate(plan.stages):
        lines.append(f"  [{i}] agent={s.agent}  role={s.output_role}")
        first_line = s.task.strip().splitlines()[0][:120] if s.task.strip() else ""
        lines.append(f"       task: {first_line}...")
    lines.append(f"beats{beats_tag:<12} : {len(plan.beats)}")
    for i, b in enumerate(plan.beats):
        lines.append(_format_beat_line(i, b))
    if plan.artifact:
        lines.append(
            f"artifact         : {plan.artifact.filename} "
            f"← {plan.artifact.source_role} ({plan.artifact.renderer})"
        )
    else:
        lines.append("artifact         : (none)")
    lines.append("─────────────────────────────────────────────────")
    return "\n".join(lines)
