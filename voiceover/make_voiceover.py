"""
make_voiceover.py — Run a TrueForge agent, summarize its trace as first-person
narration, and synthesize a short MP3 voiceover with OpenAI TTS.

Pipeline (single script, single command):
    1. Talk to a locally-running TrueForge server over HTTP+SSE (same shape as
       demo_agent/call_agents.py). Capture EVERY event (thread lifecycle, tool
       calls, model deltas, final output) into a structured trace.
    2. Send the trace to an OpenAI chat model. Ask it, in first person ("I
       did..."), to describe what the agent did — short, punchy, ~20-30s of
       spoken narration.
    3. Send that narration to OpenAI TTS (default: tts-1-hd, voice 'onyx') and
       save the MP3 next to this script.

Requires:
    pip install httpx openai

Environment:
    OPENAI_API_KEY        required
    TRUEFORGE_BASE_URL    optional (default http://localhost:8790)
    TRUEFORGE_TOKEN       optional (only if OIDC is enabled)

Usage:
    python voiceover/make_voiceover.py
    python voiceover/make_voiceover.py --task "Summarize the top HN stories"
    python voiceover/make_voiceover.py --agent github-manager --out out.mp3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import httpx
from openai import OpenAI


# ---------------------------------------------------------------------------
# .env loader — tiny, no external dep. Loads from project root (parent of this
# script's dir) and the CWD if present. Never overrides an already-set var.
# ---------------------------------------------------------------------------
def _load_dotenv() -> None:
    here = Path(__file__).resolve().parent
    candidates = [here.parent / ".env", Path.cwd() / ".env", here / ".env"]
    seen: set[Path] = set()
    for path in candidates:
        try:
            path = path.resolve()
        except OSError:
            continue
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            text = path.read_text()
        except OSError:
            continue
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv()


# ---------------------------------------------------------------------------
# Defaults — override with CLI flags.
# ---------------------------------------------------------------------------
DEFAULT_BASE_URL = os.environ.get("TRUEFORGE_BASE_URL", "http://localhost:8790")
DEFAULT_TOKEN = os.environ.get("TRUEFORGE_TOKEN")

DEFAULT_AGENT = "github-manager"
DEFAULT_TASK = (
    "Find the top 3 most-starred Python repositories updated in the last month. "
    "For each, give owner/repo, stars, primary language, and a one-sentence summary."
)

REQUEST_TIMEOUT_S = 600.0

# ---------------------------------------------------------------------------
# Pipeline — chain three agents:
#   1. github-manager  : read @vaibhavgeek's commits, infer skill gaps.
#   2. product-scraper : recommend 1–3 books targeting those gaps.
#   3. notion-creator  : add each book as a task in the Notion todo list.
#
# Placeholders substituted at runtime from earlier stage outputs:
#   {user}   — the GitHub handle (from --github-user)
#   {prev}   — the previous stage's streamed reply_text
#   {repo}   — stage 1's reply_text (the developer profile)
#   {max_books} — from --max-books
# ---------------------------------------------------------------------------
DEFAULT_GITHUB_USER = "vaibhavgeek"
DEFAULT_MAX_BOOKS = 3

MASTER_TASK = (
    "Read the GitHub commits authored by @{user}, infer the developer skills "
    "that would most improve their work, recommend up to {max_books} books "
    "targeting the biggest gaps (title, author, price, purchase URL), and "
    "save each as a task in a local markdown reading-list page."
)

PIPELINE: list[dict[str, str]] = [
    {
        "agent": "github-manager",
        "task": (
            "Look up the GitHub user '{user}'. Read their most recent public "
            "commits (aim for the last 50 commits across all repos they authored). "
            "For each commit, note: repo, message, primary file types changed, "
            "and rough additions/deletions.\n\n"
            "Then produce a short developer profile:\n"
            "  - Languages and frameworks they use most\n"
            "  - What kinds of work they ship (features / fixes / infra / research / docs)\n"
            "  - Commit-message and diff-size style (small focused vs large batched)\n"
            "  - The 2–3 skill areas that would most improve their work "
            "(e.g. testing discipline, systems design, type safety, performance "
            "profiling — be specific and evidence-based, cite commits)\n\n"
            "Return plain text under 250 words, no markdown headings."
        ),
    },
    {
        "agent": "product-scraper",
        "task": (
            "Given this developer profile and skill-gap analysis, recommend 1 to "
            "{max_books} books that target the identified gaps. One book per "
            "distinct gap; prefer well-known, in-print technical books. Rank "
            "most-important first.\n\n"
            "For EACH book return:\n"
            "  - Title\n"
            "  - Author(s)\n"
            "  - Price (with currency)\n"
            "  - Direct product URL (Amazon, O'Reilly, or Bookshop)\n"
            "  - The specific skill gap it targets (one sentence, tied to a "
            "commit or pattern from the profile)\n\n"
            "If a single gap dominates, returning just one book is fine.\n"
            "Return plain text, one book per block, no markdown headings.\n\n"
            "PROFILE:\n{prev}"
        ),
    },
]

# TTS + narration models. The user asked for `tts-1-hd-1106`; that dated alias
# doesn't publicly exist, so we ship `tts-1-hd` (the HD TTS model) as default
# and expose --tts-model to override.
DEFAULT_TTS_MODEL = "tts-1-hd"
DEFAULT_TTS_VOICE = "onyx"
DEFAULT_NARRATION_MODEL = "gpt-5.4-mini"


# ---------------------------------------------------------------------------
# TrueForge client — mirrors demo_agent/call_agents.py, but records the trace
# instead of just streaming to stdout.
# ---------------------------------------------------------------------------
def _headers(token: str | None) -> dict[str, str]:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def list_agents(client: httpx.Client, token: str | None) -> list[dict[str, Any]]:
    r = client.get("/api/v1/agents", headers=_headers(token))
    if r.status_code >= 400:
        raise RuntimeError(f"list_agents {r.status_code}: {r.text}")
    return r.json().get("data", []) or []


def pick_agent(agents: list[dict[str, Any]], preferred: str | None) -> str:
    names = [a.get("name") for a in agents if a.get("name")]
    if not names:
        raise RuntimeError(
            "No agents configured on this TrueForge server. Create one in the UI first."
        )
    if preferred and preferred in names:
        return preferred
    if preferred:
        print(
            f"[!] agent '{preferred}' not found; falling back to '{names[0]}'. "
            f"Available: {', '.join(names)}",
            file=sys.stderr,
        )
    return names[0]


def create_session(client: httpx.Client, agent_name: str, token: str | None) -> str:
    r = client.post(
        "/api/v1/sessions",
        json={"agent": {"name": agent_name}},
        headers=_headers(token),
    )
    if r.status_code >= 400:
        raise RuntimeError(f"create_session {r.status_code}: {r.text}")
    return r.json()["data"]["id"]


def iter_sse(response: httpx.Response) -> Iterator[dict[str, Any]]:
    data_buf: list[str] = []
    for raw in response.iter_lines():
        line = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
        if line == "":
            if data_buf:
                payload = "\n".join(data_buf)
                data_buf.clear()
                if payload == "[DONE]":
                    return
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    pass
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_buf.append(line[5:].lstrip())

    if data_buf:
        payload = "\n".join(data_buf)
        if payload and payload != "[DONE]":
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                pass


def stream_turn(
    client: httpx.Client,
    session_id: str,
    user_input: list[dict[str, Any]],
    token: str | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    """
    Stream one turn. Returns:
        (final_state, raw_events, streamed_reply_text)

    `raw_events` is every SSE payload we saw (structured). `streamed_reply_text`
    is the concatenation of model.message.delta chunks from the main thread —
    it's what a human watching the terminal would have seen.
    """
    body = {"input": user_input, "stream": True}
    sse_headers = _headers(token)
    sse_headers["Accept"] = "text/event-stream"

    final_state: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    reply_chunks: list[str] = []
    active_thread_titles: dict[str, str] = {}

    with client.stream(
        "POST",
        f"/api/v1/sessions/{session_id}/turns",
        json=body,
        headers=sse_headers,
        timeout=REQUEST_TIMEOUT_S,
    ) as response:
        if response.status_code >= 400:
            body_text = response.read().decode("utf-8", "replace")
            raise RuntimeError(f"stream_turn {response.status_code}: {body_text}")

        for event in iter_sse(response):
            events.append(event)
            etype = event.get("type")

            if etype == "turn.created":
                print(f"[turn started: {event.get('turn_id')}]", file=sys.stderr)

            elif etype == "thread.created":
                tid = event.get("thread_id", "")
                title = event.get("title", "subagent")
                active_thread_titles[tid] = title
                print(f"\n[↳ subagent: {title}]", file=sys.stderr)

            elif etype == "thread.done":
                tid = event.get("thread_id", "")
                title = active_thread_titles.pop(tid, "subagent")
                print(f"\n[✓ subagent done: {title}]", file=sys.stderr)

            elif etype == "model.message.delta":
                if event.get("thread_id") == "main":
                    chunk = event.get("content") or ""
                    if chunk:
                        reply_chunks.append(chunk)
                        sys.stdout.write(chunk)
                        sys.stdout.flush()

            elif etype == "tool.approval_required":
                print(
                    f"\n[!] tool approval required (thread={event.get('thread_id')})",
                    file=sys.stderr,
                )

            elif etype == "tool.response_required":
                print(
                    f"\n[!] tool response required (thread={event.get('thread_id')})",
                    file=sys.stderr,
                )

            elif etype == "mcp.auth_required":
                servers = event.get("mcp_servers", [])
                print("\n[!] MCP OAuth needed:", file=sys.stderr)
                for s in servers:
                    print(f"    - {s.get('name')}: {s.get('auth_url')}", file=sys.stderr)

            elif etype == "turn.done":
                final_state = event.get("state") or {}

    return final_state, events, "".join(reply_chunks)


# ---------------------------------------------------------------------------
# Trace → narration → mp3
# ---------------------------------------------------------------------------
def summarize_trace(
    task: str,
    agent_name: str,
    events: list[dict[str, Any]],
    reply_text: str,
    final_state: dict[str, Any] | None,
    narration_model: str,
    openai_client: OpenAI,
) -> tuple[str, str]:
    """
    Ask an LLM to produce:
        1. A short factual summary of what the agent did (for logs).
        2. A first-person narration ("I ...") suitable for TTS, ~20-30s spoken
           (roughly 60-90 words). Punchy, natural, no bullet lists.

    Returns (summary, narration).
    """
    # Full, untruncated trace. Every SSE event, every field, verbatim.
    trace_json = json.dumps(events, ensure_ascii=False, default=str, indent=2)

    reply_excerpt = reply_text
    final_output = ""
    if final_state:
        final_output = (final_state.get("output") or {}).get("content") or ""

    system_prompt = (
        "You narrate what an AI agent just did, as if you ARE that agent, in the "
        "first person ('I searched...', 'I found...', 'I used...'). Be concrete: "
        "mention the tools or subagents you used and what you actually returned. "
        "The voiceover MUST be very short — about 20 seconds of natural spoken "
        "English, which is 45 to 55 words, one or two sentences. Do not exceed "
        "55 words. No lists, no markdown, no headings, no emoji. Return strict "
        "JSON with keys: 'summary' (2-3 sentence factual recap, third person, "
        "for logs) and 'narration' (the first-person voiceover, <=55 words)."
    )

    user_prompt = (
        f"AGENT NAME: {agent_name}\n"
        f"USER TASK:\n{task}\n\n"
        f"AGENT'S FINAL REPLY (streamed to the user):\n{reply_excerpt}\n\n"
        f"FINAL OUTPUT (from turn.done state):\n{final_output}\n\n"
        f"FULL EVENT TRACE (JSON, every SSE event verbatim):\n{trace_json}\n"
    )

    # Ask for strict JSON. Some newer models reject `temperature` or
    # `response_format={"type":"json_object"}` — fall back progressively.
    def _call(**extra: Any) -> str:
        resp = openai_client.chat.completions.create(
            model=narration_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: list[dict[str, Any]] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.6},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.6},
        {},
    ]
    content = ""
    last_err: Exception | None = None
    for extra in attempts:
        try:
            content = _call(**extra)
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    if not content and last_err:
        raise last_err

    parsed = _parse_json_lenient(content)

    summary = (parsed.get("summary") or "").strip()
    narration = (parsed.get("narration") or "").strip()
    if not narration:
        # Last-ditch: treat the raw content as the narration.
        narration = content
    if not narration:
        raise RuntimeError("LLM did not return a narration string.")

    # Safety net: cap at ~55 words (~20s spoken) even if the model overshoots.
    narration = _cap_words(narration, max_words=55)
    return summary, narration


def _cap_words(text: str, *, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    clipped = " ".join(words[:max_words]).rstrip(",;:")
    if not clipped.endswith((".", "!", "?")):
        clipped += "."
    return clipped


def _parse_json_lenient(content: str) -> dict[str, Any]:
    """
    Try hard to pull a {summary, narration} object out of an LLM response.

    Handles:
      - clean JSON
      - JSON wrapped in ```json fences
      - stray text before/after the JSON object
      - unescaped control characters inside string values (newlines, tabs)
    """
    if not content:
        return {}

    # Strip ``` / ```json fences.
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", content, re.DOTALL)
    if fenced:
        content = fenced.group(1)

    # Fast path.
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Isolate the outermost {...} block.
    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = content[start:end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # Escape raw control chars inside string literals, then retry.
            repaired = _escape_control_chars_in_strings(candidate)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    # Regex fallback: pull summary/narration values directly.
    out: dict[str, Any] = {}
    for key in ("summary", "narration"):
        m = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)"', content, re.DOTALL)
        if m:
            try:
                out[key] = json.loads(f'"{m.group(1)}"')
            except json.JSONDecodeError:
                out[key] = m.group(1)
    return out


def _escape_control_chars_in_strings(s: str) -> str:
    """Escape raw \\n / \\r / \\t inside JSON string literals so json.loads accepts them."""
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
                result.append("\\n")
                continue
            if ch == "\r":
                result.append("\\r")
                continue
            if ch == "\t":
                result.append("\\t")
                continue
            result.append(ch)
        else:
            if ch == '"':
                in_str = True
            result.append(ch)
    return "".join(result)


def synthesize_mp3(
    text: str,
    out_path: Path,
    tts_model: str,
    tts_voice: str,
    openai_client: OpenAI,
) -> None:
    resp = openai_client.audio.speech.create(
        model=tts_model,
        voice=tts_voice,
        input=text,
        response_format="mp3",
    )
    resp.stream_to_file(str(out_path))


# ---------------------------------------------------------------------------
# Trace viewer — writes a static index.html that renders every trace JSON in
# voiceover/traces/. Self-contained, no external deps, no build step.
# ---------------------------------------------------------------------------
def write_trace_viewer(voiceover_dir: Path) -> Path:
    traces_dir = voiceover_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    # Trace filenames start with the pipeline's run_ts (unix seconds), e.g.
    #   1788047303-1-github-manager.json
    #   1788047303-2-product-scraper.json
    #   1788047303-3-markdown-writer.json
    #   1788047303-pipeline.json
    # We only want the LATEST run to show up in the viewer — pick the highest
    # run_ts prefix and drop everything else from the manifest.
    trace_files = [p for p in traces_dir.glob("*.json") if p.name != "manifest.json"]

    def _run_ts(p: Path) -> int:
        head = p.name.split("-", 1)[0]
        try:
            return int(head)
        except ValueError:
            return -1

    latest_ts = max((_run_ts(p) for p in trace_files), default=-1)
    latest_files = [p for p in trace_files if _run_ts(p) == latest_ts]

    # Within the latest run, sort by mtime (newest first) so the pipeline
    # summary — written last — ends up first in the manifest. The viewer
    # re-sorts to chronological order anyway.
    latest_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    manifest = [p.name for p in latest_files]
    (traces_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    html = _TRACE_VIEWER_HTML
    out = voiceover_dir / "index.html"
    out.write_text(html)
    return out


_TRACE_VIEWER_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Agent log</title>
<style>
  html, body { margin: 0; background: #0b0d10; color: #e6e8eb;
    font: 17px/1.7 ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
  main { max-width: 1040px; margin: 0 auto; padding: 40px 32px 100px; }
  .line { white-space: pre-wrap; word-break: break-word; margin: 0; font-size: 17px; line-height: 1.7; }
  .in  { color: #7cc4ff; margin-bottom: 22px; }
  .out { color: #e6e8eb; margin-bottom: 40px; }
  .sep { color: #3a4150; margin: 32px 0; }
  .empty { color: #8b93a1; }
</style>
</head>
<body>
<main id="log"><div class="empty">Loading…</div></main>
<script>
async function load() {
  const el = document.getElementById("log");
  let manifest;
  try {
    manifest = await fetch("traces/manifest.json", { cache: "no-store" }).then(r => r.json());
  } catch (e) {
    el.innerHTML = '<div class="empty">No traces. Run <code>python voiceover/make_voiceover.py</code>.</div>';
    return;
  }
  const traces = [];
  for (const name of manifest) {
    try {
      traces.push(await fetch("traces/" + name, { cache: "no-store" }).then(r => r.json()));
    } catch (_) {}
  }
  // Oldest first so the log reads top-to-bottom in chronological order.
  traces.sort((a, b) => (a.created_at || 0) - (b.created_at || 0));

  const esc = s => String(s ?? "").replace(/[&<>]/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;" }[c]));
  const parts = [];
  for (const t of traces) {
    const inText  = (t.task || "").trim();
    const outText = (t.reply_text || t.final_output || "").trim();
    if (inText)  parts.push(`<pre class="line in">IN &gt;&gt; ${esc(inText)}</pre>`);
    if (outText) parts.push(`<pre class="line out">OUT &lt;&lt; ${esc(outText)}</pre>`);
    parts.push('<div class="sep">────────────────────────────</div>');
  }
  el.innerHTML = parts.join("") || '<div class="empty">No traces yet.</div>';
}
load();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Local markdown "reading list" page — replaces the old Notion stage. We turn
# the product-scraper's book recommendations into a real .md file + a rendered
# .html page, both written into the voiceover/ dir so the same static server
# used for the trace viewer can serve them at:
#     http://localhost:8000/markdown.html
# ---------------------------------------------------------------------------
_BOOK_SPLIT_RE = re.compile(r"(?:^|\n)\s*(\d+)\.\s+", re.MULTILINE)
_FIELD_PATTERNS = {
    "authors": re.compile(r"Author\(s\)\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE),
    "price":   re.compile(r"Price\s*:\s*(.+?)(?:\n|$)", re.IGNORECASE),
    "url":     re.compile(
        r"(?:Direct\s+product\s+URL|Product\s+URL|URL|Link)\s*:\s*(\S+)",
        re.IGNORECASE,
    ),
    "why":     re.compile(
        r"(?:Skill\s+gap|Why|Gap)\s*:\s*(.+?)(?:\n\s*\n|\Z)",
        re.IGNORECASE | re.DOTALL,
    ),
}


def _parse_book_recommendations(text: str) -> list[dict[str, str]]:
    """
    Best-effort parse of the product-scraper reply into structured books.

    Splits the reply on numbered headings (`1.`, `2.`, ...) then pulls
    Title / Author(s) / Price / URL / Skill gap fields out of each block.
    """
    text = text or ""
    if not text.strip():
        return []
    # Normalize: some replies glue "1." to a preceding preamble sentence
    # ("...directly before reducing them.1. Python Concurrency..."). Insert a
    # newline before any digit-dot-space that starts a plausible book title
    # (uppercase letter after the marker).
    text = re.sub(r"(?<=[a-z\.\)])\s*(?=\d+\.\s+[A-Z])", "\n", text)
    # Split into (idx, block) pairs. re.split with a capture group returns
    # [preamble, idx1, block1, idx2, block2, ...].
    parts = _BOOK_SPLIT_RE.split(text)
    books: list[dict[str, str]] = []
    for i in range(1, len(parts) - 1, 2):
        idx = parts[i].strip()
        block = parts[i + 1]
        # First line of the block is the title.
        first_nl = block.find("\n")
        title = (block[:first_nl] if first_nl != -1 else block).strip().strip('"').strip("*")
        if not title or len(title) > 240:
            continue
        rest = block[first_nl + 1:] if first_nl != -1 else ""

        def _grab(key: str) -> str:
            m = _FIELD_PATTERNS[key].search(rest)
            return m.group(1).strip() if m else ""

        books.append(
            {
                "idx": idx,
                "title": title,
                "authors": _grab("authors"),
                "price": _grab("price"),
                "url": _grab("url"),
                "why": _grab("why"),
            }
        )
    return books


def _build_book_markdown(github_user: str, book_text: str) -> str:
    """Return a markdown string for the local reading-list page."""
    books = _parse_book_recommendations(book_text)
    lines: list[str] = [
        f"# Reading list for @{github_user}",
        "",
        "Recommended based on recent GitHub commits.",
        "",
    ]
    if not books:
        # Fall back to a preformatted dump so the page is never empty.
        lines.append("```")
        lines.append((book_text or "").strip() or "(no book recommendations)")
        lines.append("```")
        return "\n".join(lines) + "\n"

    for b in books:
        header_bits = [f"**Read: {b['title']}"]
        if b["authors"]:
            header_bits.append(f" — {b['authors']}")
        header_bits.append("**")
        lines.append(f"- [ ] {''.join(header_bits)}")
        if b["why"]:
            lines.append(f"  - Why: {b['why']}")
        if b["price"]:
            lines.append(f"  - Price: {b['price']}")
        if b["url"]:
            lines.append(f"  - Link: {b['url']}")
        lines.append(f"  - Source: recommended based on recent commits by @{github_user}")
        lines.append("")
    return "\n".join(lines) + "\n"


def _render_markdown_to_html(md: str) -> str:
    """
    Tiny regex-based markdown renderer. Handles what _build_book_markdown emits:
      # / ## headings, - [ ] checklist items, - bullet items, **bold**,
      bare URLs → <a>, [text](url) links, ``` fenced code blocks, blank-line
      paragraphs.
    Not a general markdown implementation — just enough for our page.
    """
    def esc(s: str) -> str:
        return (s.replace("&", "&amp;")
                 .replace("<", "&lt;")
                 .replace(">", "&gt;"))

    def inline(s: str) -> str:
        s = esc(s)
        # [text](url) first (before bare-URL) so we don't double-wrap.
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
            r'<a href="\2" target="_blank" rel="noopener">\1</a>',
            s,
        )
        # Bare URLs → clickable.
        s = re.sub(
            r"(?<![\">])(https?://[^\s<]+)",
            r'<a href="\1" target="_blank" rel="noopener">\1</a>',
            s,
        )
        # **bold**
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        return s

    out: list[str] = []
    in_code = False
    code_buf: list[str] = []
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            joined = " ".join(x.strip() for x in para_buf if x.strip())
            if joined:
                out.append(f"<p>{inline(joined)}</p>")
            para_buf.clear()

    for raw in (md or "").splitlines():
        line = raw.rstrip()
        if line.strip().startswith("```"):
            if not in_code:
                flush_para()
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append(
                    "<pre><code>" + esc("\n".join(code_buf)) + "</code></pre>"
                )
                code_buf = []
            continue
        if in_code:
            code_buf.append(raw)
            continue

        if not line.strip():
            flush_para()
            continue

        m_h1 = re.match(r"^#\s+(.*)$", line)
        m_h2 = re.match(r"^##\s+(.*)$", line)
        m_task = re.match(r"^-\s+\[\s?\]\s+(.*)$", line)
        m_bul_top = re.match(r"^-\s+(.*)$", line)
        m_bul_sub = re.match(r"^\s{2,}-\s+(.*)$", line)

        if m_h1:
            flush_para()
            out.append(f"<h1>{inline(m_h1.group(1))}</h1>")
        elif m_h2:
            flush_para()
            out.append(f"<h2>{inline(m_h2.group(1))}</h2>")
        elif m_task:
            flush_para()
            out.append(
                f'<div class="task"><span class="box">☐</span> '
                f'{inline(m_task.group(1))}</div>'
            )
        elif m_bul_sub:
            flush_para()
            out.append(f'<div class="sub">— {inline(m_bul_sub.group(1))}</div>')
        elif m_bul_top:
            flush_para()
            out.append(f'<div class="bul">• {inline(m_bul_top.group(1))}</div>')
        else:
            para_buf.append(line)

    flush_para()
    if in_code and code_buf:
        out.append("<pre><code>" + esc("\n".join(code_buf)) + "</code></pre>")

    body_html = "\n".join(out)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Reading list</title>
<style>
  html, body {{ margin: 0; background: #0b0d10; color: #e6e8eb;
    font: 18px/1.7 ui-monospace, "SF Mono", Menlo, Consolas, monospace; }}
  main {{ max-width: 900px; margin: 0 auto; padding: 56px 40px 120px; }}
  h1 {{ font-size: 34px; margin: 0 0 8px; color: #fff; letter-spacing: -0.01em; }}
  h2 {{ font-size: 22px; margin: 36px 0 8px; color: #cbd3df; }}
  p  {{ color: #b9c1cc; margin: 0 0 18px; }}
  a  {{ color: #7cc4ff; text-decoration: none; border-bottom: 1px dotted #4a6b8a; }}
  a:hover {{ border-bottom-color: #7cc4ff; }}
  .task {{ margin: 20px 0 6px; font-size: 19px; color: #fff; }}
  .task .box {{ display: inline-block; width: 22px; color: #6b7280; }}
  .bul  {{ margin: 6px 0 6px 28px; color: #d7dde5; }}
  .sub  {{ margin: 4px 0 4px 52px; color: #98a2b3; font-size: 16px; }}
  strong {{ color: #fff; font-weight: 600; }}
  pre {{ background: #12161b; padding: 16px; border-radius: 8px;
    overflow-x: auto; color: #cbd3df; }}
</style>
</head>
<body>
<main>
{body_html}
</main>
</body>
</html>
"""


def write_reading_list_page(
    voiceover_dir: Path, github_user: str, book_text: str
) -> tuple[Path, Path, str]:
    """
    Write voiceover/markdown.md and voiceover/markdown.html from the
    product-scraper's book recommendations. Returns (md_path, html_path, url).
    """
    md_text = _build_book_markdown(github_user, book_text)
    html_text = _render_markdown_to_html(md_text)
    md_path = voiceover_dir / "markdown.md"
    html_path = voiceover_dir / "markdown.html"
    md_path.write_text(md_text)
    html_path.write_text(html_text)
    return md_path, html_path, "http://localhost:8000/markdown.html"


# ---------------------------------------------------------------------------
# Pipeline runner — chain multiple agents, persist one trace + one MP3 per stage.
# ---------------------------------------------------------------------------
def _run_stage(
    *,
    client: httpx.Client,
    openai_client: OpenAI,
    args: argparse.Namespace,
    stage_index: int,
    total_stages: int,
    agent_preference: str,
    task_text: str,
    voiceover_dir: Path,
    run_ts: int,
) -> dict[str, Any] | None:
    """Run one agent turn, write its trace JSON (no per-stage MP3), return the record."""
    agents = list_agents(client, args.token)
    print(
        f"\n══ Stage {stage_index + 1}/{total_stages} — {agent_preference} ══",
        file=sys.stderr,
    )
    agent_name = pick_agent(agents, agent_preference)
    print(f"→ Task:\n{task_text}\n", file=sys.stderr)

    session_id = create_session(client, agent_name, args.token)
    print(f"→ Session created:    {session_id}\n", file=sys.stderr)

    final_state, events, reply_text = stream_turn(
        client,
        session_id,
        [{"type": "user.message", "content": task_text}],
        args.token,
    )
    print()  # newline after streamed reply

    if final_state is None:
        print(f"[!] stage {stage_index + 1} closed without turn.done", file=sys.stderr)
        return None

    status = final_state.get("status")
    print(f"─── stage {stage_index + 1} turn.done ─── status={status}", file=sys.stderr)
    if status != "done":
        print(
            f"[!] stage {stage_index + 1} did not complete (status={status}); aborting.",
            file=sys.stderr,
        )
        return None

    traces_dir = voiceover_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{run_ts}-{stage_index + 1}-{agent_name}"
    trace_rel = f"traces/{run_id}.json"

    record = {
        "id": run_id,
        "created_at": int(time.time()),
        "stage_index": stage_index,
        "agent": agent_name,
        "task": task_text,
        "status": status,
        "summary": "",
        "narration": "",
        "reply_text": reply_text,
        "final_output": (final_state.get("output") or {}).get("content") or "",
        "final_state": final_state,
        "events": events,
        "audio": None,
        "models": {
            "narration": args.narration_model,
            "tts_model": args.tts_model,
            "tts_voice": args.tts_voice,
        },
    }
    trace_path = voiceover_dir / trace_rel
    trace_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str)
    )
    print(f"→ Trace record:       {trace_path}", file=sys.stderr)
    return record


def _write_pipeline_voiceover(
    *,
    voiceover_dir: Path,
    run_ts: int,
    args: argparse.Namespace,
    openai_client: OpenAI,
    stage_records: list[dict[str, Any]],
) -> None:
    """
    Produce ONE narration + ONE MP3 covering the whole pipeline end-to-end.
    Saved as an extra trace record so the HTML log shows a final summary block
    with an audio link.
    """
    master_task = MASTER_TASK.format(
        user=args.github_user, max_books=args.max_books
    )
    combined_reply = "\n\n".join(
        f"Stage {r['stage_index'] + 1} ({r['agent']}):\n{r['reply_text']}"
        for r in stage_records
    )

    system_prompt = (
        "You narrate what a multi-agent pipeline just did, as if you ARE the "
        "orchestrator, in the first person. Cover all three roles you played: "
        "reading GitHub commits by the given user, shopping for books online, "
        "and saving them to a local markdown reading-list page. Be concrete "
        "about the outcome (which developer, how many books, saved as a local "
        "reading list). Natural spoken English, warm and friendly in tone. "
        "HARD LIMIT: 47 words maximum, one or two short sentences, about 18 "
        "to 20 seconds when spoken by tts-1-hd at normal pace. Count your "
        "words before responding — 47 is a ceiling, not a target. No lists, "
        "no markdown, no headings, no emoji. Return strict JSON with keys "
        "'summary' (2-3 sentence third-person recap) and 'narration' (the "
        "first-person voiceover, ≤47 words)."
    )
    user_prompt = (
        f"MASTER TASK:\n{master_task}\n\n"
        f"PER-STAGE OUTPUTS (verbatim):\n{combined_reply}\n"
    )

    def _call(**extra: Any) -> str:
        resp = openai_client.chat.completions.create(
            model=args.narration_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: list[dict[str, Any]] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.6},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.6},
        {},
    ]
    content = ""
    for extra in attempts:
        try:
            content = _call(**extra)
            break
        except Exception:  # noqa: BLE001
            continue
    parsed = _parse_json_lenient(content) if content else {}
    summary = (parsed.get("summary") or "").strip()
    narration = (parsed.get("narration") or "").strip() or content
    narration = _cap_words(narration, max_words=47)

    print("\n─── pipeline narration ───", file=sys.stderr)
    print(narration, file=sys.stderr)

    traces_dir = voiceover_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{run_ts}-pipeline"
    audio_path = traces_dir / f"{run_id}.mp3"

    print(f"\n→ Synthesizing single MP3 → {audio_path}", file=sys.stderr)
    synthesize_mp3(
        text=narration,
        out_path=audio_path,
        tts_model=args.tts_model,
        tts_voice=args.tts_voice,
        openai_client=openai_client,
    )
    print(f"✓ Done: {audio_path}", file=sys.stderr)

    record = {
        "id": run_id,
        "created_at": int(time.time()),
        "stage_index": 99,
        "agent": "pipeline",
        "task": master_task,
        "status": "done",
        "summary": summary,
        "narration": narration,
        "reply_text": combined_reply,
        "final_output": "",
        "final_state": None,
        "events": [],
        "audio": f"traces/{run_id}.mp3",
        "models": {
            "narration": args.narration_model,
            "tts_model": args.tts_model,
            "tts_voice": args.tts_voice,
        },
    }
    (voiceover_dir / f"traces/{run_id}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str)
    )
    print(f"→ Pipeline trace:     traces/{run_id}.json", file=sys.stderr)


def run_pipeline(
    client: httpx.Client,
    openai_client: OpenAI,
    args: argparse.Namespace,
) -> int:
    voiceover_dir = Path(__file__).resolve().parent
    run_ts = int(time.time())

    stage_records: list[dict[str, Any]] = []
    stage_outputs: list[str] = []

    for i, stage in enumerate(PIPELINE):
        task_text = stage["task"].format(
            user=args.github_user,
            max_books=args.max_books,
            prev=stage_outputs[-1] if stage_outputs else "",
            repo=stage_outputs[0] if stage_outputs else "",
        )
        record = _run_stage(
            client=client,
            openai_client=openai_client,
            args=args,
            stage_index=i,
            total_stages=len(PIPELINE),
            agent_preference=stage["agent"],
            task_text=task_text,
            voiceover_dir=voiceover_dir,
            run_ts=run_ts,
        )
        if record is None:
            # Regenerate the viewer so partial results are still visible.
            write_trace_viewer(voiceover_dir)
            return 3
        stage_records.append(record)
        stage_outputs.append(record["reply_text"])

    # ---- Synthetic stage 3: local markdown "reading list" writer ------------
    # Replaces the old notion-creator stage. Generates markdown.md + markdown.html
    # in voiceover/ so the local http.server can serve them, and writes a fake
    # stage-3 trace so the trace viewer + pipeline narration see three stages.
    try:
        book_text = stage_outputs[-1] if stage_outputs else ""
        md_path, html_path, page_url = write_reading_list_page(
            voiceover_dir, args.github_user, book_text
        )
        print(f"→ Reading list md:    {md_path}", file=sys.stderr)
        print(f"→ Reading list html:  {html_path}", file=sys.stderr)
        print(f"→ Reading list URL:   {page_url}", file=sys.stderr)

        md_stage_index = len(PIPELINE)  # 2 → visible as stage 3 in filename
        md_run_id = f"{run_ts}-{md_stage_index + 1}-markdown-writer"
        md_reply = (
            f"Saved {len(_parse_book_recommendations(book_text))} book(s) "
            f"as a local markdown reading list.\n"
            f"Local URL: {page_url}\n"
            f"File: {html_path.name}\n\n"
            f"MARKDOWN SOURCE:\n{md_path.read_text()}"
        )
        md_record = {
            "id": md_run_id,
            "created_at": int(time.time()),
            "stage_index": md_stage_index,
            "agent": "markdown-writer",
            "task": (
                "Write the recommended books as a local markdown reading-list "
                f"page for @{args.github_user}, served at {page_url}."
            ),
            "status": "done",
            "summary": "",
            "narration": "",
            "reply_text": md_reply,
            "final_output": md_reply,
            "final_state": None,
            "events": [],
            "audio": None,
            "models": {
                "narration": args.narration_model,
                "tts_model": args.tts_model,
                "tts_voice": args.tts_voice,
            },
        }
        (voiceover_dir / f"traces/{md_run_id}.json").write_text(
            json.dumps(md_record, ensure_ascii=False, indent=2, default=str)
        )
        print(f"→ Markdown trace:     traces/{md_run_id}.json", file=sys.stderr)
        stage_records.append(md_record)
        stage_outputs.append(md_reply)
    except Exception as e:  # noqa: BLE001
        print(
            f"[!] markdown-writer stage failed: {type(e).__name__}: {e}",
            file=sys.stderr,
        )

    # Combined end-to-end narration + single MP3 for the whole pipeline.
    try:
        _write_pipeline_voiceover(
            voiceover_dir=voiceover_dir,
            run_ts=run_ts,
            args=args,
            openai_client=openai_client,
            stage_records=stage_records,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[!] pipeline voiceover failed: {type(e).__name__}: {e}", file=sys.stderr)

    html_path = write_trace_viewer(voiceover_dir)
    print(f"\n→ Trace viewer:       {html_path}", file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="TrueForge server base URL")
    p.add_argument("--token", default=DEFAULT_TOKEN, help="Bearer token if OIDC is enabled")
    p.add_argument("--agent", default=DEFAULT_AGENT, help="Agent name to bind the session to")
    p.add_argument("--task", default=DEFAULT_TASK, help="User task/prompt for the agent")
    p.add_argument(
        "--out",
        default=None,
        help="Output MP3 path (default: voiceover/voiceover-<timestamp>.mp3)",
    )
    p.add_argument("--tts-model", default=DEFAULT_TTS_MODEL, help="OpenAI TTS model")
    p.add_argument("--tts-voice", default=DEFAULT_TTS_VOICE, help="OpenAI TTS voice")
    p.add_argument(
        "--narration-model",
        default=DEFAULT_NARRATION_MODEL,
        help="OpenAI chat model used to write the narration",
    )
    p.add_argument(
        "--trace-out",
        default=None,
        help="Optional path to save the raw event trace as JSON",
    )
    p.add_argument(
        "--rebuild-html",
        action="store_true",
        help="Just rebuild voiceover/index.html from existing traces and exit.",
    )
    p.add_argument(
        "--single",
        action="store_true",
        help="Run a single agent (using --agent and --task) instead of the 3-agent pipeline.",
    )
    p.add_argument(
        "--github-user",
        default=DEFAULT_GITHUB_USER,
        help="GitHub username to analyse in stage 1 of the pipeline.",
    )
    p.add_argument(
        "--max-books",
        type=int,
        default=DEFAULT_MAX_BOOKS,
        help="Max number of books stage 2 may recommend (1..N).",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.rebuild_html:
        html_path = write_trace_viewer(Path(__file__).resolve().parent)
        print(f"→ Trace viewer:       {html_path}", file=sys.stderr)
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        print("[fatal] OPENAI_API_KEY is not set.", file=sys.stderr)
        return 1

    openai_client = OpenAI()

    print(f"→ TrueForge base URL: {args.base_url}", file=sys.stderr)

    with httpx.Client(base_url=args.base_url, timeout=REQUEST_TIMEOUT_S) as client:
        agents = list_agents(client, args.token)
        print(
            f"→ Agents on server:   {', '.join(a['name'] for a in agents) or '(none)'}",
            file=sys.stderr,
        )

        if not args.single:
            print(
                f"→ Mode:               pipeline (github-manager → product-scraper → notion-creator)\n"
                f"→ GitHub user:        @{args.github_user}\n"
                f"→ Max books:          {args.max_books}\n",
                file=sys.stderr,
            )
            return run_pipeline(client, openai_client, args)

        # Legacy single-agent path.
        agent_name = pick_agent(agents, args.agent)
        print(
            f"→ Using agent:        {agent_name}\n"
            f"→ Task:               {args.task}\n",
            file=sys.stderr,
        )

        session_id = create_session(client, agent_name, args.token)
        print(f"→ Session created:    {session_id}\n", file=sys.stderr)

        final_state, events, reply_text = stream_turn(
            client,
            session_id,
            [{"type": "user.message", "content": args.task}],
            args.token,
        )

    print()  # newline after streamed reply

    if final_state is None:
        print("[!] stream closed without turn.done; aborting voiceover.", file=sys.stderr)
        return 2

    status = final_state.get("status")
    print(f"─── turn.done ─── status={status}", file=sys.stderr)
    if status != "done":
        print(f"[!] agent did not complete cleanly (status={status}); aborting.", file=sys.stderr)
        return 3

    if args.trace_out:
        Path(args.trace_out).write_text(
            json.dumps(events, ensure_ascii=False, indent=2, default=str)
        )
        print(f"→ Trace saved:        {args.trace_out}", file=sys.stderr)

    print("→ Writing narration…", file=sys.stderr)
    summary, narration = summarize_trace(
        task=args.task,
        agent_name=agent_name,
        events=events,
        reply_text=reply_text,
        final_state=final_state,
        narration_model=args.narration_model,
        openai_client=openai_client,
    )

    print("\n─── summary ───", file=sys.stderr)
    print(summary, file=sys.stderr)
    print("\n─── narration ───", file=sys.stderr)
    print(narration, file=sys.stderr)

    traces_dir = Path(__file__).resolve().parent / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{int(time.time())}-{agent_name}"
    audio_rel = f"traces/{run_id}.mp3"
    trace_rel = f"traces/{run_id}.json"

    out_path = Path(args.out) if args.out else traces_dir / f"{run_id}.mp3"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n→ Synthesizing MP3 → {out_path}", file=sys.stderr)
    synthesize_mp3(
        text=narration,
        out_path=out_path,
        tts_model=args.tts_model,
        tts_voice=args.tts_voice,
        openai_client=openai_client,
    )
    print(f"✓ Done: {out_path}", file=sys.stderr)

    record = {
        "id": run_id,
        "created_at": int(time.time()),
        "agent": agent_name,
        "task": args.task,
        "status": status,
        "summary": summary,
        "narration": narration,
        "reply_text": reply_text,
        "final_output": (final_state.get("output") or {}).get("content") or "",
        "final_state": final_state,
        "events": events,
        "audio": audio_rel if out_path.parent == traces_dir else str(out_path),
        "models": {
            "narration": args.narration_model,
            "tts_model": args.tts_model,
            "tts_voice": args.tts_voice,
        },
    }
    trace_path = Path(__file__).resolve().parent / trace_rel
    trace_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str)
    )
    print(f"→ Trace record:       {trace_path}", file=sys.stderr)

    html_path = write_trace_viewer(Path(__file__).resolve().parent)
    print(f"→ Trace viewer:       {html_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"\n[fatal] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
