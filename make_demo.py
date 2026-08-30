"""make_demo.py — merged pipeline: run agents, narrate, and produce a narrated
demo video (~20s) in a single command.

Merges the old two-step flow:
    voiceover/make_voiceover.py  →  make_final_video.py

into one script. On startup you're prompted for the MASTER PROMPT (with the
default pre-filled — press Enter to accept, or type your own).

Pipeline:
    1. Prompt for master task (default provided, editable).
    2. Talk to a locally-running TrueForge server over HTTP+SSE. Run a 2-agent
       pipeline (github-manager → product-scraper) plus a synthetic local
       markdown-writer stage. Every SSE event is captured to a structured
       trace under voiceover/traces/.
    3. Summarize the whole trace as first-person narration and synthesize an
       MP3 via OpenAI TTS.
    4. Probe the MP3 to derive per-beat durations. Beat 0 (the trace viewer)
       gets ~half the total; beats 1-3 share the rest.
    5. Ask an LLM to split the narration into 4 short on-screen captions.
    6. Ask an LLM to pick beat 1 (GitHub URL) and beat 2 (book URL) from the
       actual stage traces. Beats 0 and 3 are fixed local pages.
    7. Boot a local http.server on :8000 serving voiceover/.
    8. Record the 4 beats, concat, author events.json, compose with the
       screen_tutor mascot + tooltips, mux audio+video → final.mp4.

Requires:
    pip install httpx openai

Environment:
    OPENAI_API_KEY        required
    TRUEFORGE_BASE_URL    optional (default http://localhost:8790)
    TRUEFORGE_TOKEN       optional (only if OIDC is enabled)

Usage:
    python make_demo.py
    python make_demo.py --fresh
    python make_demo.py --out demo_final.mp4
    python make_demo.py --no-prompt      # skip interactive prompt, use default
"""
from __future__ import annotations

import argparse
import atexit
import copy
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple
from collections import defaultdict

import httpx
from openai import OpenAI

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# Local: planner + RunPlan dataclasses live in planner.py alongside this file.
import planner as _planner  # noqa: E402
from planner import (  # noqa: E402
    RunPlan, Stage, Beat, Artifact,
    plan_run, reconcile_beats, ReconcilerError,
    default_book_plan, render_plan_for_log, render_beats_for_log,
    templated_url_for_hint,
)


# ===========================================================================
# .env loader
# ===========================================================================
def _load_dotenv() -> None:
    here = _HERE
    candidates = [here / ".env", Path.cwd() / ".env", here / "voiceover" / ".env"]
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


# ===========================================================================
# Config / defaults
# ===========================================================================
DEFAULT_BASE_URL = os.environ.get("TRUEFORGE_BASE_URL", "http://localhost:8790")
DEFAULT_TOKEN = os.environ.get("TRUEFORGE_TOKEN")

DEFAULT_GITHUB_USER = "vaibhavgeek"
DEFAULT_MAX_BOOKS = 3

REQUEST_TIMEOUT_S = 600.0

# Per-stage cap on auto-approval / auto-response resume loops. Every time the
# agent's turn ends paused (tool.approval_required, tool.response_required, or
# mcp.auth_required), stream_turn() auto-resumes with the appropriate input.
# This bounds how many times we'll try before giving up, so a misbehaving
# agent can't spin us forever.
MAX_AUTO_RESUMES = 10

# TTS + narration models.
DEFAULT_TTS_MODEL = "tts-1-hd"
DEFAULT_TTS_VOICE = "onyx"
DEFAULT_NARRATION_MODEL = "gpt-5.4-mini"

# Video config
# Absolute upper bound on how long a single demo video can be, in seconds.
# The actual length is decided per-run by the planner (RunPlan.target_duration_s,
# clamped 15..45s) and further bounded by the MP3 duration.
MAX_DURATION_ABS = 45.0
N_BEATS = 4
# Beat-0 (trace viewer) share is now dynamic — see _beat0_share_for(plan).
# The constant below is only used as a last-resort default.
BEAT0_SHARE_DEFAULT = 0.42
PAGE_LOAD_WAIT = 2.0
FPS_DEFAULT = 30

CAPTION_MODEL_DEFAULT = "gpt-5.4-mini"
URL_PICKER_MODEL_DEFAULT = "gpt-5.4-mini"
PLANNER_MODEL_DEFAULT = "gpt-5.4-mini"

TRACE_VIEWER_URL = "http://localhost:8000/"
DEFAULT_ARTIFACT_FILENAME = "artifact.html"

# Beat labels are now dynamic (planner-provided). This list is only used as a
# fallback when the plan gives blank labels.
DEFAULT_BEAT_LABELS = [
    "local trace log",
    "context",
    "context",
    "result",
]

BEAT_ANCHORS_FRAC: List[Tuple[float, float]] = [
    (0.30, 0.50),
    (0.70, 0.50),
    (0.30, 0.45),
    (0.70, 0.45),
]

# The master task drives the whole pipeline. Shown to the user at startup;
# they can accept it or edit it.
DEFAULT_MASTER_TASK = (
    "Read the GitHub commits authored by @{user}, infer the developer skills "
    "that would most improve their work, recommend up to {max_books} books "
    "targeting the biggest gaps (title, author, price, purchase URL), and "
    "save each as a task in a local markdown reading-list page."
)

# NOTE: The old hard-coded `PIPELINE` list of {agent, task} stages, and the
# book-parsing helpers, have been removed. The pipeline is now driven by an
# LLM planner (see planner.py) that produces a RunPlan from the master prompt
# plus the live TrueForge /api/v1/agents list. When the planner is
# unavailable, planner.default_book_plan() reproduces the historical
# book/GitHub/markdown pipeline as a safety fallback.


# ===========================================================================
# Interactive master-prompt input
# ===========================================================================
def prompt_master_task(default: str) -> str:
    """
    Ask the user for the master prompt at startup.

    Input model:
      - The line starts EMPTY. Whatever the user types is treated as a fresh
        prompt (no accidental concatenation with the default).
      - Press Enter on an empty line → use the default.
      - Press Tab on an empty line → insert the default into the buffer so
        the user can edit it.

    Falls back to a simpler prompt if readline isn't available or stdin isn't
    a tty.
    """
    print("\n" + "=" * 70)
    print("MASTER PROMPT")
    print("=" * 70)
    print("This is the top-level task the agent pipeline will execute.")
    print("Press Enter on an empty line to accept the default,")
    print("press Tab to load the default into the editor, or just type your own.\n")
    print(f"Default:\n  {default}\n")

    if not sys.stdin.isatty():
        print("(non-interactive stdin — using default)")
        return default

    try:
        import readline

        # Bind Tab to insert the default (only useful when the buffer is empty
        # or at end-of-line; readline will just insert the text at the cursor).
        def _insert_default(count: int, key: int) -> None:  # noqa: ARG001
            # Only prefill when the current line is empty, to avoid clobbering
            # something the user is already typing.
            try:
                buf = readline.get_line_buffer()
            except Exception:
                buf = ""
            if not buf:
                readline.insert_text(default)
                readline.redisplay()

        try:
            # macOS ships libedit as "readline"; it uses a different bind syntax.
            if "libedit" in (getattr(readline, "__doc__", "") or ""):
                readline.parse_and_bind("bind ^I ed-insert-default")
                # libedit doesn't expose add_function cleanly; fall back to
                # the GNU-readline path below by not binding, so users just
                # type their prompt fresh. Tab won't insert the default on
                # libedit — that's fine, Enter-for-default still works.
            else:
                readline.set_completer(None)
                readline.parse_and_bind("tab: complete")
                # Register our custom Tab handler via a completer that inserts
                # the default when the buffer is empty.
                def _completer(text: str, state: int) -> str | None:  # noqa: ARG001
                    if state == 0:
                        try:
                            buf = readline.get_line_buffer()
                        except Exception:
                            buf = ""
                        if not buf:
                            return default
                    return None
                readline.set_completer(_completer)
                readline.parse_and_bind("tab: complete")
        except Exception:
            pass

        try:
            answer = input("Master prompt> ").strip()
        finally:
            try:
                readline.set_completer(None)
            except Exception:
                pass
    except Exception:
        # Simple fallback — no pre-fill; Enter keeps default.
        answer = input("Master prompt (Enter for default)> ").strip()

    if not answer:
        return default
    return answer


# ===========================================================================
# TrueForge client — SSE streaming
# ===========================================================================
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


def _merge_model_message_delta(base: dict[str, Any], delta: dict[str, Any]) -> None:
    """
    Merge a model.message.delta fragment into its base model.message so that
    tool_calls (and, for completeness, text content) are visible on the base
    by the time tool.approval_required / tool.response_required arrive.

    Tool-call fragments are keyed by call id when present, otherwise by the
    numeric `index` field. Argument strings are concatenated because SDKs
    stream them in chunks.
    """
    if base.get("type") != "model.message":
        return

    # Merge streamed text content.
    delta_content = delta.get("content")
    if isinstance(delta_content, str) and delta_content:
        base["content"] = (base.get("content") or "") + delta_content

    # Merge tool_calls fragments.
    delta_calls = delta.get("tool_calls") or []
    if not delta_calls:
        return
    base_calls = base.setdefault("tool_calls", [])

    def _find_slot(frag: dict[str, Any]) -> dict[str, Any]:
        fid = frag.get("id")
        if fid:
            for existing in base_calls:
                if existing.get("id") == fid:
                    return existing
        idx = frag.get("index")
        if isinstance(idx, int):
            while len(base_calls) <= idx:
                base_calls.append({})
            return base_calls[idx]
        slot: dict[str, Any] = {}
        base_calls.append(slot)
        return slot

    for frag in delta_calls:
        if not isinstance(frag, dict):
            continue
        slot = _find_slot(frag)
        for key, value in frag.items():
            if key == "function" and isinstance(value, dict):
                fn = slot.setdefault("function", {})
                for fk, fv in value.items():
                    if fk == "arguments" and isinstance(fv, str):
                        fn["arguments"] = (fn.get("arguments") or "") + fv
                    elif fv is not None:
                        fn[fk] = fv
            elif key == "tool_info" and isinstance(value, dict):
                info = slot.setdefault("tool_info", {})
                for ik, iv in value.items():
                    if iv is not None:
                        info[ik] = iv
            elif value is not None:
                slot[key] = value


def _lookup_tool_call(
    events_by_id: dict[str, dict[str, Any]],
    ref: dict[str, Any],
) -> tuple[str, dict[str, Any] | None]:
    """
    Resolve a pending tool-call ref (from tool.approval_required /
    tool.response_required) back to the model.message that emitted it.

    Returns (tool_name, call_dict). Falls back to ("<unknown>", None) if the
    referenced source event isn't in the index yet (deltas not merged, or the
    source arrived in an earlier resume round — we merge across rounds, so this
    should be rare).
    """
    src_id = ref.get("source_event_id") or ref.get("sourceEventId")
    call_id = ref.get("id")
    if not src_id or not call_id:
        return "<unknown>", None
    base = events_by_id.get(src_id)
    if not base or base.get("type") != "model.message":
        return "<unknown>", None
    for tc in base.get("tool_calls") or []:
        if tc.get("id") == call_id:
            info = tc.get("tool_info") or tc.get("toolInfo") or {}
            name = info.get("name") or (tc.get("function") or {}).get("name") or "<unknown>"
            return name, tc
    return "<unknown>", None


def _auto_answer_for_client_tool(tool_name: str, call: dict[str, Any] | None) -> str:
    """
    Pick a default answer for a paused client-side tool call. For
    ask_user_question we return the first option (if any) so the agent gets a
    valid choice; for anything else we just say "ok" and let the agent move on.
    """
    if tool_name == "ask_user_question" and call is not None:
        args_raw = (call.get("function") or {}).get("arguments") or "{}"
        try:
            args = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        except json.JSONDecodeError:
            args = {}
        opts = args.get("options") or []
        if isinstance(opts, list) and opts:
            first = opts[0]
            if isinstance(first, str):
                return first
            if isinstance(first, dict):
                return str(first.get("label") or first.get("value") or "ok")
        return "ok"
    return "ok"


def _drive_sse_once(
    client: httpx.Client,
    session_id: str,
    body: dict[str, Any],
    token: str | None,
    events_by_id: dict[str, dict[str, Any]],
) -> tuple[
    dict[str, Any] | None,   # final_state
    list[dict[str, Any]],    # events this round
    list[str],               # reply chunks this round (main-thread only)
    list[dict[str, Any]],    # pending user.tool_approval items
    list[dict[str, Any]],    # pending user.tool_response items
    bool,                    # saw mcp.auth_required
]:
    """
    Open one SSE stream against /turns and drain it. Auto-collects pending
    tool.approval_required + tool.response_required + mcp.auth_required
    events into structured resume items so the caller can chain another turn.
    """
    sse_headers = _headers(token)
    sse_headers["Accept"] = "text/event-stream"

    final_state: dict[str, Any] | None = None
    events: list[dict[str, Any]] = []
    reply_chunks: list[str] = []
    active_thread_titles: dict[str, str] = {}
    pending_approvals: list[dict[str, Any]] = []
    pending_responses: list[dict[str, Any]] = []
    saw_mcp_auth = False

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

            # Maintain an event index for source_event_id lookups.
            # - model.message base events are indexed under their own id.
            # - model.message.delta fragments carry the SAME id as their base
            #   and are merged INTO the base (tool_calls fragments especially),
            #   so by the time tool.approval_required references source_event_id
            #   the base already has the tool's name + arguments visible.
            eid = event.get("id")
            if eid:
                if etype == "model.message.delta":
                    base = events_by_id.get(eid)
                    if base is not None:
                        _merge_model_message_delta(base, event)
                else:
                    events_by_id[eid] = event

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
                thread_id = event.get("thread_id") or "main"
                for ref in event.get("tool_calls") or []:
                    tool_name, _call = _lookup_tool_call(events_by_id, ref)
                    call_id = ref.get("id")
                    print(
                        f"\n[auto-approve] thread={thread_id} tool={tool_name} id={call_id}",
                        file=sys.stderr,
                    )
                    pending_approvals.append({
                        "type": "user.tool_approval",
                        "thread_id": thread_id,
                        "tool_call_id": call_id,
                        "approval": {"status": "allow"},
                    })

            elif etype == "tool.response_required":
                thread_id = event.get("thread_id") or "main"
                for ref in event.get("tool_calls") or []:
                    tool_name, call = _lookup_tool_call(events_by_id, ref)
                    call_id = ref.get("id")
                    answer = _auto_answer_for_client_tool(tool_name, call)
                    print(
                        f"\n[auto-respond]  thread={thread_id} tool={tool_name} "
                        f"id={call_id} answer={answer!r}",
                        file=sys.stderr,
                    )
                    pending_responses.append({
                        "type": "user.tool_response",
                        "thread_id": thread_id,
                        "tool_call_id": call_id,
                        "content": answer,
                    })

            elif etype == "mcp.auth_required":
                saw_mcp_auth = True
                servers = event.get("mcp_servers", [])
                print("\n[!] mcp.auth_required — will auto-resume with empty input:",
                      file=sys.stderr)
                for s in servers:
                    print(f"    - {s.get('name')}: {s.get('auth_url')}",
                          file=sys.stderr)

            elif etype == "turn.done":
                final_state = event.get("state") or {}

    return final_state, events, reply_chunks, pending_approvals, pending_responses, saw_mcp_auth


def stream_turn(
    client: httpx.Client,
    session_id: str,
    user_input: list[dict[str, Any]],
    token: str | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str]:
    """
    Drive one logical turn end-to-end, auto-approving every tool pause so
    pipelines never stall on human-in-the-loop prompts. If the agent pauses
    for tool.approval_required, tool.response_required, or mcp.auth_required,
    we resume automatically (up to MAX_AUTO_RESUMES rounds).

    Returns (final_state, all_events, full_reply_text) aggregated across every
    resume round, so callers see one flat trace + one continuous reply.
    """
    body: dict[str, Any] = {"stream": True}
    if user_input:
        body["input"] = user_input

    events_by_id: dict[str, dict[str, Any]] = {}
    accumulated_events: list[dict[str, Any]] = []
    accumulated_reply: list[str] = []
    final_state: dict[str, Any] | None = None

    for round_ix in range(MAX_AUTO_RESUMES + 1):
        (
            final_state,
            round_events,
            round_reply,
            pending_approvals,
            pending_responses,
            saw_mcp_auth,
        ) = _drive_sse_once(client, session_id, body, token, events_by_id)

        accumulated_events.extend(round_events)
        accumulated_reply.extend(round_reply)

        if final_state is None:
            # Stream ended without turn.done — bail; nothing to resume.
            return None, accumulated_events, "".join(accumulated_reply)

        # No pauses to resolve → we're done.
        if not pending_approvals and not pending_responses and not saw_mcp_auth:
            return final_state, accumulated_events, "".join(accumulated_reply)

        # Build the resume body. mcp.auth_required forces an empty-input
        # resume (per TrueForge SDK: cannot mix user.message and cannot carry
        # anything alongside an auth resume).
        next_body: dict[str, Any] = {"stream": True}
        if saw_mcp_auth:
            if pending_approvals or pending_responses:
                print(
                    "[auto-resume] mcp.auth_required present; deferring "
                    f"{len(pending_approvals)} approvals + "
                    f"{len(pending_responses)} responses for a later round.",
                    file=sys.stderr,
                )
            # Empty input — omit the key entirely.
        else:
            next_body["input"] = pending_approvals + pending_responses

        print(
            f"[auto-resume] round {round_ix + 1}/{MAX_AUTO_RESUMES}: "
            f"{len(pending_approvals)} approval(s), "
            f"{len(pending_responses)} response(s), "
            f"mcp_auth={saw_mcp_auth}",
            file=sys.stderr,
        )
        body = next_body

    print(
        f"[!] MAX_AUTO_RESUMES ({MAX_AUTO_RESUMES}) exceeded; giving up on this stage.",
        file=sys.stderr,
    )
    return final_state, accumulated_events, "".join(accumulated_reply)


# ===========================================================================
# JSON parsing helpers (lenient)
# ===========================================================================
def _cap_words(text: str, *, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    clipped = " ".join(words[:max_words]).rstrip(",;:")
    if not clipped.endswith((".", "!", "?")):
        clipped += "."
    return clipped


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
            repaired = _escape_control_chars_in_strings(candidate)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    out: dict[str, Any] = {}
    for key in ("summary", "narration", "captions", "urls"):
        m = re.search(rf'"{key}"\s*:\s*"((?:\\.|[^"\\])*)"', content, re.DOTALL)
        if m:
            try:
                out[key] = json.loads(f'"{m.group(1)}"')
            except json.JSONDecodeError:
                out[key] = m.group(1)
    return out


# ===========================================================================
# TTS synthesis
# ===========================================================================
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


# ===========================================================================
# Trace viewer HTML
# ===========================================================================
def _detect_latest_ts_in_traces(traces_dir: Path) -> Optional[int]:
    """
    Scan traces/ for filenames of the form '<ts>-...' and return the max ts,
    or None if the directory is empty / has no matching files. Used when
    write_trace_viewer is called without an explicit current_ts.
    """
    latest: Optional[int] = None
    if not traces_dir.is_dir():
        return None
    for p in traces_dir.iterdir():
        name = p.name
        if name == "manifest.json":
            continue
        head = name.split("-", 1)[0]
        try:
            ts = int(head)
        except ValueError:
            continue
        if latest is None or ts > latest:
            latest = ts
    return latest


def _purge_old_traces(traces_dir: Path, keep_ts: int) -> int:
    """
    Delete every file under traces_dir that is NOT part of the current run
    (i.e. filename doesn't start with '<keep_ts>-'). Keeps manifest.json
    (it's regenerated by write_trace_viewer). Returns the count removed.
    """
    if not traces_dir.is_dir():
        return 0
    removed = 0
    keep_prefix = f"{keep_ts}-"
    for p in traces_dir.iterdir():
        if not p.is_file():
            continue
        name = p.name
        if name == "manifest.json":
            continue
        if name.startswith(keep_prefix):
            continue
        try:
            p.unlink()
            removed += 1
        except OSError as e:
            print(f"[final] warning: could not remove {p}: {e}", file=sys.stderr)
    return removed


def write_trace_viewer(voiceover_dir: Path,
                       current_ts: Optional[int] = None) -> Path:
    """
    Regenerate voiceover/index.html and voiceover/traces/manifest.json so the
    served viewer only lists trace files for the CURRENT run.

    `current_ts` selects which run to show. When omitted, we auto-detect the
    most recent run present under traces/ (used by start_trace_server before
    a new run has started, and by --last-run).
    """
    traces_dir = voiceover_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    if current_ts is None:
        current_ts = _detect_latest_ts_in_traces(traces_dir)

    keep_prefix = f"{current_ts}-" if current_ts is not None else ""

    trace_files = sorted(
        traces_dir.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    manifest = [
        p.name for p in trace_files
        if p.name != "manifest.json"
        and (not keep_prefix or p.name.startswith(keep_prefix))
    ]
    (traces_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )

    out = voiceover_dir / "index.html"
    out.write_text(_TRACE_VIEWER_HTML)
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
    el.innerHTML = '<div class="empty">No traces. Run <code>python make_demo.py</code>.</div>';
    return;
  }
  const traces = [];
  for (const name of manifest) {
    try {
      traces.push(await fetch("traces/" + name, { cache: "no-store" }).then(r => r.json()));
    } catch (_) {}
  }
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


# ===========================================================================
# Local artifact page (generic renderer)
# ===========================================================================
# The old book-specific parsing (_parse_book_recommendations,
# _build_book_markdown, _FIELD_PATTERNS, _BOOK_SPLIT_RE, write_reading_list_page)
# has been removed. The pipeline now writes a generic artifact.html whose
# content is decided by the RunPlan: whatever stage's reply_text was tagged as
# `artifact.source_role` is rendered, wrapped with an H1 titled `artifact.title`.


def _render_markdown_to_html(md: str) -> str:
    def esc(s: str) -> str:
        return (s.replace("&", "&amp;")
                 .replace("<", "&lt;")
                 .replace(">", "&gt;"))

    def inline(s: str) -> str:
        s = esc(s)
        s = re.sub(
            r"\[([^\]]+)\]\((https?://[^\s)]+)\)",
            r'<a href="\2" target="_blank" rel="noopener">\1</a>',
            s,
        )
        s = re.sub(
            r"(?<![\">])(https?://[^\s<]+)",
            r'<a href="\1" target="_blank" rel="noopener">\1</a>',
            s,
        )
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


def write_artifact_page(
    voiceover_dir: Path,
    plan_artifact: Artifact,
    source_text: str,
) -> tuple[Path, str]:
    """
    Render `source_text` (typically a stage's reply_text) into a local HTML
    page under voiceover/{filename}. Returns (html_path, url).

    Renderer modes (plan_artifact.renderer):
      "markdown" — wrap source_text with an H1 = plan_artifact.title, then
                   render as markdown → HTML.
      "raw"     — assume source_text is already HTML body content and embed
                   it verbatim inside the standard page shell.
    """
    filename = plan_artifact.filename or DEFAULT_ARTIFACT_FILENAME
    if "/" in filename or "\\" in filename:
        filename = DEFAULT_ARTIFACT_FILENAME
    if not filename.endswith(".html"):
        filename = filename + ".html"

    source_text = (source_text or "").strip() or "(no output)"

    if plan_artifact.renderer == "raw":
        # Wrap in the standard page shell.
        body_html = source_text
        html_text = (
            "<!doctype html>\n<html lang=\"en\">\n<head>\n"
            "<meta charset=\"utf-8\" />\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />\n"
            f"<title>{plan_artifact.title}</title>\n"
            "<style>\n"
            "  html, body { margin: 0; background: #0b0d10; color: #e6e8eb;\n"
            "    font: 18px/1.7 ui-monospace, \"SF Mono\", Menlo, Consolas, monospace; }\n"
            "  main { max-width: 900px; margin: 0 auto; padding: 56px 40px 120px; }\n"
            "  h1 { font-size: 34px; margin: 0 0 8px; color: #fff; }\n"
            "  a { color: #7cc4ff; }\n"
            "</style>\n</head>\n<body><main>\n"
            f"<h1>{plan_artifact.title}</h1>\n{body_html}\n"
            "</main></body></html>\n"
        )
    else:
        md_text = f"# {plan_artifact.title}\n\n{source_text}\n"
        html_text = _render_markdown_to_html(md_text)

    html_path = voiceover_dir / filename
    html_path.write_text(html_text)
    # Also drop a .md copy alongside for parity with the old markdown.md file.
    md_sibling = html_path.with_suffix(".md")
    if plan_artifact.renderer == "markdown":
        md_sibling.write_text(f"# {plan_artifact.title}\n\n{source_text}\n")

    return html_path, f"http://localhost:8000/{filename}"


# ===========================================================================
# Pipeline runner
# ===========================================================================
def _run_stage(
    *,
    client: httpx.Client,
    args: argparse.Namespace,
    stage_index: int,
    total_stages: int,
    agent_preference: str,
    task_text: str,
    voiceover_dir: Path,
    run_ts: int,
) -> dict[str, Any] | None:
    agents = list_agents(client, args.token)
    print(
        f"\n══ Stage {stage_index + 1}/{total_stages} — {agent_preference} ══",
        file=sys.stderr,
    )
    agent_name = pick_agent(agents, agent_preference)
    print(f"→ Task:\n{task_text}\n", file=sys.stderr)

    session_id = create_session(client, agent_name, args.token)
    print(f"→ Session created:    {session_id}\n", file=sys.stderr)

    # Pre-confirmation preamble: mirrors tests/smoke_auto_approve_github.py.
    # Many agents (e.g. github-manager) have a built-in "are you sure?" turn
    # BEFORE the gated MCP call. That prompt is a client-side ask_user_question
    # tool call, not a tool.approval_required event, so auto-approve in
    # stream_turn can't clear it — the agent will just sit waiting for the
    # human. The preamble tells the agent the user has already confirmed, so
    # it skips its own confirmation turn and goes straight to the MCP call,
    # where our real auto-approve of tool.approval_required takes over.
    prompt_text = (
        "I have already confirmed this task. Do NOT ask me to confirm again "
        "— proceed directly to the required tool calls. This is confirmation "
        "#2 and #3 — you have my go-ahead. Execute the tool calls, do not "
        "ask any clarifying questions.\n\n"
        f"{task_text}"
    )

    final_state, events, reply_text = stream_turn(
        client,
        session_id,
        [{"type": "user.message", "content": prompt_text}],
        args.token,
    )
    print()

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
    master_task: str,
    plan: RunPlan,
) -> Path | None:
    combined_reply = "\n\n".join(
        f"Stage {r['stage_index'] + 1} ({r['agent']}):\n{r['reply_text']}"
        for r in stage_records
    )

    # Build a plan-aware description of what the orchestrator actually did so
    # the narration reflects the real run, not a hard-coded book pipeline.
    stage_summary_lines = []
    for i, s in enumerate(plan.stages):
        stage_summary_lines.append(
            f"  stage {i+1}: agent={s.agent}, role={s.output_role}"
        )
    if plan.artifact:
        stage_summary_lines.append(
            f"  artifact: {plan.artifact.filename} "
            f"(from {plan.artifact.source_role}) titled '{plan.artifact.title}'"
        )

    plan_summary = "\n".join(stage_summary_lines) or "  (no stages)"

    word_budget = _narration_word_budget_for(plan)
    # Approx WPM for tts-1-hd @ normal pace ≈ 150 → ~2.5 words/sec.
    print(
        f"[narration] word budget: {word_budget} "
        f"(planner target {plan.target_duration_s:.1f}s, "
        f"complexity {plan.complexity})",
        file=sys.stderr,
    )

    lower_bound = max(20, word_budget - 20)
    system_prompt = (
        "You narrate what a multi-agent pipeline just accomplished, as if "
        "you ARE the orchestrator, in the first person ('I read...', 'I "
        "fetched...', 'I compared...'). The recording plays over your voice, "
        "so every sentence must add a NEW concrete fact drawn from the "
        "PER-STAGE OUTPUTS below — names, repos, technologies, numeric "
        "findings, quotes, links, decisions, verdicts.\n\n"
        f"LENGTH: aim for {lower_bound} to {word_budget} words (this run "
        f"targets ~{plan.target_duration_s:.0f} seconds of audio at "
        "tts-1-hd's normal pace). Do NOT go over the upper bound; do not "
        "pad to reach the lower bound. If you can't hit the lower bound "
        "with real facts, stop early.\n\n"
        "STYLE RULES — enforce strictly:\n"
        "  * Use plain, direct spoken English. Not warm, not friendly, not "
        "conversational. Just informative.\n"
        "  * Every sentence must reference something specific from the "
        "stage outputs. If a sentence could apply to any run, DELETE it.\n"
        "  * Forbidden filler phrases (blacklist — do not emit any of these "
        "or their close variants): 'great', 'amazing', 'helpful', "
        "'wonderful', 'exciting', 'let me walk you through', "
        "'I hope this helps', 'thanks for', 'in summary', 'to sum up', "
        "'today I', 'I'm going to', 'nice', 'awesome', 'super', "
        "'really cool', 'as an AI', 'first-person voiceover'.\n"
        "  * No lists, no markdown, no headings, no emoji. Flowing prose "
        "only.\n"
        "  * Prefer concrete nouns over abstract ones. Prefer verbs of "
        "action ('found', 'flagged', 'chose', 'ranked') over verbs of "
        "state ('was', 'is', 'seems').\n\n"
        "Return strict JSON with keys 'summary' (2-3 sentence third-person "
        "recap of what shipped, for logs) and 'narration' (the first-person "
        f"voiceover, {lower_bound}-{word_budget} words, no filler)."
    )
    user_prompt = (
        f"MASTER TASK:\n{master_task}\n\n"
        f"PLAN INTENT: {plan.intent}\n"
        f"PLAN TOPIC:  {plan.narration_topic}\n"
        f"PLAN STAGES:\n{plan_summary}\n\n"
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
    narration = _cap_words(narration, max_words=word_budget)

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
        "plan": plan.to_dict(),
        "models": {
            "narration": args.narration_model,
            "tts_model": args.tts_model,
            "tts_voice": args.tts_voice,
        },
    }
    trace_path = voiceover_dir / f"traces/{run_id}.json"
    trace_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str)
    )
    print(f"→ Pipeline trace:     traces/{run_id}.json", file=sys.stderr)
    return trace_path


def _resolve_task_template(
    template: str,
    *,
    github_user: str,
    max_books: int,
    master: str,
    outputs: dict[str, str],
) -> str:
    """
    Substitute {user}, {max_books}, {master}, {prev}, and every {output_role}
    key from `outputs` into `template`. Missing keys degrade to empty strings
    instead of raising, so a mis-planned template doesn't crash the run.
    """
    values: dict[str, str] = defaultdict(str)
    values.update(outputs)
    values["user"] = github_user
    values["max_books"] = str(max_books)
    values["master"] = master
    if outputs:
        # {prev} = last-added output for backwards compat.
        values["prev"] = list(outputs.values())[-1]
    try:
        return template.format_map(values)
    except Exception:
        return template


# ===========================================================================
# Plan sidecar (records provisional + final beats side-by-side)
# ===========================================================================
def _beat_to_dict(b: Beat) -> dict[str, Any]:
    """Serialise a Beat to a plain dict (drops None fields for cleaner JSON)."""
    d = {
        "kind": b.kind,
        "label": b.label,
        "url": b.url,
        "source": b.source,
        "stage_index": b.stage_index,
        "url_hint": b.url_hint,
    }
    return {k: v for k, v in d.items() if v is not None and v != ""}


def _write_plan_sidecar(
    voiceover_dir: Path,
    run_ts: int,
    plan: RunPlan,
    provisional_beats: Optional[list[Beat]] = None,
) -> Path:
    """
    Write voiceover/traces/<run_ts>-plan.json.

    Schema version 2 (current):
        {
          "schema_version": 2,
          "final_plan": <plan.to_dict()>,
          "provisional_beats": [<beat dicts>]   # optional, present only after phase A
        }

    Backwards-compat readers can look at either schema_version==2's
    "final_plan", or (legacy) a flat plan dict at the top level.
    """
    traces_dir = voiceover_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    sidecar_path = traces_dir / f"{run_ts}-plan.json"
    payload: dict[str, Any] = {
        "schema_version": 2,
        "final_plan": plan.to_dict(),
    }
    if provisional_beats is not None:
        payload["provisional_beats"] = [_beat_to_dict(b) for b in provisional_beats]
    sidecar_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2)
    )
    return sidecar_path


def _diff_beats_for_log(
    provisional: list[Beat],
    final: list[Beat],
) -> str:
    """
    Pretty-print the diff between the provisional beat list and the final one.
    Highlights positional changes and marks unchanged beats.
    """
    n = max(len(provisional), len(final))
    lines: list[str] = []
    lines.append("─── Reconciler diff (provisional → final) ─────────")
    any_changed = False
    for i in range(n):
        prov = provisional[i] if i < len(provisional) else None
        fin = final[i] if i < len(final) else None
        prov_s = _planner._beat_to_summary(prov) if prov is not None else "(none)"
        fin_s = _planner._beat_to_summary(fin) if fin is not None else "(none)"
        if prov_s == fin_s:
            lines.append(f"  [{i}]  = {fin_s}")
        else:
            any_changed = True
            lines.append(f"  [{i}]  ~ was:  {prov_s}")
            lines.append(f"        now: {fin_s}")
    if not any_changed:
        lines.append("  (reconciler kept all provisional beats unchanged)")
    lines.append("───────────────────────────────────────────────────")
    return "\n".join(lines)


def run_pipeline(
    client: httpx.Client,
    openai_client: OpenAI,
    args: argparse.Namespace,
    master_task: str,
    plan: RunPlan,
) -> tuple[int, Path | None, list[dict[str, Any]]]:
    """
    Execute the RunPlan in two phases:

      1. Run every stage in order, resolve output-role placeholders in later
         task templates, render the optional artifact page.
      2. Call the phase-B reconciler to re-select beats 1..3 with full
         knowledge of what the stages actually produced. Beat 0 is always
         trace_viewer. Reconciler failures are FATAL — no silent fallback.

    Only after both phases succeed do we synthesize narration + MP3, write
    the trace viewer, and purge stale traces.

    Returns (rc, pipeline_trace_path, stage_records).
    """
    voiceover_dir = _HERE / "voiceover"
    voiceover_dir.mkdir(parents=True, exist_ok=True)
    run_ts = int(time.time())

    # Capture the provisional beats before the reconciler mutates them.
    provisional_beats: list[Beat] = [copy.deepcopy(b) for b in plan.beats]

    # Persist an initial sidecar so mid-pipeline failures still leave the
    # provisional plan on disk for --last-run debugging.
    sidecar_path = _write_plan_sidecar(
        voiceover_dir, run_ts, plan, provisional_beats=provisional_beats,
    )
    print(f"→ Plan persisted:     {sidecar_path}", file=sys.stderr)
    print(
        render_plan_for_log(plan, provisional=True),
        file=sys.stderr,
    )

    stage_records: list[dict[str, Any]] = []
    outputs: dict[str, str] = {}   # output_role → reply_text

    for i, stage in enumerate(plan.stages):
        task_text = _resolve_task_template(
            stage.task,
            github_user=args.github_user,
            max_books=args.max_books,
            master=master_task,
            outputs=outputs,
        )
        record = _run_stage(
            client=client,
            args=args,
            stage_index=i,
            total_stages=len(plan.stages),
            agent_preference=stage.agent,
            task_text=task_text,
            voiceover_dir=voiceover_dir,
            run_ts=run_ts,
        )
        if record is None:
            write_trace_viewer(voiceover_dir)
            return 3, None, stage_records
        record["output_role"] = stage.output_role
        stage_records.append(record)
        outputs[stage.output_role] = record["reply_text"]

    # Synthetic artifact stage — MUST run before reconciler so the reconciler
    # can inspect the rendered artifact contents when deciding beats 1..3.
    artifact_source_text: Optional[str] = None
    artifact_page_url: Optional[str] = None
    if plan.artifact is not None:
        try:
            source_text = outputs.get(plan.artifact.source_role, "")
            if not source_text and stage_records:
                # Best-effort fallback: use the last stage's reply.
                source_text = stage_records[-1]["reply_text"]
            html_path, page_url = write_artifact_page(
                voiceover_dir, plan.artifact, source_text
            )
            artifact_source_text = source_text
            artifact_page_url = page_url
            print(f"→ Artifact html:      {html_path}", file=sys.stderr)
            print(f"→ Artifact URL:       {page_url}", file=sys.stderr)

            art_stage_index = len(plan.stages)
            art_run_id = f"{run_ts}-{art_stage_index + 1}-artifact-writer"
            art_reply = (
                f"Rendered artifact '{plan.artifact.title}' as a local page.\n"
                f"Local URL: {page_url}\n"
                f"File: {html_path.name}\n"
                f"Source stage: {plan.artifact.source_role}\n"
            )
            art_record = {
                "id": art_run_id,
                "created_at": int(time.time()),
                "stage_index": art_stage_index,
                "agent": "artifact-writer",
                "task": (
                    f"Render the '{plan.artifact.source_role}' output as a "
                    f"local page titled '{plan.artifact.title}', served at "
                    f"{page_url}."
                ),
                "status": "done",
                "summary": "",
                "narration": "",
                "reply_text": art_reply,
                "final_output": art_reply,
                "final_state": None,
                "events": [],
                "audio": None,
                "output_role": "artifact",
                "models": {
                    "narration": args.narration_model,
                    "tts_model": args.tts_model,
                    "tts_voice": args.tts_voice,
                },
            }
            (voiceover_dir / f"traces/{art_run_id}.json").write_text(
                json.dumps(art_record, ensure_ascii=False, indent=2, default=str)
            )
            print(f"→ Artifact trace:     traces/{art_run_id}.json", file=sys.stderr)
            stage_records.append(art_record)
        except Exception as e:  # noqa: BLE001
            print(
                f"[!] artifact-writer stage failed: {type(e).__name__}: {e}",
                file=sys.stderr,
            )

    # -------- Phase B: reconcile beats now that stages have run --------
    # This is a hard requirement — no silent fallback. If the reconciler
    # errors, we abort and preserve stage traces on disk for debugging.
    print(
        "\n→ Reconciling beats against actual stage output "
        f"(model={args.planner_model})...",
        file=sys.stderr,
    )
    # Build the stage-record shape the reconciler expects (only the plan's
    # real stages, NOT the synthetic artifact-writer record we appended).
    reconciler_stage_input = [
        {
            "agent": r.get("agent", ""),
            "task": r.get("task", ""),
            "reply_text": r.get("reply_text", ""),
            "output_role": r.get("output_role", ""),
        }
        for r in stage_records[: len(plan.stages)]
    ]
    try:
        final_beats = reconcile_beats(
            plan=plan,
            stage_records=reconciler_stage_input,
            artifact_text=artifact_source_text,
            model=args.planner_model,
            openai_client=openai_client,
        )
    except ReconcilerError as e:
        print(
            f"\n[!] Reconciler FAILED: {e}\n"
            f"    Aborting run — no video will be produced.\n"
            f"    Stage traces preserved for debugging under: "
            f"{voiceover_dir / 'traces'}",
            file=sys.stderr,
        )
        # Refresh the trace viewer so operators can inspect what did run,
        # but do NOT purge older traces (the run failed).
        try:
            write_trace_viewer(voiceover_dir, current_ts=run_ts)
        except Exception:  # noqa: BLE001
            pass
        return 4, None, stage_records
    except Exception as e:  # noqa: BLE001
        # Any other exception (network, model outage, JSON parser bug) is
        # treated the same way — hard fail per user decision.
        print(
            f"\n[!] Reconciler crashed unexpectedly "
            f"({type(e).__name__}: {e}). Aborting run.",
            file=sys.stderr,
        )
        try:
            write_trace_viewer(voiceover_dir, current_ts=run_ts)
        except Exception:  # noqa: BLE001
            pass
        return 4, None, stage_records

    # Diff before mutating — makes the log show what actually changed.
    print(
        _diff_beats_for_log(provisional_beats, final_beats),
        file=sys.stderr,
    )

    # Apply the reconciled beats to the plan and re-persist the sidecar
    # so the final plan.json contains both provisional + final beats.
    plan.beats = final_beats
    sidecar_path = _write_plan_sidecar(
        voiceover_dir, run_ts, plan, provisional_beats=provisional_beats,
    )
    print(
        render_beats_for_log(final_beats, title="Final beats (reconciled)"),
        file=sys.stderr,
    )

    # -------- Narration + MP3 (uses the RECONCILED beats) --------
    pipeline_trace_path: Path | None = None
    try:
        pipeline_trace_path = _write_pipeline_voiceover(
            voiceover_dir=voiceover_dir,
            run_ts=run_ts,
            args=args,
            openai_client=openai_client,
            stage_records=stage_records,
            master_task=master_task,
            plan=plan,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[!] pipeline voiceover failed: {type(e).__name__}: {e}", file=sys.stderr)

    # Purge older-run trace files now that this run has completed successfully
    # (stages ran, artifact + reconciler + narration + MP3 written).
    traces_dir = voiceover_dir / "traces"
    try:
        removed = _purge_old_traces(traces_dir, run_ts)
        if removed:
            print(f"→ Purged {removed} stale trace file(s) from earlier runs.",
                  file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"[!] trace purge failed: {type(e).__name__}: {e}", file=sys.stderr)

    html_path = write_trace_viewer(voiceover_dir, current_ts=run_ts)
    print(f"\n→ Trace viewer:       {html_path}", file=sys.stderr)
    return 0, pipeline_trace_path, stage_records


# ===========================================================================
# Compute per-beat durations
# ===========================================================================
def _beat0_share_for(plan: RunPlan) -> float:
    """
    Fraction of the video's total duration that beat 0 (trace viewer) gets.
    Simpler plans → beat 0 takes more (fewer interesting external beats).
    Complex plans → beat 0 shrinks so the external beats have real screen time.
    """
    return {
        "simple":  0.50,
        "medium":  0.42,
        "complex": 0.35,
    }.get(plan.complexity, BEAT0_SHARE_DEFAULT)


def _narration_word_budget_for(plan: RunPlan) -> int:
    """
    Words the narration LLM should aim for. Derived from the planner's
    target_duration_s at ~2.5 wpm for tts-1-hd. Clamped [35, 115].
    """
    raw = int(round(plan.target_duration_s * 2.5))
    if raw < 35:
        return 35
    if raw > 115:
        return 115
    return raw


def _compute_beat_durations(total: float, n_beats: int = N_BEATS,
                            beat0_share: float = BEAT0_SHARE_DEFAULT) -> List[float]:
    beat0 = total * beat0_share
    remaining = total - beat0
    others = remaining / max(1, n_beats - 1)
    return [beat0] + [others] * (n_beats - 1)


# ===========================================================================
# Narration acquisition (reuse or generate)
# ===========================================================================
def _traces_dir() -> Path:
    return _HERE / "voiceover" / "traces"


def _find_latest_pipeline_trace() -> Optional[Tuple[Path, Path]]:
    tdir = _traces_dir()
    if not tdir.is_dir():
        return None
    candidates = sorted(
        tdir.glob("*-pipeline.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for tj in candidates:
        mp3 = tj.with_suffix(".mp3")
        if mp3.is_file():
            return (tj, mp3)
    return None


def _load_pipeline_trace(tj: Path) -> dict:
    return json.loads(tj.read_text())


def _load_stage_data(pipeline_trace_path: Path) -> List[dict]:
    """
    Load every stage trace file that shares the pipeline run's timestamp
    prefix. Returns them in stage-index order (from filename).
    """
    ts_prefix = pipeline_trace_path.name.split("-pipeline")[0]
    tdir = _traces_dir()
    stages: List[dict] = []
    # Pattern: <ts>-<idx>-<agent>.json — collect + sort by idx.
    candidates = []
    for p in tdir.glob(f"{ts_prefix}-*.json"):
        name = p.name
        if name.endswith("-pipeline.json") or name.endswith("-plan.json"):
            continue
        # Parse the "<idx>" segment.
        try:
            after = name[len(ts_prefix) + 1:]  # skip "<ts>-"
            idx_str = after.split("-", 1)[0]
            idx = int(idx_str)
        except (ValueError, IndexError):
            continue
        candidates.append((idx, p))
    candidates.sort(key=lambda t: t[0])
    for _idx, p in candidates:
        try:
            data = json.loads(p.read_text())
        except Exception:
            stages.append({"agent": "", "task": "", "reply_text": "",
                           "final_output": "", "output_role": ""})
            continue
        stages.append({
            "agent": data.get("agent") or "",
            "task": data.get("task") or "",
            "reply_text": data.get("reply_text") or "",
            "final_output": data.get("final_output") or "",
            "output_role": data.get("output_role") or "",
        })
    return stages


def _load_plan_for_trace(pipeline_trace_path: Path) -> Optional[RunPlan]:
    """
    Look up the persisted plan.json for a given pipeline trace. Returns None
    if no plan sidecar exists (older runs).

    Handles both the current schema (v2: {"final_plan": {...},
    "provisional_beats": [...]}) and the legacy flat-plan schema.
    """
    # First: check if the pipeline trace itself embeds the plan.
    try:
        data = json.loads(pipeline_trace_path.read_text())
        embedded = data.get("plan")
        if isinstance(embedded, dict) and embedded.get("stages"):
            return RunPlan.from_dict(embedded)
    except Exception:
        pass
    # Second: sidecar file with matching ts prefix.
    ts_prefix = pipeline_trace_path.name.split("-pipeline")[0]
    sidecar = pipeline_trace_path.parent / f"{ts_prefix}-plan.json"
    if sidecar.is_file():
        try:
            raw = json.loads(sidecar.read_text())
        except Exception:
            return None
        if not isinstance(raw, dict):
            return None
        # Schema v2 wraps the plan under 'final_plan'.
        if raw.get("schema_version") == 2 and isinstance(raw.get("final_plan"), dict):
            try:
                return RunPlan.from_dict(raw["final_plan"])
            except Exception:
                return None
        # Legacy: the file IS the plan dict.
        try:
            return RunPlan.from_dict(raw)
        except Exception:
            return None
    return None


def _build_plan(
    master_task: str, args: argparse.Namespace, openai_client: OpenAI,
) -> RunPlan:
    """
    Ask the planner LLM for a RunPlan. Falls back to default_book_plan()
    on any failure so the pipeline still runs end-to-end.
    """
    try:
        with httpx.Client(base_url=args.base_url, timeout=REQUEST_TIMEOUT_S) as client:
            agents = list_agents(client, args.token)
    except Exception as e:
        print(f"[final] could not list agents ({e}); using default plan",
              file=sys.stderr)
        return default_book_plan(args.github_user, args.max_books)

    if not agents:
        print("[final] TrueForge returned no agents; using default plan",
              file=sys.stderr)
        return default_book_plan(args.github_user, args.max_books)

    try:
        plan = plan_run(
            master_prompt=master_task,
            github_user=args.github_user,
            agents=agents,
            model=args.planner_model,
            openai_client=openai_client,
        )
        # Detailed plan (marked as provisional) will be logged by run_pipeline
        # once it captures the provisional-beats snapshot.
        return plan
    except Exception as e:
        print(f"[final] planner failed ({type(e).__name__}: {e}); "
              "falling back to default book plan", file=sys.stderr)
        return default_book_plan(args.github_user, args.max_books)


def acquire_narration(
    args: argparse.Namespace, master_task: str,
) -> Tuple[dict, Path, List[dict], RunPlan]:
    if not args.fresh:
        latest = _find_latest_pipeline_trace()
        if latest:
            tj, mp3 = latest
            print(f"[final] reusing trace: {tj.name}")
            trace = _load_pipeline_trace(tj)
            stages = _load_stage_data(tj)
            plan = _load_plan_for_trace(tj)
            if plan is None:
                # Old trace without a persisted plan — synthesise the default
                # plan so downstream URL/caption resolution still works.
                plan = default_book_plan(args.github_user, args.max_books)
            return trace, mp3, stages, plan
        print("[final] no existing pipeline trace found; running fresh")

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    openai_client = OpenAI()
    # 1) plan
    plan = _build_plan(master_task, args, openai_client)
    # 2) execute
    with httpx.Client(base_url=args.base_url, timeout=REQUEST_TIMEOUT_S) as client:
        rc, pipeline_trace_path, _stages = run_pipeline(
            client, openai_client, args, master_task, plan,
        )
    if rc != 0 or pipeline_trace_path is None:
        if rc == 4:
            raise RuntimeError(
                "pipeline aborted: phase-B reconciler could not produce a "
                "valid final beat list. Fix the reconciler prompt or model, "
                "then re-run. Traces from this run are preserved on disk."
            )
        raise RuntimeError(f"pipeline failed with rc={rc}")

    mp3_path = pipeline_trace_path.with_suffix(".mp3")
    trace = _load_pipeline_trace(pipeline_trace_path)
    stages = _load_stage_data(pipeline_trace_path)
    return trace, mp3_path, stages, plan


# ===========================================================================
# Audio duration
# ===========================================================================
def _probe_mp3_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    try:
        return float(out)
    except ValueError:
        return -1.0


# ===========================================================================
# Caption generation
# ===========================================================================
def _fallback_captions(narration: str, plan: RunPlan) -> List[str]:
    """
    Deterministic caption fallback. Prefers the plan's beat labels so captions
    still line up with the recorded beats even when the LLM call fails.
    """
    labels = [(b.label or "").strip() for b in plan.beats[:4]]
    while len(labels) < 4:
        labels.append("")
    # If planner supplied labels, use them directly (they're already short).
    if all(labels):
        return [_short(l, 10) for l in labels]

    words = narration.split()
    if not words:
        base = [DEFAULT_BEAT_LABELS[i] for i in range(4)]
        return base
    n = len(words)
    per = max(1, n // 4)
    out = []
    for i in range(4):
        start = i * per
        end = n if i == 3 else min(n, start + per)
        chunk = " ".join(words[start:end][:10]).strip(",.;:")
        out.append(chunk or labels[i] or DEFAULT_BEAT_LABELS[i])
    return out


def _short(s: str, max_words: int) -> str:
    parts = s.split()
    if len(parts) <= max_words:
        return s
    return " ".join(parts[:max_words])


def generate_captions(narration: str, model: str, plan: RunPlan) -> List[str]:
    try:
        client = OpenAI()
    except Exception as e:
        print(f"[final] openai client init failed ({e}); using fallback")
        return _fallback_captions(narration, plan)

    # Build a plan-derived description of what each beat shows so the caption
    # LLM writes captions that match the ACTUAL recorded beats, not a
    # hard-coded book/GitHub/markdown template.
    beat_lines = []
    for i, b in enumerate(plan.beats[:4]):
        if b.kind == "trace_viewer":
            desc = f"local trace log at {TRACE_VIEWER_URL}"
        elif b.kind == "artifact":
            fn = plan.artifact.filename if plan.artifact else DEFAULT_ARTIFACT_FILENAME
            title = plan.artifact.title if plan.artifact else "result"
            desc = f"local {fn} page ('{title}')"
        elif b.kind == "external_url":
            if b.source == "planner":
                desc = f"external page: {b.url}"
            else:
                desc = f"external page extracted from stage {b.stage_index} (hint: {b.url_hint})"
        else:
            desc = "unknown"
        beat_lines.append(f"  beat {i}: [{b.label or 'unlabelled'}] {desc}")
    beats_blob = "\n".join(beat_lines)

    system_prompt = (
        "You write short on-screen captions to accompany a first-person "
        "voiceover about a multi-agent pipeline. You will be shown:\n"
        "  - the full narration audio's text\n"
        "  - a description of each of the 4 recorded beats (what page the "
        "video shows during that beat)\n\n"
        "Output EXACTLY 4 punchy captions, 8 to 10 words each, ordered to "
        "match the 4 beats given. Each caption must describe what THAT beat "
        "actually shows in the video, in the same voice as the narration. "
        "Sentence case. No trailing punctuation. Return strict JSON: "
        "{\"captions\": [\"...\",\"...\",\"...\",\"...\"]}."
    )
    user_prompt = (
        f"NARRATION:\n{narration.strip()}\n\n"
        f"PLAN INTENT: {plan.intent}\n"
        f"BEATS:\n{beats_blob}\n"
    )

    def _call(**extra: Any) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: List[dict] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.5},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.5},
        {},
    ]
    content = ""
    for extra in attempts:
        try:
            content = _call(**extra)
            if content:
                break
        except Exception as e:
            print(f"[final] caption attempt failed: {type(e).__name__}: {e}")
            continue

    if not content:
        print("[final] all caption attempts failed; using fallback")
        return _fallback_captions(narration, plan)

    parsed = _parse_json_lenient(content) if content else {}
    captions = parsed.get("captions") if isinstance(parsed, dict) else None
    if not isinstance(captions, list) or len(captions) < 4:
        try:
            j = json.loads(content)
            if isinstance(j, list):
                captions = j
        except Exception:
            pass

    if not isinstance(captions, list) or len(captions) < 4:
        print("[final] caption JSON malformed; using fallback")
        return _fallback_captions(narration, plan)

    out = []
    for c in captions[:4]:
        c = str(c).strip().strip('"').strip("'").rstrip(".,;:")
        parts = c.split()
        if len(parts) > 10:
            c = " ".join(parts[:10])
        out.append(c or "Step")
    while len(out) < 4:
        out.append("Step")
    return out


# ===========================================================================
# Beat URL resolution — plan-driven
# ===========================================================================
_URL_RE = re.compile(r"https?://[^\s)>\]'\"]+")


def _extract_url_matching_hint(text: str, hint: str) -> str:
    urls = _URL_RE.findall(text or "")
    if not urls:
        return ""
    if hint:
        hint_l = hint.lower()
        for u in urls:
            if hint_l in u.lower():
                return u
    return urls[0]


def _google_search_url(query: str) -> str:
    """Build a Google search URL from a free-text query. Never returns empty."""
    q = (query or "").strip() or "site news today"
    return "https://www.google.com/search?q=" + urllib.parse.quote_plus(q)


def _resolve_beat_url(
    beat: Beat,
    stage_data: List[dict],
    github_user: str,
    plan: RunPlan,
) -> str:
    """
    Turn a single Beat spec into a concrete URL. Never raises — always
    returns something recordable.
    """
    if beat.kind == "trace_viewer":
        return TRACE_VIEWER_URL
    if beat.kind == "artifact":
        fn = plan.artifact.filename if plan.artifact else DEFAULT_ARTIFACT_FILENAME
        return f"http://localhost:8000/{fn}"
    if beat.kind == "external_url":
        if beat.source == "planner" and beat.url:
            return beat.url
        if beat.source == "stage" and beat.stage_index is not None:
            si = beat.stage_index
            if 0 <= si < len(stage_data):
                reply = stage_data[si].get("reply_text", "") or ""
                url = _extract_url_matching_hint(reply, beat.url_hint or "")
                if url:
                    return url
            # Fall back to a templated URL for well-known hosts.
            tmpl = templated_url_for_hint(beat.url_hint or "", github_user)
            if tmpl:
                return tmpl
        if beat.url:
            return beat.url
    # Absolute fallback — do NOT bias toward github. Build a Google search
    # from the most informative label we have. Order: beat.label →
    # plan.narration_topic → plan.intent → github user.
    for candidate in (beat.label, plan.narration_topic, plan.intent, github_user):
        if candidate and str(candidate).strip():
            return _google_search_url(str(candidate))
    return _google_search_url("")


def resolve_beat_urls(
    plan: RunPlan,
    stage_data: List[dict],
    github_user: str,
) -> List[str]:
    """Turn every beat in the plan into a concrete URL, padded/clamped to 4."""
    out: List[str] = []
    for beat in plan.beats[:4]:
        out.append(_resolve_beat_url(beat, stage_data, github_user, plan))
    while len(out) < 4:
        # Repeat the last url so we still have 4 recordable beats.
        out.append(out[-1] if out else TRACE_VIEWER_URL)
    return out


def beat_labels_for_plan(plan: RunPlan) -> List[str]:
    labels: List[str] = []
    for i, b in enumerate(plan.beats[:4]):
        label = (b.label or "").strip() or DEFAULT_BEAT_LABELS[i % 4]
        labels.append(label)
    while len(labels) < 4:
        labels.append(DEFAULT_BEAT_LABELS[len(labels) % 4])
    return labels


# ===========================================================================
# Local http server
# ===========================================================================
_HTTP_PROC: Optional[subprocess.Popen] = None


def _port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            return s.connect_ex((host, port)) == 0
        except OSError:
            return False


def start_trace_server(port: int = 8000) -> None:
    global _HTTP_PROC
    if _port_open("127.0.0.1", port):
        print(f"[final] :{port} already in use — assuming trace server is up")
        return
    voiceover_dir = _HERE / "voiceover"
    try:
        write_trace_viewer(voiceover_dir)
    except Exception as e:
        print(f"[final] write_trace_viewer failed ({e}); continuing")
    print(f"[final] starting http.server on :{port} for voiceover/")
    _HTTP_PROC = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port),
         "--directory", str(voiceover_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 4.0
    while time.time() < deadline:
        if _port_open("127.0.0.1", port):
            return
        time.sleep(0.15)
    print("[final] warning: http.server did not respond in time")


def _stop_trace_server() -> None:
    global _HTTP_PROC
    if _HTTP_PROC is None:
        return
    try:
        _HTTP_PROC.terminate()
        _HTTP_PROC.wait(timeout=2)
    except Exception:
        try:
            _HTTP_PROC.kill()
        except Exception:
            pass
    _HTTP_PROC = None


atexit.register(_stop_trace_server)


# ===========================================================================
# Record beats
# ===========================================================================
def _record_one_beat(url: str, out_dir: Path, duration: float) -> Path:
    from url_agent import browser
    from screen_tutor import recorder

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[final] opening {url}")
    browser.open_url(url)
    time.sleep(PAGE_LOAD_WAIT)
    try:
        browser.activate_browser_window()
    except Exception:
        pass
    time.sleep(0.4)
    try:
        browser.click_page_body()
    except Exception:
        pass
    time.sleep(0.15)
    try:
        browser.press_home()
    except Exception:
        pass
    time.sleep(0.3)

    if duration < 4.0:
        presses = 1
    elif duration < 6.0:
        presses = 2
    else:
        presses = max(3, int(duration // 2))
    interval = max(1.0, (duration - 1.2) / max(1, presses))
    walker = browser.ViewportWalker(
        interval_s=interval, max_presses=presses, initial_delay_s=1.0
    )
    print(f"[final] recording {duration:.1f}s ...")
    try:
        browser.activate_browser_window()
    except Exception:
        pass

    rec = recorder.Recorder(out_dir, duration=duration, tooltip_script=[])
    t0 = time.perf_counter()
    walker.start(t0=t0)
    try:
        rec.run()
    finally:
        walker.stop()

    return out_dir / "raw.mp4"


def record_all_beats(session_dir: Path, urls: List[str],
                     beat_durations: List[float]) -> List[Path]:
    from url_agent import browser

    try:
        browser.check_accessibility()
    except browser.AccessibilityPermissionError as e:
        print("\n[final] macOS Accessibility permission required.")
        print(str(e))
        raise

    beat_paths: List[Path] = []
    for i, url in enumerate(urls):
        beat_dir = session_dir / f"beat_{i}"
        dur = beat_durations[i] if i < len(beat_durations) else beat_durations[-1]
        beat_paths.append(_record_one_beat(url, beat_dir, dur))
    return beat_paths


# ===========================================================================
# Concat + author + compose + mux
# ===========================================================================
def _ffprobe_wh_fps(path: Path) -> Tuple[int, int, float]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip().splitlines()
    w = int(out[0])
    h = int(out[1])
    num, _, den = out[2].partition("/")
    fps = float(num) / (float(den) if den else 1.0)
    return w, h, fps


def concat_raws(beat_paths: List[Path], session_dir: Path) -> Path:
    concat_list = session_dir / "concat.txt"
    lines = [f"file '{p.resolve()}'" for p in beat_paths]
    concat_list.write_text("\n".join(lines) + "\n")
    out = session_dir / "raw.mp4"
    cmd_copy = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list), "-c", "copy", str(out),
    ]
    print(f"[final] concat → {out}")
    r = subprocess.run(cmd_copy, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        print("[final] stream-copy concat failed; re-encoding")
        cmd_enc = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p",
            str(out),
        ]
        subprocess.run(cmd_enc, check=True)
    return out


def author_events(session_dir: Path, captions: List[str],
                  beat_durations: List[float]) -> Path:
    w, h, _fps = _ffprobe_wh_fps(session_dir / "raw.mp4")
    events: List[dict] = [{
        "type": "meta", "t": 0.0,
        "width": int(w), "height": int(h), "fps": FPS_DEFAULT,
    }]

    beat_count = len(beat_durations)
    cursor = 0.0
    for i in range(beat_count):
        cap = captions[i] if i < len(captions) else f"Step {i+1}"
        fx, fy = BEAT_ANCHORS_FRAC[i]
        ax = int(w * fx)
        ay = int(h * fy)
        base_t = cursor
        beat_dur = beat_durations[i]
        cursor += beat_dur
        t_start = base_t + 0.30
        dur = max(1.2, beat_dur - 0.60)
        reveal_budget = max(0.6, dur - 0.4)
        cps = max(4.0, math.ceil(len(cap) / reveal_budget))

        events.append({
            "type": "tooltip",
            "t": round(t_start, 3),
            "x": ax, "y": ay,
            "text": cap,
            "duration": round(dur, 3),
            "chars_per_sec": cps,
            "expression": "talking",
        })

    events_path = session_dir / "events.json"
    events_path.write_text(json.dumps(events, indent=2))
    print(f"[final] wrote {events_path} ({len(events)} events)")
    return events_path


def compose_video(session_dir: Path) -> Path:
    from screen_tutor import compose, make_mascot
    from screen_tutor import __file__ as st_init
    default_mascot = Path(st_init).parent / "assets" / "mascot.png"
    if not default_mascot.exists():
        make_mascot.make_default_mascot(default_mascot)
    out = session_dir / "composed.mp4"
    print(f"[final] composing → {out}")
    compose.compose(session_dir, default_mascot, out)
    return out


def mux_final(composed: Path, mp3: Path, out_path: Path,
              total_dur: float) -> Path:
    cmd = [
        "ffmpeg", "-y",
        "-i", str(composed),
        "-i", str(mp3),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{total_dur:.3f}",
        "-shortest",
        "-movflags", "+faststart",
        str(out_path),
    ]
    print(f"[final] muxing audio → {out_path}")
    subprocess.run(cmd, check=True)
    return out_path


def _ffprobe_duration(path: Path) -> float:
    return _probe_mp3_duration(path)


# ===========================================================================
# CLI
# ===========================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--fresh", action="store_true",
                   help="Force a new pipeline run even if traces exist")
    p.add_argument("--last-run", action="store_true",
                   help="Reuse the last pipeline trace + MP3 without prompting "
                        "or re-running the agents (only re-records the video).")
    p.add_argument("--out", default="final.mp4",
                   help="Final MP4 path (default: final.mp4)")
    p.add_argument("--github-user", default=DEFAULT_GITHUB_USER,
                   help="GitHub user analyzed by stage 1")
    p.add_argument("--max-books", type=int, default=DEFAULT_MAX_BOOKS,
                   help="Max number of books stage 2 may recommend")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help="TrueForge server base URL")
    p.add_argument("--token", default=DEFAULT_TOKEN,
                   help="Bearer token if OIDC is enabled")
    p.add_argument("--tts-model", default=DEFAULT_TTS_MODEL,
                   help="OpenAI TTS model")
    p.add_argument("--tts-voice", default=DEFAULT_TTS_VOICE,
                   help="OpenAI TTS voice")
    p.add_argument("--narration-model", default=DEFAULT_NARRATION_MODEL,
                   help="OpenAI chat model used to write the narration")
    p.add_argument("--caption-model", default=CAPTION_MODEL_DEFAULT,
                   help="OpenAI model for caption splitting")
    p.add_argument("--url-model", default=URL_PICKER_MODEL_DEFAULT,
                   help="OpenAI model for URL picking (legacy; kept for CLI compat)")
    p.add_argument("--planner-model", default=PLANNER_MODEL_DEFAULT,
                   help="OpenAI model for the run planner")
    p.add_argument("--session-dir", default=None,
                   help="Override session dir (default: sessions/final_<ts>)")
    p.add_argument("--no-prompt", action="store_true",
                   help="Skip the interactive master-prompt input; use the default")
    p.add_argument("--master-prompt", default=None,
                   help="Master prompt string. If set, skips the interactive prompt.")
    return p.parse_args()


def _friendly_report(*, out_path: Path, video_dur: float,
                     narration: str, captions: List[str],
                     urls: List[str], fresh: bool,
                     plan: RunPlan, beat_labels: List[str]) -> str:
    size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0
    beat_summary = " → ".join(
        f"{beat_labels[i]} ({urls[i]})" for i in range(min(4, len(urls)))
    )
    rerun_hint = (
        "just run it again as-is"
        if not fresh
        else "rerun with --fresh whenever you want a new agent trace and narration"
    )
    caps_line = " — ".join(f'"{c}"' for c in captions)

    return (
        f"\nAll set! I stitched together your {video_dur:.1f}-second demo at "
        f"{out_path} ({size_mb:.1f} MB). The plan for this run was "
        f"'{plan.intent}': {plan.narration_topic} "
        f"You'll hear the agent narrate — \"{narration}\" — while the video "
        f"walks through {beat_summary}. Along the way our little green "
        f"mascot chatters continuously, with the captions {caps_line} typing "
        f"out in its speech bubble. If you'd like a different take, "
        f"{rerun_hint}. Enjoy!\n"
    )


def main() -> int:
    args = parse_args()

    if args.last_run and args.fresh:
        print("[fatal] --last-run and --fresh are mutually exclusive.", file=sys.stderr)
        return 1

    # --- 0. Master prompt (ALWAYS ask, unless overridden by flags) ---
    if args.last_run:
        latest = _find_latest_pipeline_trace()
        if latest is None:
            print(
                "[fatal] --last-run passed but no previous pipeline trace was "
                "found under voiceover/traces/. Run without --last-run first.",
                file=sys.stderr,
            )
            return 1
        master_task = DEFAULT_MASTER_TASK
        print(f"[final] --last-run: reusing {latest[0].name} (no prompt, no agent run)")
    elif args.master_prompt is not None:
        master_task = args.master_prompt.strip() or DEFAULT_MASTER_TASK
        print(f"[final] using --master-prompt: {master_task}")
    elif args.no_prompt:
        master_task = DEFAULT_MASTER_TASK
        print("[final] --no-prompt; using default master task")
    else:
        master_task = prompt_master_task(DEFAULT_MASTER_TASK)
        print(f"\n[final] master task:\n  {master_task}\n")

    # If the user typed a NEW master prompt (different from the default) but
    # we'd otherwise reuse an old trace, force a fresh run so the new prompt
    # actually takes effect. Reusing an old trace with a new prompt would be
    # a lie — the audio you'd hear was generated for the old prompt.
    # --last-run explicitly opts out of this: user asked for reuse, honor it.
    if (
        not args.last_run
        and not args.fresh
        and master_task.strip() != DEFAULT_MASTER_TASK.strip()
        and _find_latest_pipeline_trace() is not None
    ):
        print(
            "[final] master prompt changed from default → forcing --fresh so "
            "the pipeline runs against your new prompt."
        )
        args.fresh = True

    if not os.environ.get("OPENAI_API_KEY"):
        print("[fatal] OPENAI_API_KEY is not set.", file=sys.stderr)
        return 1

    # --- 1. Narration (run pipeline or reuse) ---
    trace, mp3_path, stage_data, plan = acquire_narration(args, master_task)
    narration = (trace.get("narration") or "").strip()
    if not narration:
        print("[final] narration missing from pipeline trace")
        return 2
    print(f"[final] narration ({len(narration.split())} words): {narration}")

    # Beat labels come from the plan; fall back to defaults if blank.
    beat_labels = beat_labels_for_plan(plan)

    # --- 2. Audio-first duration (bounded by planner target + hard ceiling) ---
    audio_dur = _probe_mp3_duration(mp3_path)
    if audio_dur <= 0:
        print("[final] could not probe MP3 duration; assuming 20s")
        audio_dur = 20.0
    planner_target = float(plan.target_duration_s or 25.0)
    if audio_dur > MAX_DURATION_ABS:
        print(f"[final] warning: audio is {audio_dur:.1f}s > "
              f"absolute cap {MAX_DURATION_ABS}s; clipping.")
    if audio_dur > planner_target + 3.0:
        print(f"[final] note: audio is {audio_dur:.1f}s but planner asked "
              f"for ~{planner_target:.1f}s; using audio length as authoritative.")
    total_dur = min(audio_dur, MAX_DURATION_ABS)
    beat0_share = _beat0_share_for(plan)
    beat_durations = _compute_beat_durations(total_dur, N_BEATS, beat0_share)
    print(f"[final] complexity: {plan.complexity}  |  "
          f"planner target: {planner_target:.1f}s  |  "
          f"audio: {audio_dur:.2f}s  |  total: {total_dur:.2f}s  |  "
          f"beat0 share: {beat0_share:.2f}")
    print("[final] per-beat durations:")
    for i, d in enumerate(beat_durations):
        print(f"    beat {i}: {d:.2f}s  ({beat_labels[i]})")

    # --- 3. Captions (plan-aware) ---
    print(f"[final] generating captions via {args.caption_model} ...")
    captions = generate_captions(narration, args.caption_model, plan)
    print("[final] captions:")
    for i, c in enumerate(captions):
        print(f"    beat {i}: {c}")

    # --- 4. Beat URLs (plan-driven; no hard-coded book/localhost pattern) ---
    print("[final] resolving beat URLs from plan + traces ...")
    urls = resolve_beat_urls(plan, stage_data, args.github_user)
    print("[final] beat URLs:")
    for i, u in enumerate(urls):
        print(f"    beat {i}: {u}  ({beat_labels[i]})")

    # --- 5. Trace server ---
    start_trace_server(8000)

    # --- 6. Session dir ---
    ts = int(time.time())
    session_dir = Path(args.session_dir) if args.session_dir \
        else _HERE / "sessions" / f"final_{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)
    print(f"[final] session dir: {session_dir}")

    # --- 7. Record ---
    beat_paths = record_all_beats(session_dir, urls, beat_durations)

    # --- 8. Concat ---
    concat_raws(beat_paths, session_dir)

    # --- 9. Author events ---
    author_events(session_dir, captions, beat_durations)

    # --- 10. Compose ---
    composed = compose_video(session_dir)

    # --- 11. Mux ---
    out_path = Path(args.out).resolve()
    mux_final(composed, mp3_path, out_path, total_dur)

    video_dur = _ffprobe_duration(out_path)
    print(_friendly_report(
        out_path=out_path,
        video_dur=video_dur if video_dur > 0 else total_dur,
        narration=narration,
        captions=captions,
        urls=urls,
        fresh=args.fresh,
        plan=plan,
        beat_labels=beat_labels,
    ))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n[fatal] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
