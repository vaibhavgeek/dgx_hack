"""
call_agents.py — Trigger a TrueForge agent via HTTP + SSE.

Talks directly to a locally-running TrueForge server (default: http://localhost:8790).
Opens a session against a named agent, streams one turn, prints the reply as it
arrives, and handles pauses (approvals, ask_user_question, MCP OAuth) minimally.

Requires: httpx  (pip install httpx)

Docs: https://trueforge.dev/api/use-agent
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Iterator

import httpx


# ---------------------------------------------------------------------------
# Config — edit these to run a different agent / task.
# ---------------------------------------------------------------------------
TRUEFORGE_BASE_URL = os.environ.get("TRUEFORGE_BASE_URL", "http://localhost:8790")
TRUEFORGE_TOKEN = os.environ.get("TRUEFORGE_TOKEN")  # set only if OIDC is enabled

# Set AGENT_NAME to None to auto-pick the first agent from the registry, or
# name one explicitly. The script lists all available agents at startup and
# falls back to the first one if the named agent doesn't exist.
AGENT_NAME: str | None = "github-manager"
TASK = (
    "Find the top 3 most-starred Python repositories updated in the last month. "
    "For each, give owner/repo, stars, primary language, and a one-sentence summary."
)

# SSE turns can run for many minutes; TrueForge's own SDK default is 600s.
REQUEST_TIMEOUT_S = 600.0


# ---------------------------------------------------------------------------
# HTTP client
# ---------------------------------------------------------------------------
def _headers() -> dict[str, str]:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    if TRUEFORGE_TOKEN:
        h["Authorization"] = f"Bearer {TRUEFORGE_TOKEN}"
    return h


def list_agents(client: httpx.Client) -> list[dict[str, Any]]:
    """GET /api/v1/agents — return all configured agents for this tenant."""
    r = client.get("/api/v1/agents", headers=_headers())
    if r.status_code >= 400:
        raise RuntimeError(f"list_agents {r.status_code}: {r.text}")
    return r.json().get("data", []) or []


def pick_agent(agents: list[dict[str, Any]], preferred: str | None) -> str:
    """Return `preferred` if it exists in the registry, else the first agent's name."""
    names = [a.get("name") for a in agents if a.get("name")]
    if not names:
        raise RuntimeError(
            "No agents configured on this TrueForge server. "
            "Create one in the UI (or POST /api/v1/agents) first."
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


def create_session(client: httpx.Client, agent_name: str) -> str:
    """POST /api/v1/sessions — bind to a saved (named) agent."""
    r = client.post(
        "/api/v1/sessions",
        json={"agent": {"name": agent_name}},
        headers=_headers(),
    )
    if r.status_code >= 400:
        raise RuntimeError(f"create_session {r.status_code}: {r.text}")
    return r.json()["data"]["id"]


def iter_sse(response: httpx.Response) -> Iterator[dict[str, Any]]:
    """Yield decoded JSON payloads from a Server-Sent Events response.

    TrueForge streams turn events as SSE frames of the form:
        event: <type>          (optional; the payload already carries `type`)
        data: <json>
        id:   <sequence-num>   (optional)
        <blank line>
    """
    data_buf: list[str] = []
    for raw in response.iter_lines():
        # httpx yields strings already decoded from the response encoding.
        line = raw if isinstance(raw, str) else raw.decode("utf-8", "replace")
        if line == "":
            # End of a frame — flush.
            if data_buf:
                payload = "\n".join(data_buf)
                data_buf.clear()
                if payload == "[DONE]":
                    return
                try:
                    yield json.loads(payload)
                except json.JSONDecodeError:
                    # Keep-alive comments or malformed frames — skip.
                    pass
            continue
        if line.startswith(":"):
            # SSE comment / keep-alive.
            continue
        if line.startswith("data:"):
            data_buf.append(line[5:].lstrip())
        # `event:` and `id:` lines are advisory; the JSON body carries type + id.

    # Trailing frame without a blank line.
    if data_buf:
        payload = "\n".join(data_buf)
        if payload and payload != "[DONE]":
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                pass


def stream_turn(
    client: httpx.Client, session_id: str, user_input: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """POST /api/v1/sessions/{id}/turns with stream=true; return final turn.done state."""
    body = {"input": user_input, "stream": True}

    # SSE needs a streaming response and an explicit Accept header.
    sse_headers = _headers()
    sse_headers["Accept"] = "text/event-stream"

    final_state: dict[str, Any] | None = None
    active_thread_titles: dict[str, str] = {}

    with client.stream(
        "POST",
        f"/api/v1/sessions/{session_id}/turns",
        json=body,
        headers=sse_headers,
        timeout=REQUEST_TIMEOUT_S,
    ) as response:
        if response.status_code >= 400:
            # Drain the body so we can surface the error text.
            body_text = response.read().decode("utf-8", "replace")
            raise RuntimeError(f"stream_turn {response.status_code}: {body_text}")

        for event in iter_sse(response):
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
                # Root agent's streaming reply → stdout, live.
                if event.get("thread_id") == "main":
                    chunk = event.get("content") or ""
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()

            elif etype == "tool.approval_required":
                print(
                    f"\n[!] tool approval required (thread={event.get('thread_id')}); "
                    f"resume with user.tool_approval",
                    file=sys.stderr,
                )

            elif etype == "tool.response_required":
                print(
                    f"\n[!] tool response required (thread={event.get('thread_id')}); "
                    f"resume with user.tool_response",
                    file=sys.stderr,
                )

            elif etype == "mcp.auth_required":
                servers = event.get("mcp_servers", [])
                print("\n[!] MCP OAuth needed:", file=sys.stderr)
                for s in servers:
                    print(
                        f"    - {s.get('name')}: {s.get('auth_url')}",
                        file=sys.stderr,
                    )

            elif etype == "turn.done":
                final_state = event.get("state") or {}
                # Fall through — stream ends after this event.

    return final_state


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    print(f"→ TrueForge base URL: {TRUEFORGE_BASE_URL}", file=sys.stderr)

    with httpx.Client(base_url=TRUEFORGE_BASE_URL, timeout=REQUEST_TIMEOUT_S) as client:
        agents = list_agents(client)
        print(
            f"→ Agents on server:   {', '.join(a['name'] for a in agents) or '(none)'}",
            file=sys.stderr,
        )
        agent_name = pick_agent(agents, AGENT_NAME)
        print(
            f"→ Using agent:        {agent_name}\n"
            f"→ Task:               {TASK}\n",
            file=sys.stderr,
        )

        session_id = create_session(client, agent_name)
        print(f"→ Session created:    {session_id}\n", file=sys.stderr)

        state = stream_turn(
            client,
            session_id,
            [{"type": "user.message", "content": TASK}],
        )

    print()  # newline after the streaming reply
    if state is None:
        print("\n[!] stream closed without turn.done", file=sys.stderr)
        return 1

    status = state.get("status")
    print(f"\n─── turn.done ─── status={status}", file=sys.stderr)

    if status == "done":
        required = state.get("required_actions") or []
        if required:
            print(
                f"[!] turn ended paused ({len(required)} required action(s)); "
                "resume with a new turn to complete.",
                file=sys.stderr,
            )
        else:
            output = state.get("output") or {}
            content = output.get("content")
            if content and content.strip():
                # Re-print the final content in case some deltas were missed
                # (e.g. root-agent content emitted only as a whole message).
                print("\n─── final output ───\n" + content)
        metrics = state.get("metrics")
        if metrics:
            print(f"[metrics] {metrics}", file=sys.stderr)
        return 0

    if status == "cancelled":
        print(f"[!] cancelled: {state.get('reason')}", file=sys.stderr)
        return 2

    if status == "error":
        print(f"[!] error: {state.get('message')}", file=sys.stderr)
        return 3

    return 4


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"\n[fatal] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
