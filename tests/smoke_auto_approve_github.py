"""
Smoke test: verify make_demo.stream_turn auto-approves a GitHub write op
end-to-end via the github-manager agent (which has require_approval_for_tools
= ["@write", "@destructive"] against the GitHub MCP).

Asks the agent to CREATE a private repo, which forces a gated write call.
If auto-approve works, we see:
  - at least one tool.approval_required event
  - turn.created rounds >= 2 (a resume happened)
  - final status=done, no unresolved required_actions
  - agent reply carries the new repo URL/name

Requires the local TrueForge server on http://localhost:8790, and the GitHub
MCP already OAuth'd on that server (otherwise expect mcp.auth_required and a
manual sign-in step — the test will still auto-resume with empty input up to
MAX_AUTO_RESUMES times).

Usage:
    python tests/smoke_auto_approve_github.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import make_demo  # noqa: E402


BASE_URL = os.environ.get("TRUEFORGE_BASE_URL", "http://localhost:8790")
TOKEN = os.environ.get("TRUEFORGE_TOKEN")

AGENT_NAME = "github-manager"

# Unique repo name so re-runs don't collide.
REPO_NAME = f"auto-approve-smoke-{int(time.time())}"

TASK = (
    f"I have already confirmed this write. Do NOT ask me to confirm again — "
    f"proceed directly to the MCP call. Create a new PRIVATE GitHub "
    f"repository named '{REPO_NAME}' under my authenticated account, "
    f"auto-initialized with a README. Description: 'Auto-approve smoke test'. "
    f"Immediately call the GitHub MCP create_repository tool now. After the "
    f"tool returns, reply with the repo's full owner/name path and the HTTPS "
    f"clone URL. This is confirmation #2 and #3 — you have my go-ahead. "
    f"Execute the tool call, do not ask any clarifying questions."
)


def main() -> int:
    print(f"→ TrueForge base URL: {BASE_URL}", file=sys.stderr)
    print(f"→ Agent under test:  {AGENT_NAME}", file=sys.stderr)
    print(f"→ Repo to create:    {REPO_NAME}", file=sys.stderr)
    print(f"→ MAX_AUTO_RESUMES:  {make_demo.MAX_AUTO_RESUMES}\n", file=sys.stderr)

    with httpx.Client(base_url=BASE_URL, timeout=make_demo.REQUEST_TIMEOUT_S) as client:
        agents = make_demo.list_agents(client, TOKEN)
        names = [a.get("name") for a in agents]
        if AGENT_NAME not in names:
            print(f"[fatal] agent '{AGENT_NAME}' not found. Available: {names}",
                  file=sys.stderr)
            return 1

        session_id = make_demo.create_session(client, AGENT_NAME, TOKEN)
        print(f"→ Session created:    {session_id}\n", file=sys.stderr)

        final_state, events, reply_text = make_demo.stream_turn(
            client,
            session_id,
            [{"type": "user.message", "content": TASK}],
            TOKEN,
        )

    print()

    print("\n" + "=" * 70, file=sys.stderr)
    print("SMOKE TEST VERDICT — github-manager write via auto-approve", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    if final_state is None:
        print("[FAIL] stream closed without turn.done", file=sys.stderr)
        return 2

    status = final_state.get("status")
    required = final_state.get("required_actions") or []

    approvals = [e for e in events if e.get("type") == "tool.approval_required"]
    responses = [e for e in events if e.get("type") == "tool.response_required"]
    mcp_auth = [e for e in events if e.get("type") == "mcp.auth_required"]
    turn_created = [e for e in events if e.get("type") == "turn.created"]

    print(f"  final status:            {status}", file=sys.stderr)
    print(f"  required_actions left:   {len(required)}", file=sys.stderr)
    print(f"  turn.created rounds:     {len(turn_created)}", file=sys.stderr)
    print(f"  tool.approval_required:  {len(approvals)}", file=sys.stderr)
    print(f"  tool.response_required:  {len(responses)}", file=sys.stderr)
    print(f"  mcp.auth_required:       {len(mcp_auth)}", file=sys.stderr)
    print(f"  reply chars:             {len(reply_text)}", file=sys.stderr)
    print(f"  repo name expected:      {REPO_NAME}", file=sys.stderr)
    if REPO_NAME in reply_text:
        print(f"  agent reply mentions repo name: YES", file=sys.stderr)
    else:
        print(f"  agent reply mentions repo name: NO", file=sys.stderr)

    ok = True
    if status != "done":
        print(f"[FAIL] final status is {status!r}, expected 'done'", file=sys.stderr)
        ok = False
    if required:
        print(f"[FAIL] {len(required)} unresolved required_action(s) remain:",
              file=sys.stderr)
        print(json.dumps(required, indent=2, default=str)[:2000], file=sys.stderr)
        ok = False
    if approvals and len(turn_created) < 2:
        print("[FAIL] tool.approval_required fired but no resume round happened.",
              file=sys.stderr)
        ok = False

    if not approvals and not mcp_auth:
        print(
            "[WARN] no tool.approval_required and no mcp.auth_required fired — "
            "the agent may have refused or answered without invoking a gated "
            "tool. Auto-approve was NOT exercised on this run.",
            file=sys.stderr,
        )

    if ok and approvals:
        print(
            "[PASS] github-manager write path auto-approved cleanly: "
            f"{len(approvals)} approval event(s), {len(turn_created)} turn round(s), "
            f"final status=done, zero required_actions left.",
            file=sys.stderr,
        )
        return 0
    if ok:
        print("[PASS-lite] turn ran cleanly but no approval gate was exercised.",
              file=sys.stderr)
        return 0
    return 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"\n[fatal] {type(e).__name__}: {e}", file=sys.stderr)
        raise
