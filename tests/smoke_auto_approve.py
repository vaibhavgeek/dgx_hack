"""
Smoke test: verify make_demo.stream_turn auto-approves tool calls end-to-end.

Runs the `notion-creator` agent (which has require_approval_for_tools=["@write",
"@destructive"] configured against the Notion MCP) with a task that FORCES a
write call. If auto-approval is broken, the turn ends paused with
required_actions set and the final Notion page is never created. If it works,
we see [auto-approve] lines, no unresolved required_actions, and the agent
confirms the page was created.

Requires the local TrueForge server on http://localhost:8790.

Usage:
    python tests/smoke_auto_approve.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx

# Import the hardened stream_turn from make_demo.py at the repo root.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import make_demo  # noqa: E402


BASE_URL = os.environ.get("TRUEFORGE_BASE_URL", "http://localhost:8790")
TOKEN = os.environ.get("TRUEFORGE_TOKEN")

AGENT_NAME = "notion-creator"
TASK = (
    "Create a new Notion page titled 'Auto-Approve Smoke Test' with a short "
    "body that says 'This page was created by an automated smoke test to "
    "verify tool.approval_required auto-approval.' Use whatever default "
    "parent page or database you have access to. After creating it, tell me "
    "the URL or ID of the page you created."
)


def main() -> int:
    print(f"→ TrueForge base URL: {BASE_URL}", file=sys.stderr)
    print(f"→ Agent under test:  {AGENT_NAME}", file=sys.stderr)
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

    print()  # newline after streamed reply

    # ─── Assertions ─────────────────────────────────────────────────────
    print("\n" + "=" * 70, file=sys.stderr)
    print("SMOKE TEST VERDICT", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    if final_state is None:
        print("[FAIL] stream closed without turn.done", file=sys.stderr)
        return 2

    status = final_state.get("status")
    required = final_state.get("required_actions") or []

    # Count what happened during the run.
    approvals = [e for e in events if e.get("type") == "tool.approval_required"]
    responses = [e for e in events if e.get("type") == "tool.response_required"]
    mcp_auth = [e for e in events if e.get("type") == "mcp.auth_required"]
    turn_created = [e for e in events if e.get("type") == "turn.created"]

    print(f"  final status:            {status}", file=sys.stderr)
    print(f"  required_actions left:   {len(required)}", file=sys.stderr)
    print(f"  turn.created rounds:     {len(turn_created)} "
          f"(1 = no resumes; >1 = auto-resumed)", file=sys.stderr)
    print(f"  tool.approval_required:  {len(approvals)}", file=sys.stderr)
    print(f"  tool.response_required:  {len(responses)}", file=sys.stderr)
    print(f"  mcp.auth_required:       {len(mcp_auth)}", file=sys.stderr)
    print(f"  reply chars:             {len(reply_text)}", file=sys.stderr)

    # Verdict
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
        print(
            "[WARN] tool.approval_required fired but no resume round happened "
            "(turn.created count == 1). Auto-approve may not have engaged.",
            file=sys.stderr,
        )
        ok = False

    if not approvals:
        print(
            "[WARN] no tool.approval_required fired — the agent didn't actually "
            "trigger a gated tool. The test can't verify auto-approve on this "
            "run, but at least the turn completed cleanly.",
            file=sys.stderr,
        )

    if ok and approvals:
        print("[PASS] auto-approve worked: at least one gated tool call was "
              "auto-allowed and the turn ran to completion with zero unresolved "
              "required_actions.", file=sys.stderr)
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
