"""url_agent CLI.

    python3 -m url_agent.main open \\
        --url https://example.com \\
        --duration 12 \\
        --final out.mp4 \\
        --out sessions/example \\
        --tooltips my_tooltips.json    # optional; see below

Phases:
    1. Preflight macOS Accessibility permission (fail fast if missing).
    2. Open URL in default browser, activate its window.
    3. Record the full page: start at top, then walk viewport-by-viewport
       via scheduled PageDowns while recording. Total time = --duration.
    4. Compose final MP4 with zoom + tooltip overlays.

## Tooltip text seam

`url_agent` no longer generates tooltip text. You supply it. Two ways:

  A. --tooltips path/to/tooltips.json
     Contents must be a JSON list of strings, one per viewport:
         ["welcome to the site", "here's the pricing table", ""]
     Index 0 = top of page (before any PageDown).
     Index N = after the Nth PageDown.
     Empty string / null = no tooltip for that viewport (frame just holds).
     Extra entries beyond viewports actually walked are ignored.
     Missing entries default to no tooltip.

  B. Post-hoc: `url_agent` writes `<out>/script.json` with the full
     event list. You can edit `text` fields on any `tooltip` event, then
     re-render with `screen_tutor render --session <out> --final ...`.

The event schema written to `script.json` is the seam:

    {"type": "tooltip", "t": 3.05, "x": 640, "y": 400,
     "text": "your text here", "duration": 2.4}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

# Make sibling package importable when run as `python -m url_agent.main`.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from url_agent import browser, planner  # noqa: E402
from screen_tutor import compose, config, make_mascot, recorder  # noqa: E402


MIN_DURATION = 5.0


def _ensure_mascot(path: Optional[Path]) -> Path:
    from screen_tutor import __file__ as st_init
    if path is not None and Path(path).exists():
        return Path(path)
    default = Path(st_init).parent / "assets" / "mascot.png"
    if not default.exists():
        print(f"[url_agent] generating default mascot -> {default}")
        make_mascot.make_default_mascot(default)
    return default


def _countdown(seconds: int, msg: str) -> None:
    for i in range(seconds, 0, -1):
        print(f"  {msg} in {i}...", end="\r", flush=True)
        time.sleep(1)
    print(" " * 60, end="\r")


def _load_tooltips(path: Optional[str]) -> List[str]:
    """Load a JSON list of tooltip strings from `path` (or return [])."""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        print(f"[url_agent] warning: --tooltips file not found: {p}")
        return []
    try:
        data = json.loads(p.read_text())
    except Exception as e:
        print(f"[url_agent] warning: --tooltips is not valid JSON: {e}")
        return []
    if not isinstance(data, list):
        print("[url_agent] warning: --tooltips JSON must be a list of strings")
        return []
    out: List[str] = []
    for item in data:
        if item is None:
            out.append("")
        elif isinstance(item, str):
            out.append(item)
        else:
            out.append(str(item))
    return out


def _plan_walk(duration: float, n_viewports: int,
               initial_delay_s: float) -> tuple[float, int]:
    """Return (interval_s, max_presses) for the ViewportWalker so that
    `n_viewports - 1` PageDowns fit inside `duration` with a comfortable
    hold at the end.

    We reserve `tail_hold` seconds after the last PageDown so the last
    viewport is on screen for a beat before recording stops.
    """
    tail_hold = 1.6
    max_presses = max(0, int(n_viewports) - 1)
    usable = max(0.5, duration - initial_delay_s - tail_hold)
    if max_presses == 0:
        return (usable, 0)
    interval = usable / max_presses
    interval = max(0.9, min(3.5, interval))
    return (interval, max_presses)


def cmd_open(args) -> int:
    duration = max(MIN_DURATION, float(args.duration))
    if duration != float(args.duration):
        print(f"[url_agent] duration clamped to {duration:.1f}s "
              f"(minimum {MIN_DURATION}s)")

    # -------- Phase 0: Accessibility preflight (macOS) --------
    try:
        browser.check_accessibility()
    except browser.AccessibilityPermissionError as e:
        parent = browser._which_parent_binary()
        print("\n" + "=" * 72)
        print("[url_agent] ACCESSIBILITY PERMISSION MISSING")
        print("=" * 72)
        print(str(e))
        print("=" * 72)
        print("\n[url_agent] opening System Settings > Accessibility ...")
        browser.open_accessibility_settings()
        if parent and parent.startswith("/"):
            print(f"[url_agent] revealing {parent} in Finder "
                  "(drag it into the Accessibility list) ...")
            browser.reveal_in_finder(parent)
            browser.copy_to_clipboard(parent)
            print(f"[url_agent] path also copied to clipboard: {parent}")
        print("\n[url_agent] After enabling the toggle: fully quit the parent "
              "app (Cmd+Q) and relaunch it, then re-run this command.\n")
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -------- Phase 1: open URL + focus browser + jump to top --------
    print(f"[url_agent] opening {args.url} in the default browser...")
    browser.open_url(args.url)
    time.sleep(max(1.5, args.page_load_wait))
    browser.activate_browser_window()
    time.sleep(0.4)
    # Give the page body keyboard focus so PageDown targets the page,
    # not the URL bar.
    browser.click_page_body()
    time.sleep(0.2)
    browser.press_home()
    time.sleep(0.4)

    _countdown(3, "recording begins")

    # -------- Phase 2: plan the walk + start recording --------
    tooltips = _load_tooltips(args.tooltips)
    if tooltips:
        print(f"[url_agent] loaded {len(tooltips)} tooltip strings "
              f"from {args.tooltips}")

    initial_delay = 1.0
    interval_s, max_presses = _plan_walk(
        duration, args.n_viewports, initial_delay_s=initial_delay,
    )
    print(f"[url_agent] walk plan: {max_presses} PageDowns, "
          f"one every {interval_s:.2f}s (start delay {initial_delay:.1f}s)")

    walker = browser.ViewportWalker(
        interval_s=interval_s,
        max_presses=max_presses,
        initial_delay_s=initial_delay,
    )

    # We build a placeholder event script now so the recorder has one
    # to attach; the real one (with correct beats) is written after
    # the walker finishes. Compositor reads events.json which the
    # recorder writes at end anyway, so this is just documentation.
    placeholder_events = planner.build_events(
        width=1920, height=1080, fps=config.FPS,
        duration=duration,
        beats=[initial_delay + interval_s * (i + 1)
               for i in range(max_presses)],
        tooltips_by_index=tooltips,
    )

    print(f"[url_agent] recording for {duration:.1f}s...")
    browser.activate_browser_window()
    rec = recorder.Recorder(out_dir, duration=duration,
                            tooltip_script=placeholder_events)

    # Start the walker referenced to the same t0 the recorder uses.
    t0 = time.perf_counter()
    walker.start(t0=t0)
    try:
        session = rec.run()
    finally:
        walker.stop()

    beats = list(walker.beats)
    print(f"[url_agent] walker fired {len(beats)} PageDowns "
          f"at t={[round(b, 2) for b in beats]}")

    # -------- Phase 3: finalize events with real beats + tooltips --------
    # Read back the recorder's meta event for real width/height.
    events_path = out_dir / "events.json"
    W, H = 1920, 1080
    if events_path.exists():
        try:
            recorded = json.loads(events_path.read_text())
            for e in recorded:
                if e.get("type") == "meta":
                    W = int(e.get("width", W))
                    H = int(e.get("height", H))
                    break
        except Exception:
            pass

    final_events = planner.build_events(
        width=W, height=H, fps=config.FPS,
        duration=duration,
        beats=beats,
        tooltips_by_index=tooltips,
    )
    # Merge: keep the recorder's mouse/click history, but replace
    # its tooltip/focus/meta with our planned ones.
    merged: List[dict] = list(final_events)
    if events_path.exists():
        try:
            recorded = json.loads(events_path.read_text())
            for e in recorded:
                if e.get("type") in ("mouse", "click"):
                    merged.append(e)
        except Exception:
            pass
    events_path.write_text(json.dumps(merged, indent=2))
    (out_dir / "script.json").write_text(json.dumps(final_events, indent=2))
    print(f"[url_agent] wrote event script -> {out_dir / 'script.json'}")
    print(f"[url_agent] merged events -> {events_path}")

    # -------- Phase 4: render --------
    print("[url_agent] rendering final video...")
    character = _ensure_mascot(
        Path(args.character) if args.character else None
    )
    final_path = Path(args.final)
    compose.compose(session, character, final_path)
    print(f"[url_agent] done -> {final_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("url_agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    po = sub.add_parser("open", help="open URL, record full page, render")
    po.add_argument("--url", required=True, help="URL to open")
    po.add_argument("--duration", type=float, default=10.0,
                    help="target video duration (seconds; min 5.0)")
    po.add_argument("--out", default="sessions/url_agent",
                    help="session directory")
    po.add_argument("--final", default="url_agent.mp4",
                    help="final MP4 path")
    po.add_argument("--character", default=None,
                    help="PNG mascot (default: auto-generated)")

    po.add_argument("--n-viewports", type=int, default=6,
                    help="how many viewports to walk through during "
                         "recording (viewport 0 = top; N-1 PageDowns fired)")
    po.add_argument("--tooltips", default=None,
                    help="JSON list of tooltip strings (one per viewport, "
                         "index 0 = top). Empty/null = no tooltip.")
    po.add_argument("--page-load-wait", type=float, default=2.5,
                    help="seconds to wait after opening URL before recording")

    po.set_defaults(func=cmd_open)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[url_agent] interrupted.", file=sys.stderr)
        sys.exit(130)
