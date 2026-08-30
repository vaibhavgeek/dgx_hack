"""screen_tutor CLI.

Subcommands:
    record   -- capture screen + log events
    render   -- composite raw capture + events -> final video
    all      -- record then render in one go
    demo     -- synthesize a fake raw video + events (no screen capture)
                to verify the compositor pipeline end-to-end. Useful when
                you don't want to grant screen-recording permissions yet.

Examples:
    python -m screen_tutor.main record --out sessions/s1 --duration 20 \\
        --script sessions/s1/tooltips.json
    python -m screen_tutor.main render --session sessions/s1 --out final.mp4
    python -m screen_tutor.main all --out sessions/s1 --duration 20 \\
        --script sessions/s1/tooltips.json --final final.mp4
    python -m screen_tutor.main demo --out sessions/demo --final demo.mp4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import compose, config, make_mascot, recorder


def _ensure_mascot(path: Path | None) -> Path:
    if path is not None and Path(path).exists():
        return Path(path)
    default = Path(__file__).parent / "assets" / "mascot.png"
    if not default.exists():
        print(f"[main] generating default mascot -> {default}")
        make_mascot.make_default_mascot(default)
    return default


def cmd_record(args) -> None:
    script = None
    if args.script and Path(args.script).exists():
        with open(args.script) as f:
            script = json.load(f)
        print(f"[main] loaded {len(script)} scripted tooltip events")
    r = recorder.Recorder(Path(args.out), duration=args.duration,
                          tooltip_script=script)
    r.run()


def cmd_render(args) -> None:
    character = _ensure_mascot(Path(args.character) if args.character else None)
    compose.compose(Path(args.session), character, Path(args.out))


def cmd_all(args) -> None:
    script = None
    if args.script and Path(args.script).exists():
        with open(args.script) as f:
            script = json.load(f)
    r = recorder.Recorder(Path(args.out), duration=args.duration,
                          tooltip_script=script)
    session = r.run()
    character = _ensure_mascot(Path(args.character) if args.character else None)
    compose.compose(session, character, Path(args.final))


def cmd_demo(args) -> None:
    """Synthesize a fake capture -- proves the compositor works without
    granting screen-recording permission."""
    import cv2
    import numpy as np

    session = Path(args.out)
    session.mkdir(parents=True, exist_ok=True)

    W, H, fps = 1280, 720, config.FPS
    duration = 12.0
    raw = session / "raw.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(raw), fourcc, fps, (W, H))
    total = int(duration * fps)

    # Build a fake "desktop": a gradient bg, a card, and a moving cursor.
    bg = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        bg[y] = (245 - y // 8, 240 - y // 10, 235 - y // 12)

    cv2.rectangle(bg, (120, 120), (720, 480), (255, 255, 255), -1)
    cv2.rectangle(bg, (120, 120), (720, 480), (200, 200, 210), 3)
    cv2.putText(bg, "Welcome to ScreenTutor!", (160, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (30, 30, 40), 2, cv2.LINE_AA)
    cv2.putText(bg, "Save", (200, 400),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(bg, (170, 360), (330, 430), (74, 124, 240), -1)
    cv2.putText(bg, "Save", (200, 405),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(bg, (900, 150), (1180, 450), (255, 255, 255), -1)
    cv2.rectangle(bg, (900, 150), (1180, 450), (200, 200, 210), 3)
    cv2.putText(bg, "Settings", (940, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (30, 30, 40), 2, cv2.LINE_AA)

    # Scripted cursor path:
    # 0-3s hover near Save (dwell)
    # 3s   click Save
    # 5-8s dwell near Settings
    # 9s   quick sweep
    def cursor_at(t):
        if t < 3.0:
            return int(240 + 5 * np.sin(t * 2)), int(395)
        if t < 4.0:
            return 240, 395
        if t < 5.0:
            # move toward settings
            p = (t - 4.0) / 1.0
            return int(240 + (1040 - 240) * p), int(395 + (300 - 395) * p)
        if t < 9.0:
            return int(1040 + 4 * np.cos(t)), int(300)
        # sweep across
        p = (t - 9.0) / 3.0
        return int(1040 + (200 - 1040) * p), int(300 + (600 - 300) * p)

    events: list[dict] = [
        {"type": "meta", "t": 0.0, "width": W, "height": H, "fps": fps},
        {"type": "tooltip", "t": 1.0, "x": 250, "y": 395,
         "text": "Click here to save your work. Everything is auto-backed up!",
         "duration": 3.0},
        {"type": "click", "t": 3.2, "x": 250, "y": 395},
        {"type": "tooltip", "t": 5.5, "x": 1040, "y": 300,
         "text": "Open Settings to customize your dashboard, theme, and shortcuts.",
         "duration": 3.0},
        {"type": "focus", "t": 5.5, "x": 1040, "y": 300, "duration": 3.0},
    ]

    # Log mouse positions each frame
    for i in range(total):
        t = i / fps
        cx, cy = cursor_at(t)
        frame = bg.copy()
        # Draw fake cursor
        cv2.circle(frame, (cx, cy), 10, (30, 30, 40), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 6, (255, 255, 255), -1, cv2.LINE_AA)
        vw.write(frame)
        events.append({"type": "mouse", "t": round(t, 4),
                       "x": int(cx), "y": int(cy)})
    vw.release()

    with open(session / "events.json", "w") as f:
        json.dump(events, f, indent=2)

    print(f"[demo] wrote {raw} + events.json  ({total} frames)")

    character = _ensure_mascot(Path(args.character) if args.character else None)
    compose.compose(session, character, Path(args.final))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("screen_tutor")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record", help="capture screen + log events")
    pr.add_argument("--out", required=True, help="session dir")
    pr.add_argument("--duration", type=float, default=None,
                    help="auto-stop after N seconds (else press ESC)")
    pr.add_argument("--script", default=None,
                    help="optional JSON list of scripted tooltip events")
    pr.set_defaults(func=cmd_record)

    pc = sub.add_parser("render", help="composite session -> final mp4")
    pc.add_argument("--session", required=True)
    pc.add_argument("--out", required=True)
    pc.add_argument("--character", default=None,
                    help="PNG mascot (default: auto-generated)")
    pc.set_defaults(func=cmd_render)

    pa = sub.add_parser("all", help="record + render in one shot")
    pa.add_argument("--out", required=True, help="session dir")
    pa.add_argument("--final", required=True, help="final mp4 path")
    pa.add_argument("--duration", type=float, default=None)
    pa.add_argument("--script", default=None)
    pa.add_argument("--character", default=None)
    pa.set_defaults(func=cmd_all)

    pd = sub.add_parser("demo",
                        help="synthesize a fake capture to test the pipeline")
    pd.add_argument("--out", required=True, help="session dir")
    pd.add_argument("--final", required=True, help="final mp4 path")
    pd.add_argument("--character", default=None)
    pd.set_defaults(func=cmd_demo)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
