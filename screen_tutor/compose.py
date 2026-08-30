"""Per-frame compositor: raw video + events -> final MP4.

The character is ALWAYS on-screen. It parks in a configured corner
between tooltips, then glides smoothly to each new anchor, changes its
expression based on event context (surprised on tooltip start ->
talking during reveal -> happy after tooltip ends), and animates its
mouth while text types out character-by-character.

Pipeline for each frame:
    1. Read frame from raw.mp4
    2. Compute zoom target at time t -> apply crop+resize
    3. Compute character state (position, expression, blink, mouth)
    4. If an active tooltip exists, render bubble with typewritered text
    5. Draw character on top
    6. Write to intermediate mp4, then re-encode via ffmpeg.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from . import character as char_mod
from . import config, overlay, zoom


def _find_ffmpeg() -> Optional[str]:
    return shutil.which("ffmpeg")


def _active_tooltip(events: list[dict], t: float) -> Optional[dict]:
    """Return the currently active tooltip (there is at most one at a
    time in practice)."""
    for e in events:
        if e.get("type") != "tooltip":
            continue
        start = e["t"]
        dur = e.get("duration", 3.0)
        if start <= t <= start + dur:
            return e
    return None


def _last_click_within(events: list[dict], t: float, window: float) -> bool:
    for e in events:
        if e.get("type") == "click" and 0 <= (t - e["t"]) <= window:
            return True
    return False


def _active_focus(events: list[dict], t: float) -> Optional[dict]:
    for e in events:
        if e.get("type") != "focus":
            continue
        start = e["t"]
        dur = e.get("duration", 2.0)
        if start <= t <= start + dur:
            return e
    return None


def _corner_xy(W: int, H: int, char_w: int, char_h: int,
               corner: str, margin: int) -> tuple[int, int]:
    if corner == "bottom_right":
        return (W - char_w - margin, H - char_h - margin)
    if corner == "bottom_left":
        return (margin, H - char_h - margin)
    if corner == "top_right":
        return (W - char_w - margin, margin)
    if corner == "top_left":
        return (margin, margin)
    return (W - char_w - margin, H - char_h - margin)


def _ease_in_out(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return 3 * p * p - 2 * p * p * p


def _plan_character_path(events: list[dict], W: int, H: int,
                         char_size: tuple[int, int],
                         duration: float) -> list[dict]:
    """Precompute the character position timeline.

    Each waypoint has: t_start, t_end, x, y, tooltip_ref (or None if idle).
    Between waypoints we lerp position.
    """
    cw, ch = char_size
    corner_x, corner_y = _corner_xy(W, H, cw, ch,
                                    config.CHARACTER_IDLE_CORNER,
                                    config.CHARACTER_CORNER_MARGIN)
    waypoints: list[dict] = []
    # Start parked at the corner
    waypoints.append({"t_start": 0.0, "t_end": 0.0,
                      "x": corner_x, "y": corner_y, "tooltip": None})

    tooltips = sorted(
        [e for e in events if e.get("type") == "tooltip"],
        key=lambda e: e["t"],
    )
    for tt in tooltips:
        # Character should arrive slightly BEFORE tooltip text starts,
        # so surprise/talking expressions line up.
        move_lead = 0.2
        travel = config.CHARACTER_MOVE_SECONDS
        arrive_at = tt["t"]
        depart_at = arrive_at - move_lead
        # anchor position is (x, y); we want char body positioned to the
        # side of the anchor. We compute that from side heuristics --
        # simple version: if anchor is on left half, park on the right,
        # else on the left.
        ax = tt.get("x", W // 2)
        ay = tt.get("y", H // 2)
        gap = 40
        if ax < W // 2:
            cx = min(W - cw - 12, ax + gap)
        else:
            cx = max(12, ax - gap - cw)
        cy_ = ay - ch // 2
        cy_ = max(12, min(H - ch - 12, cy_))
        waypoints.append({
            "t_start": depart_at,
            "t_end": arrive_at + tt.get("duration", 3.0),
            "x": cx, "y": cy_, "tooltip": tt,
            "travel_start": depart_at,
            "travel_end": depart_at + travel,
        })
    # After the last tooltip, return to the corner.
    waypoints.append({"t_start": duration, "t_end": duration + 1.0,
                      "x": corner_x, "y": corner_y, "tooltip": None,
                      "final_return": True})
    return waypoints


def _sample_character_pos(waypoints: list[dict], t: float,
                          corner_xy: tuple[int, int]) -> tuple[int, int]:
    """Piecewise-eased path between waypoints. Between two tooltip
    waypoints the character eases via corner (if the pause between them
    is long) or directly to the next anchor (if the pause is short).
    """
    # Find the "currently active or upcoming" waypoint.
    active = None
    prev = None
    for w in waypoints:
        if w.get("tooltip") is None:
            continue
        if w["t_start"] <= t <= w["t_end"]:
            active = w
            break
        if w["t_start"] > t:
            active = w
            break
        prev = w
    if active is None:
        # No more tooltips -- head back to the corner
        if prev is None:
            return corner_xy
        # Ease back to corner over CHARACTER_MOVE_SECONDS
        depart = prev["t_end"]
        arrive = depart + config.CHARACTER_MOVE_SECONDS
        if t <= depart:
            return (prev["x"], prev["y"])
        if t >= arrive:
            return corner_xy
        p = _ease_in_out((t - depart) / max(1e-6, arrive - depart))
        x = int(prev["x"] + (corner_xy[0] - prev["x"]) * p)
        y = int(prev["y"] + (corner_xy[1] - prev["y"]) * p)
        return (x, y)

    # We have an active/upcoming waypoint.
    travel_start = active.get("travel_start", active["t_start"])
    travel_end = active.get("travel_end", travel_start + config.CHARACTER_MOVE_SECONDS)

    if t >= travel_end:
        return (active["x"], active["y"])

    # Determine origin
    if prev is None:
        origin = corner_xy
        origin_ready_t = 0.0
    else:
        origin = (prev["x"], prev["y"])
        origin_ready_t = prev["t_end"]

    # If there's a big gap, park at corner first, then travel from corner.
    gap = travel_start - origin_ready_t
    if prev is not None and gap > (config.CHARACTER_MOVE_SECONDS * 2 + 0.5):
        # Two-leg: prev -> corner (immediately after prev ends), then
        # corner -> next.
        corner_arrive = origin_ready_t + config.CHARACTER_MOVE_SECONDS
        if t <= origin_ready_t:
            return origin
        if t < corner_arrive:
            p = _ease_in_out((t - origin_ready_t) /
                             max(1e-6, corner_arrive - origin_ready_t))
            x = int(origin[0] + (corner_xy[0] - origin[0]) * p)
            y = int(origin[1] + (corner_xy[1] - origin[1]) * p)
            return (x, y)
        if t < travel_start:
            return corner_xy
        # travel_start .. travel_end : corner -> active
        p = _ease_in_out((t - travel_start) /
                         max(1e-6, travel_end - travel_start))
        x = int(corner_xy[0] + (active["x"] - corner_xy[0]) * p)
        y = int(corner_xy[1] + (active["y"] - corner_xy[1]) * p)
        return (x, y)

    # Single-leg: origin -> active directly
    if t < travel_start:
        return origin
    p = _ease_in_out((t - travel_start) /
                     max(1e-6, travel_end - travel_start))
    x = int(origin[0] + (active["x"] - origin[0]) * p)
    y = int(origin[1] + (active["y"] - origin[1]) * p)
    return (x, y)


def _pick_expression(t: float, active_tt: Optional[dict],
                     revealed: int, total_chars: int,
                     focus_ev: Optional[dict],
                     last_tooltip_end: float,
                     moving: bool) -> tuple[str, str]:
    """Return (expression, point_direction)."""
    # 1. Active tooltip
    if active_tt is not None:
        t_since = t - active_tt["t"]
        # Surprised stinger at tooltip start
        if t_since < config.SURPRISE_STINGER_S:
            return "surprised", "right"
        # Explicit per-event override wins
        if "expression" in active_tt:
            return active_tt["expression"], "right"
        # Still typing -> talking
        if revealed < total_chars:
            return "talking", "right"
        # Done typing, before fade-out -> pointing
        return "pointing", "right"

    # 2. Recently finished tooltip -> happy
    since_end = t - last_tooltip_end
    if 0 <= since_end < config.HAPPY_TAIL_S:
        return "happy", "right"

    # 3. Focus event with no tooltip -> thinking
    if focus_ev is not None:
        return "thinking", "right"

    # 4. Otherwise idle
    return "idle", "right"


def compose(session_dir: Path, character_path: Path,
            out_path: Path) -> Path:
    session_dir = Path(session_dir)
    raw = session_dir / "raw.mp4"
    events_path = session_dir / "events.json"
    if not raw.exists():
        raise FileNotFoundError(raw)
    if not events_path.exists():
        raise FileNotFoundError(events_path)

    with open(events_path) as f:
        events: list[dict] = json.load(f)

    meta = next((e for e in events if e.get("type") == "meta"), None)
    fps = float(meta["fps"]) if meta else config.FPS
    W = int(meta["width"]) if meta else 0
    H = int(meta["height"]) if meta else 0

    cap = cv2.VideoCapture(str(raw))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {raw}")
    if W == 0 or H == 0:
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    print(f"[compose] {W}x{H} @ {fps}fps  frames={total_frames} "
          f"dur={duration:.1f}s")

    # Zoom keyframes
    zoom_keys = zoom.plan_zoom(events, W, H, duration)
    print(f"[compose] planned {len(zoom_keys)} zoom keyframes")

    # ---- Character: procedural Character() by default; only fall back
    # to a static PNG if the file exists AND isn't the auto-generated
    # default mascot (i.e. user supplied their own).
    use_procedural = True
    static_char_img = None
    character_path = Path(character_path)
    default_mascot = Path(__file__).parent / "assets" / "mascot.png"
    if character_path.exists() and character_path.resolve() != default_mascot.resolve():
        # user supplied a custom PNG -> use it as static char
        static_char_img = overlay.get_character(str(character_path))
        use_procedural = False
        print(f"[compose] using static character sprite: {character_path}")
    else:
        print(f"[compose] using procedural Character with expressions")

    if use_procedural:
        character = char_mod.Character(size=config.CHARACTER_SIZE,
                                       palette="green")
        # size probe
        char_probe = character.frame("idle")
        char_size = char_probe.size
        blink = char_mod.BlinkScheduler(
            seed=42,
            min_s=config.BLINK_MIN_S,
            max_s=config.BLINK_MAX_S,
        )
    else:
        char_size = static_char_img.size

    # Character path plan (position over time)
    waypoints = _plan_character_path(events, W, H, char_size, duration)
    corner_xy = _corner_xy(W, H, char_size[0], char_size[1],
                           config.CHARACTER_IDLE_CORNER,
                           config.CHARACTER_CORNER_MARGIN)

    # Bubble caches
    bubble_cache: dict[tuple, Image.Image] = {}

    def get_bubble(text: str, tail_dir: str, ratio: float,
                   revealed: int) -> Image.Image:
        rb = round(ratio * 20) / 20
        # Bucket revealed to reduce cache size when char reveal is fast
        key = (text, tail_dir, rb, revealed)
        if key not in bubble_cache:
            bubble_cache[key] = overlay.render_tooltip(
                text, tail_dir=tail_dir, tail_offset_ratio=rb,
                revealed_chars=revealed,
            )
        return bubble_cache[key]

    sizer_cache: dict[str, Image.Image] = {}

    def get_sizer(text: str) -> Image.Image:
        if text not in sizer_cache:
            sizer_cache[text] = overlay.render_tooltip(text, tail_dir="none")
        return sizer_cache[text]

    # Precompute last-tooltip-end at each frame
    tooltip_end_ts = []
    for e in events:
        if e.get("type") == "tooltip":
            tooltip_end_ts.append(e["t"] + e.get("duration", 3.0))
    tooltip_end_ts.sort()

    def most_recent_tooltip_end(t: float) -> float:
        last = -1e9
        for te in tooltip_end_ts:
            if te <= t:
                last = te
            else:
                break
        return last

    # Intermediate writer
    tmp_dir = Path(tempfile.mkdtemp(prefix="screen_tutor_"))
    intermediate = tmp_dir / "composed.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(intermediate), fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("could not open intermediate writer")

    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_idx / fps

            # ---- Zoom ----
            cx, cy, scale = zoom.sample_keys(zoom_keys, t)
            zoomed, transform = zoom.apply_zoom(frame, cx, cy, scale)

            # ---- Character position (waypoint-based default) ----
            wp_x, wp_y = _sample_character_pos(waypoints, t, corner_xy)

            # ---- Event context ----
            active_tt = _active_tooltip(events, t)
            focus_ev = _active_focus(events, t)
            last_end = most_recent_tooltip_end(t)

            # Defaults if no tooltip
            char_x, char_y = wp_x, wp_y
            place_char_xy = None  # bubble-aware target during tooltips

            # ---- Tooltip render (with typewriter reveal) ----
            if active_tt is not None:
                text = active_tt.get("text", "")
                anchor_x = active_tt.get("x", W // 2)
                anchor_y = active_tt.get("y", H // 2)
                zx, zy = zoom.project_point(anchor_x, anchor_y, transform)

                elapsed = t - active_tt["t"]
                dur = active_tt.get("duration", 3.0)
                mode = active_tt.get("reveal", config.TOOLTIP_REVEAL_MODE)
                cps = active_tt.get("chars_per_sec", config.TOOLTIP_CHARS_PER_SEC)
                wint = active_tt.get("word_interval_s",
                                     config.TOOLTIP_WORD_INTERVAL_S)
                revealed = overlay.revealed_count(
                    text, elapsed, mode, cps, wint,
                )

                # Sizer for placement (fixed to full text)
                sizer = get_sizer(text)
                body_w, body_h = sizer.info["bubble_size"]
                body_off = sizer.info["bubble_offset"]

                place, tail_dir, ratio = overlay.compute_placement(
                    anchor=(zx, zy),
                    frame_w=W, frame_h=H,
                    char_size=char_size,
                    text_box_size=(body_w, body_h),
                    full_bubble_size=sizer.size,
                    bubble_body_offset_in_full=body_off,
                    t_since_show=elapsed,
                    duration=dur,
                )
                bubble = get_bubble(text, tail_dir, ratio, revealed)
                real_body_off = bubble.info["bubble_offset"]
                dx = body_off[0] - real_body_off[0]
                dy = body_off[1] - real_body_off[1]
                px = place.bubble_paste_xy[0] + dx
                py = place.bubble_paste_xy[1] + dy
                overlay.alpha_paste(zoomed, bubble, px, py,
                                    alpha_mul=place.alpha)

                total_chars = len(text)

                # Bubble-aware character target: the compute_placement()
                # result gives the "opposite side of the bubble" slot, so
                # blend the waypoint position toward it over the entry
                # window (avoids overlap with the bubble body).
                place_char_xy = place.char_xy
                # Ease from waypoint pos -> place.char_xy over the
                # tooltip entry window; hold there for the rest of the
                # tooltip; ease back on exit.
                entry = config.TOOLTIP_ENTRY_SECONDS
                exit_ = config.TOOLTIP_EXIT_SECONDS
                if elapsed < entry:
                    p = _ease_in_out(elapsed / max(1e-6, entry))
                elif elapsed > (dur - exit_):
                    p = _ease_in_out(max(0.0, (dur - elapsed) / max(1e-6, exit_)))
                else:
                    p = 1.0
                char_x = int(wp_x + (place_char_xy[0] - wp_x) * p)
                char_y = int(wp_y + (place_char_xy[1] - wp_y) * p)
            else:
                revealed = 0
                total_chars = 0

            # Movement flag (for idle-bob suppression)
            prev_x, prev_y = getattr(_sample_character_pos, "_last", (char_x, char_y))
            moving = abs(char_x - prev_x) + abs(char_y - prev_y) > 2
            _sample_character_pos._last = (char_x, char_y)

            # ---- Character expression + render ----
            if use_procedural:
                expr, point_dir = _pick_expression(
                    t=t, active_tt=active_tt,
                    revealed=revealed, total_chars=total_chars,
                    focus_ev=focus_ev,
                    last_tooltip_end=last_end,
                    moving=moving,
                )
                # Determine which side the character is pointing --
                # anchor is to the LEFT of the character means point_left
                if active_tt is not None:
                    anchor_x = active_tt.get("x", W // 2)
                    point_dir = "left" if anchor_x < char_x + char_size[0] // 2 else "right"

                is_blinking = blink.is_blinking(t)
                # Don't blink if already using closed-eye expressions
                if expr in ("happy", "surprised"):
                    is_blinking = False

                # Idle bob (only when not moving)
                import math as _m
                bob = 0
                if not moving and expr in ("idle", "happy"):
                    bob = int(_m.sin(t * 2 * _m.pi * config.TOOLTIP_BOB_HZ)
                              * config.TOOLTIP_BOB_AMPLITUDE * 0.5)

                sprite = character.frame(
                    expression=expr,
                    mouth_shape="auto",
                    t=t,
                    point_direction=point_dir,
                    blinking=is_blinking,
                )
                overlay.alpha_paste(zoomed, sprite,
                                    char_x, char_y + bob,
                                    alpha_mul=1.0)
            else:
                # Static PNG mode -- draw as-is
                overlay.alpha_paste(zoomed, static_char_img,
                                    char_x, char_y, alpha_mul=1.0)

            writer.write(zoomed)
            frame_idx += 1
            if frame_idx % (int(fps) * 2) == 0:
                pct = 100 * frame_idx / max(1, total_frames)
                print(f"[compose] {frame_idx}/{total_frames} ({pct:.0f}%)")
    finally:
        cap.release()
        writer.release()

    # Re-encode via ffmpeg for browser-friendly H.264
    ffmpeg = _find_ffmpeg()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if ffmpeg is None:
        print("[compose] ffmpeg not found on PATH; copying intermediate as final.")
        shutil.copy(str(intermediate), str(out_path))
    else:
        print(f"[compose] re-encoding via {ffmpeg}")
        cmd = [
            ffmpeg, "-y", "-i", str(intermediate),
            "-c:v", "libx264", "-preset", config.OUTPUT_PRESET,
            "-crf", str(config.OUTPUT_CRF),
            "-pix_fmt", config.OUTPUT_PIX_FMT,
            "-movflags", "+faststart",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[compose] done -> {out_path}")
    return out_path
