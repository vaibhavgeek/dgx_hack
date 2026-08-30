"""Turn a viewport-walk schedule into a screen_tutor event script.

The recording flow now walks the whole page top-to-bottom during
capture (see browser.ViewportWalker). We produce one focus + optional
tooltip event per viewport beat, so the compositor gently zooms into
each new region as it lands.

Tooltip TEXT is not decided here. It is supplied externally via
`tooltips_by_index` — a list where index `i` corresponds to viewport
`i` (0 = top). Any entry that is missing or an empty string means "no
tooltip for that viewport, just hold the frame."

Event schema (consumed by screen_tutor/compose.py):

    {"type": "meta",    "t": 0.0, "width": W, "height": H, "fps": F}
    {"type": "focus",   "t": tF,  "x": cx, "y": cy, "duration": dF}
    {"type": "tooltip", "t": tT,  "x": cx, "y": cy,
     "text": "...", "duration": dT}

Coordinates are in the video's pixel space (same as the mss screen
capture). Since we always focus on the center of the visible viewport,
we use (W/2, H/2).
"""
from __future__ import annotations

from typing import List, Optional, Sequence


# When we don't have an explicit beat for viewport 0 (the top of the
# page, shown before any PageDown fires), we schedule its focus/tooltip
# at this timestamp so the intro isn't dead air.
_TOP_VIEWPORT_T = 0.6


def build_events(
    width: int,
    height: int,
    fps: int,
    duration: float,
    beats: Sequence[float],
    tooltips_by_index: Optional[Sequence[Optional[str]]] = None,
    tooltip_hold_s: float = 2.4,
    focus_hold_s: float = 1.6,
) -> List[dict]:
    """Build screen_tutor events for a full-page viewport walk.

    Args:
        width, height, fps: canvas metadata (matches recorder capture).
        duration: total recording length in seconds. All event end
            times are clamped to `duration`.
        beats: seconds since t=0 at which each PageDown fired. Length
            = number of PageDowns actually pressed. Viewport N landed
            at beats[N-1]; viewport 0 (top of page) is the pre-first-
            beat window.
        tooltips_by_index: text to overlay for each viewport, indexed
            by viewport number (0 = top, 1 = after 1st PageDown, ...).
            None or "" -> no tooltip for that viewport.
        tooltip_hold_s: how long each tooltip stays on screen.
        focus_hold_s: how long each focus zoom lingers.
    """
    tooltips = list(tooltips_by_index or [])
    events: List[dict] = [
        {"type": "meta", "t": 0.0,
         "width": int(width), "height": int(height), "fps": int(fps)},
    ]
    cx = int(width // 2)
    cy = int(height // 2)

    # One "landing" per viewport. viewport 0 lands at t=_TOP_VIEWPORT_T
    # (the pre-first-PageDown intro window); subsequent viewports land
    # at each beat.
    landings: List[tuple[int, float]] = [(0, _TOP_VIEWPORT_T)]
    for i, b in enumerate(beats):
        # Give the page a moment to actually scroll after the PageDown
        # keystroke lands before we start the focus/tooltip on that beat.
        settle = 0.25
        landings.append((i + 1, float(b) + settle))

    for viewport_index, t in landings:
        if t >= duration:
            break

        # Focus event: gentle zoom to the middle of the viewport.
        f_dur = min(focus_hold_s, max(0.4, duration - t))
        events.append({
            "type": "focus", "t": round(t, 3),
            "x": cx, "y": cy, "duration": round(f_dur, 3),
        })

        # Tooltip event (optional): text supplied by caller.
        text = ""
        if viewport_index < len(tooltips):
            text = (tooltips[viewport_index] or "").strip()
        if text:
            # Tooltip appears slightly after focus starts so the zoom
            # is already underway when the bubble pops.
            tt_t = round(t + 0.2, 3)
            tt_dur = min(tooltip_hold_s, max(0.5, duration - tt_t - 0.1))
            if tt_dur > 0:
                events.append({
                    "type": "tooltip", "t": tt_t,
                    "x": cx, "y": cy,
                    "text": text, "duration": round(tt_dur, 3),
                })

    return events
