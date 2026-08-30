"""Zoom planner + per-frame renderer.

Two stages:
  1. plan_zoom(events, duration, fps) -> list[ZoomKey]
       Deterministic keyframes derived from mouse dwell, clicks,
       explicit focus events, and tooltip events.
  2. ZoomState.step(target) -> smooth per-frame (cx, cy, scale).
     apply_zoom(frame, cx, cy, scale) -> zoomed BGR frame.

We plan ONCE up-front (so we can look ahead for tooltips and pre-zoom),
then just interpolate at render time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np

from . import config


@dataclass
class ZoomKey:
    t: float
    cx: float
    cy: float
    scale: float


# ---------- Planner ----------

def _collect_mouse_track(events: Iterable[dict]) -> list[tuple[float, int, int]]:
    return [(e["t"], e["x"], e["y"]) for e in events if e.get("type") == "mouse"]


def _find_dwells(track: list[tuple[float, int, int]]) -> list[tuple[float, float, int, int]]:
    """Return (t_start, t_end, cx, cy) for each region the cursor dwells in."""
    dwells = []
    if not track:
        return dwells
    anchor_t, anchor_x, anchor_y = track[0]
    i = 1
    while i < len(track):
        t, x, y = track[i]
        dx = x - anchor_x
        dy = y - anchor_y
        if math.hypot(dx, dy) > config.DWELL_RADIUS_PX:
            # Broke dwell -- was previous run long enough?
            dt = track[i - 1][0] - anchor_t
            if dt >= config.DWELL_SECONDS:
                # centroid over the dwell window
                xs = [p[1] for p in track[:i] if p[0] >= anchor_t]
                ys = [p[2] for p in track[:i] if p[0] >= anchor_t]
                dwells.append((anchor_t, track[i - 1][0],
                               int(sum(xs) / len(xs)), int(sum(ys) / len(ys))))
            anchor_t, anchor_x, anchor_y = t, x, y
        i += 1
    # Tail
    dt = track[-1][0] - anchor_t
    if dt >= config.DWELL_SECONDS:
        xs = [p[1] for p in track if p[0] >= anchor_t]
        ys = [p[2] for p in track if p[0] >= anchor_t]
        dwells.append((anchor_t, track[-1][0],
                       int(sum(xs) / len(xs)), int(sum(ys) / len(ys))))
    return dwells


def plan_zoom(events: list[dict], width: int, height: int,
              duration: float) -> list[ZoomKey]:
    """Produce a sorted list of ZoomKey waypoints. Between keys we lerp."""
    cx0, cy0 = width / 2, height / 2
    keys: list[ZoomKey] = [ZoomKey(0.0, cx0, cy0, config.ZOOM_DEFAULT)]

    track = _collect_mouse_track(events)
    dwells = _find_dwells(track)

    # Priority events (tooltip, focus, click) win over dwell.
    priority: list[tuple[float, float, int, int, float]] = []  # (t_in, t_out, x, y, scale)
    for e in events:
        et = e.get("type")
        t = e.get("t", 0.0)
        if et == "tooltip":
            dur = e.get("duration", 3.0)
            x = e.get("x", int(cx0))
            y = e.get("y", int(cy0))
            priority.append((max(0.0, t - config.TOOLTIP_ZOOM_LEAD_S),
                             t + dur, x, y, config.ZOOM_ON_TOOLTIP))
        elif et == "focus":
            dur = e.get("duration", 2.0)
            priority.append((t, t + dur, e["x"], e["y"], config.ZOOM_ON_DWELL))
        elif et == "click":
            priority.append((t, t + config.CLICK_ZOOM_HOLD_S,
                             e["x"], e["y"], config.ZOOM_ON_CLICK))

    # Dwells become lower-priority zoom-ins.
    for t_start, t_end, x, y in dwells:
        priority.append((t_start, t_end, x, y, config.ZOOM_ON_DWELL))

    # Sort by start time; when overlapping, later-added (tooltip/click) wins
    # via a simple pass that merges by picking max scale in overlap.
    priority.sort(key=lambda p: p[0])

    # Build key stream: for each priority window emit
    #   [t_in-0.05 : back to (cx0,cy0,1)] (if isolated), then
    #   [t_in : zoom-in start], [t_out : zoom-in end], [t_out+0.4 : relax]
    RELAX = 0.45
    for t_in, t_out, x, y, scale in priority:
        # Head: ensure we start from base *before* t_in
        keys.append(ZoomKey(max(0.0, t_in - 0.001),
                            keys[-1].cx, keys[-1].cy, keys[-1].scale))
        keys.append(ZoomKey(t_in + 0.25, float(x), float(y), scale))
        keys.append(ZoomKey(t_out, float(x), float(y), scale))
        keys.append(ZoomKey(t_out + RELAX, cx0, cy0, config.ZOOM_DEFAULT))

    keys.append(ZoomKey(duration + 0.5, cx0, cy0, config.ZOOM_DEFAULT))
    keys.sort(key=lambda k: k.t)
    return keys


# ---------- Sampler ----------

def sample_keys(keys: list[ZoomKey], t: float) -> tuple[float, float, float]:
    if not keys:
        return 0, 0, 1.0
    if t <= keys[0].t:
        return keys[0].cx, keys[0].cy, keys[0].scale
    if t >= keys[-1].t:
        return keys[-1].cx, keys[-1].cy, keys[-1].scale
    # Binary search would be nicer; linear is fine at 30fps for short vids.
    for i in range(1, len(keys)):
        if keys[i].t >= t:
            a, b = keys[i - 1], keys[i]
            span = max(1e-6, b.t - a.t)
            p = (t - a.t) / span
            # ease-in-out cubic
            p = 3 * p * p - 2 * p * p * p
            return (a.cx + (b.cx - a.cx) * p,
                    a.cy + (b.cy - a.cy) * p,
                    a.scale + (b.scale - a.scale) * p)
    return keys[-1].cx, keys[-1].cy, keys[-1].scale


# ---------- Renderer ----------

def apply_zoom(frame: np.ndarray, cx: float, cy: float,
               scale: float) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Crop a window around (cx, cy) at 1/scale of frame, then resize back.

    Returns (zoomed_frame, transform) where transform maps
    original (x, y) -> zoomed (x', y') as x' = (x - x0) * sx.
    """
    H, W = frame.shape[:2]
    scale = max(config.ZOOM_MIN, min(config.ZOOM_MAX, scale))
    if abs(scale - 1.0) < 1e-3:
        return frame, (0.0, 0.0, 1.0)

    crop_w = W / scale
    crop_h = H / scale
    x0 = cx - crop_w / 2
    y0 = cy - crop_h / 2
    # Clamp inside frame
    x0 = max(0.0, min(W - crop_w, x0))
    y0 = max(0.0, min(H - crop_h, y0))

    x1 = x0 + crop_w
    y1 = y0 + crop_h

    # cv2 expects int coords; use getRectSubPix for sub-pixel accuracy
    patch = cv2.getRectSubPix(frame, (int(round(crop_w)), int(round(crop_h))),
                              ((x0 + x1) / 2.0, (y0 + y1) / 2.0))
    zoomed = cv2.resize(patch, (W, H), interpolation=cv2.INTER_CUBIC)

    sx = W / crop_w  # == scale
    return zoomed, (x0, y0, sx)


def project_point(x: float, y: float,
                  transform: tuple[float, float, float]) -> tuple[int, int]:
    x0, y0, sx = transform
    return int(round((x - x0) * sx)), int(round((y - y0) * sx))
