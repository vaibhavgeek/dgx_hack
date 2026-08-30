"""Character + tooltip overlay rendering (PIL -> RGBA numpy).

All rendering happens on transparent PIL layers, then alpha-composited
onto a BGR OpenCV frame in compose.py. Text is dynamic per-event.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config


# ---------- Font loading ----------

_FONT_CANDIDATES = [
    "/System/Library/Fonts/SFNSRounded.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "C:\\Windows\\Fonts\\segoeui.ttf",
]


@lru_cache(maxsize=8)
def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------- Character sprite ----------

@lru_cache(maxsize=4)
def _load_character(path: str, height: int) -> Image.Image:
    img = Image.open(path).convert("RGBA")
    ratio = height / img.height
    new_w = max(1, int(img.width * ratio))
    return img.resize((new_w, height), Image.LANCZOS)


# ---------- Tooltip bubble ----------

def _wrap_text(draw: ImageDraw.ImageDraw, text: str,
               font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        candidate = cur + " " + w
        if draw.textlength(candidate, font=font) <= max_w:
            cur = candidate
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _wrap_prefix_by_full_layout(full_lines: list[str],
                                revealed_chars: int) -> list[str]:
    """Given the FULL wrapped lines and a revealed_chars count (counting
    only visible characters, ignoring the single space we inserted between
    wrapped-word joins), return the visible-so-far lines with the same
    line breaks as the full layout. This keeps the bubble stable while
    typewritering the text.
    """
    out = []
    remaining = revealed_chars
    for i, ln in enumerate(full_lines):
        if remaining <= 0:
            out.append("")
            continue
        # Each rendered line's character budget = len(ln). Between lines
        # is a soft break -- we DO NOT charge a character for it (users
        # wrote a single logical string).
        take = min(len(ln), remaining)
        out.append(ln[:take])
        remaining -= take
    return out


def revealed_count(text: str, elapsed: float,
                   mode: str, chars_per_sec: float,
                   word_interval_s: float) -> int:
    """Return how many characters of `text` should be visible after
    `elapsed` seconds since tooltip start. Never exceeds len(text)."""
    if mode == "instant" or elapsed <= 0:
        return len(text) if mode == "instant" else 0
    n = len(text)
    if mode == "word":
        # Reveal one word at a time
        words = text.split(" ")
        target_word = int(elapsed / max(word_interval_s, 1e-3))
        if target_word >= len(words):
            return n
        # Return length up to and including target_word (inclusive)
        acc = 0
        for i, w in enumerate(words):
            if i > 0:
                acc += 1  # the space
            acc += len(w)
            if i >= target_word:
                return min(acc, n)
        return n
    # default: "char"
    c = int(elapsed * chars_per_sec)
    return max(0, min(c, n))


def render_tooltip(text: str, tail_dir: str = "none",
                   tail_offset_ratio: float = 0.5,
                   revealed_chars: int | None = None) -> Image.Image:
    """Return an RGBA image of a tooltip bubble.

    tail_dir: "up" | "down" | "none". Tail is drawn attached to the bubble
        so there is no visible seam.
    tail_offset_ratio: 0..1, horizontal position of the tail apex along
        the bubble's edge (0 = far left, 1 = far right).
    revealed_chars: if not None, only the first N characters of `text`
        are rendered; the bubble body is still sized to fit the FULL
        text so it never resizes mid-reveal.
    """
    font = _load_font(config.TOOLTIP_FONT_SIZE)
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    max_text_w = config.TOOLTIP_MAX_WIDTH - 2 * config.TOOLTIP_PADDING
    full_lines = _wrap_text(d, text, font, max_text_w)
    line_h = font.size + 6
    text_w = int(max(d.textlength(ln, font=font) for ln in full_lines))
    text_h = line_h * len(full_lines)

    if revealed_chars is None:
        display_lines = full_lines
    else:
        display_lines = _wrap_prefix_by_full_layout(full_lines, revealed_chars)

    pad = config.TOOLTIP_PADDING
    r = config.TOOLTIP_RADIUS
    box_w = text_w + 2 * pad
    box_h = text_h + 2 * pad

    tail_w, tail_h = 30, 20
    shadow_pad = 14

    # Canvas layout: bubble at (shadow_pad, shadow_pad_top),
    # tail extending above (up) or below (down).
    top_extra = tail_h if tail_dir == "up" else 0
    bot_extra = tail_h if tail_dir == "down" else 0
    W = box_w + 2 * shadow_pad
    H = box_h + 2 * shadow_pad + top_extra + bot_extra

    bubble_x = shadow_pad
    bubble_y = shadow_pad + top_extra

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # ---- Shadow (whole shape) ----
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle(
        [bubble_x, bubble_y + 4, bubble_x + box_w, bubble_y + box_h + 4],
        radius=r, fill=config.TOOLTIP_SHADOW,
    )
    # tail shadow
    if tail_dir in ("up", "down"):
        tail_ax = int(bubble_x + box_w * tail_offset_ratio)
        if tail_dir == "down":
            pts = [(tail_ax - tail_w // 2, bubble_y + box_h + 4),
                   (tail_ax + tail_w // 2, bubble_y + box_h + 4),
                   (tail_ax, bubble_y + box_h + tail_h + 4)]
        else:
            pts = [(tail_ax - tail_w // 2, bubble_y + 4),
                   (tail_ax + tail_w // 2, bubble_y + 4),
                   (tail_ax, bubble_y - tail_h + 4)]
        sd.polygon(pts, fill=config.TOOLTIP_SHADOW)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=6))
    img.alpha_composite(shadow)

    # ---- Bubble body (fill + border in one composited pass) ----
    # First draw fill (no border) on both bubble and tail, then draw
    # the border as one continuous polyline that skips the segment
    # where the tail meets the bubble.

    fill_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fill_layer)
    fd.rounded_rectangle(
        [bubble_x, bubble_y, bubble_x + box_w, bubble_y + box_h],
        radius=r, fill=config.TOOLTIP_BG,
    )
    if tail_dir in ("up", "down"):
        tail_ax = int(bubble_x + box_w * tail_offset_ratio)
        # Clamp so tail sits fully on straight edge (not on corner radius)
        tail_ax = max(bubble_x + r + tail_w // 2 + 2,
                      min(bubble_x + box_w - r - tail_w // 2 - 2, tail_ax))
        if tail_dir == "down":
            pts = [(tail_ax - tail_w // 2, bubble_y + box_h - 1),
                   (tail_ax + tail_w // 2, bubble_y + box_h - 1),
                   (tail_ax, bubble_y + box_h + tail_h)]
        else:
            pts = [(tail_ax - tail_w // 2, bubble_y + 1),
                   (tail_ax + tail_w // 2, bubble_y + 1),
                   (tail_ax, bubble_y - tail_h)]
        fd.polygon(pts, fill=config.TOOLTIP_BG)
    img.alpha_composite(fill_layer)

    # ---- Border (draw the rounded rect, then overdraw the tail's
    # two slanted edges; the joint segment gets covered by the fill). ----
    border_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border_layer)
    bd.rounded_rectangle(
        [bubble_x, bubble_y, bubble_x + box_w, bubble_y + box_h],
        radius=r, outline=config.TOOLTIP_BORDER,
        width=config.TOOLTIP_BORDER_WIDTH,
    )
    if tail_dir in ("up", "down"):
        # Overdraw a tail-fill patch to hide the border segment behind
        # the tail base, then draw the two slanted strokes.
        tail_ax = int(bubble_x + box_w * tail_offset_ratio)
        tail_ax = max(bubble_x + r + tail_w // 2 + 2,
                      min(bubble_x + box_w - r - tail_w // 2 - 2, tail_ax))
        if tail_dir == "down":
            # patch over the bubble's bottom border between base edges
            bd.rectangle(
                [tail_ax - tail_w // 2 + 2,
                 bubble_y + box_h - config.TOOLTIP_BORDER_WIDTH,
                 tail_ax + tail_w // 2 - 2,
                 bubble_y + box_h + 1],
                fill=config.TOOLTIP_BG,
            )
            bd.line([(tail_ax - tail_w // 2, bubble_y + box_h - 1),
                     (tail_ax, bubble_y + box_h + tail_h)],
                    fill=config.TOOLTIP_BORDER,
                    width=config.TOOLTIP_BORDER_WIDTH)
            bd.line([(tail_ax + tail_w // 2, bubble_y + box_h - 1),
                     (tail_ax, bubble_y + box_h + tail_h)],
                    fill=config.TOOLTIP_BORDER,
                    width=config.TOOLTIP_BORDER_WIDTH)
        else:
            bd.rectangle(
                [tail_ax - tail_w // 2 + 2,
                 bubble_y,
                 tail_ax + tail_w // 2 - 2,
                 bubble_y + config.TOOLTIP_BORDER_WIDTH],
                fill=config.TOOLTIP_BG,
            )
            bd.line([(tail_ax - tail_w // 2, bubble_y + 1),
                     (tail_ax, bubble_y - tail_h)],
                    fill=config.TOOLTIP_BORDER,
                    width=config.TOOLTIP_BORDER_WIDTH)
            bd.line([(tail_ax + tail_w // 2, bubble_y + 1),
                     (tail_ax, bubble_y - tail_h)],
                    fill=config.TOOLTIP_BORDER,
                    width=config.TOOLTIP_BORDER_WIDTH)
    img.alpha_composite(border_layer)

    # ---- Text ----
    draw = ImageDraw.Draw(img)
    tx = bubble_x + pad
    ty = bubble_y + pad
    for i, ln in enumerate(display_lines):
        draw.text((tx, ty + i * line_h), ln, font=font, fill=config.TOOLTIP_FG)

    # Stash layout metrics on the image for the compositor to use.
    img.info["bubble_offset"] = (bubble_x, bubble_y)
    img.info["bubble_size"] = (box_w, box_h)
    img.info["tail_dir"] = tail_dir
    img.info["tail_h"] = tail_h if tail_dir in ("up", "down") else 0
    return img


def render_tail(*args, **kwargs):  # deprecated, kept for import safety
    raise RuntimeError("render_tail is deprecated -- tail is integrated into render_tooltip")


# ---------- Composition helpers ----------

@dataclass
class OverlayPlacement:
    """Where to draw the character and unified bubble+tail image."""
    char_xy: tuple[int, int]
    bubble_paste_xy: tuple[int, int]  # top-left of the FULL bubble image
    tail_dir: str
    tail_offset_ratio: float
    alpha: float
    y_offset: int  # char idle bob


def _choose_tail_dir_and_bubble_pos(
    anchor: tuple[int, int], frame_w: int, frame_h: int,
    text_box_w: int, text_box_h: int,
) -> tuple[str, int, int, float]:
    """Decide tail_dir, tail_offset_ratio, and where the BUBBLE BODY
    (not the full canvas) should sit so its tail apex lands on the anchor.
    Returns (tail_dir, bubble_body_x, bubble_body_y, tail_offset_ratio).
    """
    ax, ay = anchor
    margin = 24
    tail_h = 20
    gap = 12  # space between anchor and tail apex

    # Try: bubble above anchor, tail points down at anchor
    body_y_above = ay - tail_h - gap - text_box_h
    if body_y_above >= margin:
        tail_dir = "down"
        body_y = body_y_above
    else:
        tail_dir = "up"
        body_y = ay + tail_h + gap

    # Horizontally center bubble on anchor, then clamp on-screen.
    body_x = ax - text_box_w // 2
    body_x = max(margin, min(frame_w - text_box_w - margin, body_x))

    # tail_offset_ratio so apex lands at anchor.x (within bubble body)
    ratio = (ax - body_x) / max(1, text_box_w)
    ratio = max(0.08, min(0.92, ratio))
    return tail_dir, body_x, body_y, ratio


def compute_placement(anchor: tuple[int, int],
                      frame_w: int, frame_h: int,
                      char_size: tuple[int, int],
                      text_box_size: tuple[int, int],
                      full_bubble_size: tuple[int, int],
                      bubble_body_offset_in_full: tuple[int, int],
                      t_since_show: float,
                      duration: float) -> tuple[OverlayPlacement, str, float]:
    """Plan overlay placement.

    text_box_size: (w, h) of the bubble body only (no shadow/tail).
    full_bubble_size: (W, H) of the whole rendered bubble PNG.
    bubble_body_offset_in_full: where the body starts inside the full PNG.

    Returns (placement, tail_dir, tail_offset_ratio). The caller must
    render the actual bubble image with the returned tail_dir/ratio (the
    renderer is cached so this is cheap).
    """
    ax, ay = anchor
    cw, ch = char_size
    body_w, body_h = text_box_size
    full_w, full_h = full_bubble_size
    body_off_x, body_off_y = bubble_body_offset_in_full

    tail_dir, body_x, body_y, ratio = _choose_tail_dir_and_bubble_pos(
        anchor, frame_w, frame_h, body_w, body_h
    )

    # Convert bubble-body position to full-PNG paste position
    paste_x = body_x - body_off_x
    paste_y = body_y - body_off_y
    # Clamp full image on screen
    margin = 6
    paste_x = max(-body_off_x, min(frame_w - full_w + body_off_x, paste_x))
    paste_y = max(margin - body_off_y,
                  min(frame_h - full_h + body_off_y - margin, paste_y))

    # Character: on the opposite side of the anchor from the bubble's mass
    gap = 30
    place_right = ax < frame_w // 2
    if place_right:
        char_x = ax + gap
        char_x = min(char_x, frame_w - cw - 12)
    else:
        char_x = ax - gap - cw
        char_x = max(char_x, 12)

    char_y = ay - ch // 2
    # Keep char clear of the bubble body's vertical extent
    if tail_dir == "down":
        min_y = body_y + body_h + 4
        if char_y < min_y:
            char_y = min_y
    else:
        max_y = body_y - ch - 4
        if char_y > max_y:
            char_y = max_y
    char_y = max(12, min(frame_h - ch - 12, char_y))

    entry = config.TOOLTIP_ENTRY_SECONDS
    exit_ = config.TOOLTIP_EXIT_SECONDS
    if t_since_show < entry:
        p = t_since_show / entry
        alpha = 1 - (1 - p) ** 3
    elif t_since_show > (duration - exit_):
        p = max(0.0, (duration - t_since_show) / exit_)
        alpha = p
    else:
        alpha = 1.0
    alpha = max(0.0, min(1.0, alpha))

    bob = math.sin(t_since_show * 2 * math.pi * config.TOOLTIP_BOB_HZ) \
        * config.TOOLTIP_BOB_AMPLITUDE
    y_offset = int(bob)

    return (OverlayPlacement(
        char_xy=(char_x, char_y),
        bubble_paste_xy=(paste_x, paste_y),
        tail_dir=tail_dir,
        tail_offset_ratio=ratio,
        alpha=alpha,
        y_offset=y_offset,
    ), tail_dir, ratio)


def alpha_paste(base_bgr: np.ndarray, overlay_rgba: Image.Image,
                x: int, y: int, alpha_mul: float = 1.0) -> None:
    """In-place paste an RGBA PIL image onto a BGR numpy frame."""
    if alpha_mul <= 0:
        return
    ow, oh = overlay_rgba.size
    H, W = base_bgr.shape[:2]

    # Compute clipping
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + ow), min(H, y + oh)
    if x0 >= x1 or y0 >= y1:
        return

    ox0, oy0 = x0 - x, y0 - y
    ox1, oy1 = ox0 + (x1 - x0), oy0 + (y1 - y0)

    ov = np.asarray(overlay_rgba, dtype=np.uint8)[oy0:oy1, ox0:ox1]
    # ov is RGBA; convert to BGR for compositing
    rgb = ov[..., :3][..., ::-1].astype(np.float32)   # RGB -> BGR
    a = (ov[..., 3:4].astype(np.float32) / 255.0) * alpha_mul

    region = base_bgr[y0:y1, x0:x1].astype(np.float32)
    out = rgb * a + region * (1 - a)
    base_bgr[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)


def get_character(path: Optional[str]) -> Image.Image:
    if not path:
        raise ValueError("character path required")
    return _load_character(str(path), config.CHARACTER_SIZE)
