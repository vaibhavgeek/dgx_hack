"""Procedural cute mascot character with layered expressions.

Squarish rounded-square body (inspired by the Duo-style square mascot),
light-green skin, big oval eyes, a small orange antenna on top, muted
orange cheeks, and a constant one-line nose. Mouth is independent and
animates for talking / expresses different states.

Everything is drawn with PIL primitives -- no external assets required.

Layers (bottom -> top):
    shadow -> antenna -> body -> arms -> cheeks -> nose ->
    eyes -> eyebrows -> mouth -> extras

Six expressions are supported via specific combinations of eye/brow/mouth
styles + optional extras (dots, exclamation):

    idle       -- neutral tiny smile, subtle blink
    talking    -- normal eyes, mouth cycles closed/small/medium/wide
    happy      -- ^ ^ closed-arc eyes, wide open smile
    thinking   -- one squint eye, raised brow, flat mouth, "..." above
    surprised  -- wider eyes, high brows, small o-mouth, "!" above
    pointing   -- idle-ish face + one arm extended toward anchor

Public API:
    Character(size=160, palette="green").frame(expression, mouth_shape, t,
                                               point_direction) -> PIL.Image
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter


Expression = Literal["idle", "talking", "happy", "thinking",
                     "surprised", "pointing"]
MouthShape = Literal["auto", "closed", "small", "medium", "wide",
                     "smile", "big_smile", "flat", "o_small"]
PointDir = Literal["left", "right"]


PALETTES = {
    # Reference-image inspired: light lime green body, black features,
    # muted orange cheeks + antenna.
    "green": {
        "body":       (200, 235, 130, 255),
        "body_dark":  (170, 210, 100, 255),
        "body_hi":    (235, 255, 190, 255),
        "outline":    None,   # no outline -- clean flat look
        "cheek":      (232, 190, 130, 220),
        "eye":        (28,  28,  20,  255),   # near-black
        "features":   (28,  28,  20,  255),
        "antenna":    (230, 165, 100, 255),
        "antenna_st": (170, 210, 100, 255),
        "tongue":     (230, 130, 150, 255),
        "extras":     (28,  28,  20,  255),
    },
    "blue": {
        "body":       (140, 190, 250, 255),
        "body_dark":  (100, 160, 230, 255),
        "body_hi":    (220, 235, 255, 255),
        "outline":    None,
        "cheek":      (250, 160, 175, 200),
        "eye":        (24,  32,  60,  255),
        "features":   (24,  32,  60,  255),
        "antenna":    (255, 190, 90,  255),
        "antenna_st": (100, 160, 230, 255),
        "tongue":     (240, 120, 150, 255),
        "extras":     (24,  32,  60,  255),
    },
    "peach": {
        "body":       (255, 195, 165, 255),
        "body_dark":  (240, 160, 130, 255),
        "body_hi":    (255, 225, 210, 255),
        "outline":    None,
        "cheek":      (240, 130, 130, 200),
        "eye":        (60,  30,  20,  255),
        "features":   (60,  30,  20,  255),
        "antenna":    (255, 210, 120, 255),
        "antenna_st": (240, 160, 130, 255),
        "tongue":     (240, 120, 150, 255),
        "extras":     (60,  30,  20,  255),
    },
}


def _blend(base: Image.Image, layer: Image.Image) -> None:
    base.alpha_composite(layer)


class Character:
    """Procedural cute mascot -- squarish rounded body, all drawn on a
    REFERENCE-sized RGBA canvas then downscaled to `size` with Lanczos.
    """

    REFERENCE = 512  # internal draw resolution

    def __init__(self, size: int = 160, palette: str = "green"):
        self.size = int(size)
        if palette not in PALETTES:
            palette = "green"
        self.palette_name = palette
        self.pal = PALETTES[palette]

        R = self.REFERENCE
        # Body: rounded square, slight vertical offset from top for antenna
        self.body_box = (int(R * 0.10), int(R * 0.20),
                         int(R * 0.90), int(R * 0.94))
        self.body_radius = int(R * 0.16)
        self._out_cache: dict[tuple, Image.Image] = {}

    # ---------- layer draws ----------

    def _draw_shadow(self, img: Image.Image) -> None:
        R = self.REFERENCE
        shadow = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        d = ImageDraw.Draw(shadow)
        d.ellipse([R * 0.20, R * 0.90, R * 0.80, R * 1.0],
                  fill=(0, 0, 0, 110))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=14))
        _blend(img, shadow)

    def _draw_antenna(self, img: Image.Image) -> None:
        """A little stalk with a rounded orange bulb on top."""
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)
        # Stalk (thin line from top of body to bulb)
        stalk_top_y = R * 0.06
        stalk_bot_y = R * 0.20  # meets body edge
        stalk_x = R * 0.50
        d.line([(stalk_x, stalk_bot_y), (stalk_x, stalk_top_y + R * 0.03)],
               fill=p["antenna_st"], width=int(R * 0.018))
        # Bulb -- rounded pill/oval on top
        bulb_w = R * 0.09
        bulb_h = R * 0.06
        d.rounded_rectangle(
            [stalk_x - bulb_w / 2, stalk_top_y - bulb_h / 2,
             stalk_x + bulb_w / 2, stalk_top_y + bulb_h / 2],
            radius=int(R * 0.025),
            fill=p["antenna"],
        )

    def _draw_body(self, img: Image.Image) -> None:
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)
        # Base rounded square
        d.rounded_rectangle(self.body_box, radius=self.body_radius,
                            fill=p["body"])

        # Body mask (for confining highlights/shading to body shape)
        body_mask = Image.new("L", (R, R), 0)
        md = ImageDraw.Draw(body_mask)
        md.rounded_rectangle(self.body_box, radius=self.body_radius, fill=255)

        # Soft top-left highlight
        hi = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hi)
        hd.rounded_rectangle(
            [R * 0.14, R * 0.24, R * 0.55, R * 0.50],
            radius=int(R * 0.14),
            fill=p["body_hi"],
        )
        hi = hi.filter(ImageFilter.GaussianBlur(radius=26))
        hi_masked = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        hi_masked.paste(hi, (0, 0), body_mask)
        _blend(img, hi_masked)

        # Subtle bottom shading
        sh = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        sd.rounded_rectangle(
            [R * 0.18, R * 0.72, R * 0.82, R * 0.94],
            radius=int(R * 0.12),
            fill=(0, 0, 0, 50),
        )
        sh = sh.filter(ImageFilter.GaussianBlur(radius=30))
        sh_masked = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        sh_masked.paste(sh, (0, 0), body_mask)
        _blend(img, sh_masked)

    def _draw_arms(self, img: Image.Image, expression: Expression,
                   point_dir: PointDir) -> None:
        """Little stubby arms tucked to the sides. Extends outward on the
        requested side when 'pointing'."""
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)
        arm_w = int(R * 0.05)

        # Left arm
        if expression == "pointing" and point_dir == "left":
            d.line([(R * 0.12, R * 0.58), (R * 0.00, R * 0.55)],
                   fill=p["body_dark"], width=arm_w)
            d.ellipse([R * -0.04, R * 0.51, R * 0.06, R * 0.61],
                      fill=p["body_dark"])
        else:
            d.rounded_rectangle(
                [R * 0.06, R * 0.62, R * 0.14, R * 0.72],
                radius=int(R * 0.03),
                fill=p["body_dark"],
            )

        # Right arm
        if expression == "pointing" and point_dir == "right":
            d.line([(R * 0.88, R * 0.58), (R * 1.00, R * 0.55)],
                   fill=p["body_dark"], width=arm_w)
            d.ellipse([R * 0.94, R * 0.51, R * 1.04, R * 0.61],
                      fill=p["body_dark"])
        else:
            d.rounded_rectangle(
                [R * 0.86, R * 0.62, R * 0.94, R * 0.72],
                radius=int(R * 0.03),
                fill=p["body_dark"],
            )

    def _draw_cheeks(self, img: Image.Image, intensity: float) -> None:
        if intensity <= 0:
            return
        R = self.REFERENCE
        p = self.pal
        cheeks = Image.new("RGBA", (R, R), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cheeks)
        r, g, b, a = p["cheek"]
        col = (r, g, b, int(a * min(1.0, intensity)))
        # Muted orange ovals -- flatter and wider than round dots
        cd.ellipse([R * 0.15, R * 0.62, R * 0.32, R * 0.70], fill=col)
        cd.ellipse([R * 0.68, R * 0.62, R * 0.85, R * 0.70], fill=col)
        cheeks = cheeks.filter(ImageFilter.GaussianBlur(radius=3))
        _blend(img, cheeks)

    def _draw_nose(self, img: Image.Image) -> None:
        """Constant one-line vertical nose between the eyes."""
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)
        cx = R * 0.50
        top_y = R * 0.56
        bot_y = R * 0.63
        d.line([(cx, top_y), (cx, bot_y)],
               fill=p["features"], width=int(R * 0.014))

    def _draw_eyes(self, img: Image.Image, style: str,
                   glance: tuple[float, float] = (0.0, 0.0)) -> None:
        """Eyes are large solid dark ovals (per reference). Style controls
        the shape: open (default), wide, happy_arc, squint_l/r, closed,
        looking (with glance offset in [-1..1]).
        """
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)

        # Eye centers -- slightly higher & wider apart than a round face
        elx, ely = R * 0.34, R * 0.50
        erx, ery = R * 0.66, R * 0.50

        def draw_oval_eye(cx, cy, rx=R * 0.055, ry=R * 0.085,
                          gx=0.0, gy=0.0):
            # Solid dark oval (no white sclera -- matches the reference).
            # Slight glance shifts the oval a couple of px.
            ox = cx + gx * R * 0.012
            oy = cy + gy * R * 0.012
            d.ellipse([ox - rx, oy - ry, ox + rx, oy + ry],
                      fill=p["eye"])
            # Tiny highlight in top-right for a bit of life
            hx = ox + rx * 0.30
            hy = oy - ry * 0.45
            hr = rx * 0.28
            d.ellipse([hx - hr, hy - hr, hx + hr, hy + hr],
                      fill=(255, 255, 255, 220))

        def draw_wide_eye(cx, cy):
            draw_oval_eye(cx, cy, rx=R * 0.068, ry=R * 0.100)

        def draw_happy_arc(cx, cy):
            # Closed smiling eye -- upward arc
            aw = R * 0.075
            ah = R * 0.055
            d.arc([cx - aw, cy - ah, cx + aw, cy + ah],
                  start=195, end=345, fill=p["eye"], width=int(R * 0.020))

        def draw_squint(cx, cy):
            # Thin horizontal
            aw = R * 0.06
            d.line([(cx - aw, cy), (cx + aw, cy)],
                   fill=p["eye"], width=int(R * 0.020))

        def draw_closed(cx, cy):
            # Blink arc
            aw = R * 0.065
            ah = R * 0.02
            d.arc([cx - aw, cy - ah, cx + aw, cy + ah],
                  start=180, end=360, fill=p["eye"], width=int(R * 0.020))

        if style == "closed":
            draw_closed(elx, ely); draw_closed(erx, ery)
        elif style == "happy_arc":
            draw_happy_arc(elx, ely); draw_happy_arc(erx, ery)
        elif style == "wide":
            draw_wide_eye(elx, ely); draw_wide_eye(erx, ery)
        elif style == "squint_l":
            draw_squint(elx, ely)
            draw_oval_eye(erx, ery, gx=0.6, gy=-0.4)
        elif style == "squint_r":
            draw_oval_eye(elx, ely, gx=-0.6, gy=-0.4)
            draw_squint(erx, ery)
        elif style == "looking":
            draw_oval_eye(elx, ely, gx=glance[0], gy=glance[1])
            draw_oval_eye(erx, ery, gx=glance[0], gy=glance[1])
        else:  # "open"
            draw_oval_eye(elx, ely); draw_oval_eye(erx, ery)

    def _draw_eyebrows(self, img: Image.Image, style: str) -> None:
        if style == "none":
            return
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)
        elx, erx = R * 0.34, R * 0.66
        y = R * 0.36
        w = R * 0.075
        stroke = int(R * 0.018)
        if style == "raised_both":
            d.arc([elx - w, y - R * 0.05, elx + w, y + R * 0.02],
                  start=200, end=340, fill=p["features"], width=stroke)
            d.arc([erx - w, y - R * 0.05, erx + w, y + R * 0.02],
                  start=200, end=340, fill=p["features"], width=stroke)
        elif style == "raised_right":
            d.line([(elx - w * 0.8, y + R * 0.01),
                    (elx + w * 0.8, y + R * 0.01)],
                   fill=p["features"], width=stroke)
            d.arc([erx - w, y - R * 0.07, erx + w, y + R * 0.01],
                  start=200, end=340, fill=p["features"], width=stroke)
        elif style == "raised_left":
            d.arc([elx - w, y - R * 0.07, elx + w, y + R * 0.01],
                  start=200, end=340, fill=p["features"], width=stroke)
            d.line([(erx - w * 0.8, y + R * 0.01),
                    (erx + w * 0.8, y + R * 0.01)],
                   fill=p["features"], width=stroke)

    def _draw_mouth(self, img: Image.Image, shape: str) -> None:
        """Mouth sits just below the nose."""
        R = self.REFERENCE
        p = self.pal
        d = ImageDraw.Draw(img)
        cx, cy = R * 0.50, R * 0.72
        col = p["features"]
        stroke = int(R * 0.018)

        if shape == "closed":
            w = R * 0.05
            d.line([(cx - w, cy), (cx + w, cy)],
                   fill=col, width=stroke)
        elif shape == "smile":
            w = R * 0.06
            h = R * 0.03
            d.arc([cx - w, cy - h, cx + w, cy + h],
                  start=20, end=160, fill=col, width=stroke)
        elif shape == "big_smile":
            w = R * 0.09
            h = R * 0.075
            d.chord([cx - w, cy - h * 0.3, cx + w, cy + h * 1.5],
                    start=0, end=180, fill=col, outline=col)
            # Tongue
            d.chord([cx - w * 0.55, cy + h * 0.20,
                     cx + w * 0.55, cy + h * 1.45],
                    start=0, end=180, fill=p["tongue"], outline=p["tongue"])
        elif shape == "flat":
            w = R * 0.045
            d.line([(cx - w, cy), (cx + w, cy)],
                   fill=col, width=stroke)
        elif shape == "o_small":
            r = R * 0.020
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        elif shape == "small":
            rx, ry = R * 0.024, R * 0.018
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
        elif shape == "medium":
            rx, ry = R * 0.040, R * 0.032
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
        elif shape == "wide":
            rx, ry = R * 0.060, R * 0.045
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
            # Tongue peek
            d.chord([cx - rx * 0.5, cy + ry * 0.05,
                     cx + rx * 0.5, cy + ry * 1.2],
                    start=0, end=180, fill=p["tongue"], outline=p["tongue"])
        else:
            # fallback: smile
            w = R * 0.06
            h = R * 0.03
            d.arc([cx - w, cy - h, cx + w, cy + h],
                  start=20, end=160, fill=col, width=stroke)

    def _draw_extras(self, img: Image.Image, expression: Expression,
                     t: float) -> None:
        R = self.REFERENCE
        p = self.pal
        if expression == "thinking":
            # "..." dots to the upper right
            base_x = R * 0.78
            base_y = R * 0.14
            for i in range(3):
                phase = (t * 2.0 + i * 0.33) % 1.0
                alpha_mult = 0.4 + 0.6 * math.sin(phase * math.pi)
                r_ = R * 0.022
                x = base_x + i * R * 0.055
                dot = Image.new("RGBA", (R, R), (0, 0, 0, 0))
                dd = ImageDraw.Draw(dot)
                col = (*p["extras"][:3], int(255 * alpha_mult))
                dd.ellipse([x - r_, base_y - r_, x + r_, base_y + r_],
                           fill=col)
                _blend(img, dot)
        elif expression == "surprised":
            # "!" above head near antenna
            x = R * 0.30
            y = R * 0.08
            d = ImageDraw.Draw(img)
            d.rectangle([x - R * 0.013, y, x + R * 0.013, y + R * 0.06],
                        fill=p["extras"])
            d.ellipse([x - R * 0.016, y + R * 0.078,
                       x + R * 0.016, y + R * 0.108],
                      fill=p["extras"])

    # ---------- expression composition ----------

    def _params_for(self, expression: Expression, mouth_shape: str,
                    t: float, point_dir: PointDir,
                    blinking: bool) -> dict:
        eyes = "open"
        brows = "none"
        mouth = "smile"
        cheeks = 0.6
        glance = (0.0, 0.0)

        if expression == "idle":
            eyes = "closed" if blinking else "open"
            mouth = "smile"
            cheeks = 0.65
        elif expression == "talking":
            eyes = "closed" if blinking else "open"
            if mouth_shape == "auto":
                idx = int(t * 7) % 4
                mouth = ["closed", "small", "medium", "wide"][idx]
            else:
                mouth = mouth_shape
            cheeks = 0.7
        elif expression == "happy":
            eyes = "happy_arc"
            mouth = "big_smile"
            cheeks = 1.0
        elif expression == "thinking":
            eyes = "squint_r"
            brows = "raised_right"
            mouth = "flat"
            cheeks = 0.4
        elif expression == "surprised":
            eyes = "wide"
            brows = "raised_both"
            mouth = "o_small"
            cheeks = 0.45
        elif expression == "pointing":
            eyes = "closed" if blinking else "looking"
            glance = (0.6 if point_dir == "right" else -0.6, 0.1)
            mouth = "smile"
            cheeks = 0.7

        return {"eyes": eyes, "brows": brows, "mouth": mouth,
                "cheeks": cheeks, "glance": glance}

    # ---------- public API ----------

    def frame(self, expression: Expression = "idle",
              mouth_shape: MouthShape = "auto",
              t: float = 0.0,
              point_direction: PointDir = "right",
              blinking: bool = False) -> Image.Image:
        """Return an RGBA image of the character at `self.size` height."""
        if expression == "talking" and mouth_shape == "auto":
            idx = int(t * 7) % 4
            resolved_mouth = ["closed", "small", "medium", "wide"][idx]
        else:
            resolved_mouth = mouth_shape
        # Include a coarse t-bucket for animated extras (thinking dots).
        t_bucket = int(t * 6) if expression == "thinking" else 0
        key = (expression, resolved_mouth, blinking, point_direction, t_bucket)
        if key in self._out_cache:
            return self._out_cache[key]

        R = self.REFERENCE
        img = Image.new("RGBA", (R, R), (0, 0, 0, 0))

        params = self._params_for(expression, resolved_mouth, t,
                                  point_direction, blinking)
        self._draw_shadow(img)
        self._draw_antenna(img)
        self._draw_body(img)
        self._draw_arms(img, expression, point_direction)
        self._draw_cheeks(img, params["cheeks"])
        self._draw_nose(img)
        self._draw_eyes(img, params["eyes"], glance=params["glance"])
        self._draw_eyebrows(img, params["brows"])
        self._draw_mouth(img, params["mouth"])
        self._draw_extras(img, expression, t)

        out_w = self.size
        out_h = self.size
        out = img.resize((out_w, out_h), Image.LANCZOS)
        self._out_cache[key] = out
        return out

    def save_still(self, path: str | Path, expression: Expression = "idle",
                   size: int | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if size and size != self.size:
            self.size = size
            self._out_cache.clear()
        self.frame(expression).save(path, "PNG")
        return path


# --------------------- blink helper ---------------------

class BlinkScheduler:
    """Decides whether the character is blinking at time `t`.

    Blinks last ~100ms. Interval is randomised between min_s..max_s,
    deterministic per instance.
    """
    def __init__(self, seed: int = 1234,
                 min_s: float = 3.0, max_s: float = 5.5,
                 blink_duration_s: float = 0.10):
        self.rng = random.Random(seed)
        self.min_s, self.max_s = min_s, max_s
        self.blink_duration_s = blink_duration_s
        self._schedule: list[tuple[float, float]] = []
        self._built_until = 0.0

    def _extend(self, until_t: float) -> None:
        t = self._built_until
        while t < until_t + 1.0:
            gap = self.rng.uniform(self.min_s, self.max_s)
            start = t + gap
            end = start + self.blink_duration_s
            self._schedule.append((start, end))
            t = end
        self._built_until = t

    def is_blinking(self, t: float) -> bool:
        self._extend(t)
        for s, e in self._schedule:
            if s <= t <= e:
                return True
            if s > t:
                return False
        return False


# --------------------- back-compat helper ---------------------

def make_default_mascot(path, size: int = 512):
    """Kept for backward compatibility with older make_mascot import."""
    return Character(size=size).save_still(path, expression="idle")


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("assets/mascot.png")
    p = Character(size=512).save_still(out, expression="idle")
    print(f"wrote {p}")
    prev_dir = out.parent / "previews"
    prev_dir.mkdir(exist_ok=True)
    for expr in ["idle", "talking", "happy", "thinking",
                 "surprised", "pointing"]:
        Character(size=512).save_still(prev_dir / f"{expr}.png",
                                       expression=expr)
    print(f"wrote previews to {prev_dir}")
