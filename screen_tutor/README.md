# screen_tutor

Records your screen and post-processes it into a polished tutorial video with:
- **A friendly character** that pops up with a **tooltip bubble** containing
  dynamic per-event text (bubble auto-sizes, tail points at the anchor).
- **Automatic zoom-in / zoom-out** driven by mouse dwell, clicks, tooltip
  events, and explicit focus cues.

The pipeline is two stages: **record** (fast, dumb screen capture + event log)
then **render** (compose zoom + overlays into the final MP4). This is more
reliable than trying to render everything live.

---

## Install

```bash
cd screen_tutor
python3 -m pip install -r requirements.txt
# ffmpeg on PATH is recommended for a browser-friendly final encode.
# macOS:  brew install ffmpeg
```

macOS users must grant **Screen Recording** and **Input Monitoring**
permission to the Terminal / IDE the first time you run `record`.

---

## Quickstart

### 1. Try the pipeline with zero permissions (demo mode)

Synthesizes a fake desktop capture and runs the full compositor. Great
smoke test — no screen recording, no permissions.

```bash
python3 -m screen_tutor.main demo --out sessions/demo --final demo.mp4
open demo.mp4
```

### 2. Record + render your own screen

**Option A — one-shot:**
```bash
python3 -m screen_tutor.main all \
    --out sessions/s1 --final s1.mp4 --duration 30 \
    --script screen_tutor/example_script.json
```

**Option B — two steps (so you can edit `events.json` between them):**
```bash
python3 -m screen_tutor.main record --out sessions/s1 --duration 30 \
    --script screen_tutor/example_script.json
# (optionally hand-edit sessions/s1/events.json to add/tweak tooltip text)
python3 -m screen_tutor.main render --session sessions/s1 --out s1.mp4
```

While recording, these hotkeys are live:

| Key | Action |
|---|---|
| `F8` | Prompt (in the terminal) for tooltip text at the current cursor position |
| `F9` | Add a "focus here" cue → the renderer zooms in |
| `ESC` | Stop recording early |

---

## Tooltip script format (`--script`)

A JSON array of pre-scheduled events. `t` is seconds from record start.

```json
[
  {"type": "tooltip", "t": 2.5, "x": 640, "y": 400,
   "text": "Welcome! Let me show you around.", "duration": 3.0},
  {"type": "tooltip", "t": 8.0, "x": 900, "y": 300,
   "text": "Click Settings to customize.", "duration": 3.5},
  {"type": "focus",   "t": 14.0, "x": 400, "y": 500, "duration": 2.0}
]
```

You can also hand-write / edit `sessions/<name>/events.json` after
recording; the renderer reads it fresh.

---

## How zoom is decided

Priority (higher wins where windows overlap):

1. **Tooltip** — zoom to the tooltip anchor from ~0.2s before it appears
   through its duration (`ZOOM_ON_TOOLTIP = 1.55`).
2. **Explicit `focus` event** — zoom on the given point.
3. **Click** — quick punch zoom (~0.6s hold).
4. **Mouse dwell** — if the cursor stays inside a 90px radius for >1.5s,
   zoom in gently on that region.

Between waypoints the zoom `(cx, cy, scale)` is eased with a cubic
in-out curve, so motion feels natural — no snapping. Tunables live
in `screen_tutor/config.py`.

---

## Project layout

```
screen_tutor/
├── main.py            # CLI: record | render | all | demo
├── recorder.py        # screen capture + event log
├── overlay.py         # character + integrated tooltip/tail rendering
├── zoom.py            # zoom planner + per-frame transform
├── compose.py         # final compositor + ffmpeg re-encode
├── make_mascot.py     # generates the default mascot if none supplied
├── config.py          # all tunables in one place
├── example_script.json
└── assets/mascot.png  # auto-generated on first render
```

---

## Custom mascot

Drop any transparent-PNG character in and pass it:

```bash
python3 -m screen_tutor.main render --session sessions/s1 \
    --character path/to/your_mascot.png --out s1.mp4
```

It will be resized to `CHARACTER_SIZE` px tall (default 160).

---

## Tips for a good result

- Keep individual tooltips under ~120 characters — the bubble wraps at
  `TOOLTIP_MAX_WIDTH` (380px).
- Anchor tooltips **at** the UI element you're describing; the tail
  will point at it and the zoom will center on it.
- Prefer scripting the important beats in the `--script` file for
  predictability. Fall back to `F8` for anything spontaneous.
- The recorder writes an `mp4v` intermediate for speed; the final
  ffmpeg pass gives you H.264 + yuv420p + `+faststart` for anything
  web-embed friendly.
