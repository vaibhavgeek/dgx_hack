# url_agent — URL-to-tutorial-video with viewport walk

Opens a URL in your OS default browser (so your existing logins Just
Work), records the screen while walking the page **viewport-by-viewport**
top-to-bottom, and renders a short tutorial video with zoom + tooltip
overlays via `screen_tutor`.

Tooltip text is **not** generated for you. You supply it (see [tooltip
seam](#tooltip-seam) below). This is the deliberate seam: `url_agent`
handles the mechanical part (browser control, scroll timing, screen
capture, mp4 composition); your logic decides what each viewport says.

The final video is always at least **5 seconds**; go longer with
`--duration`.

---

## Install

```bash
pip install -r screen_tutor/requirements.txt
pip install -r url_agent/requirements.txt
```

macOS: grant **Screen Recording** and **Accessibility** to the
process that will run this command (your terminal, IDE, or opencode).
The tool preflights this on startup and, if permission is missing,
opens the Accessibility settings pane, reveals the binary in Finder,
and copies its path to the clipboard for one-click grant.

---

## Quickstart

```bash
python3 -m url_agent.main open \
    --url https://news.ycombinator.com \
    --duration 10 \
    --n-viewports 6 \
    --tooltips my_tooltips.json \
    --out sessions/hn \
    --final hn.mp4
```

Where `my_tooltips.json`:

```json
[
  "welcome — this is the front page",
  "the top stories live here",
  "",
  "past that fold, the older stuff",
  "footer links + about"
]
```

Index `i` in that list = viewport `i`. Viewport 0 is the top of the
page before any PageDown fires; viewport N is after the Nth PageDown.
Empty string / `null` = no tooltip for that viewport (the frame just
holds).

---

## Pipeline

1. **Preflight** — verify macOS Accessibility permission. Fails fast
   with a one-click remediation if missing.
2. **Open** the URL via the OS default browser, activate its window,
   click into the page body (so `PageDown` targets the page, not the
   URL bar), press `Home` to guarantee we start at the top.
3. **Record + walk** — start `screen_tutor`'s recorder AND a background
   `ViewportWalker` at the same t0. The walker fires `PageDown` on a
   schedule chosen so `--n-viewports - 1` scrolls fit in `--duration`
   seconds with a comfortable initial dwell and tail hold.
4. **Plan events** — after recording, use the walker's real fire-time
   log to produce a `script.json` with one `focus` (+ optional
   `tooltip`) per viewport landing.
5. **Compose** — `screen_tutor.compose` renders the mascot, zooms into
   each viewport center, and animates tooltip typewriter reveals.

---

## Tooltip seam

The seam between `url_agent` and your tooltip-generation logic is the
`screen_tutor` event schema. There are three ways to inject text.

### A. `--tooltips` JSON list (simplest)

```bash
python3 -m url_agent.main open --url ... --tooltips tooltips.json
```

Contents: a JSON list of strings, indexed by viewport number.

```json
["top", "hero section", "", "features", null, "footer"]
```

- Index `0` = top-of-page (before any PageDown).
- Index `N` = viewport shown after the Nth PageDown.
- `""` or `null` = no tooltip that viewport.
- Extra entries beyond viewports actually walked are ignored.
- Missing entries default to no tooltip.

### B. Post-hoc edit of `script.json`

Every run writes `<out>/script.json` with the planned events. Edit any
`tooltip.text` field, then re-render with `screen_tutor` directly:

```bash
python3 -m screen_tutor.main render \
    --session sessions/hn \
    --script sessions/hn/script.json \
    --final hn.mp4
```

### C. Call `planner.build_events()` from your own code

```python
from url_agent import planner

events = planner.build_events(
    width=1920, height=1080, fps=30, duration=12.0,
    beats=[1.2, 3.0, 4.9, 6.8],           # PageDown fire times
    tooltips_by_index=["intro", "", "pricing", "features", "footer"],
    tooltip_hold_s=2.4,   # optional
    focus_hold_s=1.6,     # optional
)
```

Returns a list of events ready for `screen_tutor.compose`.

### Event schema (the actual seam)

```json
{"type": "meta",    "t": 0.0, "width": 1920, "height": 1080, "fps": 30}
{"type": "focus",   "t": 1.5, "x": 960, "y": 540, "duration": 1.6}
{"type": "tooltip", "t": 1.7, "x": 960, "y": 540,
 "text": "your text here", "duration": 2.4}
```

Coordinates are in the video's pixel space (matches `raw.mp4`). We
always focus on the viewport center — if you want off-center focus,
edit the `x, y` in `script.json` before rendering.

---

## CLI flags

| flag | default | purpose |
|---|---|---|
| `--url` | required | page to record |
| `--duration` | `10` | video length, seconds (min 5) |
| `--out` | `sessions/url_agent` | session directory |
| `--final` | `url_agent.mp4` | final MP4 path |
| `--n-viewports` | `6` | viewports to walk (viewport 0 + N-1 PageDowns) |
| `--tooltips` | none | JSON list of tooltip strings per viewport |
| `--page-load-wait` | `2.5` | seconds after opening URL before recording |
| `--character` | auto | mascot PNG for the compositor |

---

## Session artifacts

```
sessions/whatever/
├── raw.mp4         # unprocessed screen capture (full recording)
├── events.json     # merged events (planned + recorded mouse/click)
└── script.json     # planned events only (the tooltip-editing seam)
```

Edit `script.json` and re-render if you want to iterate on tooltips
without re-recording. The `raw.mp4` capture is reusable.

---

## Known caveats

- **Focus stealing** — the walker sends real `PageDown` keystrokes to
  whatever window is frontmost. We activate the detected browser
  before recording; keep it foregrounded during the take.
- **Retina displays** — `mss` returns backing pixels. Coordinates in
  `script.json` are in those backing pixels, matching `raw.mp4`, so
  zoom lines up correctly.
- **Non-scrollable pages** — if the page is shorter than one viewport,
  PageDowns are no-ops and every viewport landing is just the same
  content. Tooltips still fire on schedule.
- **Login walls / cookie banners** — dismiss them before running, or
  aim at a URL past the wall.
