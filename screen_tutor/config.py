"""Global tunables for screen_tutor."""

# ---------- Capture ----------
FPS = 30
CAPTURE_MONITOR = 1  # 1 = primary, 0 = all monitors combined

# ---------- Character / tooltip ----------
CHARACTER_SIZE = 160          # px height of the mascot sprite
TOOLTIP_MAX_WIDTH = 380       # px, bubble wraps beyond this
TOOLTIP_PADDING = 18
TOOLTIP_FONT_SIZE = 22
TOOLTIP_BG = (255, 255, 255, 240)
TOOLTIP_FG = (28, 28, 32, 255)
TOOLTIP_BORDER = (60, 90, 200, 255)
TOOLTIP_BORDER_WIDTH = 3
TOOLTIP_RADIUS = 18
TOOLTIP_SHADOW = (0, 0, 0, 90)
TOOLTIP_ENTRY_SECONDS = 0.35  # slide/fade-in
TOOLTIP_EXIT_SECONDS = 0.25
TOOLTIP_BOB_AMPLITUDE = 6     # px vertical idle bob
TOOLTIP_BOB_HZ = 1.2

# ---------- Text reveal ----------
TOOLTIP_REVEAL_MODE = "char"      # "char" | "word" | "instant"
TOOLTIP_CHARS_PER_SEC = 32        # typewriter speed (char mode)
TOOLTIP_WORD_INTERVAL_S = 0.18    # per-word delay (word mode)

# ---------- Character (always on-screen) ----------
CHARACTER_ALWAYS_ON = True
CHARACTER_IDLE_CORNER = "bottom_right"   # where char parks between tooltips
CHARACTER_CORNER_MARGIN = 40             # px from edge
CHARACTER_MOVE_SECONDS = 0.55            # how long to glide between anchors
BLINK_MIN_S = 3.0
BLINK_MAX_S = 5.5
MOUTH_HZ = 7.0                            # mouth cycle rate while talking
SURPRISE_STINGER_S = 0.4                  # duration of surprised look at tooltip start
HAPPY_TAIL_S = 0.6                        # happy expression after tooltip ends

# ---------- Zoom ----------
ZOOM_MIN = 1.0
ZOOM_MAX = 1.9
ZOOM_DEFAULT = 1.0
ZOOM_ON_CLICK = 1.35
ZOOM_ON_TOOLTIP = 1.55
ZOOM_ON_DWELL = 1.25
DWELL_RADIUS_PX = 90          # mouse must stay inside this radius
DWELL_SECONDS = 1.5           # ...for this long to trigger zoom
FAST_MOTION_PX_PER_S = 1800   # above this speed -> zoom out
CLICK_ZOOM_HOLD_S = 0.6
TOOLTIP_ZOOM_LEAD_S = 0.2     # begin zooming in slightly before tooltip appears
ZOOM_LERP_ALPHA = 0.10        # per-frame smoothing (0..1); higher = snappier

# ---------- Encoding ----------
OUTPUT_CRF = 20
OUTPUT_PRESET = "medium"
OUTPUT_PIX_FMT = "yuv420p"
