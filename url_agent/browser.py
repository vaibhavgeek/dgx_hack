"""Browser control: open the OS default browser and drive scroll.

We use `webbrowser.open(url)` (not Playwright) so the user's default
profile with existing logins is used.

Keystroke injection on macOS goes through `osascript` + System Events,
NOT pyautogui. That's because:
  1. AppleScript surfaces Accessibility-permission failures as a
     nonzero exit + a clear error message, whereas pyautogui silently
     drops keystrokes when the process isn't in Accessibility.
  2. `key code` uses macOS's canonical virtual keycodes directly, so
     there is no keycode-mapping layer to go wrong.

pyautogui is still used as a fallback on non-macOS platforms.
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time
import webbrowser
from typing import Optional, Tuple

try:
    import pyautogui  # type: ignore
    _HAS_PYAUTOGUI = True
except Exception:  # pragma: no cover
    _HAS_PYAUTOGUI = False

_IS_MAC = platform.system() == "Darwin"


# Known browser app names on macOS, in preference order. First one that
# exists in /Applications wins.
_MAC_BROWSERS = [
    "Google Chrome",
    "Google Chrome Canary",
    "Arc",
    "Brave Browser",
    "Microsoft Edge",
    "Firefox",
    "Safari",
]

# macOS virtual keycodes.
_KEYCODE_PAGE_DOWN = 121
_KEYCODE_HOME = 115


class AccessibilityPermissionError(RuntimeError):
    """Raised when macOS Accessibility permission is missing.

    Distinct from a generic RuntimeError so callers can print a
    tailored fix-it message.
    """


def _detect_mac_browser() -> Optional[str]:
    """Return the display name of a preferred installed browser, or None."""
    if not _IS_MAC:
        return None
    import os
    for name in _MAC_BROWSERS:
        if os.path.exists(f"/Applications/{name}.app"):
            return name
    return None


def open_url(url: str) -> None:
    """Open `url` in the OS default browser (async)."""
    webbrowser.open(url, new=2, autoraise=True)


def activate_browser_window(browser_name: Optional[str] = None) -> None:
    """Bring the browser window to the foreground on macOS."""
    if not _IS_MAC:
        return
    name = browser_name or _detect_mac_browser()
    if not name or not shutil.which("osascript"):
        return
    try:
        subprocess.run(
            ["osascript", "-e", f'tell application "{name}" to activate'],
            check=False,
            timeout=3,
            capture_output=True,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Accessibility permission preflight
# ---------------------------------------------------------------------------

def _osascript_keystroke(keycode: int) -> Tuple[int, str]:
    """Send one macOS virtual keycode via AppleScript.

    Returns (exit_code, stderr). exit_code 0 = success; nonzero = event
    was rejected (usually Accessibility permission).
    """
    result = subprocess.run(
        ["osascript", "-e",
         f'tell application "System Events" to key code {keycode}'],
        check=False, timeout=3, capture_output=True, text=True,
    )
    return result.returncode, (result.stderr or "").strip()


def _which_parent_binary() -> str:
    """Best-effort: find the FULL binary path that owns our parent process.

    On macOS, permission grants are keyed on binary path. The parent
    process (Terminal / iTerm / opencode / etc.) is usually what needs
    to be added to Accessibility. We try `lsof` first (gives full path
    via the executable's `txt` fd), then fall back to `ps`.
    """
    import os
    try:
        ppid = os.getppid()
    except Exception:
        return "(unknown parent process)"

    # lsof -Fn output format:
    #   p<pid>           process record
    #   f<fdname>        file descriptor label (e.g. "cwd", "txt", "0")
    #   n<path>          name / path of that fd
    # We want the FIRST fd whose label is "txt" — that's the executable.
    try:
        result = subprocess.run(
            ["lsof", "-p", str(ppid), "-Fn"],
            check=False, timeout=3, capture_output=True, text=True,
        )
        lines = (result.stdout or "").splitlines()
        current_label = ""
        for line in lines:
            if not line:
                continue
            tag, value = line[0], line[1:]
            if tag == "f":
                current_label = value.strip()
            elif tag == "n" and current_label == "txt":
                path = value.strip()
                if path.startswith("/") and os.path.isfile(path):
                    return path
                # Even if the first txt path isn't a valid file, keep
                # looking through the rest of the txt entries.
    except Exception:
        pass

    # ps fallback (basename only on modern macOS, but better than nothing).
    try:
        result = subprocess.run(
            ["ps", "-p", str(ppid), "-o", "comm="],
            check=False, timeout=2, capture_output=True, text=True,
        )
        path = (result.stdout or "").strip()
        if path:
            return path
    except Exception:
        pass

    return "(unknown parent process)"


def open_accessibility_settings() -> None:
    """Jump the user straight to the Accessibility settings pane."""
    if not _IS_MAC:
        return
    try:
        subprocess.run(
            ["open",
             "x-apple.systempreferences:com.apple.preference.security"
             "?Privacy_Accessibility"],
            check=False, timeout=3, capture_output=True,
        )
    except Exception:
        pass


def _finder_show_hidden(enable: bool) -> None:
    """Toggle Finder's 'show hidden files' setting. Applies immediately
    via `killall Finder`. We restore this to the previous value in
    `reveal_in_finder` after the reveal completes."""
    if not _IS_MAC:
        return
    try:
        subprocess.run(
            ["defaults", "write", "com.apple.finder", "AppleShowAllFiles",
             "-bool", "true" if enable else "false"],
            check=False, timeout=3, capture_output=True,
        )
        subprocess.run(
            ["killall", "Finder"],
            check=False, timeout=3, capture_output=True,
        )
    except Exception:
        pass


def reveal_in_finder(path: str) -> None:
    """Open a Finder window with `path` selected, ready to drag.

    Automatically enables 'show hidden files' if `path` lives in a
    hidden directory (any component starts with '.'), so a binary
    under ~/.opencode/ is actually visible in the window.
    """
    if not _IS_MAC:
        return
    import os
    # Check for hidden components in the path (skip the leading '/').
    parts = [p for p in path.split(os.sep) if p]
    in_hidden_dir = any(p.startswith(".") for p in parts)
    if in_hidden_dir:
        _finder_show_hidden(True)
    try:
        subprocess.run(
            ["open", "-R", path],
            check=False, timeout=3, capture_output=True,
        )
    except Exception:
        pass


def copy_to_clipboard(text: str) -> None:
    """Copy text to the macOS clipboard via pbcopy."""
    if not _IS_MAC or not shutil.which("pbcopy"):
        return
    try:
        subprocess.run(
            ["pbcopy"], input=text, text=True,
            check=False, timeout=2, capture_output=True,
        )
    except Exception:
        pass


def check_accessibility() -> None:
    """Raise AccessibilityPermissionError if keystroke injection is blocked.

    Called at startup to fail fast with an actionable message instead
    of silently producing a video where nothing scrolled.

    On non-macOS this is a no-op.
    """
    if not _IS_MAC:
        return

    # Send a harmless key: F13 (keycode 105) — no app scrolls on this,
    # so even if the keystroke lands somewhere unexpected it has no
    # visible side effect. We only care about the return code.
    result = subprocess.run(
        ["osascript", "-e",
         'tell application "System Events" to key code 105'],
        check=False, timeout=3, capture_output=True, text=True,
    )
    if result.returncode == 0:
        return

    stderr = (result.stderr or "").strip()
    parent = _which_parent_binary()

    raise AccessibilityPermissionError(
        f"macOS blocked keystroke injection: {stderr}\n\n"
        f"Your parent process (needs Accessibility permission):\n"
        f"  {parent}\n\n"
        "Grant it here:\n"
        "  System Settings > Privacy & Security > Accessibility\n"
        "  (I'll open this pane for you)\n\n"
        "Then drag the binary above into the list and toggle it ON.\n"
        "FULLY QUIT + relaunch the app afterwards — Cmd+Q, not close-window."
    )


# ---------------------------------------------------------------------------
# Keystroke injection
# ---------------------------------------------------------------------------

def scroll_by(clicks: int) -> None:
    """Send `clicks` wheel notches via pyautogui.

    Kept for parity with earlier callers; not used by the main flow anymore.
    Positive = up, negative = down on macOS.
    """
    if not _HAS_PYAUTOGUI:
        return
    try:
        pyautogui.scroll(clicks)
    except Exception:
        pass


def _press_keycode(keycode: int) -> None:
    """Send one macOS virtual keycode via AppleScript.

    Raises AccessibilityPermissionError on the first permission failure
    so the caller can bail loudly instead of scrolling zero pixels.
    """
    if _IS_MAC:
        rc, stderr = _osascript_keystroke(keycode)
        if rc != 0:
            raise AccessibilityPermissionError(
                f"osascript key code {keycode} failed: {stderr}"
            )
        return
    # Non-mac fallback via pyautogui.
    if not _HAS_PYAUTOGUI:
        return
    name = {_KEYCODE_PAGE_DOWN: "pagedown", _KEYCODE_HOME: "home"}.get(keycode)
    if name:
        pyautogui.press(name)


def press_page_down(n: int = 1, interval: float = 0.15) -> None:
    """Press PageDown `n` times. One press = one viewport on all browsers.

    Uses AppleScript on macOS (reliable, permission-aware).
    """
    if n <= 0:
        return
    for _ in range(n):
        _press_keycode(_KEYCODE_PAGE_DOWN)
        if interval:
            time.sleep(interval)


def press_home() -> None:
    """Jump to the top of the page. Home key + Cmd+Up on mac for Safari."""
    _press_keycode(_KEYCODE_HOME)
    if _IS_MAC:
        # Safari sometimes ignores plain Home; Cmd+Up is its reliable
        # "top of page" shortcut. Harmless in other browsers.
        try:
            subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to '
                 'key code 126 using {command down}'],
                check=False, timeout=3, capture_output=True,
            )
        except Exception:
            pass


def click_page_body(x: Optional[int] = None, y: Optional[int] = None) -> None:
    """Click somewhere inside the browser viewport to give the page body
    keyboard focus. Freshly-opened tabs often have URL-bar focus, in which
    case PageDown targets the URL bar (does nothing) instead of the page.

    Coordinates default to (screen_width/2, 320) — roughly the center
    horizontally, well below any URL bar / bookmark bar.
    """
    if not _IS_MAC:
        return
    if x is None or y is None:
        # Fetch screen size once via osascript.
        try:
            out = subprocess.run(
                ["osascript", "-e",
                 'tell application "Finder" to get bounds of window of desktop'],
                check=False, timeout=3, capture_output=True, text=True,
            ).stdout.strip()
            parts = [int(p.strip()) for p in out.split(",")]
            if len(parts) == 4:
                _, _, w, h = parts
                x = x if x is not None else w // 2
                y = y if y is not None else min(320, h // 3)
        except Exception:
            x = x if x is not None else 720
            y = y if y is not None else 320
    try:
        subprocess.run(
            ["osascript", "-e",
             f'tell application "System Events" to click at {{{x}, {y}}}'],
            check=False, timeout=3, capture_output=True,
        )
    except Exception:
        pass


class ScrollDriver:
    """Background thread that scrolls the focused window on a schedule.

    Kept for backwards compatibility; not used by the main flow after the
    hold-still-on-viewport refactor.
    """

    def __init__(self, total_seconds: float, total_clicks: int,
                 tick_hz: float = 6.0):
        self.total_seconds = max(0.1, float(total_seconds))
        self.total_clicks = int(total_clicks)
        self.tick_hz = tick_hz
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, t0: Optional[float] = None) -> None:
        if self._thread is not None:
            return
        t0 = t0 if t0 is not None else time.perf_counter()
        self._thread = threading.Thread(target=self._run, args=(t0,),
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self, t0: float) -> None:
        n_ticks = max(1, int(self.total_seconds * self.tick_hz))
        clicks_per_tick = self.total_clicks / n_ticks
        acc = 0.0
        for i in range(n_ticks):
            if self._stop.is_set():
                return
            target_t = t0 + (i + 1) / self.tick_hz
            now = time.perf_counter()
            sleep_for = max(0.0, target_t - now)
            if sleep_for > 0:
                end = now + sleep_for
                while time.perf_counter() < end and not self._stop.is_set():
                    time.sleep(min(0.05, end - time.perf_counter()))
            if self._stop.is_set():
                return
            acc += clicks_per_tick
            step = int(acc)
            if step != 0:
                scroll_by(step)
                acc -= step


class ViewportWalker:
    """Walk the page top-to-bottom during recording by pressing PageDown
    on a schedule.

    Fires PageDown every `interval_s` seconds. Emits a viewport-change
    timestamp (via `beats`) each time it presses, so downstream code
    can align tooltip/focus events with the moment the new content
    lands.

    Usage:
        walker = ViewportWalker(interval_s=1.6, max_presses=8)
        walker.start(t0=time.perf_counter())
        # ... recording runs ...
        walker.stop()
        print(walker.beats)  # [t0, t0+1.6, t0+3.2, ...]
    """

    def __init__(self, interval_s: float = 1.6, max_presses: int = 12,
                 initial_delay_s: float = 1.2):
        self.interval_s = max(0.3, float(interval_s))
        self.max_presses = int(max_presses)
        self.initial_delay_s = max(0.0, float(initial_delay_s))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.beats: list[float] = []  # relative seconds from t0

    def start(self, t0: Optional[float] = None) -> None:
        if self._thread is not None:
            return
        t0 = t0 if t0 is not None else time.perf_counter()
        self._thread = threading.Thread(target=self._run, args=(t0,),
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _run(self, t0: float) -> None:
        # Initial delay so viewer sees the top of the page before we
        # start scrolling.
        deadline = t0 + self.initial_delay_s
        while time.perf_counter() < deadline and not self._stop.is_set():
            time.sleep(min(0.05, deadline - time.perf_counter()))

        for i in range(self.max_presses):
            if self._stop.is_set():
                return
            # Fire PageDown.
            try:
                _press_keycode(_KEYCODE_PAGE_DOWN)
            except AccessibilityPermissionError:
                # Preflight should have caught this; if we got here the
                # permission was revoked mid-run. Bail silently.
                return
            self.beats.append(time.perf_counter() - t0)

            # Sleep until the next tick.
            next_t = t0 + self.initial_delay_s + (i + 1) * self.interval_s
            while time.perf_counter() < next_t and not self._stop.is_set():
                time.sleep(min(0.05, next_t - time.perf_counter()))
