"""Screen recorder + event logger.

Captures the primary monitor to a raw MP4 while logging mouse position,
clicks, and (via hotkey F8) user-injected tooltip cues to events.json.

The final composite (character, tooltip, zoom) is applied later by
compose.py -- this stage is intentionally dumb and fast.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import mss
import numpy as np
from pynput import keyboard, mouse

from . import config


class Recorder:
    def __init__(self, out_dir: Path, duration: Optional[float] = None,
                 tooltip_script: Optional[list[dict]] = None):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.duration = duration
        self.tooltip_script = list(tooltip_script or [])
        self.events: list[dict] = []
        self._events_lock = threading.Lock()
        self._start_ts: float = 0.0
        self._stop = threading.Event()
        self._mouse_pos = (0, 0)

    # ---------- helpers ----------
    def _t(self) -> float:
        return time.perf_counter() - self._start_ts

    def _log(self, event: dict) -> None:
        event["t"] = round(self._t(), 4)
        with self._events_lock:
            self.events.append(event)

    # ---------- listeners ----------
    def _on_click(self, x, y, button, pressed):
        if pressed and not self._stop.is_set():
            self._log({"type": "click", "x": int(x), "y": int(y),
                       "button": str(button)})

    def _on_move(self, x, y):
        self._mouse_pos = (int(x), int(y))

    def _on_key(self, key):
        # F8 = inject a tooltip at current mouse pos, prompt via stdin
        try:
            if key == keyboard.Key.f8:
                # Non-blocking-ish: prompt on a helper thread
                threading.Thread(target=self._prompt_tooltip, daemon=True).start()
            elif key == keyboard.Key.f9:
                # Explicit "focus here" cue -> zoom-in hint
                x, y = self._mouse_pos
                self._log({"type": "focus", "x": x, "y": y,
                           "duration": 2.0})
            elif key == keyboard.Key.esc:
                self._stop.set()
                return False
        except Exception:
            pass

    def _prompt_tooltip(self):
        x, y = self._mouse_pos
        placeholder_t = self._t()
        try:
            text = input(f"\n[tooltip @ t={placeholder_t:.1f}s pos=({x},{y})] "
                         f"text (blank = cancel): ").strip()
        except EOFError:
            text = ""
        if not text:
            return
        self._log({"type": "tooltip", "x": x, "y": y,
                   "text": text, "duration": 3.5,
                   "_injected_t": placeholder_t})

    # ---------- main loop ----------
    def run(self) -> Path:
        raw_path = self.out_dir / "raw.mp4"
        events_path = self.out_dir / "events.json"

        # Pre-populate scripted tooltips (converted to events after start)
        scripted = list(self.tooltip_script)

        with mss.mss() as sct:
            mon = sct.monitors[config.CAPTURE_MONITOR]
            w, h = mon["width"], mon["height"]

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_path), fourcc, config.FPS,
                                     (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"Could not open VideoWriter at {raw_path}")

            # Start listeners
            m_listener = mouse.Listener(on_click=self._on_click,
                                        on_move=self._on_move)
            k_listener = keyboard.Listener(on_press=self._on_key)
            m_listener.start()
            k_listener.start()

            print(f"[recorder] {w}x{h} @ {config.FPS}fps -> {raw_path}")
            print("[recorder] F8 = add tooltip at cursor, "
                  "F9 = focus/zoom cue, ESC = stop")
            if self.duration:
                print(f"[recorder] will auto-stop after {self.duration:.1f}s")

            self._start_ts = time.perf_counter()
            self._log({"type": "meta", "width": w, "height": h,
                       "fps": config.FPS})

            frame_period = 1.0 / config.FPS
            next_frame_at = time.perf_counter()
            scripted_pending = list(scripted)

            try:
                while not self._stop.is_set():
                    now = time.perf_counter()
                    if now < next_frame_at:
                        time.sleep(max(0.0, next_frame_at - now))
                    next_frame_at += frame_period

                    # Flush scripted tooltips whose time has come
                    t_now = self._t()
                    while scripted_pending and scripted_pending[0].get("t", 0) <= t_now:
                        ev = scripted_pending.pop(0)
                        ev = {**ev}
                        # let scripted event use its own t if provided
                        with self._events_lock:
                            self.events.append(ev)

                    # Grab frame
                    img = np.asarray(sct.grab(mon))  # BGRA
                    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

                    # Log mouse position every frame (for zoom heuristics)
                    mx, my = self._mouse_pos
                    # Convert absolute -> monitor-relative
                    rel_x = mx - mon["left"]
                    rel_y = my - mon["top"]
                    with self._events_lock:
                        self.events.append({"type": "mouse", "t": round(t_now, 4),
                                            "x": int(rel_x), "y": int(rel_y)})

                    writer.write(frame)

                    if self.duration and t_now >= self.duration:
                        break
            finally:
                writer.release()
                m_listener.stop()
                k_listener.stop()

        # Persist events
        with open(events_path, "w") as f:
            json.dump(self.events, f, indent=2)

        print(f"[recorder] done. raw={raw_path} events={events_path} "
              f"({len(self.events)} entries)")
        return self.out_dir
