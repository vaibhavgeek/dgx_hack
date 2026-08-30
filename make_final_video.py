"""make_final_video.py — one command → narrated demo video under 20 seconds.

Pipeline:
    1. Acquire (or run) the 2-agent + local-markdown narration + MP3 from
       voiceover/make_voiceover.py
    2. Probe the MP3 to derive per-beat durations (audio-first: video matches
       audio). Beat 0 (the trace viewer) gets ~half the total duration so the
       viewer actually sees what the agents did; beats 1-3 share the rest.
    3. Ask gpt-5.4-mini to split narration into 4 short on-screen captions
    4. Ask gpt-5.4-mini to pick 2 URLs (beats 1-2) from the actual stage traces
       (beat 0 is always the local trace viewer at http://localhost:8000/,
        beat 3 is always the local reading list at http://localhost:8000/markdown.html)
    5. Boot a local http.server on :8000 serving voiceover/
    6. Record four beats with per-beat durations:
         - http://localhost:8000/                (trace viewer, ~half of total)
         - LLM-picked GitHub URL                 (dev under analysis)
         - LLM-picked book URL                   (recommendation)
         - http://localhost:8000/markdown.html   (local reading list)
    7. Concat the 4 raw MP4s
    8. Author events.json with 4 tooltips using fractional anchors + always-talking
    9. Compose via screen_tutor.compose (procedural mascot + typewriter tooltips)
   10. Mux audio + video with -shortest → final.mp4

Usage:
    python make_final_video.py
    python make_final_video.py --fresh
    python make_final_video.py --out demo_final.mp4
"""
from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MAX_DURATION = 20.0
N_BEATS = 4
# Fraction of total duration spent on beat 0 (the trace viewer). The remaining
# beats split the rest evenly. 0.5 → half the video is the trace log.
BEAT0_SHARE = 0.5
PAGE_LOAD_WAIT = 2.0
FPS_DEFAULT = 30

CAPTION_MODEL_DEFAULT = "gpt-5.4-mini"
URL_PICKER_MODEL_DEFAULT = "gpt-5.4-mini"
DEFAULT_GITHUB_USER = "vaibhavgeek"

# Fixed URLs — beat 0 (trace viewer) and beat 3 (local markdown reading list)
# are always served locally by the http.server on :8000.
TRACE_VIEWER_URL = "http://localhost:8000/"
READING_LIST_URL = "http://localhost:8000/markdown.html"

BEAT_LABELS = [
    "localhost trace log",
    "github profile",
    "book listing",
    "local reading list",
]

# Fractional (x, y) anchor positions per beat.
# These are near-center-band, deterministic, and alternate left/right so the
# sprite predictably glides between beats without hitting frame edges (which
# would clamp the zoom crop).
BEAT_ANCHORS_FRAC: List[Tuple[float, float]] = [
    (0.30, 0.50),
    (0.70, 0.50),
    (0.30, 0.45),
    (0.70, 0.45),
]


# ---------------------------------------------------------------------------
# .env loader
# ---------------------------------------------------------------------------
def _load_dotenv() -> None:
    for path in (_HERE / ".env", Path.cwd() / ".env"):
        if not path.is_file():
            continue
        try:
            text = path.read_text()
        except OSError:
            continue
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv()


def _compute_beat_durations(total: float, n_beats: int = N_BEATS,
                            beat0_share: float = BEAT0_SHARE) -> List[float]:
    """
    Beat 0 gets `beat0_share` of total; remaining beats split the rest evenly.

    Example: total=16s, n=4, share=0.5  →  [8.0, 2.667, 2.667, 2.667]
    """
    beat0 = total * beat0_share
    remaining = total - beat0
    others = remaining / max(1, n_beats - 1)
    return [beat0] + [others] * (n_beats - 1)


# ---------------------------------------------------------------------------
# 1. Narration acquisition
# ---------------------------------------------------------------------------
def _traces_dir() -> Path:
    return _HERE / "voiceover" / "traces"


def _find_latest_pipeline_trace() -> Optional[Tuple[Path, Path]]:
    tdir = _traces_dir()
    if not tdir.is_dir():
        return None
    candidates = sorted(
        tdir.glob("*-pipeline.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for tj in candidates:
        mp3 = tj.with_suffix(".mp3")
        if mp3.is_file():
            return (tj, mp3)
    return None


def _load_pipeline_trace(tj: Path) -> dict:
    return json.loads(tj.read_text())


def _load_stage_data(pipeline_trace_path: Path) -> List[dict]:
    """Load the 3 sibling stage traces with full context for the URL picker."""
    ts_prefix = pipeline_trace_path.name.split("-pipeline")[0]
    tdir = _traces_dir()
    stages: List[dict] = []
    for i in (1, 2, 3):
        matches = sorted(tdir.glob(f"{ts_prefix}-{i}-*.json"))
        if not matches:
            stages.append({"agent": "", "task": "", "reply_text": "",
                           "final_output": ""})
            continue
        try:
            data = json.loads(matches[0].read_text())
        except Exception:
            stages.append({"agent": "", "task": "", "reply_text": "",
                           "final_output": ""})
            continue
        stages.append({
            "agent": data.get("agent") or "",
            "task": data.get("task") or "",
            "reply_text": data.get("reply_text") or "",
            "final_output": data.get("final_output") or "",
        })
    return stages


def _run_pipeline_and_wait(args: argparse.Namespace) -> Tuple[Path, Path]:
    print("[final] running fresh 3-agent pipeline via make_voiceover ...")
    from voiceover import make_voiceover  # type: ignore
    import httpx
    from openai import OpenAI

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set")

    class _Args:
        pass

    a = _Args()
    a.base_url = os.environ.get("TRUEFORGE_BASE_URL", "http://localhost:8790")
    a.token = os.environ.get("TRUEFORGE_TOKEN")
    a.tts_model = make_voiceover.DEFAULT_TTS_MODEL
    a.tts_voice = make_voiceover.DEFAULT_TTS_VOICE
    a.narration_model = make_voiceover.DEFAULT_NARRATION_MODEL
    a.github_user = args.github_user
    a.max_books = 3

    openai_client = OpenAI()
    with httpx.Client(base_url=a.base_url, timeout=600.0) as client:
        rc = make_voiceover.run_pipeline(client, openai_client, a)
    if rc != 0:
        raise RuntimeError(f"pipeline failed with rc={rc}")
    latest = _find_latest_pipeline_trace()
    if not latest:
        raise RuntimeError("pipeline finished but no pipeline trace found")
    return latest


def acquire_narration(args: argparse.Namespace
                      ) -> Tuple[dict, Path, List[dict]]:
    if not args.fresh:
        latest = _find_latest_pipeline_trace()
        if latest:
            tj, mp3 = latest
            print(f"[final] reusing trace: {tj.name}")
            trace = _load_pipeline_trace(tj)
            stages = _load_stage_data(tj)
            return trace, mp3, stages
        print("[final] no existing pipeline trace found; running fresh")
    tj, mp3 = _run_pipeline_and_wait(args)
    trace = _load_pipeline_trace(tj)
    stages = _load_stage_data(tj)
    return trace, mp3, stages


# ---------------------------------------------------------------------------
# 2. Audio duration
# ---------------------------------------------------------------------------
def _probe_mp3_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip()
    try:
        return float(out)
    except ValueError:
        return -1.0


# ---------------------------------------------------------------------------
# 3. Caption generation
# ---------------------------------------------------------------------------
def _fallback_captions(narration: str) -> List[str]:
    """Deterministic split: 4 quarters of the narration, ≤10 words each."""
    words = narration.split()
    if not words:
        return ["Reading the trace log", "Analysing GitHub commits",
                "Picking a book", "Saving to a local reading list"]
    n = len(words)
    per = max(1, n // 4)
    out = []
    for i in range(4):
        start = i * per
        end = n if i == 3 else min(n, start + per)
        chunk = " ".join(words[start:end][:10]).strip(",.;:")
        out.append(chunk or f"Step {i+1}")
    return out


def _load_openai_client():
    from openai import OpenAI
    return OpenAI()


def generate_captions(narration: str, model: str) -> List[str]:
    try:
        client = _load_openai_client()
    except Exception as e:
        print(f"[final] openai client init failed ({e}); using fallback")
        return _fallback_captions(narration)

    system_prompt = (
        "You write short on-screen captions to accompany a first-person "
        "voiceover about a multi-agent pipeline. The pipeline does 4 things "
        "in this order: (1) shows a local trace log at localhost, "
        "(2) reads a developer's GitHub commits, (3) picks a book "
        "recommendation online, (4) saves the books to a local markdown "
        "reading-list page at localhost. Given the full narration, output "
        "EXACTLY 4 punchy captions, 8 to 10 words each, ordered to match "
        "those 4 stages. Related to the narration but not identical. "
        "Sentence case. No trailing punctuation. Return strict JSON: "
        "{\"captions\": [\"...\",\"...\",\"...\",\"...\"]}."
    )
    user_prompt = f"NARRATION:\n{narration.strip()}"

    def _call(**extra: Any) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: List[dict] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.5},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.5},
        {},
    ]
    content = ""
    for extra in attempts:
        try:
            content = _call(**extra)
            if content:
                break
        except Exception as e:
            print(f"[final] caption attempt failed: {type(e).__name__}: {e}")
            continue

    if not content:
        print("[final] all caption attempts failed; using fallback")
        return _fallback_captions(narration)

    from voiceover.make_voiceover import _parse_json_lenient  # type: ignore
    parsed = _parse_json_lenient(content) if content else {}
    captions = parsed.get("captions") if isinstance(parsed, dict) else None
    if not isinstance(captions, list) or len(captions) < 4:
        try:
            j = json.loads(content)
            if isinstance(j, list):
                captions = j
        except Exception:
            pass

    if not isinstance(captions, list) or len(captions) < 4:
        print("[final] caption JSON malformed; using fallback")
        return _fallback_captions(narration)

    out = []
    for c in captions[:4]:
        c = str(c).strip().strip('"').strip("'").rstrip(".,;:")
        parts = c.split()
        if len(parts) > 10:
            c = " ".join(parts[:10])
        out.append(c or "Step")
    while len(out) < 4:
        out.append("Step")
    return out


# ---------------------------------------------------------------------------
# 4. URL picker (LLM)
# ---------------------------------------------------------------------------
_URL_RE = re.compile(r"https?://[^\s)>\]'\"]+")


def _extract_first_url(text: str, prefer_substrs: Tuple[str, ...] = ()) -> str:
    urls = _URL_RE.findall(text or "")
    if not urls:
        return ""
    for pref in prefer_substrs:
        for u in urls:
            if pref in u:
                return u
    return urls[0]


def _fallback_urls(stage_data: List[dict], github_user: str) -> List[str]:
    """
    Return [beat_1_url, beat_2_url]. Beats 0 and 3 are fixed local URLs.
    """
    stage1 = stage_data[0]["reply_text"] if len(stage_data) > 0 else ""
    stage2 = stage_data[1]["reply_text"] if len(stage_data) > 1 else ""

    gh = _extract_first_url(stage1, ("github.com/",))
    if not gh:
        gh = f"https://github.com/{github_user}"

    book = _extract_first_url(
        stage2, ("amazon.", "oreilly.com", "bookshop.org"))
    if not book:
        book = "https://www.oreilly.com/"

    return [gh, book]


def pick_urls_from_traces(
    stage_data: List[dict], narration: str,
    github_user: str, model: str,
) -> List[str]:
    """
    Return [beat_1_url, beat_2_url].
    Beat 0 is always the local trace viewer, beat 3 is always the local
    markdown reading list — both handled by the caller.
    """
    if len(stage_data) < 2:
        return _fallback_urls(stage_data, github_user)

    try:
        client = _load_openai_client()
    except Exception as e:
        print(f"[final] openai init failed ({e}); using URL fallback")
        return _fallback_urls(stage_data, github_user)

    # Truncate very long stage bodies so we stay under context.
    def _clip(s: str, n: int = 4000) -> str:
        s = (s or "").strip()
        return s if len(s) <= n else s[:n] + "\n...[truncated]"

    # Only stages 1 and 2 matter for URL picking; stage 3 is a local file.
    stage_summaries = []
    for i, sd in enumerate(stage_data[:2], start=1):
        stage_summaries.append(
            f"--- STAGE {i} ({sd.get('agent', 'unknown')}) ---\n"
            f"TASK:\n{_clip(sd.get('task', ''), 1200)}\n"
            f"REPLY:\n{_clip(sd.get('reply_text', ''))}\n"
            f"FINAL_OUTPUT:\n{_clip(sd.get('final_output', ''), 1200)}\n"
        )
    stages_blob = "\n".join(stage_summaries)

    system_prompt = (
        "You pick 2 URLs for a screen-recording demo of a multi-agent run. "
        "The demo has 4 beats; beats 0 and 3 are fixed local pages and you're "
        "only choosing beats 1 and 2.\n\n"
        "  Beat 1 = a GitHub URL for the developer whose commits stage 1 "
        "analysed (their profile, or a specific repo they authored).\n"
        "  Beat 2 = a book listing URL from stage 2's recommendations "
        "(Amazon, O'Reilly, Bookshop — whichever appears).\n\n"
        "Prefer URLs that actually appear in the stage traces. Trust your "
        "judgment; if none is present, pick the most obvious public URL for "
        "that stage's topic. Return strict JSON:\n"
        "  {\"urls\": [\"<beat1>\", \"<beat2>\"]}"
    )
    user_prompt = (
        f"GITHUB USER: {github_user}\n\n"
        f"NARRATION:\n{narration.strip()}\n\n"
        f"STAGE TRACES:\n{stages_blob}"
    )

    def _call(**extra: Any) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **extra,
        )
        return (resp.choices[0].message.content or "").strip()

    attempts: List[dict] = [
        {"response_format": {"type": "json_object"}, "temperature": 0.3},
        {"response_format": {"type": "json_object"}},
        {"temperature": 0.3},
        {},
    ]
    content = ""
    for extra in attempts:
        try:
            content = _call(**extra)
            if content:
                break
        except Exception as e:
            print(f"[final] url-picker attempt failed: {type(e).__name__}: {e}")
            continue

    if not content:
        print("[final] url-picker: no content; using fallback")
        return _fallback_urls(stage_data, github_user)

    from voiceover.make_voiceover import _parse_json_lenient  # type: ignore
    parsed = _parse_json_lenient(content) if content else {}
    urls = parsed.get("urls") if isinstance(parsed, dict) else None
    if not isinstance(urls, list) or len(urls) < 2:
        # Try parsing raw content as list
        try:
            j = json.loads(content)
            if isinstance(j, list):
                urls = j
        except Exception:
            pass

    if not isinstance(urls, list) or len(urls) < 2:
        print("[final] url-picker JSON malformed; using fallback")
        return _fallback_urls(stage_data, github_user)

    fallbacks = _fallback_urls(stage_data, github_user)
    out = []
    for i in range(2):
        u = str(urls[i]).strip().strip("<>").strip('"').strip("'")
        if not u.startswith(("http://", "https://")):
            u = fallbacks[i]
        out.append(u)
    return out


# ---------------------------------------------------------------------------
# 5. Local http server
# ---------------------------------------------------------------------------
_HTTP_PROC: Optional[subprocess.Popen] = None


def _port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        try:
            return s.connect_ex((host, port)) == 0
        except OSError:
            return False


def start_trace_server(port: int = 8000) -> None:
    global _HTTP_PROC
    if _port_open("127.0.0.1", port):
        print(f"[final] :{port} already in use — assuming trace server is up")
        return
    voiceover_dir = _HERE / "voiceover"
    try:
        from voiceover.make_voiceover import write_trace_viewer  # type: ignore
        write_trace_viewer(voiceover_dir)
    except Exception as e:
        print(f"[final] write_trace_viewer failed ({e}); continuing")
    print(f"[final] starting http.server on :{port} for voiceover/")
    _HTTP_PROC = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port),
         "--directory", str(voiceover_dir)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.time() + 4.0
    while time.time() < deadline:
        if _port_open("127.0.0.1", port):
            return
        time.sleep(0.15)
    print("[final] warning: http.server did not respond in time")


def _stop_trace_server() -> None:
    global _HTTP_PROC
    if _HTTP_PROC is None:
        return
    try:
        _HTTP_PROC.terminate()
        _HTTP_PROC.wait(timeout=2)
    except Exception:
        try:
            _HTTP_PROC.kill()
        except Exception:
            pass
    _HTTP_PROC = None


atexit.register(_stop_trace_server)


# ---------------------------------------------------------------------------
# 6. Record beats
# ---------------------------------------------------------------------------
def _record_one_beat(url: str, out_dir: Path, duration: float) -> Path:
    from url_agent import browser
    from screen_tutor import recorder

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[final] opening {url}")
    browser.open_url(url)
    time.sleep(PAGE_LOAD_WAIT)
    try:
        browser.activate_browser_window()
    except Exception:
        pass
    time.sleep(0.4)
    try:
        browser.click_page_body()
    except Exception:
        pass
    time.sleep(0.15)
    try:
        browser.press_home()
    except Exception:
        pass
    time.sleep(0.3)

    # Scroll cadence scales with beat duration: short beats get 1 press,
    # long beats (like the ~8s trace-log dwell) get several so the viewer
    # isn't watching a static page.
    if duration < 4.0:
        presses = 1
    elif duration < 6.0:
        presses = 2
    else:
        presses = max(3, int(duration // 2))
    interval = max(1.0, (duration - 1.2) / max(1, presses))
    walker = browser.ViewportWalker(
        interval_s=interval, max_presses=presses, initial_delay_s=1.0
    )
    print(f"[final] recording {duration:.1f}s ...")
    try:
        browser.activate_browser_window()
    except Exception:
        pass

    rec = recorder.Recorder(out_dir, duration=duration, tooltip_script=[])
    t0 = time.perf_counter()
    walker.start(t0=t0)
    try:
        rec.run()
    finally:
        walker.stop()

    return out_dir / "raw.mp4"


def record_all_beats(session_dir: Path, urls: List[str],
                     beat_durations: List[float]) -> List[Path]:
    from url_agent import browser

    try:
        browser.check_accessibility()
    except browser.AccessibilityPermissionError as e:
        print("\n[final] macOS Accessibility permission required.")
        print(str(e))
        raise

    beat_paths: List[Path] = []
    for i, url in enumerate(urls):
        beat_dir = session_dir / f"beat_{i}"
        dur = beat_durations[i] if i < len(beat_durations) else beat_durations[-1]
        beat_paths.append(_record_one_beat(url, beat_dir, dur))
    return beat_paths


# ---------------------------------------------------------------------------
# 7. Concat raws
# ---------------------------------------------------------------------------
def _ffprobe_wh_fps(path: Path) -> Tuple[int, int, float]:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate",
         "-of", "default=nw=1:nk=1", str(path)],
        text=True,
    ).strip().splitlines()
    w = int(out[0])
    h = int(out[1])
    num, _, den = out[2].partition("/")
    fps = float(num) / (float(den) if den else 1.0)
    return w, h, fps


def concat_raws(beat_paths: List[Path], session_dir: Path) -> Path:
    concat_list = session_dir / "concat.txt"
    lines = [f"file '{p.resolve()}'" for p in beat_paths]
    concat_list.write_text("\n".join(lines) + "\n")
    out = session_dir / "raw.mp4"
    cmd_copy = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_list), "-c", "copy", str(out),
    ]
    print(f"[final] concat → {out}")
    r = subprocess.run(cmd_copy, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        print("[final] stream-copy concat failed; re-encoding")
        cmd_enc = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-pix_fmt", "yuv420p",
            str(out),
        ]
        subprocess.run(cmd_enc, check=True)
    return out


# ---------------------------------------------------------------------------
# 8. Author events.json
# ---------------------------------------------------------------------------
def author_events(session_dir: Path, captions: List[str],
                  beat_durations: List[float]) -> Path:
    """
    Build events.json:
      - one meta event
      - one tooltip per beat with a fractional-anchor position, an
        `expression: "talking"` override so the mouth flaps the whole time,
        and a typewriter reveal that completes just before the beat ends.

    Uses per-beat durations so we can dwell longer on beat 0 (the trace log)
    and briefer on the site-visit beats.
    """
    w, h, _fps = _ffprobe_wh_fps(session_dir / "raw.mp4")
    events: List[dict] = [{
        "type": "meta", "t": 0.0,
        "width": int(w), "height": int(h), "fps": FPS_DEFAULT,
    }]

    beat_count = len(beat_durations)
    cursor = 0.0
    for i in range(beat_count):
        cap = captions[i] if i < len(captions) else f"Step {i+1}"
        fx, fy = BEAT_ANCHORS_FRAC[i]
        ax = int(w * fx)
        ay = int(h * fy)
        base_t = cursor
        beat_dur = beat_durations[i]
        cursor += beat_dur
        # Lead-in gives the sprite time to arrive at its new spot.
        t_start = base_t + 0.30
        # Leave a small tail of "happy" between beats.
        dur = max(1.2, beat_dur - 0.60)
        # Reveal completes ~0.4s before beat ends; sprite keeps talking
        # regardless because of the "expression":"talking" override.
        reveal_budget = max(0.6, dur - 0.4)
        cps = max(4.0, math.ceil(len(cap) / reveal_budget))

        events.append({
            "type": "tooltip",
            "t": round(t_start, 3),
            "x": ax, "y": ay,
            "text": cap,
            "duration": round(dur, 3),
            "chars_per_sec": cps,
            "expression": "talking",
        })

    events_path = session_dir / "events.json"
    events_path.write_text(json.dumps(events, indent=2))
    print(f"[final] wrote {events_path} ({len(events)} events)")
    return events_path


# ---------------------------------------------------------------------------
# 9. Compose
# ---------------------------------------------------------------------------
def compose_video(session_dir: Path) -> Path:
    from screen_tutor import compose, make_mascot
    from screen_tutor import __file__ as st_init
    default_mascot = Path(st_init).parent / "assets" / "mascot.png"
    if not default_mascot.exists():
        make_mascot.make_default_mascot(default_mascot)
    out = session_dir / "composed.mp4"
    print(f"[final] composing → {out}")
    compose.compose(session_dir, default_mascot, out)
    return out


# ---------------------------------------------------------------------------
# 10. Mux
# ---------------------------------------------------------------------------
def mux_final(composed: Path, mp3: Path, out_path: Path,
              total_dur: float) -> Path:
    cmd = [
        "ffmpeg", "-y",
        "-i", str(composed),
        "-i", str(mp3),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-t", f"{total_dur:.3f}",
        "-shortest",
        "-movflags", "+faststart",
        str(out_path),
    ]
    print(f"[final] muxing audio → {out_path}")
    subprocess.run(cmd, check=True)
    return out_path


def _ffprobe_duration(path: Path) -> float:
    return _probe_mp3_duration(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fresh", action="store_true",
                   help="Force a new 3-agent pipeline run even if traces exist")
    p.add_argument("--out", default="final.mp4",
                   help="Final MP4 path (default: final.mp4)")
    p.add_argument("--github-user", default=DEFAULT_GITHUB_USER,
                   help="GitHub user analyzed by stage 1")
    p.add_argument("--caption-model", default=CAPTION_MODEL_DEFAULT,
                   help="OpenAI model for caption splitting")
    p.add_argument("--url-model", default=URL_PICKER_MODEL_DEFAULT,
                   help="OpenAI model for URL picking")
    p.add_argument("--session-dir", default=None,
                   help="Override session dir (default: sessions/final_<ts>)")
    return p.parse_args()


def _friendly_report(*, out_path: Path, video_dur: float,
                     narration: str, captions: List[str],
                     urls: List[str], fresh: bool) -> str:
    """One flowing conversational paragraph."""
    size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0
    beat_summary = (
        f"our local trace viewer (about half the runtime), then {urls[1]}, "
        f"then {urls[2]}, and finally our local reading-list page at {urls[3]}"
    )
    rerun_hint = (
        "just run it again as-is"
        if not fresh
        else "rerun with --fresh whenever you want a new agent trace and narration"
    )
    caps_line = " — ".join(f'"{c}"' for c in captions)

    return (
        f"\nAll set! I stitched together your {video_dur:.1f}-second demo at "
        f"{out_path} ({size_mb:.1f} MB). You'll hear the agent narrate its "
        f"own trace — \"{narration}\" — while the video walks through "
        f"{beat_summary}. Along the way our little green mascot chatters "
        f"continuously, hopping between predictable spots on the screen for "
        f"each beat, with the captions {caps_line} typing out in its speech "
        f"bubble. If you'd like a different take, {rerun_hint}. Enjoy!\n"
    )


def main() -> int:
    args = parse_args()

    # --- 1. Narration ---
    trace, mp3_path, stage_data = acquire_narration(args)
    narration = (trace.get("narration") or "").strip()
    if not narration:
        print("[final] narration missing from pipeline trace")
        return 2
    print(f"[final] narration ({len(narration.split())} words): {narration}")

    # --- 2. Audio-first duration ---
    audio_dur = _probe_mp3_duration(mp3_path)
    if audio_dur <= 0:
        print("[final] could not probe MP3 duration; assuming 15s")
        audio_dur = 15.0
    if audio_dur > MAX_DURATION:
        print(f"[final] warning: audio is {audio_dur:.1f}s > {MAX_DURATION}s; "
              f"video will be clipped to {MAX_DURATION}s at mux")
    total_dur = min(audio_dur, MAX_DURATION)
    beat_durations = _compute_beat_durations(total_dur, N_BEATS, BEAT0_SHARE)
    print(f"[final] audio: {audio_dur:.2f}s  |  total: {total_dur:.2f}s")
    print("[final] per-beat durations:")
    for i, d in enumerate(beat_durations):
        print(f"    beat {i}: {d:.2f}s  ({BEAT_LABELS[i]})")

    # --- 3. Captions ---
    print(f"[final] generating captions via {args.caption_model} ...")
    captions = generate_captions(narration, args.caption_model)
    print("[final] captions:")
    for i, c in enumerate(captions):
        print(f"    beat {i}: {c}")

    # --- 4. URLs from traces (beats 0 and 3 are fixed local pages) ---
    print(f"[final] picking URLs from traces via {args.url_model} ...")
    picked = pick_urls_from_traces(
        stage_data, narration, args.github_user, args.url_model,
    )
    # picked = [gh_url, book_url]; wrap with fixed beat-0 and beat-3 URLs.
    urls = [TRACE_VIEWER_URL] + picked + [READING_LIST_URL]
    print("[final] beat URLs:")
    for i, u in enumerate(urls):
        print(f"    beat {i}: {u}")

    # --- 5. Trace server ---
    start_trace_server(8000)

    # --- 6. Session dir ---
    ts = int(time.time())
    session_dir = Path(args.session_dir) if args.session_dir \
        else _HERE / "sessions" / f"final_{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)
    print(f"[final] session dir: {session_dir}")

    # --- 7. Record ---
    beat_paths = record_all_beats(session_dir, urls, beat_durations)

    # --- 8. Concat ---
    concat_raws(beat_paths, session_dir)

    # --- 9. Author events ---
    author_events(session_dir, captions, beat_durations)

    # --- 10. Compose ---
    composed = compose_video(session_dir)

    # --- 11. Mux ---
    out_path = Path(args.out).resolve()
    mux_final(composed, mp3_path, out_path, total_dur)

    video_dur = _ffprobe_duration(out_path)
    print(_friendly_report(
        out_path=out_path,
        video_dur=video_dur if video_dur > 0 else total_dur,
        narration=narration,
        captions=captions,
        urls=urls,
        fresh=args.fresh,
    ))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[final] interrupted", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n[fatal] {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)
