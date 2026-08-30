# dgxhack — narrated agent-demo video pipeline

One command turns a live 2-agent TrueForge run into a ~16-second narrated
screen-recording, complete with:

- **A synthetic third stage** that writes the run's book recommendations to
  a local markdown reading-list page (`voiceover/markdown.html`) instead of
  round-tripping through Notion.
- **A first-person voiceover** (OpenAI `tts-1-hd`, voice `onyx`) that narrates
  what the pipeline actually did, timed to match the video length.
- **A 4-beat video** — beat 0 (the local trace log) gets half the runtime so
  the viewer can actually see what the agents produced; beats 1–3 briefly
  visit a GitHub profile, a book listing, and the locally rendered reading
  list.
- **A procedural mascot with typewriter tooltips** overlaid on the recording,
  synced to the narration.

## What it does

```
┌──────────────────────────┐    ┌──────────────────────────┐    ┌──────────────────────────┐
│  github-manager (agent)  │ →  │ product-scraper (agent)  │ →  │ markdown-writer (local)  │
│  reads @user's commits   │    │  picks 1–3 books that    │    │  writes markdown.md +    │
│  → developer profile     │    │  target skill gaps       │    │  markdown.html locally   │
└──────────────────────────┘    └──────────────────────────┘    └──────────────────────────┘
                                          │
                                          ▼
                       narration (≤47 words) → tts-1-hd → MP3
                                          │
                                          ▼
                             record 4 beats → concat → compose
                                          │
                                          ▼
                                     final.mp4
```

The final video's four beats:

| # | Duration     | URL                                     | Purpose                        |
|---|--------------|-----------------------------------------|--------------------------------|
| 0 | ~50% of total| `http://localhost:8000/`                | local trace log (agent proof)  |
| 1 | ~17%         | LLM-picked GitHub URL for the developer | who was analysed               |
| 2 | ~17%         | LLM-picked book listing                 | what was recommended           |
| 3 | ~17%         | `http://localhost:8000/markdown.html`   | the local reading-list page    |

## Setup

```bash
# 1. clone
git clone git@github.com:vaibhavgeek/dgx_hack.git
cd dgx_hack

# 2. install deps
python3 -m venv .venv && source .venv/bin/activate
pip install httpx openai
pip install -r url_agent/requirements.txt
pip install -r screen_tutor/requirements.txt

# 3. secrets
cp .env.example .env
# edit .env and paste your real OPENAI_API_KEY
```

Requirements:

- Python 3.10+
- `ffmpeg` and `ffprobe` on `PATH`
- A running TrueForge server on `http://localhost:8790` with agents named
  `github-manager` and `product-scraper` (override with
  `TRUEFORGE_BASE_URL` / `TRUEFORGE_TOKEN` in `.env`)
- macOS Accessibility permission for whichever terminal runs the recorder
  (the recorder controls the browser via AppleScript / CGEvents)

## Environment variables

All configuration lives in `.env` (never committed). See `.env.example`.

| Var                 | Required | Default                    | Notes                                    |
|---------------------|----------|----------------------------|------------------------------------------|
| `OPENAI_API_KEY`    | yes      | —                          | Used for narration LLM + TTS + captions  |
| `TRUEFORGE_BASE_URL`| no       | `http://localhost:8790`    | TrueForge HTTP+SSE endpoint              |
| `TRUEFORGE_TOKEN`   | no       | (none)                     | Only if TrueForge has OIDC enabled       |

Both `make_voiceover.py` and `make_final_video.py` load `.env` at import
time with a tiny built-in loader — no `python-dotenv` dependency.

## Usage

```bash
# Full run: pipeline → narration → mp3 → 4-beat recording → final.mp4
python make_final_video.py

# Force a fresh 2-agent pipeline run (otherwise the latest trace is reused)
python make_final_video.py --fresh

# Custom output path
python make_final_video.py --out demo_final.mp4

# Analyse a different GitHub user
python make_final_video.py --github-user someone-else --fresh
```

Run just the narration side (no video):

```bash
python voiceover/make_voiceover.py
python voiceover/make_voiceover.py --github-user vaibhavgeek --max-books 3
```

## Output layout

```
final.mp4                           ← the deliverable
voiceover/
  index.html                        ← trace-log viewer (beat 0)
  markdown.md                       ← local reading list (source)
  markdown.html                     ← local reading list (beat 3)
  traces/
    <ts>-1-github-manager.json      ← stage 1 trace
    <ts>-2-product-scraper.json     ← stage 2 trace
    <ts>-3-markdown-writer.json     ← synthetic local stage
    <ts>-pipeline.json + .mp3       ← end-to-end narration
sessions/
  final_<ts>/
    beat_0..3/raw.mp4               ← per-beat recordings
    raw.mp4                         ← concatenated recording
    events.json                     ← tooltip / meta events
    composed.mp4                    ← after mascot + tooltips
```

## Security

- Real secrets live only in `.env`, which is gitignored.
- `.env.example` documents required vars without any real values.
- If you accidentally commit a key, revoke it at
  <https://platform.openai.com/api-keys> immediately.

## Layout

```
make_final_video.py       — end-to-end orchestrator
voiceover/
  make_voiceover.py       — TrueForge client + narration + TTS + markdown writer
url_agent/                — headless browser controls (page open, scroll, click)
screen_tutor/             — mascot compositor (procedural sprite + typewriter)
demo_agent/               — reference TrueForge SSE client
```
