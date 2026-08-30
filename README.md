# dgxhack — narrated agent-demo video pipeline

One command turns a live TrueForge agent run into a ~16-second narrated
screen-recording. The pipeline is **planner-driven**: whatever master prompt
you give it, an LLM planner picks which agents to call, what to ask each,
which URLs the video should visit, and whether a synthetic local "artifact"
page should be rendered at the end.

- **A dynamic plan** built at run time from your master prompt + the list of
  agents actually available on your TrueForge server. Asking
  *"is @vaibhavgeek hirable?"* picks different agents, different URLs, and
  writes a different artifact page than *"recommend books for @vaibhavgeek"*.
- **A first-person voiceover** (OpenAI `tts-1-hd`, voice `onyx`) that narrates
  what the pipeline actually did, timed to match the video length.
- **A 4-beat video** — beat 0 (the local trace log) gets half the runtime so
  the viewer can actually see what the agents produced; beats 1–3 visit the
  URLs the planner chose (a GitHub profile, LinkedIn page, product listing,
  or a local `artifact.html` — whatever fits the prompt).
- **A procedural mascot with typewriter tooltips** overlaid on the recording,
  synced to the narration.

## What it does

```
                     ┌──────────────────────┐
   master prompt ──► │  planner (gpt LLM)   │ ◄── list_agents() from TrueForge
                     └──────────┬───────────┘
                                │  RunPlan { stages[], beats[], artifact? }
                                ▼
                     ┌──────────────────────┐
                     │  for each stage: run │
                     │  agent via SSE turn  │
                     └──────────┬───────────┘
                                │
                                ▼
                     ┌──────────────────────┐
                     │  render artifact.html│  (only if plan.artifact != null)
                     └──────────┬───────────┘
                                │
                                ▼
                     narration ≤47 words → tts-1-hd → MP3
                                │
                                ▼
                     record 4 beats → concat → compose → mux
                                │
                                ▼
                             final.mp4
```

The final video's four beats (all URLs are planner-chosen, not hard-coded):

| # | Duration     | Kind                     | Typical example                          |
|---|--------------|--------------------------|------------------------------------------|
| 0 | ~50% of total| `trace_viewer` (fixed)   | `http://localhost:8000/`                 |
| 1 | ~17%         | `external_url`           | `https://github.com/<user>`              |
| 2 | ~17%         | `external_url`           | LinkedIn / Amazon / O'Reilly / …         |
| 3 | ~17%         | `artifact` (or external) | `http://localhost:8000/artifact.html`    |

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
- A running TrueForge server on `http://localhost:8790` with the agents your
  master prompt will need (override with `TRUEFORGE_BASE_URL` /
  `TRUEFORGE_TOKEN` in `.env`)
- macOS Accessibility permission for whichever terminal runs the recorder

## Environment variables

All configuration lives in `.env` (never committed). See `.env.example`.

| Var                 | Required | Default                    | Notes                                    |
|---------------------|----------|----------------------------|------------------------------------------|
| `OPENAI_API_KEY`    | yes      | —                          | Used for planner + narration + TTS       |
| `TRUEFORGE_BASE_URL`| no       | `http://localhost:8790`    | TrueForge HTTP+SSE endpoint              |
| `TRUEFORGE_TOKEN`   | no       | (none)                     | Only if TrueForge has OIDC enabled       |

## Usage

```bash
# Full run: prompt for master task → planner → agents → narration → mp3 → video
python make_demo.py

# Force a fresh pipeline run (default: reuse the latest trace/MP3 if present)
python make_demo.py --fresh

# Bypass the interactive prompt with an inline master task
python make_demo.py --master-prompt "Can you go through @vaibhavgeek and tell me if he is hirable?" --fresh

# Custom output path
python make_demo.py --out demo_final.mp4

# Just re-record the video from the last pipeline trace (no agent run)
python make_demo.py --last-run

# Analyse a different GitHub user
python make_demo.py --github-user someone-else --fresh
```

The old two-step flow (`voiceover/make_voiceover.py` → `make_final_video.py`)
still exists on disk but is superseded by `make_demo.py`.

## How the planner works

On every fresh run, `planner.plan_run()` sends the master prompt + the live
`/api/v1/agents` list from TrueForge to an OpenAI chat model and asks it to
return a strict-JSON `RunPlan`. The plan enumerates:

- **stages** — 1..3 agent invocations, each with `{agent, task, output_role}`.
  Later stages may reference earlier stage outputs via `{output_role}`
  placeholders in the task text (e.g. `"PROFILE:\n{profile}"`).
- **beats** — exactly 4 recording beats, each of kind `trace_viewer`,
  `external_url` (planner-picked URL, or hint-extracted from a stage's reply),
  or `artifact` (a local page rendered from a stage's output).
- **artifact** — optional. If set, the pipeline writes
  `voiceover/{artifact.filename}` as a markdown-rendered HTML page whose body
  is the specified stage's `reply_text`.

The plan is persisted to `voiceover/traces/<ts>-plan.json` and embedded in
the pipeline trace, so `--last-run` and re-recordings honour the same plan.

If the planner LLM is unreachable or returns nonsense, the pipeline falls
back to `planner.default_book_plan()` — the historical
`github-manager → product-scraper → local reading list` flow — so runs never
hard-fail.

## Output layout

```
final.mp4                             ← the deliverable
voiceover/
  index.html                          ← trace-log viewer (beat 0)
  artifact.html / artifact.md         ← plan-driven local page (beat 3, when the plan renders one)
  traces/
    <ts>-plan.json                    ← the RunPlan for this run
    <ts>-1-<agent>.json               ← stage 1 trace
    <ts>-2-<agent>.json               ← stage 2 trace
    <ts>-<N>-artifact-writer.json     ← synthetic artifact stage (when plan.artifact)
    <ts>-pipeline.json + .mp3         ← end-to-end narration + MP3
sessions/
  final_<ts>/
    beat_0..3/raw.mp4                 ← per-beat recordings
    raw.mp4                           ← concatenated recording
    events.json                       ← tooltip / meta events
    composed.mp4                      ← after mascot + tooltips
```

## Security

- Real secrets live only in `.env`, which is gitignored.
- `.env.example` documents required vars without any real values.
- If you accidentally commit a key, revoke it at
  <https://platform.openai.com/api-keys> immediately.

## Layout

```
make_demo.py       — end-to-end orchestrator (plan → agents → video)
planner.py         — LLM planner + RunPlan dataclasses + fallback plan
voiceover/         — TrueForge trace viewer, artifact pages, MP3s, traces
url_agent/         — headless browser controls (page open, scroll, click)
screen_tutor/      — mascot compositor (procedural sprite + typewriter)
demo_agent/        — reference TrueForge SSE client
```
