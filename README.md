# ViralClip AI

[![CI](https://github.com/Raian690/viralclip-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Raian690/viralclip-ai/actions/workflows/ci.yml)

A local web app that turns long gaming videos and streams into short vertical clips with burned-in captions.

You give it a video file or a YouTube/Twitch link. It finds the moments where something happens, cuts them,
frames them for 9:16, adds word-by-word captions, and lets you fine-tune each clip in a browser editor before exporting
an MP4.

It runs on your own computer. Nothing leaves your machine unless you turn on the optional AI features.

## What it does

- **Finds moments.** It scores each part of the video on the streamer's reaction (voice much louder than their normal,
  phrases like "no way"), sudden screams, on-screen action and chat activity. Each candidate is extended to include its
  setup and reaction, and edges are moved so a clip does not end mid-sentence.
- **Frames for vertical.** It detects scene cuts and faces (YuNet). A streamer face-cam goes on top with the gameplay
  below; close-ups are followed; plain gameplay is shown whole over a blurred background.
- **Captions.** Speech is transcribed locally with faster-whisper. Captions are word-by-word with highlight, and
  there are about 20 caption looks (including glowing "neon" styles), several fonts and animations.
- **Editor.** For each clip you can change the start/end, layout and face-cam corner, caption look, size and position
  (drag on the video), fix wrong words line by line, add a hook title, add sound effects, picture effects
  (flash, shake, zoom punch, glitch, black & white…) and a frame. A low-resolution preview renders before the final export.
- **Links and live streams.** Paste a YouTube or Twitch link. Finished videos are downloaded and processed. Live
  streams are recorded in segments and moments are cut as they happen, for you to review and send to edit.
- **Publish kit.** Generates hooks, titles, a description, hashtags and a pinned comment from a short summary of the
  video. Without an API key it builds a plain version from your own words.
- **Optional accounts and plans.** Sign-in, per-plan limits and a watermark for free users. Off by default.

## How it works

```
video / link ──► ffmpeg: audio + probe ──► faster-whisper: words with timestamps
                                             │
        loudness, reactions, scene changes, chat ──► event detection + scoring ──► moments
                                                                                     │
       layout plan (faces, scene cuts) + ASS captions + effects ──► ffmpeg filter graph ──► MP4
```

- Backend: Python, FastAPI. Video work is done by FFmpeg, face detection by OpenCV, sound effects are synthesized with numpy.
- Frontend: plain HTML, CSS and JavaScript in `static/` (no build step).
- Storage: files on disk under `data/` (one folder per job). Accounts, when enabled, use SQLite.

| Path | What is there |
|---|---|
| `app/main.py` | HTTP routes |
| `app/analyze.py`, `app/events.py`, `app/signals.py` | moment detection and scoring |
| `app/transcribe.py` | speech recognition |
| `app/layout.py` | vertical framing and face finding |
| `app/clipper.py` | builds and runs the ffmpeg export |
| `app/captions.py`, `app/styles.py`, `app/editor.py` | caption looks, animations and the editor's settings |
| `app/links.py`, `app/live.py`, `app/chat.py` | YouTube/Twitch links, live recording, chat |
| `app/publish.py`, `app/llm.py`, `app/vision.py` | optional AI features |
| `app/accounts.py` | optional accounts and plans |
| `static/` | the web page and editor |
| `tests/` | automated tests (they generate their own sample video) |
| `docs/` | research notes and detailed feature notes |

## Run it locally

You need:
- Python 3.11 or newer
- FFmpeg on your PATH (`ffmpeg -version` should work)
- For YouTube links: Deno or Node.js installed (yt-dlp uses it)

```bash
git clone https://github.com/Raian690/viralclip-ai.git
cd viralclip-ai
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional, edit the settings you want
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000.

On Windows you can also double-click `start.bat` (or run `./start.sh` on macOS/Linux): the first run creates the
virtual environment and installs everything.

The first analysis downloads the Whisper speech model (about 500 MB for the default `small` model). After that it works
offline.

### Settings

All settings are optional environment variables, listed with their defaults in `.env.example`. The app reads a `.env`
file in the project folder at start-up; real environment variables take priority. The most useful ones:

| Variable | Default | Meaning |
|---|---|---|
| `VIRALCLIP_WHISPER_MODEL` | `small` | `tiny` / `base` are faster, `medium` is more accurate |
| `VIRALCLIP_OUTPUT_WIDTH` | `1440` | width of vertical clips; `1080` exports faster |
| `ANTHROPIC_API_KEY` | empty | enables the optional AI features below |
| `VIRALCLIP_LLM_REVIEW` | `off` | AI review of candidate moments (sends transcript text) |
| `VIRALCLIP_LLM_VISION` | `off` | also sends a few still frames per moment |
| `VIRALCLIP_AUTH` | `0` | `1` turns on sign-in and plans |

### Tests and lint

```bash
pip install -r requirements-dev.txt          # pytest and ruff on top of the app's packages
ruff check .                                 # lint
python -m pytest -q                          # full suite, renders real clips, about 15 minutes
python -m pytest tests/test_editor.py -q     # editor only, about 1 minute
```

The same checks run on GitHub Actions for every push to `main` and every pull request.

## Limitations

- **Moment detection is a heuristic.** It reacts to loud voices, screams, on-screen motion and chat. It does not
  understand the game, so expect some false highlights and some misses. The score is not a prediction of views.
- **Captions are only as good as the speech recognition.** Fast talk, slang and loud game audio cause mistakes; the
  editor lets you fix them by hand.
- **It is slow on a CPU.** Transcription runs roughly at real-time speed with the default model, and final exports
  use a slow, high-quality encoder setting.
- **Links:** only public videos that need no login. Twitch VOD chat replay is not supported. YouTube changes often, so
  `yt-dlp` may need updating (`pip install -U yt-dlp`).
- **AI features need your own Anthropic API key** and send text (and, if enabled, still frames) to the API. Without a
  key, those features fall back to plain versions.
- **Accounts and plans are a foundation only:** there are no payments, and the Results page is shared by all users.
- **Single machine:** there is no background queue or Docker setup for running it as a hosted service.
- You are responsible for having the rights to the videos you clip.

## Licences

Code: MIT, see `LICENSE`. Bundled fonts are under the SIL Open Font License (`fonts/licenses/`). The YuNet face
detection model is MIT licensed (`models/LICENSE_yunet.txt`).
