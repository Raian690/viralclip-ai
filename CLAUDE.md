# ViralClip AI — notes for Claude Code

FastAPI + FFmpeg app that turns gaming videos / streams into vertical captioned clips. The owner runs it on Windows:
`py -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`, `uvicorn app.main:app --reload`
(or `start.bat`). Open http://127.0.0.1:8000.

## Layout
- `app/main.py` — all HTTP routes (jobs, clips, editor, publish kit, auth, live, batch).
- `app/jobs.py` — job store on disk (`data/jobs/<id>/job.json`), background workers, `_edit_worker` (draft + final export).
- `app/clipper.py` — `export_clip`: builds the ffmpeg filter graph (layout, zoom, effects, frame, glow, captions, audio, sfx).
- `app/editor.py` — the edit object: `normalize` (validates everything from the browser), caption LOOKS, `apply_style`,
  subtitle fixes, effects (`FX_KINDS`, `fx_filters`) and frames (`FRAME_STYLES`, `frame_filters`).
- `app/captions.py` — ASS subtitle builder (animations, neon halo pulse, hook, watermark).
- `app/sfx.py` — synthesized sound effects (numpy), cached as WAV in `data/sfx/`.
- `app/publish.py` — publish kit (hooks/titles/SEO), AI "watch the video" (frames + transcript, needs ANTHROPIC_API_KEY).
- `app/accounts.py` — optional accounts/plans (off unless `VIRALCLIP_AUTH=1`).
- `static/index.html` (shell + page scripts), `static/editor.js` (clip cards + editor modal), `static/style.css`.

## Rules that matter
- The browser always sends the WHOLE edit object; every new edit key must be added to `editor.normalize` (it drops unknown keys).
- Never overwrite an exported clip in place (Windows locks open files): exports use versioned names `clip_<mid>_<stamp>.mp4`.
- Draft previews are 540 px, ultrafast; final exports use the plan width.
- Effects/frames go before the `ass=` filter so captions stay on top.
- Streamer names: only from visible text or file names, never from faces.

## Tests and lint
`pip install -r requirements-dev.txt`, then `ruff check .` (config in `pyproject.toml`). CI (`.github/workflows/ci.yml`) runs ruff + the full test suite.
`python -m pytest tests -q` (~17 min, renders real ffmpeg clips from a synthetic sample). Quick run:
`python -m pytest tests/test_editor.py -q`. Don't start real background renders inside API tests (monkeypatch `jobs.start_edit`).

## Not built yet
Stripe payments, Docker/queue deployment, per-user Results page, movable cam/gameplay split line.
