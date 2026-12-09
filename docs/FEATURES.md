# ViralClip AI: detailed feature notes

Longer notes on each feature, kept from development. For setup and an overview, see the main `README.md`.

## Setup (once)

1. Install Python 3.11+ and FFmpeg (`ffmpeg -version` must work in your terminal).
2. In this folder:

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

## Run

```
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

The first video you analyze downloads the Whisper speech model (~150 MB) — you need internet for that
one time. After that it works offline.

## Use

1. Drop in an MP4 (a video where someone talks works best).
2. Wait for analysis. The slowest part is transcription (roughly real-time on a normal laptop CPU
   with the default `base` model; set `VIRALCLIP_WHISPER_MODEL=tiny` for faster, `small` for more accurate).
3. Review the scored moments. Press **Preview** to watch each one.
4. Tick the ones you want, choose captions / vertical, press **Generate selected clips**.
5. Download the MP4s. They are also saved in `data/jobs/<id>/clips/`.

## Paste a link: YouTube or Twitch (live or existing video)

Paste a link in the **Paste a link** box, tick the rights box, press **Start**.

- **Live stream** (YouTube live or a Twitch channel that is live): the app records the stream in short segments and
  watches three things: loud reactions (sudden jumps in sound), busy on-screen action, and chat spikes (Twitch chat is
  read anonymously, read-only; YouTube chat via `pytchat`). When they agree, it **cuts** the moment from the buffer
  (25 s before, until it calms down). Nothing else happens yet: no captions, subtitles, sound effects or editing.
  - **Step 1, review:** each cut clip appears under the monitor with status "cut · waiting for your review".
    **Preview raw** plays the uncut clip. **Delete** removes it and its files (asks first; disabled while a clip is busy).
  - **Step 2, edit:** press **Send to edit** on the clips you want to keep. Only then are captions, subtitles, sound
    effects, vertical framing and checks applied, using the style and options you chose before starting. The result
    appears as **Preview edited** and can be downloaded.
  - Monitor buttons: **Cut last 30 s** (cut the recent buffer on demand), **Stop watching** (asks first; cut clips are kept),
    and **Remove from list** once the stream has ended. A cooldown stops one moment from making ten clips.
- **Existing video** (YouTube video, or a Twitch VOD): the app downloads it and reads the YouTube chat replay if
  there is one, then analyses it, auto-edits the best clips and gives you a zip. Progress shows under the link box.

Limits, honestly: it only works for public content that needs no login. Detection is a heuristic (loud, busy or
chat-reacting moments), not an understanding of the game, so expect false alarms and misses. Twitch VOD chat replay is not
supported. Live monitoring needs a steady connection, and the streamer's broadcast quality limits what can be cut.
You are responsible for having the right to clip what you paste.

Settings: `VIRALCLIP_MAX_MONITORS` (default 2) · `VIRALCLIP_MAX_URL_MINUTES` (default 0 = no limit).

## Smarter clip selection (research-based) and learning from real results

The score now also looks at how a clip opens (first line, energy of the first 3 s), whether it builds to a
payoff and ends cleanly, and long silent gaps. Before scoring, each moment is auto-tightened: a greeting/slow
intro, dead air and a "thanks for watching" sign-off are cut. The hook title is on screen from the first frame,
and captions stay clear of the bottom 20% and the sides where Shorts / TikTok / Reels put their buttons.

**The score is an estimate of attention-holding patterns, not a prediction of views.** Most public advice on
this comes from tool vendors without published data; `docs/RESEARCH.md` lists every source, what is
documented by YouTube, and what was deliberately NOT used.

**Learn from real results** (box at the bottom of the page): after posting, import a CSV (clip_id or title,
plus views / stayed to watch / average percentage viewed) or type the numbers in. After 15 clips with
retention numbers the app checks whether its signals predicted which clips held viewers and, only if they
predict held-out clips, nudges the weights (max ±50%). Views alone are never used. Reset any time.

## Styles and effects

Choose **Auto** and the app picks per clip: Hype (loud/fast), Gaming (game words), Chill (calm),
Clean (balanced/informative), Story (dark and moody). Or pick one yourself.
Sound effects and zoom punch-ins land on hook words, numbers, questions and exclamations.
Every style has its own bundled font (Anton, Russo One, Titan One, Bebas Neue, Abril Fatface, Poppins — all
free OFL fonts in `fonts/`, licenses in `fonts/licenses/`). Caption colours are chosen from the picture of each
clip (complementary highlight colours, white text, dark outline); untick **Match caption colours** to use the
style's own colours. Edit looks in `app/styles.py` (colours are `&HBBGGRR&`).

## Smart vertical framing (so you can see the streamer AND the gameplay)

With Layout on **Auto**, the app finds every scene cut inside a clip and frames each scene separately:
a close-up face is followed, a streamer's small face-cam is shown on top with the gameplay underneath,
and pure gameplay (maps, menus) is shown whole over a blurred background. You can also force one layout
for the whole clip with the Layout dropdown.

## Editing features

Animated word-highlight captions · 9 style presets · smart zoom on key words · audio cleanup
(noise, volume, -14 LUFS loudness) · automatic hook title + YouTube title/description/hashtags ·
sound effects. Every export is checked automatically for YouTube Shorts / TikTok / Reels
(1080x1920, 30 fps, H.264 + AAC 48 kHz, fast start, loudness, no clipping).

If captions or the face finder do not work, the page shows a **Setup check** box at the top that says
exactly what is missing.

## Optional: AI review of moments (off by default)

Set your own Anthropic API key and turn it on, and a language model reads the transcript of the best candidate moments
and judges whether each one stands alone and has a payoff. Its opinion is blended into the score (30%) and it can
suggest the on-screen hook text and title. Only transcript TEXT is sent, never the video. It costs API credits.

```
set ANTHROPIC_API_KEY=your_key_here
set VIRALCLIP_LLM_REVIEW=on
```

If the call fails, the app silently keeps the measured scores.

## Test

Tests include a simulated live stream (a file played at real speed) that must produce a clip around a loud
reaction. They take about 15 minutes in total. Run all of them with `python -m pytest -v`.


```
python -m pytest -v
```

## Project map

| File | Job |
| --- | --- |
| `app/ffmpeg_utils.py` | probe video, extract audio, detect scene cuts |
| `app/transcribe.py` | speech → text with word timestamps (faster-whisper) |
| `app/analyze.py` | finds + scores moments (read the docstring at the top) |
| `app/palette.py` | picks caption colours that fit the video's picture |
| `app/captions.py` | builds the yellow word-highlight caption file |
| `app/clipper.py` | cuts the clip, adds captions + zoom + sound effects, exports MP4 |
| `app/styles.py` | the 5 caption/effect style presets (edit these to change the look) |
| `app/vibe.py` | picks a style automatically from loudness, speed, scene brightness, keywords |
| `app/effects.py` | decides when to zoom and when to play a sound effect |
| `app/sfx.py` | creates the sound effects (whoosh, pop, impact, ding) from scratch |
| `app/layout.py` | scene-by-scene smart 9:16 framing (face finding, stack / follow / fit) |
| `app/audio.py` | audio cleanup + loudness normalisation |
| `app/titles.py` | hook title, YouTube title, description, hashtags |
| `app/social.py` | checks every export against Shorts / TikTok / Reels requirements |
| `app/health.py` | the setup check shown on the page |
| `app/retention.py` | opening / payoff / dead-air signals + auto-tighten (intro, sign-off) |
| `app/weights.py` | how much each signal counts (defaults + learned) |
| `app/performance.py` | clip library, import real results, learn from them |
| `app/links.py` | understands a pasted YouTube / Twitch link (live or video) |
| `app/live.py` | watches a live stream, detects hot moments, cuts + edits clips |
| `app/chat.py` | reads Twitch / YouTube chat and turns it into a spike score |
| `app/signals.py` | on-screen motion + reaction bursts + chat signal |
| `app/fetch.py` | downloads a pasted video and runs it through the batch pipeline |
| `app/llm.py` | optional AI review of the top moments (off by default) |
| `app/batch.py` | batch of videos: ranking across videos, coordinator, zip download |
| `app/jobs.py` | job folders + background workers |
| `app/main.py` | web API |
| `static/index.html` | the web page |

## Settings (environment variables)

`VIRALCLIP_WHISPER_MODEL` (tiny/base/small/medium) · `VIRALCLIP_LANGUAGE` (e.g. `en`) ·
`VIRALCLIP_WORKERS` (parallel workers, default 2) · `VIRALCLIP_MAX_UPLOAD_MB` · `VIRALCLIP_DATA` (where jobs are stored)

## Captions: streamer only
By default only the streamer's voice is captioned; quiet game dialogue, music and uncertain speech are dropped.
To caption everything again, start the app with `set VIRALCLIP_STREAMER_ONLY=0` (Windows) before `uvicorn`.

## Output size
Vertical clips are exported at 1440x2560 (1440p). For faster exports on a slower PC, start the app with
`set VIRALCLIP_OUTPUT_WIDTH=1080` before `uvicorn`.

## Quick start
Windows: double-click `start.bat` (first run installs everything, then opens the page). Mac/Linux: `./start.sh`.
Tick "Edit new clips automatically" to have every cut clip edited for you; you hear a beep when one is ready.

## How clips are chosen
Each moment is scored on the streamer's reaction (voice well above their own normal level, plus words like "no way", "what the", laughing or repeated "no no no"), sudden screams, on-screen action and chat. Stretches where nothing happens are pushed down. Up to 15 clips are returned per video (up to 12 from one video).

## AI highlight reviewer (optional)
Set `ANTHROPIC_API_KEY` and `VIRALCLIP_LLM_REVIEW=on` before starting. A language model then reviews the candidate moments the way a
highlight editor would: it rejects ordinary gameplay, dead air and routine talk, removes duplicates, scores 0-100, labels each moment
(clutch play, rage reaction, funny fail...), writes an accurate title, and may move the start/end (at most 12 s, under 58 s long) to catch
the setup and the payoff. If nothing is worthwhile it returns no clips. It only sees transcript text and measured signals (never the video),
and it is told never to invent events. Without the key, the built-in scoring (reactions, screams, action, chat) is used.
`GET /api/jobs/<id>/highlights.json` returns the picked moments as structured JSON (original-video timestamps, score, category, title, reason, editing notes).

### Optional frame-by-frame event detector
Add `VIRALCLIP_LLM_VISION=on` (together with the two settings above) and, before the reviewer runs, a few small still frames of each
candidate moment are sent to the model, which reports events it can see (category, factual description, audio and visual
observations, confidence 0-1) for any game genre, not just shooters. It never approves or rejects anything: the reviewer uses those
notes to make the final call. Frames are sent to the API (audio never is), so this uses more credits; it is off unless you turn it on.

### How the reviewer decides
For each candidate it weighs: how entertaining, how unexpected, how impressive the gameplay is, whether the streamer's reaction is interesting,
whether there is a payoff, whether it makes sense without the full stream, and whether people would share or replay it (each rated 0-10 in the
`criteria` field). It rejects ordinary gameplay, empty reactions, loud-but-meaningless audio, incomplete events, confusing moments and duplicates.
Each moment gets a score 0-100, a decision (approve / reject) and a factual reason; rejected moments and their reasons are listed under
`ai_review.rejected` in `highlights.json`. Quality over quantity: it may return fewer clips than the maximum.

### Clip boundary optimizer
After the reviewer approves a moment, a second model pass (on by default with the reviewer; `VIRALCLIP_LLM_BOUNDARIES=off` to skip) reads the footage around it
and names the setup, main event, reaction and payoff, then cuts from the start of the setup to the end of the payoff: the shortest cut that keeps
the whole story, 15-58 s. A rule-based guard always runs on top of any AI edit: a cut never lands in the middle of a sentence, and the length stays in range.
The story beats are in `highlights.json` / the moment's `story` field.

## What the automatic edit does (Gaming look)
Uses the approved boundaries; 9:16 with the streamer cam on top and the gameplay below; word-by-word subtitles in sync (auto-measured delay) with the
spoken word in yellow and important words staying highlighted; a subtle punch-in on the streamer panel at key words (never on the gameplay);
no added sound effects or transitions; original audio and timing untouched; MP4 at 1080p, 1440p (default) or 4K (pick "Size" next to Send to edit).
Silence is trimmed at the start and end of a clip. Silent gaps in the middle are left alone on purpose: they can hold gameplay action.

## Complete-event highlights (fixes false highlights and cut-off clips)

Why the old search went wrong, and what changed (`app/events.py`, wired into `app/analyze.py`):

| Problem | Cause in the old code | Fix |
|---|---|---|
| False highlights | fixed 20/30/45 s windows scored as an *average*; loud or talkative stretches scored well on their own | an event must **stand out from its own surroundings** and be backed by a streamer reaction, burst or chat spike. Volume alone and constant on-screen motion are rejected with a reason |
| Missed highlights | a short real event was diluted by the quiet seconds in its window; the 30 % overlap rule dropped neighbours | per-second activity curve; its **peaks** are the candidates, measured against the local normal (a quiet stretch can still have a clear event) |
| Missing beginning / ending | window edges were snapped to speech only (silent gameplay has none); `retention.tighten` trimmed up to 3 s of "dead air" that was the build-up or aftermath | every event is grown into `setup_start → event_start → peak_time → reaction_end` and keeps its setup and aftermath; dead-air trimming is off for event clips |
| Cut before the event finishes | nothing checked the finished edges; live clips over 55 s did `start = end - 55`, throwing away the **beginning** | **final verification**: if the action is still going at an edge, or the edge is inside a sentence, more context is retrieved (edge moves out, check repeats). Live: the end waits for the action to finish when footage exists, and the length cap gives up pre-roll first |

If the video itself ends (or has not been recorded yet) while the event is still going, the clip is marked
`needs_more_video: true` and `complete_event_verified: false` with the reason in `missing_context`.
It is **not** silently called complete. Weak candidates go to `rejected_candidates` with a `rejection_reason`;
the app never fills a quota. Plain sliding windows are kept only as a supplement (they need a score of 45+
and real evidence, and go through the same edge verification). Set `VIRALCLIP_EVENTS=off` for the old search.

`GET /api/jobs/<id>/highlights.json` returns, per clip, `event` with: `candidate_id, is_highlight, highlight_score,
event_summary, setup_start, event_start, peak_time, reaction_end, final_clip_start, final_clip_end,
complete_event_verified, missing_context, needs_more_video, rejection_reason` plus the seven 0-100 scores,
`boundaries`, `completeness`. All times are absolute source seconds (`timeline_convention`).

## Gaming look: opening effect and caption animations (measured from reference clips)

**Opening effect** (`app/intro.py`; pick "Intro: ..." on the clip card or send `intro`; `VIRALCLIP_INTRO=off` disables all). Both
looks were measured frame by frame from your reference clips. In both, the captions stay sharp and vivid (the effect sits under them).
- `zoom` (default, the LUCIA clip): the face cam starts ~2.1x zoomed in and settles in ~0.35 s; the gameplay starts ~1.4x zoomed with
  radial zoom-blur streaks that fade in ~0.3 s; the split line starts at ~42 % of its height and slides down (ease-out, ~0.4 s).
  Needs the stacked layout; other layouts get `flash`.
- `flash` (the SPEED clip): the picture starts heavily blurred (held ~0.12 s, sharp by ~0.18 s) and blown out / washed out, settling over ~0.5 s,
  with a small focus snap. Works on dark footage too.
- `none`.

**Caption animations** (pick "Captions: ..." on the clip card, or send `anim` with the edit request):
- `single` (default): one big word at a time, colour changes per word (cyan / green / yellow / white), each word blurs in and pops as it is said.
- `type`: typewriter. A short phrase on one line; every letter appears as it is said and keeps its place.
- `glow`: words join the line one by one, fading in blurred, starting yellow and settling into the line colour, with a soft glow.
- `lines`: the earlier two steady lines where words appear when said.

Live clips now also receive the font, cam corner, caption delay, output size and animation you pick on the card
(they were silently dropped before, so those pickers had no effect on live clips).

**Captions with holes:** after transcribing, every stretch of 3 s or more with no words where the audio is as loud as his normal voice is transcribed again (voice-activity filter off) and the result added (`VIRALCLIP_FILL_GAPS=off` disables). Anything dropped as "not the streamer" is listed under `dropped` in `/api/jobs/<id>/transcript`.


## Editing a clip (edit clip · reframing · subtitles · edit hook)

Every finished clip (uploaded video, pasted link, or a live clip you sent to edit) has four buttons under it:

- **subtitles**: 18 caption presets, UPPERCASE on/off, dim inactive words, position (top / middle / bottom), size S–XL, one word at a time,
  reveal word by word, animation (pop, glow, box, none, typewriter, big word, two lines), font, and **edit text** to fix wrong words.
- **edit hook**: the title shown from the first frame: text (with quick ideas), position (top / under the cam / middle / bottom),
  look (classic, white box, yellow), how long it stays and its size. Turn it off or empty it to get the automatic one.
- **reframing**: layout (auto, cam on top + gameplay, follow the face, whole screen), where the streamer cam is, opening effect.
- **edit clip**: trim the start and end (up to 30 s either way, so a clip cut too early can be extended), smart zoom, sound effects, audio cleanup.

The window shows a small, fast **preview** of your choices (auto preview can be switched off) and **Apply & export** renders the real clip.
If an export fails, the old clip is kept. Server side: `app/editor.py`, `POST /api/jobs/<id>/clips/<mid>/edit` (`draft: true` = preview),
`GET /api/jobs/<id>/clips/<mid>/editor`.

## Accounts, plans and limits (for selling the app)

Off by default, so the local app works exactly as before. Start the server with `VIRALCLIP_AUTH=1` to turn it on:

- Sign up / sign in screen; every user only sees their own uploads, links, live watches and clips.
- Plans in `app/accounts.py` (`PLANS`): **Free** (10 clips a month, videos up to 30 min, watermark on the clips, 1080 px, no live),
  **Creator** and **Pro** (no watermark, more clips, longer videos, live clipping, bigger output). Edit the numbers freely.
- Clips are counted when they are first rendered; editing a clip again is free.
- The watermark text is `VIRALCLIP_WATERMARK`. Use `VIRALCLIP_SECURE_COOKIES=1` when the site runs on https.
- Payments (Stripe) and deployment (Docker, background queue) are the next steps; until then change a user's plan with
  `accounts.set_plan(user_id, "creator")`.
- Not yet per-user: the "Results" (learn from real results) page shares one store, so keep it for your own use.

## Fixing subtitles line by line

Open a clip, press **subtitles**, and scroll to *Edit the words*. Every caption line has its time (click it to jump there) and a text box.
Change only the lines that are wrong: the rest keep their timing. **Add a line here** types a caption where nothing was heard (it uses the
current video time); **Listen again** re-runs speech recognition on the clip; the ↺ button puts a line back to what was heard. The preview
updates by itself and **Apply & export** renders the final clip.

## Presets gallery and moving things on the video

- **presets** tab: a real picture of *your* clip in every style preset (Hype, Gaming, Streamer, Chill…). The pictures appear one by one; click one to switch the clip to that preset (your own tweaks are cleared). "Refresh pictures" redraws them after you change the hook.
- **Drag to place**: in the *subtitles* and *edit hook* tabs, dashed boxes sit on the video preview. Drag the "subtitles" box or the "hook" box anywhere; double-click a box to put it back. The preview updates and the export uses the exact spot.

## Publish kit (hooks, titles, SEO text for any game)

Open the **Publish kit** tab, type the game, what happens in the video, the video type and (optionally) the audience.
You get 5 hooks, 10 titles, an SEO description, a short description, hashtags, keywords, a pinned comment and 5 thumbnail
texts, plus a "best pick" with the reason. Every block has a Copy button.
With `ANTHROPIC_API_KEY` set the copy is written by the model (only the text you typed is sent); without it a plain
template version is built from your own words. Either way nothing is invented beyond what you typed.

## Effects tab (sounds, picture effects, frames)

In the editor, open **effects**:
- **Sound effects**: 10 built-in sounds (whoosh, pop, impact, ding, riser, deep boom, click, camera shutter, coin, glitch),
  all synthesized by the app, so there are no licence worries. Move the video to a moment, press "+ Add at playhead",
  then change the time or the volume. "▶" plays the sound.
- **Picture effects**: white flash, shake, zoom punch, glitch, black & white, blur, dark edges, invert, film grain,
  each with a start and end time.
- **Frame**: solid, neon, double line, corner brackets or cinema bars, with a colour and a thickness.
Effects and frames are drawn under the captions, so text stays readable.
