# Short-form research notes (checked November 2026)

**Read this first:** almost everything published about "what makes Shorts go viral" comes from companies that sell
clipping / captioning tools. Their numbers rarely name a dataset, sample size or method. I sorted every claim into
three tiers and only built on tiers 1 and 2. **Nothing here is a guarantee of views, and the app's score is an
estimate of attention-holding patterns, not a prediction.**

## Tier 1: documented by the platform
Source: [YouTube Help – Understand your YouTube content performance](https://support.google.com/youtube/answer/12220281?hl=en)
- *Engaged views*: how many times viewers stayed to watch **past the initial seconds**, not counting loops.
- *Stayed to watch*: percentage of times viewers stayed past the initial seconds of a Short.
- *Average percentage viewed*: average share of the video watched **among those who stayed**.

Meaning for the app: two things matter and they are different. (1) Get viewers past the first seconds (the hook).
(2) Keep them to the end (pacing, no dead air, a payoff). These are the two numbers the learning loop uses.

## Tier 2: repeated by many sources, consistent with Tier 1, but not backed by published data
(treated as soft signals with modest weights)
| Advice | Sources (all vendor / creator blogs) | What I built |
| --- | --- | --- |
| Open on the point; no slow intro, greeting or dead air | [OpusClip](https://www.opus.pro/blog/ideal-youtube-shorts-length-format-retention), [ByteCap](https://www.bytecap.io/blog/optimal-short-form-video-length-retention-analysis), [BlitzCut](https://blitzcutai.com/blog/best-youtube-shorts-hooks-2026) | `retention.tighten`: skips a greeting/"so today…" intro, trims dead air at start and end; `opening_strength` signal |
| Start on the line that sets the moment up, end on the reaction/payoff | [ClipSpeed](https://www.clipspeed.ai/blog/clipping-twitch-streamers-youtube-shorts.html) | `ending_strength`: loudest part in the later half + clean sentence end |
| No sign-off ("thanks for watching", "subscribe") | ByteCap | `tighten` cuts a final sign-off line; sign-off scores low |
| Hook text visible from the first frame, short (≈5–8 words) | BlitzCut | Hook title now starts at 0.0 s, max 8 words, up to 3.2 s, then leaves |
| Hook types: result first, question/curiosity gap, number, bold claim, reaction | BlitzCut (opinion) | opener scoring: `?`, numbers, `!`, hook words, gaming reaction words ("wait", "no way", "what the"…) |
| Captions: max 2 lines, readable at arm's length, away from the bottom/right edges where platform buttons sit | [AutoClip](https://autoclip.dev/blog/auto-captions-for-clips) | safe zone: captions ≥20% above the bottom, 10% side margins |
| Layout for streamer content: facecam + gameplay split, face-tracked crop, blurred bars for full frames | ClipSpeed | already built (stack / fill / fit) |
| Long silent stretches lose viewers | OpusClip, ByteCap | `longest_gap` penalty |

## Tier 3: claims I did NOT build on (and why)
- **"Captions raise retention 15–25%"**, **"50–60% of drop-off happens in 3 s"**, **"75% viewed at 3 s"** (OpusClip, BlitzCut):
  no dataset or method given. Captions stay on because they are standard practice, not because of this number.
- **A fixed "ideal length"**: sources disagree (15–30 s vs 21–34 s vs 13 or 60 s from one third-party analysis, and
  the same article's own FAQ says there is no single ideal). The app does not hard-code a length; clip lengths
  stay 20/30/45 s windows and your own results (length table in "Learn from real results") can tell you more.
- **"A cut or zoom every 2–4 s"**: vendor advice. I did **not** add more zooms, because your own feedback was that
  unnecessary zooms and hidden gameplay hurt the clips. Zooms stay rare and only on close-up scenes.
- **Rotating colours vs one accent colour**: sources contradict each other (AutoClip says rotating colours read
  as noise; your Viral-Pop reference rotates them). Left as a style choice; test it with your own numbers.
- **Loop endings / replay boosts** and **"algorithm prioritises completion/rewatch"**: stated without support
  ([vidIQ's own breakdown](https://vidiq.com/blog/post/youtube-shorts-algorithm/) labels these as inference). Not built.
- **Revenue and "winner-take-most" claims**: unsupported marketing.

## What "learning from analytics" does and does not do
- Needs at least 15 clips with *stayed to watch* and/or *average percentage viewed*. Views alone are never used.
- It fits a heavily regularised model and **applies it only if it predicts held-out clips** (cross-validated
  correlation ≥ 0.20). Otherwise nothing changes.
- Each weight can move at most ±50%, and only slowly as data grows. One click resets everything.
- The by-style / by-layout / by-length tables are descriptive averages and are flagged when a group has fewer than 3 clips.
- Reach depends on far more than the clip (topic, posting time, channel history, platform changes). With 15–50
  clips, any pattern is weak evidence.

## Ideas not built yet
- A "cold open" format (play the peak for 1–2 s before the setup).
- Automatic A/B export of two caption variants to test with real numbers.
- Pulling analytics directly from the YouTube Analytics API (needs your sign-in; today you import a CSV or type numbers).
