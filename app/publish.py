"""Publish kit: hooks, titles, SEO description, hashtags, keywords, pinned comment and thumbnail text for ANY game.

Two ways to get the kit:
  * With ANTHROPIC_API_KEY set, a language model writes it from what the person typed (game, what happens, video type,
    audience). The prompt forbids inventing events or misleading clickbait.
  * Without a key, a simple template writer builds a plain version from the same words. It only re-uses what the person
    typed, so it never invents anything, but it is less polished.
Only the text typed into the form is sent to the API (never video or audio).
"""
import json
import os
import re

from . import config, llm

TYPES = ("Let's Play", "Highlights", "Funny moments", "Challenge", "Guide / tutorial", "Review", "Speedrun", "Short / clip", "Stream highlights")
SYSTEM = (
    "You are a world-class YouTube Gaming Content Strategist, Viral Hook Writer and SEO Description Specialist. Create engaging, "
    "curiosity-driven hooks, titles and SEO descriptions for gaming videos. Write naturally, like a human, exciting and tailored "
    "to the specific game. NEVER invent gameplay events, results, names or numbers that are not in the summary you are given, and "
    "never use misleading clickbait: every hook and title must be something the video really delivers. Reply with JSON only.")
KEYS = ("hooks", "titles", "description", "short_description", "hashtags", "keywords", "pinned_comment", "thumbnail_text", "best_hook", "best_title", "why")


def _clip(v, n):
    return re.sub(r"\s+", " ", str(v or "")).strip()[:n]


def clean_input(game, summary, video_type, audience, streamer="") -> dict:
    return {"streamer": _clip(streamer, 80), "game": _clip(game, 80), "summary": _clip(summary, 2500), "type": _clip(video_type, 40) or "Highlights", "audience": _clip(audience, 160)}


def _ask(inp) -> dict:
    prompt = (
        f"Game: {inp['game']}\n{'Streamer / creator: ' + inp['streamer'] + chr(10) if inp.get('streamer') else ''}Video type: {inp['type']}\nWhat happens in the video: {inp['summary']}\n"
        f"Target audience: {inp['audience'] or 'general gaming viewers'}\n\n"
        "Return ONE JSON object with exactly these keys:\n"
        '{"hooks": [5 opening lines (first 3 seconds, spoken or on screen), each different in angle], '
        '"titles": [10 clickable titles, max 70 characters, honest], "description": "professional SEO description, 150-250 words, '
        'keywords early, a short chapter-free summary, a call to action", "short_description": "1-2 sentences", '
        '"hashtags": [10-15 relevant hashtags starting with #], "keywords": [15-25 SEO keywords / search phrases], '
        '"pinned_comment": "engaging comment that invites replies", "thumbnail_text": [5 ideas, max 4 words each], '
        '"best_hook": "one of the hooks", "best_title": "one of the titles", "why": "1-2 sentences on why these two"}')
    data = llm._post({"model": config.LLM_MODEL, "max_tokens": 3000, "system": SYSTEM, "messages": [{"role": "user", "content": prompt}]})
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in the reply")
    return json.loads(m.group(0))


def _fit(text, n):
    """Cut at a word boundary (no half words)."""
    text = _clip(text, 400)
    if len(text) <= n:
        return text
    ws = text[:n].rsplit(" ", 1)[0].split()
    while len(ws) > 3 and ws[-1].lower().strip(",;:-") in ("while", "and", "the", "a", "an", "to", "of", "for", "with", "but", "my", "in", "on", "at", "when", "that"):
        ws.pop()
    return " ".join(ws).rstrip(",;:-")


def _tag(s):
    return "#" + re.sub(r"[^A-Za-z0-9]", "", s.title())


def _template(inp) -> dict:
    g, s, t = inp["game"] or "this game", inp["summary"], inp["type"]
    first = re.split(r"(?<=[.!?])\s+", s)[0] if s else ""
    short = _fit(first.rstrip(".!? "), 60) or f"my {t.lower()}"
    hooks = [f"This is what happened in {g}.", f"Watch this {g} moment: {short}.", f"You need to see this {g} clip.",
             f"I did not expect this in {g}.", f"The story: {short}."]
    titles = [_fit(x, 70) for x in [f"{g}: {short}", f"{g} {t} - {short}", f"{short} ({g})", f"What happened in {g}",
              f"{g} {t} you should watch", f"{g}: the moment that changed my run" if s else f"{g} {t}",
              f"My best {g} {t.lower()}", f"{g} - watch till the end", f"{t} in {g}", f"{g} gameplay: {short}"]]
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9']+", f"{g} {s}") if len(w) > 3]
    kw = list(dict.fromkeys([g.lower(), f"{g.lower()} gameplay", f"{g.lower()} {t.lower()}", f"{g.lower()} 2026", *words]))[:20]
    tags = list(dict.fromkeys([_tag(g), "#Gaming", "#Gameplay", _tag(t), "#YouTubeGaming", *[f"#{w}" for w in words[:6]]]))[:12]
    desc = (f"{short}\n\nIn this {t.lower()} of {g}: {_clip(s, 400)}\n\nIf you enjoyed it, like the video and subscribe for more {g} content."
            f"\n\n{' '.join(tags)}")
    return {"hooks": hooks, "titles": titles, "description": desc, "short_description": _clip(f"{g} {t.lower()}: {short}", 150),
            "hashtags": tags, "keywords": kw, "pinned_comment": f"What was your favourite moment? Tell me in the comments, and what should I play next in {g}?",
            "thumbnail_text": ["WATCH THIS", "NO WAY", f"{g.upper()[:14]}", "WHAT HAPPENED", "MY BEST RUN"],
            "best_hook": hooks[1], "best_title": titles[0],
            "why": "Built from your own words only (no AI key is set), so it stays accurate but plain. Add ANTHROPIC_API_KEY for polished copy."}


def _tidy(out, inp) -> dict:
    """Keep only the known keys, strings trimmed, lists capped. The model's text is untrusted."""
    def lst(k, n, ln):
        v = out.get(k) if isinstance(out, dict) else None
        return [_clip(x, ln) for x in v if _clip(x, ln)][:n] if isinstance(v, list) else []
    res = {"hooks": lst("hooks", 5, 200), "titles": lst("titles", 10, 100), "hashtags": lst("hashtags", 15, 40), "keywords": lst("keywords", 25, 60),
           "thumbnail_text": lst("thumbnail_text", 5, 40)}
    res["hashtags"] = [h if h.startswith("#") else "#" + h.lstrip("#") for h in res["hashtags"]]
    for k, n in (("description", 5000), ("short_description", 300), ("pinned_comment", 600), ("best_hook", 200), ("best_title", 100), ("why", 400)):
        res[k] = str((out or {}).get(k) or "").strip()[:n]
    if not (res["hooks"] and res["titles"] and res["description"]):
        raise ValueError("incomplete answer")
    res["best_hook"] = res["best_hook"] or res["hooks"][0]
    res["best_title"] = res["best_title"] or res["titles"][0]
    return res


def generate(game, summary, video_type="", audience="", streamer="") -> dict:
    inp = clean_input(game, summary, video_type, audience, streamer)
    if not inp["game"] or not inp["summary"]:
        raise ValueError("Tell me the game and what happens in the video.")
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return {**_tidy(_ask(inp), inp), "source": "ai"}
        except Exception as e:                       # no network, bad key, odd answer: fall back, say so
            return {**_template(inp), "source": "template", "note": f"AI writer unavailable ({type(e).__name__}); showing the plain version."}
    return {**_template(inp), "source": "template"}


# ------------------------------------------------------------------ let the AI find out what happens in a video
def _spoken(transcript, windows, limit=3500) -> str:
    lines = []
    for lo, hi in windows:
        txt = " ".join(s["text"].strip() for s in (transcript or {}).get("segments", []) if s["end"] > lo and s["start"] < hi).strip()
        if txt:
            lines.append(txt)
    return _clip(" … ".join(lines), limit)


def _guess_game(filename) -> str:
    name = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", str(filename or ""))
    name = re.sub(r"[_\-]+", " ", name)
    return _clip(name, 60) if re.search(r"[A-Za-z]{3}", name) and len(name) < 60 else ""


def describe(transcript, windows, filename="", frames=None, source_title="") -> dict:
    """{"game", "streamer", "summary", "type", "source"} found from the video: the FRAMES (what is on screen: game, HUD, the
    streamer's cam, on-screen text and reactions) plus what is SAID. Frames are [(seconds, jpeg bytes)]."""
    import base64
    text = _spoken(transcript, windows)
    frames = frames or []
    if not text and not frames:
        raise ValueError("No speech and no picture could be read from this video. Type what happens instead.")
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            head = (f"These are still frames (with their time) and the automatic speech transcript (may contain mistakes) of the best "
                    f"moments of a gaming video or stream{' called ' + _clip(source_title or filename, 100) if (source_title or filename) else ''}. "
                    "Work out, like an editor watching it would: which GAME it is (from the HUD, menus, logos, on-screen text), who the STREAMER "
                    "is (ONLY from a visible name, watermark, caption, channel text or the file name; NEVER from a face: if no name is visible, "
                    'leave it empty and just describe them, e.g. "streamer on webcam"), the SITUATION (what is going on in the game and in the '
                    "stream, the stakes), what HAPPENS in order, and the streamer's REACTIONS. Use only what the frames and words show; never "
                    "invent events, names or results; say so when the evidence is thin.\n"
                    'Reply JSON only: {"game": "" if unknown, "streamer": "" if no name is visible, "summary": "4-6 factual sentences: the situation, '
                    f'what happens, the reaction", "type": one of {list(TYPES)}}}\n\nTranscript:\n{text or "(no speech)"}\n\nFrames:')
            content = [{"type": "text", "text": head}]
            for t, jpg in frames[:8]:
                content += [{"type": "text", "text": f"Frame at {t}s:"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(jpg).decode()}}]
            data = llm._post({"model": config.LLM_MODEL, "max_tokens": 900, "system": SYSTEM, "messages": [{"role": "user", "content": content}]})
            raw = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            d = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            typ = d.get("type") if d.get("type") in TYPES else "Highlights"
            if _clip(d.get("summary"), 2500):
                return {"game": _clip(d.get("game"), 80) or _guess_game(filename), "streamer": _clip(d.get("streamer"), 80),
                        "summary": _clip(d.get("summary"), 2500), "type": typ, "source": "ai", "frames": len(frames[:8])}
        except Exception as e:
            return {**_plain(text, filename), "note": f"AI unavailable ({type(e).__name__}); used the plain transcript."}
    return _plain(text, filename)


def _plain(text, filename) -> dict:
    return {"game": _guess_game(filename), "streamer": "", "summary": _clip(text, 700), "type": "Highlights", "source": "transcript",
            "note": "Plain version: this is only what was said. Add ANTHROPIC_API_KEY and the AI will also look at the picture (game, streamer, situation)."}
