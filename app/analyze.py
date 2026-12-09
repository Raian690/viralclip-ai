"""Find the most "clippable" moments in a video and score them 0-100.

How it works (all explainable, no black box):
  1. Slide a window (20s / 30s / 45s long) across the video every few seconds.
  2. For each window, measure five signals, each from 0 to 1:
       energy   - how loud the audio is compared with the rest of THIS video
       dynamics - loud peaks and variation (excited delivery, laughter, shouting)
       speech   - how densely people are talking (words per second)
       hook     - hook words ("secret", "never", "why"), questions, exclamations, numbers
       cuts     - how many visual scene changes happen
  3. Combine them with weights, subtract a penalty for dead air, scale to 0-100.
  4. Snap the window edges to sentence boundaries so clips don't cut mid-word.
  5. Keep the best windows that don't overlap each other.
"""
import re
import wave

import json

import numpy as np

from . import boundaries, config, events, ffmpeg_utils, llm, retention, signals, transcribe, vision, weights

HOOK_WORDS = [
    "secret", "never", "always", "worst", "best", "crazy", "insane", "unbelievable", "incredible",
    "shocking", "wow", "truth", "mistake", "biggest", "number one", "free", "stop", "wait", "listen",
    "imagine", "nobody", "everyone", "money", "story", "reason", "why", "how to", "what if",
    "the problem", "here's the thing", "you won't believe", "game changer", "changed my life",
    "actually", "really", "honestly", "literally", "amazing", "terrible", "dangerous", "warning",
]
_HOOK_RE = re.compile("|".join(r"\b" + re.escape(w) + r"\b" for w in HOOK_WORDS))
# what a streamer says when something just happened: rage, shock, hype, laughing, disbelief
REACTION_PHRASES = [
    "oh my god", "oh my gosh", "what the", "wtf", "no no no", "no way", "are you kidding", "are you serious", "you're kidding",
    "let's go", "lets go", "let's gooo", "yes yes", "i can't believe", "i cant believe", "what was that", "how did", "bro",
    "dude", "come on", "get out", "shut up", "i'm dead", "im dead", "i hate this", "this is so", "that's insane", "thats insane",
    "clip that", "clip it", "oh no", "oh shit", "holy", "damn", "fuck", "fucking", "shit", "bullshit", "ridiculous", "unreal",
    "let me out", "i quit", "no no", "help", "scared", "run", "die", "dead", "haha", "hahaha", "lol", "lmao", "screaming",
]
_REACT_RE = re.compile("|".join(r"(?<!\w)" + re.escape(w) + r"(?!\w)" for w in REACTION_PHRASES))


def reaction_words_score(text: str) -> float:
    """0-1 from what was SAID: reaction phrases, repeated words ("no no no no"), exclamations."""
    t = text.lower()
    hits = len(_REACT_RE.findall(t))
    toks = re.findall(r"[a-z']+", t)
    repeats = sum(1 for a, b in zip(toks, toks[1:]) if a == b and len(a) > 1)
    return float(np.clip((hits + repeats + 0.5 * t.count("!")) / 4.0, 0, 1))


_NUM_RE = re.compile(r"\b\d[\d,.%]*\b")


# ---------------------------------------------------------------- audio signal
def loudness_per_second(wav_path) -> np.ndarray:
    """RMS loudness for each second of audio, read in small chunks to keep memory low."""
    values = []
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        while True:
            raw = w.readframes(sr)
            if not raw:
                break
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            values.append(float(np.sqrt(np.mean(x * x))) if len(x) else 0.0)
    return np.array(values, dtype=np.float32)


# ---------------------------------------------------------------- text signal
def hook_score(text: str, opener: str) -> float:
    t = text.lower()
    hits = len(set(_HOOK_RE.findall(t)))
    questions = text.count("?")
    excls = text.count("!")
    nums = len(_NUM_RE.findall(t))
    raw = 0.15 * min(hits, 4) + 0.10 * min(questions, 2) + 0.08 * min(excls, 3) + 0.05 * min(nums, 3)
    o = opener.lower()
    if "?" in opener or _HOOK_RE.search(o):
        raw += 0.2  # a strong first few seconds matters most for short-form video
    return float(min(1.0, raw))


def _words(transcript):
    for seg in transcript["segments"]:
        for w in seg.get("words") or []:
            yield w


# ---------------------------------------------------------------- windowing
def _window_features(start, end, norm_loud, word_starts, segments, cuts, words=(), motion=None, motion_ref=0.0,
                     bursts=None, chat=None, chat_ref=0.0, emotion=None):
    a, b = int(start), max(int(start) + 1, int(np.ceil(end)))
    chunk = norm_loud[a:b]
    if len(chunk) == 0:
        chunk = np.zeros(1, dtype=np.float32)
    dur = max(1.0, end - start)

    energy = float(np.clip(chunk.mean(), 0, 1))
    dynamics = float(np.clip(chunk.std() * 3.0, 0, 1))
    silence = float((chunk < 0.12).mean())

    n_words = int(((word_starts >= start) & (word_starts < end)).sum())
    speech = float(np.clip((n_words / dur) / 3.5, 0, 1))

    texts = [s["text"] for s in segments if s["end"] > start and s["start"] < end]
    opener = " ".join(s["text"] for s in segments if s["end"] > start and s["start"] < start + 8)
    hook = hook_score(" ".join(texts), opener)

    n_cuts = sum(1 for c in cuts if start <= c < end)
    cut_score = float(np.clip((n_cuts / dur) * 10 / 3.0, 0, 1))  # ~3 cuts per 10s = max

    gap = retention.longest_gap(start, end, words) if words else 0.0
    voice = signals.window_emotion(emotion, start, end)
    said = reaction_words_score(" ".join(texts)) if texts else 0.0
    # the streamer reacting: a voice well above their normal, backed up by what they said (either one can carry it)
    react = None if voice is None and not texts else float(np.clip(max(voice or 0.0, 0.7 * said) * 0.75 + 0.25 * min(voice or 0.0, said), 0, 1))
    return {"react": react, "energy": energy, "dynamics": dynamics, "speech": speech,
            "hook": hook, "cuts": cut_score, "silence": silence,
            "open": retention.opening_strength(start, end, segments, norm_loud),
            "payoff": retention.ending_strength(start, end, segments, norm_loud),
            "gap": round(gap, 2),
            "motion": signals.window_motion(motion, start, end, motion_ref),
            "burst": signals.window_bursts(bursts, start, end),
            "chat": signals.window_chat(chat, start, end, chat_ref)}


def combine(f: dict, has_speech: bool) -> float:
    w = weights.current(has_speech)
    use = [k for k in w if f.get(k) is not None]            # a signal that could not be measured is left out
    total = sum(w[k] for k in use) or 1.0
    s = sum(w[k] * f[k] for k in use) / total
    # dead air is a retention killer: penalise silence overall and any long gap between spoken words
    gap_pen = float(np.clip((f.get("gap", 0.0) - 1.5) / 3.0, 0, 1))
    s *= 1.0 - 0.5 * f["silence"] - 0.25 * gap_pen
    # nothing is actually happening (no reaction, no scream, no action, no chat): do not pick it just for being talky
    quiet = max(f.get("react") or 0.0, f.get("burst") or 0.0, f.get("chat") or 0.0, f.get("motion") or 0.0)
    if f.get("react") is not None and quiet < 0.3:
        s *= 0.7
    elif (f.get("react") or 0.0) >= 0.5:
        s *= 1.0 + 0.25 * f["react"]                 # a real streamer reaction is the best clip material
    return float(np.clip(s, 0, 1) * 100)


def _snap(start, end, segments, duration):
    """Move the edges to the nearest sentence boundary (within 4s) so clips start/end cleanly."""
    if segments:
        starts = [s["start"] for s in segments]
        ends = [s["end"] for s in segments]
        ns = min(starts, key=lambda x: abs(x - start))
        ne = min(ends, key=lambda x: abs(x - end))
        if abs(ns - start) <= 4:
            start = ns
        if abs(ne - end) <= 4:
            end = ne
    start = max(0.0, start - 0.2)
    end = min(duration, end + 0.3)
    return start, end


def _reasons(f, has_speech):
    r = []
    if f["energy"] > 0.6:
        r.append("High-energy audio")
    if f["dynamics"] > 0.5:
        r.append("Strong loud peaks / excited delivery")
    if has_speech and f["speech"] > 0.6:
        r.append("Fast, dense speech")
    if has_speech and f["hook"] > 0.3:
        r.append("Hook words, questions or numbers")
    if f["cuts"] > 0.5:
        r.append("Lots of visual cuts")
    if (f.get("motion") or 0) > 0.6:
        r.append("Lots of on-screen action")
    if (f.get("react") or 0) > 0.5:
        r.insert(0, "Streamer reaction (rage / excitement / shock)")
    if (f.get("chat") or 0) > 0.6:
        r.append("Chat went wild")
    if (f.get("burst") or 0) > 0.4:
        r.append("Reaction beat (sudden scream / laugh / shout)")
    if f.get("open", 0) > 0.55:
        r.append("Strong opening (first seconds grab attention)")
    if f.get("payoff", 0) > 0.7:
        r.append("Builds to a peak near the end (setup then payoff)")
    if f.get("gap", 0) > 2.5:
        r.append("Warning: a long silent gap inside (viewers may swipe)")
    return r or ["Steady, solid content"]


def guess_category(f: dict) -> str:
    """Rule-based label used when no AI reviewer is on. Only says what the measured signals actually show."""
    react, burst, motion, chat = (f.get(k) or 0.0 for k in ("react", "burst", "motion", "chat"))
    if react > 0.6 and burst > 0.3:
        return "rage_reaction"
    if react > 0.6:
        return "emotional_reaction"
    if burst > 0.4 and motion > 0.5:
        return "shocking_moment"
    if motion > 0.7 and (f.get("dynamics") or 0) > 0.5:
        return "close_call"
    if chat > 0.6:
        return "memorable_interaction"
    return "other"


def find_moments(duration, loud, transcript, cuts, max_moments=None, motion=None, bursts=None, chat=None, emotion=None, report=None) -> list:
    max_moments = max_moments or config.MAX_MOMENTS
    segments = transcript["segments"]
    has_speech = bool(segments)
    word_starts = np.array([w["start"] for w in _words(transcript)], dtype=np.float32)

    ref = float(np.percentile(loud, 95)) if len(loud) else 0.0
    norm = np.clip(loud / ref, 0, 1.2) if ref > 1e-6 else np.zeros_like(loud)

    if duration >= 60:
        lengths = [L for L in config.CLIP_LENGTHS if L <= duration]
    else:  # short source: use clip lengths relative to the video so we can still find several moments
        lengths = sorted({max(5.0, round(duration * f)) for f in (0.35, 0.5, 0.7)})
        lengths = [L for L in lengths if L <= duration] or [duration]
    all_words = list(_words(transcript))
    chat_ref = float(np.percentile(np.convolve(chat, np.ones(5), mode='same'), 95)) if chat is not None and len(chat) else 0.0
    motion_ref = float(np.percentile(motion, 95)) if motion is not None and len(motion) else 0.0

    def candidate(t0, t1):
        """Snap to sentence edges, cut intro / dead air / sign-off, THEN measure and score that exact clip."""
        s0, e0 = _snap(t0, t1, segments, duration)
        (s0, e0), notes = retention.tighten(s0, e0, segments, all_words, duration, trim_dead_air=not config.EVENT_DETECTION)
        f = _window_features(s0, e0, norm, word_starts, segments, cuts, all_words, motion, motion_ref, bursts, chat, chat_ref, emotion)
        return combine(f, has_speech), s0, e0, f, notes

    def moment(score, s, e, f, notes, rec=None):
        preview = " ".join(x["text"] for x in segments if x["end"] > s and x["start"] < e).strip()
        m = {
            "start": round(s, 2), "end": round(e, 2), "duration": round(e - s, 2),
            "score": round(score, 1),
            "reasons": _reasons(f, has_speech),
            "category": guess_category(f),
            "edits": notes,
            "preview": (preview[:180] + "…") if len(preview) > 180 else preview,
            "breakdown": {k: (round(v, 2) if v is not None else None) for k, v in f.items()},
        }
        if rec is not None:
            m["event"] = rec
        return m

    def overlaps(s, e, others):
        for c in others:
            if min(e, c["end"]) - max(s, c["start"]) > 0.3 * min(e - s, c["end"] - c["start"]):
                return True
        return False

    chosen, rejected, hot_sm = [], [], None
    if config.EVENT_DETECTION and duration >= 12:
        # 1) event-based detection: complete events (setup -> peak -> reaction) with verified edges
        hot, parts = events.build_curve(duration, norm, segments, motion, motion_ref, bursts, chat, chat_ref, emotion)
        hot_sm = events._moving(hot, 3)
        accepted, rejected = events.detect(duration, hot, parts, segments, all_words,
                                           lambda a, b: _window_features(a, b, norm, word_starts, segments, cuts, all_words, motion, motion_ref, bursts, chat, chat_ref, emotion),
                                           max_moments)
        for rec in accepted:
            s0, e0 = rec["final_clip_start"], rec["final_clip_end"]
            f = _window_features(s0, e0, norm, word_starts, segments, cuts, all_words, motion, motion_ref, bursts, chat, chat_ref, emotion)
            notes = ["Complete event kept: setup, peak and reaction"]
            if rec["context_retrievals"]:
                notes.append(f"Edges moved out {rec['context_retrievals']}x so the action is not cut off")
            if rec["merged_detections"] > 1:
                notes.append("Merged overlapping detections of the same event")
            if rec["missing_context"]:
                notes.append("Not fully verified: " + rec["missing_context"])
            chosen.append(moment(0.5 * rec["highlight_score"] + 0.5 * combine(f, has_speech), s0, e0, f, notes, rec))

    # 2) classic sliding windows: a fallback / supplement. They only add a clip when something real backs them up,
    #    and their edges go through the same verification so they are not cut mid-action.
    candidates = []
    for L in lengths:
        t = 0.0
        while t + L <= duration + 1e-6:
            candidates.append(candidate(t, t + L))
            t += config.WINDOW_STEP
        if duration - L > 0 and (duration - L) % config.WINDOW_STEP:  # make sure the very end is covered
            candidates.append(candidate(duration - L, duration))

    candidates.sort(key=lambda c: c[0], reverse=True)
    for score, s, e, f, notes in candidates:
        if len(chosen) >= max_moments:
            break
        if e - s < min(10.0, duration * 0.3):
            continue
        if overlaps(s, e, chosen):
            continue
        rec = None
        if hot_sm is not None:
            support = sum(1 for k in ("react", "burst", "motion", "chat") if (f.get(k) or 0) >= events.CORROBORATION)
            if score < config.WINDOW_FILL_MIN_SCORE or support == 0:
                continue                         # loud / talkative alone is not a highlight
            s, e, info = events.verify(s, e, float(hot_sm[int(s):int(np.ceil(e))].max()) if e > s else 0.0, hot_sm, segments, all_words, duration, base=float(np.median(hot_sm)))
            if e - s > events.MAX_EVENT_SECONDS:
                e = s + events.MAX_EVENT_SECONDS
            if overlaps(s, e, chosen):
                continue
            f = _window_features(s, e, norm, word_starts, segments, cuts, all_words, motion, motion_ref, bursts, chat, chat_ref, emotion)
            notes = list(notes) + (["Not fully verified: " + "; ".join(info["missing"])] if info["missing"] else [])
        chosen.append(moment(score, s, e, f, notes, rec))

    chosen.sort(key=lambda m: m["score"], reverse=True)
    for i, m in enumerate(chosen, 1):
        m["id"] = f"m{i}"
        m["rank"] = i
        if m.get("event"):
            m["event"]["candidate_id"] = m["id"]
    if report is not None:
        report["hot_sm"] = hot_sm
        report["rejected_candidates"] = [{"candidate_id": r["candidate_id"], "final_clip_start": r["final_clip_start"],
                                          "final_clip_end": r["final_clip_end"], "highlight_score": r["highlight_score"],
                                          "event_summary": r["event_summary"], "rejection_reason": r["rejection_reason"]}
                                         for r in rejected]
    return chosen


# ---------------------------------------------------------------- full pipeline
def analyze_video(video_path, workdir, progress=None) -> dict:
    """Run the whole analysis. `progress(percent, message)` is called along the way."""
    def tell(pct, msg):
        if progress:
            progress(pct, msg)

    tell(2, "Reading video info")
    info = ffmpeg_utils.probe(video_path)
    duration = info["duration"]

    wav = workdir / "audio.wav"
    if info["has_audio"]:
        tell(8, "Extracting audio")
        ffmpeg_utils.extract_audio(video_path, wav)
        loud = loudness_per_second(wav)
    else:
        loud = np.zeros(int(np.ceil(duration)), dtype=np.float32)

    tell(14, "Detecting scene changes")
    cuts = ffmpeg_utils.scene_changes(video_path)
    tell(17, "Measuring on-screen action")
    try:
        motion = signals.motion_per_second(video_path, duration)
    except Exception:  # noqa: BLE001 - an extra signal must never break the analysis
        motion = None
    try:
        bursts = signals.reaction_bursts(wav) if info["has_audio"] else []
    except Exception:  # noqa: BLE001
        bursts = None
    try:
        emotion = signals.voice_emotion(wav, duration) if info["has_audio"] else None
    except Exception:  # noqa: BLE001
        emotion = None

    if info["has_audio"]:
        tell(20, "Transcribing speech (the slowest step)")
        hint_file = workdir / "hint.txt"                 # the stream title, written for live clips
        hint = hint_file.read_text(encoding="utf-8", errors="ignore").strip() if hint_file.exists() else ""
        transcript = transcribe.transcribe(
            wav, duration, lambda f: tell(20 + int(f * 65), "Transcribing speech (the slowest step)"), hint=hint)
    else:
        transcript = {"source": "none", "warning": "This video has no audio track.", "segments": []}

    tell(90, "Scoring moments")
    pool = config.MAX_MOMENTS + (config.LLM_EXTRA_CANDIDATES if llm.enabled() else 0)
    chat = None
    chat_file = workdir / "chat.json"          # written by fetch.py when a chat replay exists
    if chat_file.exists():
        from . import chat as chat_mod
        chat = chat_mod.chat_per_second(json.loads(chat_file.read_text()), duration)
    report = {}
    moments = find_moments(duration, loud, transcript, cuts, max_moments=pool, motion=motion, bursts=bursts, chat=chat, emotion=emotion, report=report)
    if vision.enabled():
        tell(92, "Looking at frames of the best moments")
        hint_file = workdir / "hint.txt"
        vision.annotate(moments, video_path, transcript, hint_file.read_text(encoding="utf-8", errors="ignore").strip() if hint_file.exists() else "")
    tell(94, "AI review of the best moments" if llm.enabled() else "Finishing")
    moments, ai_review = llm.apply(moments, transcript, config.MAX_MOMENTS, duration)
    if boundaries.enabled() and ai_review.get("ok"):
        tell(96, "Finding the best start and end of each clip")
        moments = boundaries.optimize(moments, transcript, duration)
    sm = report.pop("hot_sm", None)
    if sm is not None:                      # final verification: nothing is exported with an edge cutting through the action
        words = list(_words(transcript))
        for m in moments:
            events.finalize(m, sm, transcript["segments"], words, duration)
    return {"info": info, "transcript": transcript, "moments": moments, "ai_review": ai_review,
            "rejected_candidates": report.get("rejected_candidates", []), "timeline_convention": "absolute_source_seconds"}
