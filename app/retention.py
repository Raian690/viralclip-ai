"""Retention heuristics: what the research says keeps viewers past the first seconds, as measurable signals.

IMPORTANT - how much to trust these: YouTube documents that a Short is judged by whether viewers "stayed to
watch past the initial seconds" and by the average percentage of the video they watched (YouTube Help,
"Understand your YouTube content performance"). Everything below is built on the common advice of creator-tool
blogs and clipping guides (strong opening, no intro/dead air, setup then payoff, end on the reaction, no
"thanks for watching"). That advice is widely repeated but mostly NOT backed by published data, so these are
soft signals with modest weights, never guarantees. The app can re-weight them from YOUR real results
(see performance.py). See docs/RESEARCH.md for the sources and what was and was not verifiable.
"""
import re

import numpy as np

INTRO_RE = re.compile(
    r"^\W*(hey|hi|hello|yo|what'?s up|sup|welcome( back)?|good (morning|evening|afternoon)|so today|today we|"
    r"in this video|okay,? so|alright,? so|all right,? so|um+|uh+|so um|guys)\b", re.I)
SIGNOFF_RE = re.compile(
    r"(thanks? (so much )?for watching|see you (next|in the|guys|later)|subscribe|like and|smash that|"
    r"\bbye\b|peace out|catch you|that'?s (it|all) for|until next time)", re.I)
# reaction openers that fit gaming / streamer clips (a heuristic, not a measured list)
REACTION_RE = re.compile(
    r"\b(wait|no way|what the|oh my god|omg|holy|bro|dude|look|watch this|did you see|you guys|listen|"
    r"imagine|nobody|never|stop|what is that|are you kidding)\b", re.I)


def is_intro(text) -> bool:
    return bool(INTRO_RE.search(text or ""))


def is_signoff(text) -> bool:
    return bool(SIGNOFF_RE.search(text or ""))


def tighten(start, end, segments, words, duration, trim_dead_air=True):
    """Cut the parts that make people swipe: a greeting at the start, dead air, a sign-off at the end.

    Returns ((start, end), notes). If tightening would make the clip too short, nothing changes.
    """
    notes, orig = [], (start, end)
    segs = [s for s in segments if s["end"] > start and s["start"] < end]
    if len(segs) >= 2 and is_intro(segs[0]["text"]) and segs[1]["start"] - start <= 8:
        start = max(start, segs[1]["start"] - 0.25)
        segs = segs[1:]
        notes.append("Skipped a greeting / slow intro")
    if len(segs) >= 2 and is_signoff(segs[-1]["text"]):
        end = min(end, segs[-2]["end"] + 0.35)
        notes.append("Cut a sign-off line")
    ws = [w for w in words if w["end"] > start and w["start"] < end]
    if ws and trim_dead_air:       # off for gameplay: the quiet seconds are often the build-up or the aftermath
        lead = ws[0]["start"] - start
        if 0.4 < lead <= 3.0:
            start = ws[0]["start"] - 0.3
            notes.append("Trimmed dead air at the start")
        tail = end - ws[-1]["end"]
        if 1.0 < tail <= 3.0:
            end = ws[-1]["end"] + 0.6
            notes.append("Trimmed dead air at the end")
    if end - start < min(8.0, (orig[1] - orig[0]) * 0.6):
        return orig, []
    return (max(0.0, start), min(duration, end)), notes


def opening_strength(start, end, segments, norm_loud) -> float:
    """0-1: does the clip open on something? (first line strength, energy of the first 3 seconds)."""
    from .analyze import _HOOK_RE, _NUM_RE
    a = max(0, int(start))
    first3 = norm_loud[a:a + 3]
    start_energy = float(np.clip(first3.mean() if len(first3) else 0.0, 0, 1))
    first = next((s for s in segments if s["end"] > start), None)
    if first is None:
        return start_energy
    text = first["text"]
    t = text.lower()
    s = 0.0
    if "?" in text:
        s += 0.35
    if _NUM_RE.search(t):
        s += 0.15
    if "!" in text:
        s += 0.15
    if _HOOK_RE.search(t):
        s += 0.30
    if REACTION_RE.search(t):
        s += 0.25
    s = min(1.0, s)
    if is_intro(text):
        s *= 0.3
    return float(0.6 * s + 0.4 * start_energy)


def ending_strength(start, end, segments, norm_loud) -> float:
    """0-1: does the clip build to a payoff and end cleanly (not trail off or sign off)?"""
    a, b = max(0, int(start)), max(int(start) + 1, int(np.ceil(end)))
    chunk = norm_loud[a:b]
    if len(chunk) < 3:
        return 0.5
    peak_at = (int(np.argmax(chunk)) + 0.5) / len(chunk)
    peak_late = float(np.clip((peak_at - 0.35) / 0.4, 0, 1))       # loudest part sits in the later half
    ends_clean = any(abs(s["end"] - end) <= 0.8 for s in segments) or not segments
    last = next((s for s in reversed(segments) if s["start"] < end), None)
    score = 0.55 * peak_late + 0.45 * (1.0 if ends_clean else 0.4)
    if last and is_signoff(last["text"]):
        score *= 0.3
    return float(score)


def longest_gap(start, end, words) -> float:
    """Longest stretch of no speech (seconds) between words inside the window; 0 if there is no speech."""
    ws = [w for w in words if w["end"] > start and w["start"] < end]
    if len(ws) < 2:
        return 0.0
    return float(max(b["start"] - a["end"] for a, b in zip(ws, ws[1:])))
