"""Clip boundary optimizer: find the shortest cut that keeps the whole story.

Two parts:
  * guard(): always-on, rule-based. Never lets a cut land in the middle of a spoken sentence and keeps the clip 15-58 s.
  * optimize(): OPTIONAL (same switch as the AI reviewer). A model reads the transcript around each APPROVED moment and
    names the setup, the main event, the reaction and the payoff; the cut goes from the start of the setup to the end of the payoff.
    Its answer is checked against strict limits and then passed through guard(), so it can never produce a broken cut.
"""
import json
import os
import re

from . import config, llm

MIN_LEN, MAX_LEN = 15.0, 58.0      # 15-60 s wanted; stay under 60 so it is a valid Short
MAX_SHIFT = 20.0                   # how far from the current edges the optimizer may go
SNAP = 4.0                         # a sentence edge this close is worth moving to


SYSTEM = (
    "You are a professional gaming video editor. Given an approved highlight and its surrounding footage (transcript with "
    "timestamps, measured signals), determine the ideal start and end timestamps so the clip preserves the complete story: "
    "SETUP (the context needed to understand the event), MAIN EVENT (the exciting moment), REACTION (the streamer's response) "
    "and PAYOFF (the outcome). Target 15-60 seconds. Include relevant context before the event, preserve the complete action and "
    "meaningful reactions and dialogue, remove dead air, never cut off an important sentence, avoid unrelated gameplay and "
    "duplicate footage. Choose the SHORTEST duration that preserves the full story. You only know what the transcript and signals "
    "say: do not invent events. All timestamps are seconds on the original stream timeline. Return JSON only.")


def guard(start, end, segments, duration):
    """-> (start, end). Never cut inside a sentence; keep the length in range. Pure rules, no AI."""
    def inside(t):
        return next((s for s in segments if s["start"] + 0.15 < t < s["end"] - 0.15), None)
    s_seg = inside(start)
    if s_seg:                                           # the clip would start mid-sentence
        start = s_seg["start"] if start - s_seg["start"] <= SNAP + 2 else s_seg["end"]
    e_seg = inside(end)
    if e_seg:                                           # ...or end mid-sentence
        end = e_seg["end"] if e_seg["end"] - end <= SNAP + 2 else e_seg["start"]
    start, end = max(0.0, start - 0.15), min(duration or end, end + 0.25)
    if end - start > MAX_LEN:                           # too long: keep the END (payoff and reaction), trim the lead-in
        start = end - MAX_LEN
        s_seg = inside(start)
        if s_seg:
            start = s_seg["end"]
    if end - start < MIN_LEN + 0.02:                    # too short: add lead-in context first, then a little tail
        need = MIN_LEN + 0.02 - (end - start)
        back = min(start, need * 0.7)
        start -= back
        end = min(duration or end + need, end + (need - back))
        if end - start < MIN_LEN + 0.02:
            start = max(0.0, end - MIN_LEN - 0.02)
    return round(start, 2), round(end, 2)


def _context(m, transcript, pad=25.0, limit=2200):
    lo, hi = m["start"] - pad, m["end"] + pad
    t = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in transcript["segments"] if s["end"] > lo and s["start"] < hi)
    return t[:limit] + ("…" if len(t) > limit else "")


def _ask(moments, transcript):
    cands = [{"id": m["id"], "current_start": m["start"], "current_end": m["end"], "category": m.get("category"),
              "why_approved": (m.get("ai_review") or {}).get("why", ""),
              "transcript": _context(m, transcript),
              "signals": {k: v for k, v in (m.get("breakdown") or {}).items() if k in ("react", "burst", "motion", "chat") and v is not None},
              "detected_events": m.get("events", [])} for m in moments]
    prompt = ('For each id answer with JSON: {"start": ideal start second, "end": ideal end second, "setup": second where the setup '
              'begins, "event": second of the main event, "reaction": second the streamer reacts, "payoff": second the outcome lands, '
              f'"explanation": <=25 words, factual}}. Keep 15-60 s, within {MAX_SHIFT:.0f} s of the current edges. '
              "Return one JSON object mapping id to that.\n\nApproved highlights:\n" + json.dumps(cands, ensure_ascii=False))
    data = llm._post({"model": config.LLM_MODEL, "max_tokens": 3000, "system": SYSTEM,
                      "messages": [{"role": "user", "content": prompt}]})
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    j = re.search(r"\{.*\}", text, re.S)
    if not j:
        raise ValueError("no JSON in the reply")
    return json.loads(j.group(0))


def enabled() -> bool:
    return llm.enabled() and os.environ.get("VIRALCLIP_LLM_BOUNDARIES", "on").lower() not in ("0", "off", "false", "no")


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def optimize(moments, transcript, duration):
    """Re-cut each approved moment from its story beats. Returns the same list (edited in place)."""
    if not enabled() or not moments or not transcript.get("segments"):
        return moments
    try:
        reply = _ask(moments, transcript)
    except Exception:  # noqa: BLE001 - optional step
        return moments
    segs = transcript["segments"]
    for m in moments:
        r = reply.get(m["id"])
        if not isinstance(r, dict):
            continue
        ns, ne = _num(r.get("start")), _num(r.get("end"))
        if ns is None or ne is None or ne <= ns:
            continue
        if abs(ns - m["start"]) > MAX_SHIFT or abs(ne - m["end"]) > MAX_SHIFT or ne < m["start"] or ns > m["end"]:
            continue                                     # not credible: keep the current cut
        ns, ne = guard(max(0.0, ns), min(duration or ne, ne), segs, duration)
        if (ns, ne) == (m["start"], m["end"]):
            continue
        old = (m["start"], m["end"])
        m["start"], m["end"], m["duration"] = ns, ne, round(ne - ns, 2)
        beats = {k: round(b, 1) for k in ("setup", "event", "reaction", "payoff")
                 if (b := _num(r.get(k))) is not None and ns - 1 <= b <= ne + 1}
        m["story"] = beats
        m["edits"] = list(m.get("edits", [])) + [
            f"Boundary optimizer: {old[0]:.1f}-{old[1]:.1f}s -> {ns:.1f}-{ne:.1f}s" + (f" ({llm._clean(r.get('explanation'), 120)})" if r.get("explanation") else "")]
    # two clips can end up overlapping after the moves: keep the better one
    keep = []
    for m in sorted(moments, key=lambda x: x["score"], reverse=True):
        if any(min(m["end"], x["end"]) - max(m["start"], x["start"]) > 0.3 * min(m["end"] - m["start"], x["end"] - x["start"]) for x in keep):
            continue
        keep.append(m)
    keep.sort(key=lambda x: x["score"], reverse=True)
    for i, m in enumerate(keep, 1):
        m["id"], m["rank"] = f"m{i}", i
    return keep
