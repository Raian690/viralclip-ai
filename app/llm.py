"""OPTIONAL: let a language model read the top candidate moments and judge them like an editor would.

Why: measured signals (loudness, motion, hook words) cannot tell whether a moment makes sense on its own,
has a real setup and payoff, or is just noise. A language model reading the words can.

Privacy and cost - read this:
  * OFF by default. It turns on only if BOTH are set:  ANTHROPIC_API_KEY  and  VIRALCLIP_LLM_REVIEW=on
  * When on, the TRANSCRIPT TEXT of about a dozen candidate moments per video is sent to the Anthropic API
    (never the video or audio). That uses your API credits.
  * If anything goes wrong (no network, bad key, odd answer) the app silently keeps the measured scores
    and shows a note. The reviewer can only re-rank and re-title; it never changes the cut points.
  * Its text is treated as untrusted: stripped of anything that could inject caption-format codes.
"""
import json
import os
import re

import httpx

from . import config

API_URL = "https://api.anthropic.com/v1/messages"
CATEGORIES = ("clutch_play", "impressive_kill", "team_wipe", "unexpected_win", "funny_fail", "rage_reaction", "funny_conversation",
              "shocking_moment", "close_call", "incredible_escape", "emotional_reaction", "memorable_interaction", "other")
SYSTEM = (
    "You are an elite AI gaming livestream highlight detector and clip editor. Identify only the most entertaining, exciting, "
    "funny, intense, surprising and shareable moments: clutch plays, impressive kills, team wipes, unexpected wins, funny fails, "
    "rage reactions, hilarious conversations, shocking moments, close calls, incredible escapes, emotional reactions and "
    "memorable interactions. Do not confuse loudness with entertainment: a moment needs meaningful context and a satisfying "
    "payoff. Reject ordinary gameplay, repetitive actions, dead air, menus, loading screens, routine conversation and anything "
    "without a clear highlight. Score 0-100 on entertainment, intensity, surprise, context, reaction, replay value and "
    "standalone viewing potential. Be selective. Mark duplicates and overlaps. Find the earliest meaningful setup and the latest "
    "meaningful payoff, and keep the dialogue and reactions that give the moment its context. "
    "You cannot see the video or hear the audio: you get the transcript (automatic speech recognition, may contain mistakes) "
    "with timestamps, plus measured signals (streamer reaction, loudness bursts, on-screen action, chat). Judge ONLY from what "
    "is given. Never invent events, dialogue, reactions or context. All timestamps are seconds on the original video timeline. "
    "If nothing is worthwhile, reject it. "
    "You are also an expert gaming content curator evaluating each detected event from its surrounding context: would it entertain "
    "someone who has never watched this streamer? Weigh: how entertaining it is; how unexpected; how impressive or unusual the "
    "gameplay is; whether the streamer's reaction is interesting; whether there is a satisfying payoff; whether viewers can "
    "understand it without the full stream; whether someone would want to share or replay it. REJECT ordinary gameplay, empty "
    "reactions, loud but meaningless audio, incomplete events, confusing moments without enough context, and duplicates. "
    "Quality matters more than quantity. Explain every decision factually, from the given data only. Reply with JSON only.")


def enabled() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY")) and os.environ.get("VIRALCLIP_LLM_REVIEW", "").lower() in ("1", "on", "true", "yes")


def _clean(text, limit) -> str:
    """Untrusted model text -> safe to put in a caption file (no override tags, no control characters)."""
    text = re.sub(r"[{}\\\x00-\x1f]", " ", str(text or ""))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _moment_text(m, transcript, limit=900) -> str:
    parts = [s["text"] for s in transcript["segments"] if s["end"] > m["start"] and s["start"] < m["end"]]
    t = " ".join(parts).strip()
    return t[:limit] + ("…" if len(t) > limit else "")


def _post(payload: dict) -> dict:
    r = httpx.post(API_URL, json=payload, timeout=90.0, headers={
        "x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01",
        "content-type": "application/json"})
    r.raise_for_status()
    return r.json()


CRITERIA = ("entertaining", "unexpected", "impressive", "reaction", "payoff", "standalone", "shareable")
CONTEXT_PAD = 15.0          # seconds of transcript shown before and after a candidate, so the reviewer can find setup and payoff
MAX_SHIFT = 12.0            # the reviewer may move an edge by at most this many seconds
MAX_LEN = 58.0              # Shorts must stay under 60 s


def _timed_text(m, transcript, limit=1500) -> str:
    lo, hi = m["start"] - CONTEXT_PAD, m["end"] + CONTEXT_PAD
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in transcript["segments"] if s["end"] > lo and s["start"] < hi]
    t = "\n".join(lines)
    return t[:limit] + ("…" if len(t) > limit else "")


def _ask(moments, transcript) -> dict:
    cands = [{"id": m["id"], "start": m["start"], "end": m["end"], "transcript_with_context": _timed_text(m, transcript),
              "measured_signals": {k: v for k, v in (m.get("breakdown") or {}).items()
                                   if k in ("react", "burst", "motion", "chat", "energy", "silence") and v is not None},
              "measured_reasons": m.get("reasons", []),
              # observations from the frame-by-frame event detector (vision.py), when it ran; clues, not verdicts
              "detected_events": m.get("events", [])} for m in moments]
    prompt = (
        "Review every candidate. Answer with ONE JSON object mapping each id to:\n"
        '{"decision": "approve"|"reject", "score": 0-100, "criteria": {"entertaining": 0-10, "unexpected": 0-10, '
        '"impressive": 0-10, "reaction": 0-10, "payoff": 0-10, "standalone": 0-10, "shareable": 0-10}, '
        f'"category": one of {list(CATEGORIES)}, "title": <=60 chars accurate, no clickbait lies, '
        '"reason": <=25 words, FACTUAL, on why it was approved or rejected, "hook_text": <=8 words for the screen at the start, '
        '"start": earliest second where the setup begins, "end": latest second where the payoff / reaction ends '
        f'(within {MAX_SHIFT:.0f} s of the given edges, at most {MAX_LEN:.0f} s long), '
        '"duplicate_of": id of a better candidate showing the same moment, or null, '
        '"standalone": 0-10 makes sense with no context}.\n'
        "If a transcript is empty or unintelligible and the measured signals are weak, keep=false.\n\nCandidates:\n"
        + json.dumps(cands, ensure_ascii=False))
    data = _post({"model": config.LLM_MODEL, "max_tokens": 4000, "system": SYSTEM,
                  "messages": [{"role": "user", "content": prompt}]})
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in the reply")
    return json.loads(m.group(0))


def _adjust(m, r, duration):
    """Let the reviewer move the edges to catch the setup and the payoff, within strict limits. Returns a note or None."""
    try:
        ns, ne = float(r.get("start")), float(r.get("end"))
    except (TypeError, ValueError):
        return None
    ns, ne = max(0.0, ns), min(duration or ne, ne)
    ok = (abs(ns - m["start"]) <= MAX_SHIFT and abs(ne - m["end"]) <= MAX_SHIFT and 8.0 <= ne - ns <= MAX_LEN
          and ns < m["end"] and ne > m["start"])
    if not ok or (abs(ns - m["start"]) < 0.5 and abs(ne - m["end"]) < 0.5):
        return None
    note = f"AI moved the cut: start {ns - m['start']:+.1f}s, end {ne - m['end']:+.1f}s (setup and payoff)"
    m["start"], m["end"], m["duration"] = round(ns, 2), round(ne, 2), round(ne - ns, 2)
    m["edits"] = list(m.get("edits", [])) + [note]
    return note


def _score(v, top=10.0) -> float:
    try:
        return min(top, max(0.0, float(v)))
    except (TypeError, ValueError):
        return 0.0


def apply(moments, transcript, keep, duration=None):
    """Returns (moments, status). The reviewer can reject weak moments, drop duplicates, re-score, re-title and
    nudge the edges (bounded). If it is off or fails, the measured ranking is used unchanged."""
    status = {"enabled": enabled(), "ok": False, "note": "AI review is off (measured signals only)."}
    if not enabled() or not moments or not transcript.get("segments"):
        return moments[:keep], status
    try:
        reply = _ask(moments, transcript)
    except Exception as e:  # noqa: BLE001 - never let the optional step break the pipeline
        status["note"] = f"AI review was skipped ({type(e).__name__}); using measured signals only."
        return moments[:keep], status
    reviewed, rejected, kept, rejects = 0, 0, [], []
    for m in moments:
        r = reply.get(m["id"])
        if not isinstance(r, dict):
            kept.append(m)                       # no opinion on this one: keep it as measured
            continue
        reviewed += 1
        if r.get("decision") == "reject" or r.get("keep") is False or r.get("duplicate_of") in {x["id"] for x in moments if x is not m}:
            rejected += 1
            rejects.append({"start": m["start"], "end": m["end"], "decision": "reject", "reason": _clean(r.get("reason"), 160)
                            or ("duplicate of " + str(r.get("duplicate_of")) if r.get("duplicate_of") else "")})
            continue
        llm_score = min(100.0, max(0.0, _score(r.get("score"), 100.0)))
        m["score_measured"] = m["score"]
        m["score"] = round((1 - config.LLM_BLEND) * m["score"] + config.LLM_BLEND * llm_score, 1)
        cat = r.get("category") if r.get("category") in CATEGORIES else "other"
        m["category"] = cat
        m["ai_review"] = {"score": llm_score, "category": cat, "standalone": _score((r.get("criteria") or {}).get("standalone", r.get("standalone")), 10.0),
                          "criteria": {k: _score(v) for k, v in (r.get("criteria") or {}).items() if k in CRITERIA},
                          "decision": "approve",
                          "why": _clean(r.get("reason"), 160), "hook_text": _clean(r.get("hook_text"), 60),
                          "title": _clean(r.get("title"), 70)}
        if _adjust(m, r, duration):                   # an AI edge move must still respect sentences and length
            from . import boundaries
            g0, g1 = boundaries.guard(m["start"], m["end"], transcript["segments"], duration)
            m["start"], m["end"], m["duration"] = g0, g1, round(g1 - g0, 2)
        if m["ai_review"]["why"]:
            m["reasons"] = m.get("reasons", []) + ["AI review: " + m["ai_review"]["why"]]
        if m["ai_review"]["standalone"] < 3:
            m["reasons"] = m.get("reasons", []) + ["Warning: may not make sense without context"]
        kept.append(m)
    status["rejected"] = rejects
    if reviewed and not kept:
        status.update(ok=True, note=f"AI review looked at {reviewed} candidates and found no worthwhile highlight.")
        return [], status
    kept.sort(key=lambda x: x["score"], reverse=True)
    # overlapping after the edge changes: keep the higher score
    final = []
    for m in kept:
        if any(min(m["end"], x["end"]) - max(m["start"], x["start"])
               > 0.3 * min(m["end"] - m["start"], x["end"] - x["start"]) for x in final):
            continue
        final.append(m)
    final = final[:keep]
    for i, m in enumerate(final, 1):
        m["id"], m["rank"] = f"m{i}", i
    status.update(ok=reviewed > 0, note=(f"AI reviewed {reviewed} candidates, rejected {rejected} "
                                         f"(reviewer weight {int(config.LLM_BLEND * 100)}%)." if reviewed else
                                         "AI review returned nothing usable; using measured signals only."))
    return final, status
