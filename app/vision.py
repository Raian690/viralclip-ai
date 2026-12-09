"""OPTIONAL stage 1: a multimodal event detector looks at a few frames of each candidate moment.

It describes what it can SEE and what the measured audio signals say, and reports candidate events with a confidence.
It does not approve or reject anything: the reviewer in llm.py makes the final call, using these observations.

Privacy and cost - read this:
  * OFF by default. Needs  ANTHROPIC_API_KEY  and  VIRALCLIP_LLM_REVIEW=on  and  VIRALCLIP_LLM_VISION=on
  * When on, a few small still frames (512 px wide JPEGs) of each of about a dozen candidate moments are sent to the
    Anthropic API, plus transcript text and measured audio signals. The audio itself is never sent.
  * Any failure just means no event notes for that moment; nothing else changes.
"""
import base64
import json
import os
import re
import subprocess

from . import config, llm

FRAMES = 4
EVENT_CATEGORIES = ("impressive_play", "clutch_situation", "victory", "defeat", "unexpected_event", "funny_fail",
                    "surprising_reaction", "intense_encounter", "emotional_moment", "funny_conversation",
                    "memorable_interaction", "ordinary_activity")
SYSTEM = (
    "You are a multimodal gaming livestream event detector. You get still frames (each labelled with its timestamp), the "
    "transcript, and measured audio signals for one stretch of a livestream. Identify potential entertaining gaming events "
    "across ALL game genres: impressive plays, clutch situations, victories, defeats, unexpected events, funny fails, "
    "surprising reactions, intense encounters, emotional moments, funny conversations and memorable interactions. Do not assume "
    "the game is a shooter; work out the game's mechanics from what you see. Distinguish ordinary activity from meaningful events. "
    "Loud audio, fast movement, visual effects and sudden scene changes are clues, not proof of entertainment. "
    "You do NOT decide whether a clip is approved. Never invent events, text or dialogue: describe only what the frames, "
    "transcript and signals show, and say so when the frames are too few to tell. Return valid JSON only.")


def enabled() -> bool:
    return llm.enabled() and os.environ.get("VIRALCLIP_LLM_VISION", "").lower() in ("1", "on", "true", "yes")


def grab_frames(video_path, start, end, n=FRAMES) -> list:
    """[(timestamp, jpeg bytes), ...] evenly spaced inside the moment."""
    out = []
    for i in range(n):
        t = start + (end - start) * (i + 0.5) / n
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video_path), "-frames:v", "1",
                                "-vf", "scale=512:-2", "-q:v", "5", "-f", "mjpeg", "-"], capture_output=True, timeout=60)
            if r.returncode == 0 and r.stdout:
                out.append((round(t, 1), r.stdout))
        except Exception:  # noqa: BLE001
            continue
    return out


def _signals(m) -> dict:
    b = m.get("breakdown") or {}
    return {k: v for k, v in b.items() if k in ("react", "burst", "energy", "dynamics", "motion", "chat", "silence", "speech") and v is not None}


def _request(m, frames, transcript, hint):
    lo, hi = m["start"], m["end"]
    lines = [f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in transcript.get("segments", []) if s["end"] > lo and s["start"] < hi]
    content = [{"type": "text", "text": (
        f"Livestream: {hint or 'unknown title'}. Window: {lo:.1f}s to {hi:.1f}s on the original timeline.\n"
        f"Measured audio/visual signals (0-1, relative to this video): {json.dumps(_signals(m))}\n"
        f"Measured clues: {json.dumps(m.get('reasons', []))}\n"
        "Transcript (speech recognition, may be wrong):\n" + ("\n".join(lines)[:1500] or "(no speech)") + "\n\nFrames:")}]
    for t, jpg in frames:
        content.append({"type": "text", "text": f"Frame at {t}s:"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(jpg).decode()}})
    content.append({"type": "text", "text": (
        'Reply with JSON: {"events": [{"timestamp": seconds inside the window, "category": one of '
        f'{list(EVENT_CATEGORIES)}, "description": short and factual, "audio_observations": what the signals/transcript show, '
        '"visual_observations": what the frames show, "confidence": 0 to 1}]}. Empty "events" if nothing meaningful.')})
    return {"model": config.LLM_MODEL, "max_tokens": 1500, "system": SYSTEM, "messages": [{"role": "user", "content": content}]}


def _parse(reply, m) -> list:
    text = "".join(b.get("text", "") for b in reply.get("content", []) if b.get("type") == "text")
    j = re.search(r"\{.*\}", text, re.S)
    if not j:
        return []
    out = []
    for e in (json.loads(j.group(0)).get("events") or [])[:6]:
        if not isinstance(e, dict):
            continue
        try:
            ts = min(m["end"], max(m["start"], float(e.get("timestamp"))))
            conf = min(1.0, max(0.0, float(e.get("confidence"))))
        except (TypeError, ValueError):
            continue
        cat = e.get("category") if e.get("category") in EVENT_CATEGORIES else "ordinary_activity"
        out.append({"timestamp": round(ts, 1), "category": cat, "description": llm._clean(e.get("description"), 200),
                    "audio_observations": llm._clean(e.get("audio_observations"), 200),
                    "visual_observations": llm._clean(e.get("visual_observations"), 200), "confidence": round(conf, 2)})
    return out


def annotate(moments, video_path, transcript, hint="", limit=12) -> int:
    """Adds m["events"] to the first `limit` moments. Returns how many were annotated."""
    if not enabled():
        return 0
    done = 0
    for m in moments[:limit]:
        try:
            frames = grab_frames(video_path, m["start"], m["end"])
            if not frames:
                continue
            m["events"] = _parse(llm._post(_request(m, frames, transcript, hint)), m)
            done += 1
        except Exception:  # noqa: BLE001 - optional step
            continue
    return done
