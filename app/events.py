"""Event-based highlight detection with complete-event boundaries and a final verification loop.

Why this exists (what was wrong with the old fixed-window search):
  * A clip was a fixed 20/30/45 s window slid along the video and scored as an AVERAGE, so a short real event
    was diluted by the quiet seconds around it (important highlights missed) while a long loud stretch scored
    well (false highlights). Nothing asked "is something happening here compared with the rest of the stream?".
  * Edges came from the window, snapped only to speech. Silent gameplay has no speech, so the edge landed
    wherever the window ended: clips opened after the setup and closed before the reaction / outcome.
  * retention.tighten() trimmed up to 3 s of "dead air" at both ends, but in gameplay that quiet is often the
    build-up or the aftermath.
  * Nothing checked the finished boundaries, so a clip that began or ended while the action was still going
    was simply rendered.

How it works now:
  1. A per-second activity curve fuses the streamer's reaction, sudden bursts, on-screen motion, chat and
     loudness measured AGAINST the local baseline.
  2. Peaks of that curve are the candidates. Each is grown outward into a complete event:
     setup_start -> event_start -> peak_time -> reaction_end -> final clip edges.
  3. Overlapping / adjacent detections of the same event are merged.
  4. Quality check 0-100 (entertainment, unexpectedness, significance, reaction, clarity, replay, evidence).
     Weak, loud-audio-only or unsupported candidates are rejected with a reason.
  5. Final verification: if the clip still starts or ends while the action is going, or cuts through a spoken
     sentence, more context is retrieved (the edge moves outward and the check repeats). If the video itself
     ends (or has not been recorded yet) the clip is flagged `needs_more_video` and NOT marked verified.

All times are absolute source seconds. `to_absolute` converts a local time exactly once.
"""
import numpy as np

SETUP_MIN, SETUP_MAX = 5.0, 12.0     # seconds of build-up kept before the event starts
TAIL = 2.5                           # seconds of aftermath kept after the reaction ends
MAX_EVENT_SECONDS = 58.0             # a Short must stay under 60 s
MIN_EVENT_SECONDS = 10.0
EXTEND_STEP = 3.0                    # how much more context one retrieval step adds
MAX_RETRIEVALS = 5
MIN_SCORE = 35.0                     # below this a candidate is rejected as weak
CORROBORATION = 0.40                 # a signal counts as supporting evidence from this level

WEIGHTS = {"entertainment_value": 0.25, "unexpectedness": 0.15, "gameplay_significance": 0.15,
           "streamer_reaction": 0.10, "contextual_clarity": 0.15, "replay_value": 0.10, "evidence_confidence": 0.10}


# ---------------------------------------------------------------- timestamps
def to_absolute(local_time, segment_start=0.0):
    """absolute = segment_start + local_time, applied once. Never call this on an already-absolute time."""
    return round(float(segment_start) + float(local_time), 3)


def validate_times(start, end, duration=None):
    """Problems with a start/end pair (empty list = fine)."""
    bad = []
    if start < 0:
        bad.append("start is negative")
    if end <= start:
        bad.append("end is not after start")
    if duration is not None and end > duration + 0.05:
        bad.append("end is past the end of the source")
    return bad


# ---------------------------------------------------------------- activity curve
def _moving(x, n):
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0 or n <= 1:
        return x
    k = np.ones(n, dtype=np.float32) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def _rolling_median(x, n=91):
    """The 'normal' level around each second (median of the surrounding ~90 s): the event is measured against it.

    Near the start / end the window slides inward instead of being padded, so an event right at the edge of the
    video is not mistaken for the normal level."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        return x
    if len(x) <= n:
        return np.full(len(x), float(np.median(x)), dtype=np.float32)
    med = np.median(np.lib.stride_tricks.sliding_window_view(x, n), axis=1)     # med[j] = median of x[j : j + n]
    idx = np.clip(np.arange(len(x)) - n // 2, 0, len(med) - 1)
    return med[idx].astype(np.float32)


def build_curve(duration, norm, segments, motion=None, motion_ref=0.0, bursts=None, chat=None, chat_ref=0.0, emotion=None):
    """Per-second activity 0-1 plus the separate signals. A signal that could not be measured is simply absent."""
    from . import signals
    from .analyze import reaction_words_score
    n = max(1, int(np.ceil(duration)))
    parts = {}
    loud = np.zeros(n, dtype=np.float32)
    m = min(n, len(norm))
    loud[:m] = np.clip(norm[:m], 0, 1)
    base = _moving(loud, 91)              # loudness compared with the local normal: a loud stretch needs a RISE
    parts["loud"] = np.clip((loud - base) * 2.0, 0, 1)
    parts["energy"] = loud
    if bursts is not None:
        parts["burst"] = np.array([signals.window_bursts(bursts, i, i + 1) for i in range(n)], dtype=np.float32)
    if motion is not None and len(motion) and motion_ref > 0:
        raw_m = np.array([signals.window_motion(motion, i, i + 1, motion_ref) for i in range(n)], dtype=np.float32)
        # constant action (normal for gameplay) is not evidence: only a RISE over the local normal counts
        parts["motion"] = np.clip((raw_m - _rolling_median(raw_m, 91)) * 2.0, 0, 1)
    if chat is not None and len(chat) and chat_ref > 0:
        parts["chat"] = np.array([signals.window_chat(chat, i, i + 1, chat_ref) for i in range(n)], dtype=np.float32)
    react = np.zeros(n, dtype=np.float32)
    have_react = False
    if emotion is not None and len(emotion):
        have_react = True
        for i in range(n):
            react[i] = signals.window_emotion(emotion, i, i + 1) or 0.0
    for s in segments or []:
        have_react = True
        sc = reaction_words_score(s["text"]) * 0.7
        if sc > 0:
            a, b = max(0, int(s["start"])), min(n, int(np.ceil(s["end"])))
            react[a:b] = np.maximum(react[a:b], sc)
    if have_react:
        parts["react"] = react
    names = [k for k in ("react", "burst", "motion", "chat", "loud") if k in parts]
    w = {"react": 0.32, "burst": 0.22, "motion": 0.18, "chat": 0.18, "loud": 0.10}
    tot = sum(w[k] for k in names) or 1.0
    mean = sum(w[k] * parts[k] for k in names) / tot
    peak = np.max([parts[k] for k in names], axis=0)
    hot = np.clip(0.5 * mean + 0.5 * peak, 0, 1).astype(np.float32)
    return hot, parts


# ---------------------------------------------------------------- growing an event
def _walk(sm, i, step, hold, tol, limit):
    """Walk from i while the curve stays >= hold (dips of up to `tol` seconds are bridged)."""
    n, pos, last = len(sm), i, i
    while abs(pos - i) < limit:
        moved = False
        for j in range(1, tol + 2):
            q = pos + step * j
            if q < 0 or q >= n:
                break
            if sm[q] >= hold:
                pos = last = q
                moved = True
                break
        if not moved:
            break
    return last


def _speech_edges(start, end, segments, words, duration):
    """Never start or end inside a spoken word / sentence: move outward to its edge (within 6 s)."""
    for w in words:
        if w["start"] < start < w["end"]:
            start = max(0.0, w["start"] - 0.15)
            break
    for s in segments:
        if s["start"] < start < s["end"] and start - s["start"] <= 6.0:
            start = max(0.0, s["start"] - 0.15)
            break
    for w in words:
        if w["start"] < end < w["end"]:
            end = min(duration, w["end"] + 0.25)
            break
    for s in segments:
        if s["start"] < end < s["end"] and s["end"] - end <= 6.0:
            end = min(duration, s["end"] + 0.3)
            break
    return start, end


def _drop_signoff(start, end, reaction_end, segments):
    from . import retention
    last = next((s for s in reversed(segments) if s["start"] < end), None)
    if last and retention.is_signoff(last["text"]) and last["start"] >= reaction_end and last["start"] - start > 6:
        return last["start"] - 0.1
    return end


def grow(sm, peak, words, base=None):
    """Turn a peak into a complete event with its setup and reaction.

    `base` is the normal level around the peak (constant gameplay motion must not keep an event alive forever)."""
    n = len(sm)
    pv = float(sm[peak])
    b0 = float(base[peak]) if base is not None else 0.0
    ev = _walk(sm, peak, -1, max(b0 + 0.5 * (pv - b0), 0.18), 2, 25)     # where the event begins
    re = _walk(sm, peak, +1, max(b0 + 0.35 * (pv - b0), 0.15), 3, 25)    # the reaction lingers longer than the action
    lead = SETUP_MIN                                               # setup: at least SETUP_MIN, follow speech / activity
    for back in range(1, int(SETUP_MAX) + 1):
        t = ev - back
        if t < 0:
            break
        if sm[min(n - 1, t)] >= 0.12:              # the build-up is visible in the activity itself
            lead = max(lead, back)
        elif back > lead + 1:
            break
    lead = min(SETUP_MAX, lead)
    return {"peak": float(peak) + 0.5, "event_start": float(ev), "reaction_end": float(re) + 1.0,
            "setup_start": max(0.0, ev - lead), "peak_value": pv}


def fit_window(start, end, event_start, peak, reaction_end, cap=MAX_EVENT_SECONDS):
    """Keep the clip inside `cap` without cutting the beginning or the payoff: give up setup first, then aftermath."""
    if end - start <= cap:
        return start, end, True
    start = max(start, event_start - 3.0)
    if end - start > cap:
        end = max(reaction_end, peak + 4.0) + 1.0
    if end - start > cap:
        start = max(0.0, peak - 0.4 * cap)      # the event itself is longer than a Short: centre on the peak, flag it
        return start, start + cap, False
    return start, end, True


# ---------------------------------------------------------------- final verification
def verify(start, end, peak_value, sm, segments, words, duration, cap=MAX_EVENT_SECONDS, base=None):
    """Check a clip's edges; retrieve more context until they sit on calm and on a finished sentence.

    Returns (start, end, info) with info = {verified, missing, needs_more_video, retrievals}.
    """
    n = len(sm)
    missing, needs_more, retrievals = [], False, 0
    b0 = float(np.median(sm)) if base is None else float(base)
    hold_in, hold_out = b0 + 0.6 * (peak_value - b0), b0 + 0.5 * (peak_value - b0)
    note_a = "the event is already under way when the video starts"
    note_b = "the event is still going when the video ends (more footage is needed)"
    for _ in range(MAX_RETRIEVALS):
        changed = False
        a = int(start)
        if a < n and float(np.mean(sm[a:min(n, a + 2)])) >= hold_in:       # still going when the clip opens
            if start <= 0.05:
                needs_more = True
                if note_a not in missing:
                    missing.append(note_a)
            else:
                start, changed = max(0.0, start - EXTEND_STEP), True
        b = int(np.ceil(end))
        if b > 1 and float(np.mean(sm[max(0, b - 2):min(n, b)])) >= hold_out:   # still going when the clip closes
            if end >= duration - 0.05:
                needs_more = True
                if note_b not in missing:
                    missing.append(note_b)
            else:
                end, changed = min(duration, end + EXTEND_STEP), True
        s2, e2 = _speech_edges(start, end, segments, words, duration)
        if (s2, e2) != (start, end):
            start, end, changed = s2, e2, True
        if not changed:
            break
        retrievals += 1
    return start, end, {"verified": not missing, "missing": missing, "needs_more_video": needs_more, "retrievals": retrievals}


# ---------------------------------------------------------------- quality check
def score_event(ev, parts, feat, start, end, setup_ok, complete):
    """The seven criteria 0-100 plus a weighted overall, built only from measured signals."""
    a, b = max(0, int(start)), max(int(start) + 1, int(np.ceil(end)))

    def top(name):
        arr = parts.get(name)
        return float(arr[a:b].max()) if arr is not None and len(arr[a:b]) else 0.0

    react, burst, motion, chat = top("react"), top("burst"), top("motion"), top("chat")
    energy = parts["energy"]
    lo, hi = max(0, int(ev["peak"]) - 20), max(1, int(ev["event_start"]))
    before = float(np.mean(energy[lo:hi])) if hi > lo else 0.0
    spike = float(np.clip((ev["peak_value"] - 0.5 * before) / 0.6, 0, 1))
    pos = (ev["peak"] - start) / max(1.0, end - start)
    sc = {
        "entertainment_value": 0.5 * ev["peak_value"] + 0.3 * react + 0.2 * burst,
        "unexpectedness": spike,
        "gameplay_significance": max(motion, chat, 0.6 * ev["peak_value"]),
        "streamer_reaction": max(react, burst),
        "contextual_clarity": 0.35 * (1.0 if setup_ok else 0.3) + 0.35 * (1.0 if complete else 0.2) + 0.3 * (1.0 - feat.get("silence", 0.0)),
        "replay_value": 0.5 * float(np.clip((pos - 0.2) / 0.4, 0, 1)) + 0.3 * min(1.0, feat.get("hook", 0.0) * 2) + 0.2 * ev["peak_value"],
    }
    support = sum(1 for v in (react, burst, motion, chat) if v >= CORROBORATION)
    if "react" in parts or "burst" in parts:
        # the streamer's voice exists: on-screen motion alone (menus, camera pans, constant action) is not enough
        if sum(1 for v in (react, burst, chat) if v >= CORROBORATION) == 0:
            support = 0
    sc["evidence_confidence"] = min(1.0, 0.25 + 0.3 * support + 0.15 * ev["peak_value"])
    out = {k: round(float(np.clip(v, 0, 1)) * 100, 1) for k, v in sc.items()}
    out["overall_score"] = round(sum(WEIGHTS[k] * out[k] for k in WEIGHTS), 1)
    return out, support


def rejection_reason(scores, support, feat):
    if support == 0:
        return "not backed up: no streamer reaction, burst or chat spike (loudness / motion alone is not a highlight)"
    if feat.get("silence", 0.0) > 0.7 and not (feat.get("motion") or 0) >= CORROBORATION:
        return "mostly silence with no visible action"
    if scores["overall_score"] < MIN_SCORE:
        return f"weak or ordinary (quality {scores['overall_score']:.0f}/100)"
    return None


# ---------------------------------------------------------------- the detector
def _summary(parts, start, end, peak, text):
    a, b = int(start), max(int(start) + 1, int(np.ceil(end)))
    bits = []
    for key, label in (("react", "streamer reaction"), ("burst", "sudden scream / laugh / shout"),
                       ("motion", "burst of on-screen action"), ("chat", "chat spike")):
        arr = parts.get(key)
        if arr is not None and len(arr[a:b]) and float(arr[a:b].max()) >= CORROBORATION:
            bits.append(label)
    s = f"{', '.join(bits) if bits else 'an unusual rise in activity'} peaking at {int(peak // 60)}:{int(peak % 60):02d}"
    return s + (f'; spoken: "{text[:90]}"' if text else "")


def detect(duration, hot, parts, segments, words, feature_fn, limit, cap=MAX_EVENT_SECONDS):
    """Return (accepted, rejected) lists of records (see `record`). `feature_fn(start, end)` -> window features."""
    n = len(hot)
    if n < 6:
        return [], []
    sm = _moving(hot, 3)
    base = _rolling_median(hot, 91)
    floor = np.maximum(0.28, base + 0.12)                   # an event must stand out from its own surroundings
    free = np.ones(n, dtype=bool)
    raw = []
    for _ in range(max((limit or 15) * 3, 12)):
        cand = np.where(free & (sm >= floor), sm, -1.0)
        p = int(np.argmax(cand))
        if cand[p] < 0:
            break
        lo, hi = max(0, p - 2), min(n, p + 3)
        p = lo + int(np.argmax(hot[lo:hi]))
        ev = grow(sm, p, words, base)
        free[max(0, int(ev["setup_start"]) - 2):min(n, int(ev["reaction_end"]) + 3)] = False
        free[p] = False
        raw.append(ev)

    raw.sort(key=lambda e: e["setup_start"])               # merge detections of the same episode
    merged = []
    for ev in raw:
        last = merged[-1] if merged else None
        if last and ev["setup_start"] <= last["reaction_end"] + TAIL + 1.0 and ev["reaction_end"] - last["setup_start"] + TAIL <= cap:
            last["reaction_end"] = max(last["reaction_end"], ev["reaction_end"])
            last["event_start"] = min(last["event_start"], ev["event_start"])
            last["setup_start"] = min(last["setup_start"], ev["setup_start"])
            if ev["peak_value"] > last["peak_value"]:
                last["peak"], last["peak_value"] = ev["peak"], ev["peak_value"]
            last["merged"] = last.get("merged", 1) + 1
        elif last and ev["setup_start"] < last["reaction_end"]:
            if ev["peak_value"] > last["peak_value"]:
                merged[-1] = ev
        else:
            merged.append(ev)

    accepted, rejected = [], []
    for i, ev in enumerate(merged, 1):
        start = ev["setup_start"]
        end = min(duration, ev["reaction_end"] + TAIL)
        start, end = _speech_edges(start, end, segments, words, duration)
        end = _drop_signoff(start, end, ev["reaction_end"], segments)
        start, end, fits = fit_window(start, end, ev["event_start"], ev["peak"], ev["reaction_end"], cap)
        if end - start < MIN_EVENT_SECONDS:                # too short to post: add context on both sides
            pad = (MIN_EVENT_SECONDS - (end - start)) / 2
            start, end = max(0.0, start - pad), min(duration, end + pad)
        start, end, info = verify(start, end, ev["peak_value"], sm, segments, words, duration, cap, base=float(base[int(ev["peak"])]))
        if end - start > cap:
            start, end, fits2 = fit_window(start, end, ev["event_start"], ev["peak"], ev["reaction_end"], cap)
            fits = fits and fits2
        if not fits:
            info["missing"].append("the complete event is longer than the maximum clip length")
        start, end = max(0.0, round(start, 2)), min(duration, round(end, 2))
        complete = not info["missing"] and not validate_times(start, end, duration)
        feat = feature_fn(start, end)
        setup_ok = ev["event_start"] - start >= 3.0 or start <= 0.05
        scores, support = score_event(ev, parts, feat, start, end, setup_ok, complete)
        reason = rejection_reason(scores, support, feat)
        text = " ".join(s["text"] for s in segments if s["end"] > start and s["start"] < end).strip()
        rec = record(f"e{i}", start, end, ev, scores, complete, info, reason, setup_ok, _summary(parts, start, end, ev["peak"], text), text)
        (rejected if reason else accepted).append(rec)
    accepted.sort(key=lambda r: r["highlight_score"], reverse=True)
    return (accepted[:limit] if limit else accepted), rejected


def record(cid, start, end, ev, scores, complete, info, reason, setup_ok, summary, text=""):
    """One candidate in the structured output."""
    missing = "; ".join(info["missing"]) or None
    r_end = round(min(ev["reaction_end"], end), 2)
    return {
        "candidate_id": cid,
        "is_highlight": reason is None,
        "highlight_score": scores["overall_score"],
        "event_summary": summary,
        "setup_start": round(max(ev["setup_start"], start), 2),
        "event_start": round(ev["event_start"], 2),
        "peak_time": round(ev["peak"], 2),
        "reaction_end": r_end,
        "final_clip_start": round(start, 2),
        "final_clip_end": round(end, 2),
        "complete_event_verified": bool(complete),
        "missing_context": missing,
        "needs_more_video": bool(info["needs_more_video"]),
        "rejection_reason": reason,
        # the same candidate in the long-form schema
        "approved": reason is None,
        "scores": scores,
        "boundaries": {"absolute_start_seconds": round(start, 2), "event_start_seconds": round(ev["event_start"], 2),
                       "peak_seconds": round(ev["peak"], 2), "reaction_end_seconds": r_end,
                       "absolute_end_seconds": round(end, 2), "duration_seconds": round(end - start, 2)},
        "completeness": {"setup_included": bool(setup_ok), "main_event_included": True,
                         "reaction_included": end >= ev["reaction_end"] - 0.05, "payoff_included": end >= ev["reaction_end"] - 0.05,
                         "complete_event_verified": bool(complete)},
        "editing": {"aspect_ratio": "9:16", "captions_recommended": bool(text), "thumbnail_timestamp": round(ev["peak"], 2)},
        "boundary_confidence": round(0.4 + (0.4 if complete else 0.0) + (0.2 if setup_ok else 0.0), 2),
        "needs_more_context": bool(info["needs_more_video"] or not complete),
        "missing_context_reason": missing,
        "merged_detections": ev.get("merged", 1),
        "context_retrievals": info["retrievals"],
    }


# ---------------------------------------------------------------- live buffer helpers
def live_window(start, end, peak, cap):
    """Live clips: fit into the cap while keeping the START of the incident and its payoff.

    The old code did `start = end - cap`, which threw away the beginning of a long incident. Pre-roll is given
    up first (down to 12 s before the peak), then the end is limited.
    """
    if end - start <= cap:
        return start, end
    if peak is not None:
        start = max(start, peak - 12.0)
    if end - start > cap:
        end = start + cap
    return start, end


def live_extend_end(end, stream_seconds, hot_history, hold, start, cap, step=EXTEND_STEP):
    """If the action is still going at `end` and more has been recorded, move the end out (never past the cap)."""
    by_t = {h["t"]: h.get("hot", 0.0) for h in hot_history}
    while end + step <= stream_seconds and end - start + step <= cap and by_t.get(int(end) - 1, 0.0) >= hold:
        end += step
    return end


def finalize(m, sm, segments, words, duration):
    """Last check before a moment goes out (after any AI stage moved its edges): re-verify and keep the record in sync."""
    rec = m.get("event")
    a, b = float(m["start"]), float(m["end"])
    n = len(sm)
    if rec is None or n == 0:
        return m
    pv = float(rec["scores"]["entertainment_value"]) / 100.0
    pv = max(pv, float(np.max(sm[min(n - 1, int(a)):max(min(n, int(np.ceil(b))), min(n - 1, int(a)) + 1)])))
    mid = min(n - 1, int((a + b) / 2))
    a2, b2, info = verify(a, b, pv, sm, segments, words, duration, base=float(_rolling_median(sm)[mid]))
    if b2 - a2 > MAX_EVENT_SECONDS:
        a2, b2, _ok = fit_window(a2, b2, rec["event_start"], rec["peak_time"], rec["reaction_end"])
    a2, b2 = max(0.0, round(a2, 2)), min(duration, round(b2, 2))
    if (a2, b2) != (a, b):
        m["start"], m["end"], m["duration"] = a2, b2, round(b2 - a2, 2)
        m.setdefault("edits", []).append("Edges corrected in the final check so the event is not cut off")
    bad = validate_times(m["start"], m["end"], duration)
    miss = info["missing"] + bad
    rec["final_clip_start"], rec["final_clip_end"] = m["start"], m["end"]
    rec["boundaries"].update(absolute_start_seconds=m["start"], absolute_end_seconds=m["end"], duration_seconds=m["duration"])
    rec["complete_event_verified"] = rec["completeness"]["complete_event_verified"] = not miss
    rec["needs_more_video"] = bool(info["needs_more_video"])
    rec["needs_more_context"] = bool(miss)
    rec["missing_context"] = rec["missing_context_reason"] = "; ".join(miss) or None
    return m
