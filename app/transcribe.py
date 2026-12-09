import re
"""Speech-to-text using faster-whisper (runs locally, free, no API key).

The first run downloads the Whisper model (about 150 MB for "base"), so it needs internet once.
If transcription is impossible the app still works: it scores moments from audio + visuals only,
and captions are skipped. The reason is reported back to the user.

Output format (also saved as transcript.json):
{
  "source": "whisper" | "none",
  "warning": str | None,
  "segments": [{"start": 0.0, "end": 2.5, "text": "...",
                "words": [{"start": 0.0, "end": 0.4, "word": "Hello"}, ...]}]
}
"""
from . import config

# Tests (or advanced users) can replace this with their own function:
#   backend(wav_path, duration, progress) -> list of segment dicts
backend = None
# Re-listens to a short stretch of audio: slice_backend(wav_path, start, end) -> list of segment dicts (times are
# relative to the whole file). Tests replace it; the default uses Whisper with the voice-activity filter OFF.
slice_backend = None

_model = None


_model_lock = __import__("threading").Lock()


def _get_model():
    global _model
    with _model_lock:          # two videos starting together must not load the model twice
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8")
        return _model


_ctx = __import__("threading").local()


def _prompt():
    """Gaming vocabulary + the stream title: helps the model get names and game words right."""
    hint = getattr(_ctx, "hint", "") or ""
    return (config.GAMING_HINT + (" Stream: " + hint[:120] + "." if hint else "")).strip()


def _drop_prompt_echo(segments, prompt):
    """When it hears nothing, a model sometimes reads its own hint back. Drop those lines."""
    p = re.sub(r"[^a-z0-9 ]", "", prompt.lower())
    out = []
    for sg in segments:
        t = re.sub(r"[^a-z0-9 ]", "", sg["text"].lower()).strip()
        if len(t) >= 12 and len(t.split()) >= 4 and t in p:       # a short real phrase ("clutch", "let's go") must survive
            continue
        out.append(sg)
    return out


def _whisper_backend(wav_path, duration, progress):
    model = _get_model()
    # beam_size=5: the search keeps 5 candidate wordings and picks the best (more accurate, a little slower)
    segments, _info = model.transcribe(
        str(wav_path), word_timestamps=True, vad_filter=True, language=config.WHISPER_LANGUAGE,
        beam_size=5, condition_on_previous_text=False, initial_prompt=_prompt(),
        # game noise under the voice must not make the voice-activity filter swallow real speech
        vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 600, "speech_pad_ms": 300}
    )
    out = []
    for seg in segments:  # this is a generator: the work happens while we loop
        out.append({
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
            "words": [{"start": float(w.start), "end": float(w.end), "word": w.word.strip()}
                      for w in (seg.words or [])],
            "no_speech": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
            "logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
        })
        if progress and duration:
            progress(min(1.0, seg.end / duration))
    return out


def _whisper_slice(wav_path, start, end):
    import tempfile
    import wave
    from pathlib import Path
    with wave.open(str(wav_path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        w.setpos(int(max(0, start) * sr))
        frames = w.readframes(int((end - start) * sr))
    tmp = Path(tempfile.mkstemp(suffix=".wav", dir=str(Path(wav_path).parent))[1])
    try:
        with wave.open(str(tmp), "wb") as o:
            o.setnchannels(ch); o.setsampwidth(width); o.setframerate(sr); o.writeframes(frames)
        segments, _ = _get_model().transcribe(
            str(tmp), word_timestamps=True, vad_filter=False, language=config.WHISPER_LANGUAGE,
            beam_size=5, condition_on_previous_text=False, initial_prompt=_prompt())
        out = []
        for seg in segments:
            out.append({"start": start + float(seg.start), "end": start + float(seg.end), "text": seg.text.strip(),
                        "words": [{"start": start + float(x.start), "end": start + float(x.end), "word": x.word.strip()}
                                  for x in (seg.words or [])],
                        "no_speech": float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                        "logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0)})
        return out
    finally:
        tmp.unlink(missing_ok=True)


def _levels(wav_path, spans):
    """RMS level of each (start, end) span of the wav (0 when unreadable)."""
    import wave
    import numpy as np
    try:
        with wave.open(str(wav_path), "rb") as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            return [0.0] * len(spans)
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return [float(np.sqrt(np.mean(x[int(a * sr):int(b * sr)] ** 2))) if b > a and len(x[int(a * sr):int(b * sr)]) else 0.0
                for a, b in spans]
    except Exception:  # noqa: BLE001
        return [0.0] * len(spans)


def fill_gaps(wav_path, duration, segments, min_gap=3.0, max_gaps=25):
    """Captions that vanish in the middle of speech: listen again to every long stretch with no words in it where the
    audio is clearly loud enough to be speech, this time without the voice-activity filter, and add what is found."""
    fn = slice_backend or _whisper_slice
    edges = [0.0] + [t for s in segments for t in (s["start"], s["end"])] + [duration]
    gaps = [(a, b) for a, b in zip(edges[0::2], edges[1::2]) if b - a >= min_gap]
    if not gaps:
        return segments, []
    ref = _levels(wav_path, [(s["start"], s["end"]) for s in segments])
    ref = sorted(r for r in ref if r > 0)
    base = ref[len(ref) // 2] if ref else None
    lv = _levels(wav_path, gaps)
    added = []
    for (a, b), level in list(zip(gaps, lv))[:max_gaps]:
        if base is not None and level < 0.5 * base:   # a gap clearly quieter than his normal voice is game audio / silence
            continue                              # genuinely quiet: nothing to caption
        try:
            found = fn(wav_path, max(0.0, a - 0.3), min(duration, b + 0.3))
        except Exception:  # noqa: BLE001 - a failed second listen must never lose the captions we already have
            continue
        for sg in found:
            if (sg.get("text") or "").strip() and sg.get("no_speech", 0.0) < 0.8 and sg.get("logprob", 0.0) > -1.6 \
                    and sg["end"] > a and sg["start"] < b:
                added.append(sg)
    if not added:
        return segments, []
    return sorted(segments + added, key=lambda x: x["start"]), added


def remove_loops(segments, max_repeat=6):
    """Speech models sometimes get stuck and repeat one word ("wow wow wow ..."). Keep at most
    `max_repeat` repeats in a row and drop segments that are nothing but a loop."""
    def norm(w):
        return "".join(ch for ch in w.lower() if ch.isalnum())
    cleaned = []
    for seg in segments:
        words = seg.get("words") or []
        if words:
            keep, run, prev = [], 0, None
            for w in words:
                n = norm(w["word"])
                run = run + 1 if n and n == prev else 1
                prev = n
                if run <= max_repeat:
                    keep.append(w)
            if len(keep) < len(words):
                seg = {**seg, "words": keep, "text": " ".join(w["word"] for w in keep)}
        else:
            toks, keep, run, prev = seg["text"].split(), [], 0, None
            for t in toks:
                n = norm(t)
                run = run + 1 if n and n == prev else 1
                prev = n
                if run <= max_repeat:
                    keep.append(t)
            if len(keep) < len(toks):
                seg = {**seg, "text": " ".join(keep)}
        if seg["text"].strip():
            cleaned.append(seg)
    return cleaned


def streamer_only(segments, wav_path, quiet_ratio=0.3):
    """Keep what the streamer says, drop game / music / other voices.

    The streamer talks into a microphone, so their voice is the loudest, most consistent speech in the
    recording; game dialogue, crowds and music are mixed lower and Whisper is less sure about them.
    A segment is dropped when (a) Whisper thinks it is probably not speech or is very unsure of the words, or
    (b) it is much quieter than the streamer's typical speech level."""
    import wave
    import numpy as np
    # only clearly-not-speech or clearly-garbled segments go here; a streamer who talks fast or says slang is less
    # "sure" to Whisper but is still the streamer, and losing those lines is what made captions go missing
    keep = [s for s in segments if s.get("no_speech", 0.0) < 0.7 and s.get("logprob", 0.0) > -1.5]
    if len(keep) < 3:
        return keep
    try:
        with wave.open(str(wav_path), "rb") as w:
            sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if width != 2:
            return keep
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        levels = []
        for sg in keep:
            seg_audio = x[int(sg["start"] * sr):int(sg["end"] * sr)]
            levels.append(float(np.sqrt(np.mean(seg_audio ** 2))) if len(seg_audio) else 0.0)
        top = float(np.median(levels))               # the streamer's normal speaking level (screaming must not raise it)
        if top <= 0:
            return keep
        kept = [sg for sg, lv in zip(keep, levels) if lv >= top * quiet_ratio]
        dur = lambda L: sum(max(0.0, g["end"] - g["start"]) for g in L)
        if dur(kept) < 0.5 * dur(keep):              # the filter would throw away most of the speech: it misjudged
            kept = [sg for sg, lv in zip(keep, levels) if lv >= top * quiet_ratio * 0.5]
        return kept
    except Exception:  # noqa: BLE001 - never lose captions because of the filter itself
        return keep


def transcribe(wav_path, duration, progress=None, hint="") -> dict:
    _ctx.hint = hint
    fn = backend or _whisper_backend
    try:
        segments = fn(wav_path, duration, progress)
    except Exception as e:  # noqa: BLE001 - we want to degrade gracefully on ANY failure
        import traceback
        traceback.print_exc()          # full details in the uvicorn terminal, so the cause can be found
        short = str(e).strip().splitlines()[-1][:200] if str(e).strip() else type(e).__name__
        return {
            "source": "none",
            "warning": ("Speech transcription was unavailable (" + short + "). "
                        "Moments were scored from audio and visuals only, and captions are disabled. "
                        "Check your internet connection (the Whisper model downloads on first use) and re-upload."),
            "segments": [],
        }
    segments = [s for s in segments if s["text"]]
    if backend is None:
        segments = _drop_prompt_echo(segments, _prompt())
    dropped = []
    if config.STREAMER_ONLY and backend is None:
        before = segments
        segments = streamer_only(segments, wav_path)
        dropped = [{"start": round(x["start"], 2), "end": round(x["end"], 2), "text": x["text"][:80],
                    "why": "not the streamer (quiet / unsure / not speech)"} for x in before if x not in segments]
    gap_added = []
    if (backend is None or slice_backend is not None) and config.FILL_GAPS and segments is not None and wav_path:
        try:
            segments, gap_added = fill_gaps(wav_path, duration, segments)
        except Exception:  # noqa: BLE001
            gap_added = []
    segments = remove_loops(segments)
    return {
        "dropped": dropped, "gap_filled": len(gap_added),
        "source": "whisper" if segments else "none",
        "warning": None if segments else "No speech was detected in this video, so captions are disabled.",
        "segments": segments,
    }
