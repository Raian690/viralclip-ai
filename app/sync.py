"""Measure how late the real voice starts compared with the times speech recognition gave for each word."""
import subprocess
import wave

import numpy as np


def _read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("expected 16-bit audio")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def envelope_db(x, sr, frame=0.01):
    n = int(sr * frame)
    m = len(x) // n
    rms = np.sqrt(np.mean(x[:m * n].reshape(m, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(rms)


def measure_delay(wav_path, words, lo=-0.1, hi=0.6, min_words=4):
    """Median of (when sound actually starts - when the word was said to start), in seconds.

    None when there is not enough speech to be sure. `words` use times relative to the wav file."""
    x, sr = _read_wav(wav_path)
    env = envelope_db(x, sr)
    fps = 100.0
    diffs = []
    for w in words:
        if w["end"] - w["start"] < 0.12:
            continue
        a, b = int(max(0, w["start"] - 0.30) * fps), int(min(len(env), (w["start"] + 0.45) * fps))
        if b - a < 20:
            continue
        seg = env[a:b]
        floor, peak = np.percentile(seg, 10), seg.max()
        if peak - floor < 12:               # no clear rise in this window (noise, music): do not trust it
            continue
        level = floor + 0.4 * (peak - floor)
        idx = int(np.argmax(seg >= level))
        diffs.append((a + idx) / fps - w["start"])
    if len(diffs) < min_words:
        return None
    return float(np.clip(np.median(diffs), lo, hi))


def clip_wav(video_path, start, dur, out_wav):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video_path),
                    "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)], check=True, timeout=120)


def auto_delay(video_path, start, end, words, workdir, default):
    """-> (delay seconds, "measured" | "default")."""
    try:
        wav = workdir / "sync.wav"
        clip_wav(video_path, start, end - start, wav)
        d = measure_delay(wav, words)       # clip words are already relative to the clip start
        wav.unlink(missing_ok=True)
        if d is not None:
            return d, "measured"
    except Exception:  # noqa: BLE001 - a helper must never break the export
        pass
    return default, "default"
