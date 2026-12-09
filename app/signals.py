"""Two extra "senses" for the scorer, measured straight from the video and audio (no extra models needed):

  motion  - how much is happening on screen, second by second (frame-to-frame change on a tiny copy of the video).
            Fast gameplay, big movements and chaos score high; a static menu or a still face scores low.
  bursts  - reaction beats: moments where the sound suddenly jumps way above the last few seconds
            (a scream, a laugh, a shout, a big in-game explosion). Clip-worthy moments often START with one.

They are simple measurements, not "emotion recognition": a loud burst can be a laugh, a scream or a game sound.
"""
import subprocess
import wave

import numpy as np

MOTION_FPS = 4
MOTION_W, MOTION_H = 64, 36
BURST_JUMP_DB = 10.0       # a burst = at least this many dB louder than the previous few seconds
BURST_MIN_DB = -38.0       # ...and actually loud, not just "less quiet than silence"


def motion_per_second(video_path, duration) -> np.ndarray:
    """Average frame-to-frame change for each second (0-255 scale, cut frames capped so one cut is not 'action')."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-an",
           "-vf", f"fps={MOTION_FPS},scale={MOTION_W}:{MOTION_H},format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = MOTION_W * MOTION_H
    diffs, prev = [], None
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        cur = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
        if prev is not None:
            diffs.append(min(float(np.abs(cur - prev).mean()), 40.0))
        prev = cur
    proc.stdout.close()
    proc.wait()
    n = int(np.ceil(duration))
    out = np.zeros(n, dtype=np.float32)
    for sec in range(n):
        chunk = diffs[sec * MOTION_FPS:(sec + 1) * MOTION_FPS]
        if chunk:
            out[sec] = float(np.mean(chunk))
    return out


def reaction_bursts(wav_path) -> list:
    """[(time_seconds, jump_db), ...] for sudden loudness jumps. Reads the wav in 1-second chunks."""
    db = []
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        hop = max(1, sr // 10)                                   # 100 ms frames
        while True:
            raw = w.readframes(sr)
            if not raw:
                break
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            for i in range(0, len(x), hop):
                f = x[i:i + hop]
                if len(f):
                    db.append(20 * np.log10(float(np.sqrt(np.mean(f * f))) + 1e-6))
    db = np.array(db)
    events, last_t = [], -10.0
    for i in range(30, len(db)):
        base = float(np.median(db[i - 30:i - 3]))                # the previous ~3 seconds, ignoring the last 0.3 s
        jump = float(db[i] - base)
        t = i / 10.0
        if jump >= BURST_JUMP_DB and db[i] > BURST_MIN_DB and t - last_t >= 1.0:
            events.append((round(t, 1), round(jump, 1)))
            last_t = t
    return events


def voice_emotion(wav_path, duration) -> np.ndarray:
    """Per second 0-1: how much the streamer's VOICE is above their own normal: louder, higher and harsher.

    Rage, hype and screaming all show up as a sustained rise over how this streamer sounds for the last minute,
    so a streamer who is always loud does not count as "excited" all the time."""
    sr_n = 16000
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(np.ceil(duration))
    db = np.full(n, -80.0, dtype=np.float32)
    bright = np.zeros(n, dtype=np.float32)          # zero-crossing rate: shouting is higher and harsher than talking
    for i in range(n):
        f = x[i * sr:(i + 1) * sr]
        if len(f) < sr // 4:
            continue
        db[i] = 20 * np.log10(float(np.sqrt(np.mean(f * f))) + 1e-6)
        bright[i] = float(np.mean(np.abs(np.diff(np.signbit(f).astype(np.int8)))))
    out = np.zeros(n, dtype=np.float32)
    for i in range(n):
        lo = max(0, i - 60)
        past = db[lo:i] if i - lo >= 10 else db[:max(10, i)]
        pastb = bright[lo:i] if i - lo >= 10 else bright[:max(10, i)]
        talk = past > -50                           # judge against how they sound when they ARE talking
        base_db = float(np.median(past[talk])) if talk.any() else -40.0
        base_b = float(np.median(pastb[talk])) if talk.any() else 0.05
        if db[i] < -45:
            continue
        louder = np.clip((db[i] - base_db) / 12.0, 0, 1)
        harsher = np.clip((bright[i] - base_b) / max(base_b, 0.02) / 0.6, 0, 1)
        out[i] = 0.7 * louder + 0.3 * harsher * louder
    return np.convolve(out, np.ones(3) / 3, mode="same")        # a real outburst lasts a few seconds


def window_emotion(emotion, start, end) -> float:
    """0-1: strongest sustained emotional stretch in the window (top few seconds, not one blip)."""
    if emotion is None:
        return None
    chunk = emotion[int(start):max(int(start) + 1, int(np.ceil(end)))]
    if len(chunk) == 0:
        return 0.0
    top = np.sort(chunk)[-min(4, len(chunk)):]
    return float(np.clip(top.mean() / 0.7, 0, 1))


def window_motion(motion, start, end, ref) -> float:
    if motion is None:
        return None
    chunk = motion[int(start):max(int(start) + 1, int(np.ceil(end)))]
    if len(chunk) == 0 or ref <= 1e-6:
        return 0.0
    return float(np.clip(chunk.mean() / ref, 0, 1))


def window_bursts(bursts, start, end) -> float:
    """0-1: how many strong reaction beats land inside the window (saturates at about 2.5 big ones)."""
    if bursts is None:
        return None
    total = sum(min(j, 20.0) / 20.0 for t, j in bursts if start <= t < end)
    return float(np.clip(total / 2.5, 0, 1))


def window_chat(chat, start, end, ref) -> float:
    """0-1: how hard chat was going inside the window, relative to the busiest moments of this video."""
    if chat is None or ref is None or ref <= 1e-6:
        return None
    sm = np.convolve(chat, np.ones(5), mode="same")                 # 5 second moving sum
    chunk = sm[int(start):max(int(start) + 1, int(np.ceil(end)))]
    return float(np.clip(chunk.max() / ref, 0, 1)) if len(chunk) else 0.0
