"""Sound effects, synthesized from scratch with numpy so there are no licensing worries.

Four sounds: whoosh, pop, impact, ding. They are generated once and cached in data/sfx/.
"""
import wave

import numpy as np

from . import config

SR = 44100
KINDS = ("whoosh", "pop", "impact", "ding", "riser", "boom", "click", "shutter", "coin", "glitch")
LABELS = {"whoosh": "Whoosh", "pop": "Pop", "impact": "Impact", "ding": "Ding", "riser": "Riser (build-up)", "boom": "Deep boom",
          "click": "Click", "shutter": "Camera shutter", "coin": "Coin", "glitch": "Glitch"}


def _lowpass(x, alpha):
    """One-pole low-pass filter. alpha can be a number or an array (one value per sample)."""
    y = np.empty_like(x)
    a = np.broadcast_to(alpha, x.shape)
    acc = 0.0
    for i in range(len(x)):
        acc += a[i] * (x[i] - acc)
        y[i] = acc
    return y


def _make(kind):
    rng = np.random.default_rng(7)
    if kind == "whoosh":
        n = int(SR * 0.55)
        t = np.linspace(0, 1, n)
        noise = rng.standard_normal(n)
        sig = _lowpass(noise, 0.02 + 0.55 * np.sin(np.pi * t) ** 2)  # filter opens then closes
        env = np.sin(np.pi * t) ** 1.5
        sig = sig * env
    elif kind == "pop":
        n = int(SR * 0.14)
        t = np.arange(n) / SR
        freq = 900 * np.exp(-t * 14) + 250
        sig = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 28)
    elif kind == "impact":
        n = int(SR * 0.7)
        t = np.arange(n) / SR
        thump = np.sin(2 * np.pi * (48 + 60 * np.exp(-t * 18)) * t) * np.exp(-t * 6)
        crack = _lowpass(rng.standard_normal(n), 0.25) * np.exp(-t * 40) * 0.6
        sig = thump + crack
    elif kind == "ding":
        n = int(SR * 0.6)
        t = np.arange(n) / SR
        sig = (np.sin(2 * np.pi * 1318 * t) + 0.5 * np.sin(2 * np.pi * 1976 * t)) * np.exp(-t * 7)
    elif kind == "riser":
        n = int(SR * 1.2)
        t = np.arange(n) / SR
        sig = np.sin(2 * np.pi * np.cumsum(200 + 1500 * (t / 1.2) ** 2) / SR) * (t / 1.2) ** 1.5 \
            + _lowpass(rng.standard_normal(n), 0.05 + 0.4 * (t / 1.2)) * (t / 1.2) ** 2 * 0.5
    elif kind == "boom":
        n = int(SR * 1.0)
        t = np.arange(n) / SR
        sig = np.sin(2 * np.pi * (34 + 50 * np.exp(-t * 10)) * t) * np.exp(-t * 3.2) + _lowpass(rng.standard_normal(n), 0.08) * np.exp(-t * 12) * 0.5
    elif kind == "click":
        n = int(SR * 0.05)
        t = np.arange(n) / SR
        sig = (np.sin(2 * np.pi * 2200 * t) + rng.standard_normal(n) * 0.3) * np.exp(-t * 90)
    elif kind == "shutter":
        n = int(SR * 0.22)
        t = np.arange(n) / SR
        sig = _lowpass(rng.standard_normal(n), 0.6) * (np.exp(-t * 70) + 0.8 * np.exp(-np.clip(t - 0.09, 0, None) * 60) * (t > 0.09))
    elif kind == "coin":
        n = int(SR * 0.5)
        t = np.arange(n) / SR
        sig = np.sin(2 * np.pi * 988 * t) * np.exp(-t * 25) + np.sin(2 * np.pi * 1319 * np.clip(t - 0.07, 0, None)) * (t > 0.07) * np.exp(-np.clip(t - 0.07, 0, None) * 8)
    elif kind == "glitch":
        n = int(SR * 0.3)
        t = np.arange(n) / SR
        gate = (np.sin(2 * np.pi * 28 * t) > 0).astype(float)
        sig = np.sign(np.sin(2 * np.pi * (300 + 900 * ((t * 40) % 1)) * t)) * gate * np.exp(-t * 6) + rng.standard_normal(n) * 0.2 * gate
    else:
        raise ValueError(kind)
    sig = sig / (np.abs(sig).max() + 1e-9) * 0.9
    fade = min(200, len(sig) // 10)
    sig[:20] *= np.linspace(0, 1, 20)
    sig[-fade:] *= np.linspace(1, 0, fade)
    return sig.astype(np.float32)


def sound_path(kind):
    """Path of the WAV file for this effect, creating it the first time."""
    folder = config.DATA_DIR / "sfx"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{kind}.wav"
    if not path.exists():
        mono = _make(kind)
        stereo = np.repeat(mono[:, None], 2, axis=1)
        pcm = (stereo * 32767).astype("<i2")
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
    return path
