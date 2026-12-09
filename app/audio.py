"""Audio cleanup: remove rumble and hiss, even out volume, and normalise loudness to the level
YouTube, TikTok and Instagram expect (about -14 LUFS, peaks no higher than -1.5 dB).

Loudness is normalised in two passes: first we MEASURE the clip, then we apply an exact correction.
That is much more accurate than the one-pass mode for short clips.
"""
import json
import math
import re
import subprocess

TARGET_I = -14.0
TARGET_TP = -1.5
TARGET_LRA = 11.0

# rumble filter -> light noise reduction -> gentle compressor (evens out loud/quiet speech).
# The noise floor is set low (-45 dB) so that quiet voices are never mistaken for hiss.
_DENOISE = "afftdn=nr=8:nf=-45:tn=1,"
_REST = "acompressor=threshold=0.125:ratio=3:attack=5:release=80:makeup=1.5"


def _base(denoise=True):
    return "highpass=f=70," + (_DENOISE if denoise else "") + _REST


def _measure(video_path, start, dur, denoise=True):
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", str(video_path), "-vn", "-af",
           f"{_base(denoise)},loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json",
           "-f", "null", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p.stderr, re.S)
    if p.returncode != 0 or not m:
        return None
    try:
        d = json.loads(m.group(0))
        vals = {k: float(d[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")}
    except (ValueError, KeyError):
        return None
    if not all(math.isfinite(v) for v in vals.values()) or vals["input_i"] < -60:
        return None   # silence or unusable measurement
    return vals


def cleanup_filter(video_path, start, dur, denoise=True) -> str:
    """The ffmpeg audio filter chain (a string) for this clip. Falls back gracefully on odd audio."""
    base = _base(denoise)
    m = _measure(video_path, start, dur, denoise)
    if m is None:
        return base
    return (f"{base},loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:"
            f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
            f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")


def measure_loudness(path) -> dict:
    """Integrated loudness (LUFS) and true peak (dBTP) of a finished file."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn",
                        "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace")
    summary = p.stderr.split("Summary:")[-1]
    i = re.search(r"I:\s+(-?[0-9.]+|-inf)\s+LUFS", summary)
    tp = re.search(r"Peak:\s+(-?[0-9.]+|-inf)\s+dBFS", summary)
    f = lambda m: float(m.group(1)) if m else None  # noqa: E731
    return {"lufs": f(i), "peak": f(tp)}
