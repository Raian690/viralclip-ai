"""Check an exported MP4 against what YouTube Shorts, TikTok and Instagram Reels need.

Run automatically after every export; the results show up on each clip card.
"""
import json
import struct
import subprocess
from fractions import Fraction

from . import audio

MAX_SECONDS = 60   # Reels and Shorts both accept 60 s everywhere; our clips are <= 45 s


def _atoms(path, limit=64):
    """Top-level MP4 boxes in order, e.g. ['ftyp', 'moov', 'mdat']."""
    names = []
    with open(path, "rb") as f:
        while len(names) < limit:
            head = f.read(8)
            if len(head) < 8:
                break
            size, kind = struct.unpack(">I4s", head)
            names.append(kind.decode("latin1"))
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
                f.seek(size - 16, 1)
            elif size == 0:
                break
            else:
                f.seek(size - 8, 1)
    return names


def check(path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                        str(path)], capture_output=True, text=True)
    data = json.loads(p.stdout or "{}")
    v = next((s for s in data.get("streams", []) if s["codec_type"] == "video"), {})
    a = next((s for s in data.get("streams", []) if s["codec_type"] == "audio"), {})
    dur = float(data.get("format", {}).get("duration") or 0)
    try:
        fps = float(Fraction(v.get("avg_frame_rate", "0/1")))
    except (ZeroDivisionError, ValueError):
        fps = 0.0
    atoms = _atoms(path)
    loud = audio.measure_loudness(path) if a else {"lufs": None, "peak": None}

    rows = []

    def add(name, ok, detail):
        rows.append({"name": name, "ok": bool(ok), "detail": detail})

    add("Vertical 9:16, at least 1080×1920", (v.get("width") or 0) >= 1080 and v.get("height") == round((v.get("width") or 0) * 16 / 9),
        f"{v.get('width')}×{v.get('height')}")
    add("H.264 video, yuv420p", v.get("codec_name") == "h264" and v.get("pix_fmt") == "yuv420p",
        f"{v.get('codec_name')} / {v.get('pix_fmt')}")
    add("Smooth 30 fps", 29.9 <= fps <= 30.1, f"{fps:.2f} fps")
    add("AAC stereo audio, 48 kHz", a.get("codec_name") == "aac" and a.get("channels") == 2
        and a.get("sample_rate") == "48000", f"{a.get('codec_name')} {a.get('channels')}ch {a.get('sample_rate')} Hz")
    add(f"Under {MAX_SECONDS} seconds", 0 < dur <= MAX_SECONDS, f"{dur:.1f} s")
    add("Plays instantly online (fast start)", "moov" in atoms and atoms.index("moov") < atoms.index("mdat")
        if "mdat" in atoms else False, "metadata at the front" if "moov" in atoms and "mdat" in atoms
        and atoms.index("moov") < atoms.index("mdat") else "metadata at the end")
    if loud["lufs"] is not None:
        add("Loudness about -14 LUFS", -16.5 <= loud["lufs"] <= -10.5,        # sound effects on screams can add a little; platforms just turn it down
             f"{loud['lufs']:.1f} LUFS")
        add("No audio clipping", loud["peak"] is None or loud["peak"] <= -0.9,
            f"peak {loud['peak']:.1f} dB" if loud["peak"] is not None else "n/a")
    return {"ready": all(r["ok"] for r in rows), "rows": rows,
            "summary": "Ready for YouTube Shorts, TikTok and Instagram Reels"
            if all(r["ok"] for r in rows) else "Some checks failed, see details"}
