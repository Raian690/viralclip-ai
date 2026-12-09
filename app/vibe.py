"""Pick a style automatically from the "vibe" (how the moment sounds) and the "environment"
(how the picture looks: dark, bright, colourful)."""
import re
import subprocess

GAMING_WORDS = re.compile(
    r"\b(game|gaming|level|boss|kill|killed|noob|stream|loot|spawn|rank|ranked|headshot|clutch|"
    r"squad|lobby|respawn|controller|fps|minecraft|fortnite|valorant|gg)\b")


def measure_look(video_path, start, end):
    """Average brightness (0-255) and colour saturation of the picture between start and end."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{end - start:.2f}",
           "-i", str(video_path), "-an",
           "-vf", "fps=1,scale=96:-2,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-",
           "-f", "null", "-"]
    cmd2 = cmd[:]
    cmd2[cmd2.index("-vf") + 1] = "fps=1,scale=96:-2,signalstats,metadata=print:key=lavfi.signalstats.SATAVG:file=-"
    try:
        y = _values(cmd, "YAVG")
        s = _values(cmd2, "SATAVG")
    except Exception:  # noqa: BLE001 - the look is a bonus signal, never fail an export over it
        return None
    if not y:
        return None
    return {"brightness": sum(y) / len(y), "saturation": (sum(s) / len(s)) if s else 0.0}


def _values(cmd, key):
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    return [float(v) for v in re.findall(rf"lavfi\.signalstats\.{key}=([0-9.]+)", p.stdout)]


def describe_look(look):
    if not look:
        return None
    parts = []
    if look["brightness"] < 70:
        parts.append("dark scene")
    elif look["brightness"] > 170:
        parts.append("bright scene")
    if look["saturation"] > 70:
        parts.append("colourful picture")
    return ", ".join(parts) or "normal lighting"


def choose_style(breakdown, text, look=None) -> dict:
    """Return {"style": preset_name, "why": human readable reason}.

    breakdown = the moment's signals from analyze.py (energy, dynamics, speech, hook, cuts), each 0-1.
    """
    b = breakdown or {}
    energy, dyn = b.get("energy", 0.4), b.get("dynamics", 0.3)
    speech, cuts = b.get("speech", 0.4), b.get("cuts", 0.0)
    env = describe_look(look)
    env_note = f" · {env}" if env else ""

    if len(GAMING_WORDS.findall((text or "").lower())) >= 2:
        return {"style": "gaming", "why": "Gaming words in the speech" + env_note}
    if speech < 0.12:
        return {"style": "cinematic", "why": "Almost no talking, so a clean title instead of captions" + env_note}
    if look and look["brightness"] < 70 and energy < 0.55:
        return {"style": "story", "why": "Dark, moody scene with calmer delivery" + env_note}
    if energy >= 0.55 or (dyn >= 0.5 and speech >= 0.5) or cuts >= 0.5:
        return {"style": "viral_pop", "why": "Loud, fast, high-energy moment" + env_note}
    if energy < 0.3 and speech < 0.5:
        return {"style": "chill", "why": "Calm, relaxed delivery" + env_note}
    return {"style": "clean", "why": "Balanced, informative delivery" + env_note}
