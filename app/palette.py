"""Pick caption colours that FIT the video instead of using random ones.

How: look at a handful of frames of the clip, find the dominant colour of the picture, and build the
highlight colours from its complement / neighbours (so a blue-grey game screen gets warm orange-yellow
highlights, a warm face-cam shot gets cool cyan-blue ones). Text stays white with a dark outline so
it is readable on anything. If the picture has no real colour (black & white, grey), the style's own
accent colour is kept.
"""
import colorsys
import subprocess

import numpy as np

SAMPLE_W = 96
FRAMES = 8
HUE_NAMES = [(0.02, "red"), (0.07, "orange"), (0.17, "yellow"), (0.42, "green"), (0.53, "teal"),
             (0.70, "blue"), (0.80, "purple"), (0.93, "pink"), (1.01, "red")]


def hue_name(h):
    for limit, name in HUE_NAMES:
        if h < limit:
            return name
    return "red"


def _frames(video_path, info, start, end):
    dur = max(0.5, end - start)
    sh = max(2, int(SAMPLE_W * info["height"] / info["width"]) // 2 * 2)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", str(video_path), "-an", "-vf", f"fps={FRAMES}/{dur:.3f},scale={SAMPLE_W}:{sh},format=rgb24",
           "-frames:v", str(FRAMES), "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    size = SAMPLE_W * sh * 3
    n = len(raw) // size
    if n == 0:
        return None
    return np.frombuffer(raw[:n * size], dtype=np.uint8).reshape(n * sh, SAMPLE_W, 3)


def analyse(video_path, info, start, end) -> dict:
    """{"hue": 0-1 or None (no real colour), "strength": 0-1, "lum": 0-1 brightness}."""
    img = _frames(video_path, info, start, end)
    if img is None:
        return {"hue": None, "strength": 0.0, "lum": 0.5}
    return analyse_pixels(img)


def analyse_pixels(img) -> dict:
    px = img.reshape(-1, 3).astype(np.float32) / 255.0
    mx, mn = px.max(1), px.min(1)
    v = mx
    s = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    lum = float((0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]).mean())
    d = np.maximum(mx - mn, 1e-6)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    h = h % 1.0
    weight = s * v * (s > 0.22) * (v > 0.18)            # only pixels that really have a colour count
    strength = float(weight.mean())
    if strength < 0.04:
        return {"hue": None, "strength": strength, "lum": lum}
    hist, _ = np.histogram(h, bins=36, range=(0, 1), weights=weight)
    hist = hist + 0.5 * (np.roll(hist, 1) + np.roll(hist, -1))   # smooth around the colour wheel
    peak = int(np.argmax(hist))
    return {"hue": (peak + 0.5) / 36.0, "strength": strength, "lum": lum}


def _rel_lum(rgb):
    def ch(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _bright(h, s=0.80, min_lum=0.32):
    """A vivid colour of hue h, lightened until it is easy to read next to a dark outline."""
    rgb = colorsys.hsv_to_rgb(h % 1.0, s, 1.0)
    for _ in range(12):
        if _rel_lum(rgb) >= min_lum:
            break
        rgb = tuple(c + (1 - c) * 0.12 for c in rgb)
    return rgb


def _ass(rgb):
    r, g, b = (int(round(c * 255)) for c in rgb)
    return f"&H00{b:02X}{g:02X}{r:02X}&"


def _hex(rgb):
    return "#" + "".join(f"{int(round(c * 255)):02X}" for c in rgb)


def build(a, st) -> dict:
    """Colours for one clip. Returns {"style": changed style dict, "why": str, "swatches": [hex,...]}."""
    if st.get("mode") == "title":                       # a plain white title never needs recolouring
        return {"style": st, "why": "Plain white title", "swatches": ["#FFFFFF"]}
    hue = a["hue"]
    if hue is None:
        base = 0.58 if a["lum"] > 0.55 else 0.14        # grey picture: azure on bright, warm yellow on dark
        why = "Picture has little colour, so using a neutral " + ("blue" if a["lum"] > 0.55 else "gold") + " accent"
    else:
        base = (hue + 0.5) % 1.0                        # the complement stands out against the picture
        why = f"Matched to the picture: {hue_name(hue)} tones, so {hue_name(base)} highlights"
    main = _bright(base, 0.80)
    second = _bright(base + 0.07, 0.85)                 # neighbours on the colour wheel = harmonious
    third = _bright(base - 0.07, 0.78)
    white = (1.0, 0.98, 0.95)
    out = dict(st)
    out["primary"] = _ass(white)
    out["highlight"] = _ass(main)
    out["emph"] = _ass(second)
    if st.get("palette"):                               # "colour changes every phrase" styles
        out["palette"] = [_ass(main), _ass(white), _ass(second), _ass(white), _ass(third), _ass(white)]
    if st.get("box"):                                   # boxed captions: a dark tint of the picture's colour
        tint = colorsys.hsv_to_rgb(((hue if hue is not None else base) % 1.0), 0.55, 0.14)
        r, g, b = (int(round(c * 255)) for c in tint)
        out["outline_color"] = f"&H58{b:02X}{g:02X}{r:02X}&"
    swatches = [_hex(main), _hex(second), _hex(third), _hex(white)]
    return {"style": out, "why": why, "swatches": swatches}
