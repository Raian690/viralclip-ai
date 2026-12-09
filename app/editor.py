"""Per-clip editing: caption looks, caption/hook settings, text edits and trimming.

An "edit" is a small JSON object the editor window sends. `normalize` checks it (unknown values are dropped, numbers are
clamped), `apply_style` turns it into a caption style for captions.build_ass, `apply_text` swaps in corrected words.

    {"captions": true, "look": "hormozi", "uppercase": true, "inactive": 100, "position": "auto|top|middle|bottom",
     "size": "s|m|l|xl", "one_word": false, "reveal": false, "anim": "pop|glow|box|none|type|single|lines",
     "font": "montserrat", "text": ["corrected", "words"],
     "hook": {"on": true, "text": "…", "pos": "auto|top|cam|middle|bottom", "look": "classic|box|yellow", "seconds": 3.2, "size": 1.0},
     "trim": {"start": -2.0, "end": 3.5}, "layout": "auto", "cam": "auto", "zoom": true, "sfx": true, "cleanup": true, "intro": "zoom"}
"""
import re

from . import layout, sfx, styles

# Caption looks (the preset grid of the editor). Colours are ASS &HBBGGRR&. Anything a look leaves out stays as the style has it.
LOOKS = {
    "default":   {"label": "Default",   "dot": "#ffd400", "primary": "&H00FFFFFF&", "highlight": "&H0000D4FF&", "emph": "&H0000D4FF&", "outline_color": "&H00000000&", "outline": 0.10, "box": False},
    "hormozi":   {"label": "Hormozi",   "dot": "#ffe600", "primary": "&H00FFFFFF&", "highlight": "&H0000E6FF&", "emph": "&H0000E6FF&", "outline_color": "&H00000000&", "outline": 0.12, "box": False, "uppercase": True, "font": "Montserrat ExtraBold"},
    "pill":      {"label": "Pill",      "dot": "#7c4dff", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&HB0FF4D7C&", "outline": 0.30, "box": True},
    "one_word":  {"label": "One word",  "dot": "#ffffff", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&H00000000&", "outline": 0.10, "box": False, "words_per_line": 1, "chunk": "phrase"},
    "clean":     {"label": "Clean",     "dot": "#ffffff", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&H00000000&", "outline": 0.06, "box": False, "uppercase": False},
    "cine":      {"label": "Cine",      "dot": "#ff6a1a", "primary": "&H00F0F0F0&", "highlight": "&H00126AFF&", "emph": "&H00126AFF&", "outline_color": "&H00000000&", "outline": 0.05, "box": False, "uppercase": False, "font": "Poppins SemiBold"},
    "lime_box":  {"label": "Lime box",  "dot": "#a6ff1a", "primary": "&H00000000&", "highlight": "&H00000000&", "emph": "&H00000000&", "outline_color": "&H001AFFA6&", "outline": 0.28, "box": True},
    "tiktok":    {"label": "TikTok",    "dot": "#ff2d55", "primary": "&H00FFFFFF&", "highlight": "&H00553DFF&", "emph": "&H00553DFF&", "outline_color": "&H00000000&", "outline": 0.10, "box": False, "font": "Poppins ExtraBold"},
    "reels":     {"label": "Reels",     "dot": "#e1306c", "primary": "&H00FFFFFF&", "highlight": "&H009D4DFF&", "emph": "&H009D4DFF&", "outline_color": "&H00000000&", "outline": 0.08, "box": False, "font": "Poppins SemiBold"},
    "shorts_pop": {"label": "Shorts Pop", "dot": "#ff0000", "primary": "&H00FFFFFF&", "highlight": "&H000000FF&", "emph": "&H000000FF&", "outline_color": "&H00000000&", "outline": 0.12, "box": False, "uppercase": True, "font": "Titan One"},
    "gold_glow": {"label": "Gold Glow", "dot": "#ffc800", "primary": "&H0055D7FF&", "highlight": "&H0000C8FF&", "emph": "&H0000C8FF&", "outline_color": "&H00004A8A&", "outline": 0.10, "box": False},
    "neon":      {"label": "Neon",      "dot": "#00ff88", "primary": "&H00FFFFFF&", "highlight": "&H0088FF00&", "emph": "&H0088FF00&", "outline_color": "&H0044AA00&", "outline": 0.10, "box": False},
    "cyber":     {"label": "Cyber",     "dot": "#00e5ff", "primary": "&H00FFFFFF&", "highlight": "&H00FFE500&", "emph": "&H00FFE500&", "outline_color": "&H00552200&", "outline": 0.10, "box": False},
    "karaoke":   {"label": "Karaoke",   "dot": "#ff7a85", "primary": "&H00FFFFFF&", "highlight": "&H00857AFF&", "emph": "&H00857AFF&", "outline_color": "&H00000000&", "outline": 0.09, "box": False},
    "minimal":   {"label": "Minimal",   "dot": "#ffffff", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&H00000000&", "outline": 0.03, "box": False, "uppercase": False, "font": "Poppins SemiBold", "shadow": 2},
    "beast":     {"label": "Beast",     "dot": "#ffd400", "primary": "&H00FFFFFF&", "highlight": "&H0000D4FF&", "emph": "&H0000D4FF&", "outline_color": "&H00000000&", "outline": 0.16, "box": False, "uppercase": True, "font": "Titan One"},
    "boxed":     {"label": "Boxed",     "dot": "#7c3aed", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&HB0ED3A7C&", "outline": 0.26, "box": True},
    "speed_neon": {"label": "Neon Pop", "dot": "#39ff14", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&H00000000&", "outline": 0.05, "box": False, "uppercase": True, "font": "Montserrat ExtraBold", "anim": "type", "halo": True, "spacing": 3,
                   "palette": ["&H0000F0FF&", "&H00FF8A2A&", "&H0020FF39&", "&H002A2AFF&", "&H00FF2AD4&"]},   # yellow, blue, green, red, magenta glow
    "neon_italic": {"label": "Neon Italic", "dot": "#ff2ad4", "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&", "outline_color": "&H00000000&", "outline": 0.04, "box": False, "uppercase": True, "font": "Montserrat ExtraBold", "italic": -1, "anim": "glow", "halo": True, "spacing": 4,
                    "palette": ["&H00FFFFFF&", "&H0020FF39&", "&H002A2AFF&", "&H0000F0FF&", "&H00FF2AD4&"]},   # white lines, then green / red / yellow / magenta glow
    "classic":   {"label": "Classic",   "dot": "#ffd200", "primary": "&H00FFFFFF&", "highlight": "&H0000D2FF&", "emph": "&H0000D2FF&", "outline_color": "&H00000000&", "outline": 0.07, "box": False, "uppercase": False, "font": "Poppins SemiBold"},
}

FX_KINDS = {"flash": "White flash", "shake": "Shake", "punch": "Zoom punch", "glitch": "Glitch", "bw": "Black & white", "blur": "Blur",
            "vignette": "Dark edges", "invert": "Invert colours", "noise": "Film grain"}
FRAME_STYLES = {"none": "No frame", "solid": "Solid border", "neon": "Neon border", "double": "Double line", "corners": "Corner brackets", "film": "Cinema bars"}
ANIM_CHOICES = ("pop", "glow", "box", "none", "type", "single", "lines")
POSITIONS = {"top": 0.22, "middle": 0.50, "bottom": 0.76}
SIZES = {"s": 1.0, "m": 1.25, "l": 1.5, "xl": 1.8}
HOOK_POS = ("auto", "top", "cam", "middle", "bottom")
HOOK_LOOKS = ("classic", "box", "yellow")
MAX_TEXT_WORDS = 400
MIN_CLIP, MAX_CLIP, MAX_SHIFT = 3.0, 120.0, 60.0


def _num(v, lo, hi, default=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    if f != f:                       # NaN
        return default
    return max(lo, min(hi, f))


def normalize(raw) -> dict:
    """Keep only what the editor knows about, with every value checked. Never raises."""
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    if isinstance(raw.get("captions"), bool):
        out["captions"] = raw["captions"]
    if raw.get("style") in styles.PRESETS:
        out["style"] = raw["style"]
    cp = raw.get("cap_pos")
    if isinstance(cp, dict):
        x, y = _num(cp.get("x"), 0.05, 0.95), _num(cp.get("y"), 0.04, 0.96)
        if x is not None and y is not None:
            out["cap_pos"] = {"x": round(x, 3), "y": round(y, 3)}
    if raw.get("look") in LOOKS:
        out["look"] = raw["look"]
    for k in ("uppercase", "one_word", "reveal"):
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    v = _num(raw.get("inactive"), 0, 100)
    if v is not None:
        out["inactive"] = int(round(v))
    if raw.get("position") in ("auto", *POSITIONS):
        out["position"] = raw["position"]
    if raw.get("size") in SIZES:
        out["size"] = raw["size"]
    if raw.get("anim") in ANIM_CHOICES:
        out["anim"] = raw["anim"]
    if raw.get("font") in styles.FONTS:
        out["font"] = raw["font"]
    if raw.get("intro") in styles.INTROS:
        out["intro"] = raw["intro"]
    if raw.get("layout") in layout.LAYOUTS:
        out["layout"] = raw["layout"]
    if raw.get("cam") == "auto" or raw.get("cam") in layout.CORNERS:
        out["cam"] = raw["cam"]
    for k in ("zoom", "sfx", "cleanup"):
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    # sounds the person placed on the timeline: [{t, kind, vol}], t = seconds into the final clip
    sa = []
    for it in (raw.get("sfx_add") or [])[:40]:
        if isinstance(it, dict) and it.get("kind") in sfx.KINDS and _num(it.get("t"), 0, 600) is not None:
            sa.append({"t": round(_num(it["t"], 0, 600), 2), "kind": it["kind"], "vol": round(_num(it.get("vol"), 0.05, 1.5) or 0.8, 2)})
    if sa:
        out["sfx_add"] = sorted(sa, key=lambda x: x["t"])
    # timed picture effects: [{t0, t1, kind}]
    fx = []
    for it in (raw.get("fx") or [])[:30]:
        if isinstance(it, dict) and it.get("kind") in FX_KINDS:
            a, b = _num(it.get("t0"), 0, 600), _num(it.get("t1"), 0, 600)
            if a is not None and b is not None and b > a:
                fx.append({"t0": round(a, 2), "t1": round(min(b, a + 20), 2), "kind": it["kind"]})
    if fx:
        out["fx"] = sorted(fx, key=lambda x: x["t0"])
    fr = raw.get("frame")
    if isinstance(fr, dict) and fr.get("style") in FRAME_STYLES and fr.get("style") != "none":
        col = str(fr.get("color") or "")
        out["frame"] = {"style": fr["style"], "color": col if re.fullmatch(r"#[0-9a-fA-F]{6}", col) else "#ffffff",
                        "size": fr.get("size") if fr.get("size") in ("thin", "medium", "thick") else "medium"}
    bg = _num(raw.get("bg_glow"), 0, 100)         # soft bloom over the whole picture (0 = off)
    if bg is not None:
        out["bg_glow"] = int(round(bg))
    text = raw.get("text")
    if isinstance(text, list) and len(text) <= MAX_TEXT_WORDS:
        out["text"] = [str(t).strip()[:40] for t in text if str(t).strip()]
    fixes = raw.get("fixes")
    if isinstance(fixes, list):
        out["fixes"] = []
        for f in fixes[:300]:
            if not isinstance(f, dict):
                continue
            t0, t1 = _num(f.get("t0"), 0, 36000), _num(f.get("t1"), 0, 36000)
            if t0 is None or t1 is None or not isinstance(f.get("text"), str):
                continue
            out["fixes"].append({"t0": round(min(t0, t1), 2), "t1": round(max(t0, t1), 2), "text": " ".join(f["text"].split())[:200]})
    adds = raw.get("adds")
    if isinstance(adds, list):
        out["adds"] = []
        for f in adds[:100]:
            if not isinstance(f, dict):
                continue
            t0, t1 = _num(f.get("t0"), 0, 36000), _num(f.get("t1"), 0, 36000)
            txt = " ".join(f["text"].split())[:200] if isinstance(f.get("text"), str) else ""
            if t0 is not None and t1 is not None and txt:
                out["adds"].append({"t0": round(min(t0, t1), 2), "t1": round(max(t0, t1), 2) if t1 != t0 else round(t0 + 2.0, 2), "text": txt})
    hook = raw.get("hook")
    if isinstance(hook, dict):
        h = {}
        if isinstance(hook.get("on"), bool):
            h["on"] = hook["on"]
        if isinstance(hook.get("text"), str):
            h["text"] = " ".join(hook["text"].split())[:120]
        if hook.get("pos") in HOOK_POS:
            h["pos"] = hook["pos"]
        if hook.get("look") in HOOK_LOOKS:
            h["look"] = hook["look"]
        s = _num(hook.get("seconds"), 1.0, 8.0)
        if s is not None:
            h["seconds"] = round(s, 1)
        hx, hy = _num(hook.get("x"), 0.05, 0.95), _num(hook.get("y"), 0.03, 0.97)
        if hx is not None and hy is not None:
            h["x"], h["y"] = round(hx, 3), round(hy, 3)
        z = _num(hook.get("size"), 0.6, 1.8)
        if z is not None:
            h["size"] = round(z, 2)
        out["hook"] = h
    trim = raw.get("trim")
    if isinstance(trim, dict):
        t = {}
        for k in ("start", "end"):
            v = _num(trim.get(k), -MAX_SHIFT, MAX_SHIFT)
            if v is not None:
                t[k] = round(v, 2)
        out["trim"] = t
    return out


def merge(old, new) -> dict:
    """The saved edit with the new one on top (hook / trim are merged key by key)."""
    out = {**(old or {}), **(new or {})}
    for k in ("hook", "trim"):
        if isinstance((old or {}).get(k), dict) and isinstance((new or {}).get(k), dict):
            out[k] = {**old[k], **new[k]}
    return out


def window(edit, start, end, duration):
    """(start, end) of the clip after the trim, kept inside the source and between MIN_CLIP and MAX_CLIP seconds."""
    t = (edit or {}).get("trim") or {}
    s = max(0.0, start + t.get("start", 0.0))
    e = min(duration, end + t.get("end", 0.0)) if duration else end + t.get("end", 0.0)
    if e - s < MIN_CLIP:
        e = min(duration or s + MIN_CLIP, s + MIN_CLIP)
        s = max(0.0, e - MIN_CLIP)
    if e - s > MAX_CLIP:
        e = s + MAX_CLIP
    return round(s, 2), round(e, 2)


def apply_style(st, edit):
    """Caption style with the editor's choices on top."""
    edit = edit or {}
    out = dict(st)
    look = LOOKS.get(edit.get("look"))
    if look:
        out.update({k: v for k, v in look.items() if k not in ("label", "dot")})
        out["palette"] = look.get("palette")
        out["spacing"] = look.get("spacing", 0)
        out["italic"] = look.get("italic", st.get("italic", 0))
        out["no_pop"] = False
    if "uppercase" in edit:
        out["uppercase"] = edit["uppercase"]
    if edit.get("font"):
        out = styles.with_font(out, edit["font"])
    if edit.get("size"):
        out["size"] = out["size"] * SIZES[edit["size"]]
    pos = edit.get("position")
    if pos in POSITIONS:
        out["pos_y"] = POSITIONS[pos]
    cp = edit.get("cap_pos")                       # dragged on the video: the centre of the captions
    if cp:
        out["pos_x"], out["pos_y"] = cp["x"], cp["y"]
    anim = edit.get("anim")
    if anim in ("type", "single", "lines", "glow"):
        out = styles.with_anim(out, anim)
    elif anim:
        out["anim"] = ""
        out["reveal"] = False
        out["no_pop"] = anim == "none"
        if anim == "none":
            out["highlight_scale"] = 100
        elif anim == "pop":
            out["highlight_scale"] = max(out["highlight_scale"], 112)
        elif anim == "box":
            out["box"] = True
            if look is None:
                out["outline_color"] = "&HB0000000&"
                out["outline"] = max(out["outline"], 0.26)
    if edit.get("one_word"):
        out["anim"] = "single" if out.get("anim") in ("single", "type", "glow", "lines") else out.get("anim", "")
        out["words_per_line"] = 1
        out["chunk"] = "phrase"
    if edit.get("reveal"):
        out["reveal"] = True
        if out.get("anim") in ("single", "type", "glow"):
            out["anim"] = "lines"
    if "inactive" in edit:
        out["inactive"] = edit["inactive"]
    return out


def apply_text(words, text, span=None):
    """Replace the spoken words by the corrected ones. Same count: one to one. Different count: spread over the same time."""
    text = [t for t in (text or []) if t]
    if not text:
        return words
    if not words:                       # nothing was heard: spread the typed words over the clip
        if not span:
            return words
        words = [{"start": span[0] + 0.3, "end": span[1] - 0.3, "word": ""}]
    if len(text) == len(words):
        return [{**w, "word": t} for w, t in zip(words, text)]
    t0, t1 = words[0]["start"], words[-1]["end"]
    total = sum(len(t) for t in text) or 1
    out, cur = [], t0
    for t in text:
        d = (t1 - t0) * len(t) / total
        out.append({"start": cur, "end": cur + d, "word": t})
        cur += d
    return out


def apply_fixes(words, fixes):
    """Corrections of single caption lines: every word that starts between t0 and t1 (seconds into the clip) is replaced by `text`.
    Same number of words keeps each word's timing; another number is spread over the same stretch; empty text removes the line."""
    out = list(words)
    for f in fixes or []:
        idx = [i for i, w in enumerate(out) if f["t0"] - 0.03 <= w["start"] <= f["t1"] + 0.03]
        if not idx:
            continue
        a, b = idx[0], idx[-1]
        new = f["text"].split()
        out[a:b + 1] = apply_text(out[a:b + 1], new) if new else []
    return out


def apply_adds(words, adds):
    """Lines typed in by hand where nothing was heard: the words are spread over [t0, t1] (seconds into the clip)."""
    out = list(words)
    for a in adds or []:
        new = a["text"].split()
        if new:
            out += apply_text([{"start": a["t0"], "end": a["t1"], "word": ""}], new)
    return sorted(out, key=lambda w: w["start"])


# ------------------------------------------------------------------ picture effects and frames (ffmpeg filter pieces)
def _en(a, b):
    return f"between(t,{a},{b})"


def fx_filters(edit, W, H) -> list:
    """Timed effects the person placed, as ffmpeg filters (applied in order, under the captions)."""
    out, zs, jx, jy = [], [], [], []
    for f in (edit or {}).get("fx", []):
        a, b, k = f["t0"], f["t1"], f["kind"]
        en = f"enable='{_en(a, b)}'"
        if k == "flash":
            out.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=white@0.8:t=fill:{en}")
        elif k == "bw":
            out.append(f"hue=s=0:{en}")
        elif k == "blur":
            out.append(f"gblur=sigma={max(6, round(W * 0.02))}:{en}")
        elif k == "vignette":
            out.append(f"vignette=PI/2.6:{en}")
        elif k == "invert":
            out.append(f"negate={en}")
        elif k == "noise":
            out.append(f"noise=alls=24:allf=t:{en}")
        elif k == "glitch":
            out.append(f"rgbashift=rh={-round(W * 0.025)}:rv={round(H * 0.004)}:bh={round(W * 0.025)}:{en}")
            out.append(f"noise=alls=18:allf=t:{en}")
        elif k == "punch":
            zs.append(f"0.14*{_en(a, b)}")
        elif k == "shake":
            zs.append(f"0.06*{_en(a, b)}")
            jx.append(f"{_en(a, b)}*sin(t*85)*{round(W * 0.018)}")
            jy.append(f"{_en(a, b)}*cos(t*97)*{round(H * 0.01)}")
    if zs:                           # zoom punches and shakes share one scale+crop so they never fight each other
        z = "1+" + "+".join(zs)
        out.append(f"scale=w='trunc({W}*({z})/2)*2':h='trunc({H}*({z})/2)*2':eval=frame")
        x = f"(iw-{W})/2" + ("+" + "+".join(jx) if jx else "")
        y = f"(ih-{H})/2" + ("+" + "+".join(jy) if jy else "")
        out.append(f"crop={W}:{H}:'{x}':'{y}'")
        out.append("setsar=1")
    return out


def frame_filters(edit, W, H) -> list:
    fr = (edit or {}).get("frame")
    if not fr:
        return []
    th = max(2, round(W * {"thin": 0.006, "medium": 0.012, "thick": 0.022}[fr["size"]]))
    col = "0x" + fr["color"].lstrip("#")
    box = lambda x, y, w, h, c, t: f"drawbox=x={x}:y={y}:w={w}:h={h}:color={c}:t={t}"
    s = fr["style"]
    if s == "solid":
        return [box(0, 0, "iw", "ih", col, th)]
    if s == "neon":
        return [box(0, 0, "iw", "ih", f"{col}@0.22", th * 4), box(0, 0, "iw", "ih", f"{col}@0.45", th * 2), box(round(th * 0.3), round(th * 0.3), f"iw-{round(th * 0.6)}", f"ih-{round(th * 0.6)}", col, max(2, th // 2))]
    if s == "double":
        g = th * 3
        return [box(0, 0, "iw", "ih", col, th), box(g, g, f"iw-{2 * g}", f"ih-{2 * g}", col, max(2, th // 2))]
    if s == "corners":
        m, L, t = round(W * 0.035), round(W * 0.13), round(th * 1.3)
        o = []
        for cx in (m, f"iw-{m + L}"):
            for cy in (m, f"ih-{m + t}"):
                o.append(box(cx, cy, L, t, col, "fill"))
        for cx in (m, f"iw-{m + t}"):
            for cy in (m, f"ih-{m + L}"):
                o.append(box(cx, cy, t, L, col, "fill"))
        return o
    if s == "film":
        bar = round(H * 0.075)
        return [box(0, 0, "iw", bar, "black", "fill"), box(0, f"ih-{bar}", "iw", bar, "black", "fill")]
    return []
