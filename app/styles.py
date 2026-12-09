"""Caption + effect style presets. Colours are ASS format: &HBBGGRR& (blue-green-red, not RGB!).

To add your own style, copy one preset, change its values, and give it a new key.
"""

PRESETS = {
    "hype": {
        "label": "Hype",
        "font": "Anton", "bold": 0, "italic": 0, "size": 0.050, "uppercase": True,
        "primary": "&H00FFFFFF&", "highlight": "&H0000E5FF&", "emph": "&H003C3CFF&",   # white / yellow / red
        "outline_color": "&H00000000&", "outline": 0.10, "box": False,
        "margin": 0.20, "words_per_line": 3, "max_chars": 20, "highlight_scale": 118,
        "zoom": 0.07,
        "sfx": {"open": "whoosh", "emph": "pop", "volume": 0.55},
    },
    "gaming": {   # like the "Peanut" reference: streamer on top, gameplay below, words appear as they are spoken
        "label": "Gaming",
        "font": "Anton", "bold": 0, "italic": 0, "size": 0.052, "uppercase": True,
        "primary": "&H00FFFFFF&", "highlight": "&H0000E5FF&", "emph": "&H0000E5FF&",   # white, the spoken word yellow
        "outline_color": "&H00000000&", "outline": 0.07, "box": False,
        "margin": 0.20, "words_per_line": 5, "max_chars": 34, "highlight_scale": 100,
        "pos_y": 0.365,                 # centred on the line between the streamer panel and the gameplay
        "reveal": True, "line_chars": 22,   # (used when single is off) a word shows up only when it is said
        "anim": "type",                 # typewriter (SPEED video: man peeing in peace). Others: "single", "glow", "lines"
        "palette": ["&H00FFFF00&", "&H0033FF33&", "&H0000F0FF&", "&H00FFFFFF&"],   # cyan, green, yellow, white
        "intro": "zoom",                # opening effect (see INTROS): "zoom" punch (default), "flash" blur + white-out, "" none
        "layout": "stack", "cover": True,   # streamer on top, gameplay fills the bottom
        "match_colors": False,          # keep the look exactly as designed
        "zoom": 0.06,                      # subtle punch-in on the streamer panel at important words
        "sfx": {"open": None, "emph": None, "volume": 0.0},   # no added effects: the original audio only
    },
    "chill": {
        "label": "Chill",
        "font": "Poppins SemiBold", "bold": 0, "italic": 0, "size": 0.040, "uppercase": False,
        "primary": "&H00FFFFFF&", "highlight": "&H00C8E6A8&", "emph": "&H0080C8FF&",   # white / mint / peach
        "outline_color": "&H60000000&", "outline": 0.05, "box": False,
        "margin": 0.18, "words_per_line": 5, "max_chars": 28, "highlight_scale": 106,
        "zoom": 0.03,
        "sfx": {"open": None, "emph": "ding", "volume": 0.30},
    },
    "clean": {
        "label": "Clean",
        "font": "Bebas Neue", "bold": 0, "italic": 0, "size": 0.038, "uppercase": False,
        "primary": "&H00FFFFFF&", "highlight": "&H00FFC84A&", "emph": "&H0050B4FF&",   # white / sky blue / orange
        "outline_color": "&H90000000&", "outline": 0.30, "box": True,
        "margin": 0.17, "words_per_line": 4, "max_chars": 26, "highlight_scale": 100,
        "zoom": 0.03,
        "sfx": {"open": None, "emph": "pop", "volume": 0.28},
    },
    "story": {
        "label": "Story",
        "font": "Abril Fatface", "bold": 0, "italic": 0, "size": 0.042, "uppercase": False,
        "primary": "&H00F0F0F0&", "highlight": "&H004AB0FF&", "emph": "&H003C3CE6&",   # off-white / amber / crimson
        "outline_color": "&H00000000&", "outline": 0.07, "box": False,
        "margin": 0.19, "words_per_line": 4, "max_chars": 24, "highlight_scale": 108,
        "zoom": 0.04,
        "sfx": {"open": "whoosh", "emph": "impact", "volume": 0.40},
    },
    "viral_pop": {   # inspired by the "Alicia Keys Song" reference: 1-2 words, colour changes every phrase
        "label": "Viral Pop",
        "font": "Titan One", "bold": 0, "italic": 0, "size": 0.080, "uppercase": True,
        "primary": "&H00FFFFFF&", "highlight": "&H00FFFF00&", "emph": "&H009314FF&",
        "outline_color": "&H00000000&", "outline": 0.085, "box": False,
        "margin": 0.20, "words_per_line": 2, "max_chars": 16, "highlight_scale": 100,
        "chunk": "phrase", "pos_y": 0.72, "marks": "*",
        # cyan, hot pink, yellow, orange, lime, blue, purple, red, magenta  (BGR order!)
        "palette": ["&H00FFFF00&", "&H009314FF&", "&H0000EBFF&", "&H00008CFF&", "&H0000FFAA&",
                    "&H00FF641E&", "&H00FF3CA0&", "&H00283CFF&", "&H00DC00FF&"],
        "zoom": 0.06,
        "sfx": {"open": None, "emph": "pop", "volume": 0.5},
    },
    "streamer": {   # inspired by the PUBG reference: one small white word at a time, mid-screen
        "label": "Streamer",
        "font": "Poppins ExtraBold", "bold": 0, "italic": 0, "size": 0.046, "uppercase": False,
        "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H0000E5FF&",
        "outline_color": "&H00000000&", "outline": 0.08, "box": False,
        "margin": 0.20, "words_per_line": 1, "max_chars": 16, "highlight_scale": 100,
        "chunk": "phrase", "pos_y": 0.70, "shadow": 1,
        "zoom": 0.04,
        "sfx": {"open": None, "emph": "pop", "volume": 0.35},
    },
    "cinematic": {   # inspired by the "This One Hits Different" reference: a small clean title on top
        "label": "Cinematic",
        "font": "Poppins SemiBold", "bold": 0, "italic": 0, "size": 0.030, "uppercase": False,
        "primary": "&H00FFFFFF&", "highlight": "&H00FFFFFF&", "emph": "&H00FFFFFF&",
        "outline_color": "&H00000000&", "outline": 0.05, "box": False,
        "margin": 0.20, "words_per_line": 4, "max_chars": 24, "highlight_scale": 100,
        "mode": "title", "pos_y": 0.17, "shadow": 2,
        "zoom": 0.05,
        "sfx": {"open": "whoosh", "emph": None, "volume": 0.35},
    },
}

# Values every preset gets unless it sets its own.
BASE = {
    "mode": "words",        # "words" = spoken captions, "title" = only a hook title at the top
    "chunk": "karaoke",     # "karaoke" = highlight each word, "phrase" = show 1-2 words at a time
    "pos_y": None,          # None = near the bottom; a number like 0.47 = that far down the screen
    "palette": None,        # list of colours to cycle through, one per phrase
    "marks": "",            # put this around emphasised phrases, e.g. "*" gives *VIBING*
    "shadow": 0,
    "reveal": False,        # True = a word appears only when it is spoken (earlier words of the line stay)
    "line_chars": 0,        # with reveal: start a new line after this many characters (0 = let the player wrap)
    "layout": None,         # a style may ask for a picture layout ("stack" = streamer on top, game below)
    "cover": False,         # stack layout: gameplay fills the whole bottom area instead of showing the full screen
    "match_colors": True,   # False = never recolour this style to match the video
    "anim": "",             # caption animation (Gaming): "single" | "type" | "glow" | "lines" ("" = the style's plain karaoke)
    "intro": "",            # opening effect of the Gaming look: "zoom" | "flash" | "" (none)
}

DEFAULT = "hype"

# Caption fonts you can pick when sending a clip to edit. Each one is tuned (size, line length) so the text fills the same width.
FONTS = {
    "montserrat": {"label": "Montserrat Extra Bold (clean, closest to the reference)", "font": "Montserrat ExtraBold", "size": 0.041, "line_chars": 21},
    "archivo":    {"label": "Archivo Heavy (thick, punchy)",                              "font": "Archivo Heavy",        "size": 0.041, "line_chars": 21},
    "oswald":     {"label": "Oswald Bold (tall and narrow)",                              "font": "Oswald Bold",          "size": 0.050, "line_chars": 24},
}
DEFAULT_FONT = "montserrat"

# Caption animations of the Gaming look, each measured from a reference clip
ANIMS = {
    "single": "One big word at a time (colour changes, blurs in)",
    "type":   "Typewriter (letters appear as he says them)",
    "glow":   "Glow-in (words fade in with a glow and colour shift)",
    "lines":  "Two steady lines (words appear when said)",
}
DEFAULT_ANIM = "type"

# Opening effects of the Gaming look, each measured from a reference clip
INTROS = {
    "zoom":  "Zoom punch (cam + gameplay zoom in and settle, radial streaks, sliding split)",
    "flash": "Blur + white-out (blurred and bleached, then sharpens)",
    "none":  "No opening effect",
}
DEFAULT_INTRO = "zoom"


def with_intro(st, key):
    """The style with the chosen opening effect (None / unknown = the style's own)."""
    if key not in INTROS:
        return st
    return {**st, "intro": "" if key == "none" else key}


def with_anim(st, key):
    """The style with the chosen caption animation applied (None / unknown = the style's own)."""
    if key not in ANIMS:
        return st
    return {**st, "anim": key, "reveal": key == "lines"}


def with_font(st, key):
    """The style with the chosen caption font applied (None / unknown key = the style's own font)."""
    f = FONTS.get(key)
    if not f:
        return st
    out = {**st, "font": f["font"], "size": f["size"]}
    if st.get("reveal"):
        out["line_chars"] = f["line_chars"]
    return out


def get(name):
    return {**BASE, **(PRESETS.get(name) or PRESETS[DEFAULT])}


def names():
    return list(PRESETS)
