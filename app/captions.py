"""Build styled captions (ASS subtitle format) for one clip.

Three looks, chosen by the style preset:
  karaoke  - a short line, the spoken word is highlighted and pops            (hype, chill, clean ...)
  phrase   - 1-2 words at a time, colour changes every phrase, *stars* on key words (viral_pop, streamer)
  title    - only a small hook title at the top for a few seconds             (cinematic)
A hook title can also be added to any style.
"""
import re
import textwrap

from . import effects, styles

TITLE_FONT = "Poppins SemiBold"
HOOK_SECONDS = 3.2      # how long the hook title stays up
SAFE_BOTTOM = 0.20      # keep captions above the bottom 20%: the Shorts/TikTok/Reels title + buttons live there
SAFE_SIDE = 0.10        # ...and away from the right-hand button column (kept symmetric so text stays centred)
TITLE_SECONDS = 4.0


def _synthesize_words(seg):
    """If a segment has no word timings, spread its words across its duration by length."""
    tokens = seg["text"].split()
    if not tokens:
        return []
    total = sum(len(t) for t in tokens)
    t0, dur, out = seg["start"], seg["end"] - seg["start"], []
    for tok in tokens:
        d = dur * len(tok) / total
        out.append({"start": t0, "end": t0 + d, "word": tok})
        t0 += d
    return out


def words_for_clip(transcript, start, end):
    """Words that fall inside [start, end], with times shifted so the clip starts at 0."""
    words = []
    for seg in transcript.get("segments", []):
        if seg["end"] <= start or seg["start"] >= end:
            continue
        for w in seg.get("words") or _synthesize_words(seg):
            if w["end"] > start and w["start"] < end and w["word"].strip():
                words.append({"start": max(w["start"], start) - start,
                              "end": min(w["end"], end) - start,
                              "word": w["word"].strip()})
    return words


def first_sentence(words, max_chars=70) -> str:
    out = []
    for w in words:
        out.append(w["word"])
        if re.search(r"[.!?]$", w["word"]) or len(" ".join(out)) >= max_chars:
            break
    s = " ".join(out).strip()
    return (s[:max_chars].rstrip() + "…") if len(s) > max_chars else s


def _chunks(words, max_words, max_chars):
    chunk, chars = [], 0
    for w in words:
        if chunk and (len(chunk) >= max_words or chars + len(w["word"]) > max_chars):
            yield chunk
            chunk, chars = [], 0
        chunk.append(w)
        chars += len(w["word"]) + 1
        if re.search(r"[.!?,]$", w["word"]) and (len(chunk) >= 1):  # end the line at punctuation
            yield chunk
            chunk, chars = [], 0
    if chunk:
        yield chunk


def _line_breaks(chunk, limit):
    """Indices of the words that start a new line, decided from the WHOLE chunk so lines never jump while it fills."""
    out, n = set(), 0
    for j, w in enumerate(chunk):
        L = len(w["word"]) + (1 if n else 0)
        if limit and n and n + L > limit:
            out.add(j)
            n = 0
            L = len(w["word"])
        n += L
    return out


def _t(sec: float) -> str:
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def _title_lines(text: str) -> str:
    lines = textwrap.wrap(_esc(text), width=22)[:2]
    return "\\N".join(lines)


HOLD_GAP = 1.5      # a pause shorter than this between two lines is the same speech: keep the line on screen


def _dim(txt, opacity):
    """Words that are not being spoken, at `opacity` percent (100 = fully visible)."""
    if opacity >= 100:
        return txt
    a = round((100 - max(0, opacity)) * 255 / 100)
    return f"{{\\alpha&H{a:02X}&}}{txt}{{\\alpha&H00&}}"


def _line_end(last_end, next_start):
    """When a caption line disappears. Speech timestamps often end a word early, so during continuous speech the
    line stays until the next one starts (no blank flicker in the middle of a sentence); after a real pause it
    lingers briefly and goes."""
    if next_start is not None and next_start - last_end <= HOLD_GAP:
        return max(next_start, last_end + 0.25)
    return last_end + (0.6 if next_start is not None else 0.25)


def _eachchar(text, upper):
    return [(c.upper() if upper else c) for c in _esc(text)]


def _pulse(g0_ms, dur_ms, hi="&H30&", lo="&H98&", period=420, from_ms=0, cap=60):
    """Glow that breathes: the halo brightens and dims every `period` ms (the blinking neon of the reference clips).
    The beat follows the clip clock (g0_ms = when this line starts), so it keeps the same rhythm word after word."""
    half = period // 2
    k = int(g0_ms // half)
    out = [] if from_ms else [f"\\3a{hi if k % 2 == 0 else lo}\\bord{10 if k % 2 == 0 else 6}"]
    k = int((g0_ms + from_ms) // half)
    t = (k + 1) * half - int(g0_ms)
    while t < dur_ms and len(out) < cap:
        k += 1
        out.append(f"\\t({t},{t + half},\\3a{hi if k % 2 == 0 else lo}\\bord{10 if k % 2 == 0 else 6})")
        t += half
    return "".join(out)


def _typewriter_text(chunk, upper, shown="&H00&", pulse=None):
    """One phrase where every letter appears as it is said (letters keep their place: nothing shifts)."""
    t0, parts = chunk[0]["start"], []
    for wi, w in enumerate(chunk):
        chars = _eachchar(w["word"], upper)
        ws = (w["start"] - t0) * 1000
        span = min(max((w["end"] - w["start"]) * 0.85, 0.12), 0.6) * 1000
        for ci, ch in enumerate(chars):
            a = int(ws + span * ci / max(1, len(chars)))
            parts.append(f"{{\\alpha&HFF&\\t({a},{a + 40},\\alpha{shown}){pulse(a + 40) if pulse else ''}}}{ch}")
        if wi + 1 < len(chunk):
            parts.append(" ")
    return "".join(parts)


def _anim_chunks(words):
    return list(_chunks(words, 4, 24))


def _typewriter_events(words, st, pos):
    palette, out = st["palette"] or [st["primary"]], []
    chunks = _anim_chunks(words)
    for ci, chunk in enumerate(chunks):
        nxt = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else None
        start, end = chunk[0]["start"], _line_end(chunk[-1]["end"], nxt)
        if nxt is not None:
            end = min(end, nxt)
        end = max(end, start + 0.2)
        col = palette[ci % len(palette)]
        if st.get("halo"):          # pulsing neon halo behind the letters (layer 0), crisp letters on top (layer 1)
            ms = round((end - start) * 1000)
            out.append(f"Dialogue: 0,{_t(start)},{_t(end)},Default,,0,0,0,,{pos}{{\\c{col}\\3c{col}\\bord9\\blur10}}"
                       f"{_typewriter_text(chunk, st['uppercase'], '&H50&', lambda a, g0=start * 1000, d=ms: _pulse(g0, d, from_ms=a, cap=14))}")
        out.append(f"Dialogue: 1,{_t(start)},{_t(end)},Default,,0,0,0,,{pos}{{\\c{col}}}{_typewriter_text(chunk, st['uppercase'])}")
    return out


def _glow_events(words, st, pos):
    """Words join the line one by one: each fades in blurred, starts yellow and settles into the line colour, with a
    soft glow of that colour behind the line."""
    palette, out = st["palette"] or [st["primary"]], []
    yellow = "&H0000F0FF&"
    chunks = _anim_chunks(words)
    for ci, chunk in enumerate(chunks):
        col = palette[ci % len(palette)]
        first = yellow if col != yellow else "&H00FFFFFF&"
        nxt = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else None
        for i, w in enumerate(chunk):
            start = w["start"]
            end = chunk[i + 1]["start"] if i + 1 < len(chunk) else _line_end(w["end"], nxt)
            if nxt is not None:
                end = min(end, nxt)
            end = max(end, start + 0.08)
            crisp, halo = [], []
            for j in range(i + 1):
                txt = _esc(chunk[j]["word"])
                txt = txt.upper() if st["uppercase"] else txt
                if j < i:
                    crisp.append(f"{{\\c{col}\\blur0\\alpha&H00&}}{txt}")
                    halo.append(f"{{\\1a&HFF&\\3c{col}\\blur9}}{txt}")
                else:
                    crisp.append(f"{{\\alpha&HFF&\\blur6\\c{first}\\t(0,150,\\alpha&H00&\\blur0)\\t(0,330,\\c{col})}}{txt}")
                    halo.append(f"{{\\1a&HFF&\\3c{col}\\blur9}}{txt}")
            ms = round((end - start) * 1000)
            out.append(f"Dialogue: 0,{_t(start)},{_t(end)},Default,,0,0,0,,{pos}{{{_pulse(start * 1000, ms)}}}{' '.join(halo)}")
            out.append(f"Dialogue: 1,{_t(start)},{_t(end)},Default,,0,0,0,,{pos}{' '.join(crisp)}")
    return out


def _build_ass(words, width, height, vertical, style=None, title=None, add_words=True, layout_name="", hook=None, watermark="") -> str:
    """Return the text of an .ass subtitle file.

    title     - optional hook title shown at the top for a few seconds.
    add_words - False = no spoken captions (title only).
    hook      - how the title looks: {"pos": auto|top|cam|middle|bottom, "look": classic|box|yellow, "seconds", "size"}
    """
    hook = hook or {}
    st = style or styles.get(styles.DEFAULT)
    size_f = st["size"] * (1.0 if vertical else 1.25) * (1.6 if st.get("anim") == "single" else 1.0)   # one word: much bigger
    font_size = round(height * size_f)
    margin_v = round(height * (max(st["margin"], SAFE_BOTTOM) if vertical else 0.07))
    outline = max(2, round(font_size * st["outline"]))
    border_style = 3 if st["box"] else 1
    back = st["outline_color"] if st["box"] else "&H80000000&"
    t_size = round(height * 0.036 * (1.0 if vertical else 1.25))
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{st['font']},{font_size},{st['primary']},{st['primary']},{st['outline_color']},{back},"
        f"{st['bold']},{st['italic']},0,0,100,100,{st.get('spacing', 0)},0,{border_style},{outline},{st['shadow']},2,"
        f"{round(width * SAFE_SIDE)},{round(width * SAFE_SIDE)},{margin_v},1\n"
        f"Style: Title,{TITLE_FONT},{t_size},&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H80000000&,"
        f"-1,0,0,0,100,100,0,0,1,{max(2, round(t_size * 0.10))},2,8,"
        f"{round(width * 0.08)},{round(width * 0.08)},{round(height * (0.025 if vertical else 0.12))},1\n"
        f"Style: Mark,{TITLE_FONT},{round(height * 0.022)},&H00FFFFFF&,&H00FFFFFF&,&H00000000&,&H00000000&,"
        f"0,0,0,0,100,100,0,0,1,{max(1, round(height * 0.002))},0,2,0,0,{round(height * 0.035)},1\n"
        f"Style: HookBox,{TITLE_FONT},{t_size},&H00000000&,&H00000000&,&H00FFFFFF&,&H00FFFFFF&,"
        f"-1,0,0,0,100,100,0,0,3,{max(6, round(t_size * 0.32))},0,8,"
        f"{round(width * 0.08)},{round(width * 0.08)},{round(height * 0.025)},1\n"
        f"Style: HookYellow,{TITLE_FONT},{t_size},&H0000D4FF&,&H0000D4FF&,&H00000000&,&H80000000&,"
        f"-1,0,0,0,100,100,0,0,1,{max(3, round(t_size * 0.14))},2,8,"
        f"{round(width * 0.08)},{round(width * 0.08)},{round(height * 0.025)},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    stacked = False           # captions keep ONE position for every layout, so they never jump around
    pos_y = st["pos_y"]
    pos = ""
    if pos_y is not None and vertical:
        pos = f"{{\\an5\\pos({round(width * (st.get('pos_x') or 0.5))},{round(height * pos_y)})}}"
    lines = []

    # ------------------------------------------------------------ hook title
    title_text = (title or "").strip()
    if not title_text and st["mode"] == "title" and add_words:
        title_text = first_sentence(words)
    if title_text:
        # research-backed hook rule: the text must be on screen from the very first frame, then get out of the way
        shown = float(hook.get("seconds") or HOOK_SECONDS) if (title or "").strip() else min(TITLE_SECONDS, 99.0)
        t_start = 0.0 if (title or "").strip() else 0.2
        hpos = hook.get("pos") or "auto"
        hy = {"top": 0.07, "cam": 0.385, "middle": 0.5, "bottom": 0.72}.get(hpos)
        tpos = f"\\an8\\pos({width // 2},{round(height * hy)})" if (hy and vertical) else (
            f"\\an8\\pos({width // 2},{round(height * 0.385)})" if stacked else "")
        if hook.get("x") is not None and hook.get("y") is not None and vertical:      # dragged by hand: x, y = the centre of the box
            tpos = f"\\an5\\pos({round(width * hook['x'])},{round(height * hook['y'])})"
        hstyle = {"box": "HookBox", "yellow": "HookYellow"}.get(hook.get("look"), "Title")
        zoom = float(hook.get("size") or 1.0)
        fs = f"\\fscx{round(zoom * 100)}\\fscy{round(zoom * 100)}" if zoom != 1.0 else ""
        lines.append(f"Dialogue: 1,{_t(t_start)},{_t(t_start + shown)},{hstyle},,0,0,0,,"
                     f"{{{tpos}{fs}\\fad({0 if t_start == 0 else 250},300)}}{_title_lines(title_text)}")

    # spoken captions are drawn in every style (the title-only "Cinematic" look used to hide them)
    if not add_words or not words:
        return header + "\n".join(lines) + ("\n" if lines else "")

    # ------------------------------------------------------------ spoken captions
    flags = effects.emphasis_flags(words)
    for w, f in zip(words, flags):
        w["emph"] = f
    chunks = list(_chunks(words, st["words_per_line"], st["max_chars"]))
    scale = st["highlight_scale"]

    if st.get("anim") == "single":
        # ONE word at a time (the SPEED reference): colour changes per word, each word blurs in and pops as it is said
        palette = st["palette"] or [st["primary"]]
        prev = -1
        for i, w in enumerate(words):
            nxt = words[i + 1]["start"] if i + 1 < len(words) else None
            end = _line_end(w["end"], nxt)
            if nxt is not None:
                end = min(end, nxt)
            end = max(end, w["start"] + 0.08)
            k = (i * 7 + len(w["word"]) * 3 + 1) % len(palette)      # varied but repeatable; never the same twice in a row
            if k == prev:
                k = (k + 1) % len(palette)
            prev = k
            txt = _esc(w["word"])
            if st["uppercase"]:
                txt = txt.upper()
            lines.append(f"Dialogue: 0,{_t(w['start'])},{_t(end)},Default,,0,0,0,,"
                         f"{pos}{{\\c{palette[k]}\\blur8\\fscx135\\fscy135\\t(0,190,\\blur0\\fscx100\\fscy100)}}{txt}")
        return header + "\n".join(lines) + "\n"

    if st.get("anim") == "type":
        return header + "\n".join(lines + _typewriter_events(words, st, pos)) + "\n"
    if st.get("anim") == "glow":
        return header + "\n".join(lines + _glow_events(words, st, pos)) + "\n"

    if st["chunk"] == "phrase":
        palette = st["palette"]
        for ci, chunk in enumerate(chunks):
            start = chunk[0]["start"]
            end = _line_end(chunk[-1]["end"], chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else None)
            end = max(end, start + 0.45)
            txt = " ".join(_esc(w["word"]) for w in chunk)
            if st["uppercase"]:
                txt = txt.upper()
            if st["marks"] and any(w["emph"] for w in chunk):
                txt = f"{st['marks']}{txt}{st['marks']}"
            color = palette[ci % len(palette)] if palette else (
                st["emph"] if any(w["emph"] for w in chunk) else st["primary"])
            lines.append(f"Dialogue: 0,{_t(start)},{_t(end)},Default,,0,0,0,,"
                         f"{pos}{{\\c{color}" + ("" if st.get("no_pop") else "\\fscx85\\fscy85\\t(0,80,\\fscx100\\fscy100)") + f"}}{txt}")
        return header + "\n".join(lines) + "\n"

    for ci, chunk in enumerate(chunks):
        next_chunk_start = chunks[ci + 1][0]["start"] if ci + 1 < len(chunks) else None
        for i, w in enumerate(chunk):
            start = w["start"]
            if i + 1 < len(chunk):
                end = chunk[i + 1]["start"]
            else:
                end = _line_end(w["end"], next_chunk_start)
            end = max(end, start + 0.08)
            parts = []
            breaks = _line_breaks(chunk, st["line_chars"]) if st["reveal"] else set()
            for j, other in enumerate(chunk):
                if st["reveal"] and j > i:
                    break                      # this word has not been said yet: do not show it
                txt = _esc(other["word"])
                if st["uppercase"]:
                    txt = txt.upper()
                if j == i:
                    color = st["emph"] if other["emph"] else st["highlight"]
                    s = scale + (8 if other["emph"] and st["emph"] != st["highlight"] else 0)
                    # the active word starts normal size and pops up to `s` percent in 90 ms
                    pop = "" if st.get("no_pop") else f"\\t(0,90,\\fscx{s}\\fscy{s})"
                    parts.append(f"{{\\c{color}\\fscx100\\fscy100{pop}}}{txt}"
                                 f"{{\\c{st['primary']}\\fscx100\\fscy100}}")
                elif st["reveal"] and other["emph"]:        # an important word stays highlighted after it is said
                    parts.append(f"{{\\c{st['emph']}}}{txt}{{\\c{st['primary']}}}")
                else:
                    parts.append(_dim(txt, st.get("inactive", 100)))
                if j in breaks:
                    parts[-1] = "\\N" + parts[-1]
            body = " ".join(parts).replace(" \\N", "\\N")
            lines.append(f"Dialogue: 0,{_t(start)},{_t(end)},Default,,0,0,0,,{pos}{body}")
    return header + "\n".join(lines) + "\n"


def build_ass(words, width, height, vertical, style=None, title=None, add_words=True, layout_name="", hook=None, watermark="") -> str:
    """The .ass text; `watermark` adds a small, semi-see-through line at the bottom for the whole clip (free plan)."""
    text = _build_ass(words, width, height, vertical, style, title, add_words, layout_name, hook, watermark)
    if watermark:
        text = text.rstrip("\n") + f"\nDialogue: 9,{_t(0)},{_t(36000)},Mark,,0,0,0,,{{\\alpha&H66&}}{_esc(watermark)}\n"
    return text
