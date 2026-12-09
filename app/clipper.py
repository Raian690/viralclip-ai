"""Cut a moment out of the source video, edit it, and export a ready-to-post vertical MP4.

What happens to each clip:
  1. smart 9:16 framing        (layout.py: streamer + gameplay stacked, face-follow crop, or fit-with-blur)
  2. smart zoom punch-ins      (on key words, aimed at the speaker's face when there is one)
  3. animated word captions    (captions.py, in the chosen style preset)
  4. hook title                (titles.py)
  5. audio cleanup + loudness  (audio.py)
  6. sound effects             (sfx.py)
  7. platform-safe encode      (1440x2560 by default, 30 fps, H.264 + AAC 48 kHz, fast start)
"""
import shutil
from pathlib import Path

from . import audio, captions, config, editor, intro, sync, effects, ffmpeg_utils, layout, palette, sfx, styles, titles, vibe

FPS = 30
ZOOM_SUPERSAMPLE = 1.5   # render bigger before zooming so punch-ins stay sharp
FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
PUNCH_LENGTH = 0.35      # seconds a zoom punch takes to settle back


def _even(x):
    return int(x) // 2 * 2


def _zoom_expr(punches, amount):
    pulses = "+".join(
        f"if(between(on/{FPS},{t},{t + PUNCH_LENGTH}),1-(on/{FPS}-{t})/{PUNCH_LENGTH},0)" for t in punches)
    return f"1+{amount}*({pulses})"


def _zoomable(punches, shots):
    """Keep only the zoom moments that are safe: inside a close-up scene, away from its cuts."""
    if shots is None:
        return list(punches)
    keep = []
    for t in punches:
        for s in shots:
            if s["t0"] <= t < s["t1"]:
                if (s["plan"]["name"] == "fill" and t >= s["t0"] + 0.5
                        and t + PUNCH_LENGTH <= s["t1"] - 0.15):
                    keep.append(t)
                break
    return keep


def export_clip(video_path, info, transcript, start, end, out_path, *,
                add_captions=True, vertical=True, style="auto", sfx_on=False, zoom_on=False,
                breakdown=None, layout_mode="auto", title="", cleanup=False, rank=1,
                match_colors=True, ai=None, font=None, cam=None, caption_delay=None, out_width=None, anim=None, intro_fx=None, edit=None, draft=False, watermark=False) -> dict:
    """Render one clip and return a dict describing exactly what was done.

    style:       "auto" (pick from the vibe) or a preset name from styles.py
    layout_mode: "auto" | "stack" | "fill" | "fit"  (see layout.py)
    title:       "" = no on-screen title, "auto" = made from the speech, anything else = that exact text
    cleanup:     denoise + even out + normalise the audio to -14 LUFS
    """
    edit = edit or {}
    out_path = Path(out_path).resolve()
    video_path = Path(video_path).resolve()
    dur = end - start
    if edit.get("captions") is False:
        add_captions = False
    if vertical:
        W = _even(out_width or config.OUTPUT_WIDTH)
        H = _even(W * 16 / 9)
    else:
        W, H = _even(info["width"]), _even(info["height"])

    words = captions.words_for_clip(transcript, start, end)
    if edit.get("text"):                  # corrected words from the subtitle editor (times here are seconds into the clip)
        words = editor.apply_text(words, edit["text"], span=(0.0, dur))
    if edit.get("fixes"):                 # single lines corrected by hand
        words = editor.apply_fixes(words, edit["fixes"])
    if edit.get("adds"):
        words = editor.apply_adds(words, edit["adds"])
    # speech recognition marks words a little early; show them a touch later (adjustable on the clip card)
    delay, delay_how = (float(caption_delay), "chosen") if caption_delay is not None else (config.CAPTION_DELAY, "default")
    if caption_delay is None and words and info.get("has_audio", True):
        delay, delay_how = sync.auto_delay(video_path, start, end, words, out_path.parent, config.CAPTION_DELAY)
    for w in words:
        w["start"] = min(w["start"] + delay, max(dur - 0.05, 0.0))
        w["end"] = min(w["end"] + delay, dur)
    text = " ".join(w["word"] for w in words)

    if style == "auto":
        look = vibe.measure_look(video_path, start, end)
        choice = vibe.choose_style(breakdown, text, look)
    else:
        choice = {"style": style if style in styles.PRESETS else styles.DEFAULT, "why": "Chosen by you"}
    st = styles.get(choice["style"])
    if st.get("layout") and layout_mode == "auto":      # e.g. Gaming = streamer on top, gameplay below
        layout_mode = st["layout"]
    colors = None
    if match_colors and st.get("match_colors", True):
        try:
            colors = palette.build(palette.analyse(video_path, info, start, end), st)
            st = colors["style"]
        except Exception:      # colour matching is a bonus: never let it break an export
            colors = None
    if font:
        st = styles.with_font(st, font)
    if anim:
        st = styles.with_anim(st, anim)
    if intro_fx:
        st = styles.with_intro(st, intro_fx)
    st = editor.apply_style(st, edit)
    meta = titles.make(words, choice["style"], rank=rank)
    if ai:                                            # optional AI review (llm.py) may supply a better hook / title
        meta = {**meta, **{k: v for k, v in (("hook", ai.get("hook_text")), ("title", ai.get("title"))) if v}}

    plan = effects.plan(words, st)
    events = list(plan["sfx"]) if sfx_on else []
    extra = editor.normalize({k: (edit or {}).get(k) for k in ("sfx_add", "fx", "frame")})      # clean copy of the effects the person placed
    events += [(a["t"], a["kind"], a["vol"]) for a in extra.get("sfx_add", []) if a["t"] < dur - 0.05]   # sounds the person placed

    # ---------------------------------------------------------------- picture
    if vertical:
        shots = layout.plan_shots(video_path, info, start, end, layout_mode, cover=bool(st.get("cover")), corner=cam or "auto")
        lay = layout.summarize(shots)
    else:
        shots = None
        lay = {"name": "original", "reason": "Landscape export keeps the original shape", "zoom_focus": (0.5, 0.5)}
    # Smart zoom: only on close-up scenes (never on gameplay, so it can never hide the game), and never
    # right next to a scene cut. Everything else stays perfectly steady.
    punches = _zoomable(plan["punches"], shots) if zoom_on else []
    if lay["name"] == "smart":
        lay = {**lay, "zoom_focus": (0.5, 0.45)}
    cam_punches = []
    if zoom_on and shots and st["zoom"] and plan["punches"]:           # stacked layout: a gentle punch-in on the streamer panel
        for sh in shots:
            if sh["plan"]["name"] == "stack":
                sh["plan"]["cam_zoom"] = (_zoom_expr(plan["punches"], st["zoom"]), FPS)
                cam_punches = list(plan["punches"])
    S = ZOOM_SUPERSAMPLE if punches else 1.0
    BW, BH = _even(W * S), _even(H * S)
    pre = f"fps={FPS},"
    if vertical:
        graph = layout.graph_shots(shots, info, BW, BH, FPS)
    else:
        graph = [f"[0:v]{pre}scale={BW}:{BH}[v1]"]

    tail = []
    if punches:
        fx, fy = lay["zoom_focus"]
        tail.append(f"zoompan=z='{_zoom_expr(punches, st['zoom'])}':"
                    f"x='min(max(iw*{fx:.3f}-iw/zoom/2,0),iw-iw/zoom)':"
                    f"y='min(max(ih*{fy:.3f}-ih/zoom/2,0),ih-ih/zoom)':d=1:s={W}x{H}:fps={FPS}")
        tail.append("setsar=1")

    # ---------------------------------------------------------------- captions + title
    title_text = ""
    if title == "auto":
        title_text = meta["hook"]
    elif title:
        title_text = title.strip()
    hook_edit = edit.get("hook") or {}
    if hook_edit.get("on") is False:
        title_text = ""
    elif hook_edit.get("text"):
        title_text = hook_edit["text"]
    wants_words = add_captions and bool(words)
    note, applied = None, False
    if wants_words or title_text or watermark:
        ass_name = out_path.stem + ".ass"
        (out_path.parent / ass_name).write_text(
            captions.build_ass(words, W, H, vertical, st, title=title_text, add_words=add_captions,
                               layout_name=lay["name"], hook=hook_edit,
                               watermark=config.WATERMARK_TEXT if watermark else ""),
            encoding="utf-8")
        fonts_local = out_path.parent / "fonts"      # bundled fonts, copied next to the clip: relative path, no escaping
        if FONTS_DIR.is_dir() and not fonts_local.exists():
            try:
                shutil.copytree(FONTS_DIR, fonts_local, ignore=shutil.ignore_patterns("licenses"))
            except FileExistsError:      # another render of the same job copied them first
                pass
        tail.append(f"ass={ass_name}:fontsdir=fonts")
        applied = wants_words
    if add_captions and not words:
        note = ("No speech was found in this moment, so no spoken captions were added."
                if transcript.get("segments") else
                (transcript.get("warning") or "Captions are OFF for this clip: speech recognition did not produce a transcript."))
    mode = st.get("intro") if st.get("intro") is not True else "flash"
    if mode == "zoom" and not (lay["name"] == "stack" and len(shots or []) == 1 and not st.get("no_zoom_intro")):
        mode = "flash"                 # the zoom punch rebuilds the two stacked panels: only for ONE stacked scene.
                                       # Scene-by-scene or non-stacked clips get the blur look (never a wrong split)
    use_intro = bool(mode) and vertical and dur >= 1.5 and config.INTRO_FX
    src = "v1"
    if use_intro and mode == "zoom":
        graph += intro.zoom_graph("v1", "v1z", BW, BH, _even(BH * layout.TOP_H / 1920), FPS)   # [v1] is BW x BH
        src = "v1z"
    elif use_intro:                    # white-out + blur, both UNDER the captions so the captions stay sharp and vivid
        graph.append(intro.white_source(BW, BH, FPS) + "[wh]")
        graph.append(f"[v1][wh]{intro.exposure()}[v1b]")
        src = "v1b"
        tail.insert(0, intro.blur(BW))
    bg = int((edit or {}).get("bg_glow") or 0)
    if bg > 0:                         # soft bloom: blurred, saturated copy screened over the picture, under the captions
        sig = max(6, round(BW * 0.03))
        o = round(0.15 + 0.6 * bg / 100, 2)            # pulses about 1.1 times a second, like the neon in the reference clips
        graph.append(f"[{src}]split[gl0][gl1]")
        graph.append(f"[gl1]gblur=sigma={sig},eq=saturation=1.7:brightness=-0.04[glb]")
        graph.append(f"[gl0][glb]blend=all_expr='A*(1-{o}*(0.7+0.3*sin(T*7)))+(255-(255-A)*(255-B)/255)*{o}*(0.7+0.3*sin(T*7))'[glo]")
        src = "glo"
    look = editor.fx_filters(extra, W, H) + editor.frame_filters(extra, W, H)        # effects + frame go under the captions
    if look:
        at = next((i for i, f in enumerate(tail) if f.startswith("ass=")), len(tail))
        tail[at:at] = look
    graph.append(f"[{src}]{','.join(tail) if tail else 'null'}[v]")

    # ---------------------------------------------------------------- audio + render
    fmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    n = len(events)

    def render(denoise):
        g = list(graph)
        cmd = ["ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(video_path)]
        for _t, kind, _v in events:
            cmd += ["-i", str(sfx.sound_path(kind))]
        if info["has_audio"]:
            chain = (audio.cleanup_filter(video_path, start, dur, denoise) + "," if cleanup else "") + fmt
            g.append(f"[0:a]{chain}[a0]")
        else:
            cmd += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
            g.append(f"[{n + 1}:a]{fmt}[a0]")
        if events:
            for i, (t, _kind, vol) in enumerate(events, start=1):
                ms = max(0, int(t * 1000))
                g.append(f"[{i}:a]{fmt},adelay={ms}|{ms},volume={vol:.2f}[s{i}]")
            labels = "".join(f"[s{i}]" for i in range(1, n + 1))
            g.append(f"[a0]{labels}amix=inputs={n + 1}:duration=first:normalize=0,alimiter=limit=0.8:level=disabled[a]")
        else:
            g.append("[a0]alimiter=limit=0.8:level=disabled[a]")
        cmd += ["-filter_complex", ";".join(g), "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "ultrafast" if draft else "slow", "-crf", "30" if draft else "16", "-profile:v", "high", "-level:v", "5.1" if W > 1080 else "4.2",
                "-maxrate", "50M" if W > 1440 else "30M" if W > 1080 else "16M", "-bufsize", "100M" if W > 1440 else "60M" if W > 1080 else "32M", "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", str(FPS * 2),
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", out_path.name]
        ffmpeg_utils.run(cmd, cwd=out_path.parent)

    render(denoise=True)
    if cleanup and info["has_audio"]:
        # safety net: if cleanup ever leaves the clip (nearly) silent, redo it without noise reduction
        loud = audio.measure_loudness(out_path)["lufs"]
        if loud is None or loud < -40:
            render(denoise=False)

    return {"captions_applied": applied, "note": note, "style": choice["style"],
            "style_label": st["label"], "style_why": choice["why"],
            "zoom_count": len(punches) + len(cam_punches), "sfx_count": len(events),
            "layout": lay["name"], "layout_why": lay["reason"],
            "caption_delay": round(delay, 2), "caption_delay_how": delay_how,
            "title": meta["title"], "hook": title_text or None,
            "description": meta["description"], "hashtags": meta["hashtags"],
            "audio_cleanup": bool(cleanup and info["has_audio"]),
            "font": st["font"], "color_why": colors["why"] if colors else None,
            "swatches": colors["swatches"] if colors else None}
