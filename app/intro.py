"""The opening effect of the Gaming look, measured frame by frame from the reference clip (60 fps).

What the reference does in its first half second (numbers are from the clip, not guessed):
  * BLUR: both panels (and the first caption) start heavily blurred. The blur is held for ~0.12 s, then drops
    steeply: strong at 0.13 s, light at 0.17 s, sharp from 0.18 s.
  * EXPOSURE: the picture starts blown out (bright and washed out) and settles back to normal over ~0.5 s. Slow
    at first, fastest between 0.1 and 0.35 s. Colour comes back with it (saturation starts at roughly 40-65 %).
  * No zoom: the framing does not change (the apparent zoom in the gameplay is the game's own camera).
  * The caption's colours are NOT washed out: the exposure effect goes under the captions, the blur over them.

Both are applied with time-limited filters on the full stream (no cutting / re-joining, so no seam and the audio
timing cannot move).
"""
EXPOSURE_SECONDS = 0.5
# (time, strength) points of the exposure fade, read from the reference clip's luma curve
EXPOSURE_CURVE = ((0.0, 1.0), (0.067, 0.96), (0.133, 0.78), (0.2, 0.53), (0.267, 0.36),
                  (0.333, 0.21), (0.4, 0.08), (0.467, 0.01), (0.5, 0.0))
WHITE = 0.8              # how far toward white the picture is pushed at the very start (0 = none, 1 = pure white)
# (sigma at 1080 px wide, from second, to second): held heavy, then drops in three quick steps
BLUR_STEPS = ((36.0, 0.0, 0.07), (30.0, 0.07, 0.12), (16.0, 0.12, 0.15), (4.0, 0.15, 0.19))


def _strength_expr(var="t"):
    """ffmpeg expression for the exposure strength at time t (piecewise-linear through EXPOSURE_CURVE)."""
    expr = "0"
    for (t0, a), (t1, b) in reversed(list(zip(EXPOSURE_CURVE, EXPOSURE_CURVE[1:]))):
        expr = f"if(lt({var},{t1}),{a}+({b}-{a})*({var}-{t0})/{t1 - t0:.4f},{expr})"
    return expr


def white_source(width, height, fps):
    """The all-white picture the opening is blended toward (a lavfi source line for the filtergraph)."""
    return f"color=c=white:s={width}x{height}:r={fps}:d={EXPOSURE_SECONDS + 0.2:.2f}"


def exposure():
    """Blend filter (inputs: picture, white source) to run BEFORE the captions are burnt in.

    The picture is mixed toward white by `WHITE * strength(t)`: out = in + (white - in) * k. Unlike adding
    brightness, this washes out dark gameplay just as visibly as bright gameplay (the reference shows a bright
    scene; a dark game must still get the same bleached opening)."""
    return (f"blend=all_expr='A+(B-A)*{WHITE}*({_strength_expr('T')})':shortest=0:"
            f"enable='lt(t,{EXPOSURE_SECONDS})'")


def blur(width):
    """Blur / focus-snap filters for the "flash" intro. Run them BEFORE the captions: the captions stay sharp."""
    k = width / 1080.0
    steps = [f"gblur=sigma={s * k:.1f}:enable='between(t,{a},{b - 0.001})'" for s, a, b in BLUR_STEPS]
    steps.append("unsharp=5:5:1.4:5:5:0:enable='between(t,0.19,0.3)'")     # the little snap as the picture comes into focus
    return ",".join(steps)


# ======================================================================================================
# "zoom" intro: measured from the LUCIA reference clip (30 fps, frame by frame)
#   * the face cam starts ~2.1x zoomed in and settles to 1.0x in ~0.35 s (ease-out)
#   * the gameplay starts ~1.4x zoomed with RADIAL zoom-blur streaks that fade in ~0.3 s
#   * the split line starts at ~42 % of its final height and slides down to it (ease-out, ~0.4 s)
#   * the captions stay sharp and stay where they are
ZOOM_SECONDS = 0.5
_F = 1.0 / 30.0
# value at frame 0, 1, 2 ... (30 fps); linear in between, 1.0 / 0 after the list ends
SPLIT_CURVE = (0.42, 0.42, 0.495, 0.62, 0.72, 0.80, 0.86, 0.906, 0.94, 0.963, 0.979, 0.99, 0.996, 0.998, 1.0)
CAM_ZOOM = (2.1, 2.1, 1.95, 1.8, 1.65, 1.5, 1.3, 1.2, 1.12, 1.08, 1.04, 1.02, 1.0)
GAME_ZOOM = (1.4, 1.4, 1.35, 1.3, 1.25, 1.2, 1.15, 1.1, 1.07, 1.04, 1.02, 1.01, 1.0)
STREAK = (0.10, 0.10, 0.09, 0.08, 0.065, 0.05, 0.035, 0.02, 0.01, 0.0)     # radial blur reach (fraction of size)
STREAK_COPIES = 5


def _pw(values, var, after):
    """Piecewise-linear ffmpeg expression through `values` (one per 1/30 s), `after` once the list is over."""
    expr = str(after)
    for k in range(len(values) - 2, -1, -1):
        t0, t1 = k * _F, (k + 1) * _F
        a, b = values[k], values[k + 1]
        expr = f"if(lt({var},{t1:.4f}),{a}+({b}-{a})*({var}-{t0:.4f})/{_F:.4f},{expr})"
    return expr


def zoom_graph(src, dst, W, H, top_h, fps):
    """Filtergraph lines turning [src] into [dst] with the zoom-punch opening (stack layout only).

    The first ZOOM_SECONDS are rebuilt from the finished top / bottom panels: each panel is scaled by its own
    zoom curve, the bottom one is smeared with radial streaks, the split line slides, then the result is joined
    to the untouched rest. Video only: audio timing cannot move. Run it BEFORE the captions are burnt in."""
    bot_h = H - top_h
    even = lambda e: f"ceil(({e})/2)*2"
    spl = f"({top_h}*({_pw(SPLIT_CURVE, 't', 1.0)}))"                 # split line y (px) as ffmpeg `t` expression
    spl_T = f"({top_h}*({_pw(SPLIT_CURVE, 'T', 1.0)}))"               # the same for blend (uses T)
    zc, zg = _pw(CAM_ZOOM, "t", 1.0), _pw(GAME_ZOOM, "t", 1.0)
    streak = _pw(STREAK, "t", 0.0)
    cover = f"(({H}-{spl})/{bot_h})"
    sg = f"max({zg},{cover})"
    L = ZOOM_SECONDS
    g = [f"[{src}]split=2[ia][ib]",
         f"[ia]trim=duration={L},setpts=PTS-STARTPTS,split=2[a1][a2]",
         f"[a1]crop={W}:{top_h}:0:0,scale=w='{even(f'{W}*{zc}')}':h='{even(f'{top_h}*{zc}')}':eval=frame[tz]",
         f"color=c=black:s={W}x{H}:r={fps}:d={L}[c1]",
         # zoom about the face (it sits ~40 % down the cam panel), not the panel centre, so the streamer is never zoomed out of frame
         f"[c1][tz]overlay=x='({W}-w)/2':y='0.4*{spl}-0.4*h':eval=frame[topc]",
         f"[a2]crop={W}:{bot_h}:0:{top_h},split={STREAK_COPIES}" + "".join(f"[g{i}]" for i in range(STREAK_COPIES))]
    for i in range(STREAK_COPIES):
        f = f"(1+{streak}*{i}/{STREAK_COPIES - 1})"
        alpha = f",format=yuva420p,colorchannelmixer=aa={1.0 / (i + 1):.4f}" if i else ""
        g.append(f"[g{i}]scale=w='{even(f'{W}*{sg}*{f}')}':h='{even(f'{bot_h}*{sg}*{f}')}':eval=frame{alpha}[s{i}]")
    g.append(f"color=c=black:s={W}x{H}:r={fps}:d={L}[c2]")
    prev = "c2"
    for i in range(STREAK_COPIES):
        g.append(f"[{prev}][s{i}]overlay=x='({W}-w)/2':y='({H}+{spl})/2-h/2':eval=frame[o{i}]")
        prev = f"o{i}"
    # blend in full-resolution planar RGB: in YUV 4:2:0 the chroma planes are half height, so Y would compare wrongly
    g.append(f"[topc]format=gbrp[tg]")
    g.append(f"[{prev}]format=gbrp[bg]")
    g.append(f"[tg][bg]blend=all_expr='if(lt(Y,{spl_T}),A,B)',setsar=1,format=yuv420p[intro]")
    g.append(f"[ib]trim=start={L},setpts=PTS-STARTPTS,setsar=1[rest]")
    g.append(f"[intro][rest]concat=n=2:v=1:a=0[{dst}]")
    return g
