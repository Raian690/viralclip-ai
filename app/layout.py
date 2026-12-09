"""Smart 9:16 framing, decided scene by scene.

A plain centre-crop of a landscape video throws away the streamer's face-cam (usually in a corner)
and half of the gameplay. Edited videos are worse: they cut between full-screen faces and game
screens every few seconds, so ONE layout for the whole clip is always wrong for some of it.

So the app finds every scene cut inside the clip and picks a layout for each scene:

  stack  - face-cam on top, the FULL gameplay underneath, captions below  (a small face off to the side
           = a streamer's face-cam over the game)
  fill   - crop to 9:16 and follow the face          (a big face = a talking head / close-up)
  fit    - the whole frame over a blurred copy       (no face = gameplay, maps, menus: nothing is cut off)

A face only counts if it shows up in the same place repeatedly inside the scene (a real face-cam does,
a game character running around does not). Face finding uses YuNet (models/ folder), with OpenCV's
older detector as a fallback.
"""
import re
import subprocess
from pathlib import Path

import numpy as np

LAYOUTS = ("auto", "stack", "fill", "fit")
SAMPLES = 10                # frames looked at when the clip is a single scene
DENSE_FPS = 5               # frames per second looked at when the clip has several scenes
DET_W = 640                 # frames are shrunk to this width for detection
TOP_H = 700                 # height of the face-cam panel of the stacked layout at 1080x1920
MIN_SHOT = 0.6              # scenes shorter than this are merged into the previous one

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
_cascade = None
_yunet = None

LABELS = {"fill": "close-up", "stack": "streamer + gameplay", "fit": "whole-screen"}


def _even(x):
    return max(2, int(round(x)) // 2 * 2)


# ------------------------------------------------------------------ detectors
def _get_cascade():
    global _cascade
    if _cascade is None:
        import cv2
        for name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
            c = cv2.CascadeClassifier(cv2.data.haarcascades + name)
            if not c.empty():
                _cascade = c
                break
        else:
            raise RuntimeError("OpenCV face detector files are missing")
    return _cascade


def _get_yunet(w, h):
    """YuNet: a small, accurate face detector that copes with side views and small face-cams."""
    global _yunet
    import cv2
    if not MODEL_PATH.exists() or not hasattr(cv2, "FaceDetectorYN"):
        return None
    if _yunet is None:
        _yunet = cv2.FaceDetectorYN.create(str(MODEL_PATH), "", (w, h), 0.6, 0.3, 20)
    _yunet.setInputSize((w, h))
    return _yunet


def face_detector_available() -> bool:
    try:
        import cv2  # noqa: F401
        return MODEL_PATH.exists() or _get_cascade() is not None
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ face finding
def _frame_stream(video_path, info, start, end, fps_expr, max_frames):
    """Yield small BGR frames one at a time (so even a long clip never fills the memory)."""
    dur = max(0.5, end - start)
    sw = DET_W
    sh = _even(sw * info["height"] / info["width"])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", str(video_path), "-an", "-vf", f"fps={fps_expr},scale={sw}:{sh},format=bgr24",
           "-frames:v", str(max_frames), "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = sw * sh * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(sh, sw, 3)
    finally:
        p.stdout.close()
        p.wait()


def detect_faces(video_path, info, start, end, fps=None):
    """Per sampled frame, the faces found as normalised boxes (x, y, w, h each 0-1), plus frame times.

    fps=None samples SAMPLES frames spread over the clip; otherwise `fps` frames per second.
    """
    import cv2
    dur = max(0.5, end - start)
    if fps:
        fps_expr, max_frames = str(fps), int(dur * fps) + 1
    else:
        fps_expr, max_frames = f"{SAMPLES}/{dur:.3f}", SAMPLES
    per_frame = []
    for img in _frame_stream(video_path, info, start, end, fps_expr, max_frames):
        sh, sw = img.shape[:2]
        yunet = _get_yunet(sw, sh)
        boxes = []
        if yunet is not None:
            _ok, faces = yunet.detect(img)
            for f in (faces if faces is not None else []):
                x, y, w, h = [float(v) for v in f[:4]]
                x, y = max(x, 0.0), max(y, 0.0)
                boxes.append((x / sw, y / sh, min(w, sw - x) / sw, min(h, sh - y) / sh))
        else:
            g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            found = _get_cascade().detectMultiScale(g, scaleFactor=1.1, minNeighbors=6,
                                                    minSize=(max(24, sw // 32), max(24, sw // 32)))
            boxes = [(x / sw, y / sh, w / sw, h / sh) for (x, y, w, h) in found]
        per_frame.append(boxes)
    n = len(per_frame)
    step = (1.0 / fps) if fps else dur / max(n, 1)
    return per_frame, [(i + 0.5) * step for i in range(n)]


def main_face(per_frame, min_support=0.3, min_frames=2):
    """The face that keeps showing up in (nearly) the same place. Returns a dict or None."""
    n = len(per_frame)
    if n == 0:
        return None
    dets = [(i, x + w / 2, y + h / 2, w, h) for i, boxes in enumerate(per_frame) for (x, y, w, h) in boxes]
    best = None
    for (_i, cx, cy, _w, _h) in dets:
        group = {}
        for (j, cx2, cy2, w2, h2) in dets:
            if abs(cx2 - cx) < 0.08 and abs(cy2 - cy) < 0.10:
                # at most one detection per frame: keep the biggest
                if j not in group or w2 * h2 > group[j][2] * group[j][3]:
                    group[j] = (cx2, cy2, w2, h2)
        if best is None or len(group) > len(best):
            best = group
    if not best or len(best) < max(min_frames, int(min_support * n + 0.5)):
        return None
    med = lambda k: float(np.median([v[k] for v in best.values()]))  # noqa: E731
    vals = list(best.values())
    return {"cx": med(0), "cy": med(1), "w": med(2), "h": med(3), "support": len(best) / n,
            # the area the face wanders over, so the face-cam crop never cuts the streamer off
            "ux0": min(v[0] - v[2] / 2 for v in vals), "ux1": max(v[0] + v[2] / 2 for v in vals),
            "uy0": min(v[1] - v[3] / 2 for v in vals), "uy1": max(v[1] + v[3] / 2 for v in vals),
            "by_frame": {j: (v[0], v[1]) for j, v in best.items()}}


# ------------------------------------------------------------------ scene cuts
def shot_cuts(video_path, info, start, end, threshold=0.30):
    """Times (seconds from the clip start) of hard cuts inside the clip."""
    dur = end - start
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", str(video_path), "-an", "-vf", f"scale=192:-2,select='gt(scene,{threshold})',showinfo",
           "-f", "null", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    times = sorted(float(m) for m in re.findall(r"pts_time:([0-9.]+)", p.stderr))
    cuts, last = [], 0.0
    for t in times:
        if t - last >= MIN_SHOT and dur - t >= MIN_SHOT:
            cuts.append(round(t, 3))
            last = t
    return cuts


# ------------------------------------------------------------------ planning
def _base():
    return {"name": "fit", "reason": "", "zoom_focus": (0.5, 0.5), "face": None, "path": None,
            "cam": None}


# The face-cam is a small part of the stream blown up to fill the top panel, which is where blockiness shows.
# Smooth the compression blocks first, scale with the best filter, then restore a little edge crispness.
CAM_UPSCALE = ("hqdn3d=1.6:1.6:5:5,scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int,"
               "unsharp=5:5:0.55:5:5:0.0")

CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")


def corner_rect(corner, W, H, share=0.34):
    """Crop (w, h, x, y) of a face-cam sitting in a screen corner, shaped like the top panel."""
    aspect_top = 1080 / TOP_H
    cw = _even(min(W * share, H * aspect_top))
    ch = _even(cw / aspect_top)
    x0 = 0 if corner.endswith("left") else W - cw
    y0 = 0 if corner.startswith("top") else H - ch
    return (int(cw), int(ch), int(x0), int(y0))


def find_cam_corner(video_path, info, start, end, frames=4):
    """Look inside each screen corner (at a higher zoom than the whole-frame search) for a steady face.
    Returns "top-left" | ... | None."""
    import cv2
    W, H = info["width"], info["height"]
    dur = max(0.5, end - start)
    best, best_n = None, 0
    for corner in CORNERS:
        cw, ch, cx, cy = corner_rect(corner, W, H)
        sw, sh = 480, _even(480 * ch / cw)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
               "-i", str(video_path), "-an", "-vf", f"fps={frames}/{dur:.3f},crop={cw}:{ch}:{cx}:{cy},scale={sw}:{sh},format=bgr24",
               "-frames:v", str(frames), "-f", "rawvideo", "-"]
        try:
            raw = subprocess.run(cmd, capture_output=True, timeout=120).stdout
        except Exception:  # noqa: BLE001
            continue
        size, hits = sw * sh * 3, 0
        for i in range(len(raw) // size):
            img = np.frombuffer(raw[i * size:(i + 1) * size], dtype=np.uint8).reshape(sh, sw, 3)
            yn = _get_yunet(sw, sh)
            if yn is not None:
                _ok, faces = yn.detect(img)
                hits += int(faces is not None and len(faces) > 0)
            else:
                g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
                hits += int(len(_get_cascade().detectMultiScale(g, 1.1, 5, minSize=(48, 48))) > 0)
        if hits > best_n:
            best, best_n = corner, hits
    return best if best_n >= max(2, frames // 2) else None


def _decide(face, W, H, requested, note="", cover=False, corner="auto"):
    """Turn "what face did we find" into a layout plan."""
    base = _base()
    if requested == "stack" and corner in CORNERS:        # you said where the streamer cam is: believe that
        return {**base, "name": "stack", "reason": f"Streamer cam taken from the {corner} corner (chosen by you)",
                "face": face, "cam": corner_rect(corner, W, H), "cover": cover}
    if face is None:
        if requested in ("stack", "fill"):
            return {**base, "reason": f"No face found, so showing the whole screen instead of '{requested}'" + note}
        return {**base, "reason": "No face-cam found, showing the whole screen" + note}

    area = face["w"] * face["h"]
    off_centre = abs(face["cx"] - 0.5) > 0.12 or min(face["cy"], 1 - face["cy"]) < 0.30
    if requested == "auto":
        if area < 0.006:
            name, why = "fit", "Face too small to matter, showing the whole screen"
        elif area < 0.12 and off_centre:
            name, why = "stack", "Face-cam over the game: streamer on top, full gameplay below"
        elif area >= 0.02:
            name, why = "fill", "Close-up: cropping to follow the speaker's face"
        else:
            name, why = "fit", "Small face in the middle of the screen, showing the whole screen"
    else:
        name, why = requested, "Chosen by you"

    out = {**base, "name": name, "reason": why, "face": face}
    if name == "stack":
        out["cam"] = _stack_rects(face, W, H)
        out["cover"] = cover
    elif name == "fill":
        out["path"], out["zoom_focus"] = _follow_path(face, W, H)
    return out


def plan(video_path, info, start, end, requested="auto", cover=False, corner="auto") -> dict:
    """One layout for the whole clip. Returns a dict with name, reason, and the numbers the graph needs."""
    W, H = info["width"], info["height"]
    requested = requested if requested in LAYOUTS else "auto"
    if W / H < 0.8:  # already vertical
        return {**_base(), "name": "fill", "reason": "Video is already vertical"}
    if requested == "fit":
        return {**_base(), "name": "fit", "reason": "Chosen by you: whole screen visible"}
    face, note = None, ""
    if requested == "stack" and corner in CORNERS:
        return _decide(None, W, H, requested, "", cover, corner)
    try:
        per_frame, times = detect_faces(video_path, info, start, end)
        face = main_face(per_frame)
        if face:
            face["times"] = times
    except Exception as e:  # noqa: BLE001 - detection is a helper; never fail an export because of it
        note = f" (face detection unavailable: {str(e)[:60]})"
    if requested == "stack" and face is None and corner == "auto":      # not found in the whole frame: look in the corners
        try:
            found = find_cam_corner(video_path, info, start, end)
        except Exception:  # noqa: BLE001
            found = None
        if found:
            pl = _decide(None, W, H, requested, "", cover, found)
            pl["reason"] = f"Streamer cam found automatically in the {found} corner"
            return pl
    return _decide(face, W, H, requested, note, cover, corner)


def plan_shots(video_path, info, start, end, requested="auto", cover=False, corner="auto") -> list:
    """The clip as a list of scenes: [{"t0", "t1", "plan"}], each with its own layout.

    Only layout "auto" works scene by scene. If you pick a layout yourself it is used for the whole clip.
    """
    W, H = info["width"], info["height"]
    dur = end - start
    if requested != "auto" or W / H < 0.8:
        return [{"t0": 0.0, "t1": dur, "plan": plan(video_path, info, start, end, requested, cover, corner)}]
    cuts = []
    try:
        cuts = shot_cuts(video_path, info, start, end)
    except Exception:  # noqa: BLE001
        cuts = []
    if not cuts:
        return [{"t0": 0.0, "t1": dur, "plan": plan(video_path, info, start, end, "auto")}]

    note = ""
    try:
        per_frame, times = detect_faces(video_path, info, start, end, fps=DENSE_FPS)
    except Exception as e:  # noqa: BLE001
        per_frame, times, note = [], [], f" (face detection unavailable: {str(e)[:60]})"
    bounds = [0.0] + cuts + [dur]
    shots = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = [i for i, t in enumerate(times) if a <= t < b]
        if not idx and times:   # a very short scene: use the nearest frame
            idx = [min(range(len(times)), key=lambda i: abs(times[i] - (a + b) / 2))]
        face = None
        if idx:
            # the face must be there for most of the scene, otherwise a cam that pops in and out
            # would leave an empty top panel half of the time: such scenes show the whole screen instead
            face = main_face([per_frame[i] for i in idx], min_support=0.6, min_frames=1)
            if face:
                face["times"] = [times[i] - a for i in idx]
        shots.append({"t0": a, "t1": b, "plan": _decide(face, W, H, "auto", note)})
    # neighbouring whole-screen scenes need no seam between them
    merged = [shots[0]]
    for s in shots[1:]:
        if s["plan"]["name"] == "fit" and merged[-1]["plan"]["name"] == "fit":
            merged[-1]["t1"] = s["t1"]
        else:
            merged.append(s)
    return merged


def summarize(shots) -> dict:
    """One-line description of what was chosen, for the clip card."""
    if len(shots) == 1:
        return shots[0]["plan"]
    counts = {}
    for s in shots:
        counts[s["plan"]["name"]] = counts.get(s["plan"]["name"], 0) + 1
    parts = [f"{n} {LABELS[k]}" for k, n in counts.items()]
    return {**_base(), "name": "smart", "zoom_focus": (0.5, 0.5),
            "reason": f"Scene by scene ({len(shots)} scenes): " + ", ".join(parts)}


def _stack_rects(face, W, H):
    """The face-cam crop (w, h, x, y in source pixels). The gameplay panel always shows the whole screen."""
    aspect_top = 1080 / TOP_H
    fw = face["w"] * W
    fcx = (face["ux0"] + face["ux1"]) / 2 * W
    fcy = (face["uy0"] + face["uy1"]) / 2 * H
    wander = (face["ux1"] - face["ux0"]) * W
    cam_w = min(max(fw * 3.2, wander * 1.8), W, H * aspect_top)
    cam_h = cam_w / aspect_top
    x0 = min(max(fcx - cam_w / 2, 0), W - cam_w)
    y0 = min(max(fcy - cam_h / 2, 0), H - cam_h)
    # face-cams usually sit flush against the frame edge, so snap if we are almost there
    if x0 < 0.04 * W:
        x0 = 0
    if x0 + cam_w > 0.96 * W:
        x0 = W - cam_w
    if y0 < 0.04 * H:
        y0 = 0
    if y0 + cam_h > 0.96 * H:
        y0 = H - cam_h
    return (int(cam_w), int(cam_h), int(x0), int(y0))


def _follow_path(face, W, H):
    """Where the 9:16 window should be over time (x in pixels), following the face smoothly."""
    cw = _even(H * 9 / 16)
    times, by_frame = face["times"], face["by_frame"]
    idx = sorted(by_frame)
    xs = [by_frame[i][0] * W for i in idx]
    ts = [times[i] for i in idx]
    # light smoothing so the picture never jitters
    if len(xs) >= 3:
        xs = [float(np.median(xs[max(0, k - 1):k + 2])) for k in range(len(xs))]
    path = []
    for t, x in zip(ts, xs):
        path.append((round(t, 2), int(min(max(x - cw / 2, 0), W - cw))))
    if len(path) == 1:
        path.append((path[0][0] + 1.0, path[0][1]))
    # ignore tiny movements: a perfectly still frame looks more professional than a nervous one
    if max(p[1] for p in path) - min(p[1] for p in path) < 0.04 * cw:
        mid = int(np.median([p[1] for p in path]))
        path = [(0.0, mid), (999.0, mid)]
    fy = float(min(max(face["cy"], 0.2), 0.8))
    return path, (0.5, fy)


def _x_expr(path):
    """ffmpeg expression for a window x position that glides linearly between the sampled points."""
    pts = path
    if len(pts) == 1:
        return str(pts[0][1])

    def build(i):
        if i == len(pts) - 1:
            return str(pts[-1][1])
        (t0, x0), (t1, x1) = pts[i], pts[i + 1]
        seg = f"{x0}+({x1}-{x0})*(t-{t0})/({t1}-{t0})" if t1 > t0 else str(x1)
        return f"if(lt(t,{t1}),{seg},{build(i + 1)})"

    return f"if(lt(t,{pts[0][0]}),{pts[0][1]},{build(0)})"


# ------------------------------------------------------------------ ffmpeg graph
def _cam_zoom(pl, w, h):
    """A subtle punch-in on the streamer panel only (never on the gameplay). pl["cam_zoom"] = (zoom expression, fps)."""
    z = pl.get("cam_zoom")
    if not z:
        return ""
    return (f",zoompan=z='{z[0]}':x='iw/2-iw/zoom/2':y='ih*0.4-ih/zoom*0.4':d=1:s={w}x{h}:fps={z[1]},setsar=1")


def graph(pl, info, BW, BH, pre="", src="[0:v]", out="[v1]", tag=""):
    """Filter-graph pieces that turn `src` into a BW x BH picture labelled `out`.

    pre is an optional filter prefix such as 'fps=30,'; tag keeps labels unique when several are combined.
    """
    W, H = info["width"], info["height"]
    if pl["name"] == "stack":
        cw, ch, cx, cy = pl["cam"]
        top = _even(BH * TOP_H / 1920)
        game_h = _even(BW * H / W)          # the whole gameplay, full width, nothing cropped
        if pl.get("cover"):                 # gameplay fills the entire bottom area (sides trimmed to fit)
            gh = _even(BH - top)
            return [f"{src}{pre}split=2[c{tag}][g{tag}]",
                    f"[c{tag}]crop={cw}:{ch}:{cx}:{cy},{CAM_UPSCALE.format(w=BW, h=top)}{_cam_zoom(pl, BW, top)}[ct{tag}]",
                    f"[g{tag}]scale={BW}:{gh}:force_original_aspect_ratio=increase:flags=lanczos,crop={BW}:{gh}[gm{tag}]",
                    f"[ct{tag}][gm{tag}]vstack=inputs=2,setsar=1{out}"]
        return [f"{src}{pre}split=3[c{tag}][g{tag}][b{tag}]",
                f"[b{tag}]scale={BW}:{BH}:force_original_aspect_ratio=increase,crop={BW}:{BH},"
                f"boxblur=luma_radius=40:luma_power=2,eq=brightness=-0.10[bb{tag}]",
                f"[c{tag}]crop={cw}:{ch}:{cx}:{cy},{CAM_UPSCALE.format(w=BW, h=top)}{_cam_zoom(pl, BW, top)}[ct{tag}]",
                f"[g{tag}]scale={BW}:{game_h}:flags=lanczos[gm{tag}]",
                f"[bb{tag}][ct{tag}]overlay=0:0[t1{tag}]",
                f"[t1{tag}][gm{tag}]overlay=0:{top}:shortest=1,"
                f"drawbox=x=0:y={top - 3}:w=iw:h=6:color=black@0.85:t=fill,setsar=1{out}"]
    if pl["name"] == "fill" and pl["path"]:
        cw = _even(H * 9 / 16)
        return [f"{src}{pre}crop=w={cw}:h={H}:x='{_x_expr(pl['path'])}':y=0,"
                f"scale={BW}:{BH}:flags=lanczos,setsar=1{out}"]
    if pl["name"] == "fill":   # already vertical, or no face: cover-crop around the centre
        return [f"{src}{pre}scale={BW}:{BH}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={BW}:{BH},setsar=1{out}"]
    # fit: whole frame over a blurred copy
    return [f"{src}{pre}split=2[bg{tag}][fg{tag}]",
            f"[bg{tag}]scale={BW}:{BH}:force_original_aspect_ratio=increase,crop={BW}:{BH},"
            f"boxblur=luma_radius=40:luma_power=2,eq=brightness=-0.08[b{tag}]",
            f"[fg{tag}]scale={BW}:-2:flags=lanczos[f{tag}]",
            f"[b{tag}][f{tag}]overlay=(W-w)/2:(H-h)/2,setsar=1{out}"]


def graph_shots(shots, info, BW, BH, fps):
    """The whole picture: each scene gets its own layout, then the scenes are joined back together."""
    if len(shots) == 1:
        return graph(shots[0]["plan"], info, BW, BH, f"fps={fps},")
    n = len(shots)
    g = [f"[0:v]fps={fps},split={n}" + "".join(f"[i{k}]" for k in range(n))]
    outs = []
    for k, s in enumerate(shots):
        end = f":end={s['t1']:.3f}" if k < n - 1 else ""     # the last scene runs to the end
        g.append(f"[i{k}]trim=start={s['t0']:.3f}{end},setpts=PTS-STARTPTS[s{k}]")
        g += graph(s["plan"], info, BW, BH, "", src=f"[s{k}]", out=f"[p{k}]", tag=str(k))
        outs.append(f"[p{k}]")
    g.append("".join(outs) + f"concat=n={n}:v=1:a=0[v1]")
    return g
