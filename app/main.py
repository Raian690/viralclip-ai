"""Web server. Run with:  uvicorn app.main:app --reload"""
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import accounts, batch, captions, config, ctx, editor, ffmpeg_utils, health, jobs, layout, live, links, performance, publish, sfx, styles, fetch



@asynccontextmanager
async def _lifespan(_app):
    jobs.recover()       # anything half-finished when the server stopped is marked as interrupted
    batch.recover()
    yield


app = FastAPI(title="ViralClip AI", lifespan=_lifespan)

# ------------------------------------------------------------------ accounts
COOKIE = "vc_session"
_OPEN = ("/api/auth/", "/api/health", "/api/billing/webhook", "/api/billing/plans")


@app.middleware("http")
async def _who(request: Request, call_next):
    """With VIRALCLIP_AUTH=1 every /api call needs a signed-in user; the user id is made available to the rest of the app."""
    if config.AUTH_ENABLED and request.url.path.startswith("/api/") and not request.url.path.startswith(_OPEN):
        uid = accounts.user_for_token(request.cookies.get(COOKIE))
        if uid is None:
            return JSONResponse({"detail": "Please sign in."}, status_code=401)
        ctx.current_user.set(uid)
    return await call_next(request)


class Credentials(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=200)


def _start_session(resp: Response, uid: int):
    resp.set_cookie(COOKIE, accounts.new_session(uid), max_age=config.SESSION_DAYS * 86400, httponly=True,
                    samesite="lax", secure=config.SECURE_COOKIES, path="/")


@app.post("/api/auth/signup")
def auth_signup(req: Credentials, response: Response):
    if not config.AUTH_ENABLED:
        raise HTTPException(404, "Accounts are switched off.")
    try:
        uid = accounts.signup(req.email, req.password)
    except accounts.AccountError as e:
        raise HTTPException(e.status, str(e))
    _start_session(response, uid)
    return accounts.summary(uid)


@app.post("/api/auth/login")
def auth_login(req: Credentials, response: Response):
    if not config.AUTH_ENABLED:
        raise HTTPException(404, "Accounts are switched off.")
    try:
        uid = accounts.login(req.email, req.password)
    except accounts.AccountError as e:
        raise HTTPException(e.status, str(e))
    _start_session(response, uid)
    return accounts.summary(uid)


@app.post("/api/auth/logout")
def auth_logout(request: Request, response: Response):
    accounts.end_session(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
def auth_me(request: Request):
    if not config.AUTH_ENABLED:
        return accounts.summary(None)
    uid = accounts.user_for_token(request.cookies.get(COOKIE))
    if uid is None:
        return JSONResponse({"auth": True, "signed_in": False, "detail": "Please sign in."}, status_code=401)
    return {**accounts.summary(uid), "signed_in": True}


def _need_clips(n: int):
    """402 when this month's clip allowance is used up (or too small for what was asked)."""
    left = accounts.remaining_clips(ctx.owner() if config.AUTH_ENABLED else None)
    if left is not None and left < max(1, n):
        raise HTTPException(402, "You have used all your clips for this month. Upgrade your plan to make more." if left == 0 else
                                 f"You only have {left} clip{'s' if left != 1 else ''} left this month. Select fewer or upgrade your plan.")


_ID_RE = re.compile(r"^[a-f0-9]{12}$")
_MOMENT_RE = re.compile(r"^m\d{1,3}$")


def _job_or_404(job_id: str) -> dict:
    if not _ID_RE.match(job_id):
        raise HTTPException(404, "Job not found")
    job = jobs.get(job_id)
    if job is None or (config.AUTH_ENABLED and job.get("owner") != ctx.owner()):
        raise HTTPException(404, "Job not found")
    return job


async def _save_video(job: dict, file: UploadFile):
    """Stream the upload to disk and check it is a real video. Raises HTTPException (job folder removed)."""
    ext = Path(file.filename or "").suffix.lower()
    dest = jobs.job_dir(job["id"]) / f"source{ext}"
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    try:
        with open(dest, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                written += len(chunk)
                if limit and written > limit:
                    raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB.")
                f.write(chunk)
        ffmpeg_utils.probe(dest)  # reject files that are not real, readable videos
    except HTTPException:
        raise
    except ffmpeg_utils.FFmpegError as e:
        raise HTTPException(400, f"That file could not be read as a video: {e}")


def _check_extension(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Use one of: "
                                 + ", ".join(sorted(config.ALLOWED_EXTENSIONS)))


@app.post("/api/jobs")
async def upload_video(file: UploadFile = File(...)):
    _check_extension(file)
    job = jobs.create(file.filename)
    try:
        await _save_video(job, file)
    except HTTPException:
        shutil.rmtree(jobs.job_dir(job["id"]), ignore_errors=True)
        raise
    limit = accounts.plan_for(ctx.owner() if config.AUTH_ENABLED else None)["minutes"]
    if limit:
        dur = ffmpeg_utils.probe(jobs.source_path(job["id"]))["duration"]
        if dur > limit * 60:
            shutil.rmtree(jobs.job_dir(job["id"]), ignore_errors=True)
            raise HTTPException(402, f"Your plan takes videos up to {limit} minutes. This one is {round(dur / 60)} minutes. Upgrade or upload a shorter video.")
    jobs.start_analysis(job["id"])
    return jobs.get(job["id"])


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _job_or_404(job_id)


@app.get("/api/jobs/{job_id}/highlights.json")
def get_highlights(job_id: str):
    """The picked moments as structured JSON (original-video timestamps). An empty `clips` list = nothing worthwhile."""
    job = _job_or_404(job_id)
    clips = []
    for m in job.get("moments") or []:
        ai = m.get("ai_review") or {}
        clips.append({
            "id": m["id"], "start": m["start"], "end": m["end"], "score": m["score"], "category": m.get("category", "other"),
            "title": ai.get("title") or (job.get("clips", {}).get(m["id"], {}) or {}).get("title") or "",
            "reason": ai.get("why") or "; ".join(m.get("reasons", [])[:3]),
            "editing": {"cuts": m.get("edits", []), "hook_text": ai.get("hook_text") or "", "vertical": True},
            "decision": ai.get("decision", "approve" if ai else "not reviewed"), "criteria": ai.get("criteria"),
            "events": m.get("events"), "story": m.get("story"),
            "reviewed_by_ai": bool(ai), "event": m.get("event")})
    info = job.get("info") or {}
    return {"source_id": job.get("filename") or job_id, "timeline_convention": "absolute_source_seconds",
            "analysis_status": "complete", "source_duration": info.get("duration"),
            "video": job.get("filename"), "clips": clips, "rejected_candidates": job.get("rejected_candidates") or [],
            "context_requests": [{"candidate_id": m["id"], "reason": (m.get("event") or {}).get("missing_context")}
                                 for m in job.get("moments") or [] if (m.get("event") or {}).get("needs_more_video")],
            "processing_warnings": [f"{m['id']}: {(m.get('event') or {}).get('missing_context')}" for m in job.get("moments") or []
                                    if (m.get("event") or {}).get("missing_context")],
            "ai_review": job.get("ai_review")}


@app.get("/api/jobs/{job_id}/transcript")
def get_transcript(job_id: str):
    _job_or_404(job_id)
    return jobs.get_transcript(job_id) or {"segments": []}


class ExportOptions(BaseModel):
    captions: bool = True
    vertical: bool = True
    style: str = "auto"      # "auto" or a preset from styles.py
    sfx: bool = True         # sound effects
    zoom: bool = True        # smart zoom punch-ins
    layout: str = "auto"     # auto | stack | fill | fit
    title: bool = True       # automatic on-screen hook title
    cleanup: bool = True     # audio cleanup + loudness normalisation
    match_colors: bool = True  # caption colours chosen from the picture


class ClipRequest(ExportOptions):
    moment_ids: List[str]


@app.post("/api/jobs/{job_id}/clips")
def generate_clips(job_id: str, req: ClipRequest):
    job = _job_or_404(job_id)
    if job["status"] != "ready":
        raise HTTPException(409, "The video is not analyzed yet.")
    valid = {m["id"] for m in job["moments"]}
    ids = [m for m in dict.fromkeys(req.moment_ids) if _MOMENT_RE.match(m) and m in valid]
    if not ids:
        raise HTTPException(400, "Select at least one valid moment.")
    if req.style != "auto" and req.style not in styles.PRESETS:
        raise HTTPException(400, "Unknown style.")
    if req.layout not in layout.LAYOUTS:
        raise HTTPException(400, "Unknown layout.")
    _need_clips(len(ids))
    jobs.start_export(job_id, ids, req.model_dump(exclude={"moment_ids"}))
    return jobs.get(job_id)


# ------------------------------------------------------------------ batches
class BatchRequest(ExportOptions):
    top_n: int = Field(15, ge=1, le=30)       # how many clips to make in total
    per_video: int = Field(12, ge=1, le=20)     # at most this many from one video


def _batch_or_404(batch_id: str) -> dict:
    v = batch.view(batch_id) if _ID_RE.match(batch_id) else None
    if v is not None and config.AUTH_ENABLED and (batch.get(batch_id) or {}).get("owner") != ctx.owner():
        v = None
    if v is None:
        raise HTTPException(404, "Batch not found")
    return v


@app.get("/api/batches/{batch_id}")
def get_batch(batch_id: str):
    return _batch_or_404(batch_id)


_JOB_ID = re.compile(r"^[0-9a-f]{8,32}$")


@app.post("/api/batches/{batch_id}/clips/{job_id}/{moment_id}/delete")
def delete_batch_clip(batch_id: str, job_id: str, moment_id: str):
    _batch_or_404(batch_id)
    if not _JOB_ID.match(job_id) or not re.match(r"^m\d{1,4}$", moment_id):
        raise HTTPException(404, "Clip not found")
    try:
        batch.delete_clip(batch_id, job_id, moment_id)
    except batch.BatchError as e:
        raise HTTPException(409, str(e))
    return batch.view(batch_id)


@app.get("/api/batches/{batch_id}/download.zip")
def download_batch(batch_id: str):
    _batch_or_404(batch_id)
    try:
        path = batch.build_zip(batch_id)
    except batch.BatchError as e:
        raise HTTPException(404, str(e))
    return FileResponse(path, media_type="application/zip", filename=f"viralclip_batch_{batch_id}.zip",
                        background=BackgroundTask(lambda: path.unlink(missing_ok=True)))


# ------------------------------------------------------------------ publish kit (hooks, titles, SEO text)
class KitRequest(BaseModel):
    game: str = Field("", max_length=80)
    summary: str = Field("", max_length=2500)
    type: str = Field("", max_length=40)
    audience: str = Field("", max_length=160)
    streamer: str = Field("", max_length=80)


@app.post("/api/publish-kit")
def publish_kit(req: KitRequest):
    try:
        return publish.generate(req.game, req.summary, req.type, req.audience, req.streamer)
    except ValueError as e:
        raise HTTPException(400, str(e))


class KitFindRequest(BaseModel):
    job_id: str = Field(..., max_length=64)
    moment_id: str = Field("", max_length=32)


@app.post("/api/publish-kit/find")
def publish_kit_find(req: KitFindRequest):
    """Read what is said in a clip (or in the best moments of the whole video) and describe what happens."""
    job = _job_or_404(req.job_id)
    moments = job.get("moments") or []
    if req.moment_id:
        moments = [m for m in moments if m["id"] == req.moment_id]
    else:
        moments = sorted(moments, key=lambda m: -m.get("score", 0))[:6]
    if not moments:
        raise HTTPException(404, "No moments found for this video yet.")
    frames = []
    src = jobs.source_path(req.job_id)
    if src and os.path.exists(src):                       # the picture: two frames from each chosen moment, up to eight
        from . import vision
        for m in moments[:4]:
            frames += vision.grab_frames(src, m["start"], m["end"], 2)
    try:
        return publish.describe(jobs.get_transcript(req.job_id), [(m["start"], m["end"]) for m in moments], job.get("filename", ""), frames)
    except ValueError as e:
        raise HTTPException(400, str(e))


# ------------------------------------------------------------------ learning from real results
class Metrics(BaseModel):
    views: Optional[float] = Field(None, ge=0)
    stayed: Optional[float] = Field(None, ge=0, le=100)      # "stayed to watch" %
    apv: Optional[float] = Field(None, ge=0, le=300)         # average percentage viewed %
    engaged: Optional[float] = Field(None, ge=0)


@app.get("/api/performance")
def get_performance():
    return performance.overview()


@app.post("/api/performance/import")
async def import_performance(file: UploadFile = File(...)):
    raw = await file.read(5 * 1024 * 1024)
    try:
        result = performance.import_csv(raw.decode("utf-8-sig", errors="replace"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {**result, "insights": performance.learn(apply=True)}


@app.post("/api/performance/learn")
def run_learning():
    return performance.learn(apply=True)


@app.post("/api/performance/reset")
def reset_learning():
    performance.reset_learning()
    return performance.overview()


@app.post("/api/performance/{clip_id}")
def set_performance(clip_id: str, m: Metrics):
    try:
        performance.set_metrics(clip_id.upper(), **m.model_dump())
    except KeyError:
        raise HTTPException(404, "Unknown clip id")
    return performance.learn(apply=True)


# ------------------------------------------------------------------ paste a link (YouTube / Twitch)
class LinkRequest(BatchRequest):
    url: str = Field(..., min_length=4, max_length=400)
    confirm_rights: bool = False           # the page asks: "I have the right to clip this"
    sensitivity: str = Field("medium", pattern="^(low|medium|high)$")
    pre_roll: int = Field(25, ge=5, le=40)
    post_roll: int = Field(8, ge=2, le=15)
    cooldown: int = Field(45, ge=10, le=300)
    max_clips_per_hour: int = Field(12, ge=1, le=30)
    audio_shift_ms: int = Field(375, ge=-2000, le=2000)   # + = sound later, - = sound earlier (set by hand)
    quality: str = Field("best", pattern="^(best|1080|720|480)$")   # the highest video height to take
    auto_edit: bool = False                # edit every new live clip straight away (Gaming look, auto settings)


_LIVE_ID = re.compile(r"^[0-9a-f]{10}$")
_QUALITY_HEIGHT = {"best": None, "1080": 1080, "720": 720, "480": 480}


@app.post("/api/links")
def paste_link(req: LinkRequest):
    if not req.confirm_rights:
        raise HTTPException(400, "Please confirm you have the right to clip this content first.")
    if req.style != "auto" and req.style not in styles.PRESETS:
        raise HTTPException(400, "Unknown style.")
    try:
        parsed = links.parse_url(req.url)
        if parsed["kind"] == "clip":
            raise links.LinkError("Twitch clip links are not supported yet. Paste the stream or video link.")
        info = links.inspect(parsed["url"], max_height=_QUALITY_HEIGHT[req.quality])
    except links.LinkError as e:
        raise HTTPException(400, str(e))
    options = req.model_dump(exclude={"url", "confirm_rights", "sensitivity", "pre_roll", "post_roll", "cooldown", "max_clips_per_hour", "quality", "auto_edit"})
    options["max_height"] = _QUALITY_HEIGHT[req.quality]
    plan = accounts.plan_for(ctx.owner() if config.AUTH_ENABLED else None)
    if info["is_live"] and not plan["live"]:
        raise HTTPException(402, "Live stream clipping is on the Creator and Pro plans.")
    if not info["is_live"]:
        _need_clips(1)
        left = accounts.remaining_clips(ctx.owner() if config.AUTH_ENABLED else None)
        options["top_n"] = min(options.get("top_n", 15), plan["clips_per_video"] * 10, *([left] if left is not None else []))
        options["per_video"] = min(options.get("per_video", 12), plan["clips_per_video"])
    if info["is_live"]:
        try:
            m = live.start(parsed["url"], {**options, "sensitivity": req.sensitivity, "pre_roll": req.pre_roll,
                                           "post_roll": req.post_roll, "cooldown": req.cooldown,
                                           "max_clips_per_hour": req.max_clips_per_hour, "auto_edit": req.auto_edit},
                           stream_url=info["stream_urls"], headers=info["headers"], title=info["title"],
                           audio_track=info.get("audio_track"), video_id=info.get("id"))
        except live.LiveError as e:
            raise HTTPException(409, str(e))
        return {"kind": "live", "monitor": m.view()}
    return {"kind": "video", "batch": fetch.start_import(parsed["url"], info, options)}


@app.get("/api/live")
def list_live():
    return live.all_views()


@app.get("/api/live/{mid}")
def get_live(mid: str):
    m = live.get(mid) if _LIVE_ID.match(mid) else None
    if m is None:
        raise HTTPException(404, "Monitor not found")
    return m.view()


@app.post("/api/live/{mid}/clip-now")
def live_clip_now(mid: str):
    m = live.get(mid) if _LIVE_ID.match(mid) else None
    if m is None:
        raise HTTPException(404, "Monitor not found")
    m.clip_now()
    return {"ok": True, "note": "Cutting the last 30 seconds"}


_CID = re.compile(r"^c\d{1,6}$")


def _live_or_404(mid: str):
    m = live.get(mid) if _LIVE_ID.match(mid) else None
    if m is None:
        raise HTTPException(404, "Monitor not found")
    return m


@app.get("/api/live/{mid}/clips/{cid}/raw.mp4")
def live_raw_clip(mid: str, cid: str, download: bool = False):
    m = _live_or_404(mid)
    if not _CID.match(cid):
        raise HTTPException(404, "Clip not found")
    try:
        path = m.raw_file(cid)
    except live.LiveError as e:
        raise HTTPException(404, str(e))
    return FileResponse(path, media_type="video/mp4", filename=f"{cid}_raw.mp4" if download else None)


@app.get("/api/live/{mid}/download.zip")
def live_download_all(mid: str):
    """Every finished (edited) clip of this watch, in one zip."""
    import zipfile
    import tempfile
    m = _live_or_404(mid)
    files = []
    for c in list(m.clips):
        if c.get("status") == "done" and c.get("job_id"):
            j = jobs.get(c["job_id"]) or {}
            names = [((j.get("clips") or {}).get("m1") or {}).get("file"), "clip_m1.mp4", "m1.mp4"]
            f = next((p for p in (jobs.job_dir(c["job_id"]) / "clips" / n for n in names if n) if p.is_file()), None)
            if f is not None:
                files.append((c, f))
    if not files:
        raise HTTPException(409, "No edited clips yet.")
    tmp = Path(tempfile.mkstemp(suffix=".zip")[1])
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:       # video is already compressed
        for c, f in files:
            name = re.sub(r"[^A-Za-z0-9 _.-]", "", c.get("title") or c["id"]).strip() or c["id"]
            z.write(f, f"{c['id']} - {name}.mp4")
    return FileResponse(tmp, media_type="application/zip", filename=f"viralclip_live_{mid}.zip",
                        background=BackgroundTask(tmp.unlink, missing_ok=True))


class EditChoice(BaseModel):
    """What to apply when you press "Send to edit": whatever the controls say at that moment."""
    style: str | None = None
    layout: str | None = None
    font: str | None = None
    intro: str | None = None      # opening effect of the Gaming look (styles.INTROS)
    anim: str | None = None       # caption animation of the Gaming look (styles.ANIMS)
    cam: str | None = None        # "auto" or the corner the streamer cam sits in
    out_width: int | None = Field(None)                  # 1080, 1440 or 2160 (4K) wide; None = the default (1440)
    caption_delay: float | None = Field(None, ge=-0.5, le=1.5)   # seconds captions are pushed later (negative = earlier)


@app.post("/api/live/{mid}/clips/{cid}/edit")
def live_send_to_edit(mid: str, cid: str, req: EditChoice | None = None):
    m = _live_or_404(mid)
    if not _CID.match(cid):
        raise HTTPException(404, "Clip not found")
    ov = {}
    if req and req.style:
        if req.style != "auto" and req.style not in styles.PRESETS:
            raise HTTPException(400, "Unknown style.")
        ov["style"] = req.style
    if req and req.out_width:
        if req.out_width not in (1080, 1440, 2160):
            raise HTTPException(400, "Output width must be 1080, 1440 or 2160.")
        ov["out_width"] = req.out_width
    if req and req.caption_delay is not None:
        ov["caption_delay"] = req.caption_delay
    if req and req.cam:
        if req.cam != "auto" and req.cam not in layout.CORNERS:
            raise HTTPException(400, "Unknown cam position.")
        ov["cam"] = req.cam
    if req and req.font:
        if req.font not in styles.FONTS:
            raise HTTPException(400, "Unknown font.")
        ov["font"] = req.font
    if req and req.intro:
        if req.intro not in styles.INTROS:
            raise HTTPException(400, "Unknown opening effect.")
        ov["intro"] = req.intro
    if req and req.anim:
        if req.anim not in styles.ANIMS:
            raise HTTPException(400, "Unknown caption animation.")
        ov["anim"] = req.anim
    if req and req.layout:
        if req.layout not in layout.LAYOUTS:
            raise HTTPException(400, "Unknown layout.")
        ov["layout"] = req.layout
    try:
        m.send_to_edit(cid, ov)
    except live.LiveError as e:
        raise HTTPException(409, str(e))
    return m.view()


@app.post("/api/live/{mid}/clips/{cid}/delete")
def live_delete_clip(mid: str, cid: str):
    m = _live_or_404(mid)
    if not _CID.match(cid):
        raise HTTPException(404, "Clip not found")
    try:
        m.delete_clip(cid)
    except live.LiveError as e:
        raise HTTPException(409, str(e))
    return m.view()


@app.post("/api/live/{mid}/remove")
def live_remove(mid: str):
    _live_or_404(mid)
    try:
        live.remove(mid)
    except live.LiveError as e:
        raise HTTPException(409, str(e))
    return {"ok": True}


@app.post("/api/live/{mid}/stop")
def live_stop(mid: str):
    m = live.get(mid) if _LIVE_ID.match(mid) else None
    if m is None:
        raise HTTPException(404, "Monitor not found")
    m.stop()
    return m.view()


@app.get("/api/health")
def get_health():
    return health.run_checks()


@app.get("/api/styles")
def list_styles():
    return [{"id": k, "label": v["label"]} for k, v in styles.PRESETS.items()]


@app.get("/api/jobs/{job_id}/source")
def get_source(job_id: str):
    _job_or_404(job_id)
    path = jobs.source_path(job_id)
    if not path:
        raise HTTPException(404, "Source video missing")
    return FileResponse(path)  # supports Range requests, so the browser can seek


@app.api_route("/api/jobs/{job_id}/clips/{moment_id}.mp4", methods=["GET", "HEAD"])
def get_clip(job_id: str, moment_id: str, download: bool = False):
    job = _job_or_404(job_id)
    clip = job["clips"].get(moment_id) if _MOMENT_RE.match(moment_id) else None
    if not clip or clip.get("status") != "done":
        raise HTTPException(404, "Clip not ready")
    path = jobs.job_dir(job_id) / "clips" / clip["file"]
    if not path.is_file():
        raise HTTPException(404, "The clip file is missing on the server. Make the clip again.")
    name = f"viralclip_{moment_id}.mp4" if download else None
    return FileResponse(path, media_type="video/mp4", filename=name)


# ------------------------------------------------------------------ editing a finished clip
class EditRequest(BaseModel):
    edit: dict = Field(default_factory=dict)
    draft: bool = False          # True = render a small preview only (the real clip is not touched)


def _clip_or_404(job_id: str, moment_id: str):
    job = _job_or_404(job_id)
    clip = job["clips"].get(moment_id) if _MOMENT_RE.match(moment_id) else None
    if not clip or clip.get("status") != "done":
        raise HTTPException(404, "Clip not ready")
    m = next((x for x in job["moments"] if x["id"] == moment_id), None)
    if m is None:
        raise HTTPException(404, "Clip not found")
    return job, clip, m


@app.get("/api/editor/options")
def editor_options():
    return {"looks": [{"id": k, "label": v["label"], "dot": v["dot"]} for k, v in editor.LOOKS.items()],
            "fonts": [{"id": k, "label": v["label"]} for k, v in styles.FONTS.items()],
            "anims": [{"id": k, "label": k} for k in editor.ANIM_CHOICES],
            "intros": [{"id": k, "label": v} for k, v in styles.INTROS.items()],
            "styles": [{"id": k, "label": v["label"]} for k, v in styles.PRESETS.items()],
            "sfx": [{"id": k, "label": sfx.LABELS[k]} for k in sfx.KINDS],
            "fx": [{"id": k, "label": v} for k, v in editor.FX_KINDS.items()],
            "frames": [{"id": k, "label": v} for k, v in editor.FRAME_STYLES.items()],
            "layouts": list(layout.LAYOUTS), "cams": ["auto", *layout.CORNERS]}


@app.get("/api/sfx/{kind}.wav")
def sfx_preview(kind: str):
    if kind not in sfx.KINDS:
        raise HTTPException(404, "Unknown sound")
    return FileResponse(sfx.sound_path(kind), media_type="audio/wav")


@app.get("/api/jobs/{job_id}/clips/{moment_id}/editor")
def clip_editor(job_id: str, moment_id: str, trim_start: float = 0.0, trim_end: float = 0.0):
    """Everything the editor window needs: the spoken words of this clip, what was already chosen, the length limits."""
    job, clip, m = _clip_or_404(job_id, moment_id)
    edit = clip.get("edit") or {}
    dur = (job.get("info") or {}).get("duration") or m["end"]
    probe = editor.normalize({"trim": {"start": trim_start, "end": trim_end}})["trim"]
    start, end = editor.window({"trim": probe}, m["start"], m["end"], dur)
    words = captions.words_for_clip(jobs.get_transcript(job_id) or {"segments": []}, start, end)
    return {"job_id": job_id, "moment_id": moment_id, "words": [{"word": w["word"], "start": round(w["start"], 2), "end": round(w["end"], 2)} for w in words],
            "edit": edit, "hook": (edit.get("hook") or {}).get("text") or clip.get("hook") or "",
            "title": clip.get("title"), "style": clip.get("style"), "layout": clip.get("layout"),
            "window": [start, end], "original": [m["start"], m["end"]], "source_duration": dur,
            "url": f"/api/jobs/{job_id}/clips/{moment_id}.mp4?v={clip.get('version')}",
            "editing": bool(clip.get("editing")), "edit_error": clip.get("edit_error"), "draft": clip.get("draft"),
            "defaults": _caption_defaults(clip.get("style"))}


def _caption_defaults(style_id):
    """Where captions and the hook sit when nothing was dragged (centre of the box, as fractions of the frame)."""
    st = styles.get(style_id if style_id in styles.PRESETS else styles.DEFAULT)
    cap_y = st["pos_y"] if st.get("pos_y") is not None else round(1 - st["margin"] - st["size"], 3)
    return {"cap": {"x": 0.5, "y": cap_y}, "hook": {"x": 0.5, "y": 0.06}}


@app.post("/api/jobs/{job_id}/clips/{moment_id}/edit")
def edit_clip(job_id: str, moment_id: str, req: EditRequest):
    job, clip, _m = _clip_or_404(job_id, moment_id)
    if clip.get("editing") and not req.draft:
        raise HTTPException(409, "This clip is already being edited. Wait until it finishes.")
    edit = editor.normalize(req.edit)
    jobs.start_edit(job_id, moment_id, edit, draft=req.draft)
    return {"ok": True, "draft": req.draft}


@app.post("/api/jobs/{job_id}/clips/{moment_id}/retranscribe")
def clip_retranscribe(job_id: str, moment_id: str, trim_start: float = 0.0, trim_end: float = 0.0):
    """Listen to this clip's audio again with the most forgiving settings (for captions that went missing)."""
    _job, _clip, _m = _clip_or_404(job_id, moment_id)
    trim = editor.normalize({"trim": {"start": trim_start, "end": trim_end}})["trim"]
    try:
        jobs.retranscribe_clip(job_id, moment_id, trim)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Could not listen again: {e}")
    job = jobs.get(job_id)
    start, end = editor.window({"trim": trim}, _m["start"], _m["end"], (job.get("info") or {}).get("duration"))
    words = captions.words_for_clip(jobs.get_transcript(job_id) or {"segments": []}, start, end)
    return {"words": [{"word": w["word"], "start": round(w["start"], 2), "end": round(w["end"], 2)} for w in words]}


@app.post("/api/jobs/{job_id}/clips/{moment_id}/preset-previews")
def preset_previews(job_id: str, moment_id: str, refresh: bool = False, hook: str = ""):
    """A real still picture of this clip in every style preset (they appear one by one)."""
    _clip_or_404(job_id, moment_id)
    h = editor.normalize({"hook": {"text": hook}}).get("hook") if hook else None
    return jobs.start_presets(job_id, moment_id, hook=h, refresh=refresh)


@app.get("/api/jobs/{job_id}/clips/{moment_id}/preset-previews")
def preset_previews_status(job_id: str, moment_id: str):
    _job, clip, _m = _clip_or_404(job_id, moment_id)
    return clip.get("presets") or {"status": "none", "items": {}}


@app.get("/api/jobs/{job_id}/clips/{moment_id}/preset/{name}.jpg")
def preset_image(job_id: str, moment_id: str, name: str):
    _job, clip, _m = _clip_or_404(job_id, moment_id)
    f = ((clip.get("presets") or {}).get("items") or {}).get(name) if name in styles.PRESETS else None
    path = jobs.job_dir(job_id) / "clips" / f if f else None
    if not path or not path.is_file():
        raise HTTPException(404, "No preview")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/jobs/{job_id}/clips/{moment_id}/editor/status")
def clip_editor_status(job_id: str, moment_id: str):
    _job, clip, _m = _clip_or_404(job_id, moment_id)
    return {"editing": bool(clip.get("editing")), "edit_error": clip.get("edit_error"), "draft": clip.get("draft"),
            "version": clip.get("version"), "url": f"/api/jobs/{job_id}/clips/{moment_id}.mp4?v={clip.get('version')}",
            "hook": clip.get("hook"), "edit": clip.get("edit")}


@app.get("/api/jobs/{job_id}/clips/{moment_id}/draft.mp4")
def clip_draft(job_id: str, moment_id: str, v: int = 0):
    _job, clip, _m = _clip_or_404(job_id, moment_id)
    d = clip.get("draft") or {}
    if d.get("status") != "done" or not d.get("file"):
        raise HTTPException(404, "No preview yet")
    return FileResponse(jobs.job_dir(job_id) / "clips" / d["file"], media_type="video/mp4",
                        headers={"Cache-Control": "no-store"})


app.mount("/", StaticFiles(directory=config.STATIC_DIR, html=True), name="static")
