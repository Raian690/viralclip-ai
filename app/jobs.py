"""Job storage + background workers.

Each upload becomes a "job" with its own folder:
  data/jobs/<id>/source.<ext>   the uploaded video
  data/jobs/<id>/job.json       status, moments, clip results (what the web page reads)
  data/jobs/<id>/transcript.json
  data/jobs/<id>/clips/*.mp4    exported clips
"""
import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import accounts, analyze, captions, clipper, config, ctx, editor, performance, social

_lock = threading.RLock()
_executor = ThreadPoolExecutor(max_workers=max(1, config.WORKERS))


def job_dir(job_id):
    return config.JOBS_DIR / job_id


def _json_path(job_id):
    return job_dir(job_id) / "job.json"


def create(filename: str, owner=None) -> dict:
    job_id = uuid.uuid4().hex[:12]
    (job_dir(job_id) / "clips").mkdir(parents=True)
    job = {"id": job_id, "owner": owner if owner is not None else ctx.owner(), "filename": filename, "status": "uploading", "progress": 0,
           "message": "Uploading", "error": None, "info": None, "moments": [],
           "transcript_source": None, "warning": None, "clips": {}, "created": time.time()}
    _write(job)
    return job


def _write(job):
    with _lock:
        tmp = _json_path(job["id"]).with_suffix(".tmp")
        tmp.write_text(json.dumps(job, indent=2), encoding="utf-8")
        tmp.replace(_json_path(job["id"]))


def get(job_id):
    try:
        with _lock:
            return json.loads(_json_path(job_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def update(job_id, **fields):
    with _lock:
        job = get(job_id)
        if job is None:          # the job was deleted while a worker was still running
            return None
        job.update(fields)
        _write(job)
        return job


def update_clip(job_id, moment_id, **fields):
    with _lock:
        job = get(job_id)
        if job is None:
            return
        job["clips"].setdefault(moment_id, {}).update(fields)
        _write(job)


def source_path(job_id):
    return next(job_dir(job_id).glob("source.*"), None)


def get_transcript(job_id):
    p = job_dir(job_id) / "transcript.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ------------------------------------------------------------------ analysis
def start_analysis(job_id):
    update(job_id, status="analyzing", progress=1, message="Starting")
    _executor.submit(_analysis_worker, job_id)


def _analysis_worker(job_id):
    try:
        def progress(pct, msg):
            update(job_id, progress=pct, message=msg)

        result = analyze.analyze_video(source_path(job_id), job_dir(job_id), progress)
        (job_dir(job_id) / "transcript.json").write_text(
            json.dumps(result["transcript"]), encoding="utf-8")
        update(job_id, status="ready", progress=100, message="Analysis complete",
               info=result["info"], moments=result["moments"],
               ai_review=result.get("ai_review"), rejected_candidates=result.get("rejected_candidates", []),
               transcript_source=result["transcript"]["source"],
               warning=result["transcript"]["warning"])
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        update(job_id, status="error", error=str(e)[:800], message="Analysis failed")


# -------------------------------------------------------------------- export
def start_export(job_id, moment_ids, opts: dict):
    for mid in moment_ids:
        update_clip(job_id, mid, status="queued", file=None, error=None,
                    captions_applied=False, note=None, checks=None, opts=dict(opts), editing=False, edit_error=None)
    _executor.submit(_export_worker, job_id, list(moment_ids), dict(opts))


def plan_limits(job):
    return accounts.plan_for((job or {}).get("owner"))


def _width(opts_width, plan):
    return min(opts_width or config.OUTPUT_WIDTH, plan["max_width"])


def _export_worker(job_id, moment_ids, opts):
    job = get(job_id)
    plan = plan_limits(job)
    transcript = get_transcript(job_id) or {"segments": []}
    moments = {m["id"]: m for m in job["moments"]}
    for mid in moment_ids:
        m = moments[mid]
        try:
            update_clip(job_id, mid, status="rendering")
            out = job_dir(job_id) / "clips" / f"clip_{mid}.mp4"
            res = clipper.export_clip(
                source_path(job_id), job["info"], transcript, m["start"], m["end"], out,
                add_captions=opts["captions"], vertical=opts["vertical"], style=opts["style"],
                sfx_on=opts["sfx"], zoom_on=opts["zoom"], breakdown=m.get("breakdown"),
                layout_mode=opts["layout"], title="auto" if opts["title"] else "",
                cleanup=opts["cleanup"], rank=m.get("rank", 1),
                match_colors=opts.get("match_colors", True), ai=m.get("ai_review"), font=opts.get("font"), cam=opts.get("cam"), caption_delay=opts.get("caption_delay"), out_width=_width(opts.get("out_width"), plan), anim=opts.get("anim"), intro_fx=opts.get("intro"), watermark=plan["watermark"])
            checks = social.check(out) if opts["vertical"] else None
            res["source"] = job["filename"]
            accounts.add_clips(job.get("owner"), 1)
            clip_id = performance.record(job_id, m, res, opts)     # remembered so real results can be matched later
            update_clip(job_id, mid, status="done", file=out.name, version=int(time.time()),
                        vertical=opts["vertical"], checks=checks, clip_id=clip_id, **res)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            update_clip(job_id, mid, status="error", error=str(e)[:600])


# ---------------------------------------------------------------- editing one finished clip
BASE_OPTS = {"captions": True, "vertical": True, "style": "auto", "sfx": True, "zoom": True, "layout": "auto",
             "title": True, "cleanup": True, "match_colors": True}
DRAFT_WIDTH = 540


def start_edit(job_id, moment_id, edit: dict, draft: bool = False):
    """Re-render a finished clip with the editor's choices. `draft` = a small fast preview that changes nothing else."""
    if draft:
        update_clip(job_id, moment_id, draft={"status": "rendering", "error": None})
    else:
        update_clip(job_id, moment_id, editing=True, edit_error=None, edit=edit)      # the editor always sends everything it wants
    _executor.submit(_edit_worker, job_id, moment_id, dict(edit), bool(draft))


def _edit_worker(job_id, mid, edit, draft):
    try:
        job = get(job_id)
        clip = job["clips"][mid]
        m = next(x for x in job["moments"] if x["id"] == mid)
        edit = edit if draft else (clip.get("edit") or edit)
        plan = plan_limits(job)
        opts = {**BASE_OPTS, **(clip.get("opts") or {})}
        for k in ("layout", "cam", "zoom", "sfx", "cleanup", "font", "anim", "intro", "style"):
            if k in edit:
                opts[k] = edit[k]
        if draft:
            opts.update(sfx=False, zoom=False, cleanup=False, out_width=DRAFT_WIDTH)
        start, end = editor.window(edit, m["start"], m["end"], (job.get("info") or {}).get("duration"))
        stamp = int(time.time() * 1000)
        out = job_dir(job_id) / "clips" / (f"draft_{mid}_{stamp}.mp4" if draft else f"clip_{mid}_{stamp}.mp4")
        res = clipper.export_clip(
            source_path(job_id), job["info"], get_transcript(job_id) or {"segments": []}, start, end, out,
            add_captions=opts["captions"], vertical=opts["vertical"], style=opts["style"],
            sfx_on=opts["sfx"], zoom_on=opts["zoom"], breakdown=m.get("breakdown"), layout_mode=opts["layout"],
            title="auto" if opts["title"] else "", cleanup=opts["cleanup"], rank=m.get("rank", 1),
            match_colors=opts.get("match_colors", True), ai=m.get("ai_review"), font=opts.get("font"), cam=opts.get("cam"),
            caption_delay=opts.get("caption_delay", clip.get("caption_delay")), out_width=_width(opts.get("out_width"), plan),
            anim=opts.get("anim"), intro_fx=opts.get("intro"), edit=edit, draft=draft, watermark=plan["watermark"])
        if draft:
            prev = (clip.get("draft") or {}).get("file")
            update_clip(job_id, mid, draft={"status": "done", "file": out.name, "version": stamp, "error": None})
            if prev and prev != out.name:
                try:
                    (job_dir(job_id) / "clips" / prev).unlink(missing_ok=True)
                except OSError:
                    pass
            return
        final = out                       # every edit gets its own file name: Windows cannot overwrite a file that is playing
        old = clip.get("file")
        checks = social.check(final) if opts["vertical"] else None
        res.pop("title", None)         # keep the title / description the clip already has
        res.pop("description", None)
        res.pop("hashtags", None)
        res.pop("file", None)
        update_clip(job_id, mid, status="done", file=final.name, version=int(time.time()), checks=checks, editing=False,
                    edit_error=None, window=[start, end], **res)
        if old and old != final.name:                         # tidy up the previous version when nothing holds it open
            for ext in ("", ".ass"):
                try:
                    (job_dir(job_id) / "clips" / old).with_suffix(ext or ".mp4").unlink(missing_ok=True)
                except OSError:
                    pass
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if draft:
            update_clip(job_id, mid, draft={"status": "error", "error": f"{type(e).__name__}: {e}"[:300]})
        else:
            update_clip(job_id, mid, editing=False, edit_error=f"{type(e).__name__}: {e}"[:400])     # the old clip stays as it was


def start_presets(job_id, mid, hook=None, refresh=False):
    """Render one still picture of this clip in every style preset (one after another, so they appear as they finish)."""
    clip = (get(job_id) or {}).get("clips", {}).get(mid) or {}
    cur = clip.get("presets") or {}
    if cur.get("status") == "rendering" or (cur.get("status") == "done" and not refresh):
        return cur
    update_clip(job_id, mid, presets={"status": "rendering", "items": {}, "stamp": int(time.time() * 1000)})
    _executor.submit(_presets_worker, job_id, mid, hook)
    return get(job_id)["clips"][mid]["presets"]


def _presets_worker(job_id, mid, hook):
    import subprocess
    from . import styles
    items, stamp = {}, int(time.time() * 1000)
    try:
        job = get(job_id)
        clip = job["clips"][mid]
        m = next(x for x in job["moments"] if x["id"] == mid)
        opts = {**BASE_OPTS, **(clip.get("opts") or {})}
        tr = get_transcript(job_id) or {"segments": []}
        start, end = m["start"], m["end"]
        words = captions.words_for_clip(tr, start, end)
        t = (words[len(words) // 3]["start"] + 0.5) if words else (end - start) / 2
        s0 = max(start, start + t - 0.9)
        e0 = min(end, s0 + 2.0)
        s0 = max(start, e0 - 2.0)
        cdir = job_dir(job_id) / "clips"
        for name in styles.names():
            out = cdir / f"pv_{mid}_{name}_{stamp}.mp4"
            jpg = out.with_suffix(".jpg")
            try:
                clipper.export_clip(source_path(job_id), job["info"], tr, s0, e0, out, add_captions=True, vertical=True, style=name,
                                    sfx_on=False, zoom_on=False, breakdown=m.get("breakdown"), layout_mode=opts.get("layout", "auto"),
                                    title="auto" if opts.get("title", True) else "", cleanup=False, rank=m.get("rank", 1), match_colors=False,
                                    ai=m.get("ai_review"), font=None, cam=opts.get("cam"), caption_delay=clip.get("caption_delay"),
                                    out_width=360, anim=None, intro_fx="none", edit={"hook": hook} if hook else {}, draft=True)
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.95", "-i", str(out), "-frames:v", "1", "-q:v", "4", str(jpg)],
                               check=True, capture_output=True, timeout=60)
                items[name] = jpg.name
            except Exception:  # noqa: BLE001      one style failing must not stop the others
                traceback.print_exc()
            finally:
                out.unlink(missing_ok=True)
                out.with_suffix(".ass").unlink(missing_ok=True)
            update_clip(job_id, mid, presets={"status": "rendering", "items": dict(items), "stamp": stamp})
        update_clip(job_id, mid, presets={"status": "done", "items": dict(items), "stamp": stamp})
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        update_clip(job_id, mid, presets={"status": "error", "items": dict(items), "stamp": stamp, "error": str(e)[:200]})


def retranscribe_clip(job_id, mid, trim=None):
    """Listen again to one clip's audio without the voice filter; the new words replace the old ones for that stretch."""
    import subprocess
    from . import transcribe
    job = get(job_id)
    m = next(x for x in job["moments"] if x["id"] == mid)
    start, end = editor.window({"trim": trim or {}}, m["start"], m["end"], (job.get("info") or {}).get("duration"))
    wav = job_dir(job_id) / f"relisten_{mid}.wav"
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(end - start), "-i", str(source_path(job_id)),
                        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True, capture_output=True, timeout=300)
        segs = transcribe._whisper_slice(wav, 0.0, end - start)
    finally:
        wav.unlink(missing_ok=True)
    segs = [{**sg, "start": sg["start"] + start, "end": sg["end"] + start,
             "words": [{**w, "start": w["start"] + start, "end": w["end"] + start} for w in sg.get("words", [])]}
            for sg in segs if sg["text"] and sg.get("no_speech", 0) < 0.95]
    segs = transcribe.remove_loops(segs)
    if not segs:
        return []
    tr = get_transcript(job_id) or {"segments": [], "source": "relisten", "warning": None}
    keep = [sg for sg in tr.get("segments", []) if sg["end"] <= start or sg["start"] >= end]
    tr["segments"] = sorted(keep + segs, key=lambda x: x["start"])
    (job_dir(job_id) / "transcript.json").write_text(json.dumps(tr), encoding="utf-8")
    return [w for sg in segs for w in sg.get("words", [])]


def recover():
    """Run once at server start: anything that was running when the server stopped can never finish."""
    for path in config.JOBS_DIR.glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        changed = False
        if job.get("status") in ("uploading", "analyzing"):
            job.update(status="error", error="The server restarted while this video was processing. Upload it again.")
            changed = True
        for clip in job.get("clips", {}).values():
            if clip.get("editing") or (clip.get("draft") or {}).get("status") == "rendering":
                clip.update(editing=False, draft=None, edit_error="The server restarted while this edit was rendering.")
                changed = True
            if clip.get("status") in ("queued", "rendering"):
                clip.update(status="error", error="The server restarted while this clip was rendering.")
                changed = True
        if changed:
            _write(job)
