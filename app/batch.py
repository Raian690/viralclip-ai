"""Batch processing: many videos at once -> one ranked list of the best clips -> one zip.

A batch is a thin layer on top of the normal jobs (one job per video), so the single-video feature
is untouched. Flow:
  1. create()        make the batch + remember the edit options
  2. add_video()     (up to 10) each upload becomes a job and starts analysing straight away
  3. seal()          "that was the last video" -> a coordinator thread takes over:
       wait for all analyses  ->  rank every moment of every video together  ->  pick the best
       (best N overall, at most K per video)  ->  render them  ->  done
  4. view()          live progress for the page
  5. build_zip()     all finished clips + clips.csv

Safety: every batch has its own folder and its own coordinator thread; the real work runs in the shared
worker pool in jobs.py (VIRALCLIP_WORKERS at a time), so ten videos queue instead of fighting for the CPU.
One broken video never stops the others.
"""
import csv
import json
import re
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path

from . import config, ctx, jobs

_lock = threading.RLock()
_running = set()      # batch ids that have a coordinator thread right now

EXPORT_DEFAULTS = {"captions": True, "vertical": True, "style": "auto", "sfx": True, "zoom": True,
                   "layout": "auto", "title": True, "cleanup": True, "match_colors": True}
DONE_STATES = ("done", "error", "deleted")


class BatchError(Exception):
    """Message is safe to show to the user."""


def batch_dir(batch_id):
    return config.BATCHES_DIR / batch_id


def _path(batch_id):
    return batch_dir(batch_id) / "batch.json"


def _write(b):
    with _lock:
        tmp = _path(b["id"]).with_suffix(".tmp")
        tmp.write_text(json.dumps(b, indent=2), encoding="utf-8")
        tmp.replace(_path(b["id"]))


def get(batch_id):
    try:
        with _lock:
            return json.loads(_path(batch_id).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def _update(batch_id, **fields):
    with _lock:
        b = get(batch_id)
        if b is None:
            return None
        b.update(fields)
        _write(b)
        return b


# -------------------------------------------------------------------- create / add
def create(options: dict) -> dict:
    batch_id = uuid.uuid4().hex[:12]
    batch_dir(batch_id).mkdir(parents=True)
    opts = {**EXPORT_DEFAULTS, **{k: v for k, v in options.items() if k in EXPORT_DEFAULTS}}
    b = {"id": batch_id, "status": "collecting", "message": "Waiting for videos", "error": None,
         "options": opts, "top_n": int(options.get("top_n", 15)), "per_video": int(options.get("per_video", 12)),
         "owner": ctx.owner(), "videos": [], "ranked": [], "sealed": False, "created": time.time(), "fetch_progress": 0}
    _write(b)
    return b


def reserve_video(batch_id, filename) -> dict:
    """Create the job for one upload and attach it to the batch (enforces the 10-video limit)."""
    with _lock:
        b = get(batch_id)
        if b is None:
            raise BatchError("Batch not found.")
        if b["sealed"]:
            raise BatchError("This batch already started. Make a new batch for more videos.")
        if len(b["videos"]) >= config.MAX_BATCH_VIDEOS:
            raise BatchError(f"A batch can hold at most {config.MAX_BATCH_VIDEOS} videos.")
        job = jobs.create(filename, owner=b.get("owner"))
        b["videos"].append({"job_id": job["id"], "filename": filename})
        b["message"] = f"Receiving videos ({len(b['videos'])} so far)"
        _write(b)
        return job


def delete_clip(batch_id, job_id, moment_id):
    """Remove one finished clip from the batch (its file is deleted; the rest of the batch is unchanged)."""
    with _lock:
        b = get(batch_id)
        if b is None:
            raise BatchError("Batch not found.")
        row = next((r for r in b["ranked"] if r["job_id"] == job_id and r["moment_id"] == moment_id
                    and r["selected"]), None)
        if row is None:
            raise BatchError("That clip is not in this batch.")
        clip = (jobs.get(job_id) or {}).get("clips", {}).get(moment_id, {})
        if clip.get("status") not in ("done", "error"):
            raise BatchError("This clip is still being made. Delete it after it finishes.")
        if clip.get("file"):
            (jobs.job_dir(job_id) / "clips" / clip["file"]).unlink(missing_ok=True)
        jobs.update_clip(job_id, moment_id, status="deleted", file=None)
        row["selected"] = False
        row["deleted"] = True
        _write(b)


def release_video(batch_id, job_id):
    """An upload failed: take its job out of the batch again."""
    with _lock:
        b = get(batch_id)
        if b:
            b["videos"] = [v for v in b["videos"] if v["job_id"] != job_id]
            _write(b)
    shutil.rmtree(jobs.job_dir(job_id), ignore_errors=True)


def seal(batch_id) -> dict:
    with _lock:
        b = get(batch_id)
        if b is None:
            raise BatchError("Batch not found.")
        if not b["videos"]:
            raise BatchError("Add at least one video first.")
        if b["sealed"]:
            return b
        if any((jobs.get(v["job_id"]) or {}).get("status") == "uploading" for v in b["videos"]):
            raise BatchError("Some videos are still uploading. Wait until they finish.")
        b.update(sealed=True, status="analyzing", message="Analyzing videos")
        _write(b)
        if batch_id not in _running:
            _running.add(batch_id)
            threading.Thread(target=_coordinate, args=(batch_id,), daemon=True, name=f"batch-{batch_id}").start()
        return b


# -------------------------------------------------------------------- ranking
def rank_moments(videos_jobs, top_n, per_video):
    """videos_jobs: [(video_index, job_dict)]. Returns every moment, best first, flagged selected or not.

    Rules: highest score first; ties go to the earlier video; at most `per_video` clips from one video
    (so one great video cannot fill the whole list); at most `top_n` clips in total.
    """
    rows = []
    for idx, job in videos_jobs:
        for m in job.get("moments", []):
            rows.append({"job_id": job["id"], "video_index": idx, "filename": job["filename"],
                         "moment_id": m["id"], "score": m["score"], "start": m["start"], "end": m["end"],
                         "duration": m.get("duration"), "preview": m.get("preview", ""),
                         "reasons": m.get("reasons", []), "selected": False})
    rows.sort(key=lambda r: (-r["score"], r["video_index"], r["start"]))
    taken, per = 0, {}
    for r in rows:
        if taken < top_n and per.get(r["job_id"], 0) < per_video:
            r["selected"] = True
            per[r["job_id"]] = per.get(r["job_id"], 0) + 1
            taken += 1
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def _coordinate(batch_id):
    try:
        b = get(batch_id)
        while True:                                       # 1. wait for every analysis
            js = [jobs.get(v["job_id"]) for v in get(batch_id)["videos"]]
            js = [j for j in js if j]
            if all(j["status"] in ("ready", "error") for j in js):
                break
            time.sleep(1.0)
        ok = [(n, j) for n, j in enumerate(js) if j["status"] == "ready"]
        if not ok:
            _update(batch_id, status="error", error="None of the videos could be analyzed.",
                    message="Failed")
            return
        ranked = rank_moments(ok, b["top_n"], b["per_video"])          # 2. rank together
        _update(batch_id, ranked=ranked, status="rendering", message="Editing the best clips")
        by_job = {}
        for r in ranked:
            if r["selected"]:
                by_job.setdefault(r["job_id"], []).append(r["moment_id"])
        if not by_job:
            _update(batch_id, status="error", error="No moments were found in these videos.", message="Failed")
            return
        for job_id, moment_ids in by_job.items():                      # 3. edit
            jobs.start_export(job_id, moment_ids, dict(b["options"]))
        while True:
            pending = 0
            for job_id, moment_ids in by_job.items():
                clips = (jobs.get(job_id) or {}).get("clips", {})
                pending += sum(1 for m in moment_ids if clips.get(m, {}).get("status") not in DONE_STATES)
            if pending == 0:
                break
            time.sleep(1.0)
        _finish(batch_id)
    except Exception as e:  # noqa: BLE001 - a coordinator must never die silently
        traceback.print_exc()
        _update(batch_id, status="error", error=str(e)[:500], message="Failed")
    finally:
        with _lock:
            _running.discard(batch_id)


def _finish(batch_id):
    v = view(batch_id)
    failed = v["counts"]["clips_failed"] + v["counts"]["videos_failed"]
    done = v["counts"]["clips_done"]
    if done == 0:
        _update(batch_id, status="error", error="No clip could be rendered.", message="Failed")
    elif failed:
        _update(batch_id, status="done_with_errors", message=f"{done} clips ready, {failed} failed")
    else:
        _update(batch_id, status="done", message=f"{done} clips ready")


# -------------------------------------------------------------------- live view
def view(batch_id) -> dict:
    b = get(batch_id)
    if b is None:
        return None
    videos, an_total = [], 0.0
    for v in b["videos"]:
        j = jobs.get(v["job_id"]) or {}
        status = j.get("status", "error")
        pct = 100 if status in ("ready", "error") else j.get("progress", 0)
        an_total += pct
        videos.append({"job_id": v["job_id"], "filename": v["filename"], "status": status, "progress": pct,
                       "message": j.get("message"), "error": j.get("error"),
                       "moments": len(j.get("moments", [])), "warning": j.get("warning")})
    n = max(1, len(videos))
    analysis_pct = an_total / n

    clips = []
    for r in b["ranked"]:
        if not r["selected"]:
            continue
        c = (jobs.get(r["job_id"]) or {}).get("clips", {}).get(r["moment_id"], {})
        done = c.get("status") == "done"
        clips.append({
            "rank": r["rank"], "job_id": r["job_id"], "moment_id": r["moment_id"], "filename": r["filename"],
            "score": r["score"], "start": r["start"], "end": r["end"], "preview": r["preview"],
            "status": c.get("status", "queued"), "error": c.get("error"),
            "clip_id": c.get("clip_id"), "title": c.get("title"), "hook": c.get("hook"), "hashtags": c.get("hashtags"),
            "description": c.get("description"), "version": c.get("version"), "editing": bool(c.get("editing")),
            "edit_error": c.get("edit_error"),
            "style_label": c.get("style_label"), "layout": c.get("layout"),
            "ready": (c.get("checks") or {}).get("summary") if done else None,
            "url": f"/api/jobs/{r['job_id']}/clips/{r['moment_id']}.mp4?v={c.get('version')}" if done else None,
            "download_url": f"/api/jobs/{r['job_id']}/clips/{r['moment_id']}.mp4?download=true" if done else None})
    clips.sort(key=lambda c: c["rank"])
    total_clips = len(clips)
    finished = sum(1 for c in clips if c["status"] in DONE_STATES)
    render_pct = (100.0 * finished / total_clips) if total_clips else 0.0
    if b["status"] in ("done", "done_with_errors", "error") and b["sealed"]:
        overall = 100.0
    elif not b["sealed"]:
        overall = 0.2 * float(b.get("fetch_progress") or 0)     # downloading a link counts for the first 20%
    else:
        overall = 0.5 * analysis_pct + 0.5 * render_pct
    counts = {"videos": len(videos), "videos_ready": sum(1 for x in videos if x["status"] == "ready"),
              "videos_failed": sum(1 for x in videos if x["status"] == "error"),
              "clips_total": total_clips, "clips_done": sum(1 for c in clips if c["status"] == "done"),
              "clips_failed": sum(1 for c in clips if c["status"] == "error")}
    return {**{k: b[k] for k in ("id", "status", "message", "error", "options", "top_n", "per_video", "sealed",
                                 "created")},
            "progress": round(overall, 1), "analysis_progress": round(analysis_pct, 1),
            "render_progress": round(render_pct, 1), "videos": videos, "clips": clips,
            "other_moments": [r for r in b["ranked"] if not r["selected"] and not r.get("deleted")][:20], "counts": counts}


# -------------------------------------------------------------------- download
def _safe(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(text).stem)[:40].strip("_") or "video"


def build_zip(batch_id) -> Path:
    v = view(batch_id)
    done = [c for c in v["clips"] if c["status"] == "done"]
    if not done:
        raise BatchError("No finished clips yet.")
    out = batch_dir(batch_id) / f"zip_{uuid.uuid4().hex[:8]}.zip"      # unique name: parallel downloads are safe
    rows = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:           # mp4 is already compressed
        for c in done:
            clip = jobs.get(c["job_id"])["clips"][c["moment_id"]]
            src = jobs.job_dir(c["job_id"]) / "clips" / clip["file"]
            name = f"{c['rank']:02d}_{_safe(c['filename'])}_score{int(round(c['score']))}.mp4"
            z.write(src, name)
            rows.append([clip.get("clip_id", ""), c["rank"], name, c["filename"], c["start"], c["end"], c["score"], c["title"] or "",
                         " ".join(c["hashtags"] or [])])
        csv_tmp = out.with_suffix(".csv")
        with open(csv_tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "rank", "file", "source_video", "start_s", "end_s", "score", "title", "hashtags"])
            w.writerows(rows)
        z.write(csv_tmp, "clips.csv")
        csv_tmp.unlink()
    return out


def recover():
    for path in config.BATCHES_DIR.glob("*/batch.json"):
        try:
            b = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if b.get("status") in ("collecting", "analyzing", "rendering"):
            b.update(status="error", error="The server restarted while this batch was running.",
                     message="Interrupted")
            _write(b)
