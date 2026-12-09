"""Turn a pasted link to an EXISTING video into a batch: download it, read its chat replay (YouTube, when
available), then run the normal analysis, ranking and auto-editing. Runs in the background so the page can
show progress through the batch view.

Only public videos that need no login. The page makes you confirm you have the right to clip the content.
"""
import json
import re
import shutil
import threading
import traceback
import uuid
from pathlib import Path

from . import batch, chat as chat_mod, config, ffmpeg_utils, jobs, links


def _safe_name(title: str) -> str:
    base = re.sub(r"[^A-Za-z0-9 _-]+", "", title or "").strip()[:60] or "video"
    return base + ".mp4"


def download(url: str, outdir: Path, on_status=None, max_height=None) -> dict:
    """Download the video (and the YouTube chat replay if there is one). Returns yt-dlp's info dict."""
    last = {"pct": -1}
    try:
        import yt_dlp
    except ImportError:
        raise links.LinkError("yt-dlp is not installed. Run:  pip install -r requirements.txt")
    outdir.mkdir(parents=True, exist_ok=True)

    def hook(d):
        if on_status and d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                pct = int(100 * d.get("downloaded_bytes", 0) / total)
                if pct != last["pct"]:               # write only on whole-percent changes
                    last["pct"] = pct
                    on_status(f"Downloading the video… {pct}%", pct)

    opts = {"quiet": True, "no_warnings": True, "noplaylist": True,
            "format": (f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best" if max_height
                       else "bestvideo+bestaudio/best"),
            "merge_output_format": "mp4", "outtmpl": str(outdir / "video.%(ext)s"),
            "writesubtitles": True, "subtitleslangs": ["live_chat"], "progress_hooks": [hook]}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as e:  # noqa: BLE001
        raise links.LinkError(links._friendly(e))
    return info


def _video_file(outdir: Path) -> Path:
    cands = [p for p in outdir.glob("video.*") if p.suffix.lower() in config.ALLOWED_EXTENSIONS]
    if not cands:
        raise links.LinkError("The download finished but no video file was found.")
    return max(cands, key=lambda p: p.stat().st_size)


def _worker(batch_id, url, info_hint, tmp: Path, max_height=None):
    def status(msg, pct=None):
        fields = {"message": msg}
        if pct is not None:
            fields["fetch_progress"] = pct
        batch._update(batch_id, **fields)
    try:
        status("Connecting to the link…", 0)
        info = download(url, tmp, status, max_height=max_height)
        duration = info.get("duration") or 0
        if config.MAX_URL_VIDEO_MINUTES and duration > config.MAX_URL_VIDEO_MINUTES * 60:
            raise links.LinkError(f"That video is longer than {config.MAX_URL_VIDEO_MINUTES} minutes.")
        video = _video_file(tmp)
        job_name = _safe_name(info.get("title") or video.stem)
        status("Download finished. Preparing the video…", 100)
        job = batch.reserve_video(batch_id, job_name)
        dest = jobs.job_dir(job["id"]) / ("source" + video.suffix.lower())
        shutil.move(str(video), str(dest))
        ffmpeg_utils.probe(dest)                                   # real video or not
        replay = next(tmp.glob("*.live_chat.json"), None)
        if replay:
            events = chat_mod.parse_youtube_replay(replay.read_text(encoding="utf-8", errors="replace"))
            (jobs.job_dir(job["id"]) / "chat.json").write_text(json.dumps(events), encoding="utf-8")
            status(f"Found {len(events)} chat messages in the replay", 100)
        status("Analysing the video (finding and scoring moments)…", 100)
        jobs.start_analysis(job["id"])
        batch.seal(batch_id)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        batch._update(batch_id, status="error", error=str(e)[:300], message="Could not use that link")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def start_import(url, info_hint, batch_options) -> dict:
    """Create the batch right away and do the download + analysis in the background."""
    b = batch.create({**batch_options, "vertical": True})
    tmp = config.DATA_DIR / "downloads" / uuid.uuid4().hex[:10]
    threading.Thread(target=_worker, args=(b["id"], url, info_hint, tmp, batch_options.get("max_height") or None), daemon=True,
                     name=f"import-{b['id']}").start()
    return batch.view(b["id"])
