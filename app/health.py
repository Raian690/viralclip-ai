"""Self-check shown at the top of the web page, so problems are visible instead of silent."""
import shutil
import subprocess

from . import config, layout


def _ffmpeg_filters():
    try:
        return subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None


def run_checks() -> dict:
    rows = []

    def add(name, ok, fix=""):
        rows.append({"name": name, "ok": bool(ok), "fix": "" if ok else fix})

    filters = _ffmpeg_filters()
    add("FFmpeg installed", filters is not None and shutil.which("ffprobe") is not None,
        "Install FFmpeg and restart the terminal (Windows: winget install Gyan.FFmpeg).")
    add("FFmpeg can draw captions (libass)", bool(filters) and " ass " in filters,
        "Your FFmpeg build has no caption support. Reinstall the 'full' build of FFmpeg.")
    try:
        import faster_whisper  # noqa: F401
        have_whisper = True
    except Exception:  # noqa: BLE001
        have_whisper = False
    add("Speech recognition installed (faster-whisper)", have_whisper,
        "Run: pip install -r requirements.txt   (captions cannot work without this).")
    add("Face finder installed (opencv)", layout.face_detector_available(),
        "Run: pip install opencv-python-headless   (without it the app shows the whole screen "
        "instead of streamer + gameplay).")
    return {"ok": all(r["ok"] for r in rows), "rows": rows, "whisper_model": config.WHISPER_MODEL}
