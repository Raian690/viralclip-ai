"""Thin helpers around the ffmpeg / ffprobe command line tools."""
import json
import re
import subprocess


class FFmpegError(RuntimeError):
    pass


def run(cmd, cwd=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        raise FFmpegError(f"'{cmd[0]}' was not found. Install FFmpeg and make sure it is on your PATH.")
    if p.returncode != 0:
        raise FFmpegError(f"{cmd[0]} failed:\n{p.stderr[-1500:]}")
    return p


def probe(path) -> dict:
    """Return basic facts about a video file. Raises FFmpegError if it is not a valid video."""
    p = run(["ffprobe", "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", str(path)])
    data = json.loads(p.stdout)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise FFmpegError("This file has no video stream.")
    duration = float(data.get("format", {}).get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise FFmpegError("Could not determine the video duration.")
    return {
        "duration": duration,
        "width": int(video["width"]),
        "height": int(video["height"]),
        "has_audio": audio is not None,
    }


def extract_audio(video_path, wav_path) -> None:
    """Mono 16 kHz WAV: the format both Whisper and our loudness analysis want."""
    run(["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "pcm_s16le", str(wav_path)])


def scene_changes(video_path, threshold=0.35) -> list:
    """Timestamps (seconds) where the picture changes sharply (cuts)."""
    cmd = ["ffmpeg", "-hide_banner", "-i", str(video_path), "-an",
           "-vf", f"fps=2,scale=320:-2,select='gt(scene,{threshold})',showinfo",
           "-f", "null", "-"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    except FileNotFoundError:
        raise FFmpegError("'ffmpeg' was not found. Install FFmpeg and make sure it is on your PATH.")
    if p.returncode != 0:
        return []  # scene info is a bonus signal; never fail the whole job over it
    return [float(m) for m in re.findall(r"pts_time:([0-9.]+)", p.stderr)]
