"""Understand a pasted link (YouTube / Twitch) and ask yt-dlp what it is and where the stream is.

Only public content that yt-dlp can open without a login is supported. You are responsible for having the
right to clip what you paste (your own channel, or content whose owner allows clipping): the page asks you to confirm.
"""
import re
from urllib.parse import parse_qs, urlparse

ANSI = re.compile(r"\x1b\[[0-9;]*m")
UPDATE_HINT = ("YouTube did not give this video's download links. Usually yt-dlp is out of date: run "
               "  pip install -U yt-dlp  "
               "and install Deno (https://deno.com) or Node.js, which yt-dlp uses for YouTube's challenges. "
               "Then try the link again.")


class LinkError(Exception):
    """Message is safe to show to the user."""


def parse_url(url: str) -> dict:
    """-> {"platform": "youtube"|"twitch", "kind": "live_or_video"|"channel"|"video"|"clip", "ident": str, "url": str}"""
    url = (url or "").strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    u = urlparse(url)
    host = (u.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    parts = [p for p in u.path.split("/") if p]
    if host in ("youtube.com", "music.youtube.com") or host == "youtu.be":
        vid = None
        if host == "youtu.be" and parts:
            vid = parts[0]
        elif parts[:1] == ["watch"]:
            vid = (parse_qs(u.query).get("v") or [None])[0]
        elif parts[:1] in (["live"], ["shorts"], ["embed"]) and len(parts) > 1:
            vid = parts[1]
        if vid and re.match(r"^[\w-]{6,20}$", vid):
            return {"platform": "youtube", "kind": "live_or_video", "ident": vid, "url": f"https://www.youtube.com/watch?v={vid}"}
        if parts and (parts[0].startswith("@") or parts[0] in ("channel", "c", "user")) and parts[-1] == "live":
            return {"platform": "youtube", "kind": "channel", "ident": "/".join(parts[:-1]), "url": url}
        raise LinkError("That YouTube link is not a single video or live stream. Paste a link like youtube.com/watch?v=… "
                        "or a channel's /live page.")
    if host in ("twitch.tv", "clips.twitch.tv"):
        if host == "clips.twitch.tv" and parts:
            return {"platform": "twitch", "kind": "clip", "ident": parts[0], "url": url}
        if parts[:1] == ["videos"] and len(parts) > 1:
            return {"platform": "twitch", "kind": "video", "ident": parts[1], "url": url}
        if len(parts) >= 3 and parts[1] == "clip":
            return {"platform": "twitch", "kind": "clip", "ident": parts[2], "url": url}
        if parts and re.match(r"^\w{3,25}$", parts[0]) and parts[0].lower() not in ("directory", "downloads", "settings", "videos"):
            return {"platform": "twitch", "kind": "channel", "ident": parts[0].lower(), "url": f"https://www.twitch.tv/{parts[0].lower()}"}
    raise LinkError("Only YouTube and Twitch links are supported.")


def _ydl(opts):
    try:
        import yt_dlp
    except ImportError:
        raise LinkError("yt-dlp is not installed. Run:  pip install -r requirements.txt")
    return yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True, **opts})


def _friendly(e) -> str:
    raw = ANSI.sub("", str(e))
    t = raw.lower()
    if "requested format is not available" in t or "no video formats" in t or "no formats" in t:
        return UPDATE_HINT
    if "unable to connect" in t or "403 forbidden" in t or "proxy" in t:
        return "The server could not reach YouTube or Twitch from this network. Check the internet connection and try again."
    if "offline" in t or "not currently live" in t or "is not live" in t:
        return "That channel is not live right now."
    if "private" in t or "sign in" in t or "login" in t or "members-only" in t or "age" in t:
        return "That content needs a login (private, members-only or age-restricted), so it cannot be used."
    if "unavailable" in t or "not exist" in t or "404" in t:
        return "That link does not seem to exist or is unavailable."
    if "geo" in t or "country" in t:
        return "That content is blocked in your country."
    return "Could not open that link (" + raw.strip().splitlines()[-1][:160] + ")."


def _is_audio(f) -> bool:
    """An audio track: no video, and the audio codec is not explicitly 'none'.

    YouTube lists its audio-only live tracks with an UNKNOWN audio codec (None), so None must count as audio.
    """
    return f.get("vcodec") in (None, "none") and f.get("acodec") != "none"


def _address(f) -> str | None:
    """The address ffmpeg can open for a track: its direct url, or its manifest for live DASH/HLS tracks."""
    return f.get("url") or f.get("manifest_url")


def _audio_only_track(url: str) -> list:
    """Find a track that has sound for a video-only pick. Returns [] only if yt-dlp gives nothing usable.

    First ask for an audio-only track. Live streams often have none listed, so then ask for a muxed
    (video + audio) format and use its sound. The recorder reads only the audio from it.
    """
    for fmt in ("bestaudio/best", "best[height<=720]/best"):
        try:
            with _ydl({"format": fmt, "skip_download": True, "ignore_no_formats_error": True}) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception as e:  # noqa: BLE001 - audio is optional, but say why it is missing
            print(f"[links] audio lookup '{fmt}' failed: {_friendly(e)}")
            continue
        tracks = info.get("requested_formats") or [info]
        # audio-only first; a muxed format is fine too (only its sound is used)
        ok = _is_audio if fmt.startswith("bestaudio") else (lambda f: f.get("acodec") != "none")
        found = [f for f in tracks if _address(f) and ok(f)][:1]
        if found:
            return found
    print("[links] no audio track found for this stream")
    return []


def inspect(url: str, max_height=None) -> dict:
    """Ask yt-dlp what this is. -> {"is_live", "title", "duration", "id", "stream_url", "headers"}."""
    try:
        # ignore_no_formats_error: a page with no playable formats still tells us if it is live or a video
        # ask for separate video + audio tracks too: YouTube live streams often have no single combined stream
        if max_height:
            fmt = f"bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]"
        else:
            fmt = "bestvideo+bestaudio/best"      # no cap: the highest quality offered
        with _ydl({"format": fmt, "skip_download": True, "ignore_no_formats_error": True}) as ydl:
            info = ydl.extract_info(url, download=False)
    except LinkError:
        raise
    except Exception as e:  # noqa: BLE001 - yt-dlp raises many kinds
        raise LinkError(_friendly(e))
    live = bool(info.get("is_live")) or info.get("live_status") == "is_live"
    if info.get("live_status") == "is_upcoming":
        raise LinkError("That stream has not started yet. Paste the link again when it is live.")
    # YouTube live streams often arrive as SEPARATE video and audio tracks (no single combined link).
    # Keep every track: the recorder reads both and combines them.
    tracks = info.get("requested_formats") or [info]
    video = [f for f in tracks if _address(f) and f.get("vcodec") not in (None, "none")]
    audio = [f for f in tracks if _address(f) and _is_audio(f) and f not in video]
    if not audio and video and video[0].get("acodec") == "none":
        # the picked video has no sound and no audio track came with it: ask for an audio-only track
        audio = _audio_only_track(url)
    urls = [_address(f) for f in video[:1] + audio[:1]] or ([info["url"]] if info.get("url") else [])
    return {"is_live": live, "title": info.get("title") or "", "duration": info.get("duration"),
            "id": info.get("id"), "stream_url": urls[0] if urls else None, "stream_urls": urls,
            "headers": info.get("http_headers") or {}, "audio_track": bool(audio) or bool(video and video[0].get("acodec") != "none"),   # separate track, or sound inside the video stream (Twitch)
            "was_live": info.get("live_status") in ("was_live", "post_live")}
