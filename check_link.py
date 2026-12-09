"""Diagnose a YouTube / Twitch link the same way the app does.

Run from the project folder, with the venv active:
    python check_link.py "https://www.youtube.com/watch?v=J4hXEqolV5Y"
Copy the whole output and send it.
"""
import sys
import traceback

print("Python:", sys.executable, sys.version.split()[0])
try:
    import yt_dlp
    print("yt-dlp:", yt_dlp.version.__version__)
except ImportError as e:
    print("yt-dlp NOT installed in this Python:", e)
    sys.exit(1)

from app import links

url = sys.argv[1] if len(sys.argv) > 1 else "https://www.youtube.com/watch?v=J4hXEqolV5Y"
try:
    info = links.inspect(url)
    print("RESULT: is_live =", info["is_live"], "| title =", info["title"][:80])
    print("stream_urls found:", len(info["stream_urls"]))
    print("headers sent:", list((info["headers"] or {}).keys()))
except links.LinkError as e:
    print("APP MESSAGE:", e)
except Exception:
    print("RAW ERROR:")
    traceback.print_exc()

print("\nRaw yt-dlp check (no app code):")
try:
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True,
                           "ignore_no_formats_error": True}) as ydl:
        raw = ydl.extract_info(url, download=False)
    fmts = raw.get("formats") or []
    print("title:", raw.get("title"), "| live_status:", raw.get("live_status"), "| formats:", len(fmts))
    print("has requested_formats:", bool(raw.get("requested_formats")), "| has url:", bool(raw.get("url")))
except Exception as e:
    print("raw yt-dlp error:", str(e)[:400])

print("\nEvery format yt-dlp lists (id | video codec | audio codec | address kind):")
try:
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True,
                           "ignore_no_formats_error": True}) as ydl:
        raw = ydl.extract_info(url, download=False)
    for f in raw.get("formats") or []:
        kind = "url" if f.get("url") else ("manifest" if f.get("manifest_url") else "NONE")
        print(f"  {f.get('format_id')} | v={f.get('vcodec')} | a={f.get('acodec')} | {kind} | "
              f"{str(f.get('format_note') or '')[:30]}")
except Exception as e:
    print("  error:", str(e)[:300])
