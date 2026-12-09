"""Central settings. Override any of them with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path):
    """Read KEY=value lines from a local .env file (if there is one). Real environment variables win."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value:
            os.environ.setdefault(key, value)


_load_dotenv(ROOT / ".env")
DATA_DIR = Path(os.environ.get("VIRALCLIP_DATA", ROOT / "data"))
JOBS_DIR = DATA_DIR / "jobs"
BATCHES_DIR = DATA_DIR / "batches"
LIVE_DIR = DATA_DIR / "live"
STATIC_DIR = ROOT / "static"

# Whisper model size: tiny, base, small, medium, large-v3. Bigger = more accurate but slower.
WHISPER_MODEL = os.environ.get("VIRALCLIP_WHISPER_MODEL", "small")   # small: much more accurate than base; medium is better still but slower
# None = auto-detect language. Set e.g. "en" to force English.
STREAMER_ONLY = os.environ.get("VIRALCLIP_STREAMER_ONLY", "1") != "0"   # caption only the streamer's voice, not game audio
WHISPER_LANGUAGE = os.environ.get("VIRALCLIP_LANGUAGE") or None

MAX_UPLOAD_MB = int(os.environ.get("VIRALCLIP_MAX_UPLOAD_MB", "0"))                # 0 = no limit
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}

# Moment detection
CLIP_LENGTHS = (20, 30, 45)   # candidate clip lengths in seconds
WINDOW_STEP = 5               # how far the search window slides each time
FILL_GAPS = os.environ.get("VIRALCLIP_FILL_GAPS", "on").lower() != "off"   # listen again where captions would have a hole
INTRO_FX = os.environ.get("VIRALCLIP_INTRO", "on").lower() != "off"   # the Gaming look's opening effect
EVENT_DETECTION = os.environ.get("VIRALCLIP_EVENTS", "on").lower() != "off"   # event-based highlight detection + boundary verification
WINDOW_FILL_MIN_SCORE = 45.0  # a plain sliding-window clip must score at least this (and have real evidence) to be added
MAX_MOMENTS = 15              # how many moments to return

# Optional AI review of the top moments by a language model (OFF by default).
# It sends the transcript TEXT of the candidate moments to the Anthropic API, so it needs your own key and your OK:
#   set ANTHROPIC_API_KEY=...   and   set VIRALCLIP_LLM_REVIEW=on
LLM_MODEL = os.environ.get("VIRALCLIP_LLM_MODEL", "claude-sonnet-5-5")
LLM_EXTRA_CANDIDATES = 10       # how many extra moments the reviewer gets to choose from
LLM_BLEND = 0.50                # share of the final score that comes from the reviewer (rest = measured signals)

# Paste-a-link
MAX_MONITORS = int(os.environ.get("VIRALCLIP_MAX_MONITORS", "2"))        # live streams watched at the same time
MAX_URL_VIDEO_MINUTES = int(os.environ.get("VIRALCLIP_MAX_URL_MINUTES", "0"))      # 0 = no limit

# Batch processing
MAX_BATCH_VIDEOS = 10
WORKERS = int(os.environ.get("VIRALCLIP_WORKERS", "2"))   # videos analysed / clips rendered at the same time

JOBS_DIR.mkdir(parents=True, exist_ok=True)
BATCHES_DIR.mkdir(parents=True, exist_ok=True)
LIVE_DIR.mkdir(parents=True, exist_ok=True)

CAPTION_DELAY = float(os.environ.get("VIRALCLIP_CAPTION_DELAY", "0.15"))   # seconds: captions appear this much after Whisper's word time

# Words the speech model should expect on a gaming stream (it spells them right more often when it has seen them first)
GAMING_HINT = ("Gaming livestream. Words: headshot, clutch, ace, no scope, tilt, lag, rage quit, GG, loadout, respawn, "
               "speedrun, boss fight, controller, FPS, ping, noob, sweaty, nerf, buff.")

# Width of vertical clips in pixels (height = width x 16/9). 1440 = 1440x2560 ("1440p"); set 1080 for faster exports.
OUTPUT_WIDTH = int(os.environ.get("VIRALCLIP_OUTPUT_WIDTH", "1440"))

# ---- selling the app: accounts, plans, limits (off by default so the local app works exactly as before)
AUTH_ENABLED = os.environ.get("VIRALCLIP_AUTH", "0") == "1"
SESSION_DAYS = int(os.environ.get("VIRALCLIP_SESSION_DAYS", "30"))
SECURE_COOKIES = os.environ.get("VIRALCLIP_SECURE_COOKIES", "0") == "1"      # set to 1 behind https
WATERMARK_TEXT = os.environ.get("VIRALCLIP_WATERMARK", "Made with ViralClip AI")
