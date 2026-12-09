"""Live chat as a "something just happened" signal.

When a streamer does something wild, chat explodes: message rate jumps, emotes (KEKW, OMEGALUL, POG), CAPS,
"CLIP IT". This module reads public chat and turns it into a spike score.

  Twitch   : read-only anonymous IRC (the documented 'justinfan' login, no password, no account, cannot post).
  YouTube  : the `pytchat` package reads a live stream's public chat (no API key).
  Replay   : YouTube chat replay of a past stream, via yt-dlp (parse_youtube_replay).

Honest limits: chat is only available when the stream has chat on and public. Twitch VOD chat replay is not
supported (needs Twitch's API with a login). If chat cannot be read, monitoring continues on audio + video.
"""
import json
import random
import re
import socket
import ssl
import threading
import time
from collections import deque

import numpy as np

HYPE_RE = re.compile(
    r"(\bLUL\b|KEKW|OMEGALUL|LULW|\bPOG|Pogchamp|PogU|\bW\b|\bL\b|\blmao+\b|\blol+\b|\bwtf\b|\bomg\b|\bholy\b|\bno way\b|"
    r"\binsane\b|\bcrazy\b|\bclip\b|😂|🤣|🔥|💀|😱|🤯|Clap|monkaS|EZ\b|ICANT)", re.I)
CLIP_ASK_RE = re.compile(r"\bclip (it|that|this)\b|\bCLIP\b!*$", re.I)


def message_weight(text: str) -> float:
    """How much one chat message says 'hype': 1 for any message, more for emotes, caps, or asking for a clip."""
    t = text.strip()
    if not t or t[0] in "!/":                 # bot commands such as !uptime say nothing about the moment
        return 0.0
    w = 1.0
    if "http://" in t or "https://" in t or "www." in t:
        return 0.3                            # links are usually promotion, not reaction
    if HYPE_RE.search(text):
        w += 0.5
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) >= 0.6:
        w += 0.3
    if CLIP_ASK_RE.search(text):
        w += 1.0
    return w


class SpikeDetector:
    """Rate of (weighted) messages over the last `window` seconds versus what is normal for THIS chat."""

    def __init__(self, window=6.0, history=180.0, min_rate=1.2, ratio_lo=1.7, ratio_hi=3.5, min_people=3):
        self.window, self.history = window, history
        self.min_rate, self.ratio_lo, self.ratio_hi, self.min_people = min_rate, ratio_lo, ratio_hi, min_people
        self.events = deque()                 # (t, weight)
        self.rates = deque()                  # (t, rate) sampled once per second for the baseline
        self._last_sample = 0.0
        self.total = 0

    def add(self, text, t=None, user=None):
        t = time.time() if t is None else t
        self.events.append((t, message_weight(text), user))
        self.total += 1
        self._trim(t)

    def _trim(self, now):
        while self.events and self.events[0][0] < now - self.history:
            self.events.popleft()
        while self.rates and self.rates[0][0] < now - self.history:
            self.rates.popleft()

    def _window(self, now):
        """(weighted rate, different people, names known). One person's 3rd+ message in the window counts a quarter."""
        seen, total = {}, 0.0
        for t, w, u in self.events:
            if now - self.window <= t <= now:
                if u is not None:
                    n = seen.get(u, 0)
                    seen[u] = n + 1
                    if n >= 2:
                        w *= 0.25
                total += w
        return total / self.window, len(seen), bool(seen)

    def rate(self, now) -> float:
        return self._window(now)[0]

    def state(self, now=None) -> dict:
        """{"rate", "baseline", "ratio", "score"}: score 0-1 is how spike-like chat is right now."""
        now = time.time() if now is None else now
        self._trim(now)
        r, people, known = self._window(now)
        if now - self._last_sample >= 1.0:
            self.rates.append((now, r))
            self._last_sample = now
        past = [x for t, x in self.rates if t < now - self.window]
        learned = len(past) >= 20                 # no judgement until we know what is normal for this chat
        base = max(float(np.median(past)) if learned else 0.0, 0.4)   # a quiet chat still needs a real jump
        ratio = r / base
        score = float(np.clip((ratio - self.ratio_lo) / (self.ratio_hi - self.ratio_lo), 0, 1)) if (r >= self.min_rate and learned) else 0.0
        if known and people < self.min_people:
            score = 0.0                       # one or two people typing a lot is not the crowd reacting
        return {"rate": round(r, 2), "baseline": round(base, 2), "ratio": round(ratio, 1), "score": round(score, 2)}


# ------------------------------------------------------------------ Twitch (anonymous, read-only)
def parse_irc_privmsg(line: str):
    """':nick!nick@nick.tmi.twitch.tv PRIVMSG #chan :hello' -> ('nick', 'hello'); None for anything else."""
    m = re.match(r"^(?:@\S+ )?:([^!\s]+)![^ ]+ PRIVMSG #\S+ :(.*)$", line.strip())
    return (m.group(1), m.group(2)) if m else None


class TwitchChat(threading.Thread):
    def __init__(self, channel, on_message, host="irc.chat.twitch.tv", port=6697, use_tls=True):
        super().__init__(daemon=True, name=f"twitch-chat-{channel}")
        self.channel = channel.lower().lstrip("#")
        self.on_message, self.host, self.port, self.use_tls = on_message, host, port, use_tls
        self._halt = threading.Event()
        self.connected = False
        self.error = None

    def stop(self):
        self._halt.set()

    def run(self):
        delay = 2.0
        while not self._halt.is_set():
            try:
                raw = socket.create_connection((self.host, self.port), timeout=15)
                sock = ssl.create_default_context().wrap_socket(raw, server_hostname=self.host) if self.use_tls else raw
                sock.settimeout(1.0)
                nick = f"justinfan{random.randint(10000, 99999)}"        # Twitch's documented anonymous, read-only login
                for cmd in ("PASS SCHMOOCHIES", f"NICK {nick}", f"JOIN #{self.channel}"):
                    sock.sendall((cmd + "\r\n").encode())
                self.connected, self.error, delay, buf = True, None, 2.0, b""
                while not self._halt.is_set():
                    try:
                        data = sock.recv(4096)
                    except socket.timeout:
                        continue
                    if not data:
                        break
                    buf += data
                    while b"\r\n" in buf:
                        line, buf = buf.split(b"\r\n", 1)
                        text = line.decode("utf-8", "replace")
                        if text.startswith("PING"):
                            sock.sendall(b"PONG :tmi.twitch.tv\r\n")
                            continue
                        msg = parse_irc_privmsg(text)
                        if msg:
                            self.last_user = msg[0]
                            self.on_message(msg[1])
                sock.close()
            except OSError as e:
                self.error = f"{type(e).__name__}: {e}"
            self.connected = False
            if self._halt.wait(delay):
                return
            delay = min(delay * 2, 30.0)


# ------------------------------------------------------------------ YouTube live chat (pytchat)
class YouTubeChat(threading.Thread):
    """Reads YouTube live chat. Tries pytchat first, then chat-downloader (YouTube changes often and either can break)."""

    def __init__(self, video_id, on_message):
        super().__init__(daemon=True, name=f"yt-chat-{video_id}")
        self.video_id, self.on_message = video_id, on_message
        self._halt = threading.Event()
        self.connected = False
        self.error = None
        self.last_user = None
        self.backend = None

    def stop(self):
        self._halt.set()

    def _deliver(self, user, text):
        self.last_user = user
        self.on_message(text or "")

    def _via_pytchat(self):
        import pytchat
        chat = pytchat.create(video_id=self.video_id, interruptable=False)
        self.connected, self.backend = True, "pytchat"
        while chat.is_alive() and not self._halt.is_set():
            for item in chat.get().sync_items():
                self._deliver(getattr(getattr(item, "author", None), "name", None), item.message)
            self._halt.wait(1.0)
        if not self._halt.is_set():
            raise RuntimeError("pytchat stopped receiving chat")

    def _via_downloader(self):
        from chat_downloader import ChatDownloader
        url = f"https://www.youtube.com/watch?v={self.video_id}"
        chat = ChatDownloader().get_chat(url, message_types=["text_message"], retry_timeout=-1)
        self.connected, self.backend = True, "chat-downloader"
        for msg in chat:
            if self._halt.is_set():
                break
            self._deliver((msg.get("author") or {}).get("name"), msg.get("message"))

    def run(self):
        errors = []
        for fn in (self._via_pytchat, self._via_downloader):
            if self._halt.is_set():
                break
            try:
                fn()
                break
            except ImportError as e:
                errors.append(f"{fn.__name__[5:]}: not installed ({e.name})")
            except Exception as e:  # noqa: BLE001 - chat is a bonus signal, never fatal
                errors.append(f"{fn.__name__[5:]}: {type(e).__name__}: {str(e)[:120]}")
            self.connected = False
            self.error = " | ".join(errors)
        if self._halt.is_set():
            self.error = None
        self.connected = False


# ------------------------------------------------------------------ chat replay of a past YouTube stream
def parse_youtube_replay(text: str) -> list:
    """yt-dlp's '.live_chat.json' (one JSON object per line) -> [(seconds_into_video, weight), ...]."""
    out = []
    for line in text.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        rca = obj.get("replayChatItemAction") or {}
        try:
            t = int(rca.get("videoOffsetTimeMsec", "")) / 1000.0
        except (TypeError, ValueError):
            continue
        for act in rca.get("actions", []):
            item = ((act.get("addChatItemAction") or {}).get("item") or {}).get("liveChatTextMessageRenderer")
            if not item:
                continue
            msg = "".join(r.get("text", r.get("emoji", {}).get("shortcuts", [""])[0]) for r in (item.get("message") or {}).get("runs", []))
            out.append((max(0.0, t), message_weight(msg)))
    return out


def chat_per_second(events, duration) -> np.ndarray:
    n = int(np.ceil(duration))
    arr = np.zeros(n, dtype=np.float32)
    for t, w in events:
        if 0 <= int(t) < n:
            arr[int(t)] += w
    return arr
