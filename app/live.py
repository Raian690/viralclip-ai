"""Live stream monitoring: watch a stream, notice hot moments, cut + edit a clip on the spot.

How it works
  * ffmpeg records the stream into short rolling segments (a ~10 minute buffer on disk).
  * Every new segment is measured: loudness jumps (screams, laughs, explosions) and on-screen motion.
  * Chat (Twitch / YouTube, when available) is turned into a spike score by chat.py.
  * The three are fused over a ~10 second window (chat reacts a few seconds AFTER the moment, so each signal is
    allowed to lag). When enough of them agree, that is a hot moment.
  * The clip runs from `pre_roll` seconds before the trigger until things calm down + `post_roll`, cut from the buffer,
    then sent through the normal editor (captions, vertical framing, audio, title) and checked for Shorts / TikTok / Reels.

What this can and cannot do: it detects moments that are LOUD, BUSY or that chat reacts to. It does not understand
the game. Expect false alarms and misses; use sensitivity to tune it, and delete clips you don't like.
Chat-less streams still work (audio + motion only). Clips are cut only from what you chose to monitor.
"""
import csv
import json
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from collections import deque
from pathlib import Path

import numpy as np

from . import chat as chat_mod
from . import config, ctx, events, jobs, links, retention

SEG_SECONDS = 4
CHAT_LAG = 15               # seconds: how far back a chat reaction can still belong to a moment
FUSE_WINDOW = 10            # seconds: signals this close together count as the same incident
THRESH = {"low": 0.60, "medium": 0.45, "high": 0.32}
MAX_CLIP_SECONDS = 55       # Shorts must stay under 60 s
BUFFER_SECONDS = 600
HISTORY = 30                # seconds of loudness history used as the "normal" level
_registry = {}
_reg_lock = threading.RLock()


class LiveError(Exception):
    """Message is safe to show to the user."""


# ------------------------------------------------------------------ pure decision logic (unit-tested)
def hot_score(a, m, c, has_chat) -> float:
    return 0.45 * c + 0.35 * a + 0.20 * m if has_chat else 0.60 * a + 0.40 * m


CHAT_ALONE = {"low": 0.85, "medium": 0.65, "high": 0.50}   # only a very strong, sustained chat reaction is enough on its own


def chat_sustained(scores) -> bool:
    """A real chat reaction lasts a few seconds. `scores` = the chat score of the last ~6 seconds."""
    return sum(x >= 0.3 for x in scores) >= 2


def should_trigger(a, m, c, has_chat, sensitivity="medium") -> bool:
    """a = audio burst, m = motion burst, c = chat spike (each 0-1, strongest value in the last FUSE_WINDOW seconds)."""
    if has_chat and c >= CHAT_ALONE.get(sensitivity, CHAT_ALONE["medium"]):
        return True
    if hot_score(a, m, c, has_chat) < THRESH.get(sensitivity, THRESH["medium"]):
        return False
    agreeing = sum(x >= 0.3 for x in ((a, m, c) if has_chat else (a, m)))
    return agreeing >= 2 or a >= 0.9


def audio_burst_score(db_frames, sec) -> float:
    """Loudest 100 ms in second `sec` versus the typical level of the previous ~30 s (0-1)."""
    lo, hi = sec * 10, (sec + 1) * 10
    past = db_frames[max(0, lo - HISTORY * 10):max(0, lo - 30)]
    if hi > len(db_frames) or len(past) < 50:                  # need ~5 s of history to know what "normal" is
        return 0.0
    base = float(np.median(past))
    peak = float(np.max(db_frames[lo:hi]))
    if peak < -38.0:
        return 0.0
    return float(np.clip((peak - base - 6.0) / 14.0, 0, 1))


def motion_burst_score(motion, sec) -> float:
    if sec >= len(motion) or sec < 8:
        return 0.0
    ref = max(float(np.percentile(motion[max(0, sec - 300):sec], 95)), 1.0)
    return float(np.clip((motion[sec] / ref - 1.2) / 1.3, 0, 1))


# ------------------------------------------------------------------ segment measurement
def measure_segment(path):
    """-> (db per 100 ms list, motion per second list) for one recorded segment."""
    a = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "s16le", "-"], capture_output=True).stdout
    db = []
    if a:
        x = np.frombuffer(a[:len(a) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
        for i in range(0, len(x), 1600):
            f = x[i:i + 1600]
            if len(f):
                db.append(20 * np.log10(float(np.sqrt(np.mean(f * f))) + 1e-6))
    from . import signals
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-an",
           "-vf", f"fps={signals.MOTION_FPS},scale={signals.MOTION_W}:{signals.MOTION_H},format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    size = signals.MOTION_W * signals.MOTION_H
    frames = [np.frombuffer(raw[i:i + size], dtype=np.uint8).astype(np.int16) for i in range(0, len(raw) - size + 1, size)]
    diffs = [min(float(np.abs(b - a_).mean()), 40.0) for a_, b in zip(frames, frames[1:])]
    motion = [float(np.mean(diffs[i:i + signals.MOTION_FPS])) for i in range(0, len(diffs), signals.MOTION_FPS)] or [0.0]
    return db, motion


# ------------------------------------------------------------------ the monitor
class Monitor:
    def __init__(self, url, platform, ident, opts, stream_url=None, headers=None, chat_listener=None, title="",
                 realtime=False, audio_track=None, video_id=None):
        self.id = uuid.uuid4().hex[:10]
        self.owner = ctx.owner()
        self.url, self.platform, self.ident, self.title = url, platform, ident, title
        if platform == "youtube" and video_id:
            self.ident = video_id      # a channel /live link gives a handle; chat needs the real video id
        self.opts = {"sensitivity": "medium", "pre_roll": 25, "post_roll": 8, "cooldown": 45, "max_clips_per_hour": 12,
                     **{k: v for k, v in (opts or {}).items() if v is not None}}
        self.stream_url, self.headers = stream_url, headers or {}
        self.realtime = realtime          # True = play a local file at live speed (used for testing)
        self.dir = config.LIVE_DIR / self.id
        self.seg_dir = self.dir / "segments"
        self.state, self.note, self.error = "starting", "Connecting…", None
        self.audio_ok, self._audio_checks = None, 0
        self.audio_track = audio_track   # does yt-dlp give an audio track for this stream? (None = not checked)
        self.created = time.time()
        self.clips, self.history = [], deque(maxlen=180)
        self._seq = 0
        self.signal_now = {"audio": 0.0, "motion": 0.0, "chat": 0.0, "hot": 0.0}
        self.chat = chat_listener
        self.detector = chat_mod.SpikeDetector()
        self._halt = threading.Event()
        self._manual = threading.Event()
        self._ff = None
        self._t0 = None
        self.db, self.motion = [], []
        self.a_hist, self.m_hist, self.c_hist = {}, {}, {}
        self._seen = 0
        self._active = None                      # {"start": s, "last_hot": s, "peak": float}
        self._cooldown_until = -1.0
        self._made = deque()
        self.stream_seconds = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"monitor-{self.id}")

    # ---- control
    def start(self):
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        self.thread.start()

    def stop(self):
        self._halt.set()
        if self.chat:
            self.chat.stop()
        if self._ff and self._ff.poll() is None:
            self._ff.terminate()

    def clip_now(self):
        self._manual.set()

    @property
    def has_chat(self):
        return bool(self.chat) and bool(getattr(self.chat, "connected", False))

    def _chat_message(self, text):
        self.detector.add(text, time.time(), getattr(self.chat, "last_user", None))

    # ---- main loop
    def _run(self):
        try:
            if not self.stream_url:
                info = links.inspect(self.url, max_height=self.opts.get("max_height"))
                if not info["is_live"]:
                    raise LiveError("That link is not a live stream right now.")
                if not info.get("stream_urls"):
                    raise LiveError(links.UPDATE_HINT)
                self.stream_url, self.headers = info["stream_urls"], info["headers"]
                self.audio_track = info.get("audio_track")
                self.title = self.title or info["title"]
                if self.platform == "youtube" and info.get("id"):
                    self.ident = info["id"]
            if self.chat is None:
                self.chat = (chat_mod.TwitchChat(self.ident, self._chat_message) if self.platform == "twitch" else
                             chat_mod.YouTubeChat(self.ident, self._chat_message) if self.platform == "youtube" else None)
            if isinstance(self.chat, threading.Thread) and not self.chat.is_alive():
                self.chat.start()
            self._record()
            self.state, self.note = "live", "Watching the stream for hot moments"
            self._loop()
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.state, self.error, self.note = "error", (str(e) if isinstance(e, (LiveError, links.LinkError)) else "Monitoring stopped: " + str(e)[:200]), "Stopped"
        finally:
            if self.chat:
                self.chat.stop()
            if self._ff and self._ff.poll() is None:
                self._ff.terminate()
            self._save()

    def _record(self):
        urls = self.stream_url if isinstance(self.stream_url, list) else [self.stream_url]
        # info level: ffmpeg.log then lists every input's streams, so a missing audio track is visible there
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-y"]
        if self.realtime:
            cmd += ["-re"]
        for u in urls:
            if u.startswith("http"):
                if self.headers:
                    cmd += ["-headers", "".join(f"{k}: {v}\r\n" for k, v in self.headers.items())]
                cmd += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10"]
            # look longer before deciding which streams an input has (live streams can start slowly)
            cmd += ["-analyzeduration", "30000000", "-probesize", "30000000"]
            cmd += ["-i", u]
        # video from the first input; audio from the second input when the stream came as separate tracks
        audio_map = "1:a:0?" if len(urls) > 1 else "0:a:0?"
        shift = int(self.opts.get("audio_shift_ms") or 0)     # set by hand on the link card
        cmd += ["-map", "0:v:0", "-map", audio_map, "-c:v", "copy"]
        af = audio_shift_filter(shift)
        if af:
            cmd += ["-af", af]
        cmd += ["-c:a", "aac", "-b:a", "128k", "-f", "segment",
                "-segment_time", str(SEG_SECONDS), "-segment_format", "mpegts", "-reset_timestamps", "1",
                "-segment_list", str(self.seg_dir / "list.csv"), "-segment_list_type", "csv",
                "-segment_list_flags", "+live", str(self.seg_dir / "seg_%06d.ts")]
        self._log = open(self.dir / "ffmpeg.log", "w")
        self._log.write(f"audio shift applied: {shift} ms\n")
        self._log.flush()
        self._ff = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=self._log)
        self._t0 = time.time()

    def _segments(self):
        p = self.seg_dir / "list.csv"
        if not p.exists():
            return []
        out = []
        for row in csv.reader(p.read_text().splitlines()):
            if len(row) >= 3:
                try:
                    out.append((Path(row[0]).name, float(row[1]), float(row[2])))
                except ValueError:
                    pass
        return out

    def _check_audio(self, seg):
        """Look at the first few recorded segments: if none has sound, say so once on the monitor."""
        if self.audio_ok or self._audio_checks >= 5:
            return
        self._audio_checks += 1
        if _has_audio(seg):
            self.audio_ok = True
            if self.note.startswith("The stream is sending no audio"):
                self.note = "Watching the stream for hot moments"
        elif self._audio_checks >= 5:
            self.audio_ok = False
            self.note = "The stream is sending no audio, so clips will be silent. Check the stream's audio settings."

    def _loop(self):
        while not self._halt.is_set():
            segs = self._segments()
            ended = self._ff.poll() is not None
            ready = segs if ended else segs[:-1]          # the newest segment may still be being written
            for name, a, b in ready[self._seen:]:
                self._ingest(self.seg_dir / name, a, b)
                self._check_audio(self.seg_dir / name)
                self._seen += 1
            if ended and self._seen >= len(segs):
                if self._active:
                    self._finish_incident(self.stream_seconds)
                self.state = "ended"
                self.note = "The stream ended" if self._ff.returncode in (0, None) else "The stream connection was lost"
                if self.audio_ok is None and self._audio_checks:
                    self.audio_ok = False           # every segment we checked was silent
                    self.note = "The stream sent no audio, so its clips are silent."
                if self._ff.returncode not in (0, None) and not self.clips and self._seen == 0:
                    tail = (self.dir / "ffmpeg.log").read_text()[-300:]
                    raise LiveError("Could not read the stream. " + tail.strip().splitlines()[-1] if tail.strip() else "Could not read the stream.")
                return
            if self._manual.is_set():
                self._manual.clear()
                end = self.stream_seconds
                self._spawn_clip(max(0.0, end - 30.0), end, 1.0, ["Clipped by you"])
            self._save()
            self._halt.wait(1.0)
        self.state, self.note = "stopped", "Stopped by you"

    def _ingest(self, path, a, b):
        db, motion = measure_segment(path)
        start_sec = int(round(a))
        # keep the arrays aligned to stream seconds even if a segment is a little short or long
        while len(self.db) < start_sec * 10:
            self.db.append(self.db[-1] if self.db else -80.0)
        while len(self.motion) < start_sec:
            self.motion.append(self.motion[-1] if self.motion else 0.0)
        self.db.extend(db)
        self.motion.extend(motion)
        self.stream_seconds = b
        for sec in range(start_sec, int(b)):
            self._score_second(sec)

    def _score_second(self, sec):
        wall = self._t0 + sec
        self.a_hist[sec] = audio_burst_score(self.db, sec)
        self.m_hist[sec] = motion_burst_score(self.motion, sec)
        self.c_hist[sec] = self.detector.state(wall)["score"] if self.has_chat else 0.0
        lo = sec - FUSE_WINDOW
        a = max((self.a_hist.get(s, 0) for s in range(lo, sec + 1)), default=0)
        m = max((self.m_hist.get(s, 0) for s in range(lo, sec + 1)), default=0)
        # chat reacts a few seconds AFTER the moment (YouTube chat lags the video by 5-15 s), so look further back
        c_win = [self.c_hist.get(s, 0) for s in range(sec - CHAT_LAG, sec + 1)]
        c = max(c_win, default=0)
        if not chat_sustained(c_win):
            c = min(c, 0.29)                  # a one-second blip in chat does not count
        hot = hot_score(a, m, c, self.has_chat)
        self.signal_now = {"audio": round(a, 2), "motion": round(m, 2), "chat": round(c, 2), "hot": round(hot, 2)}
        self.history.append({"t": sec, **self.signal_now})
        thr = THRESH.get(self.opts["sensitivity"], THRESH["medium"])
        if self._active:
            if hot >= thr * 0.8:
                self._active["last_hot"] = sec
                if hot >= self._active["peak"]:
                    self._active["peak_t"] = sec
                self._active["peak"] = max(self._active["peak"], hot)
                self._active["sig"] = {"audio": max(self._active["sig"]["audio"], a), "motion": max(self._active["sig"]["motion"], m),
                                       "chat": max(self._active["sig"]["chat"], c)}
            elif sec >= self._active["last_hot"] + self.opts["post_roll"]:
                self._finish_incident(sec)
            elif sec - self._active["start"] >= MAX_CLIP_SECONDS - self.opts["pre_roll"]:
                self._finish_incident(sec)
        elif sec >= self._cooldown_until and should_trigger(a, m, c, self.has_chat, self.opts["sensitivity"]):
            self._active = {"start": sec, "last_hot": sec, "peak": hot, "peak_t": sec, "sig": {"audio": a, "motion": m, "chat": c}}

    def _finish_incident(self, sec):
        inc, self._active = self._active, None
        end = min(self.stream_seconds, inc["last_hot"] + self.opts["post_roll"])
        start = max(0.0, inc["start"] - self.opts["pre_roll"])
        # the action may still be going at the end (more has been recorded): move the end out instead of cutting it off
        thr = THRESH.get(self.opts["sensitivity"], THRESH["medium"]) * 0.8
        end = events.live_extend_end(end, self.stream_seconds, list(self.history)[-120:], thr, start, MAX_CLIP_SECONDS)
        # too long for a Short: give up pre-roll first. (Old code did start = end - cap, which dropped the BEGINNING.)
        start, end = events.live_window(start, end, inc.get("peak_t"), MAX_CLIP_SECONDS)
        self._cooldown_until = sec + self.opts["cooldown"]
        now = time.time()
        while self._made and now - self._made[0] > 3600:
            self._made.popleft()
        if len(self._made) >= self.opts["max_clips_per_hour"]:
            self.note = "Clip limit per hour reached; skipping this moment"
            return
        self._made.append(now)
        sig = inc["sig"]
        reasons = []
        if sig["chat"] >= 0.3:
            reasons.append("Chat spiked")
        if sig["audio"] >= 0.3:
            reasons.append("Sudden loud reaction")
        if sig["motion"] >= 0.3:
            reasons.append("Burst of on-screen action")
        self._spawn_clip(start, end, inc["peak"], reasons or ["Hot moment"])

    # ---- cutting + editing
    def _spawn_clip(self, start, end, hot, reasons):
        self._seq += 1
        clip = {"id": f"c{self._seq}", "created": time.time(), "stream_start": round(start, 1),
                "stream_end": round(end, 1), "seconds": round(end - start, 1), "hot": round(hot, 2), "reasons": reasons,
                "status": "cutting", "raw": None, "job_id": None, "error": None, "title": None}
        self.clips.append(clip)
        threading.Thread(target=self._cut_clip, args=(clip,), daemon=True, name=f"cut-{self.id}-{clip['id']}").start()

    def _clip(self, cid):
        return next((c for c in self.clips if c["id"] == cid), None)

    def _cut_clip(self, clip):
        """Step 1: cut the raw clip only. No captions, no sound, no analysis until you ask for them."""
        try:
            raw = self.dir / f"{clip['id']}_raw.mp4"
            self.cut(clip["stream_start"], clip["stream_end"], raw)
            has_audio = _has_audio(raw)
            clip.update(status="raw", raw=str(raw), audio=has_audio,
                        note=None if has_audio else "No audio in this part of the stream, so this clip will be silent.")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            clip.update(status="error", error=str(e)[:200])
        self._save()
        if clip.get("status") == "raw" and self.opts.get("auto_edit") and clip.get("audio") is not False:
            try:
                self.send_to_edit(clip["id"])      # "edit new clips automatically" is on
            except LiveError:
                pass

    def raw_file(self, cid) -> Path:
        clip = self._clip(cid)
        if clip is None or not clip.get("raw") or not Path(clip["raw"]).exists():
            raise LiveError("That clip is not available.")
        return Path(clip["raw"])

    def send_to_edit(self, cid, overrides=None):
        """Step 2: you chose this clip. Now add captions, sound, framing and a title."""
        clip = self._clip(cid)
        if clip is None:
            raise LiveError("Clip not found.")
        if clip["status"] not in ("raw", "error") or not clip.get("raw") or not Path(clip["raw"]).exists():
            raise LiveError("This clip cannot be edited right now.")
        if overrides:
            self.opts.update(overrides)        # the style chosen NOW is the one used (and remembered for the next clips)
        clip.update(status="analyzing", error=None)
        threading.Thread(target=self._edit_clip, args=(clip,), daemon=True, name=f"edit-{self.id}-{clip['id']}").start()

    def delete_clip(self, cid):
        clip = self._clip(cid)
        if clip is None:
            raise LiveError("Clip not found.")
        if clip["status"] in ("cutting", "analyzing", "editing"):
            raise LiveError("This clip is being worked on. Wait until it finishes, then delete it.")
        self.clips.remove(clip)
        if clip.get("raw"):
            Path(clip["raw"]).unlink(missing_ok=True)
        if clip.get("job_id"):
            shutil.rmtree(jobs.job_dir(clip["job_id"]), ignore_errors=True)
        self._save()

    def cut(self, start, end, out: Path, preset="medium"):
        segs = [s for s in self._segments() if s[2] > start and s[1] < end]
        if not segs:
            raise LiveError("Nothing recorded for that time yet.")
        lst = self.dir / f"concat_{out.stem}.txt"
        lst.write_text("".join(f"file '{(self.seg_dir / n).as_posix()}'\n" for n, _a, _b in segs))
        first = segs[0][1]
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
               "-ss", f"{max(0.0, start - first):.3f}", "-t", f"{end - start:.3f}",
               "-c:v", "libx264", "-preset", preset, "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
               "-movflags", "+faststart", str(out)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)   # never leave a clip cutting forever
        except subprocess.TimeoutExpired:
            lst.unlink(missing_ok=True)
            raise LiveError("The cut took longer than 15 minutes and was stopped. Try a shorter clip.")
        lst.unlink(missing_ok=True)
        if r.returncode or not out.exists():
            raise LiveError("Could not cut the clip: " + r.stderr[-200:])

    def _edit_clip(self, clip):
        try:
            deadline = time.time() + 1800
            job = jobs.create(f"{self.title or self.ident} - live clip {clip['id']}.mp4", owner=self.owner)
            shutil.copy2(clip["raw"], jobs.job_dir(job["id"]) / "source.mp4")   # copy: the raw file stays until you delete it
            (jobs.job_dir(job["id"]) / "hint.txt").write_text(self.title or self.ident or "", encoding="utf-8")
            clip.update(job_id=job["id"], status="analyzing")
            jobs.start_analysis(job["id"])
            while time.time() < deadline:
                j = jobs.get(job["id"])
                if j["status"] in ("ready", "error"):
                    break
                time.sleep(1.0)
            j = jobs.get(job["id"])
            if j["status"] != "ready":
                raise LiveError(j.get("error") or "Analysis failed.")
            transcript = jobs.get_transcript(job["id"]) or {"segments": []}
            # say why captions may be missing (no speech found, or speech recognition unavailable)
            clip["caption_note"] = j.get("warning") if not transcript["segments"] else None
            words = [w for s_ in transcript["segments"] for w in s_.get("words", [])]
            dur = j["info"]["duration"]
            (s0, e0), notes = retention.tighten(0.0, dur, transcript["segments"], words, dur)
            preview = " ".join(s_["text"] for s_ in transcript["segments"]).strip()
            moment = {"id": "m1", "rank": 1, "start": round(s0, 2), "end": round(e0, 2), "duration": round(e0 - s0, 2),
                      "score": round(clip["hot"] * 100, 1), "reasons": clip["reasons"], "edits": notes,
                      "preview": preview[:180], "breakdown": {}}
            jobs.update(job["id"], moments=[moment])
            clip["status"] = "editing"
            opts = {"captions": True, "vertical": True, "style": "auto", "sfx": True, "zoom": True, "layout": "auto",
                    "title": True, "cleanup": True, "match_colors": True,
                    **{k: v for k, v in self.opts.items() if k in ("captions", "vertical", "style", "sfx", "zoom", "layout",
                                                                  "title", "cleanup", "match_colors",
                                                                  "font", "cam", "caption_delay", "out_width", "anim", "intro")}}
            opts["style"] = "gaming"           # live editing always uses the Gaming look: streamer on top, game below, captions between
            opts["layout"] = "auto"
            jobs.start_export(job["id"], ["m1"], opts)
            while time.time() < deadline:
                c = (jobs.get(job["id"]) or {}).get("clips", {}).get("m1", {})
                if c.get("status") in ("done", "error"):
                    break
                time.sleep(1.0)
            c = (jobs.get(job["id"]) or {}).get("clips", {}).get("m1", {})
            if c.get("status") != "done":
                raise LiveError(c.get("error") or "Editing failed.")
            clip.update(status="done", title=c.get("title"), url=f"/api/jobs/{job['id']}/clips/m1.mp4",
                        download_url=f"/api/jobs/{job['id']}/clips/m1.mp4?download=true",
                        ready=(c.get("checks") or {}).get("summary"), style_label=c.get("style_label"),
                        layout=c.get("layout"), layout_why=c.get("layout_why"))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            clip.update(status="error", error=str(e)[:200])
        self._save()

    # ---- reporting
    def view(self):
        return {"id": self.id, "url": self.url, "platform": self.platform, "channel": self.ident, "title": self.title,
                "state": self.state, "note": self.note, "error": self.error, "watching_seconds": round(self.stream_seconds),
                "chat": {"available": self.has_chat, "messages": self.detector.total,
                         "rate": self.detector.state(time.time())["rate"] if self.has_chat else 0,
                         "error": getattr(self.chat, "error", None) if self.chat else None},
                "signals": self.signal_now, "history": list(self.history)[-90:], "sensitivity": self.opts["sensitivity"],
                "audio_ok": self.audio_ok, "audio_track": self.audio_track, "incident_open": bool(self._active), "clips": [self._clip_view(c) for c in self.clips],
                "created": self.created}

    def _clip_view(self, c):
        out = {k: v for k, v in c.items() if k != "raw"}
        out["raw_url"] = f"/api/live/{self.id}/clips/{c['id']}/raw.mp4" if c.get("raw") else None
        out["can_edit"] = c["status"] in ("raw", "error") and bool(c.get("raw"))
        out["busy"] = c["status"] in ("cutting", "analyzing", "editing")
        return out

    def _save(self):
        try:
            (self.dir / "monitor.json").write_text(json.dumps(self.view()), encoding="utf-8")
        except OSError:
            pass
        self._trim_buffer()

    def _trim_buffer(self):
        segs = self._segments()
        keep_from = (self.stream_seconds - BUFFER_SECONDS)
        if self._active:
            keep_from = min(keep_from, self._active["start"] - self.opts["pre_roll"] - 10)
        for name, _a, b in segs:
            if b < keep_from:
                (self.seg_dir / name).unlink(missing_ok=True)


def audio_shift_filter(ms: int) -> str | None:
    """Audio filter that moves the sound by ms: positive = later (silence first), negative = earlier (cut the start)."""
    if not ms:
        return None
    if ms > 0:
        return f"adelay={ms}:all=1"
    return f"atrim=start={abs(ms) / 1000:.3f},asetpts=PTS-STARTPTS"


def _has_audio(path) -> bool:
    """True when the file has an audio stream (ffprobe lists streams; no decoding)."""
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                            "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
        return "audio" in r.stdout
    except (OSError, subprocess.SubprocessError):
        return False


# ------------------------------------------------------------------ registry
def start(url, opts=None, **kw) -> Monitor:
    p = links.parse_url(url)
    with _reg_lock:
        running = [m for m in _registry.values() if m.state in ("starting", "live")]
        if len(running) >= config.MAX_MONITORS:
            raise LiveError(f"You can watch at most {config.MAX_MONITORS} streams at once. Stop one first.")
        if any(m.url == p["url"] for m in running):
            raise LiveError("You are already watching that stream.")
        m = Monitor(p["url"], p["platform"], p["ident"], opts, **kw)
        _registry[m.id] = m
    m.start()
    return m


def _mine(m):
    return (not config.AUTH_ENABLED) or m.owner == ctx.owner()


def get(mid) -> Monitor | None:
    m = _registry.get(mid)
    return m if m is not None and _mine(m) else None


def all_views():
    return [m.view() for m in sorted(_registry.values(), key=lambda m: -m.created) if _mine(m)]


def remove(mid):
    m = _registry.get(mid)
    if m is None:
        raise LiveError("Monitor not found.")
    if m.state in ("starting", "live"):
        raise LiveError("Stop the watch first.")
    with _reg_lock:
        _registry.pop(mid, None)


def stop_all():
    for m in list(_registry.values()):
        m.stop()
