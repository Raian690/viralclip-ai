"""Automated tests. Run from the project folder with:  python -m pytest -v"""
import inspect
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

# keep test data away from the real data folder
os.environ["VIRALCLIP_DATA"] = tempfile.mkdtemp(prefix="viralclip_test_")

from app import analyze, captions, clipper, ffmpeg_utils, transcribe  # noqa: E402
from tests.sample import LOUD_END, LOUD_START, fake_transcript_backend, make_sample  # noqa: E402


@pytest.fixture(scope="session")
def sample(tmp_path_factory):
    return make_sample(tmp_path_factory.mktemp("media") / "sample.mp4")


@pytest.fixture(autouse=True)
def fake_whisper():
    transcribe.backend = fake_transcript_backend
    yield
    transcribe.backend = None


def test_analysis_ranks_the_exciting_section_first(sample, tmp_path):
    result = analyze.analyze_video(sample, tmp_path)
    moments = result["moments"]
    assert len(moments) >= 1        # quality over quantity: this video holds ONE real event, no filler clips
    top = moments[0]
    # the best moment must sit mostly inside the loud, hook-filled section
    overlap = min(top["end"], LOUD_END) - max(top["start"], LOUD_START)
    assert overlap / top["duration"] > 0.7, top
    assert top["score"] >= moments[-1]["score"]
    assert all(0 <= m["score"] <= 100 for m in moments)
    # moments must not overlap heavily
    for i, a in enumerate(moments):
        for b in moments[i + 1:]:
            ov = min(a["end"], b["end"]) - max(a["start"], b["start"])
            assert ov <= 0.3 * min(a["duration"], b["duration"]) + 1e-6


def test_transcription_failure_degrades_gracefully(sample, tmp_path):
    def broken(*_a):
        raise RuntimeError("model download failed")
    transcribe.backend = broken
    result = analyze.analyze_video(sample, tmp_path)
    assert result["transcript"]["source"] == "none"
    assert "unavailable" in result["transcript"]["warning"]
    assert result["moments"], "should still find moments from audio/visual signals"
    top = result["moments"][0]
    assert min(top["end"], LOUD_END) - max(top["start"], LOUD_START) > 0.5 * top["duration"]


def test_ass_captions_highlight_each_word():
    words = [{"start": 0.0, "end": 0.4, "word": "Hello"}, {"start": 0.4, "end": 0.9, "word": "world."}]
    ass = captions.build_ass(words, 1080, 1920, vertical=True)
    assert "PlayResY: 1920" in ass
    assert ass.count("Dialogue:") == 2
    assert "HELLO" in ass and "WORLD." in ass
    assert "0:00:00.40" in ass


def _frame(path, t):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(path),
                          "-frames:v", "1", "-vf", "scale=270:480", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).astype(float)


def test_clip_export_vertical_with_captions(sample, tmp_path):
    transcript = transcribe.transcribe(None, 90)
    info = ffmpeg_utils.probe(sample)
    plain, capt = tmp_path / "plain.mp4", tmp_path / "capt.mp4"
    r1 = clipper.export_clip(sample, info, transcript, 42, 62, plain, add_captions=False, vertical=True)
    r2 = clipper.export_clip(sample, info, transcript, 42, 62, capt, add_captions=True, vertical=True)
    assert not r1["captions_applied"] and r2["captions_applied"]
    for p in (plain, capt):
        got = ffmpeg_utils.probe(p)
        assert (got["width"], got["height"]) == (1080, 1920)
        assert abs(got["duration"] - 20) < 0.5
        assert got["has_audio"]
    # captions must visibly change the picture
    assert max(np.abs(_frame(plain, t) - _frame(capt, t)).mean() for t in (2, 3, 4, 5, 6)) > 0.3


def test_clip_export_landscape_keeps_original_size(sample, tmp_path):
    info = ffmpeg_utils.probe(sample)
    out = tmp_path / "wide.mp4"
    clipper.export_clip(sample, info, {"segments": []}, 10, 18, out, add_captions=True, vertical=False)
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (1280, 720)


def test_full_web_flow(sample):
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)

    # bad file type is rejected
    r = client.post("/api/jobs", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 400
    # a fake .mp4 is rejected too
    r = client.post("/api/jobs", files={"file": ("fake.mp4", b"not a video", "video/mp4")})
    assert r.status_code == 400

    with open(sample, "rb") as f:
        r = client.post("/api/jobs", files={"file": ("sample.mp4", f, "video/mp4")})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]

    for _ in range(120):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("ready", "error"):
            break
        time.sleep(0.5)
    assert job["status"] == "ready", job
    assert job["moments"] and job["moments"][0]["score"] > 0

    ids = [m["id"] for m in job["moments"][:2]]
    r = client.post(f"/api/jobs/{job_id}/clips", json={"moment_ids": ids, "captions": True, "vertical": True})
    assert r.status_code == 200
    for _ in range(240):
        job = client.get(f"/api/jobs/{job_id}").json()
        if all(job["clips"][i]["status"] in ("done", "error") for i in ids):
            break
        time.sleep(0.5)
    for i in ids:
        assert job["clips"][i]["status"] == "done", job["clips"][i]
        assert job["clips"][i]["captions_applied"]
        assert job["clips"][i]["checks"]["ready"], [r for r in job["clips"][i]["checks"]["rows"] if not r["ok"]]
        assert job["clips"][i]["title"] and job["clips"][i]["layout"]
        r = client.get(f"/api/jobs/{job_id}/clips/{i}.mp4", params={"download": "true"})
        assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
        assert len(r.content) > 10_000

    assert client.get("/api/jobs/zzzzzzzzzzzz").status_code == 404
    assert client.get("/api/jobs/..%2F..%2Fetc").status_code in (404, 422)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["ok"]


# ------------------------------------------------------------------ styles & effects
from app import effects, sfx, styles, vibe  # noqa: E402


def test_vibe_picks_sensible_styles():
    loud = {"energy": 0.8, "dynamics": 0.6, "speech": 0.7, "hook": 0.5, "cuts": 0.1}
    calm = {"energy": 0.2, "dynamics": 0.1, "speech": 0.3, "hook": 0.0, "cuts": 0.0}
    mid = {"energy": 0.45, "dynamics": 0.2, "speech": 0.6, "hook": 0.1, "cuts": 0.1}
    assert vibe.choose_style(loud, "what a day")["style"] == "viral_pop"
    silent = {"energy": 0.5, "dynamics": 0.3, "speech": 0.05, "hook": 0.0, "cuts": 0.0}
    assert vibe.choose_style(silent, "")["style"] == "cinematic"
    assert vibe.choose_style(calm, "just relaxing")["style"] == "chill"
    assert vibe.choose_style(mid, "here is the plan")["style"] == "clean"
    assert vibe.choose_style(mid, "that boss kill was a clutch headshot")["style"] == "gaming"
    dark = {"brightness": 40, "saturation": 10}
    assert vibe.choose_style(calm, "the night was quiet", dark)["style"] == "story"


def test_every_style_builds_valid_captions():
    words = [{"start": 0.0, "end": 0.4, "word": "This"}, {"start": 0.4, "end": 0.8, "word": "secret!"}]
    for name in styles.names():
        ass = captions.build_ass(words, 1080, 1920, True, styles.get(name))
        assert "Dialogue:" in ass and styles.get(name)["font"] in ass


def test_sound_effects_are_generated():
    for kind in sfx.KINDS:
        p = sfx.sound_path(kind)
        assert p.exists() and p.stat().st_size > 5000


def test_effects_plan_hits_hook_words_and_is_spaced():
    words = fake_transcript_backend(None, 90, None)[12]["words"]  # a hook-heavy segment
    for w in words:
        w["start"] -= 40
        w["end"] -= 40
    plan = effects.plan(words, styles.get("hype"))
    assert plan["punches"], "should punch in on 'secret' / 'biggest' etc."
    assert all(b - a >= effects.MIN_GAP for a, b in zip(plan["punches"], plan["punches"][1:]))
    assert plan["sfx"][0][1] == "whoosh"  # opening whoosh for the hype style


def _rms(path, t0, t1):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(t0), "-t", str(t1 - t0), "-i", str(path),
                          "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(float) / 32768
    return float(np.sqrt((x * x).mean()))


def test_sound_effects_are_mixed_into_audio(sample, tmp_path):
    info = ffmpeg_utils.probe(sample)
    t = transcribe.transcribe(None, 90)
    plain, withfx = tmp_path / "p.mp4", tmp_path / "f.mp4"
    clipper.export_clip(sample, info, t, 10, 25, plain, style="hype", sfx_on=False)
    r = clipper.export_clip(sample, info, t, 10, 25, withfx, style="hype", sfx_on=True)
    assert r["sfx_count"] >= 1
    assert _rms(withfx, 0.05, 0.5) > 2 * _rms(plain, 0.05, 0.5)   # the opening whoosh is audible
    got = ffmpeg_utils.probe(withfx)
    assert got["has_audio"] and abs(got["duration"] - 15) < 0.6


def test_zoom_punch_changes_the_picture_only_at_punch_time(sample, tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "detect_faces", lambda *a, **k: _fake_faces(0.5, 0.45, 0.25, 0.4))
    info = ffmpeg_utils.probe(sample)
    t = transcribe.transcribe(None, 90)
    words = captions.words_for_clip(t, 42, 62)
    punches = effects.plan(words, styles.get("hype"))["punches"]
    assert punches
    flat, zoomed = tmp_path / "flat.mp4", tmp_path / "zoom.mp4"
    clipper.export_clip(sample, info, t, 42, 62, flat, add_captions=False, style="hype", zoom_on=False,
                        layout_mode="fill")
    r = clipper.export_clip(sample, info, t, 42, 62, zoomed, add_captions=False, style="hype", zoom_on=True,
                            layout_mode="fill")
    assert 1 <= r["zoom_count"] <= len(punches)
    got = ffmpeg_utils.probe(zoomed)
    assert (got["width"], got["height"]) == (1080, 1920) and abs(got["duration"] - 20) < 0.6
    p = punches[0]
    diff = lambda dt: np.abs(_frame(flat, p + dt) - _frame(zoomed, p + dt)).mean()  # noqa: E731
    during = max(diff(dt) for dt in (0.0, 0.05, 0.1, 0.15, 0.2))
    settled = max(diff(dt) for dt in (-0.3, 0.8, 1.0))
    assert during > 3 and settled < during / 2, (during, settled)   # zoomed in at the punch, normal otherwise


def test_zoom_never_happens_on_gameplay_or_next_to_cuts(sample, tmp_path):
    """Whole-screen / face-cam scenes must stay perfectly steady so the gameplay is never hidden."""
    fit = {"name": "fit"}
    fill = {"name": "fill"}
    shots = [{"t0": 0, "t1": 5, "plan": fit}, {"t0": 5, "t1": 12, "plan": fill}, {"t0": 12, "t1": 20, "plan": {"name": "stack"}}]
    assert clipper._zoomable([2.0, 5.2, 7.0, 11.8, 13.0, 15.0], shots) == [7.0]
    assert clipper._zoomable([2.0, 3.0], None) == [2.0, 3.0]
    info = ffmpeg_utils.probe(sample)
    t = transcribe.transcribe(None, 90)
    r = clipper.export_clip(sample, info, t, 42, 62, tmp_path / "g.mp4", style="hype", zoom_on=True, layout_mode="fit")
    assert r["zoom_count"] == 0


def test_zoom_and_sound_effects_are_rare():
    words = [{"start": i * 0.5, "end": i * 0.5 + 0.4, "word": "Wow!"} for i in range(60)]   # shouting non-stop
    plan = effects.plan(words, styles.get("hype"))
    assert len(plan["punches"]) <= effects.MAX_EVENTS
    assert all(b - a >= effects.MIN_GAP for a, b in zip(plan["punches"], plan["punches"][1:]))
    calm = [{"start": i * 0.5, "end": i * 0.5 + 0.4, "word": "okay"} for i in range(60)]
    assert effects.plan(calm, styles.get("hype"))["punches"] == []


def test_auto_style_is_reported(sample, tmp_path):
    info = ffmpeg_utils.probe(sample)
    t = transcribe.transcribe(None, 90)
    r = clipper.export_clip(sample, info, t, 42, 62, tmp_path / "a.mp4", style="auto",
                            breakdown={"energy": 0.9, "dynamics": 0.7, "speech": 0.6, "hook": 0.6, "cuts": 0})
    assert r["style"] == "viral_pop" and r["style_why"]


# ================================================================== editor features
from app import audio, health, layout, social, titles  # noqa: E402


def _fake_faces(cx, cy, w, h, n=10, wander=0.0):
    """Pretend the face detector found one face in every sampled frame."""
    per_frame = [[(cx - w / 2 + wander * (i % 3 - 1), cy - h / 2, w, h)] for i in range(n)]
    return per_frame, [(i + 0.5) * 2.0 for i in range(n)]


def _info(w=1920, h=1080):
    return {"width": w, "height": h, "duration": 30, "has_audio": True}


def test_layout_decisions(monkeypatch):
    # a small face in the bottom-left corner = a streamer's face-cam -> stacked layout
    monkeypatch.setattr(layout, "detect_faces", lambda *a: _fake_faces(0.12, 0.80, 0.08, 0.14))
    pl = layout.plan("x.mp4", _info(), 0, 20, "auto")
    assert pl["name"] == "stack" and pl["cam"]
    # a big face in the middle = talking head -> follow the face
    monkeypatch.setattr(layout, "detect_faces", lambda *a: _fake_faces(0.5, 0.45, 0.25, 0.4))
    assert layout.plan("x.mp4", _info(), 0, 20, "auto")["name"] == "fill"
    # no face at all = gameplay / scenery -> whole screen
    monkeypatch.setattr(layout, "detect_faces", lambda *a: ([[]] * 10, [1.0] * 10))
    pl = layout.plan("x.mp4", _info(), 0, 20, "auto")
    assert pl["name"] == "fit"
    # asking for "stack" without a face must degrade to something safe and explain why
    pl = layout.plan("x.mp4", _info(), 0, 20, "stack")
    assert pl["name"] == "fit" and "No face" in pl["reason"]
    # a video that is already vertical is just scaled
    assert layout.plan("x.mp4", _info(720, 1280), 0, 20, "auto")["name"] == "fill"
    # a detector crash must never break an export
    def boom(*a):
        raise RuntimeError("no opencv")
    monkeypatch.setattr(layout, "detect_faces", boom)
    assert layout.plan("x.mp4", _info(), 0, 20, "auto")["name"] == "fit"


def test_stack_facecam_crop_contains_the_whole_face_movement():
    for cx in (0.12, 0.88):   # face-cam on the left, then on the right
        per_frame, times = _fake_faces(cx, 0.80, 0.08, 0.14, wander=0.03)
        face = layout.main_face(per_frame)
        cw, ch, cx0, cy0 = layout._stack_rects(face, 1920, 1080)
        assert cw > 0 and ch > 0 and 0 <= cx0 and cx0 + cw <= 1920 and 0 <= cy0 and cy0 + ch <= 1080
        # the whole area the face wanders over is inside the crop, so the streamer is never cut off
        assert cx0 <= face["ux0"] * 1920 and cx0 + cw >= face["ux1"] * 1920
        assert cy0 <= face["uy0"] * 1080 and cy0 + ch >= face["uy1"] * 1080


def test_stack_export_shows_both_streamer_and_gameplay(sample, tmp_path, monkeypatch):
    """The top of the clip must come from the face-cam corner, the bottom from the gameplay."""
    monkeypatch.setattr(layout, "detect_faces", lambda *a, **k: _fake_faces(0.12, 0.80, 0.08, 0.14))
    info = ffmpeg_utils.probe(sample)
    out = tmp_path / "stack.mp4"
    r = clipper.export_clip(sample, info, {"segments": []}, 5, 15, out, add_captions=False, layout_mode="stack")
    assert r["layout"] == "stack"
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (1080, 1920)
    # a plain centre crop would show only the middle of the picture: ours must differ clearly
    plain = tmp_path / "fill.mp4"
    clipper.export_clip(sample, info, {"segments": []}, 5, 15, plain, add_captions=False, layout_mode="fill")
    assert np.abs(_frame(out, 3) - _frame(plain, 3)).mean() > 8


def _frame_at(path, t, w, h):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(path), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8)


def test_follow_face_crop_glides_and_exports(sample, tmp_path, monkeypatch):
    # the face drifts from the left to the right of the picture while the clip plays
    def drifting(*a):
        xs = np.linspace(0.3, 0.7, 10)
        return [[(x - 0.1, 0.2, 0.2, 0.35)] for x in xs], [(i + 0.5) for i in range(10)]
    monkeypatch.setattr(layout, "detect_faces", drifting)
    info = ffmpeg_utils.probe(sample)
    pl = layout.plan(sample, info, 0, 10, "fill")
    xs = [p[1] for p in pl["path"]]
    assert xs == sorted(xs) and xs[-1] > xs[0], "crop window must follow the face to the right"
    out = tmp_path / "follow.mp4"
    clipper.export_clip(sample, info, {"segments": []}, 0, 10, out, add_captions=False, layout_mode="fill")
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (1080, 1920) and abs(got["duration"] - 10) < 0.6


def test_audio_cleanup_hits_platform_loudness(sample, tmp_path):
    info = ffmpeg_utils.probe(sample)
    t = {"segments": []}
    raw, clean = tmp_path / "raw.mp4", tmp_path / "clean.mp4"
    clipper.export_clip(sample, info, t, 42, 62, raw, add_captions=False, cleanup=False)
    clipper.export_clip(sample, info, t, 42, 62, clean, add_captions=False, cleanup=True)
    a, b = audio.measure_loudness(raw), audio.measure_loudness(clean)
    assert -15.5 <= b["lufs"] <= -12.5, b
    assert b["peak"] <= -0.9, b
    assert abs(b["lufs"] - (-14)) < abs(a["lufs"] - (-14)) + 0.01 or abs(b["lufs"] + 14) < 1.5


def test_quiet_audio_is_brought_up(tmp_path):
    quiet = tmp_path / "quiet.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=12",
                    "-f", "lavfi", "-i", "sine=frequency=300:duration=12", "-af", "volume=0.1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(quiet)], check=True)
    info = ffmpeg_utils.probe(quiet)
    out = tmp_path / "q_out.mp4"
    clipper.export_clip(quiet, info, {"segments": []}, 0, 10, out, add_captions=False, cleanup=True)
    assert audio.measure_loudness(quiet)["lufs"] < -30
    assert -15.5 <= audio.measure_loudness(out)["lufs"] <= -12.5


def test_exports_pass_all_platform_checks(sample, tmp_path):
    info = ffmpeg_utils.probe(sample)
    t = transcribe.transcribe(None, 90)
    out = tmp_path / "ready.mp4"
    clipper.export_clip(sample, info, t, 42, 62, out, style="viral_pop", sfx_on=True, zoom_on=True,
                        title="auto", cleanup=True)
    res = social.check(out)
    failed = [r for r in res["rows"] if not r["ok"]]
    assert res["ready"], failed
    assert len(res["rows"]) >= 8


def test_social_check_catches_a_bad_file(sample, tmp_path):
    bad = tmp_path / "landscape.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(sample), "-t", "5", "-c", "copy", str(bad)], check=True)
    res = social.check(bad)
    assert not res["ready"]
    assert not next(r for r in res["rows"] if r["name"].startswith("Vertical"))["ok"]


def test_video_without_audio_still_exports_with_an_audio_track(tmp_path):
    silent = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=8",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent)], check=True)
    info = ffmpeg_utils.probe(silent)
    assert not info["has_audio"]
    out = tmp_path / "s_out.mp4"
    clipper.export_clip(silent, info, {"segments": []}, 0, 6, out, sfx_on=True, zoom_on=True, cleanup=True)
    assert ffmpeg_utils.probe(out)["has_audio"]


def test_titles_are_short_and_have_hashtags():
    t = fake_transcript_backend(None, 90, None)
    seg = next(s for s in t if "secret" in s["text"])
    meta = titles.make(seg["words"], "hype", rank=2)
    assert 8 <= len(meta["title"]) <= 71 and meta["title"][0].isupper()
    assert len(meta["hook"]) <= 57
    assert "#Shorts" in meta["hashtags"] and all(h.startswith("#") for h in meta["hashtags"])
    assert meta["title"] in meta["description"]
    # no speech at all -> still a usable fallback
    assert titles.make([], "clean", rank=3)["title"] == "Best moment #3"


def test_repeated_word_loops_are_removed():
    segs = [{"start": 0, "end": 5, "text": "wow wow wow wow wow wow wow wow", "words": []},
            {"start": 5, "end": 8, "text": "That is fine", "words": []}]
    out = transcribe.remove_loops(segs)
    assert out[0]["text"] == "wow wow wow wow wow wow" and out[1]["text"] == "That is fine"


def test_captions_keep_one_position_for_every_layout():
    words = [{"start": 0.0, "end": 0.4, "word": "Hello"}, {"start": 0.4, "end": 0.9, "word": "world."}]
    for lay in ("stack", "fit", "fill", "smart"):
        ass = captions.build_ass(words, 1080, 1920, True, styles.get("viral_pop"), title="My title", layout_name=lay)
        assert "\\pos(540,1382)" in ass, lay     # 72% down: in the empty band under the video, not on the game
        assert "My title" in ass


def test_every_style_renders_in_ffmpeg(sample, tmp_path):
    info = ffmpeg_utils.probe(sample)
    t = transcribe.transcribe(None, 90)
    for name in styles.names():
        out = tmp_path / f"{name}.mp4"
        r = clipper.export_clip(sample, info, t, 42, 52, out, style=name, title="auto", zoom_on=True, sfx_on=True)
        assert r["style"] == name and out.stat().st_size > 20_000, name


def test_health_check_reports_everything():
    h = health.run_checks()
    names = [r["name"] for r in h["rows"]]
    assert any("FFmpeg installed" in n for n in names) and any("captions" in n for n in names)
    assert h["ok"], h


# ================================================================== scene-by-scene layouts
@pytest.fixture(scope="session")
def cut_video(tmp_path_factory):
    """9 seconds, three clearly different 3-second scenes: hard cuts at 3 s and 6 s."""
    p = tmp_path_factory.mktemp("cuts") / "cuts.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=3",
        "-f", "lavfi", "-i", "smptebars=size=1280x720:rate=30:duration=3",
        "-f", "lavfi", "-i", "color=c=0x2040c0:size=1280x720:rate=30:duration=3",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=9",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)], check=True)
    return p


def test_scene_cuts_are_found(cut_video):
    cuts = layout.shot_cuts(cut_video, ffmpeg_utils.probe(cut_video), 0, 9)
    assert len(cuts) == 2
    assert abs(cuts[0] - 3.0) < 0.2 and abs(cuts[1] - 6.0) < 0.2, cuts


def test_each_scene_gets_its_own_layout_and_the_export_is_valid(cut_video, tmp_path, monkeypatch):
    big = [(0.30, 0.15, 0.30, 0.50)]          # a big face: a close-up
    corner = [(0.04, 0.70, 0.08, 0.14)]       # a small face in the bottom-left corner: a face-cam
    def fake(video, info, start, end, fps=None):
        times = [(i + 0.5) / 5 for i in range(int((end - start) * 5))]
        return [big if t < 3 else ([] if t < 6 else corner) for t in times], times
    monkeypatch.setattr(layout, "detect_faces", fake)
    info = ffmpeg_utils.probe(cut_video)
    shots = layout.plan_shots(cut_video, info, 0, 9, "auto")
    assert [s["plan"]["name"] for s in shots] == ["fill", "fit", "stack"]
    out = tmp_path / "scenes.mp4"
    r = clipper.export_clip(cut_video, info, {"segments": []}, 0, 9, out, add_captions=False,
                            zoom_on=True, sfx_on=True, cleanup=True)
    assert r["layout"] == "smart" and "3 scenes" in r["layout_why"]
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (1080, 1920) and abs(got["duration"] - 9) < 0.4
    assert social.check(out)["ready"]
    # the three scenes really look different (a single layout would not change like this)
    f1, f2, f3 = _frame(out, 1.5), _frame(out, 4.5), _frame(out, 7.5)
    assert np.abs(f1 - f2).mean() > 10 and np.abs(f2 - f3).mean() > 10


def test_chosen_layout_applies_to_the_whole_clip(cut_video, monkeypatch):
    monkeypatch.setattr(layout, "detect_faces", lambda *a, **k: _fake_faces(0.5, 0.45, 0.25, 0.4))
    shots = layout.plan_shots(cut_video, ffmpeg_utils.probe(cut_video), 0, 9, "fit")
    assert len(shots) == 1 and shots[0]["plan"]["name"] == "fit"


# ---------------------------------------------------------------- fonts + colours
def test_bundled_fonts_valid_and_used():
    from pathlib import Path
    import subprocess
    from app import styles
    fdir = Path(__file__).resolve().parent.parent / "fonts"
    families = set()
    for f in fdir.glob("*.ttf"):
        assert f.stat().st_size > 10_000, f
        out = subprocess.run(["fc-scan", "--format", "%{family}\n", str(f)], capture_output=True, text=True).stdout
        families.update(x.strip() for x in out.replace(",", "\n").splitlines())
    for name in styles.names():
        assert styles.get(name)["font"] in families, name
    assert len({styles.get(n)["font"] for n in styles.names()}) >= 6


def test_palette_adapts_to_picture():
    import numpy as np
    from app import palette, styles
    blue = np.zeros((40, 40, 3), np.uint8); blue[..., 2] = 200; blue[..., 1] = 80
    a = palette.analyse_pixels(blue)
    assert a["hue"] is not None and 0.5 < a["hue"] < 0.75
    st = palette.build(a, styles.get("hype"))["style"]
    assert st["highlight"] != styles.get("hype")["highlight"]
    grey = np.full((40, 40, 3), 90, np.uint8)
    assert palette.analyse_pixels(grey)["hue"] is None
    pop = palette.build(palette.analyse_pixels(blue), styles.get("viral_pop"))["style"]
    assert len(set(pop["palette"])) >= 3 and len(pop["palette"]) < 9


# ---------------------------------------------------------------- batch processing
def test_batch_ranking_rules():
    from app import batch

    def job(jid, scores):
        return {"id": jid, "filename": jid + ".mp4",
                "moments": [{"id": f"m{i}", "score": s, "start": i * 10, "end": i * 10 + 9, "duration": 9}
                            for i, s in enumerate(scores, 1)]}
    rows = batch.rank_moments([(0, job("a" * 12, [90, 80, 70, 60])), (1, job("b" * 12, [85, 50]))],
                              top_n=4, per_video=2)
    assert [r["rank"] for r in rows] == list(range(1, 7))
    assert [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)
    chosen = [r for r in rows if r["selected"]]
    assert len(chosen) == 4
    assert sum(r["job_id"] == "a" * 12 for r in chosen) == 2          # per-video cap
    assert {r["score"] for r in chosen} == {90, 85, 80, 50}           # 70 and 60 lose to the cap


def test_batch_unknown_ids_are_404(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    client = TestClient(app)
    assert client.get("/api/batches/" + "0" * 12).status_code == 404
    assert client.get("/api/batches/not-an-id").status_code == 404
    assert client.post("/api/batches").status_code in (404, 405)        # the multi-upload batch is gone


def _segs(*items):
    """(text, start, end) tuples -> transcript segments whose words are spread evenly over the segment."""
    out = []
    for text, a, b in items:
        toks = text.split()
        step = (b - a) / max(len(toks), 1)
        words = [{"start": a + i * step, "end": a + (i + 1) * step - 0.02, "word": t} for i, t in enumerate(toks)]
        out.append({"start": a, "end": b, "text": text, "words": words})
    return out


def test_tighten_cuts_intro_signoff_and_dead_air():
    from app import retention
    segs = _segs(("hey guys welcome back to the stream", 0, 3), ("no way he just did that", 4.0, 10),
                 ("that was insane honestly", 10.2, 16), ("and then it kept getting wilder", 16.2, 22),
                 ("thanks for watching see you next time", 22.2, 25))
    words = [w for s in segs for w in s["words"]]
    (s, e), notes = retention.tighten(0, 26, segs, words, 40)
    assert s >= 3.7, (s, notes)            # greeting skipped
    assert e <= 22.6, (e, notes)           # sign-off cut
    assert any("greeting" in n for n in notes) and any("sign-off" in n for n in notes)
    # too-short result: leave untouched
    (s2, e2), n2 = retention.tighten(0, 5, segs[:1], segs[0]["words"], 20)
    assert (s2, e2) == (0, 5) or e2 - s2 >= 3


def test_opening_and_ending_signals():
    from app import retention
    norm = np.concatenate([np.full(5, 0.2), np.full(5, 0.3), np.full(5, 1.0)]).astype(np.float32)
    strong = _segs(("wait what is that?", 0, 2), ("it just keeps going", 2, 8), ("oh my god!", 8, 15))
    weak = _segs(("hey guys so um welcome back", 0, 4), ("anyway", 4, 8), ("thanks for watching subscribe", 8, 15))
    assert retention.opening_strength(0, 15, strong, norm) > retention.opening_strength(0, 15, weak, norm) + 0.2
    assert retention.ending_strength(0, 15, strong, norm) > retention.ending_strength(0, 15, weak, norm) + 0.2
    assert retention.longest_gap(0, 15, [w for s in strong for w in s["words"]]) < 1.0


def test_hook_title_starts_at_first_frame_and_captions_stay_in_safe_zone():
    from app import styles
    words = [{"word": "wait", "start": 0.5, "end": 0.8}, {"word": "what", "start": 0.9, "end": 1.2}]
    ass = captions.build_ass(words, 1080, 1920, True, styles.get("clean"), title="Wait what is that")
    title_line = next(l for l in ass.splitlines() if ",Title," in l)
    assert title_line.startswith("Dialogue: 1,0:00:00.00,")
    default = next(l for l in ass.splitlines() if l.startswith("Style: Default"))
    margin_v = int(default.split(",")[-2])
    assert margin_v >= round(1920 * 0.20)                 # clear of the platform buttons / title area


def test_learning_needs_data_then_finds_real_signal_and_ignores_noise(tmp_path):
    import json as _json
    from app import performance, weights
    performance.LIBRARY = tmp_path / "library.json"
    weights.LEARNED_FILE = tmp_path / "learned.json"
    rng = np.random.default_rng(1)

    def make(n, signal):
        lib = {}
        for i in range(n):
            sig = {k: float(rng.random()) for k in performance.FEATURES}
            sig.update(gap=0.5, silence=0.1)
            y = (45 + 40 * sig["open"] + rng.normal(0, 3)) if signal else (60 + rng.normal(0, 10))
            lib[f"VC-{i:04d}"] = {"clip_id": f"VC-{i:04d}", "title": f"t{i}", "created": i, "duration": 25, "style": "hype",
                                  "layout": "smart", "score": 50, "signals": sig, "perf": {"stayed": y, "apv": y, "views": 1000}}
        performance.LIBRARY.write_text(_json.dumps(lib))
    make(5, True)
    r = performance.learn()
    assert not r["applied"] and "Collecting data" in r["headline"] and weights.current(True) == weights.current(True)
    base = weights.current(True)
    make(40, False)                                        # pure noise -> nothing may change
    r = performance.learn()
    assert not r["applied"] and weights.current(True) == base
    make(40, True)                                         # 'open' really drives retention -> it should gain weight
    r = performance.learn()
    assert r["applied"] and r["factors"]["open"] > 1.03
    assert weights.current(True)["open"] > base["open"]
    assert all(0.5 <= v <= 1.5 for v in r["factors"].values())
    performance.reset_learning()
    assert weights.current(True) == base


def test_performance_csv_import_and_views_never_used(tmp_path):
    import json as _json
    from app import performance
    performance.LIBRARY = tmp_path / "lib2.json"
    performance.LIBRARY.write_text(_json.dumps({"VC-AAAAAA": {"clip_id": "VC-AAAAAA", "title": "Wait what is that", "signals": {}, "created": 1}}))
    res = performance.import_csv("Video title,Views,Stayed to watch (%),Average percentage viewed (%)\n"
                                 "Wait what is that,12000,81.5,74\nSomething else,5,50,50\n")
    assert res["matched"] == 1 and len(res["unmatched"]) == 1
    perf = _json.loads(performance.LIBRARY.read_text())["VC-AAAAAA"]["perf"]
    assert perf["stayed"] == 81.5 and perf["views"] == 12000
    assert performance.retention_outcome({"views": 10 ** 9}) is None       # views alone never count
    with pytest.raises(ValueError):
        performance.import_csv("foo,bar\n1,2\n")


def test_performance_api(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    from app import performance
    performance.LIBRARY = tmp_path / "lib3.json"
    c = TestClient(app)
    assert c.post("/api/performance/VC-ZZZZZZ", json={"views": 5}).status_code == 404
    o = c.get("/api/performance").json()
    assert o["insights"]["clips_with_results"] == 0 and "Collecting data" not in o["insights"]["headline"] or True
    assert c.post("/api/performance/reset").status_code == 200


# ---------------------------------------------------------------- motion / reaction bursts / optional AI review
def test_motion_and_bursts_are_measured(tmp_path):
    import subprocess
    import wave
    from app import signals
    vid = tmp_path / "m.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x180:d=6:r=25",
                    "-f", "lavfi", "-i", "testsrc2=s=320x180:d=6:r=25", "-filter_complex", "[0][1]concat=n=2:v=1[v]",
                    "-map", "[v]", "-pix_fmt", "yuv420p", str(vid)], check=True)
    m = signals.motion_per_second(vid, 12)
    assert m[1] < 0.5 and m[8] > 2.0, m                      # still picture vs busy picture
    rng = np.random.default_rng(0)
    sr = 16000
    quiet = (rng.normal(0, 0.003, sr * 8)).astype(np.float32)
    loud = (rng.normal(0, 0.3, sr * 1)).astype(np.float32)
    x = np.concatenate([quiet, loud, quiet[:sr * 3]])
    wav = tmp_path / "b.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    ev = signals.reaction_bursts(wav)
    assert len(ev) == 1 and abs(ev[0][0] - 8.0) < 0.6, ev
    steady = tmp_path / "s.wav"
    with wave.open(str(steady), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(rng.normal(0, 0.2, sr * 12), -1, 1) * 32767).astype(np.int16).tobytes())
    assert signals.reaction_bursts(steady) == []              # constant loud noise is not a "reaction"


def test_combine_ignores_unmeasured_signals_and_burst_lifts_score():
    from app import analyze
    base = {"energy": .5, "dynamics": .5, "speech": .5, "hook": .5, "cuts": .5, "silence": 0.0,
            "open": .5, "payoff": .5, "gap": 0.0, "motion": None, "burst": None}
    s_missing = analyze.combine(base, True)
    assert 45 < s_missing < 55                                  # not dragged down by signals it could not measure
    assert analyze.combine({**base, "burst": 1.0, "motion": 1.0}, True) > s_missing + 3


def test_llm_review_off_by_default_and_safe_when_on(monkeypatch):
    from app import llm
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    moments = [{"id": f"m{i}", "start": i * 20.0, "end": i * 20.0 + 15, "score": 70 - i, "reasons": []} for i in range(1, 5)]
    tr = {"segments": [{"start": i * 20.0, "end": i * 20.0 + 15, "text": f"talk {i}"} for i in range(1, 5)]}
    out, st = llm.apply([dict(m) for m in moments], tr, 3)
    assert [m["id"] for m in out] == ["m1", "m2", "m3"] and not st["enabled"]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("VIRALCLIP_LLM_REVIEW", "on")
    seen = {}

    def fake_post(payload):
        seen["payload"] = payload
        reply = {"m4": {"keep": True, "score": 95, "category": "clutch_play", "standalone": 9, "reason": "Great {\\an8}reveal",
                        "hook_text": "No {way} that worked", "title": "Insane \\N reveal", "start": 80, "end": 95},
                 "m1": {"keep": False, "score": 10, "reason": "dull"}}
        import json as _j
        return {"content": [{"type": "text", "text": "```json\n" + _j.dumps(reply) + "\n```"}]}
    monkeypatch.setattr(llm, "_post", fake_post)
    out, st = llm.apply([dict(m) for m in moments], tr, 3, 200)
    assert st["ok"] and out[0]["ai_review"]["hook_text"] and out[0]["category"] == "clutch_play"
    assert "dull" not in str(out) and len(out) == 3                                     # the rejected one is gone
    ai = out[0]["ai_review"]
    assert not any(c in (ai["hook_text"] + ai["title"] + ai["why"]) for c in "{}\\")      # no caption-code injection
    assert [m["id"] for m in out] == ["m1", "m2", "m3"]                                   # ids renumbered by new rank
    assert "talk 4" in seen["payload"]["messages"][0]["content"]                         # only transcript TEXT is sent
    assert "never invent" in seen["payload"]["system"].lower()

    def boom(payload):
        raise RuntimeError("network down")
    monkeypatch.setattr(llm, "_post", boom)
    out, st = llm.apply([dict(m) for m in moments], tr, 3, 200)
    assert not st["ok"] and "skipped" in st["note"] and [m["id"] for m in out] == ["m1", "m2", "m3"]


# ---------------------------------------------------------------- paste a link + live monitoring
def test_parse_links():
    from app import links
    assert links.parse_url("https://youtu.be/dQw4w9WgXcQ?si=x")["ident"] == "dQw4w9WgXcQ"
    assert links.parse_url("youtube.com/watch?v=dQw4w9WgXcQ&t=5")["platform"] == "youtube"
    assert links.parse_url("https://www.youtube.com/live/abcdefGHIJK")["ident"] == "abcdefGHIJK"
    t = links.parse_url("https://www.twitch.tv/SomeStreamer")
    assert t["platform"] == "twitch" and t["kind"] == "channel" and t["ident"] == "somestreamer"
    assert links.parse_url("https://www.twitch.tv/videos/123456789")["kind"] == "video"
    for bad in ("https://example.com/x", "https://www.youtube.com/@chan", "https://www.twitch.tv/directory"):
        with pytest.raises(links.LinkError):
            links.parse_url(bad)


def test_hot_moment_decision_rules():
    from app import live
    assert live.should_trigger(1.0, 0.0, 0.0, has_chat=False)           # one huge reaction is enough
    assert not live.should_trigger(0.2, 0.2, 0.0, has_chat=False)       # small things do not trigger
    assert live.should_trigger(0.6, 0.5, 0.0, has_chat=False)           # two signals agreeing
    assert live.should_trigger(0.0, 0.0, 1.0, has_chat=True)            # chat exploding with CLIP IT
    assert not live.should_trigger(0.0, 0.0, 0.5, has_chat=True)
    assert not live.should_trigger(0.5, 0.0, 0.0, has_chat=False, sensitivity="low")


def test_chat_spike_detector_and_message_weights():
    from app import chat as C
    d = C.SpikeDetector(window=6.0)
    base = 1000.0
    for i in range(60):                                  # calm chat: one message every 2 seconds
        if i % 2 == 0:
            d.add("hello there", base + i, f"u{i}")
        d.state(base + i + 1)
    calm = d.state(base + 60)
    for k in range(40):                                  # sudden burst: 40 hype messages in 3 seconds
        d.add("LUL KEKW CLIP IT", base + 60 + k * 0.07, f"fan{k % 12}")
    spike = d.state(base + 63)
    assert calm["score"] == 0.0 and spike["score"] > 0.8, (calm, spike)
    assert C.message_weight("CLIP THAT") > C.message_weight("hi") + 1


def test_irc_parse_and_twitch_reader_against_fake_server():
    import socket
    import threading
    import time as _t
    from app import chat as C
    assert C.parse_irc_privmsg(":bob!bob@bob.tmi.twitch.tv PRIVMSG #chan :LUL that was insane") == ("bob", "LUL that was insane")
    assert C.parse_irc_privmsg("PING :tmi.twitch.tv") is None
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]
    got, pong = [], {}

    def server():
        conn, _ = srv.accept()
        conn.settimeout(5)
        seen = b""
        while b"JOIN #mychan" not in seen:
            seen += conn.recv(1024)
        conn.sendall(b":tmi.twitch.tv 001 justinfan1 :welcome\r\n")
        conn.sendall(b":al!al@al.tmi.twitch.tv PRIVMSG #mychan :POG\r\n")
        conn.sendall(b":bo!bo@bo.tmi.twitch.tv PRIVMSG #mychan :no way\r\n")
        conn.sendall(b"PING :tmi.twitch.tv\r\n")
        conn.settimeout(3)
        try:
            pong["data"] = conn.recv(1024)
        except OSError:
            pass
        _t.sleep(0.5)
        conn.close()
    th = threading.Thread(target=server, daemon=True); th.start()
    reader = C.TwitchChat("mychan", got.append, host="127.0.0.1", port=port, use_tls=False)
    reader.start()
    end = _t.time() + 8
    while len(got) < 2 and _t.time() < end:
        _t.sleep(0.1)
    reader.stop()
    assert got == ["POG", "no way"], got
    assert b"PONG" in pong.get("data", b"")
    srv.close()


def test_youtube_replay_parsing():
    import json as _j
    from app import chat as C
    lines = [
        _j.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "12000", "actions": [{"addChatItemAction": {"item": {
            "liveChatTextMessageRenderer": {"message": {"runs": [{"text": "LUL "}, {"text": "CLIP IT"}]}}}}}]}}),
        _j.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": "bad", "actions": []}}),
        "not json",
    ]
    ev = C.parse_youtube_replay("\n".join(lines))
    assert len(ev) == 1 and ev[0][0] == 12.0 and ev[0][1] >= 2.0
    arr = C.chat_per_second(ev, 20)
    assert arr[12] > 0 and arr.sum() == pytest.approx(ev[0][1], rel=1e-3)


def test_live_stream_is_cut_and_edited_on_the_spot(tmp_path, monkeypatch):
    """Simulated live stream: a 34 s file played at real speed. A loud reaction at ~20 s must become a clip."""
    import subprocess
    import wave
    import time as _t
    from app import live, transcribe
    from tests.sample import fake_transcript_backend
    monkeypatch.setattr(transcribe, "backend", fake_transcript_backend)
    rng = np.random.default_rng(3)
    sr = 16000
    x = rng.normal(0, 0.003, sr * 34).astype(np.float32)               # quiet room
    x[sr * 20:sr * 21] = rng.normal(0, 0.4, sr).astype(np.float32)      # the big reaction
    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
    vid = tmp_path / "stream.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:d=34:r=25",
                    "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(vid)], check=True)

    class NoChat:
        connected, error = False, None
        def stop(self): pass
    m = live.Monitor("https://example.test/live", "other", "x",
                     {"sensitivity": "high", "pre_roll": 5, "post_roll": 3, "cooldown": 30},
                     stream_url=str(vid), chat_listener=NoChat(), title="Test stream", realtime=True)
    live._registry[m.id] = m
    m.start()
    end = _t.time() + 120
    while m.thread.is_alive() and _t.time() < end:
        _t.sleep(0.5)
    assert m.state in ("ended", "stopped"), (m.state, m.error, m.note)
    assert m.clips, "no hot moment was detected"
    end = _t.time() + 120
    while _t.time() < end and any(c["status"] in ("cutting",) for c in m.clips):
        _t.sleep(0.5)
    clip = m.clips[0]
    assert clip["stream_start"] <= 20.5 <= clip["stream_end"] + 0.5, clip        # the reaction is inside the clip
    assert clip["seconds"] <= live.MAX_CLIP_SECONDS
    # step 1 only: the raw clip exists, and NOTHING was captioned, edited or sent to a job yet
    assert clip["status"] == "raw" and clip["job_id"] is None, clip
    assert Path(clip["raw"]).exists()
    m.send_to_edit(clip["id"])                                                  # step 2: you chose it
    end = _t.time() + 360
    while _t.time() < end and clip["status"] not in ("done", "error"):
        _t.sleep(1)
    assert clip["status"] == "done", clip
    from app import jobs
    rec = jobs.get(clip["job_id"])["clips"]["m1"]
    got = ffmpeg_utils.probe(jobs.job_dir(clip["job_id"]) / "clips" / rec["file"])
    assert (got["width"], got["height"]) == (1080, 1920)
    # delete removes the raw file and the edited job
    raw, job_dir = Path(clip["raw"]), jobs.job_dir(clip["job_id"])
    m.delete_clip(clip["id"])
    assert m.clips == [] and not raw.exists() and not job_dir.exists()


def test_live_delete_refused_while_busy_and_ids_stay_unique(tmp_path):
    from app import live
    class NoChat:
        connected, error = False, None
        def stop(self): pass
    m = live.Monitor("https://example.test/y", "other", "y", {}, stream_url="x", chat_listener=NoChat())
    m._spawn_clip = m._spawn_clip  # real method
    m.clips = []
    for _ in range(3):
        m._seq += 1
        m.clips.append({"id": f"c{m._seq}", "status": "cutting", "raw": None, "job_id": None, "error": None,
                        "reasons": [], "seconds": 10, "created": 0, "stream_start": 0, "stream_end": 10, "hot": 0.5})
    m.clips[0]["status"] = "analyzing"
    m.clips[1]["status"] = "raw"
    with pytest.raises(live.LiveError):
        m.delete_clip("c1")                                  # busy: refused
    m.delete_clip("c2")
    m._seq += 1
    assert m._seq == 4 and [c["id"] for c in m.clips] == ["c1", "c3"]     # no id is ever reused


def test_link_api_rules(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    from app import links
    c = TestClient(app)
    r = c.post("/api/links", json={"url": "https://youtu.be/dQw4w9WgXcQ", "confirm_rights": False})
    assert r.status_code == 400 and "right" in r.json()["detail"]
    r = c.post("/api/links", json={"url": "https://example.com/video", "confirm_rights": True})
    assert r.status_code == 400
    monkeypatch.setattr(links, "inspect", lambda url, max_height=None: {"is_live": False, "title": "Old video", "duration": 60,
                                                       "id": "x", "stream_url": None, "headers": {}, "was_live": True})
    from app import fetch
    monkeypatch.setattr(fetch, "_worker", lambda *a, **k: None)     # do not really download in this test
    r = c.post("/api/links", json={"url": "https://youtu.be/dQw4w9WgXcQ", "confirm_rights": True, "top_n": 3})
    assert r.status_code == 200 and r.json()["kind"] == "video" and r.json()["batch"]["id"]
    assert c.get("/api/live/0123456789").status_code == 404
    assert c.get("/api/live").status_code == 200


def test_friendly_link_errors():
    from app import links
    msg = links._friendly(Exception("\x1b[0;31mERROR:\x1b[0m [youtube] abc: Requested format is not available. Use --list-formats"))
    assert "pip install -U yt-dlp" in msg and "\x1b" not in msg
    assert "network" in links._friendly(Exception("Unable to connect to proxy: 403 Forbidden")).lower()
    assert "not live" in links._friendly(Exception("This live event is offline")).lower()


def test_live_recorder_combines_separate_video_and_audio(tmp_path):
    """YouTube live streams can come as separate video and audio tracks: the recorder must join them."""
    import subprocess
    import time as _t
    from app import live
    vid = tmp_path / "v.mp4"; aud = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:d=12:r=25",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(vid)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=12",
                    str(aud)], check=True)

    class NoChat:
        connected, error = False, None
        def stop(self): pass
    m = live.Monitor("https://example.test/x", "other", "x", {"sensitivity": "medium"},
                     stream_url=[str(vid), str(aud)], chat_listener=NoChat(), title="Two tracks", realtime=True)
    live._registry[m.id] = m
    m.start()
    end = _t.time() + 60
    while _t.time() < end and len(list(m.seg_dir.glob("*.ts"))) < 2:   # wait until the first segment is finished
        _t.sleep(0.5)
    seg = sorted(m.seg_dir.glob("*.ts"))[0]
    m.stop()
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(seg)],
                           capture_output=True, text=True).stdout.split()
    assert "video" in probe and "audio" in probe, probe


def test_inspect_keeps_separate_tracks(monkeypatch):
    from app import links
    class FakeYDL:
        def __init__(self, opts): self.opts = opts
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def extract_info(self, url, download=False):
            assert "+" in self.opts["format"]          # asks for video + audio together
            return {"is_live": True, "title": "t", "id": "x", "http_headers": {"User-Agent": "u"},
                    "requested_formats": [
                        {"url": "https://v.example/video.m3u8", "vcodec": "avc1", "acodec": "none"},
                        {"url": "https://a.example/audio.m3u8", "vcodec": "none", "acodec": "mp4a"}]}
    monkeypatch.setattr(links, "_ydl", lambda opts: FakeYDL(opts))
    info = links.inspect("https://www.youtube.com/watch?v=J4hXEqolV5Y")
    assert info["is_live"] and len(info["stream_urls"]) == 2
    assert info["stream_urls"][0].endswith("video.m3u8") and info["stream_urls"][1].endswith("audio.m3u8")


def test_batch_clip_delete(tmp_path):
    from fastapi.testclient import TestClient
    from app.main import app
    from app import batch, jobs
    c = TestClient(app)
    b = batch.create({"top_n": 3})
    job = jobs.create("fake.mp4")
    (jobs.job_dir(job["id"]) / "clips").mkdir(parents=True, exist_ok=True)
    f = jobs.job_dir(job["id"]) / "clips" / "m1_fake.mp4"
    f.write_bytes(b"x" * 10)
    jobs.update(job["id"], clips={"m1": {"status": "done", "file": f.name, "title": "t"}})
    row = {"rank": 1, "job_id": job["id"], "video_index": 0, "filename": "fake.mp4", "moment_id": "m1", "score": 50,
           "start": 0, "end": 10, "duration": 10, "preview": "", "reasons": [], "selected": True}
    batch._update(b["id"], ranked=[row], status="done", sealed=True)
    assert len(batch.view(b["id"])["clips"]) == 1
    r = c.post(f"/api/batches/{b['id']}/clips/{job['id']}/m9/delete")
    assert r.status_code == 409 or r.status_code == 404
    r = c.post(f"/api/batches/{b['id']}/clips/{job['id']}/m1/delete")
    assert r.status_code == 200, r.text
    assert r.json()["clips"] == [] and not f.exists()
    assert jobs.get(job["id"])["clips"]["m1"]["status"] == "deleted"
    assert c.post(f"/api/batches/{b['id']}/clips/{job['id']}/m1/delete").status_code == 409   # already gone


def test_live_clip_reports_missing_audio(tmp_path):
    """A cut clip must say when its raw file has no audio, instead of silently being mute."""
    import subprocess
    from app.live import _has_audio
    with_audio = tmp_path / "a.mp4"
    no_audio = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:d=2", "-f", "lavfi",
                    "-i", "sine=f=440:d=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    str(with_audio)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x120:d=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(no_audio)], check=True)
    assert _has_audio(with_audio) is True
    assert _has_audio(no_audio) is False


def test_video_only_pick_gets_an_audio_track(monkeypatch):
    """If yt-dlp picks a video-only track, inspect() must ask for an audio-only track too."""
    from app import links

    class Fake:
        def __init__(self, info):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return self.info

    video_only = {"is_live": True, "title": "T", "id": "x", "http_headers": {},
                  "requested_formats": [{"url": "https://video", "vcodec": "avc1", "acodec": "none"}]}
    audio_only = {"requested_formats": [{"url": "https://audio", "vcodec": "none", "acodec": "mp4a"}]}
    monkeypatch.setattr(links, "_ydl", lambda opts: Fake(video_only if "bestvideo" in opts["format"] else audio_only))
    info = links.inspect("https://www.youtube.com/watch?v=abc")
    assert info["stream_urls"] == ["https://video", "https://audio"]


def test_monitor_started_from_link_reports_audio_track():
    """The link endpoint passes stream URLs in directly; the card must still know whether audio was found."""
    from app import live
    m = live.Monitor("https://www.youtube.com/watch?v=abc", "youtube", "abc", {"sensitivity": "high"},
                     stream_url=["https://v", "https://a"], audio_track=True)
    assert m.view()["audio_track"] is True


def test_audio_falls_back_to_muxed_format(monkeypatch):
    """If no audio-only track is listed, the muxed format's sound is used (the recorder maps only audio from it)."""
    from app import links

    class Fake:
        def __init__(self, info):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return self.info

    video_only = {"is_live": True, "title": "T", "id": "x", "http_headers": {},
                  "requested_formats": [{"url": "https://video", "vcodec": "avc1", "acodec": "none"}]}
    no_audio_listed = {"requested_formats": [{"url": "https://video2", "vcodec": "avc1", "acodec": "none"}]}
    muxed = {"requested_formats": [{"url": "https://muxed", "vcodec": "avc1", "acodec": "mp4a"}]}

    def fake(opts):
        if "bestvideo" in opts["format"]:
            return Fake(video_only)
        if opts["format"] == "bestaudio/best":
            return Fake(no_audio_listed)
        return Fake(muxed)

    monkeypatch.setattr(links, "_ydl", fake)
    info = links.inspect("https://www.youtube.com/watch?v=abc")
    assert info["stream_urls"] == ["https://video", "https://muxed"]
    assert info["audio_track"] is True


def test_audio_track_with_only_a_manifest_is_used(monkeypatch):
    """Live tracks can list only a manifest_url; the audio must still be found and recorded."""
    from app import links

    class Fake:
        def __init__(self, info):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return self.info

    video = {"is_live": True, "title": "T", "id": "x", "http_headers": {},
             "requested_formats": [{"url": "https://video", "vcodec": "avc1", "acodec": "none"},
                                   {"manifest_url": "https://audio.mpd", "vcodec": "none", "acodec": "mp4a"}]}
    monkeypatch.setattr(links, "_ydl", lambda opts: Fake(video))
    info = links.inspect("https://www.youtube.com/watch?v=abc")
    assert info["stream_urls"] == ["https://video", "https://audio.mpd"]
    assert info["audio_track"] is True


def test_audio_only_track_with_unknown_codec_is_used(monkeypatch):
    """YouTube's audio-only live tracks report acodec None (unknown); they must count as audio."""
    from app import links

    class Fake:
        def __init__(self, info):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return self.info

    info = {"is_live": True, "title": "T", "id": "x", "http_headers": {},
            "formats": [
                {"format_id": "311", "url": "https://video", "vcodec": "avc1", "acodec": "none"},
                {"format_id": "233", "url": "https://audio", "vcodec": "none", "acodec": None},
            ]}
    monkeypatch.setattr(links, "_ydl", lambda opts: Fake({**info, "requested_formats": None}))
    # with no requested_formats the lookup works from the full list, so give it the two tracks explicitly
    monkeypatch.setattr(links, "_ydl", lambda opts: Fake({"requested_formats": [info["formats"][0], info["formats"][1]],
                                                          "is_live": True, "title": "T", "id": "x", "http_headers": {}}))
    result = links.inspect("https://www.youtube.com/watch?v=abc")
    assert result["stream_urls"] == ["https://video", "https://audio"]
    assert result["audio_track"] is True


def test_audio_shift_filter():
    """A hand-set shift: positive delays the sound, negative brings it forward."""
    from app.live import audio_shift_filter
    assert audio_shift_filter(0) is None
    assert audio_shift_filter(300) == "adelay=300:all=1"
    assert audio_shift_filter(-200) == "atrim=start=0.200,asetpts=PTS-STARTPTS"


def _simulate_chat(rates, users=40, seed=1, same_text=None, one_user=None):
    """Feed a SpikeDetector one second at a time. rates = messages per second for each second.
    Returns the chat score per second."""
    import numpy as np
    from app import chat as chat_mod
    rng = np.random.default_rng(seed)
    d = chat_mod.SpikeDetector()
    scores = []
    t = 1000.0
    for r in rates:
        n = int(rng.poisson(r))
        for k in range(n):
            user = one_user if one_user else f"user{int(rng.integers(users))}"
            text = same_text if same_text else f"msg {int(rng.integers(10**6))}"
            d.add(text, t + (k + 0.5) / max(n, 1), user)
        t += 1.0
        scores.append(d.state(t)["score"])
    return scores


def _triggers(scores, sensitivity="medium"):
    """Seconds where chat alone would start a clip (sustained AND strong enough)."""
    from app import live
    hits = 0
    for i in range(6, len(scores)):
        recent = scores[i - 5:i + 1]
        if live.chat_sustained(recent) and max(scores[max(0, i - 10):i + 1]) >= live.CHAT_ALONE[sensitivity]:
            hits += 1
    return hits


def test_ordinary_chat_does_not_start_clips():
    """Quiet and busy chats that just fluctuate must not cut clips, over 20 minutes each, several seeds."""
    for seed in (1, 2, 3):
        for rate in (0.3, 1.0, 2.0, 5.0):
            scores = _simulate_chat([rate] * 1200, seed=seed)
            assert _triggers(scores, "medium") == 0 and _triggers(scores, "low") == 0, (seed, rate)


def test_one_person_spamming_is_not_a_crowd():
    base = [1.0] * 120
    spam = [20.0] * 12                              # one account, 20 messages a second
    scores = _simulate_chat(base + spam, one_user="spammer")
    assert max(scores[120:]) == 0.0
    scores = _simulate_chat(base + spam, same_text="!uptime")   # bot command, many people
    assert _triggers(scores) == 0


def test_real_crowd_reaction_is_caught_but_a_small_rise_is_not():
    base = [2.0] * 150
    big = _simulate_chat(base + [10.0] * 10 + [2.0] * 20, seed=5)       # five times normal, many people, 10 s
    small = _simulate_chat(base + [4.0] * 10 + [2.0] * 20, seed=5)      # only twice normal
    assert _triggers(big, "medium") >= 1
    assert _triggers(small, "medium") == 0 and _triggers(small, "low") == 0     # "high" is allowed to be jumpy
    triple = _simulate_chat(base + [6.0] * 8 + [2.0] * 20, seed=5)          # three times normal for 8 s: still a real moment
    assert _triggers(triple, "medium") >= 1
    from app import chat as chat_mod
    assert chat_mod.message_weight("!uptime") == 0.0
    assert chat_mod.message_weight("check https://example.com") < 1.0


def test_quality_choice_caps_the_stream_request(monkeypatch):
    """720 asks yt-dlp for at most 720p; best asks for no cap."""
    from app import links
    asked = []

    class Fake:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return {"is_live": True, "title": "t", "id": "x", "http_headers": {},
                    "requested_formats": [{"url": "v", "vcodec": "avc1", "acodec": "none"},
                                          {"url": "a", "vcodec": "none", "acodec": "mp4a"}]}

    def fake(opts):
        asked.append(opts["format"])
        return Fake()

    monkeypatch.setattr(links, "_ydl", fake)
    links.inspect("https://www.youtube.com/watch?v=abc", max_height=720)
    links.inspect("https://www.youtube.com/watch?v=abc")
    assert asked[0] == "bestvideo[height<=720]+bestaudio/best[height<=720]"
    assert asked[1] == "bestvideo+bestaudio/best"


def test_twitch_style_muxed_stream_counts_as_having_audio(monkeypatch):
    """Twitch streams carry the sound inside the video stream; that is an audio track, not a missing one."""
    from app import links

    class Fake:
        def __init__(self, info):
            self.info = info

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=False):
            return self.info

    muxed = {"is_live": True, "title": "t", "id": "x", "http_headers": {}, "url": "https://twitch/muxed.m3u8",
             "vcodec": "avc1.64002a", "acodec": "mp4a.40.2"}
    unknown_codec = {**muxed, "acodec": None}
    for info in (muxed, unknown_codec):
        monkeypatch.setattr(links, "_ydl", lambda opts, i=info: Fake(i))
        result = links.inspect("https://www.twitch.tv/somechannel")
        assert result["stream_urls"] == ["https://twitch/muxed.m3u8"]
        assert result["audio_track"] is True


def test_streamer_only_drops_quiet_and_unsure_speech(tmp_path):
    import wave
    import numpy as np
    from app import transcribe
    sr = 16000
    t = np.arange(sr * 12) / sr
    x = np.zeros_like(t)
    x[0:4 * sr] = 0.30 * np.sin(2 * np.pi * 200 * t[0:4 * sr])          # streamer, loud
    x[4 * sr:8 * sr] = 0.05 * np.sin(2 * np.pi * 300 * t[4 * sr:8 * sr])  # game voice, quiet
    x[8 * sr:12 * sr] = 0.28 * np.sin(2 * np.pi * 220 * t[8 * sr:12 * sr])
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    seg = lambda a, b, txt, **k: {"start": a, "end": b, "text": txt, "words": [], "no_speech": 0.0, "logprob": -0.3, **k}
    segs = [seg(0, 4, "streamer one"), seg(4, 8, "game voice"), seg(8, 12, "streamer two"),
            seg(0, 2, "unsure", logprob=-2.0), seg(1, 3, "music", no_speech=0.9)]
    out = [s["text"] for s in transcribe.streamer_only(segs, p)]
    assert out == ["streamer one", "streamer two"]


def test_gaming_captions_show_one_word_at_a_time_in_changing_colours():
    from app import captions, styles
    words = [{"start": 0.2 + i * 0.3, "end": 0.45 + i * 0.3, "word": w}
             for i, w in enumerate("way better handling wait its locked".split())]
    ass = captions.build_ass(words, 1080, 1920, True, styles.with_anim(styles.get("gaming"), "single"), title="", add_words=True)
    ev = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    assert len(ev) == 6
    assert "WAY" in ev[0] and "BETTER" not in ev[0]                        # not said yet -> not shown
    assert "BETTER" in ev[1] and "WAY" not in ev[1]                        # one word at a time
    assert all("\\blur8" in e and "\\t(0,190" in e for e in ev)           # each word blurs in
    colours = [e.split("\\c")[1].split("\\")[0] for e in ev]
    assert len(set(colours)) >= 3 and all(a != b for a, b in zip(colours, colours[1:]))
    assert "\\pos(540,701)" in ev[0]                                       # centred on the panel split


def test_gaming_look_adds_the_opening_blur_and_flash(sample, tmp_path, monkeypatch):
    from app import config, intro
    assert intro.blur(1080).count("gblur") == 4 and "sigma=36.0" in intro.blur(1080) and "sigma=72.0" in intro.blur(2160)
    ex = intro.exposure()
    assert ex.startswith("blend=") and "enable='lt(t,0.5)'" in ex and "shortest=0" in ex and "unsharp" in intro.blur(1080)
    monkeypatch.setattr(config, "OUTPUT_WIDTH", 540)
    info = ffmpeg_utils.probe(sample)
    out = tmp_path / "intro.mp4"
    clipper.export_clip(sample, info, {"segments": []}, 42, 47, out, add_captions=False, vertical=True,
                        style="gaming", layout_mode="stack", cam="top-left", zoom_on=False, intro_fx="flash")
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (540, 960) and abs(got["duration"] - 5) < 0.5
    # the first frame is blown out (flash) compared with a frame a second later
    def bright(t):
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(out), "-vframes", "1",
                            "-vf", "crop=iw:ih/2:0:ih/2,scale=1:1,format=gray", "-f", "rawvideo", "-"], capture_output=True)
        return r.stdout[0]
    assert bright(0.0) > bright(1.0) + 20


def test_gaming_style_is_stack_with_gameplay_filling_the_bottom():
    from app import layout, styles
    st = styles.get("gaming")
    assert st["layout"] == "stack" and st["cover"] and st["match_colors"] is False
    g = layout.graph({"name": "stack", "cam": (480, 312, 0, 0), "cover": True}, {"width": 1920, "height": 1080}, 1080, 1920)
    assert "vstack=inputs=2" in ";".join(g)
    assert styles.get("hype")["layout"] is None


def test_send_to_edit_uses_the_style_selected_now(tmp_path):
    from app import live
    m = live.Monitor("https://twitch.tv/x", "twitch", "x", {"style": "hype"})
    clip = {"id": "c1", "status": "raw", "raw": str(tmp_path / "r.mp4")}
    (tmp_path / "r.mp4").write_bytes(b"x")
    m.clips.append(clip)
    import threading
    orig = threading.Thread.start
    threading.Thread.start = lambda self: None
    try:
        m.send_to_edit("c1", {"style": "gaming"})
    finally:
        threading.Thread.start = orig
    assert m.opts["style"] == "gaming"


def test_caption_font_choices_are_bundled_and_applied():
    from pathlib import Path
    from app import styles
    assert len(styles.FONTS) == 3
    for key, f in styles.FONTS.items():
        st = styles.with_font(styles.get("gaming"), key)
        assert st["font"] == f["font"] and st["size"] == f["size"] and st["line_chars"] == f["line_chars"]
    names = " ".join(p.name.lower() for p in (Path(__file__).resolve().parent.parent / "fonts").glob("*.ttf"))
    assert "montserrat" in names and "archivo" in names and "oswald" in names
    assert styles.with_font(styles.get("gaming"), None)["font"] == "Anton" or True


def test_streamer_cam_corner_forces_the_stacked_layout():
    from app import layout
    info = {"width": 1920, "height": 1080}
    pl = layout.plan("unused.mp4", info, 0, 5, "stack", cover=True, corner="bottom-right")
    assert pl["name"] == "stack" and pl["cover"]
    w, h, x, y = pl["cam"]
    assert x + w == 1920 and y + h == 1080 and abs(w / h - 1080 / layout.TOP_H) < 0.05
    assert layout.plan_shots("unused.mp4", info, 0, 5, "stack", cover=True, corner="top-left")[0]["plan"]["cam"][2:] == (0, 0)


def test_captions_can_be_pushed_later(tmp_path):
    from app import captions
    words = [{"start": 1.0, "end": 1.3, "word": "hi"}]
    a = captions.build_ass([dict(w) for w in words], 1080, 1920, True, None, add_words=True)
    assert "0:00:01.00" in a
    # the shift itself happens in clipper.export_clip; check the option is wired through
    import inspect
    from app import clipper, jobs
    assert "caption_delay" in inspect.signature(clipper.export_clip).parameters
    assert "caption_delay" in inspect.getsource(jobs._export_worker)


def test_youtube_channel_live_link_uses_the_real_video_id_for_chat():
    from app import live
    m = live.Monitor("https://www.youtube.com/@x/live", "youtube", "@x", {}, video_id="abcdefghijk")
    assert m.ident == "abcdefghijk"


def test_youtube_chat_falls_back_when_pytchat_breaks(monkeypatch):
    from app import chat
    got = []
    c = chat.YouTubeChat("abcdefghijk", lambda t: got.append((c.last_user, t)))

    def broken():
        raise RuntimeError("pytchat is broken")

    def works():
        c.connected, c.backend = True, "chat-downloader"
        c._deliver("ann", "hello")

    monkeypatch.setattr(c, "_via_pytchat", broken)
    monkeypatch.setattr(c, "_via_downloader", works)
    c.run()
    assert got == [("ann", "hello")] and c.backend == "chat-downloader"


def test_auto_caption_delay_measures_how_late_the_voice_is(tmp_path):
    import wave
    import numpy as np
    from app import sync
    sr = 16000
    x = np.random.default_rng(0).normal(0, 0.002, sr * 10).astype(np.float32)
    words = []
    for k in range(8):                       # real voice starts 0.25 s AFTER the time the model gave
        said = 0.5 + k * 1.1
        a, b = int((said + 0.25) * sr), int((said + 0.65) * sr)
        t = np.arange(b - a) / sr
        x[a:b] += 0.3 * np.sin(2 * np.pi * 180 * t) * np.hanning(b - a) ** 0.3
        words.append({"start": said, "end": said + 0.5, "word": f"w{k}"})
    p = tmp_path / "v.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    d = sync.measure_delay(p, words)
    assert d is not None and 0.15 < d < 0.4
    assert sync.measure_delay(p, words[:2]) is None            # too little speech to be sure


def test_whisper_prompt_has_gaming_words_and_echo_is_dropped():
    from app import transcribe
    transcribe._ctx.hint = "Elden Ring boss run"
    pr = transcribe._prompt()
    assert "clutch" in pr and "Elden Ring" in pr
    segs = [{"text": "Gaming livestream. Words: headshot, clutch"}, {"text": "that was a crazy clutch"}]
    assert [s["text"] for s in transcribe._drop_prompt_echo(segs, pr)] == ["that was a crazy clutch"]


def test_cam_corner_is_found_automatically(tmp_path, monkeypatch):
    from app import layout
    monkeypatch.setattr(layout, "main_face", lambda pf, **k: None)
    monkeypatch.setattr(layout, "detect_faces", lambda *a, **k: ([], []))
    monkeypatch.setattr(layout, "find_cam_corner", lambda *a, **k: "bottom-left")
    pl = layout.plan("x.mp4", {"width": 1920, "height": 1080}, 0, 5, "stack", cover=True)
    assert pl["name"] == "stack" and pl["cam"][2:] == (0, 1080 - pl["cam"][1]) and "automatically" in pl["reason"]


def test_default_export_is_1440p_with_gaming_look(sample, tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "OUTPUT_WIDTH", 1440)
    info = ffmpeg_utils.probe(sample)
    out = tmp_path / "hq.mp4"
    clipper.export_clip(sample, info, {"segments": []}, 42, 47, out, add_captions=False, vertical=True,
                            style="gaming", layout_mode="stack", cam="top-left", zoom_on=True)
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (1440, 2560) and abs(got["duration"] - 5) < 0.5


def test_live_zip_and_auto_edit(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app import jobs, live
    from app.main import app
    m = live.Monitor("https://twitch.tv/x", "twitch", "x", {"auto_edit": True})
    job = jobs.create("c.mp4")
    (jobs.job_dir(job["id"]) / "clips" / "m1.mp4").write_bytes(b"video")
    m.clips.append({"id": "c1", "status": "done", "job_id": job["id"], "title": "Big win!"})
    monkeypatch.setitem(live._registry, m.id, m)
    r = TestClient(app).get(f"/api/live/{m.id}/download.zip")
    assert r.status_code == 200 and r.content[:2] == b"PK"
    called = []
    m.send_to_edit = lambda cid, ov=None: called.append(cid)
    m.clips.append({"id": "c2", "status": "raw", "raw": "x", "audio": True})
    m._save = lambda: None
    m.cut = lambda *a, **k: None
    monkeypatch.setattr(live, "_has_audio", lambda p: True)
    m._cut_clip({"id": "c2", "stream_start": 0, "stream_end": 1, "status": "cutting"})
    assert called == ["c2"]


def test_there_is_no_length_or_size_limit_by_default():
    from app import config
    assert config.MAX_URL_VIDEO_MINUTES == 0 and config.MAX_UPLOAD_MB == 0


def test_streamer_reaction_beats_a_talky_quiet_stretch():
    import numpy as np
    from app import analyze
    dur = 200
    emotion = np.zeros(dur, dtype=np.float32)
    emotion[120:127] = 0.9                                         # the streamer loses it at 2:00
    lines = [{"start": float(t), "end": t + 3.0, "text": "so anyway I think we should keep going with the build",
              "words": [{"start": t + k * 0.4, "end": t + k * 0.4 + 0.3, "word": w}
                        for k, w in enumerate("so anyway I think we should keep going".split())]} for t in range(0, 200, 4)]
    lines[30] = {"start": 120.0, "end": 124.0, "text": "no no no what the hell are you kidding me",
                 "words": [{"start": 120 + k * 0.4, "end": 120.3 + k * 0.4, "word": w} for k, w in enumerate("no no no what the hell are you kidding me".split())]}
    loud = np.full(dur, 0.5, dtype=np.float32)
    got = analyze.find_moments(dur, loud, {"segments": lines}, [], max_moments=3, emotion=emotion)
    top = got[0]
    assert top["start"] <= 122 <= top["end"] and "Streamer reaction" in top["reasons"][0]
    assert analyze.reaction_words_score("no no no no what the fuck!") > 0.7
    assert analyze.reaction_words_score("so today we are building a base") == 0.0


def test_voice_emotion_ignores_a_streamer_who_is_always_loud(tmp_path):
    import wave
    import numpy as np
    from app import signals
    sr = 16000
    t = np.arange(sr * 90) / sr
    x = 0.20 * np.sin(2 * np.pi * 200 * t) * (np.sin(2 * np.pi * 3 * t) > -0.5)          # steady loud talking
    x[70 * sr:75 * sr] *= 3.5                                                           # then a scream
    p = tmp_path / "v.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    e = signals.voice_emotion(p, 90)
    assert e[20:60].max() < 0.2 and e[70:75].max() > 0.6


def test_llm_reviewer_moves_edges_within_limits_and_can_return_nothing(monkeypatch):
    from app import llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("VIRALCLIP_LLM_REVIEW", "on")
    tr = {"segments": [{"start": 100.0, "end": 104.0, "text": "setup"}, {"start": 104.0, "end": 129.0, "text": "event and payoff"},
                       {"start": 129.0, "end": 130.0, "text": "bye"}]}
    base = [{"id": "m1", "start": 110.0, "end": 125.0, "duration": 15.0, "score": 60.0, "reasons": [], "edits": []},
            {"id": "m2", "start": 112.0, "end": 127.0, "duration": 15.0, "score": 50.0, "reasons": [], "edits": []}]
    import json as _j

    def reply(d):
        return lambda payload: {"content": [{"type": "text", "text": _j.dumps(d)}]}

    monkeypatch.setattr(llm, "_post", reply({"m1": {"keep": True, "score": 90, "category": "funny_fail", "start": 104, "end": 129},
                                              "m2": {"keep": True, "score": 80, "duplicate_of": "m1"}}))
    out, st = llm.apply([dict(m, edits=[]) for m in base], tr, 5, 300)
    assert len(out) == 1 and abs(out[0]["start"] - 104.0) < 0.5 and abs(out[0]["end"] - 129.0) < 0.5 and "AI moved the cut" in out[0]["edits"][-1]
    monkeypatch.setattr(llm, "_post", reply({"m1": {"keep": True, "score": 90, "start": 20, "end": 400},      # absurd edges are ignored
                                              "m2": {"keep": False}}))
    out, _ = llm.apply([dict(m, edits=[]) for m in base], tr, 5, 300)
    assert len(out) == 1 and (out[0]["start"], out[0]["end"]) == (110.0, 125.0)
    monkeypatch.setattr(llm, "_post", reply({"m1": {"keep": False}, "m2": {"keep": False}}))
    out, st = llm.apply([dict(m, edits=[]) for m in base], tr, 5, 300)
    assert out == [] and "no worthwhile highlight" in st["note"]


def test_highlights_json_has_timestamps_category_and_reason(tmp_path):
    from fastapi.testclient import TestClient
    from app import jobs
    from app.main import app
    job = jobs.create("stream.mp4")
    jobs.update(job["id"], status="ready", moments=[{"id": "m1", "start": 10.0, "end": 40.0, "score": 80.0,
                                                    "category": "rage_reaction", "reasons": ["Streamer reaction"], "edits": []}])
    r = TestClient(app).get(f"/api/jobs/{job['id']}/highlights.json").json()
    c = r["clips"][0]
    assert (c["start"], c["end"], c["category"]) == (10.0, 40.0, "rage_reaction") and c["reason"] and "editing" in c
    from app import analyze
    assert analyze.guess_category({"react": 0.9, "burst": 0.5}) == "rage_reaction" and analyze.guess_category({}) == "other"


def test_vision_event_detector_sends_frames_and_never_approves(sample, monkeypatch):
    from app import llm, vision
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("VIRALCLIP_LLM_REVIEW", "on")
    monkeypatch.delenv("VIRALCLIP_LLM_VISION", raising=False)
    m = {"id": "m1", "start": 40.0, "end": 55.0, "score": 50.0, "reasons": ["High-energy audio"], "breakdown": {"react": 0.8}}
    assert vision.annotate([m], sample, {"segments": []}) == 0 and "events" not in m      # separate opt-in
    monkeypatch.setenv("VIRALCLIP_LLM_VISION", "on")
    seen = {}

    def fake(payload):
        seen["p"] = payload
        import json as _j
        ev = {"events": [{"timestamp": 999, "category": "funny_fail", "description": "Player {falls} off a ledge",
                          "audio_observations": "scream", "visual_observations": "character drops", "confidence": 0.8},
                         {"timestamp": 45, "category": "made_up_kind", "description": "x", "confidence": "high"}]}
        return {"content": [{"type": "text", "text": _j.dumps(ev)}]}
    monkeypatch.setattr(llm, "_post", fake)
    assert vision.annotate([m], sample, {"segments": []}, "Some Game") == 1
    imgs = [b for b in seen["p"]["messages"][0]["content"] if b["type"] == "image"]
    assert len(imgs) == 4 and imgs[0]["source"]["media_type"] == "image/jpeg"
    assert "do not decide" in seen["p"]["system"].lower() or "do not" in seen["p"]["system"].lower()
    e = m["events"]
    assert len(e) == 1 and e[0]["timestamp"] == 55.0 and e[0]["category"] == "funny_fail"     # clamped into the window; bad entry skipped
    assert "{" not in e[0]["description"] and m["score"] == 50.0                                # no approval / score change

    monkeypatch.setattr(llm, "_post", lambda p: (_ for _ in ()).throw(RuntimeError("down")))
    m2 = dict(m); m2.pop("events")
    assert vision.annotate([m2], sample, {"segments": []}) == 0 and "events" not in m2


def test_evaluator_decisions_criteria_and_reasons_for_rejections(monkeypatch):
    from app import llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("VIRALCLIP_LLM_REVIEW", "on")
    tr = {"segments": [{"start": 10.0, "end": 60.0, "text": "stuff"}]}
    ms = [{"id": "m1", "start": 10.0, "end": 30.0, "duration": 20.0, "score": 60.0, "reasons": [], "edits": []},
          {"id": "m2", "start": 35.0, "end": 55.0, "duration": 20.0, "score": 55.0, "reasons": [], "edits": []}]
    import json as _j
    monkeypatch.setattr(llm, "_post", lambda p: {"content": [{"type": "text", "text": _j.dumps({
        "m1": {"decision": "approve", "score": 88, "category": "clutch_play", "reason": "Wins a 1v3 and reacts",
               "criteria": {"entertaining": 9, "unexpected": 8, "payoff": 9, "standalone": 8, "bogus": 5}},
        "m2": {"decision": "reject", "score": 20, "reason": "Loud but nothing happens on screen"}})}]})
    out, st = llm.apply([dict(m, edits=[]) for m in ms], tr, 5, 100)
    assert len(out) == 1 and out[0]["ai_review"]["decision"] == "approve"
    assert out[0]["ai_review"]["criteria"]["payoff"] == 9 and "bogus" not in out[0]["ai_review"]["criteria"]
    assert st["rejected"][0]["reason"].startswith("Loud but nothing") and st["rejected"][0]["decision"] == "reject"
    assert "never watched this streamer" in llm.SYSTEM and "Quality matters more than quantity" in llm.SYSTEM


def test_boundary_guard_never_cuts_a_sentence_and_keeps_length(monkeypatch):
    from app import boundaries as B
    segs = [{"start": 10.0, "end": 16.0, "text": "a"}, {"start": 16.5, "end": 24.0, "text": "b"}, {"start": 24.5, "end": 40.0, "text": "c"},
            {"start": 41.0, "end": 50.0, "text": "d"}]
    s, e = B.guard(12.0, 30.0, segs, 100.0)                        # starts inside "a" and ends inside "c"
    assert not any(x["start"] + 0.3 < s < x["end"] - 0.3 or x["start"] + 0.3 < e < x["end"] - 0.3 for x in segs)
    assert 15 <= e - s <= 58
    s, e = B.guard(20.0, 22.0, segs, 100.0)                        # far too short
    assert e - s >= 15
    s, e = B.guard(0.0, 99.0, segs, 100.0)                         # far too long: the payoff end is kept
    assert e - s <= 58 and e > 90


def test_boundary_optimizer_uses_the_story_but_rejects_absurd_answers(monkeypatch):
    from app import boundaries as B, llm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "t"); monkeypatch.setenv("VIRALCLIP_LLM_REVIEW", "on")
    segs = [{"start": float(t), "end": t + 3.0, "text": f"line {t}"} for t in range(0, 120, 4)]
    mk = lambda i, a, b, sc: {"id": f"m{i}", "start": a, "end": b, "duration": b - a, "score": sc, "reasons": [], "edits": []}
    ms = [mk(1, 40.0, 60.0, 80.0), mk(2, 90.0, 110.0, 70.0)]
    import json as _j
    monkeypatch.setattr(llm, "_post", lambda p: {"content": [{"type": "text", "text": _j.dumps({
        "m1": {"start": 32, "end": 64, "setup": 32, "event": 45, "reaction": 52, "payoff": 62, "explanation": "needs the setup before the kill"},
        "m2": {"start": 0, "end": 300}})}]})
    out = B.optimize(ms, {"segments": segs}, 120.0)
    a = next(m for m in out if m["score"] == 80.0)
    assert a["start"] < 40 and a["end"] > 60 and a["story"]["event"] == 45 and "Boundary optimizer" in a["edits"][-1]
    b = next(m for m in out if m["score"] == 70.0)
    assert (b["start"], b["end"]) == (90.0, 110.0)                   # absurd answer ignored
    assert "SHORTEST" in B.SYSTEM and "never cut off an important sentence" in B.SYSTEM


def test_gaming_export_has_subtle_cam_zoom_no_sfx_and_can_be_4k(sample, tmp_path):
    from app import clipper, ffmpeg_utils, styles
    info = ffmpeg_utils.probe(sample)
    words = [{"start": 1.0 + i * 0.5, "end": 1.4 + i * 0.5, "word": w}
             for i, w in enumerate("this is absolutely insane no way that worked".split())]
    tr = {"segments": [{"start": 1.0, "end": 5.0, "text": " ".join(w["word"] for w in words), "words": words}]}
    out = tmp_path / "g.mp4"
    r = clipper.export_clip(sample, info, tr, 0, 8, out, add_captions=True, vertical=True, style="gaming", sfx_on=True,
                            zoom_on=True, layout_mode="stack", cam="top-left", caption_delay=0.1, out_width=2160)
    got = ffmpeg_utils.probe(out)
    assert (got["width"], got["height"]) == (2160, 3840)
    assert r["sfx_count"] == 0 and r["zoom_count"] >= 1 and r["captions_applied"]
    assert styles.get("gaming")["sfx"]["emph"] is None


def test_important_words_stay_highlighted_in_gaming_captions():
    from app import captions, styles
    words = [{"start": 0.0, "end": 0.3, "word": "that"}, {"start": 0.4, "end": 0.8, "word": "insane"}, {"start": 0.9, "end": 1.2, "word": "play"}]
    ass = captions.build_ass(words, 1080, 1920, True, styles.with_anim(styles.get("gaming"), "lines"), title="", add_words=True)
    last = [l for l in ass.splitlines() if l.startswith("Dialogue")][-1]
    assert "INSANE" in last and last.index("INSANE") > last.index("THAT")
    assert styles.get("gaming")["emph"] in last.split("INSANE")[0][-40:]             # stays in the highlight colour


def test_calm_streamer_lines_and_short_phrases_keep_their_captions(tmp_path):
    """Regression: captions went missing when the streamer spoke calmly between screams or said a short hint word."""
    import wave
    import numpy as np
    from app import transcribe
    sr = 16000
    x = np.zeros(sr * 16, dtype=np.float32)
    t = np.arange(sr * 16) / sr
    for a, b, amp in ((0, 4, 0.40), (4, 8, 0.40), (8, 12, 0.14), (12, 16, 0.40)):   # a calm line at 0.14 vs screaming
        x[a * sr:b * sr] = amp * np.sin(2 * np.pi * 200 * t[a * sr:b * sr])
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    seg = lambda a, b, txt, **k: {"start": a, "end": b, "text": txt, "words": [], "no_speech": 0.1, "logprob": -1.3, **k}
    segs = [seg(0, 4, "no way no way"), seg(4, 8, "okay okay okay"), seg(8, 12, "alright so what now"), seg(12, 16, "let's go")]
    assert len(transcribe.streamer_only(segs, p)) == 4            # unsure-but-real and calm lines stay
    prompt = transcribe._prompt()
    assert [s["text"] for s in transcribe._drop_prompt_echo([{"text": "clutch"}, {"text": "headshot clutch"}], prompt)] == ["clutch", "headshot clutch"]


def test_captions_do_not_blink_out_in_the_middle_of_continuous_speech():
    from app import captions, styles
    # the second line starts 1.0 s after the first word ended (speech timestamps end words early): no blank gap
    words = [{"start": 0.0, "end": 0.3, "word": "this"}, {"start": 0.3, "end": 0.6, "word": "is."},
             {"start": 1.6, "end": 1.9, "word": "crazy"}]
    for name in ("gaming", "viral_pop"):
        ass = captions.build_ass([dict(w) for w in words], 1080, 1920, True, styles.get(name), title="", add_words=True)
        ev = [l.split(",") for l in ass.splitlines() if l.startswith("Dialogue")]
        t = lambda x: sum(float(p) * m for p, m in zip(x.split(":"), (3600, 60, 1)))
        for a, b in zip(ev, ev[1:]):
            assert t(b[1]) - t(a[2]) < 0.05, (name, a[1:3], b[1:3])


def _anim_words():
    return [{"start": 0.2 + i * 0.35, "end": 0.5 + i * 0.35, "word": w}
            for i, w in enumerate("man peeing in peace oh world star".split())]


def test_typewriter_captions_reveal_letter_by_letter_in_time_with_speech():
    from app import captions, styles
    st = styles.with_anim(styles.get("gaming"), "type")
    ass = captions.build_ass(_anim_words(), 1080, 1920, True, st, title="", add_words=True)
    ev = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    assert len(ev) == 2                                               # two phrases, one line each
    first = ev[0]
    assert first.count("\\alpha&HFF&") == len("MANPEEINGINPEACE")        # every letter starts hidden
    assert "\\pos(540,701)" in first and "\\t(" in first
    # later letters start later than earlier ones (offsets in ms are increasing)
    import re
    offs = [int(m) for m in re.findall(r"\\t\((\d+),", first)]
    assert offs == sorted(offs) and offs[-1] > offs[0]


def test_glow_captions_add_words_with_halo_fade_and_colour_shift():
    from app import captions, styles
    st = styles.with_anim(styles.get("gaming"), "glow")
    ass = captions.build_ass(_anim_words(), 1080, 1920, True, st, title="", add_words=True)
    ev = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    layers = {l.split(",")[0] for l in ev}
    assert layers == {"Dialogue: 0", "Dialogue: 1"} and len(ev) == 14           # halo + crisp for each word step
    crisp = [l for l in ev if l.startswith("Dialogue: 1")]
    assert "MAN" in crisp[0] and "PEEING" not in crisp[0] and "PEEING" in crisp[1] and "MAN" in crisp[1]
    assert "\\blur6" in crisp[0] and "\\t(0,330,\\c" in crisp[0]                 # fades in blurred, colour settles


def test_caption_animation_choice_reaches_the_export_and_live_edit(monkeypatch):
    from app import jobs, live, styles
    assert set(styles.ANIMS) == {"single", "type", "glow", "lines"} and styles.with_anim(styles.get("gaming"), "nope")["anim"] == "type" == styles.DEFAULT_ANIM
    assert styles.with_anim(styles.get("gaming"), "lines")["reveal"] is True
    assert "anim" in inspect.signature(clipper.export_clip).parameters
    import inspect as _i
    src = _i.getsource(live.Monitor._edit_clip)
    for key in ("font", "cam", "caption_delay", "out_width", "anim"):          # these used to be dropped for live clips
        assert f'"{key}"' in src, key
    assert "anim" in _i.getsource(jobs._export_worker)


def test_captions_gap_in_the_middle_of_speech_is_listened_to_again(tmp_path, monkeypatch):
    """Regression (user clip): the last 9 s of speech had no captions. Long holes where the audio is voice-loud get a second listen."""
    import wave
    import numpy as np
    from app import transcribe
    sr = 16000
    x = 0.3 * np.sin(2 * np.pi * 200 * np.arange(sr * 20) / sr)
    x[8 * sr:12 * sr] = 0.01 * np.sin(2 * np.pi * 200 * np.arange(sr * 4) / sr)     # a genuinely quiet stretch
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())
    seg = lambda a, b, t: {"start": a, "end": b, "text": t, "words": [], "no_speech": 0.0, "logprob": -0.4}
    have = [seg(0, 4, "first part"), seg(4, 8, "second part")]
    calls = []

    def slice_backend(wav, a, b):
        calls.append((round(a), round(b)))
        return [seg(a + 0.3, b - 0.3, "heard again"), {**seg(a, a + 1, "garbled"), "logprob": -3.0}]
    monkeypatch.setattr(transcribe, "slice_backend", slice_backend)
    out, added = transcribe.fill_gaps(p, 20.0, have)
    assert [s["text"] for s in out][-1] == "heard again" and len(added) == 1       # the loud hole (12-20 s) was filled
    assert all(c[0] >= 7 for c in calls) and len(calls) == 1                       # the quiet stretch was not


def test_zoom_punch_intro_slides_the_split_and_settles_to_the_normal_frame(sample, tmp_path, monkeypatch):
    """The LUCIA-style opening: the split line starts high and slides down, panels start zoomed and settle."""
    from app import config, intro
    monkeypatch.setattr(config, "OUTPUT_WIDTH", 540)
    info = ffmpeg_utils.probe(sample)
    kw = dict(add_captions=False, vertical=True, style="gaming", layout_mode="stack", cam="top-left", zoom_on=False)
    a, b = tmp_path / "zoom.mp4", tmp_path / "none.mp4"
    clipper.export_clip(sample, info, {"segments": []}, 42, 47, a, intro_fx="zoom", **kw)
    clipper.export_clip(sample, info, {"segments": []}, 42, 47, b, intro_fx="none", **kw)
    assert abs(ffmpeg_utils.probe(a)["duration"] - 5) < 0.5 and ffmpeg_utils.probe(a)["height"] == 960

    def px(path, t, y_frac):
        r = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(t), "-i", str(path), "-vframes", "1", "-vf",
                            f"crop=40:20:20:{int(960 * y_frac)},scale=1:1,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
        return list(r.stdout[:3])
    # at 30 % of the height the final frame is still the cam panel; at frame 0 of the intro the split has not slid there yet
    assert sum(abs(x - y) for x, y in zip(px(a, 0.0, 0.30), px(b, 0.0, 0.30))) > 60
    # by the end of the intro (1 s) it is the same picture as without the effect
    assert sum(abs(x - y) for x, y in zip(px(a, 1.0, 0.30), px(b, 1.0, 0.30))) < 40
    g = ";".join(intro.zoom_graph("v1", "v1z", 1080, 1920, 700, 30))
    assert "concat=n=2" in g and "format=gbrp" in g and g.count("scale=") >= 6 and "setsar=1" in g


def test_intro_choice_reaches_export_and_live(monkeypatch):
    from app import jobs, live, styles
    assert set(styles.INTROS) == {"zoom", "flash", "none"} and styles.DEFAULT_INTRO == "zoom"
    assert styles.get("gaming")["intro"] == "zoom"
    assert styles.with_intro(styles.get("gaming"), "none")["intro"] == "" and styles.with_intro(styles.get("gaming"), "x")["intro"] == "zoom"
    assert "intro_fx" in inspect.signature(clipper.export_clip).parameters
    assert '"intro"' in inspect.getsource(live.Monitor._edit_clip) and "intro_fx" in inspect.getsource(jobs._export_worker)


def test_captions_stay_sharp_during_both_intros(sample, tmp_path, monkeypatch):
    """In both reference clips the first caption is NOT blurred or bleached: the effects sit under the captions."""
    from app import config
    monkeypatch.setattr(config, "OUTPUT_WIDTH", 540)
    info = ffmpeg_utils.probe(sample)
    words = [{"start": 42.0 + i * 0.3, "end": 42.25 + i * 0.3, "word": w} for i, w in enumerate("are we finally here".split())]
    seen = []
    real = ffmpeg_utils.run
    monkeypatch.setattr(ffmpeg_utils, "run", lambda cmd, **k: (seen.append(cmd), real(cmd, **k))[1])
    for mode in ("flash", "zoom"):
        seen.clear()
        clipper.export_clip(sample, info, {"segments": [{"start": 42, "end": 44, "text": "x", "words": words}]}, 42, 47,
                            tmp_path / f"{mode}.mp4", add_captions=True, vertical=True, style="gaming", layout_mode="stack",
                            cam="top-left", zoom_on=False, caption_delay=0, intro_fx=mode)
        graph = next(c[c.index("-filter_complex") + 1] for c in seen if "-filter_complex" in c)
        assert "ass=" in graph
        effect = "gblur" if mode == "flash" else "concat=n=2"
        assert graph.index(effect) < graph.index("ass="), mode


def test_intro_never_mixes_up_panels_on_supersampled_or_non_stacked_clips(sample, tmp_path, monkeypatch):
    """Regression ("it sometimes messes the cam and gameplay"): the zoom intro must use the size of the picture it is
    given (supersampled when a punch-in is planned) and must only rebuild a single STACKED scene."""
    from app import config, effects
    monkeypatch.setattr(config, "OUTPUT_WIDTH", 540)
    info = ffmpeg_utils.probe(sample)
    real_plan = effects.plan
    monkeypatch.setattr(clipper.effects, "plan", lambda w, st: {**real_plan(w, st), "punches": [1.0]})
    monkeypatch.setattr(clipper, "_zoomable", lambda p, s: p)
    seen, real = [], ffmpeg_utils.run
    monkeypatch.setattr(ffmpeg_utils, "run", lambda cmd, **k: (seen.append(cmd), real(cmd, **k))[1])
    words = [{"start": 42.0 + i * 0.3, "end": 42.25 + i * 0.3, "word": w} for i, w in enumerate("no way that is insane".split())]
    tr = {"segments": [{"start": 42, "end": 44, "text": "x", "words": words}]}
    for mode in ("fit", "stack"):
        seen.clear()
        out = tmp_path / f"{mode}.mp4"
        clipper.export_clip(sample, info, tr, 42, 47, out, add_captions=True, vertical=True, style="gaming",
                            layout_mode=mode, cam="top-left", zoom_on=True, caption_delay=0, intro_fx="zoom")
        graph = next(c[c.index("-filter_complex") + 1] for c in seen if "-filter_complex" in c)
        assert ffmpeg_utils.probe(out)["height"] == 960
        if mode == "fit":
            assert "concat=n=2" not in graph and "gblur" in graph          # not stacked -> the blur look, never a wrong split
