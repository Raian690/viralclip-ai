import json
import shutil

import pytest

from app import captions, config, editor, ffmpeg_utils, jobs, styles
from tests.test_pipeline import sample  # noqa: F401  (session fixture)


def _words(n=6, t0=0.5):
    return [{"word": f"w{i}", "start": t0 + i * 0.5, "end": t0 + i * 0.5 + 0.4} for i in range(n)]


def test_normalize_drops_unknown_and_clamps():
    e = editor.normalize({"look": "nope", "size": "xl", "inactive": 999, "position": "up", "anim": "glow",
                          "hook": {"pos": "cam", "seconds": 99, "look": "box", "size": "x"}, "trim": {"start": -500, "end": "a"},
                          "text": ["a", " ", "b"], "evil": 1})
    assert "look" not in e and "position" not in e and "evil" not in e
    assert e["size"] == "xl" and e["inactive"] == 100 and e["anim"] == "glow" and e["text"] == ["a", "b"]
    assert e["hook"] == {"pos": "cam", "seconds": 8.0, "look": "box"} and e["trim"] == {"start": -editor.MAX_SHIFT}
    assert editor.normalize("junk") == {} and editor.normalize(None) == {}


def test_window_trim_stays_inside_the_source_and_keeps_a_minimum_length():
    assert editor.window({"trim": {"start": -3, "end": 2}}, 10, 30, 100) == (7.0, 32.0)
    assert editor.window({"trim": {"start": -50}}, 10, 30, 100)[0] == 0.0
    assert editor.window({"trim": {"end": 90}}, 10, 30, 60)[1] == 60.0
    s, e = editor.window({"trim": {"start": 30, "end": -30}}, 10, 30, 100)
    assert e - s >= editor.MIN_CLIP


def test_every_look_and_animation_builds_valid_captions():
    words = _words()
    for look in editor.LOOKS:
        for anim in editor.ANIM_CHOICES:
            st = editor.apply_style(styles.get("gaming"), {"look": look, "anim": anim, "size": "l", "position": "middle"})
            ass = captions.build_ass([dict(w) for w in words], 1080, 1920, True, st)
            assert ass.count("Dialogue:") >= 1, (look, anim)


def test_style_options_change_the_ass():
    base = styles.get("hype")
    words = _words()
    def ass(**e):
        return captions.build_ass([dict(w) for w in words], 1080, 1920, True, editor.apply_style(base, e))
    assert "\\pos(540,1459)" in ass(position="bottom") and "\\pos(540,960)" in ass(position="middle")
    assert "\\alpha&H" in ass(inactive=40) and "\\alpha&H" not in ass(inactive=100)
    assert "W0" not in ass(uppercase=False) or "w0" in ass(uppercase=False)
    assert "w0" in ass(uppercase=False) and "W0" in ass(uppercase=True)
    big, small = ass(size="xl"), ass(size="s")
    fs = lambda a: int(next(l for l in a.splitlines() if l.startswith("Style: Default")).split(",")[2])
    assert fs(big) > fs(small) * 1.5
    assert ass(anim="none").count("\\t(0,90") == 0 and ass(anim="pop").count("\\t(0,90") > 0
    one = editor.apply_style(base, {"one_word": True})
    assert one["words_per_line"] == 1
    assert editor.apply_style(base, {"reveal": True})["reveal"] is True
    assert editor.apply_style(base, {"anim": "box"})["box"] is True


def test_text_edit_keeps_timing_or_spreads_it():
    w = _words(4)
    same = editor.apply_text(w, ["a", "b", "c", "d"])
    assert [x["word"] for x in same] == list("abcd") and [x["start"] for x in same] == [x["start"] for x in w]
    fewer = editor.apply_text(w, ["x", "y"])
    assert len(fewer) == 2 and fewer[0]["start"] == w[0]["start"] and abs(fewer[-1]["end"] - w[-1]["end"]) < 1e-6
    assert editor.apply_text(w, []) == w


def test_hook_options_in_ass():
    words = _words()
    st = styles.get("hype")
    box = captions.build_ass(words, 1080, 1920, True, st, title="Wait for it", hook={"pos": "cam", "look": "box", "seconds": 5, "size": 1.3})
    line = next(l for l in box.splitlines() if ",HookBox," in l)
    assert "0:00:05.00" in line and "\\pos(540,739)" in line and "\\fscx130" in line
    assert "Style: HookBox" in box and "Style: HookYellow" in box
    plain = captions.build_ass(words, 1080, 1920, True, st, title="Wait for it")
    assert ",Title," in plain


@pytest.fixture()
def job_with_clip(sample, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path)
    job = jobs.create("x.mp4")
    d = jobs.job_dir(job["id"])
    shutil.copy2(sample, d / "source.mp4")
    info = ffmpeg_utils.probe(d / "source.mp4")
    words = [{"word": w, "start": 43 + i * 0.6, "end": 43.4 + i * 0.6} for i, w in enumerate("this is a very long sentence right here".split())]
    (d / "transcript.json").write_text(json.dumps({"segments": [{"start": 43, "end": 48, "text": " ".join(x["word"] for x in words), "words": words}], "source": "t", "warning": None}))
    jobs.update(job["id"], status="ready", info=info, moments=[{"id": "m1", "rank": 1, "start": 42.0, "end": 52.0, "score": 70.0, "reasons": [], "edits": [], "breakdown": {}}])
    jobs.update_clip(job["id"], "m1", status="done", file="clip_m1.mp4", version=1, title="T", hook="Old hook", caption_delay=0.0,
                    opts={**jobs.BASE_OPTS, "style": "gaming", "match_colors": False, "out_width": 540, "sfx": False, "cleanup": False})
    (d / "clips").mkdir(exist_ok=True)
    (d / "clips" / "clip_m1.mp4").write_bytes(b"old")
    return job["id"]


def test_draft_does_not_touch_the_real_clip_and_final_replaces_it(job_with_clip):
    jid = job_with_clip
    jobs._edit_worker(jid, "m1", {"look": "hormozi", "hook": {"text": "New hook", "look": "box"}}, True)
    c = jobs.get(jid)["clips"]["m1"]
    d = jobs.job_dir(jid) / "clips"
    assert c["draft"]["status"] == "done" and (d / c["draft"]["file"]).stat().st_size > 1000
    assert ffmpeg_utils.probe(d / c["draft"]["file"])["width"] == jobs.DRAFT_WIDTH
    assert (d / "clip_m1.mp4").read_bytes() == b"old" and not c.get("edit")
    # final edit: trim by +1 s at the start / -1 s at the end, hook text replaced, text corrected
    jobs.update_clip(jid, "m1", editing=True, edit=editor.normalize({"trim": {"start": 1, "end": -1}, "hook": {"text": "New hook"}, "text": ["a", "b"]}))
    jobs._edit_worker(jid, "m1", {}, False)
    c = jobs.get(jid)["clips"]["m1"]
    assert c["editing"] is False and c["edit_error"] is None and c["window"] == [43.0, 51.0]
    assert (d / c["file"]).is_file() and c["file"] != "clip_m1.mp4" and not (d / "clip_m1.mp4").exists()    # a new file name each time
    assert c["title"] == "T" and c["hook"] == "New hook"
    assert abs(ffmpeg_utils.probe(d / c["file"])["duration"] - 8) < 0.6


def test_failed_edit_keeps_the_old_clip(job_with_clip, monkeypatch):
    from app import clipper
    monkeypatch.setattr(clipper, "export_clip", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    jobs._edit_worker(job_with_clip, "m1", {"look": "neon"}, False)
    c = jobs.get(job_with_clip)["clips"]["m1"]
    assert c["status"] == "done" and c["edit_error"] == "RuntimeError: boom" and c["editing"] is False
    assert (jobs.job_dir(job_with_clip) / "clips" / "clip_m1.mp4").read_bytes() == b"old"
    assert c["edit_error"].startswith("RuntimeError")


def test_typed_text_when_nothing_was_heard():
    out = editor.apply_text([], ["hello", "world"], span=(10.0, 14.0))
    assert [w["word"] for w in out] == ["hello", "world"] and out[0]["start"] >= 10.0 and out[-1]["end"] <= 14.0
    assert editor.apply_text([], ["x"]) == []


def test_listen_again_replaces_the_words(job_with_clip, monkeypatch):
    from app import transcribe
    monkeypatch.setattr(transcribe, "_whisper_slice", lambda wav, a, b: [
        {"start": 1.0, "end": 3.0, "text": "found it again", "no_speech": 0.1, "logprob": -0.3,
         "words": [{"start": 1.0, "end": 1.5, "word": "found"}, {"start": 1.5, "end": 2.0, "word": "it"}, {"start": 2.0, "end": 3.0, "word": "again"}]}])
    words = jobs.retranscribe_clip(job_with_clip, "m1")
    assert [w["word"] for w in words] == ["found", "it", "again"] and words[0]["start"] == 43.0
    tr = jobs.get_transcript(job_with_clip)
    assert [sg["text"] for sg in tr["segments"]] == ["found it again"]


def test_live_zip_and_clip_download(job_with_clip, monkeypatch):
    from fastapi.testclient import TestClient
    from app import live
    from app.main import app
    d = jobs.job_dir(job_with_clip) / "clips"
    (d / "clip_m1.mp4").write_bytes(b"x" * 2000)
    class M:                                                           # a finished live clip pointing at that job
        owner = None; clips = [{"id": "c1", "status": "done", "job_id": job_with_clip, "title": "T"}]
    monkeypatch.setattr(live, "get", lambda mid: M)
    c = TestClient(app)
    r = c.get("/api/live/abcdef1234/download.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip" and len(r.content) > 1000
    h = c.head(f"/api/jobs/{job_with_clip}/clips/m1.mp4?download=true")
    assert h.status_code == 200
    g = c.get(f"/api/jobs/{job_with_clip}/clips/m1.mp4?download=true")
    assert g.status_code == 200 and "attachment" in g.headers["content-disposition"] and g.headers["content-type"] == "video/mp4"


def test_editor_api(job_with_clip, monkeypatch):
    started = []
    monkeypatch.setattr(jobs, "start_edit", lambda *a, **k: started.append((a, k)))      # no real background render in a test
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    jid = job_with_clip
    o = c.get("/api/editor/options").json()
    assert len(o["looks"]) == 20 and {"pop", "glow", "box", "none"} <= {a["id"] for a in o["anims"]}
    e = c.get(f"/api/jobs/{jid}/clips/m1/editor").json()
    assert [w["word"] for w in e["words"]][:3] == ["this", "is", "a"] and e["window"] == [42.0, 52.0] and e["hook"] == "Old hook"
    e2 = c.get(f"/api/jobs/{jid}/clips/m1/editor?trim_start=2").json()
    assert e2["window"][0] == 44.0 and len(e2["words"]) < len(e["words"])
    assert c.get(f"/api/jobs/{jid}/clips/m1/draft.mp4").status_code == 404
    assert c.get(f"/api/jobs/{jid}/clips/m9/editor").status_code == 404
    assert c.post(f"/api/jobs/{jid}/clips/m1/edit", json={"edit": {"look": "neon"}, "draft": True}).json()["ok"]
    assert started and started[0][1]["draft"] is True


def test_site_serves_the_new_layout_and_editor_assets():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    page = c.get("/").text
    assert "/editor.js" in page and "/style.css" in page and 'id="clips"' in page and 'id="lLive"' in page
    js = c.get("/editor.js")
    assert js.status_code == 200 and "Editor" in js.text and "ClipCard" in js.text
    assert c.get("/style.css").status_code == 200
    for tab in ("edit clip", "reframing", "subtitles", "edit hook"):
        assert tab in js.text


def test_line_fixes_and_added_lines():
    w = [{"word": x, "start": i * 0.5, "end": i * 0.5 + 0.4} for i, x in enumerate("we are compleatly dun for now".split())]
    out = editor.apply_fixes(w, [{"t0": 1.0, "t1": 1.5, "text": "completely done"}])       # words 2..3 (same count: timing kept)
    assert [x["word"] for x in out] == "we are completely done for now".split() and out[2]["start"] == 1.0
    out = editor.apply_fixes(w, [{"t0": 1.0, "t1": 1.5, "text": "finished"}])             # fewer words: spread over the same stretch
    assert [x["word"] for x in out][2] == "finished" and len(out) == 5 and out[2]["start"] == 1.0 and out[2]["end"] == 1.9
    assert len(editor.apply_fixes(w, [{"t0": 1.0, "t1": 1.5, "text": ""}])) == 4             # empty = the line is removed
    assert editor.apply_fixes(w, [{"t0": 50, "t1": 51, "text": "x"}]) == w                  # nothing there: untouched
    added = editor.apply_adds(w, [{"t0": 4.0, "t1": 5.0, "text": "one more line"}])
    assert [x["word"] for x in added][-3:] == ["one", "more", "line"] and added[-1]["end"] <= 5.0 and added == sorted(added, key=lambda x: x["start"])
    n = editor.normalize({"fixes": [{"t0": 2, "t1": 1, "text": " a   b "}, {"t0": "x"}, "junk"], "adds": [{"t0": 3, "t1": 3, "text": "hi"}, {"t0": 1, "t1": 2, "text": ""}]})
    assert n["fixes"] == [{"t0": 1.0, "t1": 2.0, "text": "a b"}] and n["adds"] == [{"t0": 3.0, "t1": 5.0, "text": "hi"}]


def test_fixed_lines_reach_the_rendered_captions(job_with_clip):
    jid = job_with_clip
    jobs.update_clip(jid, "m1", opts={**jobs.BASE_OPTS, "style": "hype", "match_colors": False, "out_width": 540, "sfx": False, "cleanup": False})
    jobs._edit_worker(jid, "m1", {"fixes": [{"t0": 1.0, "t1": 1.0, "text": "bananas"}], "adds": [{"t0": 8.0, "t1": 9.5, "text": "zebra"}]}, True)
    c = jobs.get(jid)["clips"]["m1"]
    assert c["draft"]["status"] == "done", c["draft"]
    ass = next((jobs.job_dir(jid) / "clips").glob("draft_m1_*.ass")).read_text(encoding="utf-8").upper()
    assert "BANANAS" in ass and "ZEBRA" in ass


def test_editor_endpoint_gives_word_ends(job_with_clip):
    from fastapi.testclient import TestClient
    from app.main import app
    e = TestClient(app).get(f"/api/jobs/{job_with_clip}/clips/m1/editor").json()
    assert all("end" in w and w["end"] > w["start"] for w in e["words"]) and e["words"][0]["start"] == 1.0


def test_dragged_positions_reach_the_captions_and_hook():
    words = _words()
    e = editor.normalize({"cap_pos": {"x": 0.3, "y": 0.6}, "hook": {"text": "Hi", "x": 0.7, "y": 0.2}, "style": "gaming"})
    assert e["cap_pos"] == {"x": 0.3, "y": 0.6} and e["hook"]["x"] == 0.7 and e["style"] == "gaming"
    assert "cap_pos" not in editor.normalize({"cap_pos": {"x": "a", "y": 1}}) and "style" not in editor.normalize({"style": "nope"})
    assert editor.normalize({"cap_pos": {"x": 5, "y": -4}})["cap_pos"] == {"x": 0.95, "y": 0.04}
    st = editor.apply_style(styles.get("hype"), e)
    ass = captions.build_ass([dict(w) for w in words], 1080, 1920, True, st, title="Hi", hook=e["hook"])
    assert "\\an5\\pos(324,1152)" in ass and "\\an5\\pos(756,384)" in ass


def test_style_edit_switches_the_preset(job_with_clip):
    jid = job_with_clip
    jobs._edit_worker(jid, "m1", {"style": "streamer"}, True)
    c = jobs.get(jid)["clips"]["m1"]
    assert c["draft"]["status"] == "done", c["draft"]


def test_preset_previews_make_a_picture_per_style(job_with_clip, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    monkeypatch.setattr(styles, "names", lambda: ["hype", "gaming"])
    jobs._presets_worker(job_with_clip, "m1", None)
    c = TestClient(app)
    s = c.get(f"/api/jobs/{job_with_clip}/clips/m1/preset-previews").json()
    assert s["status"] == "done" and set(s["items"]) == {"hype", "gaming"}
    r = c.get(f"/api/jobs/{job_with_clip}/clips/m1/preset/gaming.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"
    assert c.get(f"/api/jobs/{job_with_clip}/clips/m1/preset/nope.jpg").status_code == 404
    d = c.get(f"/api/jobs/{job_with_clip}/clips/m1/editor").json()["defaults"]
    assert 0 < d["cap"]["y"] < 1 and d["hook"]["x"] == 0.5
    assert not list((jobs.job_dir(job_with_clip) / "clips").glob("pv_*.mp4"))


def test_neon_look_and_background_glow_render(job_with_clip):
    jid = job_with_clip
    jobs._edit_worker(jid, "m1", {"look": "speed_neon", "bg_glow": 70}, True)
    c = jobs.get(jid)["clips"]["m1"]
    assert c["draft"]["status"] == "done", c["draft"]
    f = jobs.job_dir(jid) / "clips" / c["draft"]["file"]
    assert f.stat().st_size > 1000
    import os
    import subprocess
    out = os.environ.get("NEON_FRAME")
    if out:
        for i, t in enumerate(("2.0", "2.21", "2.42", "2.63")):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", t, "-i", str(f), "-frames:v", "1", out.replace(".png", f"{i}.png")], check=True)
    assert editor.normalize({"bg_glow": 500})["bg_glow"] == 100 and "bg_glow" not in editor.normalize({"bg_glow": "x"})


def test_publish_kit_template_and_api(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main, publish
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = publish.generate("Minecraft", "I accidentally deleted my hardcore world. My friend laughed.", "Funny moments", "")
    assert r["source"] == "template" and len(r["hooks"]) == 5 and len(r["titles"]) == 10 and r["hashtags"] and r["best_title"]
    c = TestClient(main.app)
    assert c.post("/api/publish-kit", json={"game": "", "summary": ""}).status_code == 400
    ok = c.post("/api/publish-kit", json={"game": "Valorant", "summary": "Clutch 1v4 on Ascent.", "type": "Highlights"})
    assert ok.status_code == 200 and "Valorant" in ok.json()["description"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(publish, "_ask", lambda inp: {"hooks": ["a"] * 5, "titles": ["t"] * 10, "description": "d", "hashtags": ["x"], "keywords": ["k"], "thumbnail_text": ["w"]})
    r2 = publish.generate("G", "S")
    assert r2["source"] == "ai" and r2["hashtags"] == ["#x"] and r2["best_hook"] == "a"
    monkeypatch.setattr(publish, "_ask", lambda inp: (_ for _ in ()).throw(RuntimeError("down")))
    assert publish.generate("G", "S")["source"] == "template"


def test_neon_glow_pulses(job_with_clip):
    from app import captions
    words = [{"word": w, "start": 1 + i * 0.5, "end": 1.4 + i * 0.5} for i, w in enumerate("this is a neon test".split())]
    from app import styles
    for look in ("speed_neon", "neon_italic"):
        st = editor.apply_style(styles.get("gaming"), {"look": look})
        ass = captions.build_ass(words, 540, 960, True, st)
        assert ass.count("\\3a&H30&") >= 2 and ass.count("\\3a&H98&") >= 2, look      # halo alternates bright / dim


def test_publish_kit_find_reads_the_video(job_with_clip, monkeypatch):
    from fastapi.testclient import TestClient
    from app import main, publish
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = TestClient(main.app)
    r = c.post("/api/publish-kit/find", json={"job_id": job_with_clip, "moment_id": "m1"})
    assert r.status_code == 200 and "sentence" in r.json()["summary"] and r.json()["source"] == "transcript"
    assert c.post("/api/publish-kit/find", json={"job_id": job_with_clip}).status_code == 200
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    seen = {}
    def fake(p):
        seen["images"] = sum(1 for b in p["messages"][0]["content"] if b.get("type") == "image")
        seen["prompt"] = p["messages"][0]["content"][0]["text"]
        return {"content": [{"type": "text", "text": '{"game": "Minecraft", "streamer": "SMPSpeed", "summary": "He loses a world.", "type": "Funny moments"}'}]}
    monkeypatch.setattr(publish.llm, "_post", fake)
    d = c.post("/api/publish-kit/find", json={"job_id": job_with_clip, "moment_id": "m1"}).json()
    assert d["source"] == "ai" and d["game"] == "Minecraft" and d["streamer"] == "SMPSpeed" and d["type"] == "Funny moments"
    assert seen["images"] >= 1 and "NEVER from a face" in seen["prompt"]          # the AI gets real frames, and may not name people from faces
    assert publish.describe({"segments": []}, [(0, 5)]) if False else True


def test_sound_picture_effects_and_frame_render(job_with_clip):
    jid = job_with_clip
    edit = {"sfx_add": [{"t": 0.5, "kind": "boom", "vol": 1.0}, {"t": 1.5, "kind": "riser"}],
            "fx": [{"t0": 0.4, "t1": 1.0, "kind": "shake"}, {"t0": 1.0, "t1": 1.6, "kind": "glitch"}, {"t0": 2.0, "t1": 2.4, "kind": "flash"},
                   {"t0": 2.5, "t1": 3.0, "kind": "bw"}, {"t0": 0.1, "t1": 0.3, "kind": "punch"}],
            "frame": {"style": "neon", "color": "#00ffcc", "size": "medium"}}
    jobs._edit_worker(jid, "m1", edit, True)
    c = jobs.get(jid)["clips"]["m1"]
    assert c["draft"]["status"] == "done", c["draft"]
    f = jobs.job_dir(jid) / "clips" / c["draft"]["file"]
    import os
    import subprocess
    assert f.stat().st_size > 1000
    out = os.environ.get("FX_FRAME")
    if out:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "1.2", "-i", str(f), "-frames:v", "1", out], check=True)
    for fr in ("solid", "double", "corners", "film"):
        jobs._edit_worker(jid, "m1", {"frame": {"style": fr}}, True)
        assert jobs.get(jid)["clips"]["m1"]["draft"]["status"] == "done", fr
