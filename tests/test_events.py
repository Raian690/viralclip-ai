"""Event-based highlight detection: complete events, verified boundaries, structured output, live timing."""
import numpy as np

from app import events

N = 120


def _curve(react=(), burst=(), motion=(), n=N):
    """Build parts the way events.build_curve would, from (start, end, level) spans."""
    parts = {"energy": np.full(n, 0.1, dtype=np.float32), "loud": np.zeros(n, dtype=np.float32)}
    for name, spans in (("react", react), ("burst", burst), ("motion", motion)):
        a = np.zeros(n, dtype=np.float32)
        for s, e, v in spans:
            a[s:e] = v
        parts[name] = a
    for s, e, v in list(react) + list(burst) + list(motion):
        parts["energy"][s:e] = np.maximum(parts["energy"][s:e], v)
    names = ["react", "burst", "motion", "loud"]
    hot = np.clip(0.5 * sum(parts[k] for k in names) / 4 + 0.5 * np.max([parts[k] for k in names], axis=0), 0, 1)
    return hot.astype(np.float32), parts


def _feat(a, b):
    return {"silence": 0.1, "hook": 0.3, "motion": 0.5}


def test_event_keeps_setup_and_reaction_and_is_verified():
    hot, parts = _curve(react=[(50, 62, 0.9)], burst=[(52, 54, 0.9)])
    acc, rej = events.detect(N, hot, parts, [], [], _feat, 10)
    assert len(acc) == 1 and not rej
    r = acc[0]
    assert r["final_clip_start"] <= r["event_start"] - 3          # the build-up is kept
    assert r["final_clip_end"] >= r["reaction_end"]                # ...and so is the reaction
    assert r["setup_start"] <= r["event_start"] <= r["peak_time"] <= r["reaction_end"] <= r["final_clip_end"]
    assert r["complete_event_verified"] and not r["needs_more_video"] and r["missing_context"] is None
    for k in ("candidate_id", "is_highlight", "highlight_score", "event_summary", "rejection_reason",
              "boundaries", "completeness", "scores", "boundary_confidence", "needs_more_context"):
        assert k in r
    assert 0 <= r["highlight_score"] <= 100 and set(r["scores"]) == set(events.WEIGHTS) | {"overall_score"}


def test_event_still_going_at_the_end_of_the_video_is_not_marked_complete():
    hot, parts = _curve(react=[(100, 120, 0.9)], burst=[(102, 104, 0.9)])
    acc, _ = events.detect(N, hot, parts, [], [], _feat, 10)
    r = acc[0]
    assert r["needs_more_video"] and not r["complete_event_verified"] and "more footage" in r["missing_context"]
    assert r["final_clip_end"] <= N


def test_edges_are_pushed_outward_when_the_action_is_still_going():
    hot, parts = _curve(react=[(40, 75, 0.9)], burst=[(41, 43, 0.9)])
    sm = events._moving(hot, 3)
    s, e, info = events.verify(46.0, 60.0, 0.9, sm, [], [], N, base=0.05)          # opens and closes mid-action
    assert s < 40 + 3 and e > 70 and info["retrievals"] >= 1


def test_loud_or_motion_alone_is_rejected_with_a_reason():
    hot, parts = _curve(motion=[(40, 60, 0.9)])
    parts["react"] = np.zeros(N, dtype=np.float32)          # the streamer's voice was measured and stayed flat
    parts["loud"][40:60] = 1.0
    hot = np.clip(hot + 0.5 * parts["loud"], 0, 1)
    acc, rej = events.detect(N, hot, parts, [], [], _feat, 10)
    assert not acc and rej and "not backed up" in rej[0]["rejection_reason"] and rej[0]["is_highlight"] is False


def test_constant_background_activity_does_not_stretch_the_event():
    hot, parts = _curve(react=[(60, 66, 0.9)], burst=[(61, 63, 0.9)])
    hot = np.maximum(hot, 0.45)                              # busy gameplay all the time
    hot[60:66] = 0.9
    acc, _ = events.detect(N, hot, parts, [], [], _feat, 10)
    assert acc and acc[0]["final_clip_end"] - acc[0]["final_clip_start"] < 40


def test_close_detections_of_one_episode_are_merged():
    hot, parts = _curve(react=[(40, 46, 0.9), (50, 56, 0.8)], burst=[(41, 43, 0.9), (51, 53, 0.8)])
    acc, rej = events.detect(N, hot, parts, [], [], _feat, 10)
    assert len(acc) == 1 and acc[0]["merged_detections"] >= 2
    assert acc[0]["final_clip_start"] <= 40 and acc[0]["final_clip_end"] >= 56


def test_clip_never_starts_or_ends_inside_a_sentence():
    segs = [{"start": 44.0, "end": 52.0, "text": "no way that just happened"}]
    words = [{"start": 44.0 + i, "end": 44.9 + i, "word": "w"} for i in range(8)]
    s, e = events._speech_edges(46.2, 49.5, segs, words, 100)
    assert s <= 44.0 and e >= 52.0


def test_timestamps_convert_once_and_validate():
    assert events.to_absolute(12.5, 600.0) == 612.5
    assert events.validate_times(10, 20, 100) == []
    assert events.validate_times(-1, 20, 100) and events.validate_times(20, 20, 100) and events.validate_times(10, 120, 100)


def test_live_cap_keeps_the_beginning_of_the_incident():
    # old behaviour was start = end - cap, which dropped everything the incident started with
    s, e = events.live_window(100.0, 180.0, 112.0, 55.0)
    assert s <= 112.0 - 12.0 + 1e-6 and e - s <= 55.0 and s < 180.0 - 55.0 + 1e-6 or s == 100.0
    assert s <= 112.0 <= e


def test_live_end_waits_for_the_action_to_finish_when_more_is_recorded():
    hist = [{"t": t, "hot": 0.8 if t <= 128 else 0.05} for t in range(80, 150)]
    assert events.live_extend_end(120.0, 150.0, hist, 0.4, 90.0, 55.0) >= 129.0
    assert events.live_extend_end(120.0, 121.0, hist, 0.4, 90.0, 55.0) == 120.0       # nothing more recorded yet


def test_highlights_json_exposes_the_structured_event_fields():
    from fastapi.testclient import TestClient
    from app import jobs
    from app.main import app
    hot, parts = _curve(react=[(50, 62, 0.9)], burst=[(52, 54, 0.9)])
    rec = events.detect(N, hot, parts, [], [], _feat, 10)[0][0]
    job = jobs.create("stream.mp4")
    jobs.update(job["id"], status="ready", info={"duration": N},
                moments=[{"id": "m1", "start": rec["final_clip_start"], "end": rec["final_clip_end"], "score": 80.0,
                          "category": "other", "reasons": [], "edits": [], "event": rec}],
                rejected_candidates=[{"candidate_id": "e9", "rejection_reason": "weak"}])
    r = TestClient(app).get(f"/api/jobs/{job['id']}/highlights.json").json()
    assert r["timeline_convention"] == "absolute_source_seconds" and r["rejected_candidates"][0]["candidate_id"] == "e9"
    assert r["clips"][0]["event"]["complete_event_verified"] is True and r["context_requests"] == []
