import pytest
from fastapi.testclient import TestClient

from app import accounts, captions, config, jobs, styles


@pytest.fixture()
def on(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "JOBS_DIR", tmp_path / "jobs")
    (tmp_path / "jobs").mkdir()
    from app.main import app
    return app


def test_signup_login_session_and_wrong_password(on):
    c = TestClient(on)
    assert c.get("/api/auth/me").status_code == 401
    assert c.get("/api/jobs/abcdef123456").status_code == 401
    r = c.post("/api/auth/signup", json={"email": "A@x.io", "password": "longenough"})
    assert r.status_code == 200 and r.json()["plan"] == "free" and r.json()["remaining"] == 10
    assert c.get("/api/auth/me").json()["email"] == "a@x.io"
    assert c.post("/api/auth/signup", json={"email": "a@x.io", "password": "longenough"}).status_code == 409
    assert c.post("/api/auth/signup", json={"email": "bad", "password": "longenough"}).status_code == 400
    assert c.post("/api/auth/signup", json={"email": "b@x.io", "password": "short"}).status_code == 400
    c.post("/api/auth/logout")
    assert c.get("/api/auth/me").status_code == 401
    assert TestClient(on).post("/api/auth/login", json={"email": "a@x.io", "password": "nope-nope"}).status_code == 401
    assert c.post("/api/auth/login", json={"email": "a@x.io", "password": "longenough"}).status_code == 200


def test_users_only_see_their_own_jobs(on):
    a, b = TestClient(on), TestClient(on)
    a.post("/api/auth/signup", json={"email": "a@x.io", "password": "longenough"})
    b.post("/api/auth/signup", json={"email": "b@x.io", "password": "longenough"})
    uid = accounts.user_for_token(a.cookies.get("vc_session"))
    job = jobs.create("x.mp4", owner=uid)
    assert a.get(f"/api/jobs/{job['id']}").status_code == 200
    assert b.get(f"/api/jobs/{job['id']}").status_code == 404


def test_plans_limits_and_usage(on):
    uid = accounts.signup("c@x.io", "longenough")
    assert accounts.plan_for(uid)["watermark"] is True and accounts.remaining_clips(uid) == 10
    accounts.add_clips(uid, 4)
    assert accounts.remaining_clips(uid) == 6
    accounts.set_plan(uid, "creator")
    assert accounts.plan_for(uid)["watermark"] is False and accounts.remaining_clips(uid) == 96
    assert accounts.plan_for(None)["clips_month"] is None          # the local app has no limits


def test_watermark_only_when_asked():
    w = [{"word": "hi", "start": 0.1, "end": 0.5}]
    on_ = captions.build_ass(w, 1080, 1920, True, styles.get("hype"), watermark="Made with X")
    off = captions.build_ass(w, 1080, 1920, True, styles.get("hype"))
    assert "Made with X" in on_ and ",Mark," in on_ and "Made with X" not in off


def test_auth_is_off_by_default_for_the_local_app(monkeypatch):
    monkeypatch.setattr(config, "AUTH_ENABLED", False)
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/auth/me").json()["plan"] == "local" and c.get("/api/health").status_code == 200
