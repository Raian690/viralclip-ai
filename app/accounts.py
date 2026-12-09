"""Accounts, sessions, plans and monthly usage (SQLite, no extra packages).

Off unless VIRALCLIP_AUTH=1. When off there is one anonymous local user with no limits and no watermark.
Passwords: scrypt with a random salt. Sessions: random token in an httponly cookie, only its SHA-256 is stored.
"""
import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time

from . import config

PLANS = {   # prices are shown on the pricing screen and charged by Stripe (see billing.py); change them freely
    "free":    {"label": "Free",    "price": 0,  "clips_month": 10,  "clips_per_video": 4,  "minutes": 30,  "watermark": True,  "max_width": 1080, "live": False},
    "creator": {"label": "Creator", "price": 15, "clips_month": 100, "clips_per_video": 15, "minutes": 120, "watermark": False, "max_width": 1440, "live": True},
    "pro":     {"label": "Pro",     "price": 39, "clips_month": 400, "clips_per_video": 30, "minutes": 360, "watermark": False, "max_width": 2160, "live": True},
}
LOCAL = {"label": "Local", "price": 0, "clips_month": None, "clips_per_video": 30, "minutes": None, "watermark": False, "max_width": 2160, "live": True}
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")
_lock = threading.RLock()


class AccountError(Exception):
    def __init__(self, msg, status=400):
        super().__init__(msg)
        self.status = status


def _db():
    path = config.DATA_DIR / "accounts.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=15)
    c.row_factory = sqlite3.Row
    c.executescript("""
      CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw TEXT NOT NULL,
        plan TEXT NOT NULL DEFAULT 'free', created REAL NOT NULL, stripe_customer TEXT);
      CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
      CREATE TABLE IF NOT EXISTS usage(user_id INTEGER NOT NULL, month TEXT NOT NULL, clips INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(user_id, month));""")
    return c


def _hash(pw, salt=None):
    salt = salt or secrets.token_bytes(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return salt.hex() + "$" + h.hex()


def _check(pw, stored):
    try:
        salt, h = stored.split("$")
        return hmac.compare_digest(_hash(pw, bytes.fromhex(salt)).split("$")[1], h)
    except ValueError:
        return False


def _month():
    return time.strftime("%Y-%m", time.gmtime())


def signup(email, password):
    email = (email or "").strip().lower()
    if not EMAIL_RE.match(email):
        raise AccountError("Enter a valid email address.")
    if len(password or "") < 8:
        raise AccountError("The password needs at least 8 characters.")
    with _lock, _db() as db:
        try:
            cur = db.execute("INSERT INTO users(email, pw, created) VALUES(?,?,?)", (email, _hash(password), time.time()))
        except sqlite3.IntegrityError:
            raise AccountError("That email already has an account. Sign in instead.", 409)
        return cur.lastrowid


def login(email, password):
    with _lock, _db() as db:
        row = db.execute("SELECT id, pw FROM users WHERE email=?", ((email or "").strip().lower(),)).fetchone()
    if not row or not _check(password or "", row["pw"]):
        raise AccountError("Wrong email or password.", 401)
    return row["id"]


def new_session(user_id):
    token = secrets.token_urlsafe(32)
    with _lock, _db() as db:
        db.execute("DELETE FROM sessions WHERE expires < ?", (time.time(),))
        db.execute("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(token.encode()).hexdigest(), user_id, time.time() + config.SESSION_DAYS * 86400))
    return token


def user_for_token(token):
    if not token:
        return None
    with _lock, _db() as db:
        row = db.execute("SELECT u.id FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=? AND s.expires>?",
                         (hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
    return row["id"] if row else None


def end_session(token):
    if token:
        with _lock, _db() as db:
            db.execute("DELETE FROM sessions WHERE token=?", (hashlib.sha256(token.encode()).hexdigest(),))


def get_user(user_id):
    with _lock, _db() as db:
        row = db.execute("SELECT id, email, plan, stripe_customer FROM users WHERE id=?", (user_id,)).fetchone()
    return dict(row) if row else None


def set_plan(user_id=None, plan="free", email=None, customer=None):
    if plan not in PLANS:
        raise AccountError("Unknown plan.")
    with _lock, _db() as db:
        if user_id is not None:
            db.execute("UPDATE users SET plan=?, stripe_customer=COALESCE(?, stripe_customer) WHERE id=?", (plan, customer, user_id))
        elif customer:
            db.execute("UPDATE users SET plan=? WHERE stripe_customer=?", (plan, customer))
        elif email:
            db.execute("UPDATE users SET plan=?, stripe_customer=COALESCE(?, stripe_customer) WHERE email=?", (plan, customer, email.lower()))


def plan_for(owner):
    """The limits that apply to this owner. No owner (or accounts switched off) = the unlimited local plan."""
    if not config.AUTH_ENABLED or owner is None:
        return LOCAL
    u = get_user(owner)
    return PLANS.get(u["plan"] if u else "free", PLANS["free"])


def used_clips(owner):
    with _lock, _db() as db:
        row = db.execute("SELECT clips FROM usage WHERE user_id=? AND month=?", (owner, _month())).fetchone()
    return row["clips"] if row else 0


def remaining_clips(owner):
    """Clips left this month (None = unlimited)."""
    cap = plan_for(owner)["clips_month"]
    return None if cap is None else max(0, cap - used_clips(owner))


def add_clips(owner, n=1):
    if not config.AUTH_ENABLED or owner is None:
        return
    with _lock, _db() as db:
        db.execute("INSERT INTO usage(user_id, month, clips) VALUES(?,?,?) ON CONFLICT(user_id, month) DO UPDATE SET clips=clips+?",
                   (owner, _month(), n, n))


def summary(owner):
    if not config.AUTH_ENABLED or owner is None:
        return {"auth": False, "email": None, "plan": "local", "plan_label": "Local", "limits": LOCAL, "used": 0, "remaining": None}
    u = get_user(owner)
    plan = PLANS.get(u["plan"], PLANS["free"])
    return {"auth": True, "email": u["email"], "plan": u["plan"], "plan_label": plan["label"], "limits": plan,
            "used": used_clips(owner), "remaining": remaining_clips(owner)}
