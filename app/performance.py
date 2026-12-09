"""Learn from REAL results: which of your clips actually held viewers, and what they had in common.

The loop:
  1. Every exported clip is saved in the library with the signals it was made from (record()).
  2. After you post it, you give the app the real numbers: type them in, or import a CSV
     (YouTube Studio's export works; columns are detected by name).
  3. learn() looks for patterns between the signals and how well clips held viewers.

What it measures (and why): "stayed to watch" and "average percentage viewed" - the retention numbers
YouTube documents for Shorts. Raw view counts are stored for reference but NEVER used to adjust the score,
because views depend on channel size, timing and promotion more than on the clip.

Honesty rules built in:
  * nothing is adjusted until MIN_CLIPS clips have retention numbers;
  * the pattern must predict held-out clips (cross-validation) or nothing is applied;
  * changes are small, capped, and can be reset with one click;
  * results are correlations from YOUR channel, not proof of cause, and never a promise of views.
"""
import csv
import hashlib
import io
import json
import re
import threading
import time

import numpy as np

from . import config, weights

LIBRARY = config.DATA_DIR / "library.json"
MIN_CLIPS = 15
FEATURES = ["energy", "dynamics", "speech", "hook", "cuts", "open", "payoff", "motion", "burst", "chat"]
_lock = threading.RLock()

ALIASES = {
    "clip_id": ["clip_id", "clip id", "id"],
    "title": ["title", "video title", "content", "video"],
    "views": ["views", "view count"],
    "stayed": ["stayed to watch (%)", "stayed to watch", "stayed_to_watch", "viewed (%)", "viewed %", "viewed"],
    "apv": ["average percentage viewed (%)", "average percentage viewed", "average view percentage (%)",
            "average view percentage", "avg_percentage_viewed", "apv"],
    "engaged": ["engaged views", "engaged_views"],
}


def _load() -> dict:
    try:
        return json.loads(LIBRARY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(lib: dict):
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIBRARY.with_suffix(".tmp")
    tmp.write_text(json.dumps(lib, indent=2), encoding="utf-8")
    tmp.replace(LIBRARY)


def clip_id_for(job_id, moment_id) -> str:
    return "VC-" + hashlib.sha1(f"{job_id}:{moment_id}".encode()).hexdigest()[:6].upper()


def _norm_title(t) -> str:
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


# ------------------------------------------------------------------ recording
def record(job_id, moment, result, opts):
    """Called after every successful export."""
    cid = clip_id_for(job_id, moment["id"])
    with _lock:
        lib = _load()
        old = lib.get(cid, {})
        lib[cid] = {"clip_id": cid, "created": old.get("created", time.time()), "title": result.get("title"),
                    "source": result.get("source"), "start": moment["start"], "end": moment["end"],
                    "duration": moment.get("duration"), "score": moment["score"],
                    "signals": {k: (moment.get("breakdown") or {}).get(k) for k in FEATURES + ["gap", "silence"]},
                    "style": result.get("style"), "layout": result.get("layout"),
                    "captions": bool(opts.get("captions")), "perf": old.get("perf")}
        _save(lib)
    return cid


# ------------------------------------------------------------------ importing results
def set_metrics(clip_id, views=None, stayed=None, apv=None, engaged=None) -> dict:
    with _lock:
        lib = _load()
        if clip_id not in lib:
            raise KeyError(clip_id)
        perf = dict(lib[clip_id].get("perf") or {})
        for k, v in (("views", views), ("stayed", stayed), ("apv", apv), ("engaged", engaged)):
            if v is not None:
                perf[k] = float(v)
        perf["updated"] = time.time()
        lib[clip_id]["perf"] = perf
        _save(lib)
        return lib[clip_id]


def _num(x):
    if x is None:
        return None
    x = str(x).strip().replace(",", "").replace("%", "")
    if x in ("", "-", "--", "N/A", "n/a"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def import_csv(text: str) -> dict:
    """Match CSV rows to library clips by Clip ID, else by exact title. Returns what matched and what didn't."""
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")))
    cols = {}
    for key, names in ALIASES.items():
        for h in (reader.fieldnames or []):
            if h and h.strip().lower() in names:
                cols[key] = h
                break
    if "clip_id" not in cols and "title" not in cols:
        raise ValueError("The CSV needs a 'clip_id' or 'title' column to match rows to your clips.")
    if not any(k in cols for k in ("views", "stayed", "apv", "engaged")):
        raise ValueError("The CSV needs at least one of: views, stayed to watch, average percentage viewed.")
    rows = list(reader)
    # percentages may be given as fractions (0.72); convert if every value is <= 1
    for key in ("stayed", "apv"):
        if key in cols:
            vals = [v for v in (_num(r.get(cols[key])) for r in rows) if v is not None]
            cols[key + "_frac"] = bool(vals) and max(vals) <= 1.0
    lib = _load()
    by_title = {_norm_title(c["title"]): cid for cid, c in lib.items() if c.get("title")}
    matched, unmatched = 0, []
    for r in rows:
        cid = None
        if "clip_id" in cols and (r.get(cols["clip_id"]) or "").strip().upper() in lib:
            cid = r[cols["clip_id"]].strip().upper()
        elif "title" in cols:
            cid = by_title.get(_norm_title(r.get(cols["title"])))
        if not cid:
            unmatched.append((r.get(cols.get("title", "")) or r.get(cols.get("clip_id", "")) or "?")[:60])
            continue
        vals = {k: _num(r.get(cols[k])) for k in ("views", "stayed", "apv", "engaged") if k in cols}
        for k in ("stayed", "apv"):
            if vals.get(k) is not None and cols.get(k + "_frac"):
                vals[k] *= 100
        set_metrics(cid, **vals)
        matched += 1
    return {"matched": matched, "unmatched": unmatched[:20], "rows": len(rows)}


# ------------------------------------------------------------------ learning
def retention_outcome(perf) -> float | None:
    """0-1 retention score from the numbers YouTube documents; None if we have none of them."""
    parts = []
    if perf.get("stayed") is not None:
        parts.append(min(max(perf["stayed"], 0), 100) / 100.0)
    if perf.get("apv") is not None:
        parts.append(min(max(perf["apv"], 0), 130) / 100.0)      # >100 means people re-watched
    return float(np.mean(parts)) if parts else None


def _ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def _cv_correlation(X, y, lam, folds=5):
    n = len(y)
    idx = np.arange(n)
    pred = np.zeros(n)
    for k in range(folds):
        test = idx[k::folds]
        train = np.setdiff1d(idx, test)
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-9
        beta = _ridge((X[train] - mu) / sd, y[train] - y[train].mean(), lam)
        pred[test] = ((X[test] - mu) / sd) @ beta + y[train].mean()
    if np.std(pred) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(pred, y)[0, 1])


def _group_table(rows, key_fn):
    groups = {}
    for r in rows:
        groups.setdefault(key_fn(r), []).append(r["y"])
    return sorted(({"name": k, "clips": len(v), "avg_retention": round(100 * float(np.mean(v)), 1),
                    "reliable": len(v) >= 3} for k, v in groups.items()), key=lambda d: -d["avg_retention"])


def learn(apply: bool = True) -> dict:
    lib = _load()
    rows = []
    for c in lib.values():
        y = retention_outcome(c.get("perf") or {})
        if y is not None:
            rows.append({**c, "y": y})
    out = {"clips_total": len(lib), "clips_with_results": len(rows), "needed": MIN_CLIPS, "applied": False,
           "headline": "", "factors": {}, "tables": {}, "caveats": [
               "These are correlations in your own small sample, not proof of cause.",
               "A good score never guarantees views: reach also depends on the topic, timing, audience and the platform.",
               "Raw view counts are not used for learning, only retention numbers."]}
    if rows:
        dur = lambda r: ("under 20s" if (r.get("duration") or 0) < 20 else "20-35s" if (r.get("duration") or 0) < 35 else "35s+")
        out["tables"] = {"style": _group_table(rows, lambda r: r.get("style") or "?"),
                         "layout": _group_table(rows, lambda r: r.get("layout") or "?"),
                         "length": _group_table(rows, dur)}
    if len(rows) < MIN_CLIPS:
        out["headline"] = (f"Collecting data: {len(rows)} of {MIN_CLIPS} clips have retention numbers. "
                           "The score keeps its research-based defaults until then.")
        return out
    # use only the signals that were measured for EVERY clip (older clips may lack motion / burst)
    feats = [k for k in FEATURES if all((r["signals"] or {}).get(k) is not None for r in rows)]
    if len(feats) < 3:
        out["headline"] = "Not enough comparable signal data in the library yet."
        return out
    X = np.array([[r["signals"][k] for k in feats] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    lam = 5.0
    r_cv = _cv_correlation(X, y, lam)
    out["cv_correlation"] = round(r_cv, 2)
    if r_cv < 0.2:
        out["headline"] = ("No reliable pattern yet: the signals did not predict which clips held viewers "
                           f"(held-out correlation {r_cv:.2f}). Weights were left unchanged.")
        if apply:
            weights.reset()
        return out
    mu, sd = X.mean(0), X.std(0) + 1e-9
    beta = _ridge((X - mu) / sd, y - y.mean(), lam)
    shrink = min(0.5, len(rows) / 100.0)             # trust grows slowly with more data, capped at +/-50%
    spread = float(np.std(y)) + 1e-9
    factors = {k: float(np.clip(1 + shrink * np.tanh(b / spread * 3), weights.MIN_FACTOR, weights.MAX_FACTOR))
               for k, b in zip(feats, beta)}
    out["factors"] = {k: round(v, 2) for k, v in factors.items()}
    up = [k for k, v in factors.items() if v > 1.03]
    down = [k for k, v in factors.items() if v < 0.97]
    out["headline"] = (f"Found a pattern (held-out correlation {r_cv:.2f}, {len(rows)} clips). "
                       f"Counting more: {', '.join(up) or 'nothing'}. Counting less: {', '.join(down) or 'nothing'}.")
    if apply:
        weights.save_learned({"factors": factors, "clips": len(rows), "cv_correlation": r_cv, "updated": time.time()})
        out["applied"] = True
    return out


def reset_learning():
    weights.reset()


def overview() -> dict:
    lib = _load()
    clips = sorted(lib.values(), key=lambda c: -c.get("created", 0))
    learned = weights.load_learned()
    return {"clips": [{"clip_id": c["clip_id"], "title": c.get("title"), "source": c.get("source"),
                       "style": c.get("style"), "score": c.get("score"), "duration": c.get("duration"),
                       "perf": c.get("perf")} for c in clips[:200]],
            "learned_active": bool(learned.get("factors")), "learned": learned, "insights": learn(apply=False)}
