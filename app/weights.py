"""How much each signal counts in the score. Defaults come from the research notes; if you import real
performance data, performance.py can nudge them (always capped, always resettable)."""
import json

from . import config

SPEECH = {"energy": 0.15, "dynamics": 0.10, "speech": 0.12, "hook": 0.17, "cuts": 0.04, "open": 0.16, "payoff": 0.12,
          "motion": 0.06, "burst": 0.08, "chat": 0.12, "react": 0.24}
SILENT = {"energy": 0.35, "dynamics": 0.18, "cuts": 0.10, "open": 0.08, "payoff": 0.09, "motion": 0.12, "burst": 0.08, "chat": 0.12, "react": 0.22}
LEARNED_FILE = config.DATA_DIR / "learned_weights.json"
MIN_FACTOR, MAX_FACTOR = 0.5, 1.5          # learning can never change a weight by more than this


def load_learned() -> dict:
    try:
        return json.loads(LEARNED_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_learned(data: dict):
    LEARNED_FILE.parent.mkdir(parents=True, exist_ok=True)
    LEARNED_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def reset():
    try:
        LEARNED_FILE.unlink()
    except FileNotFoundError:
        pass


def current(has_speech: bool) -> dict:
    base = dict(SPEECH if has_speech else SILENT)
    factors = (load_learned().get("factors") or {}) if has_speech else {}
    w = {k: v * min(MAX_FACTOR, max(MIN_FACTOR, factors.get(k, 1.0))) for k, v in base.items()}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}
