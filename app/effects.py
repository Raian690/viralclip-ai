"""Decide WHEN to zoom and WHEN to play a sound effect, based on the words being spoken."""
import re

from .analyze import _HOOK_RE

MIN_GAP = 4.0      # seconds between two effects: rare enough that each one still feels special
MAX_EVENTS = 6


def clean(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def is_emphasis(word: str) -> bool:
    """Hook words, numbers, and words that end a question or exclamation."""
    w = word.strip()
    if re.search(r"[!?]$", w) or re.search(r"\d", w):
        return True
    return bool(_HOOK_RE.search(clean(w)))


STRONG = {"secret", "crazy", "insane", "unbelievable", "incredible", "shocking", "wow", "truth", "mistake",
          "worst", "biggest", "stop", "wait", "dangerous", "warning", "amazing", "terrible", "money", "never"}


def is_strong(word: str) -> bool:
    """Only the really punchy words earn a zoom or a sound effect: numbers, ! or ? endings, or a short list."""
    w = word.strip()
    return bool(re.search(r"[!?]$", w) or re.search(r"\d", w) or clean(w) in STRONG)


def emphasis_flags(words) -> list:
    """One True/False per word. Also counts names (a capitalised word in the middle of a sentence)."""
    flags = []
    for i, w in enumerate(words):
        flag = is_emphasis(w["word"])
        prev_ends_sentence = i == 0 or bool(re.search(r"[.!?]$", words[i - 1]["word"]))
        if not flag and not prev_ends_sentence and re.match(r"^[A-Z][A-Za-z]{2,}", w["word"].strip()):
            flag = True
        flags.append(flag)
    return flags


def plan(words, style) -> dict:
    """Return {"punches": [seconds...], "sfx": [(seconds, kind, volume), ...]} for one clip."""
    punches, sfx = [], []
    last = -MIN_GAP
    for w in words:
        if len(punches) >= MAX_EVENTS:
            break
        if is_strong(w["word"]) and w["start"] >= 0.8 and w["start"] - last >= MIN_GAP:
            punches.append(round(w["start"], 2))
            last = w["start"]
    cfg = style["sfx"]
    if cfg.get("open"):
        sfx.append((0.0, cfg["open"], cfg["volume"] * 0.8))
    if cfg.get("emph"):
        for t in punches:
            sfx.append((max(0.0, t - 0.04), cfg["emph"], cfg["volume"]))
    return {"punches": punches, "sfx": sfx}
