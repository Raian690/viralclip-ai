"""Automatic titles, descriptions and hashtags for a clip. No internet or AI service needed:
it picks the strongest sentence of the clip and builds the rest around the clip's main topics."""
import re
from collections import Counter

from .analyze import hook_score

STOP = set("""a an the and or but if so to of in on at for with from by as is are was were be been being it its
this that these those i you he she we they me my your our their them him her his hers us do does did done have has had
not no yes just very really also then than too can could would should will shall may might must about into over
out up down off again there here when where what which who whom why how all any both each few more most other some
such only own same s t don now like get got go going gonna wanna um uh yeah okay ok oh well right know think""".split())

LIMIT = 70   # YouTube allows 100, but shorter titles read better on a phone


def _sentences(words, gap=0.8):
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        ends = bool(re.search(r"[.!?]$", w["word"]))
        pause = i + 1 < len(words) and words[i + 1]["start"] - w["end"] > gap
        if ends or pause:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return [(" ".join(x["word"] for x in s)).strip() for s in out if s]


def _trim(text, limit):
    text = re.sub(r"\s+", " ", text).strip(" ,;:-")
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"


_CONTRACTIONS = {"it's", "i'm", "that's", "he's", "she's", "we're", "you're", "they're", "there's", "what's",
                 "i'll", "don't", "can't", "won't", "isn't", "we'll", "you'll", "let's", "who's", "i've"}


def _is_filler(word):
    w = word.lower().strip(".,!?;:")
    return w in STOP or w in _CONTRACTIONS


def _tidy(text):
    text = re.sub(r"\s+", " ", text).strip(" ,;:-")
    text = re.sub(r"[.]+$", "", text)
    text = re.sub(r"\bi\b", "I", text)                       # speech models write a lone "i" in lowercase
    text = re.sub(r"\bi'(m|ll|ve|d)\b", lambda m: "I'" + m.group(1), text)
    return text[:1].upper() + text[1:] if text else text


def _best_phrase(words, min_words, max_words, max_chars):
    """The most 'clickable' run of consecutive words: it holds hook words / questions / numbers, is
    close to a natural length, and ideally starts at the beginning of a sentence. Never cut mid-air."""
    toks = [w["word"] for w in words]
    best, best_score = "", -1.0
    for i in range(len(toks)):
        for n in range(min_words, max_words + 1):
            if i + n > len(toks):
                break
            chunk = toks[i:i + n]
            text = " ".join(chunk)
            if len(text) > max_chars:
                break
            starts = i == 0 or bool(re.search(r"[.!?]$", toks[i - 1])) or words[i]["start"] - words[i - 1]["end"] > 0.5
            ends = i + n == len(toks) or bool(re.search(r"[.!?,]$", chunk[-1])) or \
                words[i + n]["start"] - words[i + n - 1]["end"] > 0.4
            sc = hook_score(text, text) * 2.0 + (0.35 if starts else 0) + (0.35 if ends else 0)
            sc += 0.25 * (1 - abs(n - (min_words + max_words) / 2) / max_words)
            sc -= 0.04 * i / max(len(toks), 1) * 10        # prefer the opening of the clip a little
            if _is_filler(chunk[-1]):
                sc -= 0.7                                   # never end on "if", "the", "it's" ...
            if _is_filler(chunk[0]) and _is_filler(chunk[-1]):
                sc -= 0.3                                   # "and the", "to be" are never a title
            if sc > best_score:
                best, best_score = text, sc
    return best


def keywords(text, n=4):
    toks = [t for t in re.findall(r"[A-Za-z][A-Za-z']{3,}", text.lower()) if t not in STOP]
    return [w for w, _ in Counter(toks).most_common(n)]


def make(words, style_name="", rank=1, source_name="") -> dict:
    """Return {"hook": short on-screen title, "title": YouTube title, "description": ..., "hashtags": [...]}."""
    text = " ".join(w["word"] for w in words)
    topics = keywords(text)
    topics = (keywords(source_name, 2) + topics)[:5] if source_name else topics     # the game / channel name makes good tags
    if len(words) >= 4:
        hook = _tidy(_best_phrase(words, 4, 8, 40))
        title = _tidy(_best_phrase(words, 5, 12, LIMIT))
    else:
        hook = title = ""
    if not title and topics:
        title = f"{topics[0].capitalize()} moment you need to see"
        hook = hook or title
    if not title:
        title, hook = f"Best moment #{rank}", ""
    tags = ["#Shorts"]
    if style_name == "gaming":
        tags += ["#gaming", "#gameplay"]
    tags += [f"#{t}" for t in topics if len(t) < 16][:4]
    tags += ["#viral", "#fyp"]
    tags = list(dict.fromkeys(tags))
    desc_lines = [title]
    if text:
        desc_lines += ["", _trim(text, 180)]
    desc_lines += ["", " ".join(tags)]
    return {"hook": hook, "title": title, "description": "\n".join(desc_lines), "hashtags": tags}
