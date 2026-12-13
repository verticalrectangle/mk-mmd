"""Lip sync: timeline words -> espeak-ng IPA phonemes -> the five MMD vowel morphs (semantic a i u e o).

Each word spans [start, voiced_end]; consonants take a short fixed slice, vowels share the rest (the last vowel gets the
held note). The mouth closes for m/b/p and returns to rest between words further apart than `gap_close`. Mouth size
follows the vocal loudness (`vocal_db` per frame, optional). The words come from a local timeline file and are
phonemised at build time; nothing here prints or stores lyric text.

Timeline (docs/design.md: Timeline): {"fps": 30, "lines": [{"words": [{"text", "start", "voiced_end"}, ...]}, ...],
"vocal_db": [...]} with times in clip seconds."""
import math
import functools
import subprocess

from . import stepped as ST

VOWELS = ("a", "i", "u", "e", "o")
TIE = "\u200d"
DROP = set("ˈˌ.|‖-")

VOWEL_SHAPES = {
    "i": {"i": 0.75}, "ɪ": {"i": 0.55, "e": 0.15}, "e": {"e": 0.75}, "ɛ": {"e": 0.75},
    "æ": {"a": 0.7, "e": 0.3}, "a": {"a": 0.9}, "ɑ": {"a": 1.0}, "ɐ": {"a": 0.7}, "ʌ": {"a": 0.65},
    "ɒ": {"o": 0.8, "a": 0.2}, "ɔ": {"o": 0.85}, "o": {"o": 0.85}, "u": {"u": 0.85}, "ʊ": {"u": 0.65},
    "ə": {"a": 0.4, "e": 0.15}, "ɚ": {"u": 0.3, "e": 0.25}, "ɜ": {"e": 0.45, "u": 0.2}, "ᵻ": {"i": 0.45},
}
CONS_SHAPES = {
    "m": {}, "b": {}, "p": {},
    "f": {"i": 0.18}, "v": {"i": 0.18}, "w": {"u": 0.7}, "j": {"i": 0.4}, "ɹ": {"u": 0.3}, "r": {"u": 0.3},
    "ʃ": {"u": 0.35, "i": 0.15}, "ʒ": {"u": 0.35, "i": 0.15}, "l": {"i": 0.22, "a": 0.12},
    "h": {"a": 0.3}, "k": {"a": 0.25}, "ɡ": {"a": 0.25}, "ŋ": {"a": 0.25},
}
DEFAULT_CONS = {"i": 0.22, "a": 0.1}


@functools.lru_cache(maxsize=None)
def ipa(word, voice="en-gb"):
    w = "".join(ch for ch in word.lower() if ch.isalpha() or ch == "'")
    if not w:
        return ""
    r = subprocess.run(["espeak-ng", "-q", "--ipa=3", "-v", voice, w], capture_output=True, text=True)
    return r.stdout.strip()


def phonemes(word, voice="en-gb"):
    """IPA string -> tokens; diphthongs (tied with ZWJ) and long marks stay in one token."""
    s = [ch for ch in ipa(word, voice) if ch not in DROP and not ch.isspace()]
    out, i = [], 0
    while i < len(s):
        tok = s[i]
        i += 1
        while i < len(s) and (s[i] in "ːˑ" or s[i - 1] == TIE or s[i] == TIE):
            tok += s[i]
            i += 1
        tok = tok.replace(TIE, "")
        if tok:
            out.append(tok)
    return out


def shapes(tok):
    """Token -> (list of vowel-weight dicts (a diphthong yields two), is_vowel)."""
    base = tok.replace("ː", "").replace("ˑ", "")
    vs = [VOWEL_SHAPES[c] for c in base if c in VOWEL_SHAPES]
    if vs:
        return vs[:2], True
    for c in base:
        if c in CONS_SHAPES:
            return [CONS_SHAPES[c]], False
    return [DEFAULT_CONS], False


def select_words(timeline, lines=None, words=None):
    """Words of the chosen lines (1-based inclusive range [a, b] or list), or the chosen `words`: [[line, word], ...]
    (1-based; a negative word counts from the end of its line, so [2, -1] is line 2's last word), in time order.
    Raises ValueError naming a choice the timeline does not have."""
    lns = timeline["lines"]
    if words is not None:
        if lines is not None:
            raise ValueError("give `lines` or `words`, not both")
        out = []
        for pick in words:
            if not (isinstance(pick, (list, tuple)) and len(pick) == 2 and all(isinstance(x, int) for x in pick)):
                raise ValueError(f"words: {pick!r} is not [line, word]")
            ln, wd = pick
            if not 1 <= ln <= len(lns):
                raise ValueError(f"words: {pick!r}: no line {ln} (the timeline has {len(lns)})")
            ws = lns[ln - 1]["words"]
            if wd == 0 or abs(wd) > len(ws):
                raise ValueError(f"words: {pick!r}: line {ln} has {len(ws)} words")
            out.append(ws[wd - 1 if wd > 0 else wd])
        return sorted({id(w): w for w in out}.values(), key=lambda w: w["start"])
    if lines is None:
        idx = range(len(lns))
    elif isinstance(lines, (list, tuple)) and len(lines) == 2 and all(isinstance(x, int) for x in lines):
        idx = range(lines[0] - 1, lines[1])
    else:
        idx = [i - 1 for i in lines]
    return [w for i in idx for w in lns[i]["words"]]


HOLD_IN, HOLD_OUT, HOLD_STEP = 0.08, 0.14, 0.3    # a held vowel: open by, its glide or its close begins, a key every (s)
HOLD = 0.3                                        # `hold = true`: a vowel longer than this is held


def steps_of(v):
    """`sing`'s `steps`: None or false (off), true or `{fps = 12, from = 0.0}` (each key optional): the mouth on the poses
    of the member's `[[stepped]]` windows (step_windows checks a table's keys against them). Returns None or the table's
    keys as floats ({} for true); raises ValueError for anything else."""
    if v is None or v is False:
        return None
    if v is True:
        return {}
    if not isinstance(v, dict) or set(v) - {"fps", "from"} \
            or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in v.values()) \
            or not 1 <= v.get("fps", 12) <= 240:
        raise ValueError(f"steps = {v!r}: expected true or {{fps = 12, from = 0.0}} (the member's [[stepped]] grid)")
    return {k: float(x) for k, x in v.items()}


def step_windows(decl, windows, fps, frame0):
    """The windows `steps` puts the mouth on: `windows` are the member's (mkmmd.core.stepped.normalize, those with the
    member in their `cast`; frame0 the Blender frame of clip second 0); a `steps` table's `fps` must be the rate of every
    one and its `from` (clip s) the start of one. Raises ValueError when the member is in no window or the table does
    not match them."""
    if not windows:
        raise ValueError("steps: the member is in no [[stepped]] window")
    rates = sorted({w["fps"] for w in windows})
    if "fps" in decl and rates != [decl["fps"]]:
        raise ValueError(f"steps: fps = {decl['fps']:g}, but the member's [[stepped]] windows draw "
                         f"{' and '.join(f'{r:g}' for r in rates)} poses a second")
    starts = [(w["from"] - frame0) / fps for w in windows]
    if "from" in decl and not any(abs(s - decl["from"]) <= 0.5 / fps for s in starts):
        raise ValueError(f"steps: from = {decl['from']:g}, but the member's [[stepped]] windows start at "
                         f"{', '.join(f'{s:g}' for s in starts)} s")
    return windows


def _on_step(keys, first, t0, windows, fps, frame0, shut):
    """A word's keys (from `first`, per vowel morph) moved for a figure on twos: its first open key (the first at half
    its widest opening: a vowel, not the breath of an h) onto the frame of the pose that holds its onset `t0` on the
    member's `[[stepped]]` windows (mkmmd.core.stepped.held; frame0: the Blender frame of clip second 0), the smaller
    openings before it with it, the closed keys before them to half a frame before that frame, their times added to
    `shut` (the merging of near keys keeps them, so the mouth stays shut up to the step). A word whose onset is in no
    window is left alone."""
    f = frame0 + math.floor(t0 * fps + 1e-6)                 # the frame the onset falls in
    win = next((w for w in windows if w["from"] <= f < w["to"]), None)
    if win is None:
        return
    s = (ST.held(win, f) - frame0) / fps                      # the clip second of the pose held on that frame
    times = sorted({keys[m][i][0] for m in VOWELS for i in range(first[m], len(keys[m]))})
    size = {t: sum(v for m in VOWELS for tt, v in keys[m][first[m]:] if tt == t) for t in times}
    widest = max(size.values(), default=0.0)
    if widest <= 0.0:
        return
    t_open = min(t for t in times if size[t] >= 0.5 * widest)
    if t_open <= s:
        return
    for m in VOWELS:
        for i in range(first[m], len(keys[m])):
            t, v = keys[m][i]
            if t < t_open - 1e-9 and size[t] == 0.0:
                keys[m][i] = (min(t, s - 0.5 / fps), v)
                shut.add(keys[m][i][0])
            elif t < t_open + 1e-9 and t > s:
                keys[m][i] = (s, v)


def hold_of(v):
    """`sing`'s `hold`: None or false (off), true (HOLD) or seconds (0.1 .. 5): how long a vowel is sung before it is
    held open (keyframes). Raises ValueError for anything else."""
    if v is None or v is False:
        return None
    if v is True:
        return HOLD
    if isinstance(v, (int, float)) and 0.1 <= v <= 5.0:
        return float(v)
    raise ValueError(f"hold = {v!r}: expected true, false or seconds from 0.1 to 5")

def open_of(v):
    """`sing`'s `open`: None (off) or a number from 0 to 1 (a singer's open mouth). Raises ValueError for anything
    else."""
    if v is None:
        return None
    if not isinstance(v, bool) and isinstance(v, (int, float)) and 0.0 <= v <= 1.0:
        return float(v)
    raise ValueError(f"open = {v!r}: expected a number from 0 to 1")



def keyframes(timeline, lines=None, mouth=0.55, gap_close=0.14, cons_t=0.055, fps=None, voice="en-gb",
              offset=0.0, words=None, hold=None, steps=None, ends=None, open_=None, frame0=0):
    """vowel -> [(clip_time, value)] for the chosen lines or words (select_words). mouth: peak weight at full voice
    (0.5 mouthing, 0.9 singing out). offset shifts every key (s; a small negative lead reads better on screen).
    hold (s, or None): a vowel sung longer than this is HELD: open HOLD_IN after its onset and open until HOLD_OUT
    before its end, its size following the voice at keys HOLD_STEP apart, a diphthong gliding to its second shape only
    then; without it a vowel is one key (two for a diphthong) and a long note's mouth sinks all through the note.
    steps (the member's `[[stepped]]` windows, step_windows: Blender frames, frame0 the frame of clip second 0), or
    None: a figure on twos (docs/design.md: Stepped motion) shows each word's onset on the pose held on its frame, so its
    first open key is brought forward onto that pose's frame and the closed key before it to just before (the mouth
    open ON the step that holds the onset, shut on the step before a phrase); a word whose onset is in no window is left
    alone. ends: [[line, word, t], ...] (1-based) a word's end in place of its `voiced_end` (a held note the analysis
    ended early; not past the next word's start on its line). open_ (0..1), or None: a singer's open mouth: every vowel
    carries the open morph `a` (at least half of open_) and is scaled so its widest morph is at least open_; with `hold`,
    a held vowel keeps at least open_ of its size however the voice sinks, its glide too (it shuts only at the word's
    end), while without `hold` a vowel is one key that sinks with the voice; every consonant of a word (not m, b, p)
    keeps the mouth 0.6 as open."""
    vdb = timeline.get("vocal_db")
    fps = fps or timeline.get("fps", 30)
    end_of = {}
    for e in ends or []:
        if not (isinstance(e, (list, tuple)) and len(e) == 3):
            raise ValueError(f"ends: {e!r} is not [line, word, t]")
        ln, wd, te = e
        lns = timeline["lines"]
        if not (isinstance(ln, int) and 1 <= ln <= len(lns) and isinstance(wd, int) and 1 <= wd <= len(lns[ln - 1]["words"])):
            raise ValueError(f"ends: {e!r}: the timeline has no word {ln}.{wd}")
        w = lns[ln - 1]["words"][wd - 1]
        if isinstance(te, bool) or not isinstance(te, (int, float)):
            raise ValueError(f"ends: {e!r}: t is clip seconds")
        if not te > w["start"]:
            raise ValueError(f"ends: {e!r}: the end is not after the word's start")
        ws = lns[ln - 1]["words"]
        if wd < len(ws) and te > ws[wd]["start"]:
            raise ValueError(f"ends: {e!r}: the end is past the start of word {ln}.{wd + 1} ({ws[wd]['start']:g} s)")
        end_of[id(w)] = float(te)

    def loud(t):
        if not vdb:
            return 1.0
        k = min(len(vdb) - 1, max(0, int(t * fps)))
        return max(0.35, min(1.0, (vdb[k] + 32.0) / 24.0))

    keys = {m: [] for m in VOWELS}
    shut = set()                                    # closed keys a stepped opening follows (_on_step)

    def sung(shape):
        if open_ is None or not shape:
            return shape
        sh = dict(shape)
        sh["a"] = max(sh.get("a", 0.0), 0.5 * open_)
        top = max(sh.values())
        return {m: v * open_ / top for m, v in sh.items()} if top < open_ else sh

    def put(t, shape, amp):
        for m in VOWELS:
            keys[m].append((t + offset, shape.get(m, 0.0) * amp))

    prev_end = -1.0
    for w in select_words(timeline, lines, words):
        t0, t1 = w["start"], max(end_of.get(id(w), w["voiced_end"]), w["start"] + 0.08)
        first = {m: len(keys[m]) for m in VOWELS}
        if t0 - prev_end > gap_close:
            put(prev_end + 0.06 if prev_end > 0 else t0 - 0.12, {}, 0.0)
            put(t0 - 0.05, {}, 0.0)
        toks = [shapes(p) for p in phonemes(w["text"], voice)] or [([{"a": 0.5}], True)]
        n_c = sum(1 for _, v in toks if not v)
        n_v = sum(1 for _, v in toks if v) or 1
        span = t1 - t0
        ct = min(cons_t, 0.35 * span / max(n_c, 1))
        vt_total = span - ct * n_c
        vw = [1.0] * n_v
        vw[-1] = 2.2                                    # the held note goes to the last vowel
        vsum = sum(vw)
        t, vi = t0, 0
        for shp, is_v in toks:
            d = vt_total * vw[vi] / vsum if is_v else ct
            amp = mouth * loud(t + d * 0.3)
            if is_v and hold is not None and d > hold:
                a, b = t + min(HOLD_IN, 0.25 * d), t + d - min(HOLD_OUT, 0.3 * d)
                n = max(1, int(round((b - a) / HOLD_STEP)))
                for k in range(n + 1):
                    tk = a + (b - a) * k / n
                    put(tk, sung(shp[0]), mouth * (loud(tk) if open_ is None else max(open_, loud(tk))))
                if len(shp) == 2:
                    put(t + d - 0.02, sung(shp[1]),
                        mouth * (loud(t + d - 0.02) if open_ is None else max(open_, loud(t + d - 0.02))) * 0.9)
            elif len(shp) == 2:
                put(t + d * 0.25, sung(shp[0]) if is_v else shp[0], amp)
                put(t + d * 0.75, sung(shp[1]) if is_v else shp[1], amp * 0.9)
            else:
                if is_v or open_ is None or not shp[0]:
                    put(t + d * (0.35 if is_v else 0.5), sung(shp[0]) if is_v else shp[0], amp if is_v else amp * 0.8)
                else:                                   # sung through: a consonant inside a word barely closes it
                    put(t + d * 0.5, sung(shp[0]), mouth * max(open_, loud(t + d * 0.5)) * 0.6)
            if is_v:
                vi += 1
            t += d
        if steps is not None:
            _on_step(keys, first, t0, steps, fps, frame0, shut)
        prev_end = t1
    if prev_end > 0:
        put(prev_end + 0.08, {}, 0.0)
    for m in VOWELS:
        pts = sorted(keys[m])
        dedup = []
        for t, v in pts:
            if dedup and t - dedup[-1][0] < 1.0 / 60 and not (dedup[-1][0] in shut and t > dedup[-1][0] + 1e-9):
                dedup[-1] = (t, max(v, dedup[-1][1]))
            else:
                dedup.append((t, v))
        keys[m] = dedup
    return keys
