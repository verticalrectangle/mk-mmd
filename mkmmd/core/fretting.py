"""Fretting: chord shapes as finger tables, single notes along a bass line, and the fingertip targets they give on a prop
card's neck (docs/design.md: Grips, `neck`; Playing a worn guitar). numpy only, so the pose stage (Blender's Python), the
solver, the strum check and the tests share it.

A SHAPE is a table of fingers: `finger -> [string, frets]` (string 1 = the highest ... n = the lowest of the card's n
strings, as players number them: 6 = low E on a guitar, 4 = low E on a bass; `frets` = how many frets above the POSITION
fret the finger presses, 0 = on the position fret). The position fret (`fret = n` in `[pose.<cast>.hands.L]`) is the fret
under the index finger's reach in the shape's own numbering: a power chord at `fret = 5` has its index on fret 5 and its ring
and little fingers on fret 7; the open chords are written for position 1 (`fret = 1`: the nut's neighbour), so open E at
`fret = 1` presses frets 1, 2 and 2, A presses fret 2 three times. Strings no finger presses are left alone (open or muted:
the hand does not touch them). Fingers a shape does not use hover over the board, relaxed. A finger given as
`[string, frets, "hover"]` hovers just over its string at that fret without pressing it (the finger that let go of a note
while an open string rings).

A BASS LINE (`notes`, see `line`) is a list of notes (clip seconds, MIDI pitch) that one fretting hand plays one at a time:
each note gets a string and fret (`place`: the least hand travel over the whole line, one finger per fret, open strings
allowed; a note written `[t, midi, string]` keeps to the string given and `[t, midi, "index"]` to that finger, the
player's choice where the record shows it), and each change of note becomes a shape keyed at the note's time (`hand_keys`).

NOTES AT ONE TIME (`times` items that share a time, see `together`): a double stop, an octave shape, sounded by one pick
stroke through their strings (mkmmd.core.strum.pick_notes; a string the stroke crosses between them is muted and does
not ring) and held as one shape: `place` puts them at one position, each on a string of its own under a finger of its
own, and the hand moves with them as one shape from note to note (`hand_keys`, `keep_keys`). A hand table may give
`keys` beside `notes` (`hand_states`): the keyed chords, and the line's notes between them.

SLURS AND KEPT FINGERS (`notes.keep`, see `keep_keys`): a note marked `[t, midi, "pull"]` or `[t, midi, "hammer"]` is
sounded by the fretting hand alone from the note before on its string (no pick stroke: mkmmd.core.strum.pick_notes leaves
it out; mkmmd.core.strings.slur_hits rings it). With `keep = true` every finger has a course of its own, as a player keeps
them: down behind a higher fret of its string, lifted clear (LIFT_H) when free, down just ahead of its note; a pull-off's
finger plucks its string as it leaves it ("flick"), a hammer-on's falls from above ON the note. Shapes then carry the marks
"keep" (pressing behind a higher finger on its string), "lift" (LIFT_H over its string) and "flick" (beside its string,
toward the highest one, just over it).

The card's `use.grip` entry of `type = "neck"` is in the prop's frame (metres): `frame` (along: toward the nut, across: lowest
string -> highest, normal: out of the board), `thumb` (from the board toward the neck's back), `frets` (the board-surface
centre under each fret wire, 0 = the nut), `strings` (the lowest first: `nut` and `bridge` points on the string's axis),
`section` (the neck solid under the board), `fret_height` (optional, 1.2 mm), `tuning` (optional: the MIDI pitch of each open
string, the lowest first). The NECK FRAME N of a position fret is a right-handed frame on the board: origin on the centre line
under that fret's wire, x along the strings toward the nut, z out of the board, y = z cross x (toward the lowest string's
side when z is the card's normal and x is toward the nut)."""
import itertools
import math

import numpy as np

FINGERS = ("index", "middle", "ring", "little")
STRING_NAMES = {6: "E", 5: "A", 4: "D", 3: "G", 2: "B", 1: "e"}
FRET_HEIGHT = 0.0012          # a fret wire stands this far out of the board (m) when the card does not say
PRESS = 0.30                  # a fingertip presses this share of the gap between two wires behind the wire it plays
PRESS_LO, PRESS_HI = 0.12, 0.70   # ... and may sit anywhere between these shares of the gap (from the playing wire)
HOVER = 0.003                 # a hovering finger's pad stays this far (m) over the top of its string
HOVER_MARK = "hover"          # the third element of a finger that hovers: [string, frets, "hover"]
LIFT = 0.25                   # share of a keyed change's move the fingers take to ease off the strings, and to land again
LIFT_MARK, FLICK_MARK, KEEP_MARK = "lift", "flick", "keep"   # a kept line's other marks (`keep_keys`)
MARKS = (HOVER_MARK, LIFT_MARK, FLICK_MARK, KEEP_MARK)
FREE_MARKS = (HOVER_MARK, LIFT_MARK, FLICK_MARK)               # ... the ones over the string, not pressing it
LIFT_H = 0.010                # m: a "lift" finger's pad over the top of its string: free, seen to lift in a medium shot
FLICK_ACROSS, FLICK_UP = 0.011, 0.005    # m: a "flick" finger's pad (a pull-off's, as it leaves the string it plucked):
                              # this far beside its string toward the highest one (the floor side of a worn neck), over it:
                              # larger than life (a real one is about half): at 5 and 2.5 mm it was 10 px in a medium shot

# shape -> {finger: (string, frets above the position fret)}
CHORDS = {
    "power": {"index": (6, 0), "ring": (5, 2), "little": (4, 2)},                      # root on the low E, fifth, octave
    "power5": {"index": (5, 0), "ring": (4, 2), "little": (3, 2)},                     # root on the A string
    "E": {"index": (3, 0), "middle": (5, 1), "ring": (4, 1)},                          # open E major (position 1)
    "A": {"index": (4, 1), "middle": (3, 1), "ring": (2, 1)},                          # open A major: three fingers on fret 2
    "D": {"index": (3, 1), "middle": (1, 1), "ring": (2, 2)},                          # open D major
    "G": {"middle": (6, 2), "index": (5, 1), "ring": (1, 2)},                          # open G major
    "C": {"ring": (5, 2), "middle": (4, 1), "index": (2, 0)},                          # open C major
    "Em": {"middle": (5, 1), "ring": (4, 1)},                                          # open E minor
    "Am": {"middle": (4, 1), "ring": (3, 1), "index": (2, 0)},                         # open A minor
}


class FrettingError(ValueError):
    pass


def shape(chord, strings=6):
    """{finger: (string, frets above the position fret)} of a chord name (CHORDS) or of a table `{finger: [string, frets]}`
    (or `[string, frets, mark]`, a mark of MARKS: see `hovering` and `keep_keys`) on a neck of `strings` strings. Raises
    FrettingError for an unknown name, finger, string or mark, or two pressing fingers on one string (but a "keep" one
    behind another that presses it higher)."""
    if isinstance(chord, str):
        if chord not in CHORDS:
            raise FrettingError(f"unknown chord {chord!r} (have {sorted(CHORDS)}); or give a table {{finger = [string, frets]}}")
        out = dict(CHORDS[chord])
        if any(s > strings for s, _ in out.values()):
            raise FrettingError(f"chord {chord!r} is for six strings, the neck has {strings}: give a table {{finger = [string, frets]}}")
        return out
    if not hasattr(chord, "items") or not chord:
        raise FrettingError(f"a chord is a name or a table {{finger = [string, frets]}}, got {chord!r}")
    out = {}
    for finger, spec in chord.items():
        if finger not in FINGERS:
            raise FrettingError(f"chord finger {finger!r} must be one of {FINGERS}")
        try:
            s, k = int(spec[0]), int(spec[1])
            mark = spec[2] if len(spec) > 2 else None
        except (TypeError, ValueError, IndexError, KeyError):
            raise FrettingError(f"chord {finger} = {spec!r}: expected [string 1-{strings}, frets above the position fret]") from None
        if not (1 <= s <= strings) or k < 0 or len(spec) > 3 or mark not in (None,) + MARKS:
            raise FrettingError(f"chord {finger} = {spec!r}: string must be 1..{strings}, the frets 0 or more, and a third "
                                f"element one of {', '.join(repr(m) for m in MARKS)}")
        out[finger] = (s, k)
    free, kept = hovering(chord), {f for f, m in marks(chord).items() if m == KEEP_MARK}
    pressing = [s for f, (s, _) in out.items() if f not in free and f not in kept]
    if len(set(pressing)) != len(pressing):
        raise FrettingError(f"two fingers on one string in {chord!r}")
    for f in kept:                                       # down behind a finger that presses its string higher
        if not any(g != f and g not in free and out[g][0] == out[f][0] and out[g][1] > out[f][1] for g in out):
            raise FrettingError(f"chord {f} = {chord[f]!r}: a {KEEP_MARK!r} finger stays down behind another that presses "
                                f"its string at a higher fret, and none does")
    return out


def marks(chord):
    """{finger: mark} of the fingers of a chord table given as `[string, frets, mark]` (MARKS; a chord name has none)."""
    if not hasattr(chord, "items"):
        return {}
    return {f: spec[2] for f, spec in chord.items() if isinstance(spec, (list, tuple)) and len(spec) > 2}


def hovering(chord):
    """The fingers of a chord table that are over their string instead of pressing it: `[string, frets, "hover"]` just over
    it at that fret, "lift" LIFT_H over it, "flick" beside it (FREE_MARKS; a chord name has none)."""
    return {f for f, m in marks(chord).items() if m in FREE_MARKS}


def lifted(chord, strings=6):
    """`chord` eased off the strings: a table with every finger of the shape hovering over its place (`[string, frets,
    "hover"]`), the hand otherwise as it is. A keyed change passes through it on the way to the next shape."""
    return {f: [s, k, HOVER_MARK] for f, (s, k) in shape(chord, strings).items()}


def change_keys(first, changes, start, which):
    """[(frame, value)] keys of one channel of a fretting hand over its keyed changes: `first` its value from frame `start`
    (the end of the settle), `changes` = [(landing frame, move frames, goal, bones, via)] with via = [(share of the move,
    goal, bones)] (the shapes eased off the strings a change passes through), `which` 0 for the goals, 1 for the bones. The
    shape before holds until the move starts (never before start + 0.5), the via keys follow at their shares of the move
    and the next shape lands on its frame."""
    out, prev = [(start, first)], first
    for fr, mv, goal, bones, via in changes:
        t0 = max(fr - mv, start + 0.5)
        out.append((t0, prev))
        if fr > t0:
            out += [(t0 + s * (fr - t0), v[which]) for s, *v in via]
        prev = (goal, bones)[which]
        out.append((fr, prev))
    return out


def _arr(v):
    return np.asarray(v, float)


def _unit(v):
    v = _arr(v)
    return v / np.linalg.norm(v)


def _entry_frame(entry):
    """(along, across, normal) of a neck entry as unit vectors."""
    f = entry["frame"]
    return _unit(f["along"]), _unit(f["across"]), _unit(f["normal"])


def fret_z(entry):
    """(n + 1,) the position of every fret wire (index 0 = the nut) along the card's `along` axis (metres, prop frame)."""
    along = _entry_frame(entry)[0]
    return np.array([float(_arr(p) @ along) for p in entry["frets"]])


def string_entry(entry, string):
    """The card's string `string` (1 = the highest ... n = the lowest of its n strings, which the card lists lowest first)."""
    n = len(entry["strings"])
    if not 1 <= int(string) <= n:
        raise FrettingError(f"string {string} is not on the neck (1..{n})")
    return entry["strings"][n - int(string)]


def string_point(entry, string, s):
    """The point on string `string` (1 = the highest .. n = the lowest) at the along-coordinate `s` (metres, prop frame), on
    the line from the nut slot to the saddle."""
    st = string_entry(entry, string)
    along = _entry_frame(entry)[0]
    a, b = _arr(st["nut"]), _arr(st["bridge"])
    za, zb = float(a @ along), float(b @ along)
    t = (s - za) / (zb - za)
    return a + t * (b - a)


def neck_frame(entry, fret):
    """(origin (3,), R (3, 3)) of the neck frame N at the position fret `fret` in the prop frame (columns x, y, z: along
    toward the nut, z cross x, out of the board). The origin is the board-surface point under that wire."""
    n = len(entry["frets"]) - 1
    if not 0 <= int(fret) <= n:
        raise FrettingError(f"fret {fret} is not on the neck (0..{n})")
    along, _across, normal = _entry_frame(entry)
    z = normal - (normal @ along) * along
    z = z / np.linalg.norm(z)
    return _arr(entry["frets"][int(fret)]), np.stack([along, np.cross(z, along), z], 1)


def finger_targets(entry, chord, fret, press=PRESS):
    """The fingertip targets of `chord` with the index finger's position at `fret`: a list of dicts (one per finger the shape
    uses)

        finger, string (1..n), fret (the wire it plays), point (prop frame: on the string, `press` of the gap behind the
        wire, at the height of the string pressed onto the wire; a hovering finger's is HOVER over the top of the string where
        it lies, unpressed, a "lift" one's LIFT_H, a "flick" one's FLICK_UP over it and FLICK_ACROSS beside it toward the
        highest string), lo / hi (the along-coordinates, prop frame, the pad may sit between: PRESS_LO..PRESS_HI of the
        gap), radius (the string's radius), hover (bool: over the string, not pressing it).

    Raises FrettingError when a finger would leave the neck or sit on the nut (fret 0 is the nut: positions start at 1)."""
    n = len(entry["frets"]) - 1
    if int(fret) < 1:
        raise FrettingError("the position fret starts at 1 (fret 0 is the nut)")
    zs = fret_z(entry)
    _along, across, normal = _entry_frame(entry)
    side = across - (across @ normal) * normal
    side = side / np.linalg.norm(side)                    # across the board toward the highest string
    hover, mark = hovering(chord), marks(chord)
    out = []
    for finger, (string, off) in shape(chord, len(entry["strings"])).items():
        k = int(fret) + int(off)
        if k > n:
            raise FrettingError(f"{finger} would play fret {k}, the neck has {n}")
        z_k, z_up = zs[k], zs[k - 1]                      # `up` = the wire toward the nut
        gap = z_up - z_k
        p = string_point(entry, string, z_k + float(press) * gap)
        r = float(string_entry(entry, string).get("radius", 0.0006))
        if mark.get(finger) == LIFT_MARK:                 # free: clear of the string
            p = p + normal * (r + LIFT_H)
        elif mark.get(finger) == FLICK_MARK:              # off the string it plucked, toward the floor side
            p = p + normal * (r + FLICK_UP) + side * FLICK_ACROSS
        elif finger in hover:                             # over the string as it lies (it rings open under the pad)
            p = p + normal * (r + HOVER)
        else:                                             # the pressed string lies on the fret wire's crown: wire height +
            p = p - (p - _arr(entry["frets"][k])) @ normal * normal + normal * (float(entry.get("fret_height", FRET_HEIGHT)) + r)
        out.append({"finger": finger, "string": string, "fret": k, "point": p.tolist(), "radius": r,
                    "lo": float(z_k + PRESS_LO * gap), "hi": float(z_k + PRESS_HI * gap), "hover": finger in hover})
    return out


def section_at(entry, s):
    """(width, depth) of the neck solid at the along-coordinate s (linear between the nut and the last fret, held beyond):
    the board's width and the centre-line depth from the board surface to the back of the neck."""
    sec = entry["section"]
    zs = fret_z(entry)
    t = float(np.clip((s - zs[0]) / (zs[-1] - zs[0]), 0.0, 1.0))
    w = sec["width"][0] + t * (sec["width"][1] - sec["width"][0])
    d = sec["depth"][0] + t * (sec["depth"][1] - sec["depth"][0])
    return float(w), float(d)


def solver_prop(entry, chord, fret, press=PRESS):
    """The neck problem the grip solver takes (`style = "neck"`), everything in the neck frame N of the position fret
    (metres; x toward the nut, y toward the lowest string, z out of the board, origin on the board under the position wire):

        targets   [{finger, string, fret, point [x, y, z], x [lo, hi], radius}]: the pads' contact points on the pressed
                  strings (a hovering finger's point is over its string) and the range along the neck a pad may sit in
        strings   [[nut xyz, bridge xyz, radius]] per string in N (the lowest first)
        section   {x [x_a, x_b], width [..], depth [..], p}: the neck solid below z = 0 over the span the hand can reach
                  (the superellipse back of the card's `section`; width and depth linear in x)
        frets     x of every fret wire in N (index 0 = the nut); fret_height; position (the fret)
        slots     x of the `press` point of the frets p .. p + 3 (one finger per fret, index .. little; None past the
                  neck): where a free finger hovers, and the thumb's place behind the index and middle fingers

    Returns (prop dict, (origin, R) of N in the prop frame)."""
    origin, R = neck_frame(entry, fret)
    zs = fret_z(entry)
    o_along = float(origin @ R[:, 0])

    def to_n(p):
        return (R.T @ (_arr(p) - origin)).tolist()

    targets = [{"finger": t["finger"], "string": t["string"], "fret": t["fret"], "point": to_n(t["point"]),
                "x": [t["lo"] - o_along, t["hi"] - o_along], "radius": t["radius"]}
               for t in finger_targets(entry, chord, fret, press)]
    xs = zs - o_along
    n = len(xs) - 1
    slot = lambda k: float(xs[k] + float(press) * (xs[k - 1] - xs[k]))   # noqa: E731  the press point of fret k
    x_lo = float(xs[min(len(xs) - 1, int(fret) + 5)]) - 0.02              # the hand reaches 5 frets toward the body
    x_hi = float(xs[max(0, int(fret) - 3)]) + 0.03                         # and 3 toward the nut
    (wa, da), (wb, db) = section_at(entry, x_lo + o_along), section_at(entry, x_hi + o_along)
    prop = {"targets": targets,
            "strings": [[to_n(st["nut"]), to_n(st["bridge"]), float(st.get("radius", 0.0006))] for st in entry["strings"]],
            "section": {"x": [x_lo, x_hi], "width": [wa, wb], "depth": [da, db], "p": float(entry["section"].get("p", 2.6))},
            "frets": xs.tolist(), "fret_height": float(entry.get("fret_height", FRET_HEIGHT)), "position": int(fret),
            "slots": [slot(int(fret) + i) if int(fret) + i <= n else None for i in range(4)]}
    return prop, (origin, R)


# =============================================================================================== bass lines: one note at a time
NOTES_KEYS = ("lane", "times", "tuning", "from", "to", "octave", "min_db", "position", "keep")
MOVE = 0.12                   # s: a hand moves to its next shape over this long before the note (the hand's `move` overrides)
MOVE_SHARE = 0.75             # ... and never over more than this share of the time since the note before
SHIFT = 0.005                 # m of travel a shift of position costs on top of its length (stay put when it is all the same)
OPEN = 0.004                  # m of travel an open string costs (a fretted note shows the line; an open one saves a shift)
CROSS = 0.0005                # m per string crossed (a tie-breaker)
LOW = 1e-5                    # m per fret (prefer the lower of two equal places)
SLURS = ("pull", "hammer")    # a note's own mark, [t, midi, "pull"]: sounded by the fretting hand from the note before on
                              # its string, a pull-off down to a lower fret or the open string, a hammer-on up
DOWN = 0.07                   # s (keep): a finger comes down onto its note from LIFT_H over it this long before the note ...
FALL = 0.045                  # ... a hammer-on's this long (fast)
FLICK_LEAD = 0.018            # s: a pull-off's finger lets go of its fret this long before the note, beside it ON the note ...
FLICK_AFTER = 0.17            # ... and lifted clear (LIFT_H) this long after it: the flick held for two steps of a 12 pose take
RELEASE = 0.02                # s: a finger above a picked note on its string lets go this long before the note
LET_GO = 0.07                 # s: the finger of a note on another string lifts this long after the next note
GLIDE = 0.25                  # s: a free finger travels to its next place over at most this long


def notes_of(spec, hits=None):
    """[(t, midi)] of a notes table, sorted by time: `times` = [[t, midi], ...] (clip seconds, MIDI note numbers; after them
    an item may carry a slur mark, SLURS, and the string it is played on, 1 = the highest: `strings_of`), or `lane` =
    a note lane of the hits file (`hits`, {lane: [{t, db, midi}]}: `mk timeline hits --notes`), the hits at or above `min_db`;
    both inside `from`..`to` (clip seconds, inclusive), every pitch rounded to a semitone after adding `octave` octaves."""
    if not hasattr(spec, "items"):
        raise FrettingError(f"notes = {spec!r}: a table {{lane = \"bass_notes\" | times = [[t, midi], ...], tuning, from, to, octave}}")
    unknown = sorted(set(spec) - set(NOTES_KEYS))
    if unknown:
        raise FrettingError(f"notes: unknown key {unknown[0]!r} (have {', '.join(NOTES_KEYS)})")
    if (spec.get("lane") is None) == (spec.get("times") is None):
        raise FrettingError("notes: give `lane` (a note lane of the [audio] hits file) or `times` ([[t, midi], ...]), one of them")
    t0, t1 = float(spec.get("from", -math.inf)), float(spec.get("to", math.inf))
    octave = spec.get("octave", 0)
    if isinstance(octave, bool) or not isinstance(octave, int):
        raise FrettingError(f"notes: octave = {octave!r}: a whole number of octaves (-1 plays the line an octave lower)")
    raw = []
    if spec.get("times") is not None:
        for i, item in enumerate(spec["times"]):
            try:
                raw.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError, IndexError, KeyError):
                raise FrettingError(f"notes: times[{i}] = {item!r}: expected [t, midi]") from None
            extra = list(item[2:])
            slurs = [e for e in extra if isinstance(e, str) and e in SLURS]
            fingers = [e for e in extra if isinstance(e, str) and e in FINGERS]
            pins = [e for e in extra if isinstance(e, int) and not isinstance(e, bool)]
            if len(slurs) + len(fingers) + len(pins) != len(extra) or max(len(slurs), len(fingers), len(pins)) > 1:
                raise FrettingError(f"notes: times[{i}] = {item!r}: a third element says how the note is slurred from the "
                                    f"one before on its string ({' or '.join(repr(s) for s in SLURS)}), the string it is "
                                    f"played on (1 = the highest) or the finger that frets it ({', '.join(FINGERS)}), one "
                                    f"of each at most")
    else:
        lane = spec["lane"]
        if hits is None:
            raise FrettingError(f"notes: lane {lane!r} reads the [audio] hits file (write it with `mk timeline hits --notes`)")
        if lane not in hits or not isinstance(hits[lane], list):
            raise FrettingError(f"notes: no lane {lane!r} in the hits file (have {', '.join(sorted(hits))})")
        min_db = spec.get("min_db")
        for i, h in enumerate(hits[lane]):
            if not isinstance(h, dict) or not isinstance(h.get("t"), (int, float)) or not isinstance(h.get("midi"), (int, float)):
                raise FrettingError(f"notes: lane {lane!r} hit {i} has no pitch ({{t, midi}}): give a note lane "
                                    f"(`mk timeline hits --notes NAME=STEM:LO-HI`)")
            if min_db is not None and (h.get("db") is None or float(h["db"]) < float(min_db)):
                continue
            raw.append((float(h["t"]), float(h["midi"])))
    out = sorted((t, int(round(m + 12 * octave))) for t, m in raw if t0 - 1e-9 <= t <= t1 + 1e-9)
    if not out:
        raise FrettingError(f"notes: no note inside {spec.get('from', '-inf')}..{spec.get('to', 'inf')}")
    return out


def _extra(spec, notes, keep):
    octave = spec.get("octave", 0)
    marked = {}
    for it in spec.get("times") or []:
        got = [e for e in it[2:] if keep(e)]
        if got:
            marked[(round(float(it[0]), 9), int(round(float(it[1]) + 12 * octave)))] = got[0]
    return [marked.get((round(t, 9), m)) for t, m in notes]


def slurs_of(spec, notes):
    """Per note of `notes` (`notes_of(spec)`) its slur (SLURS) or None: the mark among its `times` item's extra elements."""
    return _extra(spec, notes, lambda e: isinstance(e, str) and e in SLURS)


def strings_of(spec, notes):
    """Per note of `notes` (`notes_of(spec)`) the string it is pinned to (1 = the highest) or None: the whole number among its
    `times` item's extra elements."""
    return _extra(spec, notes, lambda e: isinstance(e, int) and not isinstance(e, bool))


def fingers_of(spec, notes):
    """Per note of `notes` (`notes_of(spec)`) the finger it is pinned to (FINGERS) or None: the finger's name among its
    `times` item's extra elements (an octave shape's lower note is the index's, the hand three frets above it)."""
    return _extra(spec, notes, lambda e: isinstance(e, str) and e in FINGERS)


def together(notes):
    """[[i, ...]] the indices of `notes` ([(t, midi)] in time order, `notes_of`) grouped by time: the notes of a group share
    their time (to the microsecond) and are sounded together, one pick stroke through their strings (a double stop, an
    octave shape); every other note is a group of its own."""
    out = []
    for i, (t, _m) in enumerate(notes):
        if out and abs(notes[out[-1][0]][0] - t) <= 1e-6:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def sounded(placed):
    """The notes of a placed line (`place`) as they are sounded, in time order: [[note], ...], a note alone or the notes
    sounded together (those that carry the same `group`)."""
    out = []
    for n in placed:
        if out and n.get("group") is not None and out[-1][0].get("group") == n["group"]:
            out[-1].append(n)
        else:
            out.append([n])
    return out


def tuning_of(spec, entry):
    """The MIDI pitch of every open string, the lowest first: the notes table's `tuning`, else the card's neck `tuning`."""
    tun = spec.get("tuning") if hasattr(spec, "get") else None
    if tun is None:
        tun = entry.get("tuning")
    n = len(entry["strings"])
    if tun is None:
        raise FrettingError(f"notes: give `tuning` (the MIDI pitch of each of the {n} open strings, the lowest first, e.g. "
                            f"[28, 33, 38, 43] for a bass): the card has none")
    try:
        tun = [int(v) for v in tun]
    except (TypeError, ValueError):
        raise FrettingError(f"notes: tuning = {tun!r}: MIDI note numbers, the lowest string first") from None
    if len(tun) != n:
        raise FrettingError(f"notes: tuning has {len(tun)} strings, the neck {n}")
    return tun


def place(notes, tuning, frets, position=1, slurs=None, strings=None, fingers=None, groups=None):
    """Where a fretting hand plays each note of a line: [{t, midi, string (1 = the highest), fret (0 = open), position (the
    fret under the index finger), finger (None on an open string)}]. `tuning` is the open strings' MIDI pitches (the lowest
    first), `frets` the along-coordinate of every wire (`fret_z`, index 0 = the nut). One finger per fret: a note on fret f at
    position p is played by finger f - p (index .. little), so p is f - 3 .. f; an open string leaves the position as it is.
    `position` is the lowest the hand may go (the index finger never below that fret: a line kept up the neck, near the
    body), so a fretted note there is on that fret or higher. The places minimise, over the whole line (dynamic programming),
    the hand's travel along the neck (metres between the position wires) plus SHIFT for every shift, OPEN for every open
    string, CROSS per string crossed and LOW per fret. `slurs` (per note, SLURS or None) puts a slurred note on the string
    of the note before at the same position, a pull-off below it and a hammer-on above, and gives it `slur`; `strings` (per
    note, a string number or None: `strings_of`) keeps a note to its string, `fingers` (per note, FINGERS or None:
    `fingers_of`) to its finger (the position that finger's reach puts on its fret). `groups` ([[i, ...]], `together`; None:
    every note alone) are the notes sounded together: one position for them, a string and a finger of its own for each, the
    travel measured from the group's first note; each of them gets `group` (the group's place in the line). Raises
    FrettingError naming the notes that are not on the neck, not playable from that position up (or on their string, by
    their finger, or together), or slurred where no string has both or beside another note."""
    fz = np.asarray(frets, float)
    n_frets, ns = len(fz) - 1, len(tuning)
    if n_frets < 4:
        raise FrettingError("a neck with fewer than four frets cannot be played one finger per fret")
    lo, hi = min(tuning), max(tuning) + n_frets
    bad = [(t, m) for t, m in notes if not lo <= m <= hi]
    if bad:
        listed = ", ".join(f"t {t:.3f} (MIDI {m})" for t, m in bad[:6]) + (" ..." if len(bad) > 6 else "")
        raise FrettingError(f"notes not on the neck (MIDI {lo}..{hi} with tuning {list(tuning)}): {listed}; shift the line with "
                            f"`octave` or leave them out with `from` / `to`")
    pos = int(position)
    if not 1 <= pos <= n_frets:
        raise FrettingError(f"position {position!r}: a fret of the neck, 1..{n_frets}")
    cands = []                                            # per note: [(string, fret, position)]
    for _t, m in notes:
        c = []
        for i, open_pitch in enumerate(tuning):
            f, s = m - int(open_pitch), ns - i
            if f == 0:
                c += [(s, 0, p) for p in range(pos, n_frets + 1)]
            elif pos <= f <= n_frets:
                c += [(s, f, p) for p in range(max(pos, f - 3), f + 1)]
        cands.append(c)
    pins = list(strings) if strings is not None else [None] * len(notes)
    for k, (t, m) in enumerate(notes):
        if pins[k] is None:
            continue
        if not 1 <= int(pins[k]) <= ns:
            raise FrettingError(f"note at t {t:.3f} (MIDI {m}) is pinned to string {pins[k]}: the neck has strings 1..{ns}")
        cands[k] = [c for c in cands[k] if c[0] == int(pins[k])]
        if not cands[k]:
            raise FrettingError(f"note at t {t:.3f} (MIDI {m}) is pinned to string {pins[k]}: it is not on that string from "
                                f"position {pos} up")
    for k, (t, m) in enumerate(notes):
        if fingers is None or fingers[k] is None:
            continue
        if fingers[k] not in FINGERS:
            raise FrettingError(f"note at t {t:.3f} (MIDI {m}) is pinned to finger {fingers[k]!r}: one of {', '.join(FINGERS)}")
        j = FINGERS.index(fingers[k])
        cands[k] = [c for c in cands[k] if c[1] > 0 and c[1] - c[2] == j]
        if not cands[k]:
            raise FrettingError(f"note at t {t:.3f} (MIDI {m}) is pinned to the {fingers[k]} finger: no fret of its string "
                                f"puts it under that finger from position {pos} up")
    low = [(t, m) for (t, m), c in zip(notes, cands) if not c]
    if low:
        listed = ", ".join(f"t {t:.3f} (MIDI {m})" for t, m in low[:6]) + (" ..." if len(low) > 6 else "")
        raise FrettingError(f"notes with no string and fret from position {pos} up: {listed}; lower `position`, or shift the "
                            f"line with `octave`")

    def own(c):
        return (OPEN if c[1] == 0 else 0.0) + LOW * c[1]

    def step(a, b):
        return abs(fz[a[2]] - fz[b[2]]) + (SHIFT if a[2] != b[2] else 0.0) + CROSS * abs(a[0] - b[0])

    slurs = list(slurs) if slurs is not None else [None] * len(notes)
    for k, (t, m) in enumerate(notes):
        if slurs[k] is None:
            continue
        if slurs[k] not in SLURS:
            raise FrettingError(f"note at t {t:.3f}: a slur is one of {SLURS}, got {slurs[k]!r}")
        if k == 0 or (m < notes[k - 1][1]) != (slurs[k] == "pull") or m == notes[k - 1][1]:
            raise FrettingError(f"note at t {t:.3f} (MIDI {m}) is marked {slurs[k]!r}: a pull-off goes down from the note "
                                f"before on its string, a hammer-on up, and the first note of a line is picked")

    def slurred(a, b):                                    # one string, one hand: both notes under the fingers
        return a[0] == b[0] and a[2] == b[2]

    units = [[k] for k in range(len(notes))] if groups is None else [list(g) for g in groups]
    for i, g in enumerate(units):                         # a slur follows one note on its string, picked notes beside it
        k = next((k for k in g if slurs[k] is not None), None) if len(g) > 1 else (
            g[0] if i and len(units[i - 1]) > 1 and slurs[g[0]] is not None else None)
        if k is not None:
            raise FrettingError(f"note at t {notes[k][0]:.3f} (MIDI {notes[k][1]}) is marked {slurs[k]!r}: notes sounded "
                                f"together are picked, and a slurred note follows one note alone on its string")

    def chords(g):                                        # the places of a group: one position, a string and a finger each
        if len(g) == 1:
            return [(c,) for c in cands[g[0]]]
        out = [cc for cc in itertools.product(*(cands[k] for k in g))
               if len({c[2] for c in cc}) == 1 and len({c[0] for c in cc}) == len(cc)
               and len({c[1] - c[2] for c in cc if c[1]}) == sum(1 for c in cc if c[1])]
        if not out:
            listed = ", ".join(f"MIDI {notes[k][1]}" for k in g)
            raise FrettingError(f"notes at t {notes[g[0]][0]:.3f} ({listed}) are sounded together: no position from {pos} up "
                                f"plays them on strings of their own, a finger each")
        return out

    ucands = [chords(g) for g in units]
    cost = [np.array([sum(own(c) for c in cc) for cc in ucands[0]])]
    back = []
    for i in range(1, len(units)):
        k = units[i][0]
        prev, cur = ucands[i - 1], ucands[i]
        T = np.array([[step(a[0], b[0]) if slurs[k] is None or slurred(a[0], b[0]) else np.inf for b in cur] for a in prev])
        T = T + cost[-1][:, None]
        if not np.isfinite(T).any():
            raise FrettingError(f"note at t {notes[k][0]:.3f} (MIDI {notes[k][1]}) is marked {slurs[k]!r}: no string plays it "
                                f"and the note before under one hand (from position {pos} up)")
        back.append(np.argmin(T, axis=0))
        cost.append(T.min(axis=0) + np.array([sum(own(c) for c in cc) for cc in cur]))
    j = int(np.argmin(cost[-1]))
    path = [j]
    for b in reversed(back):
        j = int(b[j])
        path.append(j)
    path.reverse()
    out = [None] * len(notes)
    for gi, (g, cc, j) in enumerate(zip(units, ucands, path)):
        for k, (s, f, p) in zip(g, cc[j]):
            t, m = notes[k]
            out[k] = {"t": float(t), "midi": int(m), "string": s, "fret": f, "position": p,
                      "finger": FINGERS[f - p] if f else None}
            if slurs[k] is not None:
                out[k]["slur"] = slurs[k]
            if len(g) > 1:
                out[k]["group"] = gi
    return out


def hand_keys(placed, move=MOVE):
    """The fretting hand's shapes along a placed line (`place`): [{t, fret (the position), chord, move}], the first the shape
    the hand starts in. A fretted note is `{finger: [string, fret - position]}`; on an open string the finger of the note
    before lets go and hovers where it was (`[string, frets, "hover"]`; the index over the open string when that finger is
    not under the hand any more). Notes sounded together (`group`) are one shape, a finger on each. A note that needs no
    change makes no key; `move` (the seconds the hand takes to the next shape) is cut to MOVE_SHARE of the time since the
    note before, so the hand leaves a note after it sounded."""
    keys, last, t_prev = [], None, None
    for u in sounded(placed):
        n = u[0]
        p = n["position"]
        fretted = [x for x in u if x["fret"] > 0]
        if fretted:
            chord = {x["finger"]: [x["string"], x["fret"] - p] for x in fretted}
            last = (fretted[0]["string"], fretted[0]["fret"])
        elif last is not None and 0 <= last[1] - p <= 3:
            chord = {FINGERS[last[1] - p]: [last[0], last[1] - p, HOVER_MARK]}
        else:
            chord = {"index": [n["string"], 0, HOVER_MARK]}
        if not keys or (keys[-1]["fret"], keys[-1]["chord"]) != (p, chord):
            mv = float(move) if t_prev is None else min(float(move), MOVE_SHARE * (n["t"] - t_prev))
            keys.append({"t": n["t"], "fret": p, "chord": chord, "move": round(mv, 4)})
        t_prev = n["t"]
    return keys


def keep_keys(placed):
    """The fretting hand's shapes along a placed line (`place`, with its notes' `slur`) played as a player keeps the
    fingers (`notes.keep`): [{t, fret (the position), chord, move}], the first the shape the hand starts in. Every finger
    has a course of its own, and every moment one of them changes is a key of the whole hand, each finger as it last was:

    - a fretted note's finger is "lift" (LIFT_H over its place) DOWN s before the note (FALL before a hammer-on: it falls
      fast) and presses ON it; it stays down while the line stays on its string at or above its fret ("keep" behind a
      higher finger);
    - when the next note is lower on the same string (a pull-off to it, or a picked one), its finger comes down with this
      note, behind it: the first finger down under the third before a pull-off to it;
    - a finger above the note on its string lets go before the note sounds: a pull-off's plucks the string as it leaves
      it, "flick" ON the note (FLICK_LEAD s from pressing), "lift" FLICK_AFTER s later; any other lifts RELEASE s before;
    - a finger on another string lifts LET_GO s after the note;
    - a free finger stays "lift" over its last place (over its first note's before it plays); a finger the line never
      uses has no place (the grip solver's own hover);
    - notes sounded together (`group`) are one shape: their fingers go down together ON them, and none of them lets go
      of its string for another of them.

    Each time is cut to the middle of the gap to the note before or after. On a change of position the fingers that do
    not play the note let go at it. A key's move is its change's: DOWN for a landing, FALL for a hammer-on, FLICK_LEAD for
    a pull-off, RELEASE, else a glide of at most GLIDE s; never more than 0.9 of the time since the key before."""
    if not placed:
        return []
    plan = {f: [] for f in FINGERS}                  # per finger: [(t, state, move)], state (kind, string, fret) or None
    cur = {}

    def put(f, t, state, mv):
        seq = plan[f]
        while seq and seq[-1][0] >= t - 1e-6:        # a later decision replaces what was planned from then on
            seq.pop()
        seq.append((float(t), state, float(mv)))
        cur[f] = state

    for n in placed:
        if n["finger"] is not None and n["finger"] not in cur:
            cur[n["finger"]] = ("lift", n["string"], n["fret"])
    start = dict(cur)
    units = sounded(placed)                          # notes sounded together go down and up as one shape
    for i, u in enumerate(units):
        n = u[0]
        t, s, fr = n["t"], n["string"], n["fret"]
        prev = units[i - 1][0] if i else None
        nxt = units[i + 1][0] if i + 1 < len(units) else None
        alone = len(u) == 1 and (nxt is None or len(units[i + 1]) == 1)
        mine = {x["finger"] for x in u if x["finger"] is not None}
        strs = {x["string"] for x in u}
        after = math.inf if nxt is None else 0.5 * (nxt["t"] - t)

        def ahead(lead):
            return t - lead if prev is None else max(t - lead, 0.5 * (prev["t"] + t))

        if prev is not None and n["position"] != prev["position"]:          # a shift: the others let go at the note
            for g in list(cur):
                if g not in mine and cur[g] is not None:
                    put(g, t, None, DOWN)
        for x in u:                                                           # above the note on its string
            s_x, fr_x, slur = x["string"], x["fret"], x.get("slur")
            for g, st in list(cur.items()):
                if st is not None and st[0] == "press" and st[1] == s_x and st[2] > fr_x:
                    if slur == "pull" and g == prev["finger"] and st[2] == prev["fret"]:
                        put(g, t, ("flick", s_x, st[2]), FLICK_LEAD)
                        put(g, t + min(FLICK_AFTER, 1.2 * after), ("lift", s_x, st[2]), GLIDE)
                    else:
                        put(g, t, ("lift", s_x, st[2]), RELEASE)
        for x in u:
            s_x, fr_x, phi, slur = x["string"], x["fret"], x["finger"], x.get("slur")
            if phi is not None and cur.get(phi) != ("press", s_x, fr_x):
                lead = FALL if slur == "hammer" else DOWN
                put(phi, ahead(lead), ("lift", s_x, fr_x), GLIDE)
                put(phi, t, ("press", s_x, fr_x), lead)
        if (alone and nxt is not None and nxt["string"] == s and 0 < nxt["fret"] < fr
                and nxt["position"] == n["position"]
                and cur.get(nxt["finger"]) != ("press", s, nxt["fret"])):    # the next note below on this string: down now
            put(nxt["finger"], ahead(DOWN), ("lift", s, nxt["fret"]), GLIDE)
            put(nxt["finger"], t, ("press", s, nxt["fret"]), DOWN)
        for g, st in list(cur.items()):                                       # on other strings: lifted after the note
            if st is not None and st[0] == "press" and st[1] not in strs and g not in mine:
                put(g, t + min(LET_GO, after), ("lift", st[1], st[2]), GLIDE)

    def chord_of(states, p):
        chord = {}
        for f in FINGERS:
            st = states.get(f)
            if st is None or not 0 <= st[2] - p <= 3:
                continue
            kind, s, fr = st
            if kind == "press":
                behind = any(o is not None and o[0] == "press" and o[1] == s and o[2] > fr for o in states.values())
                chord[f] = [s, fr - p, KEEP_MARK] if behind else [s, fr - p]
            else:
                chord[f] = [s, fr - p, LIFT_MARK if kind == "lift" else FLICK_MARK]
        return chord

    def at(tau):                                    # the position and every finger as it last was at key time tau
        p = placed[0]["position"]
        for n in placed:
            if n["t"] > tau + 1e-4:
                break
            p = n["position"]
        states = {}
        for f in FINGERS:
            states[f] = start.get(f)
            for t, st, _mv in plan[f]:
                if round(t, 4) > tau:
                    break
                states[f] = st
        return p, chord_of(states, p)

    def held(tau, chord):                           # nothing on the strings (open notes only): the index over the string
        u = next((u for u in reversed(units) if u[0]["t"] <= tau + 1e-6), units[0])    # (a group's first note's)
        return chord or {"index": [u[0]["string"], 0, LIFT_MARK]}

    p0 = placed[0]["position"]
    keys, last = [{"t": placed[0]["t"], "fret": p0, "chord": held(-math.inf, chord_of(start, p0)), "move": 0.0}], None
    for tau in sorted({round(t, 4) for seq in plan.values() for t, _st, _mv in seq}):
        p, chord = at(tau)
        chord = held(tau, chord)
        if (p, chord) == (keys[-1]["fret"], keys[-1]["chord"]):
            continue
        mv = min(m for seq in plan.values() for t, _st, m in seq if round(t, 4) == tau)
        if last is not None:
            mv = min(mv, 0.9 * (tau - last))
        keys.append({"t": tau, "fret": p, "chord": chord, "move": round(mv, 4)})
        last = tau
    return keys


def line(spec, entry, hits=None, move=MOVE):
    """A bass line on a card's neck entry: (placed notes, hand keys) of a notes table (`notes_of`, `tuning_of`, `place`,
    `hand_keys`, or `keep_keys` with `keep = true`); `hits` is the [audio] hits file's lanes when the table names a `lane`.
    A slurred note (`slurs_of`) needs `keep`: the fretting fingers play it; a note's string pin (`strings_of`) keeps it there;
    `times` items that share a time are sounded together (`together`: one shape, one pick stroke)."""
    notes = notes_of(spec, hits)
    position = spec.get("position", 1)
    if isinstance(position, bool) or not isinstance(position, int):
        raise FrettingError(f"notes: position = {position!r}: a whole fret number (the lowest the index finger goes)")
    keep = spec.get("keep", False)
    if not isinstance(keep, bool):
        raise FrettingError(f"notes: keep = {keep!r}: true (the fingers kept as a player keeps them) or false")
    slurs = slurs_of(spec, notes)
    if any(slurs) and not keep:
        raise FrettingError("notes: a slurred note ([t, midi, \"pull\"] or \"hammer\") is played by the fretting fingers "
                            "alone, kept as a player keeps them: give keep = true")
    pins, fingers = strings_of(spec, notes), fingers_of(spec, notes)
    groups = together(notes) if spec.get("times") is not None else None
    placed = place(notes, tuning_of(spec, entry), fret_z(entry), position, slurs if any(slurs) else None,
                   pins if any(p is not None for p in pins) else None,
                   fingers if any(f is not None for f in fingers) else None,
                   groups if groups is not None and any(len(g) > 1 for g in groups) else None)
    return placed, (keep_keys(placed) if keep else hand_keys(placed, move))


def hand_states(h, entry, hits=None):
    """The shapes of a fretting hand over time as the pose stage solves and keys them: ([(t, fret, chord, move)], placed),
    shape `chord` at position `fret` in place at clip time t (None: from the start), reached over `move` seconds before it.
    `h` is the hand's table: `notes` (a bass line, `line`: one finger per note, the first note's shape from the start;
    `placed` its notes), else `fret` and `chord` at the start and `keys` = [{t, fret, chord, move}] (a key without fret or
    chord keeps the one before; without both in the table the first key is the start; placed None). `notes` beside `keys`
    plays the line between the keyed chords (a rhythm part's chords and a lead's fills on one hand): each run of notes
    note over `move` and going back to the next chord on that key; a run whose every note is pinned to its string
    (`[t, midi, string]`) and sounded there by the chord in place (`plays`) is an arpeggio: it makes no key, the hand
    holds the chord, and each of its notes carries `held` (the run's number; its strings ring on together,
    mkmmd.core.strings.held_spans). A move defaults to the hand's `move`
    (MOVE). `hits` are the hits file's lanes for a `lane`. Raises FrettingError naming what is wrong."""
    move = float(h.get("move", MOVE))
    if h.get("notes") is not None and h.get("keys") is None:
        if any(h.get(k) is not None for k in ("fret", "chord")):
            raise FrettingError("`notes` chooses the string and fret of every note: leave out fret, chord and keys")
        placed, keys = line(h["notes"], entry, hits, move)
        return ([(None, keys[0]["fret"], keys[0]["chord"], 0.0)] + [(k["t"], k["fret"], k["chord"], k["move"]) for k in keys[1:]],
                placed)
    keys = sorted(h.get("keys") or [], key=lambda k: float(k["t"]))
    if h.get("fret") is not None and h.get("chord") is not None:
        states, later = [(None, h["fret"], h["chord"], 0.0)], keys
    elif keys and keys[0].get("fret") is not None and keys[0].get("chord") is not None:
        states, later = [(None, keys[0]["fret"], keys[0]["chord"], 0.0)], keys[1:]
    else:
        raise FrettingError("a neck grip needs `fret` and `chord` (or keys that start with both), or `notes`")
    for k in later:
        _t, fret, chord, _mv = states[-1]
        states.append((float(k["t"]), k.get("fret", fret), k.get("chord", chord), float(k.get("move", move))))
    if h.get("notes") is None:
        return states, None
    if h["notes"].get("keep"):
        raise FrettingError("`notes` beside `keys` plays a line between keyed chords, one shape a note: leave out keep")
    placed, _keys = line(h["notes"], entry, hits, move)
    pins = strings_of(h["notes"], notes_of(h["notes"], hits))       # per note, in the order `line` placed them
    pinned = {id(n) for n, p in zip(placed, pins) if p is not None}
    marks, runs = [s[0] for s in states[1:]], []
    for n in placed:                                 # the runs of notes no key comes between
        if runs and not any(runs[-1][-1]["t"] < m <= n["t"] for m in marks):
            runs[-1].append(n)
        else:
            runs.append([n])
    notes = []
    for i, r in enumerate(runs):
        _t, fret, chord, _mv = max((s for s in states if s[0] is None or s[0] <= r[0]["t"] + 1e-6),
                                   key=lambda s: -math.inf if s[0] is None else s[0])
        if all(id(n) in pinned and plays(chord, fret, n, len(entry["strings"])) for n in r):
            for n in r:                              # an arpeggio: the hand holds the chord, the pick picks its strings
                n["held"] = i
            continue
        notes += [(k["t"], k["fret"], k["chord"], k["move"]) for k in hand_keys(r, move)]
    return states[:1] + sorted(states[1:] + notes, key=lambda s: s[0]), placed


def plays(chord, fret, note, strings=6):
    """True when the shape `chord` at position `fret` sounds a placed note (`place`) where it is: a pressing finger of the
    shape on the note's string at the note's fret, or the note on an open string no pressing finger of the shape holds."""
    free = hovering(chord)
    held = {s: int(fret) + int(k) for f, (s, k) in shape(chord, strings).items() if f not in free}
    return held.get(note["string"], 0) == note["fret"]
